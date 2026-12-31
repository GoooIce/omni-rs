//! Integration test suite for the single-owner async `DuplexSessionHost` actor and unified
//! `tokio::select!` transport pump (`ADR-0025 #03`).
//!
//! Runs 100% offline with zero GPU, zero network sockets, and zero CoreAudio devices by combining
//! [`DuplexSessionHostHandle`] + [`InMemoryChannelTransportAdapter`] + an in-memory fake
//! [`SessionPort`] (plus real [`ExecutionRuntime`] for background cancellation & reload tests).

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

use lfm3_duplex::{
    AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_SAMPLES_PER_CHUNK, AcousticTrace, AsyncTaskStatus,
    AsyncToolExecutor, ClauseAudioConfig, ConversationContextSnapshot, DuplexError,
    DuplexSessionHost, ExecutionHarness, ExecutionRuntime, ForegroundToolTrigger,
    HostLifecycleState, HostReloadError, InMemoryChannelTransportAdapter, LiveP1aChunkOutput,
    LiveSessionRuntimeStats, P1aClientControl, P1aHostServices, P1aLiveState, P1aRunSpec,
    P1aServerMessage, P1aServerMetadata, ParsedToolCall, PlaybackGainDirective, Result,
    SessionAction, SessionAttachMeta, SessionFuture, SessionOutcome, SessionPort, SpeakMode,
    ToolExecMode, ToolRegistry, ToolSideEffect, ToolSpec, p1a_stepper::HarnessReloadArtifacts,
};
use serde_json::json;

struct FakeSessionState {
    audio_temperature: f32,
    resets: usize,
    reloads: usize,
    fail_next_reload: Option<String>,
    observed_media_refs: Vec<bool>,
    chunk_script: VecDeque<LiveP1aChunkOutput>,
    stats: LiveSessionRuntimeStats,
}

struct FakeSessionPort {
    state: Arc<Mutex<FakeSessionState>>,
}

impl FakeSessionPort {
    fn new(chunk_script: impl IntoIterator<Item = LiveP1aChunkOutput>) -> Self {
        Self {
            state: Arc::new(Mutex::new(FakeSessionState {
                audio_temperature: 0.4,
                resets: 0,
                reloads: 0,
                fail_next_reload: None,
                observed_media_refs: Vec::new(),
                chunk_script: chunk_script.into_iter().collect(),
                stats: LiveSessionRuntimeStats::default(),
            })),
        }
    }

    fn set_fail_next_reload(&self, msg: impl Into<String>) {
        self.state.lock().unwrap().fail_next_reload = Some(msg.into());
    }

    fn reset_count(&self) -> usize {
        self.state.lock().unwrap().resets
    }

    fn reload_count(&self) -> usize {
        self.state.lock().unwrap().reloads
    }

    fn observed_media_refs(&self) -> Vec<bool> {
        self.state.lock().unwrap().observed_media_refs.clone()
    }
}

impl SessionPort for FakeSessionPort {
    fn execute(&self, action: SessionAction) -> SessionFuture<Result<SessionOutcome>> {
        let state = Arc::clone(&self.state);
        Box::pin(async move {
            let mut g = state.lock().unwrap();
            match action {
                SessionAction::Reset {
                    audio_temperature, ..
                } => {
                    g.resets += 1;
                    if let Some(t) = audio_temperature {
                        g.audio_temperature = t;
                    }
                    g.stats.session_state = P1aLiveState::Listening;
                    Ok(SessionOutcome::ResetDone {
                        audio_temperature: g.audio_temperature,
                    })
                }
                SessionAction::SetAudioTemperature { audio_temperature } => {
                    g.audio_temperature = audio_temperature;
                    Ok(SessionOutcome::AudioTemperatureSet {
                        applied: audio_temperature,
                    })
                }
                SessionAction::StepChunk {
                    cap,
                    pcm_16k: _,
                    media_ref_16k,
                } => {
                    let receipt = cap.consume_into_receipt();
                    g.observed_media_refs.push(media_ref_16k.is_some());
                    let mut out = g
                        .chunk_script
                        .pop_front()
                        .unwrap_or_else(|| make_chunk_output(P1aLiveState::Listening, None));
                    out.turn_epoch = receipt.stamp().turn_epoch.0;
                    g.stats.session_state = out.state;
                    if out.event.as_deref() == Some("YIELD_BARGE_IN") {
                        g.stats.barge_in_total += 1;
                        g.stats.completed_turns += 1;
                    }
                    Ok(SessionOutcome::ChunkStepped {
                        receipt,
                        output: out,
                    })
                }
                SessionAction::RunPostTurnAsr { cap } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::PostTurnAsrDone {
                        receipt,
                        transcript: None,
                    })
                }
                SessionAction::CommitExternalTranscript { turn_id, .. } => {
                    Ok(SessionOutcome::ExternalTranscriptCommitted { turn_id })
                }
                SessionAction::InjectToolAndSpeak { cap, call_id, .. } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::ToolSpeakOnset {
                        receipt,
                        call_id,
                        output: Some(make_chunk_output(
                            P1aLiveState::Speaking,
                            Some("SPEAK_ONSET"),
                        )),
                    })
                }
                SessionAction::SpeakDirectFallback { cap, .. } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::DirectSpeakOnset {
                        receipt,
                        output: None,
                    })
                }
                SessionAction::RecordCancelledTool { call_id, .. } => {
                    Ok(SessionOutcome::CancelledToolRecorded { call_id })
                }
                SessionAction::BeginExternalSpeak { cap, .. } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::ExternalSpeakOpened {
                        receipt,
                        output: None,
                    })
                }
                SessionAction::PushExternalClause { turn_epoch, .. } => {
                    Ok(SessionOutcome::ExternalClausePushed {
                        turn_epoch,
                        accepted: true,
                    })
                }
                SessionAction::FinishExternalStream { turn_epoch } => {
                    Ok(SessionOutcome::ExternalStreamFinished {
                        turn_epoch,
                        accepted: true,
                    })
                }
                SessionAction::PlayFillerClip { cap, .. } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::FillerClipStarted {
                        receipt,
                        first_chunk_i16: None,
                    })
                }
                SessionAction::RegisterExternalFiller { cap, .. } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::ExternalFillerRegistered {
                        receipt,
                        accepted: true,
                    })
                }
                SessionAction::SpeakAnnouncement { cap, announcement } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::AnnouncementSpeakOnset {
                        receipt,
                        task_id: announcement.task_id,
                        output: None,
                    })
                }
                SessionAction::FetchConversationContext { purpose, .. } => {
                    Ok(SessionOutcome::ConversationContextFetched {
                        purpose,
                        snapshot: ConversationContextSnapshot::default(),
                    })
                }
                SessionAction::PollSummaryJob => Ok(SessionOutcome::SummaryJobPolled { job: None }),
                SessionAction::ApplySessionSummary { cap, up_to_seq, .. } => {
                    let receipt = cap.consume_into_receipt();
                    Ok(SessionOutcome::SessionSummaryApplied {
                        receipt,
                        up_to_seq,
                        applied: true,
                    })
                }
                SessionAction::ReloadHarness { cap, harness, .. } => {
                    if let Some(err_msg) = g.fail_next_reload.take() {
                        let _ = cap.surrender();
                        return Err(DuplexError::Protocol(err_msg));
                    }
                    let receipt = cap.consume_into_receipt();
                    g.reloads += 1;
                    let clause_audio_cfg = harness.clause_audio_config();
                    let artifacts = HarnessReloadArtifacts {
                        harness,
                        clause_audio_cfg,
                        tool_filler_clips: vec![vec![0i16; 32]],
                        thinking_filler_clips: vec![vec![0i16; 32], vec![0i16; 32]],
                        prefix_revision: (g.reloads + 1) as u64,
                        backchannel_clip_count: 2,
                    };
                    Ok(SessionOutcome::HarnessReloaded { receipt, artifacts })
                }
            }
        })
    }

    fn runtime_stats(&self) -> LiveSessionRuntimeStats {
        self.state.lock().unwrap().stats
    }
}

fn make_chunk_output(state: P1aLiveState, event: Option<&str>) -> LiveP1aChunkOutput {
    LiveP1aChunkOutput {
        chunk_index: 1,
        turn_id: 1,
        turn_epoch: 0,
        state,
        event: event.map(ToString::to_string),
        flush_playback: false,
        text_delta: String::new(),
        audio_pcm_24k: None,
        audio_frame_count: 0,
        p_spk: 0.0,
        p_bc: 0.0,
        p_barge: 0.0,
        rms_db: -40.0,
        snr_db: 0.0,
        is_speech: false,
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
        acoustic_trace: AcousticTrace::default(),
    }
}

fn test_meta(tools_enabled: bool) -> P1aServerMetadata {
    P1aServerMetadata {
        model_name: "fake_session_host_model".into(),
        gates_name: "fake_gates.safetensors".into(),
        loop_depth: 1,
        barge_enc_dim: 2048,
        tau_speak: 0.5,
        tau_bc: 0.5,
        tau_barge: 0.6,
        run_spec: P1aRunSpec {
            speak_mode: SpeakMode::ClauseAudio,
            ..P1aRunSpec::default()
        },
        live_mic_conditioner_enabled: false,
        tools_enabled,
        tool_count: usize::from(tools_enabled),
    }
}

fn custom_harness(name: &str, first_clause: usize, clause_max: usize) -> Arc<ExecutionHarness> {
    let raw = json!({
        "name": name,
        "clause_audio": {
            "first_clause_max_chars": first_clause,
            "clause_max_chars": clause_max,
        }
    })
    .to_string();
    Arc::new(ExecutionHarness::from_json_str(&raw).expect("parse custom harness"))
}

// ============================================================================
// 1. Normal attach -> bidirectional audio / control / PlaybackGain -> clean IdleHost return
// ============================================================================

#[tokio::test]
async fn attach_session_flows_bidirectional_audio_control_playback_gain_and_returns_idle() {
    let mut speak_chunk = make_chunk_output(P1aLiveState::Speaking, Some("SPEAK_ONSET"));
    speak_chunk.text_delta = "你好呀".into();
    speak_chunk.audio_pcm_24k = Some(vec![0.25_f32; AUDIO_OUT_SAMPLES_PER_CHUNK]);
    speak_chunk.audio_frame_count = 2;

    let mut soft_duck_chunk = make_chunk_output(P1aLiveState::Speaking, None);
    soft_duck_chunk.audio_pcm_24k = Some(vec![0.15_f32; AUDIO_OUT_SAMPLES_PER_CHUNK]);
    soft_duck_chunk.playback_gain = Some(PlaybackGainDirective::SoftDuck {
        target_db: -18.0,
        ramp_ms: 20,
    });

    let mut barge_chunk = make_chunk_output(P1aLiveState::Listening, Some("YIELD_BARGE_IN"));
    barge_chunk.flush_playback = true;
    barge_chunk.playback_gain = Some(PlaybackGainDirective::RestoreUnity);

    let fake_port = Arc::new(FakeSessionPort::new([
        speak_chunk,
        soft_duck_chunk,
        barge_chunk,
    ]));
    let exec_runtime = Arc::new(ExecutionRuntime::default());
    let (host, host_task) = DuplexSessionHost::spawn(
        test_meta(false),
        Arc::clone(&fake_port) as Arc<dyn SessionPort>,
        exec_runtime,
        P1aHostServices::default(),
        None,
    )
    .unwrap();

    // Initially IdleHost.
    let idle0 = host.health_snapshot().await.unwrap();
    assert_eq!(idle0.state, HostLifecycleState::Idle);
    assert_eq!(idle0.active_connections, 0);
    assert_eq!(idle0.ws_epoch, 0);

    let (adapter, peer) = InMemoryChannelTransportAdapter::with_defaults();
    let attached = host
        .attach_session(Box::new(adapter), SessionAttachMeta::in_memory("test-1"))
        .await
        .unwrap();
    assert_eq!(attached.ws_epoch(), 1);
    assert_eq!(fake_port.reset_count(), 1);

    // Peer immediately receives Ready control frame with session_epoch == 1.
    let ready = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
        .await
        .expect("ready timeout")
        .expect("ready control");
    assert!(matches!(
        ready,
        P1aServerMessage::Ready {
            session_epoch: 1,
            ..
        }
    ));

    // Bidirectional control roundtrip: Ping -> Pong.
    peer.push_control(P1aClientControl::Ping {
        ts: Some(json!(1234)),
    });
    let pong = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
        .await
        .expect("pong timeout")
        .expect("pong control");
    assert_eq!(
        pong,
        P1aServerMessage::Pong {
            ts: Some(json!(1234))
        }
    );

    // Uplink chunk 1 (with media_ref_16k) -> SPEAK_ONSET telemetry + 24 kHz playback PCM.
    let pcm = vec![0.05_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    let media_ref = vec![0.02_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    peer.push_audio_chunk_with_media_ref(pcm.clone(), Some(media_ref), 160);
    let tel1 = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
        .await
        .expect("tel1 timeout")
        .expect("tel1 control");
    assert!(matches!(
        tel1,
        P1aServerMessage::Telemetry {
            event: Some(ref ev),
            ..
        } if ev == "SPEAK_ONSET"
    ));
    assert!(peer.playback_buffered_samples() >= AUDIO_OUT_SAMPLES_PER_CHUNK);

    // Uplink chunk 2 (without media_ref) -> SoftDuck PlaybackGain directive reaches transport!
    peer.push_audio_chunk(pcm.clone(), 320);
    let mut saw_soft_duck_ctrl = false;
    for _ in 0..4 {
        let msg = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
            .await
            .expect("chunk2 ctrl timeout")
            .expect("chunk2 ctrl");
        if matches!(msg, P1aServerMessage::PlaybackGain { .. }) {
            saw_soft_duck_ctrl = true;
            break;
        }
    }
    assert!(
        saw_soft_duck_ctrl,
        "PlaybackGain directive must flow through unified transport pump"
    );
    let gains = peer.drain_playback_gains();
    assert!(gains.iter().any(|g| matches!(
        g,
        PlaybackGainDirective::SoftDuck {
            target_db,
            ramp_ms: 20
        } if (*target_db - (-18.0)).abs() < 1e-4
    )));

    // Uplink chunk 3 -> YIELD_BARGE_IN triggers atomic flush_playback + RestoreUnity!
    let flushes_before = peer.flush_count();
    peer.push_audio_chunk(pcm, 480);
    let mut saw_barge_tel = false;
    for _ in 0..4 {
        let msg = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
            .await
            .expect("barge ctrl timeout")
            .expect("barge ctrl");
        if matches!(
            msg,
            P1aServerMessage::Telemetry {
                event: Some(ref ev),
                ..
            } if ev == "YIELD_BARGE_IN"
        ) {
            saw_barge_tel = true;
            break;
        }
    }
    assert!(saw_barge_tel);
    assert!(
        peer.flush_count() > flushes_before,
        "barge-in must invoke flush_playback"
    );
    assert_eq!(peer.playback_buffered_samples(), 0);
    assert_eq!(fake_port.observed_media_refs(), vec![true, false, false]);

    // Clean disconnect returns host back to IdleHost.
    peer.close();
    let report = tokio::time::timeout(Duration::from_secs(2), attached.wait())
        .await
        .expect("completion timeout")
        .unwrap();
    assert_eq!(report.ws_epoch, 1);
    assert_eq!(report.exit_reason, "transport_closed");
    assert_eq!(report.chunks_received, 3);
    assert!(report.flushes_executed >= 2);

    let idle1 = host.health_snapshot().await.unwrap();
    assert_eq!(idle1.state, HostLifecycleState::Idle);
    assert_eq!(idle1.active_connections, 0);
    assert_eq!(idle1.ws_epoch, 1);
    assert_eq!(idle1.session_stats.barge_in_total, 1);

    host.shutdown().await.unwrap();
    let returned_host = host_task.await.unwrap();
    assert_eq!(returned_host.active_connections(), 0);
    assert_eq!(returned_host.active_ws_epoch(), 1);
}

// ============================================================================
// 2. Atomic session takeover (`superseded`) with zero deadlock / zero overlap
// ============================================================================

#[tokio::test]
async fn attach_session_atomically_supersedes_active_session_and_activates_replacement() {
    let fake_port = Arc::new(FakeSessionPort::new([]));
    let (host, host_task) = DuplexSessionHost::spawn(
        test_meta(false),
        Arc::clone(&fake_port) as Arc<dyn SessionPort>,
        Arc::new(ExecutionRuntime::default()),
        P1aHostServices::default(),
        None,
    )
    .unwrap();

    // Attach session #1.
    let (adapter1, peer1) = InMemoryChannelTransportAdapter::with_defaults();
    let attached1 = host
        .attach_session(Box::new(adapter1), SessionAttachMeta::in_memory("sess-1"))
        .await
        .unwrap();
    assert_eq!(attached1.ws_epoch(), 1);
    let _ = tokio::time::timeout(Duration::from_secs(2), peer1.recv_control())
        .await
        .unwrap();

    let h_active1 = host.health_snapshot().await.unwrap();
    assert_eq!(h_active1.state, HostLifecycleState::Active);
    assert_eq!(h_active1.active_connections, 1);
    assert_eq!(h_active1.ws_epoch, 1);

    // Without closing session #1, attach session #2 -> atomic supersede inside single-owner actor!
    let (adapter2, peer2) = InMemoryChannelTransportAdapter::with_defaults();
    let attached2 = host
        .attach_session(Box::new(adapter2), SessionAttachMeta::in_memory("sess-2"))
        .await
        .unwrap();
    assert_eq!(attached2.ws_epoch(), 2);
    assert_eq!(fake_port.reset_count(), 2);

    // Session #1 MUST already be marked superseded and completed cleanly.
    assert!(
        peer1.is_superseded(),
        "old transport must receive CloseSuperseded"
    );
    let rep1 = tokio::time::timeout(Duration::from_secs(2), attached1.wait())
        .await
        .expect("sess1 completion timeout")
        .unwrap();
    assert_eq!(rep1.ws_epoch, 1);
    assert_eq!(rep1.exit_reason, "superseded");

    // Session #2 is live, receives Ready{session_epoch: 2}, and handles Ping/Pong cleanly.
    let ready2 = tokio::time::timeout(Duration::from_secs(2), peer2.recv_control())
        .await
        .expect("ready2 timeout")
        .expect("ready2");
    assert!(matches!(
        ready2,
        P1aServerMessage::Ready {
            session_epoch: 2,
            ..
        }
    ));
    peer2.push_control(P1aClientControl::Ping {
        ts: Some(json!(99)),
    });
    let pong2 = tokio::time::timeout(Duration::from_secs(2), peer2.recv_control())
        .await
        .expect("pong2 timeout")
        .expect("pong2");
    assert_eq!(
        pong2,
        P1aServerMessage::Pong {
            ts: Some(json!(99))
        }
    );

    // Host health strictly reports Active with active_connections == 1 (never 2!) and epoch 2.
    let h_active2 = host.health_snapshot().await.unwrap();
    assert_eq!(h_active2.state, HostLifecycleState::Active);
    assert_eq!(h_active2.active_connections, 1);
    assert_eq!(h_active2.ws_epoch, 2);

    // Close session #2 and verify return to IdleHost.
    peer2.close();
    let rep2 = tokio::time::timeout(Duration::from_secs(2), attached2.wait())
        .await
        .expect("sess2 completion timeout")
        .unwrap();
    assert_eq!(rep2.ws_epoch, 2);
    assert_eq!(rep2.exit_reason, "transport_closed");

    let h_idle = host.health_snapshot().await.unwrap();
    assert_eq!(h_idle.state, HostLifecycleState::Idle);
    assert_eq!(h_idle.active_connections, 0);
    assert_eq!(h_idle.ws_epoch, 2);

    host.shutdown().await.unwrap();
    let _ = host_task.await.unwrap();
}

// ============================================================================
// 3. Idle-only ReloadHarness: atomic reload in IdleHost, deterministic HostBusy in ActiveHost
// ============================================================================

#[tokio::test]
async fn reload_harness_is_strictly_idle_only_and_rejects_host_busy_without_polluting_active_session()
 {
    let fake_port = Arc::new(FakeSessionPort::new([]));
    let exec_runtime = Arc::new(ExecutionRuntime::default());
    let h_initial = ExecutionHarness::shared_default();
    let h_v2 = custom_harness("session-host-v2", 14, 28);
    let h_v3 = custom_harness("session-host-v3", 18, 36);
    assert_ne!(h_initial.fingerprint(), h_v2.fingerprint());
    assert_ne!(h_v2.fingerprint(), h_v3.fingerprint());

    let (host, host_task) = DuplexSessionHost::spawn(
        test_meta(true),
        Arc::clone(&fake_port) as Arc<dyn SessionPort>,
        Arc::clone(&exec_runtime),
        P1aHostServices::default(),
        None,
    )
    .unwrap();

    // 1. IdleHost -> ReloadHarness succeeds atomically and updates ExecutionRuntime + reload_count.
    let rel1 = host.reload_harness(Arc::clone(&h_v2)).await.unwrap();
    assert_eq!(rel1.snapshot.reload_count, 1);
    assert_eq!(rel1.snapshot.harness.fingerprint(), h_v2.fingerprint());
    assert_eq!(rel1.snapshot.first_clause_max_chars, 14);
    assert_eq!(rel1.snapshot.clause_max_chars, 28);
    assert_eq!(
        exec_runtime.snapshot().harness_fingerprint,
        h_v2.fingerprint()
    );
    assert_eq!(fake_port.reload_count(), 1);

    // 2. Worker reload failure while Idle rolls back cleanly without advancing reload_count.
    fake_port.set_fail_next_reload("simulated_worker_reload_fault");
    let err_fail = host
        .reload_harness(Arc::clone(&h_v3))
        .await
        .expect_err("expected WorkerFailed");
    assert!(matches!(err_fail, HostReloadError::WorkerFailed { .. }));
    let h_after_fail = host.health_snapshot().await.unwrap();
    assert_eq!(
        h_after_fail.harness.harness.fingerprint(),
        h_v2.fingerprint()
    );
    assert_eq!(h_after_fail.harness.reload_count, 1);
    assert_eq!(h_after_fail.harness.last_reload_status, "failed");
    assert_eq!(
        exec_runtime.snapshot().harness_fingerprint,
        h_v2.fingerprint()
    );

    // 3. Attach active session -> ReloadHarness MUST deterministically fail with HostBusy!
    let (adapter, peer) = InMemoryChannelTransportAdapter::with_defaults();
    let attached = host
        .attach_session(
            Box::new(adapter),
            SessionAttachMeta::in_memory("busy-check"),
        )
        .await
        .unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
        .await
        .unwrap();

    let busy_err = host
        .reload_harness(Arc::clone(&h_v3))
        .await
        .expect_err("reload during active session must return HostBusy");
    match busy_err {
        HostReloadError::HostBusy {
            active_connections,
            snapshot,
            ..
        } => {
            assert_eq!(active_connections, 1);
            assert_eq!(snapshot.harness.fingerprint(), h_v2.fingerprint());
            assert_eq!(snapshot.reload_count, 1);
            assert_eq!(snapshot.last_reload_status, "rejected_busy");
        }
        other => panic!("expected HostBusy, got {other:?}"),
    }
    // ExecutionRuntime and active session stay completely undisturbed on h_v2!
    assert_eq!(
        exec_runtime.snapshot().harness_fingerprint,
        h_v2.fingerprint()
    );
    assert_eq!(fake_port.reload_count(), 1);
    peer.push_control(P1aClientControl::Ping {
        ts: Some(json!(77)),
    });
    let pong = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
        .await
        .expect("active session must stay healthy after rejected reload")
        .expect("pong");
    assert_eq!(
        pong,
        P1aServerMessage::Pong {
            ts: Some(json!(77))
        }
    );

    // 4. Close active session -> returns to IdleHost -> ReloadHarness succeeds to h_v3!
    peer.close();
    let _ = attached.wait().await.unwrap();
    let rel2 = host.reload_harness(Arc::clone(&h_v3)).await.unwrap();
    assert_eq!(rel2.snapshot.reload_count, 2);
    assert_eq!(rel2.snapshot.harness.fingerprint(), h_v3.fingerprint());
    assert_eq!(rel2.snapshot.last_reload_status, "reloaded");
    assert_eq!(
        exec_runtime.snapshot().harness_fingerprint,
        h_v3.fingerprint()
    );
    assert_eq!(fake_port.reload_count(), 2);

    host.shutdown().await.unwrap();
    let _ = host_task.await.unwrap();
}

// ============================================================================
// 4. Full-lifecycle HealthSnapshot consistency across Idle / Active / Takeover / Reload / Exit
// ============================================================================

#[tokio::test]
async fn health_snapshot_remains_atomically_consistent_across_full_host_lifecycle() {
    let fake_port = Arc::new(FakeSessionPort::new([]));
    let exec_runtime = Arc::new(ExecutionRuntime::default());
    let h_v2 = custom_harness("lifecycle-v2", 12, 24);
    let (host, host_task) = DuplexSessionHost::spawn(
        test_meta(false),
        Arc::clone(&fake_port) as Arc<dyn SessionPort>,
        Arc::clone(&exec_runtime),
        P1aHostServices::default(),
        None,
    )
    .unwrap();

    // Stage 1: Initial Idle
    let s0 = host.health_snapshot().await.unwrap();
    assert_eq!(s0.state, HostLifecycleState::Idle);
    assert_eq!(s0.active_connections, 0);
    assert_eq!(s0.ws_epoch, 0);
    assert_eq!(s0.harness.reload_count, 0);
    assert_eq!(s0.pending_announcements, 0);

    // Stage 2: Active session #1
    let (a1, p1) = InMemoryChannelTransportAdapter::with_defaults();
    let att1 = host
        .attach_session(Box::new(a1), SessionAttachMeta::in_memory("life-1"))
        .await
        .unwrap();
    let _ = p1.recv_control().await;
    let s1 = host.health_snapshot().await.unwrap();
    assert_eq!(s1.state, HostLifecycleState::Active);
    assert_eq!(s1.active_connections, 1);
    assert_eq!(s1.ws_epoch, 1);
    assert_eq!(s1.exec.bound_ws_epoch, 1);

    // Stage 3: Superseded by session #2
    let (a2, p2) = InMemoryChannelTransportAdapter::with_defaults();
    let att2 = host
        .attach_session(Box::new(a2), SessionAttachMeta::in_memory("life-2"))
        .await
        .unwrap();
    let _ = att1.wait().await.unwrap();
    let _ = p2.recv_control().await;
    let s2 = host.health_snapshot().await.unwrap();
    assert_eq!(s2.state, HostLifecycleState::Active);
    assert_eq!(s2.active_connections, 1);
    assert_eq!(s2.ws_epoch, 2);
    assert_eq!(s2.exec.bound_ws_epoch, 2);

    // Stage 4: Disconnect -> Idle -> Reload
    p2.close();
    let _ = att2.wait().await.unwrap();
    let s3 = host.health_snapshot().await.unwrap();
    assert_eq!(s3.state, HostLifecycleState::Idle);
    assert_eq!(s3.active_connections, 0);
    assert_eq!(s3.ws_epoch, 2);

    let _ = host.reload_harness(Arc::clone(&h_v2)).await.unwrap();
    let s4 = host.health_snapshot().await.unwrap();
    assert_eq!(s4.state, HostLifecycleState::Idle);
    assert_eq!(s4.harness.reload_count, 1);
    assert_eq!(s4.harness.harness.fingerprint(), h_v2.fingerprint());
    assert_eq!(s4.exec.harness_fingerprint, h_v2.fingerprint());

    // Stage 5: Shutdown -> subsequent health_snapshot cleanly reports closed host.
    host.shutdown().await.unwrap();
    let idle_host = host_task.await.unwrap();
    assert_eq!(idle_host.active_connections(), 0);
    assert_eq!(idle_host.active_ws_epoch(), 2);
    assert!(host.health_snapshot().await.is_err());
}

// ============================================================================
// 5. Graceful Shutdown cancels active session AND running ExecutionRuntime background work
// ============================================================================

#[tokio::test]
async fn shutdown_gracefully_cancels_active_session_and_running_background_jobs() {
    let mut registry = ToolRegistry::with_builtins();
    registry.register(Arc::new(AsyncToolExecutor::new(
        ToolSpec {
            name: "slow_bg_probe".into(),
            description: "blocks 30s unless cancelled by host shutdown".into(),
            parameters_schema: json!({"type": "object"}),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Background,
        },
        |_args| async move {
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok("should_be_cancelled".to_string())
        },
    )));
    let exec_runtime = Arc::new(
        ExecutionRuntime::builder()
            .registry(Arc::new(registry))
            .build()
            .unwrap(),
    );

    let mut trigger_chunk = make_chunk_output(P1aLiveState::Listening, Some("TOOL_CALL_DETECTED"));
    trigger_chunk.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "call_bg_shutdown_1".into(),
        turn_id: 1,
        turn_epoch: 0,
        user_text: "帮我查一下后台任务".into(),
        call: ParsedToolCall {
            name: "slow_bg_probe".into(),
            arguments: Default::default(),
            raw_xml: "<tool_call><function=slow_bg_probe></function></tool_call>".into(),
        },
    });
    let fake_port = Arc::new(FakeSessionPort::new([trigger_chunk]));

    let (host, host_task) = DuplexSessionHost::spawn(
        test_meta(true),
        Arc::clone(&fake_port) as Arc<dyn SessionPort>,
        Arc::clone(&exec_runtime),
        P1aHostServices::default(),
        None,
    )
    .unwrap();

    let (adapter, peer) = InMemoryChannelTransportAdapter::with_defaults();
    let attached = host
        .attach_session(
            Box::new(adapter),
            SessionAttachMeta::in_memory("shutdown-bg"),
        )
        .await
        .unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
        .await
        .unwrap();

    // Trigger the background job via uplink audio chunk.
    peer.push_audio_chunk(vec![0.1_f32; AUDIO_IN_SAMPLES_PER_CHUNK], 160);
    let mut saw_running = false;
    for _ in 0..8 {
        let msg = tokio::time::timeout(Duration::from_secs(2), peer.recv_control())
            .await
            .expect("bg running timeout")
            .expect("bg running msg");
        if matches!(
            msg,
            P1aServerMessage::BackgroundTaskEvent {
                status: AsyncTaskStatus::Running,
                ..
            }
        ) {
            saw_running = true;
            break;
        }
    }
    assert!(
        saw_running,
        "expected background job to enter Running state"
    );
    assert_eq!(exec_runtime.snapshot().active_background_jobs, 1);

    // Trigger Shutdown while session and background job are both active.
    host.shutdown().await.unwrap();
    let report = tokio::time::timeout(Duration::from_secs(2), attached.wait())
        .await
        .expect("shutdown session completion timeout")
        .unwrap();
    assert_eq!(report.exit_reason, "shutdown_signal");
    assert!(report.flushes_executed >= 1);

    let idle_host = host_task.await.unwrap();
    assert_eq!(idle_host.active_connections(), 0);
    assert_eq!(
        exec_runtime.snapshot().active_background_jobs,
        0,
        "shutdown must cancel all running background jobs in ExecutionRuntime"
    );
    assert_eq!(exec_runtime.snapshot().active_foreground_jobs, 0);
    // Keep ClauseAudioConfig imported check clean.
    let _ = ClauseAudioConfig::default();
}
