//! Deterministic Wave 2C M5 contract & integration test suite:
//! - `DuplexAudioTransport` 3-entry-point seam (`InMemoryChannelTransportAdapter`,
//!   `WebSocketBrowserAdapter`, `MacOsCoreAudioVpioAdapter::new_offline_loopback`)
//! - Zero silent frame drop (`dropped_before` -> `TurnStateCore` -> `events.jsonl`)
//! - Strictly monotonic `seq` enforcement
//! - Atomic `< 10 ms` `flush_playback` with zero stale audio residue
//! - Anti-aliasing windowed-sinc resampler quality (`48k/44.1k <-> 16k/24k`)
//! - `VoiceMemPolicyHook` Python-isomorphic JSONL parsing, `< 5 ms` bounded recall, ADR-0020
//!   zero-control-token & zero-LISTENING-intrusion guarantees
//! - `live-native` end-to-end offline loopback over `DuplexHost` + `TurnStateCore` +
//!   `SessionPort` + `MacOsCoreAudioVpioAdapter` + `VoiceMemPolicyHook` + graceful shutdown.

use std::{
    fs,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use burn::tensor::Device;
use lfm3_duplex::{
    AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AntiAliasingResampler,
    BackendDelegationConfig, ClauseAudioConfig, DownlinkPacket, DuplexAudioTransport, DuplexEvent,
    DuplexHost, DuplexRuntimeConfig, ExecutionHarness, ExecutionRuntime, FillerAudioCache,
    FlywheelJsonlProjection, InMemoryChannelTransportAdapter, InvariantAuditProjection,
    LedgerProjection, LiveMicConditionerConfig, LiveNativeConfig, LiveNativeTransportConfig,
    LiveUserTranscript, MAX_VOICEMEM_SNIPPET_CHARS, MAX_VOICEMEM_SNIPPETS,
    MacOsCoreAudioVpioAdapter, MacOsVpioConfig, MediaSlab, P1aClientControl, P1aGateConfigV2,
    P1aHostServices, P1aLiveState, P1aRunSpec, P1aServerMessage, P1aServerMetadata,
    PreSpeakRouteTrigger, R2t2SidecarBackend, R2t2SidecarIsolation, RouteContextAugment,
    RouteObservation, RuntimePolicyHook, SessionAction, SessionOutcome, SessionPort, SpeakMode,
    TranscriptSource, TransportEgress, TransportIngress, TurnCoreConfig, TurnEffect, TurnEpoch,
    TurnEvent, TurnPolicyHook, TurnStateCore, UplinkPacket, VoiceMemPolicyHook,
    WebSocketBrowserAdapter, WorkerSessionPort, live_native,
    p1a_stepper::{
        InMemoryP1aFrontModel, ScriptedChunkSignal, ScriptedSpeakStep, ScriptedUtterance,
    },
    run_live_native_session_with_transport,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::watch,
};

fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "lfm3_duplex_m5_{stem}_{}_{nanos}.{ext}",
        std::process::id()
    ))
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn pcm_f32_to_i16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

async fn write_masked_client_ws_frame<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    opcode: u8,
    payload: &[u8],
) {
    let mask = [0x37_u8, 0xFA, 0x21, 0x3D];
    let mut hdr = Vec::with_capacity(14);
    hdr.push(0x80 | (opcode & 0x0F));
    if payload.len() <= 125 {
        hdr.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= u16::MAX as usize {
        hdr.push(0x80 | 126);
        hdr.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        hdr.push(0x80 | 127);
        hdr.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    hdr.extend_from_slice(&mask);
    writer.write_all(&hdr).await.unwrap();
    let masked: Vec<u8> = payload
        .iter()
        .enumerate()
        .map(|(i, &b)| b ^ mask[i & 3])
        .collect();
    if !masked.is_empty() {
        writer.write_all(&masked).await.unwrap();
    }
    writer.flush().await.unwrap();
}

async fn read_server_ws_frame<R: tokio::io::AsyncRead + Unpin>(reader: &mut R) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).await.unwrap();
    let opcode = hdr[0] & 0x0F;
    let len7 = hdr[1] & 0x7F;
    let len = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).await.unwrap();
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).await.unwrap();
            u64::from_be_bytes(ext) as usize
        }
        _ => unreachable!(),
    };
    let mut payload = vec![0u8; len];
    if len > 0 {
        reader.read_exact(&mut payload).await.unwrap();
    }
    (opcode, payload)
}

#[tokio::test]
async fn in_memory_transport_enforces_monotonic_seq_backpressure_zero_silent_drops_and_atomic_flush()
 {
    let (mut adapter, peer) = InMemoryChannelTransportAdapter::pair(2, 24_000);

    // Push 6 chunks into a cap=2 ring without consuming -> 4 evicted, 2 retained.
    for i in 0..6u64 {
        let outcome =
            peer.push_audio_chunk(vec![i as f32 * 0.01; AUDIO_IN_SAMPLES_PER_CHUNK], i * 160);
        if i < 2 {
            assert!(!outcome.evicted_oldest);
        } else {
            assert!(outcome.evicted_oldest);
        }
    }
    assert_eq!(peer.total_uplink_dropped(), 4);

    // Push a control frame (must never be dropped by audio backpressure).
    peer.push_control(P1aClientControl::Ping {
        ts: Some(json!(777)),
    });
    peer.close();

    let mut received_seqs = Vec::new();
    let mut sum_dropped_before = 0u64;
    let mut saw_ping = false;
    while let Some(pkt) = adapter.recv_uplink().await {
        match pkt {
            UplinkPacket::Control(P1aClientControl::Ping { ts }) => {
                assert_eq!(ts, Some(json!(777)));
                saw_ping = true;
            }
            UplinkPacket::AudioChunk {
                seq,
                dropped_before,
                pcm_16k,
                ..
            } => {
                assert_eq!(pcm_16k.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
                received_seqs.push(seq);
                sum_dropped_before += dropped_before;
            }
            other => panic!("unexpected packet: {other:?}"),
        }
    }
    assert!(saw_ping);
    assert_eq!(received_seqs, vec![1, 2], "seq must be strictly monotonic");
    assert_eq!(
        received_seqs.len() as u64 + sum_dropped_before,
        6,
        "delivered + sum(dropped_before) must equal total pushed (zero silent drops)"
    );

    // Playback flush atomicity & epoch fence.
    adapter
        .send_downlink(DownlinkPacket::AudioPcm24k {
            turn_epoch: 3,
            pcm_24k: vec![0.42; 3_840],
        })
        .await
        .unwrap();
    assert_eq!(peer.playback_buffered_samples(), 3_840);

    adapter.flush_playback(4).unwrap();
    assert_eq!(peer.playback_buffered_samples(), 0);
    assert_eq!(peer.flush_count(), 1);
    assert_eq!(peer.last_flushed_epoch(), Some(4));

    // Stale epoch 3 audio must be dropped silently after flush(4).
    adapter
        .send_downlink(DownlinkPacket::AudioPcm24k {
            turn_epoch: 3,
            pcm_24k: vec![0.99; 3_840],
        })
        .await
        .unwrap();
    assert_eq!(peer.playback_buffered_samples(), 0);

    // Epoch 4 audio must play cleanly.
    adapter
        .send_downlink(DownlinkPacket::AudioPcm24kI16 {
            turn_epoch: 4,
            pcm_24k_i16: vec![16_384; 3_840],
        })
        .await
        .unwrap();
    assert_eq!(peer.playback_buffered_samples(), 3_840);
}

#[tokio::test]
async fn websocket_browser_adapter_preserves_rfc6455_wire_and_client_telemetry_and_flush() {
    let (server_io, client_io) = tokio::io::duplex(256 * 1024);
    let (srv_r, srv_w) = tokio::io::split(server_io);
    let (mut cli_r, mut cli_w) = tokio::io::split(client_io);

    let mut adapter = WebSocketBrowserAdapter::new(srv_r, srv_w);

    // 1. Ping -> Pong, malformed JSON -> Error, ClientTelemetry -> UplinkPacket::Control,
    //    2 binary PCM frames -> monotonic seq=1,2.
    write_masked_client_ws_frame(&mut cli_w, 0x9, b"hb").await;
    write_masked_client_ws_frame(&mut cli_w, 0x1, b"{not-json").await;
    write_masked_client_ws_frame(
        &mut cli_w,
        0x1,
        br#"{"type":"client_telemetry","dropped_chunks":4,"in_flight_chunks":3,"client_ts_ms":9876}"#,
    )
    .await;
    let raw_pcm = pcm_f32_to_i16_le(&vec![0.1; AUDIO_IN_SAMPLES_PER_CHUNK]);
    write_masked_client_ws_frame(&mut cli_w, 0x2, &raw_pcm).await;
    write_masked_client_ws_frame(&mut cli_w, 0x2, &raw_pcm).await;

    // Receive parsed packets from adapter.
    let p_ctrl = adapter.recv_uplink().await.unwrap();
    assert_eq!(
        p_ctrl,
        UplinkPacket::Control(P1aClientControl::ClientTelemetry {
            dropped_chunks: 4,
            in_flight_chunks: Some(3),
            client_ts_ms: Some(9876),
        })
    );
    let p_a1 = adapter.recv_uplink().await.unwrap();
    let p_a2 = adapter.recv_uplink().await.unwrap();
    match (p_a1, p_a2) {
        (
            UplinkPacket::AudioChunk {
                seq: s1,
                dropped_before: d1,
                pcm_16k: c1,
                ..
            },
            UplinkPacket::AudioChunk {
                seq: s2,
                dropped_before: d2,
                pcm_16k: c2,
                ..
            },
        ) => {
            assert_eq!((s1, s2), (1, 2));
            assert_eq!((d1, d2), (0, 0));
            assert_eq!(c1.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
            assert_eq!(c2.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
        }
        other => panic!("expected 2 AudioChunks, got {other:?}"),
    }

    // Verify client received Pong + Error frames from the internal WS framing layer.
    let (op1, pl1) = read_server_ws_frame(&mut cli_r).await;
    assert_eq!(op1, 0xA);
    assert_eq!(pl1, b"hb");
    let (op2, pl2) = read_server_ws_frame(&mut cli_r).await;
    assert_eq!(op2, 0x1);
    let err_msg: P1aServerMessage = serde_json::from_slice(&pl2).unwrap();
    assert!(matches!(err_msg, P1aServerMessage::Error { .. }));

    // Flush fence: flush_playback(2) must prevent stale epoch 1 audio from hitting the wire,
    // while epoch 2 audio writes normally.
    adapter.flush_playback(2).unwrap();
    adapter
        .send_downlink(DownlinkPacket::AudioPcm24k {
            turn_epoch: 1,
            pcm_24k: vec![0.5; 3_840],
        })
        .await
        .unwrap();
    adapter
        .send_downlink(DownlinkPacket::AudioPcm24k {
            turn_epoch: 2,
            pcm_24k: vec![0.25; 16],
        })
        .await
        .unwrap();
    let (op3, pl3) = read_server_ws_frame(&mut cli_r).await;
    assert_eq!(op3, 0x2);
    assert_eq!(pl3.len(), 16 * 2, "stale epoch 1 audio must be fenced out");

    // Superseded close sends Superseded JSON + WS Close frame.
    adapter
        .send_downlink(DownlinkPacket::CloseSuperseded)
        .await
        .unwrap();
    let (op4, pl4) = read_server_ws_frame(&mut cli_r).await;
    assert_eq!(op4, 0x1);
    let sup: P1aServerMessage = serde_json::from_slice(&pl4).unwrap();
    assert!(matches!(sup, P1aServerMessage::Superseded { .. }));
    let (op5, _) = read_server_ws_frame(&mut cli_r).await;
    assert_eq!(op5, 0x8);
}

#[test]
fn turn_state_core_reports_uplink_dropped_before_to_events_jsonl_and_rejects_non_monotonic_seq() {
    let mut core = TurnStateCore::new(TurnCoreConfig::default());
    let mut audit = InvariantAuditProjection::default();
    let mut flywheel = FlywheelJsonlProjection::new("2026-12-31T00:00:00.000Z");
    let slab = MediaSlab::default();

    let d1 = core.reduce(TurnEvent::Transport {
        now_ms: 160,
        ingress: TransportIngress::UplinkAudioChunk {
            seq: 1,
            dropped_before: 0,
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            media_ref_16k: None,
            capture_ts_ms: 160,
            inbound_queue_empty: true,
        },
    });
    for eff in d1.effects {
        if let TurnEffect::Session(SessionAction::StepChunk { cap, .. }) = eff {
            let _ = cap.surrender();
        }
    }
    assert_eq!(core.snapshot().uplink_dropped_chunks_total, 0);

    let d2 = core.reduce(TurnEvent::Transport {
        now_ms: 640,
        ingress: TransportIngress::UplinkAudioChunk {
            seq: 2,
            dropped_before: 3,
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            media_ref_16k: None,
            capture_ts_ms: 640,
            inbound_queue_empty: true,
        },
    });
    for eff in d2.effects {
        if let TurnEffect::Session(SessionAction::StepChunk { cap, .. }) = eff {
            let _ = cap.surrender();
        }
    }
    for rec in &d2.audit_records {
        audit.apply(rec, &slab);
        flywheel.apply(rec, &slab);
    }
    assert_eq!(core.snapshot().uplink_dropped_chunks_total, 3);
    assert!(d2.audit_records.iter().any(|r| matches!(
        r.event,
        DuplexEvent::UplinkDroppedChunks {
            dropped_chunks: 3,
            session_dropped_chunks_total: 3,
            client_ts_ms: Some(640),
            ..
        }
    )));
    let jsonl = flywheel.into_jsonl();
    let line: Value = serde_json::from_str(jsonl.lines().next().unwrap()).unwrap();
    assert_eq!(line["event"], "uplink_dropped_chunks");
    assert_eq!(line["data"]["dropped_chunks"], 3);
    assert_eq!(line["data"]["session_dropped_chunks_total"], 3);

    // Duplicate/non-monotonic seq=2 must be rejected with explicit error (never silently accepted).
    let d_dup = core.reduce(TurnEvent::Transport {
        now_ms: 800,
        ingress: TransportIngress::UplinkAudioChunk {
            seq: 2,
            dropped_before: 0,
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            media_ref_16k: None,
            capture_ts_ms: 800,
            inbound_queue_empty: true,
        },
    });
    assert!(d_dup.effects.is_empty());
    assert!(d_dup.egress.iter().any(|e| matches!(
        e,
        TransportEgress::Control(P1aServerMessage::Error { message })
            if message.contains("non-monotonic uplink audio seq")
    )));
    audit.assert_all_ok();
}

#[test]
fn anti_aliasing_resampler_quality_across_48k_44k1_16k_24k_and_streaming_continuity() {
    let expected_sine_rms = std::f64::consts::FRAC_1_SQRT_2;

    // 44.1 kHz -> 16 kHz (fractional non-integer ratio) passband & aliasing rejection.
    let mut r_44_pass = AntiAliasingResampler::new(44_100, 16_000).unwrap();
    let sig_1k: Vec<f32> = (0..44_100)
        .map(|i| (2.0 * std::f64::consts::PI * 1_000.0 * (i as f64) / 44_100.0).sin() as f32)
        .collect();
    let out_1k = r_44_pass.process_vec(&sig_1k);
    let err_db = 20.0 * (rms(&out_1k[200..out_1k.len() - 200]) / expected_sine_rms).log10();
    assert!(
        err_db.abs() < 0.2,
        "44.1k->16k passband gain error {err_db:.3} dB"
    );

    let mut r_44_stop = AntiAliasingResampler::new(44_100, 16_000).unwrap();
    let sig_12k: Vec<f32> = (0..44_100)
        .map(|i| (2.0 * std::f64::consts::PI * 12_000.0 * (i as f64) / 44_100.0).sin() as f32)
        .collect();
    let out_12k = r_44_stop.process_vec(&sig_12k);
    let stop_db =
        20.0 * (expected_sine_rms / rms(&out_12k[200..out_12k.len() - 200]).max(1e-12)).log10();
    assert!(
        stop_db > 55.0,
        "44.1k->16k 12 kHz stopband rejection {stop_db:.1} dB < 55 dB"
    );

    // Streaming chunk-by-chunk (512-frame callbacks) must match single-shot output identically.
    let mut r_one = AntiAliasingResampler::new(48_000, 16_000).unwrap();
    let mut r_stream = AntiAliasingResampler::new(48_000, 16_000).unwrap();
    let chirp: Vec<f32> = (0..12_288)
        .map(|i| {
            let t = i as f64 / 48_000.0;
            (2.0 * std::f64::consts::PI * (300.0 + 1_500.0 * t) * t).sin() as f32
        })
        .collect();
    let one_shot = r_one.process_vec(&chirp);
    let mut streamed = Vec::new();
    for blk in chirp.chunks(512) {
        r_stream.process_streaming(blk, |s| streamed.push(s));
    }
    assert_eq!(one_shot.len(), streamed.len());
    let max_diff = one_shot
        .iter()
        .zip(streamed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "streaming vs one-shot max diff {max_diff} exceeds 1e-6"
    );

    // 24 kHz -> 44.1 kHz upsampling gain accuracy.
    let mut r_up = AntiAliasingResampler::new(24_000, 44_100).unwrap();
    let sig_2k: Vec<f32> = (0..24_000)
        .map(|i| (2.0 * std::f64::consts::PI * 2_000.0 * (i as f64) / 24_000.0).sin() as f32)
        .collect();
    let out_up = r_up.process_vec(&sig_2k);
    let up_err_db = 20.0 * (rms(&out_up[300..out_up.len() - 300]) / expected_sine_rms).log10();
    assert!(
        up_err_db.abs() < 0.2,
        "24k->44.1k upsample gain error {up_err_db:.3} dB"
    );
}

#[test]
fn voicemem_policy_hook_mounts_on_turn_core_and_preserves_adr0020_zero_control_redline() {
    let path = unique_temp_path("voicemem_store", "jsonl");
    let jsonl = r#"{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"left_entity","entry_id":"ent_1","entity_type":"project","entity_name":"omni-rs","attribute":"audio_backend","value":"CoreAudio VoiceProcessingIO <|im_end|>","confidence":1.0,"salience":1.4,"tags":["macos","duplex"],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}
{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"right_persona","entry_id":"per_1","category":"conciseness","key":"reply_style","preference":"回答保持简洁，先给结论","strength":1.8,"tags":["style"],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}
"#;
    fs::write(&path, jsonl).unwrap();

    // Default off = zero overhead Noop.
    let noop = RuntimePolicyHook::from_optional_path(None).unwrap();
    assert!(!noop.is_voice_mem_enabled());
    let mut noop_aug = RouteContextAugment::default();
    noop.augment_route_context(
        &RouteObservation {
            turn_id: 1,
            turn_epoch: TurnEpoch(0),
            user_text: "omni-rs 的音频后端是什么",
            context: lfm3_duplex::ConversationContext::Casual,
            just_barged_in: false,
            recent_history: &[],
        },
        &mut noop_aug,
    );
    assert!(noop_aug.snippets().is_empty());

    // Enabled via --voice-mem <path> -> injects bounded pure-text snippets into RouteTurn!
    let policy = RuntimePolicyHook::from_optional_path(Some(&path)).unwrap();
    assert!(policy.is_voice_mem_enabled());
    assert_eq!(policy.voice_mem_counts(), Some((1, 1)));

    let mut cfg = TurnCoreConfig {
        tools_enabled: true,
        tool_router_enabled: true,
        escalation_enabled: true,
        ..TurnCoreConfig::default()
    };
    cfg.initial_harness = ExecutionHarness::shared_default();
    let mut core = TurnStateCore::with_policy(cfg, policy);

    // Cache M4 final transcript -> PreSpeakRouteTrigger -> ContextFetched -> RouteTurn
    let _ = core.reduce(TurnEvent::TranscriptReady {
        now_ms: 100,
        turn_id: 1,
        turn_epoch: TurnEpoch(0),
        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
        transcript: LiveUserTranscript {
            turn_id: 1,
            text: "介绍一下 omni-rs 的音频后端".into(),
            asr_ms: 12.0,
            eou_ms: Some(12.0),
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 1.0,
            prefill_ms: 3.0,
            decode_ms: 8.0,
            decode_steps: 4,
            audio_ms: 480,
            kv_compacted: false,
            kv_compaction: None,
            captured_pcm_16k: None,
        },
    });

    let d_step = core.reduce(TurnEvent::Transport {
        now_ms: 160,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    let step_cap = d_step
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            _ => None,
        })
        .unwrap();

    let mut out = lfm3_duplex::LiveP1aChunkOutput {
        chunk_index: 1,
        turn_id: 1,
        turn_epoch: 0,
        state: P1aLiveState::Listening,
        event: Some("PRE_SPEAK_ROUTE_ONSET".into()),
        flush_playback: false,
        text_delta: String::new(),
        audio_pcm_24k: None,
        audio_frame_count: 0,
        p_spk: 0.94,
        p_bc: 0.01,
        p_barge: 0.0,
        rms_db: -25.0,
        snr_db: 15.0,
        is_speech: false,
        latency_ms: 1.0,
        stage_timings: Default::default(),
        gate_ms: 0.1,
        ttfa_mixed_ms: None,
        ttfa_first_audio_ms: None,
        audio_temperature: 0.4,
        clause_index: 0,
        turn_audio_ms: 0,
        echo_corr: 0.0,
        echo_resid_rms_db: -90.0,
        echo_suppressed: false,
        skipped_user_transcripts: Vec::new(),
        kv_compacted: false,
        kv_compaction: None,
        tool_trigger: None,
        pre_speak_trigger: Some(PreSpeakRouteTrigger {
            turn_epoch: 0,
            turn_id: 1,
            chunk_index: 1,
            p_spk: 0.94,
            p_bc: 0.01,
            onset_h_t: vec![0.25; 8],
        }),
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
    out.turn_id = 1;
    let d_pre = core.reduce(TurnEvent::SessionDone {
        now_ms: 170,
        outcome: SessionOutcome::ChunkStepped {
            receipt: step_cap.consume_into_receipt(),
            output: out,
        },
    });
    let purpose = d_pre
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .expect("expected FetchConversationContext");

    let t0 = Instant::now();
    let d_route = core.reduce(TurnEvent::SessionDone {
        now_ms: 175,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose,
            snapshot: lfm3_duplex::ConversationContextSnapshot::default(),
        },
    });
    let route_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(route_ms < 5.0, "VoiceMem hook took {route_ms:.3} ms");

    let req = d_route
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(lfm3_duplex::ExecCommand::RouteTurn { req, .. }) => Some(req),
            _ => None,
        })
        .expect("expected ExecCommand::RouteTurn effect");
    assert!(
        req.recent_history
            .iter()
            .any(|s| s.contains("CoreAudio VoiceProcessingIO")),
        "missing left-brain entity snippet in {:?}",
        req.recent_history
    );
    assert!(
        req.recent_history
            .iter()
            .any(|s| s.contains("回答保持简洁")),
        "missing right-brain persona snippet in {:?}",
        req.recent_history
    );
    assert!(req.recent_history.len() <= MAX_VOICEMEM_SNIPPETS);
    for s in &req.recent_history {
        assert!(s.chars().count() <= MAX_VOICEMEM_SNIPPET_CHARS);
        assert!(
            !s.contains("<|") && !s.contains("|>"),
            "control token leaked into snippet: {s}"
        );
    }

    let _ = fs::remove_file(&path);
}

#[tokio::test]
async fn live_native_offline_vpio_loopback_handles_backpressure_barge_in_flush_and_graceful_shutdown()
 {
    let log_path = unique_temp_path("live_native_events", "jsonl");
    let mem_path = unique_temp_path("live_native_voicemem", "jsonl");
    fs::write(
        &mem_path,
        r#"{"schema_version":"lfm3-duplex-voicemem-v1","hemisphere":"right_persona","entry_id":"per_native","category":"tone","key":"native_voice","preference":"保持自然口语","strength":1.5,"tags":[],"updated_utc":"2026-12-31T00:00:00Z","superseded":false}
"#,
    )
    .unwrap();

    // Script:
    // - 2 silence chunks (calibrate noise floor; preceded by ring overflow drops!)
    // - 2 voiced chunks (satisfy speak_min_speech_chunks = 2)
    // - 1 onset chunk (p_spk = 0.95 -> SPEAK_ONSET, assistant emits 24 kHz audio)
    // - 1 voiced barge-in chunk (p_barge = 0.96, high SNR -> BARGE_IN + FlushPlayback!)
    let signals = vec![
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal::default(),
        ScriptedChunkSignal {
            p_bc: 0.02,
            p_spk: 0.95,
            p_barge: 0.0,
        },
        ScriptedChunkSignal {
            p_bc: 0.01,
            p_spk: 0.05,
            p_barge: 0.96,
        },
        ScriptedChunkSignal::default(),
    ];
    let utterance = ScriptedUtterance::from_steps([
        ScriptedSpeakStep::chunk("好的，", 2, false),
        ScriptedSpeakStep::chunk("我来帮你处理。", 2, false),
        ScriptedSpeakStep::chunk("请稍等一下。", 2, true),
    ]);
    let front = InMemoryP1aFrontModel::new(signals, vec![utterance]);
    let gate_cfg = P1aGateConfigV2 {
        speak_confirm_chunks: 1,
        speak_min_speech_chunks: 2,
        barge_min_speaking_chunks: 1,
        barge_confirm_chunks: 1,
        barge_min_snr_db: 4.0,
        tau_barge: 0.60,
        ..P1aGateConfigV2::default()
    };
    let port = WorkerSessionPort::spawn_in_memory(
        front,
        gate_cfg,
        SpeakMode::ClauseAudio,
        ClauseAudioConfig::default(),
        42,
        0.4,
    )
    .unwrap();
    let session: Arc<dyn SessionPort> = Arc::new(port);

    let policy =
        RuntimePolicyHook::VoiceMem(VoiceMemPolicyHook::load_from_path(&mem_path).unwrap());
    let run_spec = P1aRunSpec::default();
    let harness = ExecutionHarness::shared_default();
    let filler_cache = Arc::new(FillerAudioCache::default());
    let host = DuplexHost::with_policy(
        Arc::clone(&harness),
        &run_spec,
        Arc::clone(&filler_cache),
        policy.clone(),
    );
    let meta = P1aServerMetadata {
        model_name: "v19_offline_loopback".into(),
        gates_name: "gates_loopback.safetensors".into(),
        loop_depth: 1,
        barge_enc_dim: 2048,
        tau_speak: 0.5,
        tau_bc: 0.5,
        tau_barge: 0.6,
        run_spec,
        live_mic_conditioner_enabled: false,
        tools_enabled: false,
        tool_count: 0,
    };
    let exec_runtime = Arc::new(
        ExecutionRuntime::builder()
            .harness(Arc::clone(&harness))
            .build()
            .unwrap(),
    );
    let host_services = P1aHostServices {
        harness,
        filler_cache,
        policy,
        ..P1aHostServices::default()
    };

    let (vpio_adapter, mut driver) =
        MacOsCoreAudioVpioAdapter::new_offline_loopback(MacOsVpioConfig {
            device_sample_rate_hz: Some(48_000),
            enable_hardware_aec: true,
            enable_vpio_agc: false,
            uplink_capacity_chunks: 2,
            playback_buffer_ms: 1_000,
            ..MacOsVpioConfig::default()
        })
        .unwrap();

    // Synthesize 48 kHz voiced & silence chunks (160 ms = 7,680 samples @ 48 kHz).
    let voiced_48k: Vec<f32> = (0..7_680)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.35 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
        })
        .collect();
    let silence_48k = vec![0.0_f32; 7_680];

    // Pre-overflow the cap=2 ring with 4 silence chunks (+ 60 samples covering the 40-sample
    // anti-aliasing FIR group delay so chunk boundaries align cleanly) -> deterministic
    // backpressure drops counted in `dropped_before` AND quiet noise floor calibration!
    for idx in 0..4u64 {
        let _ = driver.push_mic_device_pcm(&silence_48k, idx * 160);
    }
    let _ = driver.push_mic_device_pcm(&[0.0_f32; 60], 640);
    assert!(
        driver.total_uplink_dropped() >= 2,
        "pre-overflow must exercise ring backpressure"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let log_clone = log_path.clone();
    let session_task = tokio::spawn(async move {
        run_live_native_session_with_transport(
            host,
            &meta,
            session,
            exec_runtime,
            host_services,
            Box::new(vpio_adapter),
            Some(log_clone),
            Some(shutdown_rx),
        )
        .await
    });

    // Wait briefly for the 2 buffered silence chunks to drain, then push 2 voiced + 1 onset chunk.
    tokio::time::sleep(Duration::from_millis(60)).await;
    let _ = driver.push_mic_device_pcm(&voiced_48k, 640);
    tokio::time::sleep(Duration::from_millis(30)).await;
    let _ = driver.push_mic_device_pcm(&voiced_48k, 800);
    tokio::time::sleep(Duration::from_millis(30)).await;
    let _ = driver.push_mic_device_pcm(&silence_48k, 960);

    // Wait until resampled 48 kHz assistant speech appears in VPIO speaker playback buffer.
    let deadline = Instant::now() + Duration::from_secs(3);
    while driver.playback_buffered_samples() == 0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        driver.playback_buffered_samples() > 0,
        "expected assistant 24k->48k playback samples in VPIO speaker ring"
    );

    // Now push a voiced chunk to trigger barge-in -> FlushPlayback must empty the speaker ring!
    let flushes_before = driver.playback_flush_count();
    let _ = driver.push_mic_device_pcm(&voiced_48k, 1_120);
    let flush_deadline = Instant::now() + Duration::from_secs(3);
    while driver.playback_flush_count() == flushes_before && Instant::now() < flush_deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        driver.playback_flush_count() > flushes_before,
        "barge-in must invoke atomic flush_playback on VPIO adapter"
    );
    let mut render_buf = vec![1.0_f32; 512];
    let is_sil = driver.pull_speaker_device_pcm(&mut render_buf);
    assert!(is_sil, "post-flush CoreAudio render block must be silence");
    assert!(render_buf.iter().all(|&s| s == 0.0));

    // Graceful Ctrl+C shutdown signal returns DuplexHost back to IdleHost.
    let _ = shutdown_tx.send(true);
    let (idle_host, report) = session_task.await.unwrap().unwrap();
    assert_eq!(idle_host.active_connections(), 0);
    assert_eq!(report.exit_reason, "shutdown_signal");
    assert!(report.policy_voice_mem_enabled);
    assert!(report.chunks_received >= 4);
    assert!(report.uplink_dropped_chunks_total >= 1);
    assert!(report.flushes_executed >= 2);

    // Verify events.jsonl recorded `uplink_dropped_chunks` and `barge_in`.
    let events_text = fs::read_to_string(&log_path).unwrap();
    assert!(
        events_text.contains("\"event\":\"uplink_dropped_chunks\""),
        "events.jsonl missing uplink_dropped_chunks: {events_text}"
    );
    assert!(
        events_text.contains("\"event\":\"barge_in\""),
        "events.jsonl missing barge_in: {events_text}"
    );

    let _ = fs::remove_file(&log_path);
    let _ = fs::remove_file(&mem_path);
}

#[test]
fn live_native_rejects_invalid_run_spec_before_opening_audio_or_model() {
    let cfg = LiveNativeConfig {
        runtime: DuplexRuntimeConfig {
            model_dir: PathBuf::from("/nonexistent/model"),
            gates_path: PathBuf::from("/nonexistent/gates.safetensors"),
            device: Device::flex(),
            run_spec: P1aRunSpec {
                audio_temperature: 9.0,
                ..P1aRunSpec::default()
            },
            live_mic_conditioner: LiveMicConditionerConfig::default(),
            tools_enabled: false,
            mcp_config: None,
            backend_delegation: BackendDelegationConfig::default(),
            acp: lfm3_duplex::AcpConfig::default(),
            acp_prewarm: false,
            log_file: None,
            dump_route_features: None,
            flywheel_dir: None,
            no_flywheel_audio: false,
            flywheel_audio_max_mb: 64,
            asr_sidecar_model: None,
            asr_sidecar_backend: R2t2SidecarBackend::Auto,
            asr_sidecar_isolation: R2t2SidecarIsolation::Auto,
            voice_mem: None,
            voiceprint: None,
            speaker_model: None,
            vocoder_sidecar: None,
        },
        transport: LiveNativeTransportConfig::default(),
    };
    let err = live_native(cfg).unwrap_err();
    assert!(
        err.to_string().contains("invalid audio_temperature"),
        "unexpected error: {err}"
    );
    let _ = AUDIO_IN_SAMPLE_RATE;
}
