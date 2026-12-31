use std::path::PathBuf;

use burn::tensor::Device;
use lfm3_duplex::{
    AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_OUT_FRAMES_PER_CHUNK,
    AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, CHUNK_MS, CODEBOOKS_PER_FRAME,
    ChunkDecisionKind, ClauseAudioConfig, ContextPurpose, DuplexContract, FrontModelPolicy,
    FrontModelSpec, LiveHistoryEntry, P1aClientControl, P1aCoreMode, P1aCoreStepper,
    P1aGateConfigV2, P1aServerMessage, SessionAction, SessionOutcome, SessionPort, SpeakMode,
    TransportIngress, TurnCoreConfig, TurnEffect, TurnEpoch, TurnEvent, TurnStateCore,
    WorkerSessionPort,
    p1a_stepper::{
        DirectProbGateScorer, InMemoryBackchannelClip, InMemoryP1aFrontModel, ScriptedChunkSignal,
        ScriptedSpeakStep, ScriptedUtterance,
    },
    protocol::{
        AudioOutput, BackgroundAction, DuplexChunk, ExternalPayload, FORMAT_NAME, FORMAT_VERSION,
        InputSlot, OutputSlot, PayloadSource, PayloadStatus, SpeechFrame,
    },
    validate_audio_in_pcm, validate_audio_out_pcm, validate_front_model_spec,
    validate_front_model_spec_with_policy, validate_front_text_model,
    validate_front_text_model_with_policy,
};
use omni_lfm3::{
    LoopCdRef, LoopRuntimeOptions, Precision, TextModel, audio::AudioFeatureStream, config::Config,
};
use omni_r2t2::weights::Weights;
use serde_json::json;

#[test]
fn contract_json_round_trip_and_validation_rejections() {
    let canonical = DuplexContract::canonical();
    assert_eq!(canonical.format, FORMAT_NAME);
    assert_eq!(canonical.version, FORMAT_VERSION);
    assert_eq!(canonical.chunk_ms, CHUNK_MS);
    assert_eq!(
        canonical.audio_in_samples_per_chunk,
        AUDIO_IN_SAMPLES_PER_CHUNK
    );
    assert_eq!(
        canonical.audio_out_samples_per_chunk,
        AUDIO_OUT_SAMPLES_PER_CHUNK
    );

    let json_text = canonical
        .to_json_pretty()
        .expect("serialize canonical contract");
    let parsed = DuplexContract::from_json_str(&json_text).expect("round-trip contract");
    assert_eq!(parsed, canonical);

    // Reject wrong format / version.
    let mut bad = canonical.clone();
    bad.format = "lfm3-duplex-v0".into();
    assert!(bad.validate().is_err());

    let mut bad = canonical.clone();
    bad.version = 2;
    assert!(bad.validate().is_err());

    // Reject altered 160 ms / 12.5 Hz grid.
    let mut bad = canonical.clone();
    bad.chunk_ms = 200;
    assert!(bad.validate().is_err());

    let mut bad = canonical.clone();
    bad.audio_in_tokens_per_chunk = 1;
    assert!(bad.validate().is_err());

    let mut bad = canonical.clone();
    bad.audio_out_frames_per_chunk = 3;
    assert!(bad.validate().is_err());

    let mut bad = canonical.clone();
    bad.codebooks_per_frame = 8;
    assert!(bad.validate().is_err());

    // Reject T > 1 or loop adapter allowance.
    let mut bad = canonical.clone();
    bad.front_model_loop_depth = 2;
    assert!(bad.validate().is_err());

    let mut bad = canonical.clone();
    bad.allow_loop_adapter = true;
    assert!(bad.validate().is_err());

    // Reject duplicate or whitespace-padded control tokens.
    let mut bad = canonical.clone();
    bad.control_tokens.silent_output = bad.control_tokens.speech_start.clone();
    assert!(bad.validate().is_err());

    let mut bad = canonical.clone();
    bad.control_tokens.chunk_start = " <|duplex_chunk_start|> ".into();
    assert!(bad.validate().is_err());
}

#[test]
fn chunk_validation_and_control_sequence_rendering() {
    let contract = DuplexContract::canonical();
    let frame = SpeechFrame::synthetic(7, contract.codebook_size);

    let valid_chunk = DuplexChunk::new(
        3,
        InputSlot {
            audio_in_tokens: [10, 20],
            user_text: Some("你好".into()),
            context_text: Some("scene:quiet".into()),
            external_payloads: vec![ExternalPayload {
                task_id: "t-1".into(),
                source: PayloadSource::BackendDelegation,
                status: PayloadStatus::Partial,
                sequence: 1,
                content: "中间结果".into(),
                structured: None,
            }],
        },
        OutputSlot {
            audio: AudioOutput::Spoken {
                frames: [frame, frame],
            },
            spoken_text: "我在听".into(),
            background_actions: vec![BackgroundAction::ToolCall {
                task_id: "tool-1".into(),
                tool_name: "clock".into(),
                arguments: json!({"tz": "Asia/Shanghai"}),
            }],
        },
    );
    valid_chunk.validate(&contract).expect("valid chunk");

    let rendered = valid_chunk.render_control_sequence(&contract.control_tokens);
    assert!(rendered.contains(&contract.control_tokens.chunk_start));
    assert!(rendered.contains(&contract.control_tokens.external_partial_start));
    assert!(rendered.contains(&contract.control_tokens.speech_start));
    assert!(rendered.contains(&contract.control_tokens.background_action_start));
    assert!(rendered.contains("我在听"));

    // Reject timestamp mismatch.
    let mut bad_ts = valid_chunk.clone();
    bad_ts.timestamp_ms += 1;
    assert!(bad_ts.validate(&contract).is_err());

    // Reject spoken_text during AudioOutput::Silent.
    let bad_silent = DuplexChunk::new(
        0,
        InputSlot::audio_only([0, 0]),
        OutputSlot {
            audio: AudioOutput::Silent,
            spoken_text: "不应该在静音切片输出口语文本".into(),
            background_actions: Vec::new(),
        },
    );
    assert!(bad_silent.validate(&contract).is_err());

    // Reject out-of-range codebook index.
    let mut bad_frame = frame;
    bad_frame.codes[CODEBOOKS_PER_FRAME - 1] = contract.codebook_size;
    let bad_codes = DuplexChunk::new(
        0,
        InputSlot::audio_only([0, 0]),
        OutputSlot::spoken([bad_frame, frame], "越界"),
    );
    assert!(bad_codes.validate(&contract).is_err());

    // Reject empty task_id on external payload and background action.
    let bad_payload = ExternalPayload {
        task_id: "   ".into(),
        source: PayloadSource::Tool,
        status: PayloadStatus::Final,
        sequence: 1,
        content: "ok".into(),
        structured: None,
    };
    assert!(bad_payload.validate().is_err());

    let bad_action = BackgroundAction::BackendDelegation {
        task_id: "".into(),
        instruction: "compute".into(),
        context_summary: None,
        model_hint: None,
        stream_partial: false,
    };
    assert!(bad_action.validate().is_err());
}

#[test]
fn pcm_framing_and_audio_feature_stream_steady_state_160ms() {
    assert!(validate_audio_in_pcm(&vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK]).is_ok());
    assert!(validate_audio_in_pcm(&vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK - 1]).is_err());
    assert!(validate_audio_in_pcm(&vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK + 1]).is_err());

    let mut non_finite = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    non_finite[100] = f32::NAN;
    assert!(validate_audio_in_pcm(&non_finite).is_err());

    assert!(validate_audio_out_pcm(&vec![0.0; AUDIO_OUT_SAMPLES_PER_CHUNK]).is_ok());
    assert!(validate_audio_out_pcm(&vec![0.0; AUDIO_OUT_SAMPLES_PER_CHUNK - 1]).is_err());
    let mut bad_out = vec![0.0_f32; AUDIO_OUT_SAMPLES_PER_CHUNK];
    bad_out[42] = f32::INFINITY;
    assert!(validate_audio_out_pcm(&bad_out).is_err());

    // Real omni_lfm3::audio::AudioFeatureStream ingestion:
    // Chunk 0 emits 14 mel frames (400-sample FFT window, 160-sample hop),
    // and every steady-state 160 ms chunk emits exactly 16 mel frames (2 audio_in tokens).
    let mut stream = AudioFeatureStream::new();
    let tone: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
        .map(|idx| {
            let t = idx as f32 / AUDIO_IN_SAMPLE_RATE as f32;
            0.2 * (std::f32::consts::TAU * 440.0 * t).sin()
        })
        .collect();
    validate_audio_in_pcm(&tone).expect("valid 160 ms tone");
    let first = stream
        .push(&tone, AUDIO_IN_SAMPLE_RATE, false)
        .expect("chunk 0 mel");
    assert_eq!(first.frames, 14);

    for _ in 0..3 {
        let steady = stream
            .push(&tone, AUDIO_IN_SAMPLE_RATE, false)
            .expect("steady-state mel");
        assert_eq!(steady.frames, 16);
    }
    let tail = stream
        .push(&[], AUDIO_IN_SAMPLE_RATE, true)
        .expect("finish audio stream");
    assert!(tail.frames > 0);
}

#[test]
fn front_model_guard_enforces_single_pass_t1_and_rejects_loop_adapter() {
    // 1. Pure spec validation.
    let ok_spec = FrontModelSpec {
        num_hidden_layers: 24,
        loop_adapter_installed: false,
        active_loop_depth: 1,
        codec_sample_rate: Some(AUDIO_OUT_SAMPLE_RATE),
        depth_codebooks: Some(CODEBOOKS_PER_FRAME),
    };
    assert!(validate_front_model_spec(&ok_spec).is_ok());

    // Active LoopAdapter or T > 1 is rejected.
    let mut bad_loop = ok_spec.clone();
    bad_loop.loop_adapter_installed = true;
    assert!(validate_front_model_spec(&bad_loop).is_err());

    let mut bad_depth = ok_spec.clone();
    bad_depth.active_loop_depth = 2;
    assert!(validate_front_model_spec(&bad_depth).is_err());

    // Wrong codec rate or depth codebook count is rejected.
    let mut bad_rate = ok_spec.clone();
    bad_rate.codec_sample_rate = Some(16_000);
    assert!(validate_front_model_spec(&bad_rate).is_err());

    let mut bad_books = ok_spec;
    bad_books.depth_codebooks = Some(8);
    assert!(validate_front_model_spec(&bad_books).is_err());

    // 2. Real synthetic omni_lfm3::TextModel fixture test on CPU (weight-free).
    let lfm3_fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../lfm3-omni/tests/fixtures");
    let text_dir = lfm3_fixtures.join("text");
    let loop_dir = lfm3_fixtures.join("loop/zero_adapter");

    let config = Config::load(&text_dir).expect("load synthetic lfm3 text config");
    let weights = Weights::open_file(&text_dir.join("synthetic.bin")).expect("open synthetic bin");
    let mut model = TextModel::from_weights(
        &weights,
        config.text_config,
        Precision::F32,
        &Device::flex(),
    )
    .expect("construct synthetic TextModel");

    // Stock single-pass TextModel passes FrontModelGuard.
    let guard = validate_front_text_model(&model).expect("stock TextModel passes guard");
    assert_eq!(guard.policy, FrontModelPolicy::SinglePassOnly);
    assert_eq!(guard.loop_depth, 1);
    assert!(!guard.experimental_loop_active);
    assert_eq!(guard.spec().active_loop_depth, 1);
    assert!(!guard.spec().loop_adapter_installed);

    // Installing a LoopAdapter (even zero-init at T=1 or T=2) MUST be rejected by default SinglePassOnly.
    model
        .install_loop_adapter_from_dir(&loop_dir, None)
        .expect("install synthetic zero loop adapter");
    assert!(validate_front_text_model(&model).is_err());

    model
        .set_loop_runtime(LoopRuntimeOptions {
            depth: 2,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        })
        .expect("set depth 2");
    assert!(validate_front_text_model(&model).is_err());
    assert!(
        validate_front_text_model_with_policy(&model, FrontModelPolicy::SinglePassOnly).is_err()
    );

    // Clearing the LoopAdapter restores default SinglePassOnly compliance.
    model.clear_loop_adapter();
    let restored = validate_front_text_model(&model).expect("cleared adapter passes guard");
    assert_eq!(restored.loop_depth, 1);
    assert!(!restored.experimental_loop_active);
}

#[test]
fn front_model_experimental_loop_policy_opt_in_and_bounds() {
    let ok_spec = FrontModelSpec {
        num_hidden_layers: 24,
        loop_adapter_installed: false,
        active_loop_depth: 1,
        codec_sample_rate: Some(AUDIO_OUT_SAMPLE_RATE),
        depth_codebooks: Some(CODEBOOKS_PER_FRAME),
    };
    let exp_t2 = FrontModelPolicy::ExperimentalLoop { max_passes: 2 };

    // Reject invalid max_passes < 2.
    assert!(
        validate_front_model_spec_with_policy(
            &ok_spec,
            FrontModelPolicy::ExperimentalLoop { max_passes: 0 }
        )
        .is_err()
    );
    assert!(
        validate_front_model_spec_with_policy(
            &ok_spec,
            FrontModelPolicy::ExperimentalLoop { max_passes: 1 }
        )
        .is_err()
    );

    // Plain single-pass spec under ExperimentalLoop passes with experimental_loop_active == false.
    let plain_guard =
        validate_front_model_spec_with_policy(&ok_spec, exp_t2).expect("plain T=1 under exp");
    assert_eq!(plain_guard.policy, exp_t2);
    assert_eq!(plain_guard.loop_depth, 1);
    assert!(!plain_guard.experimental_loop_active);

    // Reject loop_depth == 0, loop_depth > max_passes, and loop_depth > 1 without adapter.
    let mut zero_depth = ok_spec.clone();
    zero_depth.loop_adapter_installed = true;
    zero_depth.active_loop_depth = 0;
    assert!(validate_front_model_spec_with_policy(&zero_depth, exp_t2).is_err());

    let mut no_adapter_t2 = ok_spec.clone();
    no_adapter_t2.active_loop_depth = 2;
    assert!(validate_front_model_spec_with_policy(&no_adapter_t2, exp_t2).is_err());

    let mut too_deep = ok_spec;
    too_deep.loop_adapter_installed = true;
    too_deep.active_loop_depth = 3;
    assert!(validate_front_model_spec_with_policy(&too_deep, exp_t2).is_err());

    // Real synthetic omni_lfm3::TextModel fixture with zero_adapter (T=2 and T=3).
    let lfm3_fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../lfm3-omni/tests/fixtures");
    let text_dir = lfm3_fixtures.join("text");
    let loop_dir = lfm3_fixtures.join("loop/zero_adapter");

    let config = Config::load(&text_dir).expect("load synthetic lfm3 text config");
    let weights = Weights::open_file(&text_dir.join("synthetic.bin")).expect("open synthetic bin");
    let mut model = TextModel::from_weights(
        &weights,
        config.text_config,
        Precision::F32,
        &Device::flex(),
    )
    .expect("construct synthetic TextModel");

    model
        .install_loop_adapter_from_dir(&loop_dir, None)
        .expect("install synthetic zero loop adapter");
    model
        .set_loop_runtime(LoopRuntimeOptions {
            depth: 2,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        })
        .expect("set depth 2");

    // Default SinglePassOnly still rejects TextModel with zero_adapter at T=2.
    assert!(validate_front_text_model(&model).is_err());

    // ExperimentalLoop { max_passes: 2 } accepts T=2 and records loop_depth == 2 & experimental_loop_active == true.
    let guard = validate_front_text_model_with_policy(&model, exp_t2)
        .expect("ExperimentalLoop(max_passes=2) accepts zero_adapter T=2");
    assert_eq!(guard.policy, exp_t2);
    assert!(guard.experimental_loop_active);
    assert_eq!(guard.loop_depth, 2);
    assert_eq!(guard.spec().active_loop_depth, 2);
    assert!(guard.spec().loop_adapter_installed);

    // Invalid max_passes < 2 is rejected on TextModel as well.
    assert!(
        validate_front_text_model_with_policy(
            &model,
            FrontModelPolicy::ExperimentalLoop { max_passes: 1 }
        )
        .is_err()
    );

    // Setting depth == 3 (> max_passes) is rejected by ExperimentalLoop { max_passes: 2 }.
    model
        .set_loop_runtime(LoopRuntimeOptions {
            depth: 3,
            cd_omega: 0.0,
            cd_ref: LoopCdRef::Prev,
            anchor_only: false,
        })
        .expect("set depth 3");
    assert!(validate_front_text_model_with_policy(&model, exp_t2).is_err());
}

#[test]
fn p1a_stepper_public_seam_drives_multichunk_bc_and_ring_wraparound_barge_replay() {
    let sil = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    let voiced: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
        .map(|i| {
            let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
            0.22 * (0.65 * (2.0 * std::f32::consts::PI * 240.0 * t).sin()
                + 0.35 * (2.0 * std::f32::consts::PI * 520.0 * t).sin())
        })
        .collect();

    // Configure 2-chunk backchannel clip + 4 speaking chunks before barge-in so the 3-chunk
    // ring buffer wraps around and replays the exact last 2 chunks (`barge_replay_chunks = 2`).
    let cfg = P1aGateConfigV2 {
        bc_min_turn_chunks: 4,
        bc_cooldown_chunks: 2,
        post_bc_hold_chunks: 1,
        post_bc_min_silence_chunks: 4,
        speak_confirm_chunks: 1,
        speak_min_speech_chunks: 2,
        barge_min_speaking_chunks: 3,
        barge_confirm_chunks: 1,
        barge_min_snr_db: 4.0,
        tau_barge: 0.65,
        barge_replay_chunks: 2,
        ..P1aGateConfigV2::default()
    };

    let signals = vec![
        ScriptedChunkSignal::default(), // 0: sil
        ScriptedChunkSignal::default(), // 1: sil
        ScriptedChunkSignal::default(), // 2: speech
        ScriptedChunkSignal::default(), // 3: speech
        ScriptedChunkSignal::default(), // 4: speech
        ScriptedChunkSignal {
            p_bc: 0.85,
            p_spk: 0.0,
            p_barge: 0.0,
        }, // 5: 2-chunk BC ("对") chunk 0
        ScriptedChunkSignal::default(), // 6: 2-chunk BC continuation chunk 1 (SpeechCont)
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.90,
            p_barge: 0.0,
        }, // 7: SPEAK_ONSET (speaking_elapsed -> 1)
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.1,
        }, // 8: ring=[8]
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.1,
        }, // 9: ring=[8, 9]
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.1,
        }, // 10: ring=[8, 9, 10]
        ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.95,
        }, // 11: ring wraps to [9, 10, 11], replays last 2 = [10, 11]!
    ];

    let utt = ScriptedUtterance::from_steps([
        ScriptedSpeakStep::chunk("第一句", 2, false),
        ScriptedSpeakStep::chunk("第二句", 2, false),
        ScriptedSpeakStep::chunk("第三句", 2, false),
        ScriptedSpeakStep::chunk("第四句", 2, false),
        ScriptedSpeakStep::chunk("第五句", 2, true),
    ]);

    let mut front = InMemoryP1aFrontModel::new(signals, [utt]);
    front.set_backchannel_clips(vec![InMemoryBackchannelClip {
        text: "对".to_string(),
        pcm_chunks: vec![
            vec![0.15_f32; AUDIO_OUT_SAMPLES_PER_CHUNK],
            vec![0.10_f32; AUDIO_OUT_SAMPLES_PER_CHUNK],
        ],
        frames: vec![vec![22u32; CODEBOOKS_PER_FRAME]; AUDIO_OUT_FRAMES_PER_CHUNK * 2],
    }]);

    let mut stepper = P1aCoreStepper::new(
        front,
        DirectProbGateScorer::new(cfg),
        SpeakMode::Interleaved,
        ClauseAudioConfig::default(),
        20_261_225,
        0.4,
    )
    .expect("create stepper");

    for c in 0..5u64 {
        stepper
            .step_chunk(c, if c < 2 { &sil } else { &voiced }, false)
            .unwrap();
    }

    // Chunk 5: triggers 2-chunk backchannel; chunk 6 drains remaining backchannel frames.
    let bc0 = stepper.step_chunk(5, &sil, false).unwrap();
    assert_eq!(bc0.decision_kind, ChunkDecisionKind::SpeechText);
    assert_eq!(bc0.spoken_text, "对");
    assert_eq!(bc0.audio_frames.len(), 2);

    let bc1 = stepper.step_chunk(6, &sil, false).unwrap();
    assert_eq!(bc1.decision_kind, ChunkDecisionKind::SpeechCont);
    assert_eq!(bc1.audio_frames.len(), 2);
    assert_eq!(bc1.mode_after, P1aCoreMode::Listening);

    // Chunk 7: SPEAK_ONSET after BC finishes draining.
    let onset = stepper.step_chunk(7, &sil, false).unwrap();
    assert_eq!(onset.mode_after, P1aCoreMode::Speaking);

    // Chunks 8..10: ring buffer fills to cap 3.
    for c in 8..11u64 {
        let out = stepper.step_chunk(c, &voiced, false).unwrap();
        assert_eq!(out.mode_after, P1aCoreMode::Speaking);
    }
    assert_eq!(stepper.pending_barge_ring_len(), 3);

    // Chunk 11: ring buffer wraps ([9, 10, 11]) and barge-in replays exact last 2 chunks [10, 11].
    let barge = stepper.step_chunk(11, &voiced, true).unwrap();
    assert!(barge.flush_playback);
    assert_eq!(barge.mode_after, P1aCoreMode::Listening);
    assert_eq!(barge.events[0]["event"], "YIELD_BARGE_IN");
    assert_eq!(barge.events[0]["replayed_chunks"], 2);
    assert_eq!(
        stepper.front().listening_seqs_fed,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 11]
    );
}

#[tokio::test]
async fn p1a_session_port_and_protocol_work_via_narrowed_crate_root() {
    let gate_cfg = P1aGateConfigV2 {
        speak_confirm_chunks: 1,
        speak_min_speech_chunks: 2,
        ..P1aGateConfigV2::default()
    };
    let signals = vec![
        ScriptedChunkSignal::default(), // 0: silence (establishes acoustic noise floor)
        ScriptedChunkSignal::default(), // 1: silence
        ScriptedChunkSignal::default(), // 2: voiced speech
        ScriptedChunkSignal::default(), // 3: voiced speech
        ScriptedChunkSignal {
            p_bc: 0.05,
            p_spk: 0.92,
            p_barge: 0.0,
        }, // 4: SPEAK_ONSET + UTTERANCE_EOS
        ScriptedChunkSignal::default(), // 5: silent listening 1
        ScriptedChunkSignal::default(), // 6: silent listening 2 -> TurnStateCore arms idle ASR
    ];
    let utt = ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("你好", 2, true)]);
    let mut front = InMemoryP1aFrontModel::new(signals, [utt]);
    front.set_asr_transcripts(["你好呀"]);

    let port = WorkerSessionPort::spawn_in_memory(
        front,
        gate_cfg,
        SpeakMode::ClauseAudio,
        ClauseAudioConfig::default(),
        20_261_225,
        0.4,
    )
    .expect("spawn in-memory worker session port");

    let cfg_cmd: P1aClientControl =
        serde_json::from_str(r#"{"type":"config","audio_temperature":0.45}"#)
            .expect("parse client config control");
    assert!(matches!(
        cfg_cmd,
        P1aClientControl::Config {
            audio_temperature: Some(t),
        } if (t - 0.45).abs() < 1e-6
    ));

    let temp = match port
        .execute(SessionAction::SetAudioTemperature {
            audio_temperature: 0.45,
        })
        .await
        .expect("set audio temperature")
    {
        SessionOutcome::AudioTemperatureSet { applied } => applied,
        _ => panic!("expected AudioTemperatureSet"),
    };
    assert!((temp - 0.45).abs() < 1e-6);

    let mut core = TurnStateCore::new(TurnCoreConfig::default());
    let sil = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
    let voiced: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
        .map(|i| {
            let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
            0.28 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
        })
        .collect();

    let step_chunk = async |core: &mut TurnStateCore, pcm: Vec<f32>, now_ms: u64| {
        let delta = core.reduce(TurnEvent::Transport {
            now_ms,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: pcm,
                inbound_queue_empty: true,
            },
        });
        let action = delta
            .effects
            .into_iter()
            .find_map(|e| match e {
                TurnEffect::Session(a) => Some(a),
                _ => None,
            })
            .expect("expected StepChunk SessionAction");
        let outcome = port
            .execute(action)
            .await
            .expect("step chunk through real LiveP1aSession");
        let out_copy = match &outcome {
            SessionOutcome::ChunkStepped { output, .. } => output.clone(),
            _ => panic!("expected ChunkStepped"),
        };
        let post_delta = core.reduce(TurnEvent::SessionDone {
            now_ms: now_ms + 10,
            outcome,
        });
        (out_copy, post_delta)
    };

    for c in 0..4u64 {
        let (listen_out, _) = step_chunk(
            &mut core,
            if c < 2 { sil.clone() } else { voiced.clone() },
            c * 160,
        )
        .await;
        let listen_wire =
            serde_json::to_value(P1aServerMessage::from_chunk_output(&listen_out)).unwrap();
        assert_eq!(listen_wire["state"], "LISTENING");
    }

    let (speak_out, _) = step_chunk(&mut core, sil.clone(), 640).await;
    let msg = P1aServerMessage::from_chunk_output(&speak_out);
    let wire = serde_json::to_value(&msg).expect("serialize telemetry");
    assert_eq!(wire["type"], "telemetry");
    assert_eq!(wire["state"], "SPEAKING");
    assert_eq!(wire["event"], "UTTERANCE_EOS");
    assert_eq!(wire["text_delta"], "你好");
    assert_eq!(wire["audio_samples"], AUDIO_OUT_SAMPLES_PER_CHUNK);

    let _ = step_chunk(&mut core, sil.clone(), 800).await;
    let (_idle2, idle2_delta) = step_chunk(&mut core, sil, 960).await;
    let asr_action = idle2_delta
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(a @ SessionAction::RunPostTurnAsr { .. }) => Some(a),
            _ => None,
        })
        .expect("TurnStateCore must mint RunPostTurnAsr after 2 silent listening chunks");
    let tr = match port.execute(asr_action).await.expect("run idle ASR") {
        SessionOutcome::PostTurnAsrDone {
            transcript: Some(tr),
            ..
        } => tr,
        _ => panic!("expected PostTurnAsrDone transcript"),
    };
    assert_eq!(tr.text, "你好呀");

    let ctx = match port
        .execute(SessionAction::FetchConversationContext {
            purpose: ContextPurpose::UnifiedPreSpeakRoute {
                route_id: 1,
                turn_epoch: TurnEpoch(1),
            },
            max_turns: 4,
        })
        .await
        .expect("conversation context")
    {
        SessionOutcome::ConversationContextFetched { snapshot, .. } => snapshot,
        _ => panic!("expected ConversationContextFetched"),
    };
    assert_eq!(ctx.recent_entries.len(), 1);
    assert!(matches!(
        &ctx.recent_entries[0],
        LiveHistoryEntry::Qa {
            user_text,
            assistant_text,
            ..
        } if user_text == "你好呀" && assistant_text == "你好"
    ));
}

#[cfg(feature = "native")]
#[test]
fn replay_harness_cli_end_to_end_self_zero_diff_candidate_diffs_and_readonly_flywheel() {
    use std::process::Command;

    let work_dir = std::env::temp_dir().join(format!(
        "lfm3_duplex_replay_cli_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let flywheel_dir = work_dir.join("flywheel");
    std::fs::create_dir_all(&flywheel_dir).expect("create flywheel dir");

    let events_jsonl = [
        json!({
            "ts": "2026-12-29T02:00:00.000Z",
            "ws_epoch": 1,
            "event": "user_asr",
            "data": {
                "turn_id": 1,
                "turn_epoch": 1,
                "text": "你好，帮我看下 CUDA 延迟",
                "audio_ms": 1300,
                "interrupted": false
            }
        }),
        json!({
            "ts": "2026-12-29T02:00:00.120Z",
            "ws_epoch": 1,
            "event": "unified_route_trace",
            "data": {
                "turn_id": 1,
                "turn_epoch": 1,
                "user_text": "你好，帮我看下 CUDA 延迟",
                "resolved_route": "front_direct",
                "context_state": "casual"
            }
        }),
        json!({
            "ts": "2026-12-29T02:00:00.240Z",
            "ws_epoch": 1,
            "event": "clause_emit",
            "data": {
                "turn_id": 1,
                "turn_epoch": 1,
                "response_source": "front_2b",
                "clause_index": 0,
                "text": "目前 CUDA 延迟很稳定，"
            }
        }),
        json!({
            "ts": "2026-12-29T02:00:00.400Z",
            "ws_epoch": 1,
            "event": "clause_emit",
            "data": {
                "turn_id": 1,
                "turn_epoch": 1,
                "response_source": "front_2b",
                "clause_index": 1,
                "text": "整体表现正常。"
            }
        }),
        json!({
            "ts": "2026-12-29T02:00:02.000Z",
            "ws_epoch": 1,
            "event": "user_asr",
            "data": {
                "turn_id": 2,
                "turn_epoch": 2,
                "text": "今天聊聊火星漫游故事",
                "audio_ms": 1200,
                "interrupted": false
            }
        }),
        json!({
            "ts": "2026-12-29T02:00:02.250Z",
            "ws_epoch": 1,
            "event": "clause_emit",
            "data": {
                "turn_id": 2,
                "turn_epoch": 2,
                "response_source": "front_2b",
                "clause_index": 0,
                "text": "好的，火星漫游方案主要分三步执行，先探测地形再采样分析。"
            }
        }),
    ]
    .into_iter()
    .map(|v| serde_json::to_string(&v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");

    let events_path = flywheel_dir.join("events.jsonl");
    std::fs::write(&events_path, format!("{events_jsonl}\n")).expect("write events.jsonl");
    let before_bytes = std::fs::read(&events_path).expect("read original events");

    let default_profile = work_dir.join("default_overlay.json");
    std::fs::write(&default_profile, "{}\n").expect("write default overlay");

    let cand_profile = work_dir.join("candidate.json");
    std::fs::write(
        &cand_profile,
        r#"{
            "name": "cli-e2e-candidate",
            "model_escalation": {
                "context_classifier": {
                    "analytical_zh_cues": ["火星漫游"]
                }
            },
            "tool_router": {
                "front_direct_criterion": "日常问答直出"
            },
            "clause_audio": {
                "first_clause_max_chars": 24,
                "clause_max_chars": 36,
                "comma_pause_ms": 140
            },
            "pronunciation": {
                "entries": {
                    "CUDA": "库达"
                }
            }
        }"#,
    )
    .expect("write candidate harness");

    let bin = env!("CARGO_BIN_EXE_lfm3-duplex");

    // 1. Self-comparison against built-in baseline (stdout JSON) -> 0 diffs, 0 violations.
    let self_out = Command::new(bin)
        .args([
            "replay-harness",
            flywheel_dir.to_str().unwrap(),
            "--candidate-harness",
            default_profile.to_str().unwrap(),
        ])
        .output()
        .expect("run lfm3-duplex replay-harness self");
    assert!(
        self_out.status.success(),
        "replay-harness self failed: {}",
        String::from_utf8_lossy(&self_out.stderr)
    );
    let self_report: lfm3_duplex::HarnessReplayReport =
        serde_json::from_slice(&self_out.stdout).expect("parse self replay JSON");
    assert_eq!(self_report.format, lfm3_duplex::HARNESS_REPLAY_FORMAT);
    assert_eq!(self_report.turns_replayed, 2);
    assert_eq!(self_report.summary.zero_diff_turns, 2);
    assert_eq!(self_report.summary.divergent_turns, 0);
    assert!(self_report.violations.is_empty());

    // 2. Candidate comparison (--input + --output) -> detects all 4 axes cleanly.
    let out_report_path = work_dir.join("out").join("replay_report.json");
    let cand_out = Command::new(bin)
        .args([
            "replay-harness",
            "--input",
            flywheel_dir.to_str().unwrap(),
            "--candidate-harness",
            cand_profile.to_str().unwrap(),
            "--output",
            out_report_path.to_str().unwrap(),
        ])
        .output()
        .expect("run lfm3-duplex replay-harness candidate");
    assert!(
        cand_out.status.success(),
        "replay-harness candidate failed: {}",
        String::from_utf8_lossy(&cand_out.stderr)
    );
    let cand_report: lfm3_duplex::HarnessReplayReport =
        serde_json::from_str(&std::fs::read_to_string(&out_report_path).unwrap())
            .expect("parse candidate replay JSON");
    assert_eq!(cand_report.candidate_harness.name, "cli-e2e-candidate");
    assert_eq!(cand_report.turns_replayed, 2);
    assert_eq!(cand_report.summary.divergent_turns, 2);
    assert_eq!(cand_report.summary.context_drift_turns, 1);
    assert_eq!(cand_report.summary.tool_router_changed_turns, 2);
    assert_eq!(cand_report.summary.clause_split_changed_turns, 2);
    assert_eq!(cand_report.summary.pronunciation_changed_turns, 1);
    assert_eq!(cand_report.summary.pronunciation_hit_total, 1);

    // 3. Strictly read-only input directory verification.
    let after_bytes = std::fs::read(&events_path).expect("read events after replay");
    assert_eq!(before_bytes, after_bytes);
    let entries: Vec<_> = std::fs::read_dir(&flywheel_dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["events.jsonl".to_string()]);

    let _ = std::fs::remove_dir_all(&work_dir);
}

#[cfg(feature = "native")]
#[test]
fn check_policy_profile_cli_validates_execution_harness_and_pronunciation_table_zero_gpu() {
    use std::process::Command;

    let work_dir = std::env::temp_dir().join(format!(
        "lfm3_duplex_check_policy_cli_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&work_dir).expect("create temp dir");

    let bin = env!("CARGO_BIN_EXE_lfm3-duplex");

    // 1. Valid ExecutionHarness overlay + PronunciationTable -> exit 0 + structured JSON.
    let valid_path = work_dir.join("valid_profile.json");
    std::fs::write(
        &valid_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "name": "wave3a-valid-candidate",
            "clause_audio": {
                "first_clause_max_chars": 16,
                "clause_max_chars": 24
            },
            "pronunciation": {
                "entries": {
                    "LFM3": "艾尔三",
                    "omni-rs": "奥姆尼拉斯特"
                }
            }
        }))
        .unwrap(),
    )
    .expect("write valid profile");

    let ok_out = Command::new(bin)
        .args([
            "check-policy",
            "--profile",
            valid_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run check-policy valid");
    assert!(
        ok_out.status.success(),
        "valid profile must exit 0, stderr={}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_json: serde_json::Value =
        serde_json::from_slice(&ok_out.stdout).expect("parse valid check-policy JSON");
    assert_eq!(ok_json["valid"], true);
    assert_eq!(ok_json["ok"], true);
    assert_eq!(ok_json["name"], "wave3a-valid-candidate");
    assert_eq!(ok_json["schema_version"], 1);
    assert_eq!(ok_json["pronunciation_entries"], 2);
    assert_eq!(
        ok_json["fingerprint"].as_str().map(str::len),
        Some(64),
        "expected 64-hex SHA-256 fingerprint"
    );
    assert_eq!(ok_json["errors"], serde_json::json!([]));

    // 2. Invalid field constraint (first_clause_max_chars > clause_max_chars) -> exit 1 + field path.
    let bad_range_path = work_dir.join("bad_range.json");
    std::fs::write(
        &bad_range_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "clause_audio": {
                "first_clause_max_chars": 30,
                "clause_max_chars": 20
            }
        }))
        .unwrap(),
    )
    .expect("write bad range profile");

    let bad_range_out = Command::new(bin)
        .args([
            "check-policy",
            "--profile",
            bad_range_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run check-policy bad range");
    assert!(
        !bad_range_out.status.success(),
        "invalid range must exit non-zero"
    );
    let bad_range_json: serde_json::Value =
        serde_json::from_slice(&bad_range_out.stdout).expect("parse bad range JSON");
    assert_eq!(bad_range_json["valid"], false);
    assert_eq!(bad_range_json["errors"][0]["kind"], "validation");
    assert_eq!(
        bad_range_json["errors"][0]["field"],
        "clause_audio.first_clause_max_chars"
    );

    // 3. Unknown field (deny_unknown_fields) -> exit 1 + unknown field name.
    let bad_unknown_path = work_dir.join("bad_unknown.json");
    std::fs::write(&bad_unknown_path, r#"{"bogus_knob": 123}"#).expect("write bad unknown profile");

    let bad_unknown_out = Command::new(bin)
        .args([
            "check-policy",
            "--profile",
            bad_unknown_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run check-policy unknown field");
    assert!(!bad_unknown_out.status.success());
    let bad_unknown_json: serde_json::Value =
        serde_json::from_slice(&bad_unknown_out.stdout).expect("parse unknown field JSON");
    assert_eq!(bad_unknown_json["valid"], false);
    assert_eq!(bad_unknown_json["errors"][0]["kind"], "json_parse");
    assert_eq!(bad_unknown_json["errors"][0]["field"], "bogus_knob");

    // 4. Path traversal rejection -> exit 1 + field path.
    let bad_traversal_path = work_dir.join("bad_traversal.json");
    std::fs::write(
        &bad_traversal_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "pronunciation": {
                "entries_file": "../escape.json"
            }
        }))
        .unwrap(),
    )
    .expect("write path traversal profile");

    let bad_trav_out = Command::new(bin)
        .args([
            "check-policy",
            "--profile",
            bad_traversal_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run check-policy path traversal");
    assert!(!bad_trav_out.status.success());
    let bad_trav_json: serde_json::Value =
        serde_json::from_slice(&bad_trav_out.stdout).expect("parse path traversal JSON");
    assert_eq!(bad_trav_json["valid"], false);
    assert_eq!(bad_trav_json["errors"][0]["kind"], "path_traversal");
    assert_eq!(
        bad_trav_json["errors"][0]["field"],
        "pronunciation.entries_file"
    );

    // 5. Invalid PronunciationTable control character -> exit 1 + field path.
    let bad_pron_path = work_dir.join("bad_pron.json");
    std::fs::write(
        &bad_pron_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "pronunciation": {
                "entries": {
                    "GPU": "吉皮\u{0007}优"
                }
            }
        }))
        .unwrap(),
    )
    .expect("write bad pronunciation profile");

    let bad_pron_out = Command::new(bin)
        .args([
            "check-policy",
            "--profile",
            bad_pron_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run check-policy bad pronunciation");
    assert!(!bad_pron_out.status.success());
    let bad_pron_json: serde_json::Value =
        serde_json::from_slice(&bad_pron_out.stdout).expect("parse bad pronunciation JSON");
    assert_eq!(bad_pron_json["valid"], false);
    assert_eq!(bad_pron_json["errors"][0]["kind"], "validation");
    assert_eq!(
        bad_pron_json["errors"][0]["field"],
        "pronunciation.entries.GPU"
    );

    let _ = std::fs::remove_dir_all(&work_dir);
}

#[cfg(all(feature = "native", feature = "cpu"))]
#[tokio::test]
#[ignore = "requires local Confucius4-R2T2 weights under R2T2_MODEL_DIR and 16k WAV under R2T2_BENCH_WAV"]
async fn parallel_r2t2_cpu_sidecar_streams_real_wav_and_reports_rtf() {
    use lfm3_duplex::{
        ParallelR2t2AsrAdapter, R2T2_ASR_WORKER_THREAD_NAME, R2t2SidecarBackend, R2t2SidecarConfig,
        TranscriptSource, TurnTranscriberPort,
    };

    let model_dir =
        std::env::var("R2T2_MODEL_DIR").unwrap_or_else(|_| "models/Confucius4-R2T2".to_string());
    let wav_path =
        std::env::var("R2T2_BENCH_WAV").expect("set R2T2_BENCH_WAV to a 16 kHz mono WAV file");
    let max_secs: f64 = std::env::var("R2T2_BENCH_MAX_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6.0);

    let mut cfg = R2t2SidecarConfig::new(&model_dir);
    cfg.backend = R2t2SidecarBackend::Cpu;
    let adapter = ParallelR2t2AsrAdapter::load(cfg).expect("load Confucius4-R2T2 on CPU");
    let stats = adapter.stats().clone();
    assert_eq!(stats.backend_label, "cpu");
    assert_eq!(stats.worker_thread_name, R2T2_ASR_WORKER_THREAD_NAME);

    let raw_bytes = std::fs::read(&wav_path).expect("read WAV");
    assert!(raw_bytes.len() > 44, "WAV file too short");
    // Locate `fmt ` and `data` subchunks supporting both PCM-16 (tag 1) and IEEE float32 (tag 3).
    let mut offset = 12usize;
    let mut fmt_tag = 1u16;
    let mut bits_per_sample = 16u16;
    let mut data_slice: &[u8] = &[];
    while offset + 8 <= raw_bytes.len() {
        let id = &raw_bytes[offset..offset + 4];
        let size =
            u32::from_le_bytes(raw_bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        offset += 8;
        let end = (offset + size).min(raw_bytes.len());
        if id == b"fmt " && end - offset >= 16 {
            fmt_tag = u16::from_le_bytes([raw_bytes[offset], raw_bytes[offset + 1]]);
            bits_per_sample = u16::from_le_bytes([raw_bytes[offset + 14], raw_bytes[offset + 15]]);
        } else if id == b"data" {
            data_slice = &raw_bytes[offset..end];
        }
        offset = offset.saturating_add(size + (size % 2));
    }
    let max_samples =
        ((max_secs * (AUDIO_IN_SAMPLE_RATE as f64)) as usize).max(AUDIO_IN_SAMPLES_PER_CHUNK);
    let pcm_16k: Vec<f32> = match (fmt_tag, bits_per_sample) {
        (3, 32) => data_slice
            .as_chunks::<4>()
            .0
            .iter()
            .take(max_samples)
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        (1, 16) => data_slice
            .as_chunks::<2>()
            .0
            .iter()
            .take(max_samples)
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32_768.0)
            .collect(),
        other => panic!("unsupported WAV format (fmt_tag, bits_per_sample) = {other:?}"),
    };
    let audio_secs = pcm_16k.len() as f64 / f64::from(AUDIO_IN_SAMPLE_RATE);

    let mut rx = adapter.subscribe();
    let t_stream = std::time::Instant::now();
    for chunk in pcm_16k.chunks(AUDIO_IN_SAMPLES_PER_CHUNK) {
        adapter.push_user_pcm(1, TurnEpoch(0), chunk, false);
    }
    let t_eos = std::time::Instant::now();
    adapter.push_user_pcm(1, TurnEpoch(1), &[], true);

    let mut partials = 0usize;
    let mut final_ev = None;
    while let Some(ev) = rx.recv().await {
        match ev.source {
            TranscriptSource::ParallelSidecarAsr { is_final: false } => {
                partials += 1;
            }
            TranscriptSource::ParallelSidecarAsr { is_final: true } => {
                final_ev = Some(ev);
                break;
            }
            _ => {}
        }
    }
    let total_wall_s = t_stream.elapsed().as_secs_f64();
    let tail_after_eos_ms = t_eos.elapsed().as_secs_f64() * 1000.0;
    let final_ev = final_ev.expect("must emit final sidecar transcript");
    let rtf = total_wall_s / audio_secs.max(1e-6);

    println!(
        "R2T2_CPU_BENCH backend={} precision={:?} thread={} load_ms={:.1} audio_s={:.2} wall_s={:.3} rtf={:.3} asr_compute_ms={:.1} tail_after_eos_ms={:.1} partials={} text={:?}",
        stats.backend_label,
        stats.precision,
        stats.worker_thread_name,
        stats.load_ms,
        audio_secs,
        total_wall_s,
        rtf,
        final_ev.transcript.asr_ms,
        tail_after_eos_ms,
        partials,
        final_ev.transcript.text,
    );
    assert!(
        !final_ev.transcript.text.trim().is_empty(),
        "expected non-empty Chinese/English transcript from real WAV"
    );
}
