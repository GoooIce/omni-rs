use std::path::PathBuf;

use burn::tensor::Device;
use lfm3_duplex::{
    AUDIO_IN_SAMPLE_RATE, AUDIO_IN_SAMPLES_PER_CHUNK, AUDIO_IN_TOKENS_PER_CHUNK,
    AUDIO_OUT_FRAMES_PER_CHUNK, AUDIO_OUT_SAMPLE_RATE, AUDIO_OUT_SAMPLES_PER_CHUNK, AudioOutput,
    BackgroundAction, CHUNK_MS, CODEBOOKS_PER_FRAME, ChunkDecisionKind, ChunkPrediction,
    ChunkRequest, ClauseAudioConfig, CompactionConfig, CompactionTriggerReason,
    DEFAULT_CODEBOOK_SIZE, DelegationHub, DelegationRequest, DemoScenario, DirectProbGateScorer,
    DuplexAudioFrontend, DuplexChunk, DuplexContract, DuplexLayout, DuplexSession, DuplexTokenIds,
    EpisodePrediction, ExternalPayload, FORMAT_NAME, FORMAT_VERSION, FrontModelPolicy,
    FrontModelSpec, FrontModelStepInput, FrontModelStepper, InMemoryBackchannelClip,
    InMemoryP1aFrontModel, IncomingChunkInput, InputSlot, MockSpeechSynthesizer, OpenAiChatRequest,
    OpenAiChatResponse, OpenAiStreamChunk, OutputSlot, P1aCoreMode, P1aCoreStepper,
    P1aGateConfigV2, PayloadSource, PayloadStatus, ProgressiveCompaction, ResetRequest, Result,
    ScriptedChunkSignal, ScriptedSpeakStep, ScriptedUtterance, SpeakMode, SpeechFrame,
    SpeechSynthesizer, base64_decode, base64_encode, parse_background_actions, pcm_f32_to_i16_b64,
    pcm_i16_b64_to_f32, percentile, read_http_request, run_demo_scenario,
    summarize_eval_predictions, validate_audio_in_pcm, validate_audio_out_pcm,
    validate_front_model_spec, validate_front_model_spec_with_policy, validate_front_text_model,
    validate_front_text_model_with_policy, write_wav_ieee_f32,
};
use omni_lfm3::{LoopCdRef, LoopRuntimeOptions, Precision, TextModel, config::Config};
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
    let mut frontend = DuplexAudioFrontend::new();
    let tone = IncomingChunkInput::voiced_tone(0.2, 440.0).audio_pcm;
    let first = frontend.push_chunk(&tone).expect("chunk 0 mel");
    assert_eq!(first.mel_frames, 14);
    assert!(first.rms_energy > 0.1);

    for _ in 0..3 {
        let steady = frontend.push_chunk(&tone).expect("steady-state mel");
        assert_eq!(steady.mel_frames, 16);
    }
    assert_eq!(frontend.chunks_ingested(), 4);
    let tail = frontend.finish().expect("finish audio stream");
    assert!(tail.frames > 0);
}

struct AlternatingStepper;

impl FrontModelStepper for AlternatingStepper {
    fn step(&mut self, input: FrontModelStepInput<'_>) -> Result<OutputSlot> {
        if input.chunk_index.is_multiple_of(2) {
            Ok(OutputSlot::silent())
        } else {
            let f = SpeechFrame::synthetic(input.chunk_index as u32, DEFAULT_CODEBOOK_SIZE);
            Ok(OutputSlot::spoken([f, f], "好"))
        }
    }
}

struct StrictCountingSynth {
    calls: u64,
}

impl SpeechSynthesizer for StrictCountingSynth {
    fn synthesize_frames(
        &mut self,
        _frames: &[SpeechFrame; AUDIO_OUT_FRAMES_PER_CHUNK],
    ) -> Result<Vec<f32>> {
        self.calls += 1;
        Ok(vec![0.125_f32; AUDIO_OUT_SAMPLES_PER_CHUNK])
    }
}

#[test]
fn silence_skip_never_invokes_speech_synthesizer() {
    let mut session = DuplexSession::new(
        DuplexContract::canonical(),
        AlternatingStepper,
        StrictCountingSynth { calls: 0 },
        DelegationHub::new(),
        CompactionConfig::default(),
    )
    .expect("create session");

    for idx in 0..6 {
        let report = session
            .step_chunk(IncomingChunkInput::silent())
            .expect("step chunk");
        assert_eq!(report.chunk.chunk_index, idx);
        assert_eq!(report.chunk.timestamp_ms, idx * u64::from(CHUNK_MS));
        assert_eq!(report.audio_out_pcm.len(), AUDIO_OUT_SAMPLES_PER_CHUNK);

        if idx % 2 == 0 {
            assert!(report.depth_decoder_skipped);
            assert!(report.audio_out_pcm.iter().all(|&s| s == 0.0));
        } else {
            assert!(!report.depth_decoder_skipped);
            assert!(
                report
                    .audio_out_pcm
                    .iter()
                    .all(|&s| (s - 0.125).abs() < 1e-6)
            );
        }
    }

    assert_eq!(session.synthesizer().calls, 3);
    let telemetry = session.telemetry();
    assert_eq!(telemetry.chunks_processed, 6);
    assert_eq!(telemetry.silent_chunks, 3);
    assert_eq!(telemetry.spoken_chunks, 3);
    assert_eq!(telemetry.depth_decoder_skips, 3);
    assert_eq!(telemetry.depth_decoder_calls, 3);
}

#[test]
fn demo_scenarios_verify_full_duplex_behaviors() {
    // 1. Listening + backchannel ("嗯").
    let backchannel = run_demo_scenario(DemoScenario::Backchannel).expect("backchannel");
    assert_eq!(backchannel.telemetry.spoken_chunks, 1);
    assert_eq!(backchannel.telemetry.depth_decoder_calls, 1);
    assert_eq!(backchannel.telemetry.depth_decoder_skips, 4);
    assert_eq!(backchannel.timeline[2].spoken_text, "嗯");

    // 2. Mid-speech barge-in yields immediately on chunk 2.
    let barge_in = run_demo_scenario(DemoScenario::BargeIn).expect("barge-in");
    assert_eq!(barge_in.timeline[0].mode, "spoken");
    assert_eq!(barge_in.timeline[1].mode, "spoken");
    assert_eq!(barge_in.timeline[2].mode, "silent");
    assert!(barge_in.timeline[2].depth_decoder_skipped);
    assert_eq!(barge_in.timeline[3].mode, "silent");
    assert_eq!(barge_in.telemetry.depth_decoder_calls, 2);

    // 3. Side-talk ignore keeps zero DepthDecoder calls across all chunks.
    let side_talk = run_demo_scenario(DemoScenario::SideTalk).expect("side-talk");
    assert_eq!(side_talk.telemetry.spoken_chunks, 0);
    assert_eq!(side_talk.telemetry.depth_decoder_calls, 0);
    assert_eq!(
        side_talk.telemetry.depth_decoder_skips,
        side_talk.telemetry.chunks_processed
    );

    // 4. Async partial + final delegation injection without pausing audio.
    let async_deleg = run_demo_scenario(DemoScenario::AsyncDelegation).expect("async delegation");
    assert_eq!(async_deleg.telemetry.actions_dispatched, 2);
    assert_eq!(async_deleg.telemetry.external_payloads_drained, 3);
    assert_eq!(
        async_deleg.timeline[1].drained_payload_statuses,
        vec![PayloadStatus::Final]
    );
    assert_eq!(
        async_deleg.timeline[2].drained_payload_statuses,
        vec![PayloadStatus::Partial]
    );
    assert_eq!(
        async_deleg.timeline[4].drained_payload_statuses,
        vec![PayloadStatus::Final]
    );
    assert!(async_deleg.timeline[2].spoken_text.contains("进展"));
    assert!(async_deleg.timeline[4].spoken_text.contains("结果来了"));

    // 5. Progressive compaction defers during speech and rebuilds KV on first silent chunk.
    let compaction = run_demo_scenario(DemoScenario::Compaction).expect("compaction");
    assert_eq!(compaction.telemetry.compactions_deferred_for_speech, 1);
    assert_eq!(compaction.telemetry.compactions_executed, 1);
    assert!(!compaction.timeline[3].compaction_triggered);
    assert!(compaction.timeline[3].compaction_pending);
    assert!(!compaction.timeline[4].compaction_triggered);
    assert!(compaction.timeline[4].compaction_pending);
    assert!(compaction.timeline[5].compaction_triggered);
    assert!(!compaction.timeline[5].compaction_pending);
    assert_eq!(compaction.compacted_segments, 1);
    assert_eq!(
        compaction.stripped_audio_in_tokens,
        3 * AUDIO_IN_TOKENS_PER_CHUNK
    );
    assert_eq!(
        compaction.stripped_audio_out_frames,
        3 * AUDIO_OUT_FRAMES_PER_CHUNK
    );
}

#[test]
fn progressive_compaction_triggers_on_token_budget_and_rejects_out_of_order() {
    let mut compaction = ProgressiveCompaction::new(CompactionConfig {
        active_window_chunks: 100,
        max_active_tokens: 40,
        min_fold_batch_chunks: 1,
    })
    .expect("valid compaction config");

    let frame = SpeechFrame::synthetic(1, DEFAULT_CODEBOOK_SIZE);
    let long_chinese = "这是一段很长的中文对话内容用来测试按词元预算触发渐进压缩逻辑";

    // Chunk 0 (spoken): fits under or near budget.
    let c0 = DuplexChunk::new(
        0,
        InputSlot {
            audio_in_tokens: [1, 2],
            user_text: Some(long_chinese.into()),
            context_text: None,
            external_payloads: Vec::new(),
        },
        OutputSlot::spoken([frame, frame], "收到"),
    );
    assert!(compaction.record_chunk(c0).expect("record c0").is_none());

    // Chunk 1 (spoken): exceeds token budget but MUST defer because model is speaking.
    let c1 = DuplexChunk::new(
        1,
        InputSlot {
            audio_in_tokens: [3, 4],
            user_text: Some(long_chinese.into()),
            context_text: None,
            external_payloads: Vec::new(),
        },
        OutputSlot::spoken([frame, frame], "继续说明"),
    );
    assert!(compaction.record_chunk(c1).expect("record c1").is_none());
    assert!(compaction.has_pending_rebuild());

    // Chunk 2 (silent): executes compaction with TokenBudgetExceeded and rebuild_kv_required = true.
    let c2 = DuplexChunk::new(2, InputSlot::audio_only([0, 0]), OutputSlot::silent());
    let plan = compaction
        .record_chunk(c2)
        .expect("record c2")
        .expect("compaction plan on silent chunk");
    assert_eq!(plan.triggered_at_chunk, 2);
    assert_eq!(plan.reason, CompactionTriggerReason::TokenBudgetExceeded);
    assert!(plan.rebuild_kv_required);
    assert!(!compaction.has_pending_rebuild());
    assert!(plan.active_tokens_after <= 40);

    let prefix = compaction.render_rebuild_prefix(&DuplexContract::canonical().control_tokens);
    assert!(prefix.contains("<|duplex_compacted|>"));
    assert!(prefix.contains("收到"));

    // Non-monotonic chunk index is rejected.
    let bad_order = DuplexChunk::new(5, InputSlot::audio_only([0, 0]), OutputSlot::silent());
    assert!(compaction.record_chunk(bad_order).is_err());
}

#[test]
fn openai_compatible_delegation_request_and_response_codecs() {
    let req = DelegationRequest {
        task_id: "deleg-42".into(),
        instruction: "请对比两套音频切片方案的延迟".into(),
        context_summary: Some("用户刚确认目标平台是 Apple Silicon".into()),
        model_hint: Some("gpt-5.4".into()),
        stream_partial: true,
        issued_at_chunk: 5,
    };

    let openai_req =
        OpenAiChatRequest::from_delegation("fallback-model", Some("你是后台深度推理助手"), &req)
            .expect("build openai request");
    assert_eq!(openai_req.model, "gpt-5.4");
    assert!(openai_req.stream);
    assert_eq!(openai_req.messages.len(), 2);
    let body = openai_req.to_json_string().expect("serialize request");
    assert!(body.contains("Apple Silicon"));

    let response_json = json!({
        "id": "chatcmpl-1",
        "model": "gpt-5.4",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "160ms 原生 12.5Hz 方案无需重训音频编码器。"
            },
            "finish_reason": "stop"
        }]
    })
    .to_string();
    let final_payload = OpenAiChatResponse::parse_into_payload(&response_json, "deleg-42", 1)
        .expect("parse response");
    assert_eq!(final_payload.status, PayloadStatus::Final);
    assert_eq!(final_payload.source, PayloadSource::BackendDelegation);
    assert!(final_payload.content.contains("160ms"));

    // SSE streaming chunks: partial delta, [DONE], and finish_reason final.
    let sse_partial = r#"data: {"id":"c1","choices":[{"index":0,"delta":{"content":"先核对"},"finish_reason":null}]}"#;
    let partial = OpenAiStreamChunk::parse_sse_line(sse_partial, "deleg-42", 1)
        .expect("parse partial")
        .expect("some partial");
    assert_eq!(partial.status, PayloadStatus::Partial);
    assert_eq!(partial.content, "先核对");

    let sse_finish = r#"data: {"id":"c1","choices":[{"index":0,"delta":{"content":"完成。"},"finish_reason":"stop"}]}"#;
    let finished = OpenAiStreamChunk::parse_sse_line(sse_finish, "deleg-42", 2)
        .expect("parse final")
        .expect("some final");
    assert_eq!(finished.status, PayloadStatus::Final);
    assert_eq!(finished.content, "完成。");

    assert!(
        OpenAiStreamChunk::parse_sse_line("data: [DONE]", "deleg-42", 3)
            .expect("done line")
            .is_none()
    );
}

#[test]
fn front_model_guard_enforces_single_pass_t1_and_rejects_loop_adapter() {
    // 1. Pure spec validation.
    let ok_spec = FrontModelSpec {
        num_hidden_layers: 24,
        loop_adapter_installed: false,
        active_loop_depth: 1,
        umolt_adapter_installed: false,
        umolt_is_single_pass_ced: true,
        codec_sample_rate: Some(AUDIO_OUT_SAMPLE_RATE),
        depth_codebooks: Some(CODEBOOKS_PER_FRAME),
    };
    assert!(validate_front_model_spec(&ok_spec).is_ok());

    // Single-pass U-LFM3 CED-Hybrid (R=1, empty mola_layers) is permitted.
    let mut ced_spec = ok_spec.clone();
    ced_spec.umolt_adapter_installed = true;
    ced_spec.umolt_is_single_pass_ced = true;
    assert!(validate_front_model_spec(&ced_spec).is_ok());

    // Multi-pass U-MoLT with MoLA is rejected.
    let mut bad_umolt = ced_spec;
    bad_umolt.umolt_is_single_pass_ced = false;
    assert!(validate_front_model_spec(&bad_umolt).is_err());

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
        umolt_adapter_installed: false,
        umolt_is_single_pass_ced: true,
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

    // Reject loop_depth == 0, loop_depth > max_passes, loop_depth > 1 without adapter,
    // and incompatible multi-pass U-MoLT even under ExperimentalLoop.
    let mut zero_depth = ok_spec.clone();
    zero_depth.loop_adapter_installed = true;
    zero_depth.active_loop_depth = 0;
    assert!(validate_front_model_spec_with_policy(&zero_depth, exp_t2).is_err());

    let mut no_adapter_t2 = ok_spec.clone();
    no_adapter_t2.active_loop_depth = 2;
    assert!(validate_front_model_spec_with_policy(&no_adapter_t2, exp_t2).is_err());

    let mut too_deep = ok_spec.clone();
    too_deep.loop_adapter_installed = true;
    too_deep.active_loop_depth = 3;
    assert!(validate_front_model_spec_with_policy(&too_deep, exp_t2).is_err());

    let mut bad_umolt = ok_spec;
    bad_umolt.umolt_adapter_installed = true;
    bad_umolt.umolt_is_single_pass_ced = false;
    assert!(validate_front_model_spec_with_policy(&bad_umolt, exp_t2).is_err());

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
fn mock_synthesizer_produces_valid_finite_pcm() {
    let mut synth = MockSpeechSynthesizer::new();
    let frame = SpeechFrame::synthetic(3, DEFAULT_CODEBOOK_SIZE);
    let pcm = synth
        .synthesize_frames(&[frame, frame])
        .expect("mock synth");
    validate_audio_out_pcm(&pcm).expect("valid 24kHz 160ms pcm");
    assert_eq!(synth.synthesis_calls, 1);
    assert_eq!(synth.frames_synthesized, 2);
}

fn synthetic_v6_tokens() -> DuplexTokenIds {
    DuplexTokenIds {
        bos_id: 124_894,
        chunk_start_id: 125_015,
        chunk_end_id: 125_016,
        input_start_id: 124_899,
        output_start_id: 124_900,
        audio_in_id: 125_031,
        audio_start_id: 125_012,
        audio_out_id: 125_032,
        user_text_start_id: 125_017,
        context_text_start_id: 124_903,
        compacted_summary_start_id: 124_904,
        external_partial_start_id: 124_907,
        external_final_start_id: 124_908,
        silent_token_id: 125_014,
        speech_token_id: 125_018,
        speech_text_token_id: 125_015,
        speech_cont_token_id: 125_018,
        mid_text_end_token_id: 125_016,
        bg_action_id: 124_905,
        placeholder_ids: vec![125_031, 125_032, 125_030, 125_029],
        audio_eos_code: 2016,
        codebook_size: 2017,
        num_codebooks: CODEBOOKS_PER_FRAME,
        maskgit_schedule: vec![4, 4, 4],
    }
}

#[test]
fn engine_layout_and_v6_onset_only_state_transitions() {
    assert_eq!(
        DuplexLayout::from_name("v6_onset_only").unwrap(),
        DuplexLayout::V6OnsetOnly
    );
    assert_eq!(
        DuplexLayout::from_name("v4_compact").unwrap(),
        DuplexLayout::V4Compact
    );
    assert_eq!(DuplexLayout::from_name("v3").unwrap(), DuplexLayout::V3);
    assert!(DuplexLayout::from_name("v99_unknown").is_err());

    assert!(DuplexLayout::V6OnsetOnly.is_compact());
    assert!(DuplexLayout::V6OnsetOnly.is_onset_only());
    assert_eq!(DuplexLayout::V6OnsetOnly.default_max_text_tokens(), 7);
    assert!(DuplexLayout::V4Compact.is_compact());
    assert!(!DuplexLayout::V4Compact.is_onset_only());
    assert!(!DuplexLayout::V3.is_compact());

    let tokens = synthetic_v6_tokens();
    tokens.validate().expect("valid v6 tokens");

    // Reject duplicate 3-way decision IDs or invalid MaskGIT schedule.
    let mut bad_dup = tokens.clone();
    bad_dup.speech_cont_token_id = bad_dup.silent_token_id;
    assert!(bad_dup.validate().is_err());

    let mut bad_sched = tokens.clone();
    bad_sched.maskgit_schedule = vec![4, 4, 3];
    assert!(bad_sched.validate().is_err());

    // 3-way decision routing under v6_onset_only.
    assert_eq!(
        tokens.decide_chunk(DuplexLayout::V6OnsetOnly, 5.0, 4.9, 4.8),
        ChunkDecisionKind::Silent
    );
    assert_eq!(
        tokens.decide_chunk(DuplexLayout::V6OnsetOnly, 1.0, 3.2, 2.9),
        ChunkDecisionKind::SpeechText
    );
    assert_eq!(
        tokens.decide_chunk(DuplexLayout::V6OnsetOnly, 1.0, 2.5, 4.1),
        ChunkDecisionKind::SpeechCont
    );
    // Binary fallback under v3.
    assert_eq!(
        tokens.decide_chunk(DuplexLayout::V3, 1.0, 0.0, 2.5),
        ChunkDecisionKind::SpeechText
    );

    // v6_onset_only onset vs mid-span delimiter & suppression contract.
    let (onset_delim, onset_suppress) = tokens.text_burst_rules(DuplexLayout::V6OnsetOnly, false);
    assert_eq!(onset_delim, tokens.audio_start_id);
    assert!(!onset_suppress.contains(&tokens.audio_start_id));
    assert!(onset_suppress.contains(&tokens.mid_text_end_token_id));

    let (mid_delim, mid_suppress) = tokens.text_burst_rules(DuplexLayout::V6OnsetOnly, true);
    assert_eq!(mid_delim, tokens.mid_text_end_token_id);
    assert!(mid_suppress.contains(&tokens.audio_start_id));
    assert!(!mid_suppress.contains(&tokens.mid_text_end_token_id));

    // v4_compact always uses <|audio_start|> even mid-span.
    let (v4_mid_delim, _) = tokens.text_burst_rules(DuplexLayout::V4Compact, true);
    assert_eq!(v4_mid_delim, tokens.audio_start_id);
}

#[test]
fn engine_chunk_input_encoding_and_background_action_parsing() {
    let tokens = synthetic_v6_tokens();
    let chunk = DuplexChunk::new(
        2,
        InputSlot {
            audio_in_tokens: [1, 2],
            user_text: Some("你好".into()),
            context_text: Some("quiet".into()),
            external_payloads: vec![
                ExternalPayload {
                    task_id: "t1".into(),
                    source: PayloadSource::Tool,
                    status: PayloadStatus::Partial,
                    sequence: 1,
                    content: "半成品".into(),
                    structured: None,
                },
                ExternalPayload {
                    task_id: "t1".into(),
                    source: PayloadSource::Tool,
                    status: PayloadStatus::Final,
                    sequence: 2,
                    content: "完成".into(),
                    structured: None,
                },
            ],
        },
        OutputSlot::silent(),
    );

    let (ids, audio_pos) = tokens
        .encode_chunk_input_ids(DuplexLayout::V6OnsetOnly, &chunk, false, |s| {
            Ok(vec![s.len() as u32])
        })
        .expect("encode v6 chunk");
    assert_eq!(audio_pos, [1, 2]);
    assert_eq!(ids[0], tokens.input_start_id);
    assert_eq!(ids[1], tokens.audio_in_id);
    assert_eq!(ids[2], tokens.audio_in_id);
    assert!(ids.contains(&tokens.user_text_start_id));
    assert!(ids.contains(&tokens.context_text_start_id));
    assert!(ids.contains(&tokens.external_partial_start_id));
    assert!(ids.contains(&tokens.external_final_start_id));
    assert_eq!(*ids.last().unwrap(), tokens.output_start_id);

    // v3 with pending_chunk_end shifts audio positions by +2 (chunk_end + chunk_start).
    let (v3_ids, v3_audio_pos) = tokens
        .encode_chunk_input_ids(DuplexLayout::V3, &chunk, true, |_| Ok(vec![42]))
        .expect("encode v3 chunk");
    assert_eq!(v3_ids[0], tokens.chunk_end_id);
    assert_eq!(v3_ids[1], tokens.chunk_start_id);
    assert_eq!(v3_ids[2], tokens.input_start_id);
    assert_eq!(v3_audio_pos, [3, 4]);

    let parsed = parse_background_actions(&[
        "tool[htl_01]: search_hotel".into(),
        "delegate[db_02]: explain index scan".into(),
        "   ".into(),
    ]);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0]["kind"], "tool_call");
    assert_eq!(parsed[0]["task_id"], "htl_01");
    assert_eq!(parsed[0]["tool_name"], "search_hotel");
    assert_eq!(parsed[1]["kind"], "backend_delegation");
    assert_eq!(parsed[1]["task_id"], "db_02");
    assert_eq!(parsed[1]["instruction"], "explain index scan");
}

#[test]
fn engine_latency_summary_and_wav_roundtrip() {
    assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 50.0) - 25.0).abs() < 1e-6);
    assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 95.0) - 38.5).abs() < 1e-6);

    let preds = vec![EpisodePrediction {
        episode_id: "ep_0".into(),
        chunks: vec![
            ChunkPrediction {
                chunk_index: 0,
                is_silent: true,
                decision_kind: ChunkDecisionKind::Silent,
                spoken_text: String::new(),
                background_actions: Vec::new(),
                latency_ms: 15.0,
                decision_logits: None,
                text_token_ids: None,
                text_top1_logits: None,
                post_bg_ce_logits: None,
            },
            ChunkPrediction {
                chunk_index: 1,
                is_silent: false,
                decision_kind: ChunkDecisionKind::SpeechText,
                spoken_text: "好的".into(),
                background_actions: Vec::new(),
                latency_ms: 80.0,
                decision_logits: None,
                text_token_ids: None,
                text_top1_logits: None,
                post_bg_ce_logits: None,
            },
            ChunkPrediction {
                chunk_index: 2,
                is_silent: false,
                decision_kind: ChunkDecisionKind::SpeechCont,
                spoken_text: String::new(),
                background_actions: Vec::new(),
                latency_ms: 40.0,
                decision_logits: None,
                text_token_ids: None,
                text_top1_logits: None,
                post_bg_ce_logits: None,
            },
        ],
        num_decoded_audio_frames: 4,
        num_spoken_spans: 1,
        decoded_audio_wav: None,
        asr_transcript: None,
    }];
    let summary = summarize_eval_predictions(&preds, Precision::F16, DuplexLayout::V6OnsetOnly);
    assert!(summary.meets_realtime_budget);
    assert_eq!(summary.total_chunks, 3);
    assert_eq!(summary.depth_decoder_calls, 2);
    assert_eq!(summary.depth_decoder_skips, 1);
    assert_eq!(summary.silent.count, 1);
    assert_eq!(summary.speech_text.count, 1);
    assert_eq!(summary.speech_cont.count, 1);

    // IEEE float32 WAV writer round-trips cleanly through omni_lfm3::media_io::decode_wav.
    let tmp_wav = std::env::temp_dir().join("lfm3_duplex_wav_roundtrip_test.wav");
    let samples: Vec<f32> = (0..1600)
        .map(|i| ((i as f32) * 0.05).sin() * 0.25)
        .collect();
    write_wav_ieee_f32(&tmp_wav, &samples, 16_000).expect("write wav");
    let bytes = std::fs::read(&tmp_wav).expect("read wav");
    let _ = std::fs::remove_file(&tmp_wav);
    let decoded =
        omni_lfm3::media_io::decode_wav(&bytes, &std::sync::atomic::AtomicBool::new(false))
            .expect("decode wav");
    assert_eq!(decoded.len(), samples.len());
    let max_diff = decoded
        .iter()
        .zip(samples.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-6, "max_diff={max_diff}");
}

#[test]
fn demo_base64_and_pcm_i16_roundtrip() {
    // Standard RFC 4648 test vectors (0, 1, 2, 3, 6 bytes + arbitrary binary).
    assert_eq!(base64_encode(b""), "");
    assert_eq!(base64_encode(b"f"), "Zg==");
    assert_eq!(base64_encode(b"fo"), "Zm8=");
    assert_eq!(base64_encode(b"foo"), "Zm9v");
    assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");

    for raw in [
        &b""[..],
        &b"f"[..],
        &b"fo"[..],
        &b"foo"[..],
        &b"foobar"[..],
        &[0u8, 1, 2, 127, 128, 254, 255],
    ] {
        let enc = base64_encode(raw);
        let dec = base64_decode(&enc).expect("decode valid base64");
        assert_eq!(dec, raw);
    }

    // Rejects invalid lengths, non-base64 chars, and misplaced padding.
    assert!(base64_decode("abc").is_err());
    assert!(base64_decode("ab$d").is_err());
    assert!(base64_decode("Zg==Zg==").is_err());

    // 160 ms 16 kHz PCM f32 -> i16 base64 -> f32 roundtrip within 16-bit quantization error.
    let pcm_in: Vec<f32> = (0..AUDIO_IN_SAMPLES_PER_CHUNK)
        .map(|i| ((i as f32) * 0.037).sin() * 0.85)
        .collect();
    let b64 = pcm_f32_to_i16_b64(&pcm_in);
    let pcm_out = pcm_i16_b64_to_f32(&b64).expect("decode i16 b64");
    assert_eq!(pcm_out.len(), AUDIO_IN_SAMPLES_PER_CHUNK);
    let max_err = pcm_in
        .iter()
        .zip(pcm_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-4, "max_err={max_err}");

    // Odd byte length rejected as invalid int16 PCM.
    assert!(pcm_i16_b64_to_f32(&base64_encode(&[1u8, 2, 3])).is_err());
}

#[test]
fn demo_http_request_parser_and_json_dtos() {
    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        step: usize,
    }
    impl std::io::Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.step).min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    // 1. Clean EOF returns Ok(None).
    let mut empty = std::io::Cursor::new(Vec::<u8>::new());
    assert!(read_http_request(&mut empty).expect("eof").is_none());

    // 2. GET with query string strips query portion cleanly.
    let raw_get = b"GET /api/health?verbose=1 HTTP/1.1\r\nHost: 127.0.0.1:8866\r\n\r\n";
    let mut get_reader = std::io::Cursor::new(&raw_get[..]);
    let get_req = read_http_request(&mut get_reader)
        .expect("parse get")
        .expect("some req");
    assert_eq!(get_req.method, "GET");
    assert_eq!(get_req.path, "/api/health");
    assert!(get_req.body.is_empty());

    // 3. Fragmented POST with Content-Length + ChunkRequest serde defaults.
    let body_json = r#"{"user_text":"门锁密码是多少","external_payloads":[{"task_id":"htl_01","status":"partial","content":"初筛460元"}]}"#;
    let raw_post = format!(
        "POST /api/chunk HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body_json.len(),
        body_json
    );
    let mut frag_reader = ChunkedReader {
        data: raw_post.as_bytes(),
        pos: 0,
        step: 7,
    };
    let post_req = read_http_request(&mut frag_reader)
        .expect("parse fragmented post")
        .expect("some post");
    assert_eq!(post_req.method, "POST");
    assert_eq!(post_req.path, "/api/chunk");
    assert_eq!(post_req.body, body_json.as_bytes());

    let parsed: ChunkRequest = serde_json::from_slice(&post_req.body).expect("parse ChunkRequest");
    assert_eq!(parsed.user_text.as_deref(), Some("门锁密码是多少"));
    assert_eq!(parsed.external_payloads.len(), 1);
    let ext: ExternalPayload = parsed.external_payloads[0].clone().into();
    assert_eq!(ext.task_id, "htl_01");
    assert_eq!(ext.source, PayloadSource::Tool);
    assert_eq!(ext.status, PayloadStatus::Partial);
    assert_eq!(ext.sequence, 1);

    let reset: ResetRequest =
        serde_json::from_str(r#"{"compacted_summary":"密码482906"}"#).expect("parse ResetRequest");
    assert_eq!(reset.compacted_summary.as_deref(), Some("密码482906"));
    assert_eq!(reset.seed, None);

    // 4. Oversized Content-Length rejected before allocating.
    let raw_huge = b"POST /api/chunk HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n";
    let mut huge_reader = std::io::Cursor::new(&raw_huge[..]);
    assert!(read_http_request(&mut huge_reader).is_err());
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
