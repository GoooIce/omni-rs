//! Deterministic, zero-network, zero-real-subprocess, weight-free behavior test suite for
//! PR #01 (`ADR-0025`: Unified `Execution runtime`, pure Sans-I/O `JobLedger`, unified
//! `Side-effect gate`, Tier 0/1/2A/2B ACP, and 4-bucket `TimrMetricsProjection`).
//!
//! Every test drives the system strictly through the public seams:
//! - Pure Sans-I/O [`TurnStateCore`] (`new` / `try_new` / `reduce` / `snapshot`);
//! - Strictly 3-entry [`ExecutionRuntime`] (`bind_session` / `dispatch` / `snapshot`);
//! - In-memory test doubles [`ScriptedLlmAdapter`] & [`InMemoryAcpScriptAdapter`].

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use lfm3_duplex::{
    ARTIFACT_FOLD_THRESHOLD_BYTES, AcpConfig, ArtifactRef, AsyncTaskStatus, AsyncToolExecutor,
    BackendDelegationConfig, ConfirmationOutcome, DELEGATE_ACP_TOOL_NAME, DuplexEvent, ExecCommand,
    ExecEvent, ExecutionRuntime, ExecutionRuntimeConfig, ExecutionTier, ExternalStreamTicket,
    FillerAudioCache, FlywheelJsonlProjection, ForegroundToolTrigger, InMemoryAcpScriptAdapter,
    InterfaceMismatchKind, InvariantAuditProjection, JobId, JobStartSpec, LedgerProjection,
    LedgerRecord, LiveP1aChunkOutput, LiveUserTranscript, LlmToolCall, LlmTurnResponse, MediaSlab,
    P1aClientControl, P1aLiveState, P1aServerMessage, ParsedToolCall, PendingAnnouncement,
    PermissionOrigin, PreSpeakRouteTrigger, PromotionReason, ScriptedLlmAdapter, SessionAction,
    SessionOutcome, SyncToolExecutor, TimrBucket, TimrMetricsProjection, ToolExecMode,
    ToolObservation, ToolRegistry, ToolRouteDecision, ToolSideEffect, ToolSpec, TranscriptSource,
    TransportEgress, TransportIngress, TurnCoreConfig, TurnDelta, TurnEffect, TurnEpoch, TurnEvent,
    TurnStateCore, fold_ledger, parse_flywheel_jsonl_to_records,
};
use serde_json::{Value, json};

fn make_chunk_output(chunk_index: u64, turn_id: u64, state: P1aLiveState) -> LiveP1aChunkOutput {
    LiveP1aChunkOutput {
        chunk_index,
        turn_id,
        turn_epoch: 0,
        state,
        event: None,
        flush_playback: false,
        text_delta: String::new(),
        audio_pcm_24k: None,
        audio_frame_count: 0,
        p_spk: 0.0,
        p_bc: 0.0,
        p_barge: 0.0,
        rms_db: -55.0,
        snr_db: 0.0,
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
    }
}

fn make_transcript(turn_id: u64, text: &str) -> LiveUserTranscript {
    LiveUserTranscript {
        turn_id,
        text: text.to_string(),
        asr_ms: 12.0,
        eou_ms: None,
        interrupted: false,
        skipped: false,
        prepare_audio_ms: 2.0,
        prefill_ms: 4.0,
        decode_ms: 6.0,
        decode_steps: 4,
        audio_ms: 480,
        kv_compacted: false,
        kv_compaction: None,
        captured_pcm_16k: None,
    }
}

fn core_cfg_from_runtime(
    rt: &ExecutionRuntime,
    escalation_enabled: bool,
    background_delegation_enabled: bool,
) -> TurnCoreConfig {
    let snap = rt.snapshot();
    TurnCoreConfig {
        ws_epoch: 11,
        tools_enabled: true,
        tool_router_enabled: true,
        escalation_enabled,
        background_delegation_enabled,
        tier1_single_tool_budget_ms: snap.tier1_single_tool_budget_ms,
        tier1_total_tool_budget_ms: snap.tier1_total_tool_budget_ms,
        tier1_max_tool_rounds: snap.tier1_max_tool_rounds,
        escalation_first_clause_ms: snap.escalation_first_clause_ms,
        escalation_total_ms: snap.escalation_total_ms,
        filler_grace_ms: 250,
        escalation_filler_grace_ms: 250,
        announcement_idle_ms: 1_000,
        confirmation_timeout_ms: 5_000,
        filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
            vec![vec![111_i16; 320]],
            vec![vec![222_i16; 320]],
        )),
        tool_specs: snap.tool_specs,
        ..TurnCoreConfig::default()
    }
}

fn surrender_all(effects: Vec<TurnEffect>) {
    for eff in effects {
        match eff {
            TurnEffect::Session(act) => match act {
                SessionAction::StepChunk { cap, .. } => {
                    let _ = cap.surrender();
                }
                SessionAction::RunPostTurnAsr { cap } => {
                    let _ = cap.surrender();
                }
                SessionAction::InjectToolAndSpeak { cap, .. }
                | SessionAction::SpeakDirectFallback { cap, .. }
                | SessionAction::BeginExternalSpeak { cap, .. } => {
                    let _ = cap.surrender();
                }
                SessionAction::PlayFillerClip { cap, .. }
                | SessionAction::RegisterExternalFiller { cap, .. } => {
                    let _ = cap.surrender();
                }
                SessionAction::SpeakAnnouncement { cap, .. } => {
                    let _ = cap.surrender();
                }
                SessionAction::ApplySessionSummary { cap, .. } => {
                    let _ = cap.surrender();
                }
                SessionAction::ReloadHarness { cap, .. } => {
                    let _ = cap.surrender();
                }
                _ => {}
            },
            TurnEffect::Exec(cmd) => cmd.surrender_caps(),
            _ => {}
        }
    }
}

fn audit_delta(
    core: &TurnStateCore,
    delta: &TurnDelta,
    audit: &mut InvariantAuditProjection,
    records: &mut Vec<LedgerRecord<DuplexEvent>>,
) {
    for rec in &delta.audit_records {
        audit.apply(rec, core.media_slab());
        records.push(rec.clone());
    }
}

fn step_audio(
    core: &mut TurnStateCore,
    now_ms: u64,
    output: LiveP1aChunkOutput,
    audit: &mut InvariantAuditProjection,
    records: &mut Vec<LedgerRecord<DuplexEvent>>,
) -> TurnDelta {
    let d0 = core.reduce(TurnEvent::Transport {
        now_ms,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0_f32; lfm3_duplex::AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    audit_delta(core, &d0, audit, records);
    let cap = d0
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            _ => None,
        })
        .expect("expected StepChunk cap");
    let d1 = core.reduce(TurnEvent::SessionDone {
        now_ms: now_ms + 5,
        outcome: SessionOutcome::ChunkStepped {
            receipt: cap.consume_into_receipt(),
            output,
        },
    });
    audit_delta(core, &d1, audit, records);
    d1
}

/// Drives UnifiedPreSpeak -> RouteDecided(`escalate_foreground`) -> ContextFetched ->
/// dispatches `ExecCommand::Start(Tier1ForegroundLoop)` into `ExecutionRuntime` and returns the
/// allocated `JobId`.
fn start_tier1_via_core_and_runtime(
    core: &mut TurnStateCore,
    rt: &ExecutionRuntime,
    now_ms: u64,
    turn_id: u64,
    user_text: &str,
    audit: &mut InvariantAuditProjection,
    records: &mut Vec<LedgerRecord<DuplexEvent>>,
) -> JobId {
    let d_tr = core.reduce(TurnEvent::TranscriptReady {
        now_ms,
        turn_id,
        turn_epoch: core.snapshot().turn_epoch,
        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
        transcript: make_transcript(turn_id, user_text),
    });
    audit_delta(core, &d_tr, audit, records);

    let mut pre = make_chunk_output(turn_id, turn_id, P1aLiveState::Listening);
    pre.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: core.snapshot().turn_epoch.0,
        turn_id,
        chunk_index: turn_id,
        p_spk: 0.94,
        p_bc: 0.01,
        onset_h_t: vec![0.3, 0.4],
    });
    let d_pre = step_audio(core, now_ms + 10, pre, audit, records);
    let ctx_purpose = d_pre
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .expect("expected FetchConversationContext for UnifiedPreSpeak");

    let d_ctx = core.reduce(TurnEvent::SessionDone {
        now_ms: now_ms + 20,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: ctx_purpose,
            snapshot: Default::default(),
        },
    });
    audit_delta(core, &d_ctx, audit, records);
    let (route_id, route_ep) = d_ctx
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::RouteTurn {
                route_id,
                turn_epoch,
                ..
            }) => Some((route_id, turn_epoch)),
            _ => None,
        })
        .expect("expected ExecCommand::RouteTurn");

    let d_dec = core.reduce(TurnEvent::Exec {
        now_ms: now_ms + 30,
        event: ExecEvent::RouteDecided {
            route_id,
            turn_epoch: route_ep,
            decision: ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: "escalate_foreground".into(),
                confidence: 0.96,
                probabilities: BTreeMap::from([("escalate_foreground".into(), 0.96)]),
                latency_ms: 8.0,
                fallback_reason: None,
            },
        },
    });
    audit_delta(core, &d_dec, audit, records);
    let esc_ctx = d_dec
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .expect("expected FetchConversationContext for Tier1ForegroundLoop");

    let d_start = core.reduce(TurnEvent::SessionDone {
        now_ms: now_ms + 35,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: esc_ctx,
            snapshot: Default::default(),
        },
    });
    audit_delta(core, &d_start, audit, records);

    let mut started_job_id = None;
    for eff in d_start.effects {
        if let TurnEffect::Exec(cmd) = eff {
            if let ExecCommand::Start { ref job_id, .. } = cmd {
                started_job_id = Some(job_id.clone());
            }
            rt.dispatch(cmd)
                .expect("ExecutionRuntime::dispatch(Start Tier1) must succeed");
        }
    }
    started_job_id.expect("expected ExecCommand::Start(Tier1ForegroundLoop)")
}

// ============================================================================
// 1. Tier 0: 0/1-slot deterministic local micro-command without 2B arg extraction
// ============================================================================

#[tokio::test]
async fn tier0_local_micro_command_returns_deterministically_without_network_or_2b_extraction() {
    let rt = ExecutionRuntime::builder()
        .registry(Arc::new(ToolRegistry::with_builtins()))
        .build()
        .expect("build runtime");
    let mut stream = rt.bind_session(11);

    let mut cfg = core_cfg_from_runtime(&rt, false, false);
    cfg.tool_router_enabled = false;
    let mut core = TurnStateCore::try_new(cfg).expect("valid config");
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let mut out = make_chunk_output(1, 1, P1aLiveState::Listening);
    out.event = Some("TOOL_CALL_TRIGGERED".into());
    out.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-time-1".into(),
        turn_epoch: 0,
        turn_id: 1,
        user_text: "现在几点了".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=get_current_time></function></tool_call>".into(),
            name: "get_current_time".into(),
            arguments: BTreeMap::new(),
        },
    });
    let d1 = step_audio(&mut core, 100, out, &mut audit, &mut records);
    let mut dispatched = false;
    for eff in d1.effects {
        if let TurnEffect::Exec(cmd) = eff {
            assert!(matches!(
                cmd,
                ExecCommand::Start {
                    spec: JobStartSpec::Tier0Tool { .. },
                    ..
                }
            ));
            rt.dispatch(cmd).expect("dispatch Tier0Tool");
            dispatched = true;
        }
    }
    assert!(dispatched);

    let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
        .await
        .expect("Tier 0 tool timeout")
        .expect("stream open");
    assert!(matches!(
        ev,
        ExecEvent::ForegroundToolFinished {
            ref call_id,
            result: Ok(ref s),
            ..
        } if call_id == "tc-time-1" && !s.is_empty()
    ));

    let d_fin = core.reduce(TurnEvent::Exec {
        now_ms: 110,
        event: ev,
    });
    audit_delta(&core, &d_fin, &mut audit, &mut records);
    assert!(d_fin.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Session(SessionAction::InjectToolAndSpeak { call_id, .. })
            if call_id == "tc-time-1"
    )));
    surrender_all(d_fin.effects);
    audit.assert_all_ok();
}

// ============================================================================
// 2. Tier 1: Read-only 2-round fast loop + early first-clause ExternalStreamTicket
//    + immediate hard barge-in abort
// ============================================================================

#[tokio::test]
async fn tier1_readonly_two_round_loop_streams_clauses_and_aborts_cleanly_on_hard_barge_in() {
    let mut registry = ToolRegistry::with_builtins();
    registry.register(Arc::new(SyncToolExecutor::new(
        ToolSpec {
            name: "lookup_weather".into(),
            description: "查询天气".into(),
            parameters_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Foreground,
        },
        |args| {
            let city = args.get("city").cloned().unwrap_or_else(|| "北京".into());
            Ok(format!("{city}晴，22度"))
        },
    )));
    registry.register(Arc::new(SyncToolExecutor::new(
        ToolSpec {
            name: "lookup_aqi".into(),
            description: "查询空气质量".into(),
            parameters_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Foreground,
        },
        |args| {
            let city = args.get("city").cloned().unwrap_or_else(|| "北京".into());
            Ok(format!("{city}空气质量优，PM2.5为18"))
        },
    )));

    let scripted_llm = Arc::new(ScriptedLlmAdapter::from_responses(vec![
        // Round 1: read-only tool call
        Ok(LlmTurnResponse {
            text: String::new(),
            tool_calls: vec![LlmToolCall {
                id: "call-1".into(),
                name: "lookup_weather".into(),
                arguments: BTreeMap::from([("city".into(), "杭州".into())]),
            }],
            parse_errors: Vec::new(),
        }),
        // Round 2: second read-only tool call (still within <= 2 rounds!)
        Ok(LlmTurnResponse {
            text: String::new(),
            tool_calls: vec![LlmToolCall {
                id: "call-2".into(),
                name: "lookup_aqi".into(),
                arguments: BTreeMap::from([("city".into(), "杭州".into())]),
            }],
            parse_errors: Vec::new(),
        }),
        // Round 3: final concise Chinese spoken answer -> split into clauses directly for ClauseAudio
        Ok(LlmTurnResponse {
            text: "杭州今天晴天，气温二十二度。空气质量优，非常适合出门散步。".into(),
            tool_calls: Vec::new(),
            parse_errors: Vec::new(),
        }),
    ]));

    let rt = ExecutionRuntime::builder()
        .registry(Arc::new(registry))
        .llm_transport(Arc::clone(&scripted_llm) as _)
        .build()
        .expect("build runtime");
    let mut stream = rt.bind_session(11);

    let mut core =
        TurnStateCore::try_new(core_cfg_from_runtime(&rt, true, true)).expect("valid config");
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let job_id = start_tier1_via_core_and_runtime(
        &mut core,
        &rt,
        100,
        1,
        "帮我查下杭州天气和空气质量",
        &mut audit,
        &mut records,
    );
    assert_eq!(job_id.0, "job-1");

    // Drive streamed ForegroundClause + ForegroundDone through TurnStateCore and verify
    // ExternalStreamTicket opens directly (never falling back to 2B).
    let mut ticket: Option<ExternalStreamTicket> = None;
    let mut spoken_clauses = Vec::new();
    let mut saw_done = false;
    let mut clock = 150u64;
    while !saw_done {
        let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
            .await
            .expect("tier1 event timeout")
            .expect("stream open");
        assert!(
            !matches!(ev, ExecEvent::Promoted { .. }),
            "2-round fast read-only loop must NOT promote: {ev:?}"
        );
        if matches!(ev, ExecEvent::ForegroundDone { .. }) {
            saw_done = true;
        }
        clock += 20;
        let d = core.reduce(TurnEvent::Exec {
            now_ms: clock,
            event: ev,
        });
        audit_delta(&core, &d, &mut audit, &mut records);
        for eff in d.effects {
            match eff {
                TurnEffect::Session(SessionAction::BeginExternalSpeak {
                    cap,
                    initial_clause,
                    ..
                }) => {
                    if let Some(c) = initial_clause {
                        spoken_clauses.push(c);
                    }
                    ticket = Some(ExternalStreamTicket::open(cap));
                }
                TurnEffect::PushExternalClause { clause_text, .. } => {
                    spoken_clauses.push(clause_text.clone());
                    let _ = ticket
                        .as_mut()
                        .expect("ticket open")
                        .push_clause(clause_text);
                }
                TurnEffect::FinishExternalStream { .. } => {
                    let _ = ticket.take().expect("ticket open").finish();
                }
                other => surrender_all(vec![other]),
            }
        }
    }
    if let Some(t) = ticket.take() {
        t.surrender();
    }
    let joined = spoken_clauses.join("");
    assert!(
        joined.contains("杭州今天晴天"),
        "clauses={spoken_clauses:?}"
    );
    assert!(joined.contains("空气质量优"), "clauses={spoken_clauses:?}");
    assert_eq!(scripted_llm.captured_requests().len(), 3);

    // Part B: Hard barge-in during a slow Tier 1 tool immediately aborts foreground work!
    let mut slow_reg = ToolRegistry::with_builtins();
    slow_reg.register(Arc::new(AsyncToolExecutor::new(
        ToolSpec {
            name: "slow_ro_probe".into(),
            description: "慢速只读查询".into(),
            parameters_schema: json!({"type": "object"}),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Foreground,
        },
        |_| async move {
            tokio::time::sleep(Duration::from_millis(800)).await;
            Ok("late-never-spoken".into())
        },
    )));
    let slow_llm = Arc::new(ScriptedLlmAdapter::from_responses(vec![Ok(
        LlmTurnResponse {
            text: String::new(),
            tool_calls: vec![LlmToolCall {
                id: "call-slow".into(),
                name: "slow_ro_probe".into(),
                arguments: BTreeMap::new(),
            }],
            parse_errors: Vec::new(),
        },
    )]));
    let rt2 = ExecutionRuntime::builder()
        .registry(Arc::new(slow_reg))
        .llm_transport(slow_llm)
        .build()
        .unwrap();
    let mut stream2 = rt2.bind_session(12);
    let mut core2 =
        TurnStateCore::try_new(core_cfg_from_runtime(&rt2, true, true)).expect("valid config");
    let mut audit2 = InvariantAuditProjection::default();
    let mut records2 = Vec::new();

    let _ = start_tier1_via_core_and_runtime(
        &mut core2,
        &rt2,
        200,
        1,
        "查一下慢速状态",
        &mut audit2,
        &mut records2,
    );
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(rt2.snapshot().active_foreground_jobs, 1);

    let mut barge = make_chunk_output(2, 1, P1aLiveState::BargeIn);
    barge.event = Some("YIELD_BARGE_IN".into());
    barge.flush_playback = true;
    let d_barge = step_audio(&mut core2, 260, barge, &mut audit2, &mut records2);
    let mut saw_cancel_fg = false;
    for eff in d_barge.effects {
        if let TurnEffect::Exec(cmd) = eff {
            if matches!(cmd, ExecCommand::CancelForegroundEpoch { .. }) {
                saw_cancel_fg = true;
            }
            rt2.dispatch(cmd).unwrap();
        } else {
            surrender_all(vec![eff]);
        }
    }
    assert!(saw_cancel_fg, "barge-in must emit CancelForegroundEpoch");
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(rt2.snapshot().active_foreground_jobs, 0);
    assert!(
        stream2.try_recv().is_err(),
        "aborted foreground job must emit zero stale or BackgroundCancelled events"
    );

    audit.assert_all_ok();
    audit2.assert_all_ok();
}

// ============================================================================
// 3. Tier 1 -> Tier 2A lossless in-place promotion on:
//    (a) Mutating tool, (b) single-tool budget overflow, (c) > 2 rounds
//    Same JobId, preserved ToolObservations, atomic turn_epoch detach (survives barge-in!)
// ============================================================================

#[tokio::test]
async fn tier1_lossless_in_place_promotion_preserves_job_id_observations_and_survives_barge_in() {
    let cases = [
        ("mutating", PromotionReason::MutatingToolRequested),
        ("budget", PromotionReason::SingleToolBudgetExceeded),
        ("rounds", PromotionReason::MaxToolRoundsExceeded),
    ];

    for (label, expected_reason) in cases {
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(SyncToolExecutor::new(
            ToolSpec {
                name: "read_metrics".into(),
                description: "读取指标".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |_| Ok("CPU 负载 35%，内存正常".into()),
        )));
        registry.register(Arc::new(AsyncToolExecutor::new(
            ToolSpec {
                name: "slow_probe".into(),
                description: "慢查询".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |_| async move {
                tokio::time::sleep(Duration::from_millis(250)).await;
                Ok("慢查询完成".into())
            },
        )));
        registry.register(Arc::new(SyncToolExecutor::new(
            ToolSpec {
                name: "write_config".into(),
                description: "修改配置".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::Mutating,
                mode: ToolExecMode::Foreground,
            },
            |_| Ok("已更新配置".into()),
        )));

        let scripted_responses = match label {
            "mutating" => vec![
                // Tier 1 round 1: read-only observation collected BEFORE promotion
                Ok(LlmTurnResponse {
                    text: String::new(),
                    tool_calls: vec![LlmToolCall {
                        id: "c1".into(),
                        name: "read_metrics".into(),
                        arguments: BTreeMap::new(),
                    }],
                    parse_errors: Vec::new(),
                }),
                // Tier 1 round 2: encounters Mutating tool -> triggers in-place promotion!
                Ok(LlmTurnResponse {
                    text: String::new(),
                    tool_calls: vec![LlmToolCall {
                        id: "c2".into(),
                        name: "write_config".into(),
                        arguments: BTreeMap::new(),
                    }],
                    parse_errors: Vec::new(),
                }),
                // Tier 2A background resumes with preserved observation and produces final answer
                Ok(LlmTurnResponse {
                    text: "后台已完成指标检查和配置方案整理，当前 CPU 负载正常。".into(),
                    tool_calls: Vec::new(),
                    parse_errors: Vec::new(),
                }),
            ],
            "budget" => vec![
                // Round 1: slow_probe exceeds 80 ms single-tool budget -> promotes!
                Ok(LlmTurnResponse {
                    text: String::new(),
                    tool_calls: vec![LlmToolCall {
                        id: "c1".into(),
                        name: "slow_probe".into(),
                        arguments: BTreeMap::new(),
                    }],
                    parse_errors: Vec::new(),
                }),
                // Tier 2A background finishes cleanly
                Ok(LlmTurnResponse {
                    text: "慢查询已在后台完成，系统运行稳定。".into(),
                    tool_calls: Vec::new(),
                    parse_errors: Vec::new(),
                }),
            ],
            _ => vec![
                // Round 1 read-only
                Ok(LlmTurnResponse {
                    text: String::new(),
                    tool_calls: vec![LlmToolCall {
                        id: "c1".into(),
                        name: "read_metrics".into(),
                        arguments: BTreeMap::new(),
                    }],
                    parse_errors: Vec::new(),
                }),
                // Round 2 read-only
                Ok(LlmTurnResponse {
                    text: String::new(),
                    tool_calls: vec![LlmToolCall {
                        id: "c2".into(),
                        name: "read_metrics".into(),
                        arguments: BTreeMap::new(),
                    }],
                    parse_errors: Vec::new(),
                }),
                // Round 3 attempts another tool call (> 2 rounds!) -> promotes!
                Ok(LlmTurnResponse {
                    text: String::new(),
                    tool_calls: vec![LlmToolCall {
                        id: "c3".into(),
                        name: "read_metrics".into(),
                        arguments: BTreeMap::new(),
                    }],
                    parse_errors: Vec::new(),
                }),
                // Tier 2A background completes with all preserved observations
                Ok(LlmTurnResponse {
                    text: "多轮深度查询已在后台完成，指标全部正常。".into(),
                    tool_calls: Vec::new(),
                    parse_errors: Vec::new(),
                }),
            ],
        };

        let llm = Arc::new(ScriptedLlmAdapter::from_responses(scripted_responses));
        let mut exec_cfg = ExecutionRuntimeConfig::default();
        if label == "budget" {
            exec_cfg.tier1_single_tool_budget_ms = 80;
            exec_cfg.tier1_total_tool_budget_ms = 160;
        }
        let rt = ExecutionRuntime::builder()
            .config(exec_cfg)
            .registry(Arc::new(registry))
            .llm_transport(Arc::clone(&llm) as _)
            .build()
            .expect("build runtime");
        let mut stream = rt.bind_session(20);

        let mut core =
            TurnStateCore::try_new(core_cfg_from_runtime(&rt, true, true)).expect("valid config");
        let mut audit = InvariantAuditProjection::default();
        let mut records = Vec::new();

        let job_id = start_tier1_via_core_and_runtime(
            &mut core,
            &rt,
            100,
            1,
            "帮我检查系统并处理",
            &mut audit,
            &mut records,
        );

        // Expect ExecEvent::Promoted with IDENTICAL JobId and expected PromotionReason.
        let mut promoted_event = None;
        for _ in 0..8 {
            let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
                .await
                .expect("wait promoted timeout")
                .expect("stream open");
            if let ExecEvent::Promoted { .. } = ev {
                promoted_event = Some(ev);
                break;
            }
            let d = core.reduce(TurnEvent::Exec {
                now_ms: 200,
                event: ev,
            });
            audit_delta(&core, &d, &mut audit, &mut records);
            surrender_all(d.effects);
        }
        let promoted_ev = promoted_event.unwrap_or_else(|| panic!("[{label}] missing Promoted"));
        if let ExecEvent::Promoted {
            job_id: ref pid,
            reason,
            ref observations,
            ref transition_phrase,
            ..
        } = promoted_ev
        {
            assert_eq!(
                pid, &job_id,
                "[{label}] JobId must remain identical across promotion"
            );
            assert_eq!(
                reason, expected_reason,
                "[{label}] promotion reason mismatch"
            );
            assert!(
                !transition_phrase.trim().is_empty(),
                "[{label}] must emit immediate transition phrase"
            );
            if label == "mutating" {
                assert_eq!(observations.len(), 1);
                assert_eq!(observations[0].tool_name, "read_metrics");
            } else if label == "rounds" {
                assert_eq!(observations.len(), 2);
            }
        }

        let d_prom = core.reduce(TurnEvent::Exec {
            now_ms: 250,
            event: promoted_ev,
        });
        audit_delta(&core, &d_prom, &mut audit, &mut records);
        assert_eq!(
            core.snapshot().active_background_tasks,
            1,
            "[{label}] promoted job must now be active in background"
        );
        assert!(
            d_prom.effects.iter().any(|e| matches!(
                e,
                TurnEffect::Session(SessionAction::BeginExternalSpeak { .. })
            )),
            "[{label}] must immediately speak short transition phrase"
        );
        assert!(
            d_prom.audit_records.iter().any(|r| matches!(
                r.event,
                DuplexEvent::JobPromoted {
                    ref job_id,
                    ..
                } if job_id == "job-1"
            )),
            "[{label}] must emit JobPromoted ledger record"
        );
        surrender_all(d_prom.effects);

        // Next-turn HARD BARGE-IN MUST NOT kill the promoted background job!
        let mut barge = make_chunk_output(2, 1, P1aLiveState::BargeIn);
        barge.event = Some("YIELD_BARGE_IN".into());
        barge.flush_playback = true;
        let d_barge = step_audio(&mut core, 300, barge, &mut audit, &mut records);
        for eff in d_barge.effects {
            if let TurnEffect::Exec(cmd) = eff {
                assert!(
                    !matches!(cmd, ExecCommand::CancelAllBackground),
                    "[{label}] barge-in must never cancel promoted background job"
                );
                rt.dispatch(cmd).unwrap();
            } else {
                surrender_all(vec![eff]);
            }
        }
        assert_eq!(
            core.snapshot().active_background_tasks,
            1,
            "[{label}] promoted job must survive next-turn hard barge-in"
        );

        // Wait for BackgroundSettled on the EXACT SAME JobId!
        // For the `mutating` promotion case, Tier 2A must gate the promoted mutating tool
        // (`write_config`) through the unified Side-effect gate before executing it.
        let mut settled = None;
        let mut saw_mutating_gate = false;
        for _ in 0..10 {
            let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
                .await
                .expect("wait settled timeout")
                .expect("stream open");
            if let ExecEvent::PermissionRequested {
                ref request_id,
                ref tool_name,
                ..
            } = ev
            {
                assert_eq!(tool_name, "write_config");
                saw_mutating_gate = true;
                let rid = request_id.clone();
                let d_req = core.reduce(TurnEvent::Exec {
                    now_ms: 360,
                    event: ev,
                });
                audit_delta(&core, &d_req, &mut audit, &mut records);
                surrender_all(d_req.effects);

                let d_ok = core.reduce(TurnEvent::Transport {
                    now_ms: 380,
                    ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
                        call_id: rid,
                        approved: true,
                    }),
                });
                audit_delta(&core, &d_ok, &mut audit, &mut records);
                for eff in d_ok.effects {
                    if let TurnEffect::Exec(cmd) = eff {
                        rt.dispatch(cmd).unwrap();
                    } else {
                        surrender_all(vec![eff]);
                    }
                }
                continue;
            }
            if let ExecEvent::BackgroundSettled { .. } = ev {
                settled = Some(ev);
                break;
            }
            let d = core.reduce(TurnEvent::Exec {
                now_ms: 400,
                event: ev,
            });
            audit_delta(&core, &d, &mut audit, &mut records);
            surrender_all(d.effects);
        }
        if label == "mutating" {
            assert!(
                saw_mutating_gate,
                "promoted mutating tool must pass through unified Side-effect gate"
            );
        }
        let settled_ev = settled.unwrap_or_else(|| panic!("[{label}] missing BackgroundSettled"));
        if let ExecEvent::BackgroundSettled {
            job_id: ref sid,
            status,
            ..
        } = settled_ev
        {
            assert_eq!(
                sid, &job_id,
                "[{label}] settled JobId must equal Tier 1 JobId"
            );
            assert_eq!(status, AsyncTaskStatus::Completed);
        }
        let d_set = core.reduce(TurnEvent::Exec {
            now_ms: 500,
            event: settled_ev,
        });
        audit_delta(&core, &d_set, &mut audit, &mut records);
        surrender_all(d_set.effects);
        assert_eq!(core.snapshot().active_background_tasks, 0);
        assert_eq!(
            core.snapshot().pending_announcements,
            1,
            "[{label}] settled job must enqueue into sole PendingAnnouncement FIFO"
        );

        // Verify Tier 2A LLM prompt actually received preserved observations for mutating/rounds!
        if label == "mutating" || label == "rounds" {
            let reqs = llm.captured_requests();
            let last_wire = serde_json::to_string(&reqs.last().unwrap().messages).unwrap();
            assert!(
                last_wire.contains("CPU 负载 35%"),
                "[{label}] Tier 2A must receive preserved Tier 1 ToolObservation: {last_wire}"
            );
        }

        audit.assert_all_ok();
    }
}

// ============================================================================
// 4. Tier 2A: > 2 KB ArtifactStore auto-folding + MiniSkydive Reflector
//    + Mutating tool unified Side-effect gate (approval & logical timeout)
// ============================================================================

#[tokio::test]
async fn tier2a_artifact_folding_reflector_verification_and_unified_side_effect_gate() {
    let mutating_runs = Arc::new(AtomicUsize::new(0));
    let mutating_runs_tool = Arc::clone(&mutating_runs);
    let large_payload = "A".repeat(ARTIFACT_FOLD_THRESHOLD_BYTES + 2_048); // 4,096 bytes > 2 KB

    let mut registry = ToolRegistry::with_builtins();
    registry.register(Arc::new(SyncToolExecutor::new(
        ToolSpec {
            name: "dump_large_report".into(),
            description: "导出大报告".into(),
            parameters_schema: json!({"type": "object"}),
            side_effect: ToolSideEffect::ReadOnly,
            mode: ToolExecMode::Foreground,
        },
        move |_| Ok(large_payload.clone()),
    )));
    registry.register(Arc::new(SyncToolExecutor::new(
        ToolSpec {
            name: "apply_patch".into(),
            description: "写入变更".into(),
            parameters_schema: json!({"type": "object"}),
            side_effect: ToolSideEffect::Mutating,
            mode: ToolExecMode::Foreground,
        },
        move |_| {
            mutating_runs_tool.fetch_add(1, Ordering::AcqRel);
            Ok("变更已应用".into())
        },
    )));

    // Part A: > 2 KB payload folding + Mutating tool approval + MiniSkydive Reflector 1-retry pass
    let llm = Arc::new(ScriptedLlmAdapter::from_responses(vec![
        // Round 1: call dump_large_report (4 KB -> folded into ArtifactStore!)
        Ok(LlmTurnResponse {
            text: String::new(),
            tool_calls: vec![LlmToolCall {
                id: "call-big".into(),
                name: "dump_large_report".into(),
                arguments: BTreeMap::new(),
            }],
            parse_errors: Vec::new(),
        }),
        // Round 2: call mutating apply_patch -> triggers PermissionRequested -> Side-effect gate!
        Ok(LlmTurnResponse {
            text: String::new(),
            tool_calls: vec![LlmToolCall {
                id: "call-mut".into(),
                name: "apply_patch".into(),
                arguments: BTreeMap::new(),
            }],
            parse_errors: Vec::new(),
        }),
        // Round 3: bad draft with Markdown fence -> MiniSkydive Reflector rejects & triggers retry!
        Ok(LlmTurnResponse {
            text: "```json\n{\"status\": \"ok\"}\n```".into(),
            tool_calls: Vec::new(),
            parse_errors: Vec::new(),
        }),
        // Round 4 (Reflector retry): clean concise spoken Chinese!
        Ok(LlmTurnResponse {
            text: "大报告已经归档，配置变更也已经顺利完成。".into(),
            tool_calls: Vec::new(),
            parse_errors: Vec::new(),
        }),
    ]));

    let rt = ExecutionRuntime::builder()
        .config(ExecutionRuntimeConfig {
            delegation: BackendDelegationConfig {
                base_url: "http://127.0.0.1:9/v1".into(),
                model: "scripted/tier2a".into(),
                api_key: None,
                timeout: Duration::from_secs(10),
                max_concurrent: 2,
            },
            ..ExecutionRuntimeConfig::default()
        })
        .registry(Arc::new(registry))
        .llm_transport(Arc::clone(&llm) as _)
        .build()
        .expect("build runtime");
    let mut stream = rt.bind_session(30);

    let mut cfg_no_router = core_cfg_from_runtime(&rt, false, true);
    cfg_no_router.tool_router_enabled = false;
    let mut core = TurnStateCore::try_new(cfg_no_router).expect("valid config");
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // Trigger delegate_background via TurnStateCore
    let mut out = make_chunk_output(1, 1, P1aLiveState::Listening);
    out.event = Some("TOOL_CALL_TRIGGERED".into());
    out.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-bg-art".into(),
        turn_epoch: 0,
        turn_id: 1,
        user_text: "导出大报告并应用变更".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=delegate_background><parameter=goal>导出大报告并应用变更</parameter></function></tool_call>".into(),
            name: "delegate_background".into(),
            arguments: BTreeMap::from([("goal".into(), "导出大报告并应用变更".into())]),
        },
    });
    let d1 = step_audio(&mut core, 100, out, &mut audit, &mut records);
    let ctx_purpose = d1
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d2 = core.reduce(TurnEvent::SessionDone {
        now_ms: 110,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: ctx_purpose,
            snapshot: Default::default(),
        },
    });
    audit_delta(&core, &d2, &mut audit, &mut records);
    for eff in d2.effects {
        if let TurnEffect::Exec(cmd) = eff {
            rt.dispatch(cmd).unwrap();
        } else {
            surrender_all(vec![eff]);
        }
    }

    // Drain events until PermissionRequested for `apply_patch` arrives!
    let mut perm_req_id = None;
    for _ in 0..8 {
        let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
            .await
            .expect("wait permission timeout")
            .expect("stream open");
        if let ExecEvent::PermissionRequested {
            ref request_id,
            origin,
            ref tool_name,
            ..
        } = ev
        {
            assert_eq!(origin, PermissionOrigin::Tier2aBuiltin);
            assert_eq!(tool_name, "apply_patch");
            perm_req_id = Some(request_id.clone());
        }
        let d = core.reduce(TurnEvent::Exec {
            now_ms: 200,
            event: ev,
        });
        audit_delta(&core, &d, &mut audit, &mut records);
        surrender_all(d.effects);
        if perm_req_id.is_some() {
            break;
        }
    }
    let req_id = perm_req_id.expect("expected PermissionRequested for Tier 2A apply_patch");
    assert_eq!(mutating_runs.load(Ordering::Acquire), 0);
    assert_eq!(core.snapshot().pending_confirmations, 1);
    assert!(
        rt.snapshot().stored_artifacts >= 1,
        "> 2 KB dump_large_report output must be folded into ArtifactStore"
    );

    // Approve via unified Side-effect gate -> mints ActionCap<PermissionCommit> -> dispatches!
    let d_approve = core.reduce(TurnEvent::Transport {
        now_ms: 250,
        ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
            call_id: req_id.clone(),
            approved: true,
        }),
    });
    audit_delta(&core, &d_approve, &mut audit, &mut records);
    let mut resolved_dispatched = false;
    for eff in d_approve.effects {
        if let TurnEffect::Exec(cmd) = eff {
            if matches!(cmd, ExecCommand::ResolvePermission { approved: true, .. }) {
                resolved_dispatched = true;
            }
            rt.dispatch(cmd).unwrap();
        } else {
            surrender_all(vec![eff]);
        }
    }
    assert!(resolved_dispatched);

    // Replay same confirmation -> MUST be rejected with SideEffectGateViolation!
    let d_replay = core.reduce(TurnEvent::Transport {
        now_ms: 260,
        ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
            call_id: req_id,
            approved: true,
        }),
    });
    audit_delta(&core, &d_replay, &mut audit, &mut records);
    assert!(d_replay.audit_records.iter().any(|r| matches!(
        r.event,
        DuplexEvent::InterfaceMismatch {
            mismatch_kind: InterfaceMismatchKind::SideEffectGateViolation,
            ..
        }
    )));

    // Wait for BackgroundSettled after MiniSkydive Reflector 1-retry!
    let mut settled_ev = None;
    for _ in 0..8 {
        let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
            .await
            .expect("wait settled timeout")
            .expect("stream open");
        if matches!(ev, ExecEvent::BackgroundSettled { .. }) {
            settled_ev = Some(ev);
            break;
        }
        let d = core.reduce(TurnEvent::Exec {
            now_ms: 300,
            event: ev,
        });
        audit_delta(&core, &d, &mut audit, &mut records);
        surrender_all(d.effects);
    }
    let settled = settled_ev.expect("expected BackgroundSettled");
    match settled {
        ExecEvent::BackgroundSettled {
            status,
            ref summary,
            reflector_retried,
            mismatch_kind,
            ..
        } => {
            assert_eq!(status, AsyncTaskStatus::Completed);
            assert!(
                reflector_retried,
                "Reflector must retry once on Markdown/JSON draft"
            );
            assert!(mismatch_kind.is_none());
            assert!(summary.contains("大报告已经归档"));
        }
        _ => unreachable!(),
    }
    assert_eq!(mutating_runs.load(Ordering::Acquire), 1);

    // Verify round 2 LLM request saw folded artifact handle instead of raw 4 KB payload!
    let reqs = llm.captured_requests();
    assert_eq!(reqs.len(), 4);
    let round2_wire = serde_json::to_string(&reqs[1].messages).unwrap();
    assert!(
        round2_wire.contains("art-1") && round2_wire.contains("bytes=4096"),
        "expected folded ArtifactRef in round 2 tool message: {round2_wire}"
    );
    assert!(
        !round2_wire.contains(&"A".repeat(1_000)),
        "raw > 2 KB payload must NOT be sent inline to LLM"
    );

    // Part B: Logical clock timeout on brokered Tier 2A permission auto-rejects cleanly!
    let d_perm2 = core.reduce(TurnEvent::Exec {
        now_ms: 1_000,
        event: ExecEvent::PermissionRequested {
            request_id: "perm-timeout-test".into(),
            job_id: JobId("job-99".into()),
            turn_id: 2,
            origin: PermissionOrigin::Tier2aBuiltin,
            tool_name: "apply_patch".into(),
            mode: ToolExecMode::Background,
            side_effect: ToolSideEffect::Mutating,
            summary: "测试超时自动拒绝".into(),
        },
    });
    audit_delta(&core, &d_perm2, &mut audit, &mut records);
    assert_eq!(d_perm2.next_deadline_ms, Some(6_000));

    let d_tick = core.reduce(TurnEvent::Tick {
        now_ms: 6_000,
        inbound_queue_empty: true,
    });
    audit_delta(&core, &d_tick, &mut audit, &mut records);
    assert!(d_tick.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Exec(ExecCommand::ResolvePermission {
            request_id,
            approved: false,
            reason,
            ..
        }) if request_id == "perm-timeout-test" && reason == "confirmation_timeout"
    )));
    assert!(d_tick.audit_records.iter().any(|r| matches!(
        r.event,
        DuplexEvent::ToolConfirmationResolved {
            outcome: ConfirmationOutcome::TimedOut,
            ..
        }
    )));
    surrender_all(d_tick.effects);
    audit.assert_all_ok();
}

// ============================================================================
// 5. Tier 2B: Thin ACP JSON-RPC 2.0 over stdio full protocol flow + cancel
//    (initialize / session/new / session/prompt / session/update /
//     reverse session/request_permission pass-through / session/cancel)
// ============================================================================

#[tokio::test]
async fn tier2b_thin_acp_jsonrpc_full_protocol_permission_passthrough_and_cancel() {
    let seen_methods: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_perm_reply: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let seen_methods_cl = Arc::clone(&seen_methods);
    let seen_perm_cl = Arc::clone(&seen_perm_reply);

    let acp_adapter = Arc::new(InMemoryAcpScriptAdapter::new(move |mut rx, tx| {
        let methods = Arc::clone(&seen_methods_cl);
        let perm_reply = Arc::clone(&seen_perm_cl);
        async move {
            while let Some(line) = rx.recv().await {
                let msg: Value = serde_json::from_str(&line).expect("valid json-rpc from client");
                if let Some(m) = msg.get("method").and_then(Value::as_str) {
                    methods.lock().unwrap().push(m.to_string());
                    match m {
                        "initialize" => {
                            let _ = tx.send(
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": msg["id"],
                                    "result": { "protocolVersion": 1, "agentCapabilities": {} }
                                })
                                .to_string(),
                            );
                        }
                        "session/new" => {
                            let _ = tx.send(
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": msg["id"],
                                    "result": { "sessionId": "acp-sess-42" }
                                })
                                .to_string(),
                            );
                        }
                        "session/prompt" => {
                            // 1. Stream progress notification
                            let _ = tx.send(
                                json!({
                                    "jsonrpc": "2.0",
                                    "method": "session/update",
                                    "params": {
                                        "sessionId": "acp-sess-42",
                                        "update": { "content": { "text": "正在分析代码仓库。" } }
                                    }
                                })
                                .to_string(),
                            );
                            // 2. Send reverse permission request!
                            let _ = tx.send(
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": 9001,
                                    "method": "session/request_permission",
                                    "params": {
                                        "sessionId": "acp-sess-42",
                                        "toolCall": {
                                            "title": "edit_build_script",
                                            "description": "修改构建脚本"
                                        }
                                    }
                                })
                                .to_string(),
                            );
                            // 3. Wait for client's JSON-RPC permission response
                            if let Some(reply_line) = rx.recv().await {
                                let reply_val: Value = serde_json::from_str(&reply_line).unwrap();
                                *perm_reply.lock().unwrap() = Some(reply_val);
                            }
                            // 4. Complete session/prompt!
                            let _ = tx.send(
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": msg["id"],
                                    "result": { "summary": "ACP 代码重构已完成并通过检查。" }
                                })
                                .to_string(),
                            );
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
    }));

    let rt = ExecutionRuntime::builder()
        .config(ExecutionRuntimeConfig {
            acp: AcpConfig {
                command: "mock-acp-agent".into(),
                args: vec!["--stdio".into()],
                cwd: None,
                timeout: Duration::from_secs(10),
                persistent: true,
            },
            ..ExecutionRuntimeConfig::default()
        })
        .acp_transport(Arc::clone(&acp_adapter) as _)
        .build()
        .expect("build runtime with ACP");
    assert!(rt.snapshot().acp_enabled);
    let mut stream = rt.bind_session(40);

    let mut cfg_no_router = core_cfg_from_runtime(&rt, false, true);
    cfg_no_router.tool_router_enabled = false;
    let mut core = TurnStateCore::try_new(cfg_no_router).expect("valid config");
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // Start Tier 2B ACP job via ExecCommand::Start (minted via TurnStateCore's cap helper flow).
    // We mint a real ActionCap<ExecStart> by submitting a background job through TurnStateCore
    // and replacing its spec with Tier2bAcp to verify the full TurnStateCore <-> ACP loop.
    let mut out = make_chunk_output(1, 1, P1aLiveState::Listening);
    out.event = Some("TOOL_CALL_TRIGGERED".into());
    out.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-acp-1".into(),
        turn_epoch: 0,
        turn_id: 1,
        user_text: "帮我放到后台重构构建脚本".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=delegate_background><parameter=goal>重构构建脚本</parameter></function></tool_call>".into(),
            name: "delegate_background".into(),
            arguments: BTreeMap::from([("goal".into(), "重构构建脚本".into())]),
        },
    });
    let d1 = step_audio(&mut core, 100, out, &mut audit, &mut records);
    let mut ctx_p_opt = None;
    let mut rest_d1 = Vec::new();
    for eff in d1.effects {
        match eff {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. })
                if ctx_p_opt.is_none() =>
            {
                ctx_p_opt = Some(purpose);
            }
            other => rest_d1.push(other),
        }
    }
    surrender_all(rest_d1);
    let ctx_p = ctx_p_opt.expect("expected FetchConversationContext for Tier2bAcp");
    let d2 = core.reduce(TurnEvent::SessionDone {
        now_ms: 110,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: ctx_p,
            snapshot: Default::default(),
        },
    });
    audit_delta(&core, &d2, &mut audit, &mut records);

    let mut started_acp = None;
    let mut rest_effs = Vec::new();
    for eff in d2.effects {
        match eff {
            TurnEffect::Exec(ExecCommand::Start { cap, job_id, .. }) if started_acp.is_none() => {
                started_acp = Some((cap, job_id));
            }
            other => rest_effs.push(other),
        }
    }
    surrender_all(rest_effs);
    let (cap, job_id) = started_acp.unwrap();
    rt.dispatch(ExecCommand::Start {
        cap,
        job_id: job_id.clone(),
        spec: JobStartSpec::Tier2bAcp {
            call_id: "tc-acp-1".into(),
            goal: "重构构建脚本".into(),
            user_text: "请帮我重构构建脚本".into(),
            initial_observations: vec![ToolObservation {
                call_id: "obs-1".into(),
                tool_name: "read_metrics".into(),
                arguments: BTreeMap::new(),
                output_summary: "当前脚本正常".into(),
                artifact: None,
                elapsed_ms: 5,
                succeeded: true,
            }],
            initial_artifacts: vec![ArtifactRef {
                artifact_id: "art-9".into(),
                byte_len: 3_000,
                sha256_prefix: "0123456789abcdef".into(),
                inline_preview: "preview".into(),
            }],
        },
    })
    .expect("dispatch Tier2bAcp");

    let mut saw_progress = false;
    let mut saw_perm_req = false;
    let mut saw_settled = false;
    for _ in 0..12 {
        let ev = tokio::time::timeout(Duration::from_secs(2), stream.recv())
            .await
            .expect("acp stream timeout")
            .expect("stream open");
        match ev {
            ExecEvent::BackgroundProgress { ref summary, .. }
                if summary.contains("正在分析代码仓库") =>
            {
                saw_progress = true;
            }
            ExecEvent::PermissionRequested {
                ref request_id,
                origin,
                ref tool_name,
                ..
            } => {
                assert_eq!(origin, PermissionOrigin::Tier2bAcp);
                assert_eq!(tool_name, "edit_build_script");
                saw_perm_req = true;
                let rid = request_id.clone();
                let d_req = core.reduce(TurnEvent::Exec {
                    now_ms: 200,
                    event: ev,
                });
                audit_delta(&core, &d_req, &mut audit, &mut records);
                surrender_all(d_req.effects);

                // Approve through TurnStateCore unified Side-effect gate!
                let d_ok = core.reduce(TurnEvent::Transport {
                    now_ms: 220,
                    ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
                        call_id: rid,
                        approved: true,
                    }),
                });
                audit_delta(&core, &d_ok, &mut audit, &mut records);
                for eff in d_ok.effects {
                    if let TurnEffect::Exec(cmd) = eff {
                        rt.dispatch(cmd).unwrap();
                    } else {
                        surrender_all(vec![eff]);
                    }
                }
                continue;
            }
            ExecEvent::BackgroundSettled {
                status,
                ref summary,
                ..
            } => {
                assert_eq!(status, AsyncTaskStatus::Completed);
                assert!(summary.contains("ACP 代码重构已完成"));
                saw_settled = true;
                let d_s = core.reduce(TurnEvent::Exec {
                    now_ms: 300,
                    event: ev,
                });
                audit_delta(&core, &d_s, &mut audit, &mut records);
                surrender_all(d_s.effects);
                break;
            }
            _ => {}
        }
        let d = core.reduce(TurnEvent::Exec {
            now_ms: 150,
            event: ev,
        });
        audit_delta(&core, &d, &mut audit, &mut records);
        surrender_all(d.effects);
    }

    assert!(saw_progress, "must forward session/update progress");
    assert!(saw_perm_req, "must pass through session/request_permission");
    assert!(saw_settled, "must emit BackgroundSettled");
    assert_eq!(
        *seen_methods.lock().unwrap(),
        vec!["initialize", "session/new", "session/prompt"]
    );
    let reply = seen_perm_reply
        .lock()
        .unwrap()
        .clone()
        .expect("ACP agent must receive JSON-RPC permission response");
    assert_eq!(reply["id"], 9001);
    assert_eq!(reply["result"]["outcome"]["outcome"], "selected");
    assert_eq!(acp_adapter.terminated_count(), 1);
    assert_eq!(core.snapshot().pending_announcements, 1);

    // Part B: Verify `session/cancel` JSON-RPC notification & graceful termination!
    let saw_cancel_notif = Arc::new(Mutex::new(false));
    let saw_cancel_cl = Arc::clone(&saw_cancel_notif);
    let hanging_acp = Arc::new(InMemoryAcpScriptAdapter::new(move |mut rx, tx| {
        let flag = Arc::clone(&saw_cancel_cl);
        async move {
            while let Some(line) = rx.recv().await {
                let msg: Value = serde_json::from_str(&line).unwrap();
                match msg.get("method").and_then(Value::as_str) {
                    Some("initialize") => {
                        let _ = tx.send(
                            json!({"jsonrpc":"2.0","id":msg["id"],"result":{"protocolVersion":1}})
                                .to_string(),
                        );
                    }
                    Some("session/new") => {
                        let _ = tx.send(
                            json!({"jsonrpc":"2.0","id":msg["id"],"result":{"sessionId":"s-cancel"}})
                                .to_string(),
                        );
                    }
                    Some("session/cancel") => {
                        *flag.lock().unwrap() = true;
                        return;
                    }
                    _ => {}
                }
            }
        }
    }));

    let rt_cancel = ExecutionRuntime::builder()
        .config(ExecutionRuntimeConfig {
            acp: AcpConfig {
                command: "mock-acp-cancel".into(),
                ..AcpConfig::default()
            },
            ..ExecutionRuntimeConfig::default()
        })
        .acp_transport(Arc::clone(&hanging_acp) as _)
        .build()
        .unwrap();
    let _stream_c = rt_cancel.bind_session(41);
    let mut cfg_c = core_cfg_from_runtime(&rt_cancel, false, true);
    cfg_c.tool_router_enabled = false;
    let mut core_c = TurnStateCore::try_new(cfg_c).unwrap();
    let mut audit_c = InvariantAuditProjection::default();
    let mut records_c = Vec::new();

    let mut out_c = make_chunk_output(1, 1, P1aLiveState::Listening);
    out_c.event = Some("TOOL_CALL_TRIGGERED".into());
    out_c.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-acp-cancel".into(),
        turn_epoch: 0,
        turn_id: 1,
        user_text: "帮我放到后台执行长任务".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=delegate_background><parameter=goal>长任务</parameter></function></tool_call>".into(),
            name: "delegate_background".into(),
            arguments: BTreeMap::from([("goal".into(), "长任务".into())]),
        },
    });
    let dc1 = step_audio(&mut core_c, 100, out_c, &mut audit_c, &mut records_c);
    let mut cp_opt = None;
    let mut rest_dc1 = Vec::new();
    for eff in dc1.effects {
        match eff {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. })
                if cp_opt.is_none() =>
            {
                cp_opt = Some(purpose);
            }
            other => rest_dc1.push(other),
        }
    }
    surrender_all(rest_dc1);
    let cp = cp_opt.expect("expected FetchConversationContext for ACP cancel test");
    let dc2 = core_c.reduce(TurnEvent::SessionDone {
        now_ms: 110,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: cp,
            snapshot: Default::default(),
        },
    });
    let mut started_c = None;
    let mut rest_c = Vec::new();
    for eff in dc2.effects {
        match eff {
            TurnEffect::Exec(ExecCommand::Start { cap, job_id, .. }) if started_c.is_none() => {
                started_c = Some((cap, job_id));
            }
            other => rest_c.push(other),
        }
    }
    surrender_all(rest_c);
    let (cap_c, jid_c) = started_c.unwrap();
    rt_cancel
        .dispatch(ExecCommand::Start {
            cap: cap_c,
            job_id: jid_c.clone(),
            spec: JobStartSpec::Tier2bAcp {
                call_id: "tc-acp-cancel".into(),
                goal: "长任务".into(),
                user_text: "长任务".into(),
                initial_observations: Vec::new(),
                initial_artifacts: Vec::new(),
            },
        })
        .unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(rt_cancel.snapshot().active_background_jobs, 1);

    rt_cancel
        .dispatch(ExecCommand::Cancel {
            job_id: Some(jid_c),
            call_id: None,
            turn_epoch: TurnEpoch(1),
            user_text: None,
            tool_call_xml: None,
            reason: "user_cancel_task".into(),
        })
        .unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        *saw_cancel_notif.lock().unwrap(),
        "must send session/cancel notification"
    );
    assert_eq!(rt_cancel.snapshot().active_background_jobs, 0);
    assert_eq!(hanging_acp.terminated_count(), 1);
    audit.assert_all_ok();
    audit_c.assert_all_ok();
}

// ============================================================================
// 6. Concurrent Promote vs BackgroundSettled race idempotent convergence
//    + Configuration invariant assertions
// ============================================================================

#[test]
fn promote_vs_settled_race_converges_idempotently_and_config_invariants_are_enforced() {
    // 6A. Config invariant enforcement: tier1_total_tool_budget_ms (<= 4500) < escalation_first_clause_ms
    let bad_equal = TurnCoreConfig {
        tier1_total_tool_budget_ms: 4_500,
        escalation_first_clause_ms: 4_500,
        ..TurnCoreConfig::default()
    };
    assert!(
        TurnStateCore::try_new(bad_equal).is_err(),
        "tier1_total_tool_budget_ms == escalation_first_clause_ms must fail"
    );

    let bad_over_cap = ExecutionRuntimeConfig {
        tier1_total_tool_budget_ms: 5_000,
        ..ExecutionRuntimeConfig::default()
    };
    assert!(
        bad_over_cap.validate().is_err(),
        "tier1_total_tool_budget_ms > 4500 must fail"
    );

    let bad_single = ExecutionRuntimeConfig {
        tier1_single_tool_budget_ms: 3_000,
        ..ExecutionRuntimeConfig::default()
    };
    assert!(
        bad_single.validate().is_err(),
        "tier1_single_tool_budget_ms > 2500 must fail"
    );

    let bad_rounds = ExecutionRuntimeConfig {
        tier1_max_tool_rounds: 3,
        ..ExecutionRuntimeConfig::default()
    };
    assert!(
        bad_rounds.validate().is_err(),
        "tier1_max_tool_rounds > 2 must fail"
    );

    // 6B. Race: BackgroundSettled arrives BEFORE a late racing Promoted for the exact same JobId!
    let mut core = TurnStateCore::try_new(TurnCoreConfig::default()).expect("default valid");
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();
    let race_job = JobId("job-77".into());

    let d_settled_first = core.reduce(TurnEvent::Exec {
        now_ms: 500,
        event: ExecEvent::BackgroundSettled {
            job_id: race_job.clone(),
            tool_name: Some("tier2a_background".into()),
            status: AsyncTaskStatus::Completed,
            elapsed_ms: 300,
            summary: "任务已提前完成。".into(),
            error: None,
            announcement: Some(PendingAnnouncement {
                task_id: race_job.0.clone(),
                tool_name: Some("tier2a_background".into()),
                summary: "任务已提前完成。".into(),
                status: AsyncTaskStatus::Completed,
                elapsed_ms: 300,
            }),
            reflector_retried: false,
            mismatch_kind: None,
            mismatch_detail: None,
        },
    });
    audit_delta(&core, &d_settled_first, &mut audit, &mut records);
    assert_eq!(core.snapshot().pending_announcements, 1);
    assert_eq!(core.snapshot().active_background_tasks, 0);

    // Late racing Promoted arrives AFTER Terminal -> monotonic phase MUST ignore it idempotently!
    let d_late_promote = core.reduce(TurnEvent::Exec {
        now_ms: 510,
        event: ExecEvent::Promoted {
            job_id: race_job.clone(),
            from_turn_epoch: TurnEpoch(1),
            from_tier: ExecutionTier::Tier1ForegroundLoop,
            target_tier: ExecutionTier::Tier2aBuiltinBackground,
            reason: PromotionReason::MaxToolRoundsExceeded,
            observations: Vec::new(),
            artifacts: Vec::new(),
            transition_phrase: "正在转后台处理。".into(),
        },
    });
    audit_delta(&core, &d_late_promote, &mut audit, &mut records);
    assert_eq!(
        core.snapshot().active_background_tasks,
        0,
        "late Promoted must NEVER resurrect a Terminal job"
    );
    assert!(
        d_late_promote.effects.is_empty(),
        "late Promoted after Terminal must emit zero duplicate transition speech"
    );

    // Duplicate BackgroundSettled for same Terminal job MUST NOT double-enqueue announcement!
    let d_dup_settled = core.reduce(TurnEvent::Exec {
        now_ms: 520,
        event: ExecEvent::BackgroundSettled {
            job_id: race_job,
            tool_name: Some("tier2a_background".into()),
            status: AsyncTaskStatus::Completed,
            elapsed_ms: 300,
            summary: "任务已提前完成。".into(),
            error: None,
            announcement: Some(PendingAnnouncement {
                task_id: "job-77".into(),
                tool_name: Some("tier2a_background".into()),
                summary: "任务已提前完成。".into(),
                status: AsyncTaskStatus::Completed,
                elapsed_ms: 300,
            }),
            reflector_retried: false,
            mismatch_kind: None,
            mismatch_detail: None,
        },
    });
    audit_delta(&core, &d_dup_settled, &mut audit, &mut records);
    assert_eq!(
        core.snapshot().pending_announcements,
        1,
        "duplicate BackgroundSettled must NOT double-enqueue into FIFO"
    );
    audit.assert_all_ok();
}

// ============================================================================
// 7. 4-Bucket TimrMetricsProjection count conservation + promotion continuity
//    + LedgerProjection JSONL roundtrip compatibility
// ============================================================================

#[test]
fn timr_four_bucket_conservation_and_promotion_continuity_roundtrip() {
    // Compile-time exhaustive bucket mapping check across all 8 InterfaceMismatchKind variants.
    assert_eq!(
        InterfaceMismatchKind::ToolRouterParseError.timr_bucket(),
        TimrBucket::RoutingAndTier0
    );
    assert_eq!(
        InterfaceMismatchKind::ToolCallXmlParseError.timr_bucket(),
        TimrBucket::RoutingAndTier0
    );
    assert_eq!(
        InterfaceMismatchKind::UnknownToolName.timr_bucket(),
        TimrBucket::RoutingAndTier0
    );
    assert_eq!(
        InterfaceMismatchKind::ToolArgSchemaMismatch.timr_bucket(),
        TimrBucket::RoutingAndTier0
    );
    assert_eq!(
        InterfaceMismatchKind::MagpieSseParseError.timr_bucket(),
        TimrBucket::Tier1Foreground
    );
    assert_eq!(
        InterfaceMismatchKind::Tier2aReflectorMismatch.timr_bucket(),
        TimrBucket::Tier2aBuiltin
    );
    assert_eq!(
        InterfaceMismatchKind::Tier2bAcpProtocolError.timr_bucket(),
        TimrBucket::Tier2bAcpAndGate
    );
    assert_eq!(
        InterfaceMismatchKind::SideEffectGateViolation.timr_bucket(),
        TimrBucket::Tier2bAcpAndGate
    );

    let mut flywheel = FlywheelJsonlProjection::new("2026-12-31T18:00:00.000Z");
    let media = MediaSlab::default();
    let sample_records = vec![
        LedgerRecord {
            seq: 1,
            ws_epoch: 9,
            mono_ms: 100,
            utc_ts: None,
            turn_id: 1,
            turn_epoch: 1,
            event: DuplexEvent::InterfaceMismatch {
                turn_id: 1,
                turn_epoch: 1,
                mismatch_kind: InterfaceMismatchKind::ToolRouterParseError,
                detail_code: "router_bad_json".into(),
            },
            media: None,
        },
        LedgerRecord {
            seq: 2,
            ws_epoch: 9,
            mono_ms: 200,
            utc_ts: None,
            turn_id: 2,
            turn_epoch: 2,
            event: DuplexEvent::InterfaceMismatch {
                turn_id: 2,
                turn_epoch: 2,
                mismatch_kind: InterfaceMismatchKind::MagpieSseParseError,
                detail_code: "sse_bad_chunk".into(),
            },
            media: None,
        },
        LedgerRecord {
            seq: 3,
            ws_epoch: 9,
            mono_ms: 300,
            utc_ts: None,
            turn_id: 3,
            turn_epoch: 3,
            event: DuplexEvent::JobPromoted {
                job_id: "job-3".into(),
                turn_id: 3,
                from_turn_epoch: 3,
                from_tier: "tier1_foreground_loop".into(),
                to_tier: "tier2a_builtin_background".into(),
                reason: "mutating_tool_requested".into(),
                preserved_observations: 1,
                preserved_artifacts: 0,
            },
            media: None,
        },
        LedgerRecord {
            seq: 4,
            ws_epoch: 9,
            mono_ms: 400,
            utc_ts: None,
            turn_id: 3,
            turn_epoch: 3,
            event: DuplexEvent::InterfaceMismatch {
                turn_id: 3,
                turn_epoch: 3,
                mismatch_kind: InterfaceMismatchKind::Tier2aReflectorMismatch,
                detail_code: "markdown_fence_after_retry".into(),
            },
            media: None,
        },
        LedgerRecord {
            seq: 5,
            ws_epoch: 9,
            mono_ms: 500,
            utc_ts: None,
            turn_id: 4,
            turn_epoch: 4,
            event: DuplexEvent::InterfaceMismatch {
                turn_id: 4,
                turn_epoch: 4,
                mismatch_kind: InterfaceMismatchKind::Tier2bAcpProtocolError,
                detail_code: "acp_invalid_json".into(),
            },
            media: None,
        },
        LedgerRecord {
            seq: 6,
            ws_epoch: 9,
            mono_ms: 550,
            utc_ts: None,
            turn_id: 4,
            turn_epoch: 4,
            event: DuplexEvent::InterfaceMismatch {
                turn_id: 4,
                turn_epoch: 4,
                mismatch_kind: InterfaceMismatchKind::SideEffectGateViolation,
                detail_code: "confirmation_already_consumed".into(),
            },
            media: None,
        },
    ];

    for rec in &sample_records {
        flywheel.apply(rec, &media);
    }
    let jsonl = flywheel.into_jsonl();
    let reparsed = parse_flywheel_jsonl_to_records(&jsonl).expect("roundtrip JSONL");

    let timr = fold_ledger(&reparsed, &media, TimrMetricsProjection::default()).snapshot();
    assert_eq!(timr.interface_mismatch_events, 5);
    assert_eq!(timr.interface_mismatch_turns, 4);
    let bucket_sum: usize = timr.bucket_mismatch_events.values().sum();
    assert_eq!(
        bucket_sum, timr.interface_mismatch_events,
        "4-bucket mismatch event sum must conserve total interface_mismatch_events"
    );
    assert_eq!(
        timr.bucket_mismatch_events
            .get(&TimrBucket::RoutingAndTier0),
        Some(&1)
    );
    assert_eq!(
        timr.bucket_mismatch_events
            .get(&TimrBucket::Tier1Foreground),
        Some(&1)
    );
    assert_eq!(
        timr.bucket_mismatch_events.get(&TimrBucket::Tier2aBuiltin),
        Some(&1)
    );
    assert_eq!(
        timr.bucket_mismatch_events
            .get(&TimrBucket::Tier2bAcpAndGate),
        Some(&2)
    );
    assert_eq!(
        timr.bucket_mismatch_turns
            .get(&TimrBucket::Tier2bAcpAndGate),
        Some(&1),
        "two Tier2b/Gate mismatches on turn 4 must count as 1 distinct turn"
    );
    assert_eq!(timr.tier1_to_tier2_promotions, 1);
    assert_eq!(timr.tier1_to_tier2_continuity_preserved, 1);
}

// ============================================================================
// 8. Step 1B: Opt-in `delegate_acp` → `JobStartSpec::Tier2bAcp`, Resident Stdio
//    ACP Subprocess Reuse + Dirty Cancel/Crash Recovery, and UI Gate Dismissal
// ============================================================================

#[test]
fn delegate_acp_registered_only_when_acp_enabled_and_routes_to_tier2b_acp() {
    // 1. Disabled by default: zero extra tools in ToolRegistry.
    let reg_off = ToolRegistry::with_builtins();
    assert!(
        reg_off.get(DELEGATE_ACP_TOOL_NAME).is_none(),
        "with_builtins() must omit delegate_acp when ACP is disabled"
    );
    let reg_off_explicit = ToolRegistry::with_builtins_and_acp(false);
    assert!(reg_off_explicit.get(DELEGATE_ACP_TOOL_NAME).is_none());

    // 2. Enabled: registered as ReadOnly + Background with required `goal` parameter.
    let reg_on = ToolRegistry::with_builtins_and_acp(true);
    let acp_tool = reg_on
        .get(DELEGATE_ACP_TOOL_NAME)
        .expect("delegate_acp must be registered when ACP is enabled");
    assert_eq!(acp_tool.spec().mode, ToolExecMode::Background);
    assert_eq!(acp_tool.spec().side_effect, ToolSideEffect::ReadOnly);

    // 3. Drive TurnStateCore UnifiedPreSpeak with routed Tool("delegate_acp") -> Tier2bAcp.
    let mut cfg = TurnCoreConfig {
        tools_enabled: true,
        tool_router_enabled: true,
        acp_enabled: true,
        tool_specs: reg_on.specs_for_front_model(),
        ..TurnCoreConfig::default()
    };
    cfg.sidecar_asr_enabled = true;
    let mut core = TurnStateCore::try_new(cfg).expect("valid config");
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // Feed onset trigger with pre-cached sidecar transcript so UnifiedPreSpeak routes immediately.
    let d_tr = core.reduce(TurnEvent::TranscriptReady {
        now_ms: 100,
        turn_id: 1,
        turn_epoch: TurnEpoch(0),
        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
        transcript: LiveUserTranscript {
            turn_id: 1,
            text: "帮我点击右下角的 Apply 按钮".into(),
            asr_ms: 65.0,
            eou_ms: Some(65.0),
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 65.0,
            decode_steps: 10,
            audio_ms: 1600,
            kv_compacted: false,
            kv_compaction: None,
            captured_pcm_16k: None,
        },
    });
    audit_delta(&core, &d_tr, &mut audit, &mut records);
    surrender_all(d_tr.effects);

    let mut onset_out = make_chunk_output(10, 1, P1aLiveState::Listening);
    onset_out.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    onset_out.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_id: 1,
        turn_epoch: 0,
        chunk_index: 10,
        p_spk: 0.94,
        p_bc: 0.01,
        onset_h_t: vec![0.1, 0.2],
    });
    let d_step = step_audio(&mut core, 160, onset_out, &mut audit, &mut records);

    // Satisfy FetchConversationContext -> emits ExecCommand::RouteTurn.
    let fetch_purpose = d_step
        .effects
        .iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose.clone())
            }
            _ => None,
        })
        .expect("FetchConversationContext for UnifiedPreSpeakRoute");
    surrender_all(d_step.effects);

    let d_ctx = core.reduce(TurnEvent::SessionDone {
        now_ms: 180,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: fetch_purpose,
            snapshot: Default::default(),
        },
    });
    audit_delta(&core, &d_ctx, &mut audit, &mut records);

    let (route_id, route_ep, route_catalog) = d_ctx
        .effects
        .iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::RouteTurn {
                route_id,
                turn_epoch,
                req,
            }) => Some((*route_id, *turn_epoch, req.catalog.clone())),
            _ => None,
        })
        .expect("RouteTurn command");
    assert!(
        route_catalog
            .iter()
            .any(|c| c.name == DELEGATE_ACP_TOOL_NAME),
        "RouteTurn catalog must expose delegate_acp when acp_enabled == true"
    );
    surrender_all(d_ctx.effects);

    // Feed RouteDecided choosing delegate_acp -> must emit JobStartSpec::Tier2bAcp (not Tier2a).
    let d_route = core.reduce(TurnEvent::Exec {
        now_ms: 210,
        event: ExecEvent::RouteDecided {
            route_id,
            turn_epoch: route_ep,
            decision: ToolRouteDecision {
                selected_tool: Some(DELEGATE_ACP_TOOL_NAME.into()),
                escalate_foreground: false,
                raw_choice: DELEGATE_ACP_TOOL_NAME.into(),
                confidence: 0.95,
                probabilities: BTreeMap::from([(DELEGATE_ACP_TOOL_NAME.into(), 0.95)]),
                latency_ms: 18.0,
                fallback_reason: None,
            },
        },
    });
    audit_delta(&core, &d_route, &mut audit, &mut records);

    let mut saw_tier2b_start = false;
    let mut saw_tier2a_start = false;
    for eff in d_route.effects {
        match eff {
            TurnEffect::Exec(ExecCommand::Start { cap, spec, .. }) => {
                match spec {
                    JobStartSpec::Tier2bAcp { goal, .. } => {
                        saw_tier2b_start = true;
                        assert!(goal.contains("Apply"));
                    }
                    JobStartSpec::Tier2aBackground { .. } => {
                        saw_tier2a_start = true;
                    }
                    _ => {}
                }
                let _ = cap.surrender();
            }
            other => surrender_all(vec![other]),
        }
    }
    assert!(
        saw_tier2b_start && !saw_tier2a_start,
        "delegate_acp must dispatch JobStartSpec::Tier2bAcp and never Tier2aBackground"
    );
    audit.assert_all_ok();
}

#[tokio::test]
async fn resident_stdio_acp_reuses_child_across_clean_sessions_and_recovers_after_dirty_cancel_or_crash()
 {
    let stub_script = r#"
import json, os, sys, time
pid = os.getpid()
sys.stderr.write(f"stub_boot pid={pid}\n")
sys.stderr.flush()
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": f"sess-{pid}"}}), flush=True)
    elif method == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        if "HANG" in text:
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": f"sess-{pid}", "update": {"content": {"text": f"HANGING pid={pid}"}}}}), flush=True)
            time.sleep(30)
        elif "CRASH" in text:
            sys.stderr.write(f"stub_crash pid={pid}\n")
            sys.stderr.flush()
            sys.exit(2)
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"summary": f"OK pid={pid} goal={text}"}}), flush=True)
"#;

    let rt = ExecutionRuntime::builder()
        .config(ExecutionRuntimeConfig {
            acp: AcpConfig {
                command: "python3".into(),
                args: vec!["-u".into(), "-c".into(), stub_script.into()],
                cwd: None,
                timeout: Duration::from_secs(10),
                persistent: true,
            },
            ..ExecutionRuntimeConfig::default()
        })
        .build()
        .expect("build runtime with real StdioAcpTransportAdapter");
    assert!(rt.snapshot().acp_enabled);

    let mut stream = rt.bind_session(77);
    let mut core = TurnStateCore::try_new(TurnCoreConfig {
        acp_enabled: true,
        tool_specs: ToolRegistry::with_builtins_and_acp(true).specs_for_front_model(),
        ..TurnCoreConfig::default()
    })
    .unwrap();

    let extract_pid = |summary: &str| -> u64 {
        summary
            .split("pid=")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("missing pid= in summary: {summary:?}"))
    };

    let run_clean = |core: &mut TurnStateCore,
                     rt: &ExecutionRuntime,
                     call_id: &str,
                     goal: &str,
                     now_ms: u64| {
        let mut args = BTreeMap::new();
        args.insert("goal".into(), goal.into());
        let d = core.reduce(TurnEvent::Exec {
            now_ms,
            event: ExecEvent::RouteDecided {
                route_id: 0,
                turn_epoch: TurnEpoch(0),
                decision: ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: "none".into(),
                    confidence: 1.0,
                    probabilities: BTreeMap::new(),
                    latency_ms: 0.0,
                    fallback_reason: None,
                },
            },
        });
        surrender_all(d.effects);
        let mut out = make_chunk_output(now_ms / 160, 1, P1aLiveState::Listening);
        out.tool_trigger = Some(ForegroundToolTrigger {
            call_id: call_id.into(),
            turn_epoch: 0,
            turn_id: 1,
            user_text: goal.into(),
            call: ParsedToolCall {
                name: DELEGATE_ACP_TOOL_NAME.into(),
                arguments: args,
                raw_xml: format!(
                    "<tool_call><function=delegate_acp><parameter=goal>{goal}</parameter></function></tool_call>"
                ),
            },
        });
        let mut sd = core.reduce(TurnEvent::Transport {
            now_ms,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.0; 2560],
                inbound_queue_empty: true,
            },
        });
        let cap = sd
            .effects
            .drain(..)
            .find_map(|e| match e {
                TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
                other => {
                    surrender_all(vec![other]);
                    None
                }
            })
            .expect("step cap");
        let d_call = core.reduce(TurnEvent::SessionDone {
            now_ms: now_ms + 5,
            outcome: SessionOutcome::ChunkStepped {
                receipt: cap.consume_into_receipt(),
                output: out,
            },
        });
        let mut dispatched_job_id = None;
        for eff in d_call.effects {
            match eff {
                TurnEffect::Exec(cmd @ ExecCommand::Start { .. }) => {
                    if let ExecCommand::Start { ref job_id, .. } = cmd {
                        dispatched_job_id = Some(job_id.clone());
                    }
                    rt.dispatch(cmd).unwrap();
                }
                other => surrender_all(vec![other]),
            }
        }
        dispatched_job_id.expect("dispatched Tier2bAcp job_id")
    };

    // Session 1: clean run -> pid1
    let _j1 = run_clean(&mut core, &rt, "c1", "first", 160);
    let pid1 = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 1 timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            status, summary, ..
        } = ev
        {
            assert_eq!(status, AsyncTaskStatus::Completed);
            break extract_pid(&summary);
        }
    };

    // Session 2: clean run -> MUST reuse identical resident PID!
    let _j2 = run_clean(&mut core, &rt, "c2", "second", 320);
    let pid2 = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 2 timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            status, summary, ..
        } = ev
        {
            assert_eq!(status, AsyncTaskStatus::Completed);
            break extract_pid(&summary);
        }
    };
    assert_eq!(
        pid1, pid2,
        "resident StdioAcpTransportAdapter must reuse the same live child across clean sessions"
    );

    // Session 3: HANG + cancel -> marks unhealthy and reaps child.
    let j3 = run_clean(&mut core, &rt, "c3", "HANG", 480);
    loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 3 progress timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundProgress { ref summary, .. } = ev
            && summary.contains("HANGING")
        {
            break;
        }
    }
    rt.dispatch(ExecCommand::Cancel {
        job_id: Some(j3),
        call_id: None,
        turn_epoch: TurnEpoch(0),
        user_text: None,
        tool_call_xml: None,
        reason: "user_cancel_task".into(),
    })
    .unwrap();
    loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 3 cancel timeout")
            .expect("stream open");
        if matches!(ev, ExecEvent::BackgroundCancelled { .. }) {
            break;
        }
    }

    // Session 4: clean run -> MUST lazily respawn a fresh child with new PID!
    let _j4 = run_clean(&mut core, &rt, "c4", "after-cancel", 640);
    let pid4 = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 4 timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            status, summary, ..
        } = ev
        {
            assert_eq!(status, AsyncTaskStatus::Completed);
            break extract_pid(&summary);
        }
    };
    assert_ne!(
        pid4, pid1,
        "dirty cancel must reap old resident child and respawn fresh PID"
    );

    // Session 5: CRASH -> Failed + Tier2bAcpProtocolError, then Session 6 respawns cleanly!
    let _j5 = run_clean(&mut core, &rt, "c5", "CRASH", 800);
    loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 5 crash timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            status,
            mismatch_kind,
            ..
        } = ev
        {
            assert_eq!(status, AsyncTaskStatus::Failed);
            assert_eq!(
                mismatch_kind,
                Some(InterfaceMismatchKind::Tier2bAcpProtocolError)
            );
            break;
        }
    }

    let _j6 = run_clean(&mut core, &rt, "c6", "after-crash", 960);
    let pid6 = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("session 6 timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            status, summary, ..
        } = ev
        {
            assert_eq!(status, AsyncTaskStatus::Completed);
            break extract_pid(&summary);
        }
    };
    assert_ne!(
        pid6, pid4,
        "unexpected EOF/crash must reap dead resident child and respawn fresh PID"
    );
}

#[test]
fn cancel_background_task_dismisses_parked_acp_permission_card_in_ui_egress() {
    // Part A: UI `P1aClientControl::CancelTask` clears parked Tier2bAcp confirmation card.
    let mut core = TurnStateCore::try_new(TurnCoreConfig {
        acp_enabled: true,
        tool_specs: ToolRegistry::with_builtins_and_acp(true).specs_for_front_model(),
        ..TurnCoreConfig::default()
    })
    .unwrap();
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // Start a delegate_acp job so `job-1` exists in JobLedger as BackgroundRunning.
    let mut args = BTreeMap::new();
    args.insert("goal".into(), "点击 Apply".into());
    let mut start_out = make_chunk_output(1, 1, P1aLiveState::Listening);
    start_out.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "call-acp-1".into(),
        turn_epoch: 0,
        turn_id: 1,
        user_text: "点击 Apply".into(),
        call: ParsedToolCall {
            name: DELEGATE_ACP_TOOL_NAME.into(),
            arguments: args,
            raw_xml: "<tool_call><function=delegate_acp><parameter=goal>点击 Apply</parameter></function></tool_call>".into(),
        },
    });
    let d_start = step_audio(&mut core, 160, start_out, &mut audit, &mut records);
    let job_id = d_start
        .effects
        .iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start { job_id, .. }) => Some(job_id.clone()),
            _ => None,
        })
        .expect("started job_id");
    surrender_all(d_start.effects);

    // Park a Tier2bAcp reverse permission request on that job.
    let d_perm = core.reduce(TurnEvent::Exec {
        now_ms: 250,
        event: ExecEvent::PermissionRequested {
            request_id: "perm-acp-job-1-1".into(),
            job_id: job_id.clone(),
            turn_id: 1,
            origin: PermissionOrigin::Tier2bAcp,
            tool_name: "gui_click".into(),
            mode: ToolExecMode::Background,
            side_effect: ToolSideEffect::Mutating,
            summary: "点击 Apply (814, 644)".into(),
        },
    });
    audit_delta(&core, &d_perm, &mut audit, &mut records);
    surrender_all(d_perm.effects);
    assert!(
        d_perm.egress.iter().any(|e| matches!(
            e,
            TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::AwaitingConfirmation,
                awaiting_confirmation: true,
                ..
            }) if call_id == "perm-acp-job-1-1"
        )),
        "permission request must emit AwaitingConfirmation card"
    );

    // Cancel via UI `CancelTask` -> MUST emit ToolCallEvent(Cancelled, awaiting_confirmation: false)
    // AND ExecCommand::ResolvePermission(approved: false).
    let d_cancel = core.reduce(TurnEvent::Transport {
        now_ms: 400,
        ingress: TransportIngress::Control(P1aClientControl::CancelTask {
            task_id: job_id.0.clone(),
        }),
    });
    audit_delta(&core, &d_cancel, &mut audit, &mut records);

    assert!(
        d_cancel.egress.iter().any(|e| matches!(
            e,
            TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id,
                tool_name,
                status: AsyncTaskStatus::Cancelled,
                awaiting_confirmation: false,
                task_id: Some(tid),
                ..
            }) if call_id == "perm-acp-job-1-1" && tool_name == "gui_click" && tid == &job_id.0
        )),
        "CancelTask must emit ToolCallEvent(Cancelled, awaiting_confirmation=false) to dismiss parked UI gate card"
    );
    assert!(
        d_cancel.effects.iter().any(|e| matches!(
            e,
            TurnEffect::Exec(ExecCommand::ResolvePermission {
                request_id,
                approved: false,
                ..
            }) if request_id == "perm-acp-job-1-1"
        )),
        "CancelTask must also emit ResolvePermission(approved=false)"
    );
    surrender_all(d_cancel.effects);

    // Part B: Voice Tier 0 `cancel_background_task` (0-arg, no task_id -> resolved via
    // `ExecEvent::BackgroundCancelled`) also dismisses a parked `perm-acp-*` card!
    let mut args2 = BTreeMap::new();
    args2.insert("goal".into(), "点击保存".into());
    let mut start_out2 = make_chunk_output(2, 2, P1aLiveState::Listening);
    start_out2.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "call-acp-2".into(),
        turn_epoch: 1,
        turn_id: 2,
        user_text: "点击保存".into(),
        call: ParsedToolCall {
            name: DELEGATE_ACP_TOOL_NAME.into(),
            arguments: args2,
            raw_xml: "<tool_call><function=delegate_acp><parameter=goal>点击保存</parameter></function></tool_call>".into(),
        },
    });
    let d_start2 = step_audio(&mut core, 600, start_out2, &mut audit, &mut records);
    let job_id2 = d_start2
        .effects
        .iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start { job_id, .. }) => Some(job_id.clone()),
            _ => None,
        })
        .expect("started job_id2");
    surrender_all(d_start2.effects);

    let d_perm2 = core.reduce(TurnEvent::Exec {
        now_ms: 650,
        event: ExecEvent::PermissionRequested {
            request_id: "perm-acp-job-2-1".into(),
            job_id: job_id2.clone(),
            turn_id: 2,
            origin: PermissionOrigin::Tier2bAcp,
            tool_name: "gui_click".into(),
            mode: ToolExecMode::Background,
            side_effect: ToolSideEffect::Mutating,
            summary: "点击保存 (800, 680)".into(),
        },
    });
    audit_delta(&core, &d_perm2, &mut audit, &mut records);
    surrender_all(d_perm2.effects);

    // Trigger spoken Tier 0 `cancel_background_task` with 0 arguments.
    let mut cancel_out = make_chunk_output(3, 3, P1aLiveState::Listening);
    cancel_out.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "call-cancel-voice".into(),
        turn_epoch: 2,
        turn_id: 3,
        user_text: "别点了，取消吧".into(),
        call: ParsedToolCall {
            name: "cancel_background_task".into(),
            arguments: BTreeMap::new(),
            raw_xml: "<tool_call><function=cancel_background_task></function></tool_call>".into(),
        },
    });
    let d_voice_cancel = step_audio(&mut core, 700, cancel_out, &mut audit, &mut records);
    assert!(
        d_voice_cancel.effects.iter().any(|e| matches!(
            e,
            TurnEffect::Exec(ExecCommand::Cancel {
                job_id: None,
                reason,
                ..
            }) if reason == "tool_cancel_background_task"
        )),
        "0-arg cancel_background_task must emit ExecCommand::Cancel(job_id=None)"
    );
    surrender_all(d_voice_cancel.effects);

    let d_bg_cancelled = core.reduce(TurnEvent::Exec {
        now_ms: 720,
        event: ExecEvent::BackgroundCancelled {
            job_id: None,
            call_id: Some("call-cancel-voice".into()),
            turn_epoch: core.snapshot().turn_epoch,
            user_text: Some("别点了，取消吧".into()),
            tool_call_xml: Some(
                "<tool_call><function=cancel_background_task></function></tool_call>".into(),
            ),
            cancelled_event: Some(P1aServerMessage::BackgroundTaskEvent {
                task_id: job_id2.0.clone(),
                tool_name: Some("tier2b_acp".into()),
                status: AsyncTaskStatus::Cancelled,
                elapsed_ms: Some(120),
                summary: Some("已取消后台任务".into()),
                error: None,
                queued_for_announcement: false,
            }),
        },
    });
    audit_delta(&core, &d_bg_cancelled, &mut audit, &mut records);
    assert!(
        d_bg_cancelled.egress.iter().any(|e| matches!(
            e,
            TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::Cancelled,
                awaiting_confirmation: false,
                task_id: Some(tid),
                ..
            }) if call_id == "perm-acp-job-2-1" && tid == &job_id2.0
        )),
        "voice 0-arg cancel_background_task must dismiss parked perm-acp-* UI card"
    );
    surrender_all(d_bg_cancelled.effects);

    // Part C: Background job crash/timeout (`BackgroundSettled { Failed }`) while a `perm-acp-*`
    // card is parked MUST also emit `ToolCallEvent(Cancelled, awaiting_confirmation: false)`!
    let mut args3 = BTreeMap::new();
    args3.insert("goal".into(), "点击导出".into());
    let mut start_out3 = make_chunk_output(4, 4, P1aLiveState::Listening);
    start_out3.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "call-acp-3".into(),
        turn_epoch: 3,
        turn_id: 4,
        user_text: "点击导出".into(),
        call: ParsedToolCall {
            name: DELEGATE_ACP_TOOL_NAME.into(),
            arguments: args3,
            raw_xml: "<tool_call><function=delegate_acp><parameter=goal>点击导出</parameter></function></tool_call>".into(),
        },
    });
    let d_start3 = step_audio(&mut core, 900, start_out3, &mut audit, &mut records);
    let job_id3 = d_start3
        .effects
        .iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start { job_id, .. }) => Some(job_id.clone()),
            _ => None,
        })
        .expect("started job_id3");
    surrender_all(d_start3.effects);

    let d_perm3 = core.reduce(TurnEvent::Exec {
        now_ms: 950,
        event: ExecEvent::PermissionRequested {
            request_id: "perm-acp-job-3-1".into(),
            job_id: job_id3.clone(),
            turn_id: 4,
            origin: PermissionOrigin::Tier2bAcp,
            tool_name: "gui_click".into(),
            mode: ToolExecMode::Background,
            side_effect: ToolSideEffect::Mutating,
            summary: "点击导出 (900, 70)".into(),
        },
    });
    audit_delta(&core, &d_perm3, &mut audit, &mut records);
    surrender_all(d_perm3.effects);

    let d_settled_fail = core.reduce(TurnEvent::Exec {
        now_ms: 1000,
        event: ExecEvent::BackgroundSettled {
            job_id: job_id3.clone(),
            tool_name: Some("tier2b_acp".into()),
            status: AsyncTaskStatus::Failed,
            elapsed_ms: 100,
            summary: "后台任务执行失败".into(),
            error: Some("acp_eof".into()),
            announcement: None,
            reflector_retried: false,
            mismatch_kind: Some(InterfaceMismatchKind::Tier2bAcpProtocolError),
            mismatch_detail: Some("acp_eof".into()),
        },
    });
    audit_delta(&core, &d_settled_fail, &mut audit, &mut records);
    assert!(
        d_settled_fail.egress.iter().any(|e| matches!(
            e,
            TransportEgress::Control(P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::Cancelled,
                awaiting_confirmation: false,
                task_id: Some(tid),
                ..
            }) if call_id == "perm-acp-job-3-1" && tid == &job_id3.0
        )),
        "BackgroundSettled(Failed/TimedOut) must dismiss parked perm-acp-* UI card"
    );
    surrender_all(d_settled_fail.effects);
    audit.assert_all_ok();
}

#[tokio::test]
async fn cancelled_queued_acp_job_exits_without_prompt_or_killing_resident_child() {
    let prompt_log = std::env::temp_dir().join(format!(
        "omni_rs_acp_queued_cancel_prompts_{}.txt",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&prompt_log);
    let stub_script = format!(
        r#"
import json, os, sys
pid = os.getpid()
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"protocolVersion":1}}}}), flush=True)
    elif method == "session/new":
        print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"sessionId":f"sess-{{pid}}"}}}}), flush=True)
    elif method == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        with open({:?}, "a", encoding="utf-8") as fh:
            fh.write(f"{{pid}}:{{text}}\n")
        if "PARK" in text:
            print(json.dumps({{"jsonrpc":"2.0","id":1001,"method":"session/request_permission","params":{{"sessionId":f"sess-{{pid}}","toolCall":{{"title":"gui_click","description":"parked"}}}}}}), flush=True)
            reply = json.loads(sys.stdin.readline())
            print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"summary":f"PARK_DONE pid={{pid}}"}}}}), flush=True)
        else:
            print(json.dumps({{"jsonrpc":"2.0","id":mid,"result":{{"summary":f"OK pid={{pid}} goal={{text}}"}}}}), flush=True)
"#,
        prompt_log.to_string_lossy()
    );

    let rt = ExecutionRuntime::builder()
        .config(ExecutionRuntimeConfig {
            acp: AcpConfig {
                command: "python3".into(),
                args: vec!["-u".into(), "-c".into(), stub_script],
                cwd: None,
                timeout: Duration::from_secs(10),
                persistent: true,
            },
            ..ExecutionRuntimeConfig::default()
        })
        .build()
        .expect("build runtime");
    let mut stream = rt.bind_session(88);
    let mut core = TurnStateCore::try_new(TurnCoreConfig {
        acp_enabled: true,
        tool_specs: ToolRegistry::with_builtins_and_acp(true).specs_for_front_model(),
        ..TurnCoreConfig::default()
    })
    .unwrap();

    let dispatch_acp = |core: &mut TurnStateCore,
                        rt: &ExecutionRuntime,
                        call_id: &str,
                        goal: &str,
                        now_ms: u64|
     -> JobId {
        let mut args = BTreeMap::new();
        args.insert("goal".into(), goal.into());
        let mut out = make_chunk_output(now_ms / 160, 1, P1aLiveState::Listening);
        out.tool_trigger = Some(ForegroundToolTrigger {
            call_id: call_id.into(),
            turn_epoch: 0,
            turn_id: 1,
            user_text: goal.into(),
            call: ParsedToolCall {
                name: DELEGATE_ACP_TOOL_NAME.into(),
                arguments: args,
                raw_xml: format!(
                    "<tool_call><function=delegate_acp><parameter=goal>{goal}</parameter></function></tool_call>"
                ),
            },
        });
        let mut sd = core.reduce(TurnEvent::Transport {
            now_ms,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.0; 2560],
                inbound_queue_empty: true,
            },
        });
        let cap = sd
            .effects
            .drain(..)
            .find_map(|e| match e {
                TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
                other => {
                    surrender_all(vec![other]);
                    None
                }
            })
            .expect("step cap");
        let d_call = core.reduce(TurnEvent::SessionDone {
            now_ms: now_ms + 5,
            outcome: SessionOutcome::ChunkStepped {
                receipt: cap.consume_into_receipt(),
                output: out,
            },
        });
        let mut jid = None;
        for eff in d_call.effects {
            match eff {
                TurnEffect::Exec(cmd @ ExecCommand::Start { .. }) => {
                    if let ExecCommand::Start { ref job_id, .. } = cmd {
                        jid = Some(job_id.clone());
                    }
                    rt.dispatch(cmd).unwrap();
                }
                other => surrender_all(vec![other]),
            }
        }
        jid.expect("dispatched job_id")
    };

    // 1. Start Job 1 (`PARK`) and wait until it is parked on `PermissionRequested` holding resident lock.
    let job1 = dispatch_acp(&mut core, &rt, "q1", "PARK", 160);
    let perm_req_id = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("job1 perm timeout")
            .expect("stream open");
        if let ExecEvent::PermissionRequested { request_id, .. } = ev {
            let d = core.reduce(TurnEvent::Exec {
                now_ms: 200,
                event: ExecEvent::PermissionRequested {
                    request_id: request_id.clone(),
                    job_id: job1.clone(),
                    turn_id: 1,
                    origin: PermissionOrigin::Tier2bAcp,
                    tool_name: "gui_click".into(),
                    mode: ToolExecMode::Background,
                    side_effect: ToolSideEffect::Mutating,
                    summary: "parked".into(),
                },
            });
            surrender_all(d.effects);
            break request_id;
        }
    };

    // 2. Queue Job 2 (`NEVER_RUN`) while Job 1 holds the resident slot lock, then cancel Job 2 immediately!
    let job2 = dispatch_acp(&mut core, &rt, "q2", "NEVER_RUN", 320);
    tokio::time::sleep(Duration::from_millis(80)).await;
    rt.dispatch(ExecCommand::Cancel {
        job_id: Some(job2),
        call_id: None,
        turn_epoch: TurnEpoch(0),
        user_text: None,
        tool_call_xml: None,
        reason: "user_cancel_task".into(),
    })
    .unwrap();
    loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("job2 cancel timeout")
            .expect("stream open");
        if matches!(ev, ExecEvent::BackgroundCancelled { .. }) {
            break;
        }
    }

    // 3. Approve Job 1 so it finishes cleanly and returns the healthy child to the resident pool.
    let d_ok = core.reduce(TurnEvent::Transport {
        now_ms: 400,
        ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
            call_id: perm_req_id,
            approved: true,
        }),
    });
    for eff in d_ok.effects {
        if let TurnEffect::Exec(cmd) = eff {
            rt.dispatch(cmd).unwrap();
        } else {
            surrender_all(vec![eff]);
        }
    }
    let pid1 = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("job1 settle timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            job_id,
            status,
            summary,
            ..
        } = ev
            && job_id == job1
        {
            assert_eq!(status, AsyncTaskStatus::Completed);
            break summary
                .split("pid=")
                .nth(1)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .to_string();
        }
    };

    // 4. Start Job 3 (`AFTER_QUEUED_CANCEL`) -> MUST reuse identical resident PID (`pid1`),
    // proving cancelled Job 2 neither launched `session/prompt` nor killed the healthy child!
    let _job3 = dispatch_acp(&mut core, &rt, "q3", "AFTER_QUEUED_CANCEL", 560);
    let pid3 = loop {
        let ev = tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("job3 settle timeout")
            .expect("stream open");
        if let ExecEvent::BackgroundSettled {
            status, summary, ..
        } = ev
        {
            assert_eq!(status, AsyncTaskStatus::Completed);
            break summary
                .split("pid=")
                .nth(1)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .to_string();
        }
    };

    let prompts_logged = std::fs::read_to_string(&prompt_log).unwrap_or_default();
    let _ = std::fs::remove_file(&prompt_log);
    assert!(
        !prompts_logged.contains("NEVER_RUN"),
        "cancelled queued job must NEVER send session/prompt; saw:\n{prompts_logged}"
    );
    assert_eq!(
        pid1, pid3,
        "cancelling queued Job 2 must preserve Job 1's healthy resident worker PID"
    );
}
