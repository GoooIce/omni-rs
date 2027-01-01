//! Pure synchronous, deterministic state-machine test suite for Wave 2A M3:
//! `TurnStateCore::reduce` + linear `ActionCap<K>` / `ExternalStreamTicket` + 2-state Typestate
//! `DuplexHost<IdleHost | ActiveHost>` + read-only `TurnPolicyHook` + all 4 `LedgerProjection`s
//! (`FlywheelJsonlProjection`, `TimrMetricsProjection`, `ReplayTurnProjection`,
//! `InvariantAuditProjection`).
//!
//! Zero Tokio runtime, zero `Instant::now()`, zero wall-clock sleeps, zero model weights, zero I/O.

use std::{collections::BTreeMap, sync::Arc};

use lfm3_duplex::{
    AUDIO_IN_SAMPLES_PER_CHUNK, AsyncTaskStatus, ConfirmationOutcome, DuplexEvent, DuplexHost,
    ExecCommand, ExecEvent, ExecutionHarness, ExternalStreamTicket, FillerAudioCache,
    FlywheelJsonlProjection, ForegroundToolTrigger, InterfaceMismatchKind, InterfaceMismatchRecord,
    InvariantAuditProjection, JobId, JobStartSpec, LedgerProjection, LedgerRecord,
    LegacyFrontModelAsrAdapter, LiveP1aChunkOutput, LiveUserTranscript, MediaSlab,
    P1aClientControl, P1aLiveState, P1aRunSpec, P1aServerMessage, ParsedToolCall,
    PendingAnnouncement, PreSpeakRouteTrigger, ReplayTurnProjection, RouteContextAugment,
    RouteObservation, ScriptedTestTranscriberAdapter, ScriptedTurnBehavior, SessionAction,
    SessionOutcome, TimrMetricsProjection, ToolExecMode, ToolRouteDecision, ToolSideEffect,
    ToolSpec, TranscriptReadyEvent, TranscriptSource, TransportEgress, TransportIngress,
    TurnCoreConfig, TurnDelta, TurnEffect, TurnEpoch, TurnEvent, TurnPolicyHook, TurnStateCore,
    TurnTranscriberPort, fold_ledger, parse_flywheel_jsonl_to_records,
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
        asr_ms: 14.5,
        eou_ms: None,
        interrupted: false,
        skipped: false,
        prepare_audio_ms: 2.0,
        prefill_ms: 4.0,
        decode_ms: 8.5,
        decode_steps: 4,
        audio_ms: 480,
        kv_compacted: false,
        kv_compaction: None,
        captured_pcm_16k: None,
    }
}

fn build_config_with_tools(tool_router_enabled: bool, escalation_enabled: bool) -> TurnCoreConfig {
    TurnCoreConfig {
        ws_epoch: 7,
        tools_enabled: true,
        tool_router_enabled,
        escalation_enabled,
        background_delegation_enabled: true,
        filler_grace_ms: 250,
        escalation_filler_grace_ms: 250,
        escalation_first_clause_ms: 6_000,
        escalation_total_ms: 30_000,
        announcement_idle_ms: 1_000,
        confirmation_timeout_ms: 5_000,
        filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
            vec![vec![120_i16; 3840]],
            vec![vec![240_i16; 3840]],
        )),
        tool_specs: vec![
            ToolSpec {
                name: "get_current_time".into(),
                description: "获取当前时间".into(),
                parameters_schema: json!({ "type": "object", "properties": {}, "required": [] }),
                mode: ToolExecMode::Foreground,
                side_effect: ToolSideEffect::ReadOnly,
            },
            ToolSpec {
                name: "delete_note".into(),
                description: "删除指定笔记".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": { "id": { "type": "string" } },
                    "required": ["id"]
                }),
                mode: ToolExecMode::Foreground,
                side_effect: ToolSideEffect::Mutating,
            },
            ToolSpec {
                name: "delegate_background".into(),
                description: "后台深度调研".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": { "goal": { "type": "string" } },
                    "required": ["goal"]
                }),
                mode: ToolExecMode::Background,
                side_effect: ToolSideEffect::ReadOnly,
            },
        ],
        ..TurnCoreConfig::default()
    }
}

fn surrender_all_effects(effects: Vec<TurnEffect>) {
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

fn feed_and_audit<P: TurnPolicyHook>(
    core: &mut TurnStateCore<P>,
    event: TurnEvent,
    audit: &mut InvariantAuditProjection,
    records: &mut Vec<LedgerRecord<DuplexEvent>>,
) -> TurnDelta {
    let delta = core.reduce(event);
    for rec in &delta.audit_records {
        audit.apply(rec, core.media_slab());
        records.push(rec.clone());
    }
    delta
}

fn step_audio_sync<P: TurnPolicyHook>(
    core: &mut TurnStateCore<P>,
    now_ms: u64,
    output: LiveP1aChunkOutput,
    audit: &mut InvariantAuditProjection,
    records: &mut Vec<LedgerRecord<DuplexEvent>>,
) -> TurnDelta {
    let d0 = feed_and_audit(
        core,
        TurnEvent::Transport {
            now_ms,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
                inbound_queue_empty: true,
            },
        },
        audit,
        records,
    );
    let step_cap = d0
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            _ => None,
        })
        .expect("TurnStateCore must mint ActionCap<StepAudio>");
    let receipt = step_cap.consume_into_receipt();
    feed_and_audit(
        core,
        TurnEvent::SessionDone {
            now_ms: now_ms + 5,
            outcome: SessionOutcome::ChunkStepped { receipt, output },
        },
        audit,
        records,
    )
}

#[test]
fn single_turn_epoch_sovereignty_and_hard_barge_in_preserves_backend_delegation() {
    let mut core = TurnStateCore::new(build_config_with_tools(false, false));
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let _ = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 0,
            ingress: TransportIngress::Connected { ws_epoch: 7 },
        },
        &mut audit,
        &mut records,
    );
    assert_eq!(core.snapshot().turn_epoch, TurnEpoch(0));

    // Turn 1: trigger delegate_background -> submit -> bg-1 active.
    let mut out1 = make_chunk_output(1, 1, P1aLiveState::Listening);
    out1.event = Some("TOOL_CALL_TRIGGERED".into());
    out1.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-bg-1".into(),
        turn_epoch: 0,
        turn_id: 1,
        user_text: "帮我后台调研一下".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=delegate_background><parameter=goal>调研</parameter></function></tool_call>".into(),
            name: "delegate_background".into(),
            arguments: BTreeMap::from([("goal".into(), "调研".into())]),
        },
    });
    let d1 = step_audio_sync(&mut core, 160, out1, &mut audit, &mut records);
    assert_eq!(core.snapshot().turn_epoch, TurnEpoch(1));

    let ctx_purpose = d1
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .expect("delegate_background fetches context");
    let d_sub = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 170,
            outcome: SessionOutcome::ConversationContextFetched {
                purpose: ctx_purpose,
                snapshot: Default::default(),
            },
        },
        &mut audit,
        &mut records,
    );
    let (bg_cap, bg_job_id, bg_call_id, bg_tool_name, bg_side_effect, bg_user_text, bg_xml) = d_sub
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start {
                cap,
                job_id,
                spec:
                    JobStartSpec::Tier2aBackground {
                        call_id,
                        tool_name,
                        side_effect,
                        user_text,
                        tool_call_xml,
                        ..
                    },
            }) => Some((
                cap,
                job_id,
                call_id,
                tool_name,
                side_effect,
                user_text,
                tool_call_xml,
            )),
            _ => None,
        })
        .expect("must mint ActionCap<ExecStart> for Tier2aBackground");
    let d_ack = feed_and_audit(
        &mut core,
        TurnEvent::Exec {
            now_ms: 180,
            event: ExecEvent::BackgroundSubmitted {
                receipt_stamp: bg_cap.consume_into_receipt().stamp(),
                job_id: bg_job_id,
                call_id: bg_call_id,
                tool_name: bg_tool_name,
                side_effect: bg_side_effect,
                user_text: bg_user_text,
                tool_call_xml: bg_xml,
                result: Ok("已提交后台任务".into()),
            },
        },
        &mut audit,
        &mut records,
    );
    surrender_all_effects(d_ack.effects);
    assert_eq!(core.snapshot().active_background_tasks, 1);

    // Turn 2: trigger a foreground ReadOnly tool (get_current_time) -> epoch advances 1 -> 2.
    let mut out2 = make_chunk_output(2, 2, P1aLiveState::Listening);
    out2.event = Some("TOOL_CALL_TRIGGERED".into());
    out2.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-fg-2".into(),
        turn_epoch: 0,
        turn_id: 2,
        user_text: "现在几点了".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=get_current_time></function></tool_call>".into(),
            name: "get_current_time".into(),
            arguments: BTreeMap::new(),
        },
    });
    let d2 = step_audio_sync(&mut core, 320, out2, &mut audit, &mut records);
    assert_eq!(core.snapshot().turn_epoch, TurnEpoch(2));
    let (fg_cap, fg_job_id) = d2
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start {
                cap,
                job_id,
                spec: JobStartSpec::Tier0Tool { .. },
            }) => Some((cap, job_id)),
            _ => None,
        })
        .expect("ReadOnly foreground tool mints ActionCap<ExecStart>");
    let fg_receipt = fg_cap.consume_into_receipt();

    // Turn 3: hard barge-in while foreground tool tc-fg-2 AND background job-1 are both running!
    let mut out_barge = make_chunk_output(3, 2, P1aLiveState::BargeIn);
    out_barge.event = Some("YIELD_BARGE_IN".into());
    out_barge.flush_playback = true;
    let d_barge = step_audio_sync(&mut core, 480, out_barge, &mut audit, &mut records);

    assert_eq!(core.snapshot().turn_epoch, TurnEpoch(3));
    assert!(d_barge.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Exec(ExecCommand::CancelForegroundEpoch {
            turn_epoch: TurnEpoch(2)
        })
    )));
    assert!(d_barge.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Session(SessionAction::RecordCancelledTool { call_id, .. }) if call_id == "tc-fg-2"
    )));
    // Hard barge-in MUST NEVER cancel Backend delegation!
    assert!(!d_barge.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Exec(ExecCommand::Cancel { .. } | ExecCommand::CancelAllBackground)
    )));
    assert_eq!(core.snapshot().active_background_tasks, 1);

    // Late stale ForegroundToolFinished from epoch 2 MUST NOT mint SpeakCommit.
    let d_stale = feed_and_audit(
        &mut core,
        TurnEvent::Exec {
            now_ms: 520,
            event: ExecEvent::ForegroundToolFinished {
                receipt_stamp: fg_receipt.stamp(),
                job_id: fg_job_id,
                call_id: "tc-fg-2".into(),
                result: Ok("12:00".into()),
            },
        },
        &mut audit,
        &mut records,
    );
    assert!(d_stale.effects.is_empty());
    assert!(d_stale.egress.is_empty());

    audit.assert_all_ok();
}

#[test]
fn side_effect_gate_single_use_confirm_replay_rejection_and_logical_timeout() {
    let mut core = TurnStateCore::new(build_config_with_tools(false, false));
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let trigger_mutating =
        |core: &mut TurnStateCore,
         chunk: u64,
         turn_id: u64,
         call_id: &str,
         now_ms: u64,
         audit: &mut InvariantAuditProjection,
         records: &mut Vec<LedgerRecord<DuplexEvent>>| {
            let mut out = make_chunk_output(chunk, turn_id, P1aLiveState::Listening);
            out.event = Some("TOOL_CALL_TRIGGERED".into());
            out.tool_trigger = Some(ForegroundToolTrigger {
            call_id: call_id.into(),
            turn_epoch: 0,
            turn_id,
            user_text: "帮我删除笔记42".into(),
            call: ParsedToolCall {
                raw_xml: "<tool_call><function=delete_note><parameter=id>42</parameter></function></tool_call>".into(),
                name: "delete_note".into(),
                arguments: BTreeMap::from([("id".into(), "42".into())]),
            },
        });
            step_audio_sync(core, now_ms, out, audit, records)
        };

    // Case 1: Approved once -> executes -> replay rejected with AlreadyConsumed.
    let d1 = trigger_mutating(&mut core, 1, 1, "tc-mut-1", 100, &mut audit, &mut records);
    assert!(
        d1.effects.is_empty(),
        "Mutating tool must NOT run before confirmation"
    );
    assert_eq!(core.snapshot().pending_confirmations, 1);

    let d1_ok = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 500,
            ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
                call_id: "tc-mut-1".into(),
                approved: true,
            }),
        },
        &mut audit,
        &mut records,
    );
    let (cap1, job1) = d1_ok
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start {
                cap,
                job_id,
                spec: JobStartSpec::Tier0Tool { .. },
            }) => Some((cap, job_id)),
            _ => None,
        })
        .expect("approved mutating tool must mint ActionCap<ExecStart>");
    let d1_fin = feed_and_audit(
        &mut core,
        TurnEvent::Exec {
            now_ms: 600,
            event: ExecEvent::ForegroundToolFinished {
                receipt_stamp: cap1.consume_into_receipt().stamp(),
                job_id: job1,
                call_id: "tc-mut-1".into(),
                result: Ok("已删除笔记42".into()),
            },
        },
        &mut audit,
        &mut records,
    );
    surrender_all_effects(d1_fin.effects);

    let d1_replay = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 650,
            ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
                call_id: "tc-mut-1".into(),
                approved: true,
            }),
        },
        &mut audit,
        &mut records,
    );
    assert!(d1_replay.effects.is_empty());
    assert!(d1_replay.egress.iter().any(|f| matches!(
        f,
        TransportEgress::Control(P1aServerMessage::Error { message }) if message.contains("already consumed")
    )));

    // Case 2: Rejected -> G1 cancelled record, no execution.
    let _ = trigger_mutating(&mut core, 2, 2, "tc-mut-2", 1_000, &mut audit, &mut records);
    let d2_rej = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 1_200,
            ingress: TransportIngress::Control(P1aClientControl::ConfirmTool {
                call_id: "tc-mut-2".into(),
                approved: false,
            }),
        },
        &mut audit,
        &mut records,
    );
    assert!(d2_rej.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Session(SessionAction::RecordCancelledTool { call_id, .. }) if call_id == "tc-mut-2"
    )));

    // Case 3: Logical clock timeout (5_000 ms after chunk step at 2_005 -> expires at 7_005).
    let d3 = trigger_mutating(&mut core, 3, 3, "tc-mut-3", 2_000, &mut audit, &mut records);
    assert_eq!(d3.next_deadline_ms, Some(7_005));

    let d3_early = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 7_004,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert!(d3_early.effects.is_empty());
    assert_eq!(core.snapshot().pending_confirmations, 1);

    let d3_exp = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 7_005,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert_eq!(core.snapshot().pending_confirmations, 0);
    assert!(d3_exp.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Session(SessionAction::RecordCancelledTool { call_id, .. }) if call_id == "tc-mut-3"
    )));
    assert!(d3_exp.audit_records.iter().any(|r| matches!(
        r.event,
        DuplexEvent::ToolConfirmationResolved {
            outcome: ConfirmationOutcome::TimedOut,
            ..
        }
    )));

    audit.assert_all_ok();
}

#[test]
fn single_writer_pending_announcement_fifo_respects_1s_silence_gate() {
    let mut core = TurnStateCore::new(build_config_with_tools(false, false));
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let mut speech_out = make_chunk_output(1, 1, P1aLiveState::Listening);
    speech_out.is_speech = true;
    let _ = step_audio_sync(&mut core, 1_000, speech_out, &mut audit, &mut records);

    for (idx, tid) in ["bg-1", "bg-2"].into_iter().enumerate() {
        let ann = PendingAnnouncement {
            task_id: tid.into(),
            tool_name: Some("delegate_background".into()),
            summary: format!("结果 {tid}"),
            status: AsyncTaskStatus::Completed,
            elapsed_ms: 200,
        };
        let _ = feed_and_audit(
            &mut core,
            TurnEvent::Exec {
                now_ms: 1_100 + (idx as u64) * 10,
                event: ExecEvent::BackgroundSettled {
                    job_id: JobId(tid.into()),
                    tool_name: Some("delegate_background".into()),
                    status: AsyncTaskStatus::Completed,
                    elapsed_ms: 200,
                    summary: format!("结果 {tid}"),
                    error: None,
                    announcement: Some(ann),
                    reflector_retried: false,
                    mismatch_kind: None,
                    mismatch_detail: None,
                },
            },
            &mut audit,
            &mut records,
        );
    }
    assert_eq!(core.snapshot().pending_announcements, 2);
    assert_eq!(core.snapshot().next_deadline_ms, None);

    // Silent listening starts at 2_005 -> deadline is 3_005.
    let silent_out = make_chunk_output(2, 1, P1aLiveState::Listening);
    let d_sil = step_audio_sync(&mut core, 2_000, silent_out, &mut audit, &mut records);
    assert_eq!(d_sil.next_deadline_ms, Some(3_005));

    let d_early = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 3_004,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert!(d_early.effects.is_empty());

    let d_fire = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 3_005,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert_eq!(core.snapshot().pending_announcements, 1);
    let (ann_cap, ann_item) = d_fire
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::SpeakAnnouncement { cap, announcement }) => {
                Some((cap, announcement))
            }
            _ => None,
        })
        .expect("must mint ActionCap<AnnouncementSpeak> after 1s silence");
    assert_eq!(ann_item.task_id, "bg-1");

    let mut ann_out = make_chunk_output(3, 2, P1aLiveState::Speaking);
    ann_out.event = Some("UTTERANCE_EOS".into());
    ann_out.text_delta = "结果 bg-1".into();
    let d_done = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 3_050,
            outcome: SessionOutcome::AnnouncementSpeakOnset {
                receipt: ann_cap.consume_into_receipt(),
                task_id: "bg-1".into(),
                output: Some(ann_out),
            },
        },
        &mut audit,
        &mut records,
    );
    assert_eq!(d_done.next_deadline_ms, Some(4_050));

    let d_fire2 = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 4_050,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    let (ann_cap2, ann_item2) = d_fire2
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::SpeakAnnouncement { cap, announcement }) => {
                Some((cap, announcement))
            }
            _ => None,
        })
        .expect("must pop second FIFO announcement bg-2");
    assert_eq!(ann_item2.task_id, "bg-2");
    let _ = ann_cap2.surrender();

    audit.assert_all_ok();
}

#[test]
fn duplex_host_typestate_enforces_idle_only_reload_and_external_stream_ticket_linearity() {
    let base = ExecutionHarness::shared_default();
    let run_spec = P1aRunSpec::default();
    let mut host = DuplexHost::new(
        Arc::clone(&base),
        &run_spec,
        Arc::new(FillerAudioCache::default()),
    );
    assert_eq!(host.active_connections(), 0);

    // 1. IdleHost can mint linear ActionCap<HarnessReload> and commit a new harness.
    let cap1 = host.begin_harness_reload(100);
    let cand = Arc::new(
        ExecutionHarness::from_json_str(r#"{ "name": "wave2a-v2" }"#).expect("parse candidate"),
    );
    let rec1 = host.commit_harness_reload(
        cap1.consume_into_receipt(),
        120,
        Arc::clone(&cand),
        None,
        14,
        28,
        Arc::new(FillerAudioCache::default()),
        2,
        4,
        3,
        6,
    );
    assert_eq!(host.harness().name(), "wave2a-v2");
    assert_eq!(host.snapshot().reload_count, 1);
    assert!(matches!(
        rec1.event,
        DuplexEvent::HarnessReloaded {
            harness_reload_count: 1,
            ..
        }
    ));

    // 2. Open session transitions IdleHost -> ActiveHost (begin_harness_reload does NOT exist on ActiveHost).
    let (mut active_host, core) = host.open_session(build_config_with_tools(true, true));
    assert_eq!(active_host.active_connections(), 1);
    let busy_rec = active_host.record_reload_rejected_busy(200, "active session exists".into());
    assert!(matches!(
        busy_rec.event,
        DuplexEvent::HarnessReloadRejected {
            active_connections: Some(1),
            ..
        }
    ));
    assert_eq!(active_host.harness().name(), "wave2a-v2");

    // 3. Close session returns DuplexHost<IdleHost>, unlocking reload again.
    let mut idle_again = active_host.close_session(core);
    let cap2 = idle_again.begin_harness_reload(300);
    let _ = idle_again.commit_harness_reload(
        cap2.consume_into_receipt(),
        320,
        base,
        None,
        12,
        24,
        Arc::new(FillerAudioCache::default()),
        3,
        4,
        3,
        6,
    );
    assert_eq!(idle_again.snapshot().reload_count, 2);

    // 4. Verify linear ExternalStreamTicket push_clause(&mut self) -> finish(self) consumption.
    let mut core_esc = TurnStateCore::new(build_config_with_tools(false, true));
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();
    let mut pre_out = make_chunk_output(1, 1, P1aLiveState::Listening);
    pre_out.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre_out.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 1,
        chunk_index: 1,
        p_spk: 0.91,
        p_bc: 0.02,
        onset_h_t: vec![0.1, 0.2, 0.3, 0.4],
    });
    let d_pre = step_audio_sync(&mut core_esc, 100, pre_out, &mut audit, &mut records);
    let asr_cap = d_pre
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }) => Some(cap),
            _ => None,
        })
        .unwrap();
    let d_asr = feed_and_audit(
        &mut core_esc,
        TurnEvent::SessionDone {
            now_ms: 120,
            outcome: SessionOutcome::PostTurnAsrDone {
                receipt: asr_cap.consume_into_receipt(),
                transcript: Some(make_transcript(1, "帮我分析一下架构")),
            },
        },
        &mut audit,
        &mut records,
    );
    let ctx_purpose = d_asr
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d_dir = feed_and_audit(
        &mut core_esc,
        TurnEvent::SessionDone {
            now_ms: 130,
            outcome: SessionOutcome::ConversationContextFetched {
                purpose: ctx_purpose,
                snapshot: Default::default(),
            },
        },
        &mut audit,
        &mut records,
    );
    let speak_cap = d_dir
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::SpeakDirectFallback { cap, .. }) => Some(cap),
            _ => None,
        })
        .expect("direct fallback mints SpeakCommit");
    let mut ticket = ExternalStreamTicket::open(speak_cap);
    let act_push = ticket.push_clause("第一句。".into());
    assert!(matches!(
        act_push,
        SessionAction::PushExternalClause {
            turn_epoch: TurnEpoch(1),
            ..
        }
    ));
    assert_eq!(ticket.pushed_clauses(), 1);
    let act_fin = ticket.finish();
    assert!(matches!(
        act_fin,
        SessionAction::FinishExternalStream {
            turn_epoch: TurnEpoch(1)
        }
    ));
    audit.assert_all_ok();
}

#[derive(Clone, Default)]
struct VoiceMemTestPolicy;

impl TurnPolicyHook for VoiceMemTestPolicy {
    fn augment_route_context(&self, obs: &RouteObservation<'_>, aug: &mut RouteContextAugment) {
        if obs.user_text.contains("上次") {
            aug.push_context_snippet("VoiceMem:用户偏好极简答复");
        }
    }
}

#[test]
fn m4_parallel_sidecar_transcript_short_circuits_gpu_asr_and_policy_hook_augments_route() {
    let mut core =
        TurnStateCore::with_policy(build_config_with_tools(true, true), VoiceMemTestPolicy);
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // 1. M4 parallel sidecar partial (ignored) then final (cached).
    let d_part = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 80,
            turn_id: 1,
            turn_epoch: TurnEpoch(0),
            source: TranscriptSource::ParallelSidecarAsr { is_final: false },
            transcript: make_transcript(1, "上次"),
        },
        &mut audit,
        &mut records,
    );
    assert!(d_part.effects.is_empty());
    assert_eq!(core.snapshot().cached_m4_transcripts, 0);

    let d_final = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 110,
            turn_id: 1,
            turn_epoch: TurnEpoch(0),
            source: TranscriptSource::ParallelSidecarAsr { is_final: true },
            transcript: make_transcript(1, "上次说的方案能展开吗"),
        },
        &mut audit,
        &mut records,
    );
    assert!(d_final.effects.is_empty());
    assert_eq!(core.snapshot().cached_m4_transcripts, 1);

    // 2. PreSpeakRouteTrigger arrives for turn_id = 1 -> short-circuits GPU RunPostTurnAsr!
    let mut pre_out = make_chunk_output(1, 1, P1aLiveState::Listening);
    pre_out.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre_out.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 1,
        chunk_index: 1,
        p_spk: 0.93,
        p_bc: 0.01,
        onset_h_t: vec![0.5, -0.5, 0.25, 0.75],
    });
    let d_pre = step_audio_sync(&mut core, 160, pre_out, &mut audit, &mut records);
    assert!(
        !d_pre
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
        "M4 cached final sidecar transcript must short-circuit GPU RunPostTurnAsr"
    );
    let ctx_purpose = d_pre
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .expect("must immediately fetch context for unified routing");

    // 3. RouteTurn request includes read-only VoiceMem TurnPolicyHook snippet!
    let d_route = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 170,
            outcome: SessionOutcome::ConversationContextFetched {
                purpose: ctx_purpose,
                snapshot: Default::default(),
            },
        },
        &mut audit,
        &mut records,
    );
    let req = d_route
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::RouteTurn { req, .. }) => Some(req),
            _ => None,
        })
        .expect("must emit ExecCommand::RouteTurn");
    assert!(
        req.recent_history
            .iter()
            .any(|s| s == "VoiceMem:用户偏好极简答复"),
        "VoiceMem TurnPolicyHook must inject read-only context snippet: {:?}",
        req.recent_history
    );

    // 4. Late duplicate GPU ASR for turn_id = 1 is deduplicated.
    let asr_before = records
        .iter()
        .filter(|r| matches!(r.event, DuplexEvent::UserAsrCompleted { .. }))
        .count();
    let _ = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 200,
            turn_id: 1,
            turn_epoch: TurnEpoch(1),
            source: TranscriptSource::PostTurnGpuAsr,
            transcript: make_transcript(1, "上次说的方案能展开吗"),
        },
        &mut audit,
        &mut records,
    );
    let asr_after = records
        .iter()
        .filter(|r| matches!(r.event, DuplexEvent::UserAsrCompleted { .. }))
        .count();
    assert_eq!(asr_before, 1);
    assert_eq!(asr_after, 1);

    audit.assert_all_ok();
}

#[test]
fn filler_grace_250ms_and_escalation_fail_open_timeout_work_deterministically() {
    let mut core = TurnStateCore::new(build_config_with_tools(true, true));
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // Feed M4 final transcript for an analytical question -> EscalateForeground.
    let _ = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 50,
            turn_id: 1,
            turn_epoch: TurnEpoch(0),
            source: TranscriptSource::ParallelSidecarAsr { is_final: true },
            transcript: make_transcript(1, "为什么 Rust 的生命周期借用检查器能防止数据竞争"),
        },
        &mut audit,
        &mut records,
    );
    let mut pre = make_chunk_output(1, 1, P1aLiveState::Listening);
    pre.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 1,
        chunk_index: 1,
        p_spk: 0.94,
        p_bc: 0.0,
        onset_h_t: vec![0.1, 0.2],
    });
    let d_pre = step_audio_sync(&mut core, 100, pre, &mut audit, &mut records);
    let p_ctx = d_pre
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d_r = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 110,
            outcome: SessionOutcome::ConversationContextFetched {
                purpose: p_ctx,
                snapshot: Default::default(),
            },
        },
        &mut audit,
        &mut records,
    );
    let (route_id, route_ep) = d_r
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
        .unwrap();

    let d_dec = feed_and_audit(
        &mut core,
        TurnEvent::Exec {
            now_ms: 120,
            event: ExecEvent::RouteDecided {
                route_id,
                turn_epoch: route_ep,
                decision: ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: true,
                    raw_choice: "escalate_foreground".into(),
                    confidence: 0.95,
                    probabilities: BTreeMap::from([("escalate_foreground".into(), 0.95)]),
                    latency_ms: 15.0,
                    fallback_reason: None,
                },
            },
        },
        &mut audit,
        &mut records,
    );
    // 250 ms thinking filler deadline = 120 + 250 = 370 ms!
    assert_eq!(d_dec.next_deadline_ms, Some(370));
    let esc_ctx = d_dec
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d_esc_start = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 125,
            outcome: SessionOutcome::ConversationContextFetched {
                purpose: esc_ctx,
                snapshot: Default::default(),
            },
        },
        &mut audit,
        &mut records,
    );
    let esc_cap = d_esc_start
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start {
                cap,
                spec: JobStartSpec::Tier1ForegroundLoop { .. },
                ..
            }) => Some(cap),
            _ => None,
        })
        .expect("must mint ActionCap<ExecStart> for Tier1ForegroundLoop");
    let _esc_stamp = esc_cap.consume_into_receipt().stamp();

    // Advance logical clock to 370 ms -> thinking filler fires!
    let d_fill = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 370,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert!(
        d_fill
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::PlayFillerClip { .. })))
    );
    surrender_all_effects(d_fill.effects);
    // Next deadline is now 6 s first-clause timeout (120 + 6000 = 6120 ms)!
    assert_eq!(core.snapshot().next_deadline_ms, Some(6_120));

    // Advance logical clock to 6_120 ms -> fail-open to local SpeakDirectFallback!
    let d_timeout = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 6_120,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert!(d_timeout.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Session(SessionAction::SpeakDirectFallback { .. })
    )));
    assert!(d_timeout.audit_records.iter().any(|r| matches!(
        r.event,
        DuplexEvent::EscalationFallbackLocal { ref reason, filler_sent: true, .. }
            if reason == "first_clause_timeout"
    )));
    surrender_all_effects(d_timeout.effects);

    audit.assert_all_ok();
}

#[test]
fn timr_5_interface_mismatch_kinds_and_dropped_chunks_roundtrip_all_projections() {
    let mut core = TurnStateCore::new(build_config_with_tools(true, true));
    let mut audit = InvariantAuditProjection::default();
    let mut flywheel = FlywheelJsonlProjection::new("2026-12-31T12:00:00.000Z");
    let mut records = Vec::new();

    let apply_all = |delta: TurnDelta,
                     core: &TurnStateCore,
                     audit: &mut InvariantAuditProjection,
                     flywheel: &mut FlywheelJsonlProjection,
                     records: &mut Vec<LedgerRecord<DuplexEvent>>| {
        for rec in &delta.audit_records {
            audit.apply(rec, core.media_slab());
            flywheel.apply(rec, core.media_slab());
            records.push(rec.clone());
        }
        delta.effects
    };

    // 1. PR #154 ClientTelemetry dropped_chunks: 3 + 2 = 5.
    let d_drop1 = core.reduce(TurnEvent::Transport {
        now_ms: 50,
        ingress: TransportIngress::Control(P1aClientControl::ClientTelemetry {
            dropped_chunks: 3,
            in_flight_chunks: Some(3),
            client_ts_ms: Some(1_735_000_000_001),
        }),
    });
    let _ = apply_all(d_drop1, &core, &mut audit, &mut flywheel, &mut records);
    let d_drop2 = core.reduce(TurnEvent::Transport {
        now_ms: 80,
        ingress: TransportIngress::Control(P1aClientControl::ClientTelemetry {
            dropped_chunks: 2,
            in_flight_chunks: Some(4),
            client_ts_ms: Some(1_735_000_000_160),
        }),
    });
    let _ = apply_all(d_drop2, &core, &mut audit, &mut flywheel, &mut records);

    // 2. Mismatch #1: ToolCallXmlParseError (turn 1).
    let mut xml_err_out = make_chunk_output(1, 1, P1aLiveState::Listening);
    xml_err_out.event = Some("TOOL_CALL_PARSE_ERROR".into());
    xml_err_out.interface_mismatch = Some(InterfaceMismatchRecord {
        mismatch_kind: InterfaceMismatchKind::ToolCallXmlParseError,
        detail_code: "missing_function_tag".into(),
    });
    let d_step = core.reduce(TurnEvent::Transport {
        now_ms: 160,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    let rcpt1 = d_step
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => {
                Some(cap.consume_into_receipt())
            }
            _ => None,
        })
        .unwrap();
    let d_xml = core.reduce(TurnEvent::SessionDone {
        now_ms: 165,
        outcome: SessionOutcome::ChunkStepped {
            receipt: rcpt1,
            output: xml_err_out,
        },
    });
    let _ = apply_all(d_xml, &core, &mut audit, &mut flywheel, &mut records);

    // 3. Mismatch #2 (UnknownToolName) & #4 (ToolRouterParseError) on turn 2.
    let d_m4 = core.reduce(TurnEvent::TranscriptReady {
        now_ms: 200,
        turn_id: 2,
        turn_epoch: TurnEpoch(0),
        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
        transcript: make_transcript(2, "帮我查一下不存在的工具"),
    });
    let _ = apply_all(d_m4, &core, &mut audit, &mut flywheel, &mut records);
    let mut pre2 = make_chunk_output(2, 2, P1aLiveState::Listening);
    pre2.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre2.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 2,
        chunk_index: 2,
        p_spk: 0.90,
        p_bc: 0.0,
        onset_h_t: vec![1.0, 0.0, 0.0, 0.0],
    });
    let d_s2 = core.reduce(TurnEvent::Transport {
        now_ms: 220,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    let rcpt2 = d_s2
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => {
                Some(cap.consume_into_receipt())
            }
            _ => None,
        })
        .unwrap();
    let d_pre2 = core.reduce(TurnEvent::SessionDone {
        now_ms: 225,
        outcome: SessionOutcome::ChunkStepped {
            receipt: rcpt2,
            output: pre2,
        },
    });
    let effs2 = apply_all(d_pre2, &core, &mut audit, &mut flywheel, &mut records);
    let purpose2 = effs2
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d_ctx2 = core.reduce(TurnEvent::SessionDone {
        now_ms: 230,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: purpose2,
            snapshot: Default::default(),
        },
    });
    let effs_r2 = apply_all(d_ctx2, &core, &mut audit, &mut flywheel, &mut records);
    let (route_id_2, route_ep_2) = effs_r2
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::RouteTurn {
                route_id,
                turn_epoch,
                ..
            }) => Some((route_id, turn_epoch)),
            _ => None,
        })
        .unwrap();
    let d_rd2 = core.reduce(TurnEvent::Exec {
        now_ms: 245,
        event: ExecEvent::RouteDecided {
            route_id: route_id_2,
            turn_epoch: route_ep_2,
            decision: ToolRouteDecision {
                selected_tool: Some("ghost_tool_xyz".into()),
                escalate_foreground: false,
                raw_choice: "ghost_tool_xyz".into(),
                confidence: 0.9,
                probabilities: BTreeMap::new(),
                latency_ms: 12.0,
                fallback_reason: Some("invalid json: unexpected eof".into()),
            },
        },
    });
    let effs_rd2 = apply_all(d_rd2, &core, &mut audit, &mut flywheel, &mut records);
    surrender_all_effects(effs_rd2);

    // 4. Mismatch #3: ToolArgSchemaMismatch on turn 3 (missing required `id` on `delete_note`).
    let mut cfg_no_router = build_config_with_tools(false, true);
    cfg_no_router.ws_epoch = 7;
    let mut core_arg = TurnStateCore::new(cfg_no_router);
    let d_arg_step = core_arg.reduce(TurnEvent::Transport {
        now_ms: 300,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    let arg_rcpt = d_arg_step
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => {
                Some(cap.consume_into_receipt())
            }
            _ => None,
        })
        .unwrap();
    let mut bad_arg_out = make_chunk_output(3, 3, P1aLiveState::Listening);
    bad_arg_out.event = Some("TOOL_CALL_TRIGGERED".into());
    bad_arg_out.tool_trigger = Some(ForegroundToolTrigger {
        call_id: "tc-bad-args".into(),
        turn_epoch: 0,
        turn_id: 3,
        user_text: "删除笔记".into(),
        call: ParsedToolCall {
            raw_xml: "<tool_call><function=delete_note></function></tool_call>".into(),
            name: "delete_note".into(),
            arguments: BTreeMap::new(),
        },
    });
    let d_arg = core_arg.reduce(TurnEvent::SessionDone {
        now_ms: 305,
        outcome: SessionOutcome::ChunkStepped {
            receipt: arg_rcpt,
            output: bad_arg_out,
        },
    });
    for rec in &d_arg.audit_records {
        flywheel.apply(rec, core_arg.media_slab());
        records.push(rec.clone());
    }
    surrender_all_effects(d_arg.effects);

    // 5. Mismatch #5: MagpieSseParseError on turn 4 (EscalationStream ParseError).
    let d_m4_esc = core.reduce(TurnEvent::TranscriptReady {
        now_ms: 400,
        turn_id: 4,
        turn_epoch: TurnEpoch(1),
        source: TranscriptSource::ParallelSidecarAsr { is_final: true },
        transcript: make_transcript(4, "详细推导一下微积分基本定理"),
    });
    let _ = apply_all(d_m4_esc, &core, &mut audit, &mut flywheel, &mut records);
    let mut pre4 = make_chunk_output(4, 4, P1aLiveState::Listening);
    pre4.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre4.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 4,
        chunk_index: 4,
        p_spk: 0.95,
        p_bc: 0.0,
        onset_h_t: vec![0.25, 0.25, 0.25, 0.25],
    });
    let d_s4 = core.reduce(TurnEvent::Transport {
        now_ms: 410,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    let rcpt4 = d_s4
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => {
                Some(cap.consume_into_receipt())
            }
            _ => None,
        })
        .unwrap();
    let d_pre4 = core.reduce(TurnEvent::SessionDone {
        now_ms: 415,
        outcome: SessionOutcome::ChunkStepped {
            receipt: rcpt4,
            output: pre4,
        },
    });
    let effs4 = apply_all(d_pre4, &core, &mut audit, &mut flywheel, &mut records);
    let purpose4 = effs4
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d_ctx4 = core.reduce(TurnEvent::SessionDone {
        now_ms: 420,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: purpose4,
            snapshot: Default::default(),
        },
    });
    let effs_r4 = apply_all(d_ctx4, &core, &mut audit, &mut flywheel, &mut records);
    let (route_id_4, route_ep_4) = effs_r4
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::RouteTurn {
                route_id,
                turn_epoch,
                ..
            }) => Some((route_id, turn_epoch)),
            _ => None,
        })
        .unwrap();
    let d_rd4 = core.reduce(TurnEvent::Exec {
        now_ms: 430,
        event: ExecEvent::RouteDecided {
            route_id: route_id_4,
            turn_epoch: route_ep_4,
            decision: ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: "escalate_foreground".into(),
                confidence: 0.96,
                probabilities: BTreeMap::from([("escalate_foreground".into(), 0.96)]),
                latency_ms: 18.0,
                fallback_reason: None,
            },
        },
    });
    let effs_rd4 = apply_all(d_rd4, &core, &mut audit, &mut flywheel, &mut records);
    let esc_ctx_purpose = effs_rd4
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::FetchConversationContext { purpose, .. }) => {
                Some(purpose)
            }
            _ => None,
        })
        .unwrap();
    let d_esc_start = core.reduce(TurnEvent::SessionDone {
        now_ms: 435,
        outcome: SessionOutcome::ConversationContextFetched {
            purpose: esc_ctx_purpose,
            snapshot: Default::default(),
        },
    });
    let effs_es = apply_all(d_esc_start, &core, &mut audit, &mut flywheel, &mut records);
    let (esc_stamp, esc_job_id) = effs_es
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Exec(ExecCommand::Start {
                cap,
                job_id,
                spec: JobStartSpec::Tier1ForegroundLoop { .. },
            }) => Some((cap.consume_into_receipt().stamp(), job_id)),
            _ => None,
        })
        .unwrap();
    let d_sse_err = core.reduce(TurnEvent::Exec {
        now_ms: 450,
        event: ExecEvent::ForegroundParseError {
            stamp: esc_stamp,
            job_id: esc_job_id,
            detail_code: "sse_chunk_invalid_json".to_string(),
        },
    });
    let _ = apply_all(d_sse_err, &core, &mut audit, &mut flywheel, &mut records);

    // Verify FlywheelJsonlProjection emitted route_features.jsonl lines with h_t from MediaSlab.
    assert!(
        flywheel.route_feature_lines().len() >= 2,
        "expected route_features.jsonl lines with h_t vectors"
    );
    let rf_first: Value = serde_json::from_str(&flywheel.route_feature_lines()[0]).unwrap();
    assert_eq!(rf_first["h_t"], json!([1.0, 0.0, 0.0, 0.0]));

    // Roundtrip events.jsonl -> parse_flywheel_jsonl_to_records -> TimrMetricsProjection + ReplayTurnProjection!
    let jsonl = flywheel.into_jsonl();
    let reparsed = parse_flywheel_jsonl_to_records(&jsonl).expect("roundtrip parse events.jsonl");
    let empty_media = MediaSlab::default();

    let timr = fold_ledger(&reparsed, &empty_media, TimrMetricsProjection::default()).snapshot();
    assert_eq!(timr.uplink_dropped_chunks_total, 5);
    assert_eq!(timr.uplink_dropped_events, 2);
    assert_eq!(timr.uplink_dropped_chunks_by_session.get(&7), Some(&5));
    assert_eq!(timr.interface_mismatch_events, 5);
    assert_eq!(timr.interface_mismatch_turns, 4); // turns 1, 2 (2 mismatches), 3, 4
    assert_eq!(timr.total_turns, 4);
    assert_eq!(
        timr.mismatch_kind_counts
            .get(InterfaceMismatchKind::ToolCallXmlParseError.as_str()),
        Some(&1)
    );
    assert_eq!(
        timr.mismatch_kind_counts
            .get(InterfaceMismatchKind::UnknownToolName.as_str()),
        Some(&1)
    );
    assert_eq!(
        timr.mismatch_kind_counts
            .get(InterfaceMismatchKind::ToolArgSchemaMismatch.as_str()),
        Some(&1)
    );
    assert_eq!(
        timr.mismatch_kind_counts
            .get(InterfaceMismatchKind::ToolRouterParseError.as_str()),
        Some(&1)
    );
    assert_eq!(
        timr.mismatch_kind_counts
            .get(InterfaceMismatchKind::MagpieSseParseError.as_str()),
        Some(&1)
    );

    let replay_turns =
        fold_ledger(&reparsed, &empty_media, ReplayTurnProjection::default()).finish();
    assert!(
        replay_turns
            .iter()
            .any(|t| t.turn_id == 2 && t.user_text == "帮我查一下不存在的工具")
    );
    assert!(
        replay_turns.iter().any(|t| t.turn_id == 4
            && t.recorded_resolved_route.as_deref() == Some("escalate_foreground"))
    );

    audit.assert_all_ok();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "ActionCap")]
fn linear_action_cap_debug_assert_catches_silent_leak() {
    let mut core = TurnStateCore::new(TurnCoreConfig::default());
    let delta = core.reduce(TurnEvent::Transport {
        now_ms: 0,
        ingress: TransportIngress::AudioChunk16k {
            pcm_16k: vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK],
            inbound_queue_empty: true,
        },
    });
    // Intentionally drop delta without consuming or surrendering ActionCap<StepAudio>!
    drop(delta);
}

// ============================================================================
// Wave 2B M4: TurnTranscriberPort + TurnStateCore::reduce Interface Contracts
// ============================================================================

/// Helper dispatching `TurnEffect::PushTranscriberPcm` & `CancelTranscriberEpoch` onto any
/// [`TurnTranscriberPort`] while collecting remaining effects for assertions.
fn dispatch_transcriber_effects(
    effects: Vec<TurnEffect>,
    transcriber: &dyn TurnTranscriberPort,
) -> Vec<TurnEffect> {
    let mut rest = Vec::new();
    for eff in effects {
        match eff {
            TurnEffect::PushTranscriberPcm {
                turn_id,
                turn_epoch,
                pcm_16k,
                is_utterance_end,
            } => {
                transcriber.push_user_pcm(turn_id, turn_epoch, &pcm_16k, is_utterance_end);
            }
            TurnEffect::CancelTranscriberEpoch { turn_epoch } => {
                transcriber.cancel_epoch(turn_epoch);
            }
            other => rest.push(other),
        }
    }
    rest
}

#[test]
fn m4_transcriber_port_parallel_incremental_streaming_short_circuits_gpu_post_turn_asr() {
    let mut cfg = build_config_with_tools(true, true);
    cfg.sidecar_asr_enabled = true;
    cfg.sidecar_asr_timeout_ms = 250;
    let mut core = TurnStateCore::new(cfg);
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let transcriber = ScriptedTestTranscriberAdapter::new();
    transcriber.script_turn(
        1,
        ScriptedTurnBehavior::streaming(["现在", "现在几点"], "现在几点了"),
    );
    let mut rx = transcriber.subscribe();

    // 1. Two 160 ms LISTENING audio chunks stream PCM into TurnTranscriberPort in parallel.
    for (idx, now_ms) in [(0u64, 0u64), (1u64, 160u64)] {
        let d_in = feed_and_audit(
            &mut core,
            TurnEvent::Transport {
                now_ms,
                ingress: TransportIngress::AudioChunk16k {
                    pcm_16k: vec![0.15; AUDIO_IN_SAMPLES_PER_CHUNK],
                    inbound_queue_empty: true,
                },
            },
            &mut audit,
            &mut records,
        );
        let rest = dispatch_transcriber_effects(d_in.effects, &transcriber);
        let step_cap = rest
            .into_iter()
            .find_map(|e| match e {
                TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
                _ => None,
            })
            .expect("expected StepChunk");
        let mut listen_out = make_chunk_output(idx, 0, P1aLiveState::Listening);
        listen_out.is_speech = true;
        let d_step = feed_and_audit(
            &mut core,
            TurnEvent::SessionDone {
                now_ms: now_ms + 12,
                outcome: SessionOutcome::ChunkStepped {
                    receipt: step_cap.consume_into_receipt(),
                    output: listen_out,
                },
            },
            &mut audit,
            &mut records,
        );
        surrender_all_effects(d_step.effects);

        // Drain incremental partial event emitted during LISTENING.
        let part = rx.try_recv().expect("expected streaming partial");
        assert_eq!(
            part.source,
            TranscriptSource::ParallelSidecarAsr { is_final: false }
        );
        let d_part = feed_and_audit(
            &mut core,
            TurnEvent::TranscriptReady {
                now_ms: now_ms + 20,
                turn_id: part.turn_id,
                turn_epoch: part.turn_epoch,
                source: part.source,
                transcript: part.transcript,
            },
            &mut audit,
            &mut records,
        );
        assert!(d_part.effects.is_empty());
        assert_eq!(core.snapshot().cached_m4_transcripts, 0);
    }
    assert_eq!(
        transcriber.pushed_samples_for_turn(1),
        AUDIO_IN_SAMPLES_PER_CHUNK * 2
    );

    // 2. PRE_SPEAK_ROUTE_ONSET arrives -> TurnStateCore finalizes sidecar (is_utterance_end=true)
    //    WITHOUT minting GPU RunPostTurnAsr!
    let d_in2 = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 320,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.0; AUDIO_IN_SAMPLES_PER_CHUNK],
                inbound_queue_empty: true,
            },
        },
        &mut audit,
        &mut records,
    );
    let rest2 = dispatch_transcriber_effects(d_in2.effects, &transcriber);
    let step_cap2 = rest2
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            _ => None,
        })
        .unwrap();

    let mut pre_out = make_chunk_output(2, 1, P1aLiveState::Listening);
    pre_out.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre_out.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 1,
        chunk_index: 2,
        p_spk: 0.94,
        p_bc: 0.02,
        onset_h_t: vec![0.5, 0.5],
    });
    let d_pre = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 332,
            outcome: SessionOutcome::ChunkStepped {
                receipt: step_cap2.consume_into_receipt(),
                output: pre_out,
            },
        },
        &mut audit,
        &mut records,
    );
    let rest_pre = dispatch_transcriber_effects(d_pre.effects, &transcriber);
    assert!(
        !rest_pre
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
        "M4 sidecar enabled must NOT mint GPU RunPostTurnAsr before sidecar deadline"
    );
    assert!(
        transcriber
            .recorded_pushes()
            .iter()
            .any(|p| p.turn_id == 1 && p.is_utterance_end),
        "TurnStateCore must finalize utterance on TurnTranscriberPort"
    );

    // 3. Final transcript arrives from TurnTranscriberPort -> immediately commits external
    //    transcript and starts UnifiedPreSpeak routing with ZERO GPU RunPostTurnAsr!
    let final_ev = rx.try_recv().expect("expected final sidecar transcript");
    assert_eq!(
        final_ev.source,
        TranscriptSource::ParallelSidecarAsr { is_final: true }
    );
    assert_eq!(final_ev.transcript.text, "现在几点了");
    let d_final = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 340,
            turn_id: final_ev.turn_id,
            turn_epoch: final_ev.turn_epoch,
            source: final_ev.source,
            transcript: final_ev.transcript,
        },
        &mut audit,
        &mut records,
    );
    assert!(
        d_final.effects.iter().any(|e| matches!(
            e,
            TurnEffect::Session(SessionAction::CommitExternalTranscript { turn_id: 1, text })
                if text == "现在几点了"
        )),
        "must commit sidecar transcript to session to clear fallback slot"
    );
    assert!(
        d_final.effects.iter().any(|e| matches!(
            e,
            TurnEffect::Session(SessionAction::FetchConversationContext { .. })
        )),
        "must immediately advance to UnifiedPreSpeak routing"
    );
    assert!(
        !d_final
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
        "GPU RunPostTurnAsr must be completely short-circuited"
    );
    surrender_all_effects(d_final.effects);
    audit.assert_all_ok();
}

#[test]
fn m4_transcriber_port_epoch_cancellation_isolates_barge_in_and_late_events() {
    let mut cfg = build_config_with_tools(true, true);
    cfg.sidecar_asr_enabled = true;
    let mut core = TurnStateCore::new(cfg);
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    let transcriber = ScriptedTestTranscriberAdapter::new();
    transcriber.script_turn(1, ScriptedTurnBehavior::final_only("被打断的旧问题"));
    transcriber.script_turn(2, ScriptedTurnBehavior::final_only("打断后的新问题"));
    let mut rx = transcriber.subscribe();

    // User speaks in epoch 0 -> assistant starts speaking (epoch 1) -> hard barge-in (epoch 2).
    let mut onset1 = make_chunk_output(1, 1, P1aLiveState::Speaking);
    onset1.event = Some("SPEAK_ONSET".into());
    onset1.response_source = Some("front_2b".into());
    let d_onset1 = step_audio_sync(&mut core, 160, onset1, &mut audit, &mut records);
    let rest1 = dispatch_transcriber_effects(d_onset1.effects, &transcriber);
    surrender_all_effects(rest1);
    let stale_ev = rx.try_recv().expect("turn 1 final emitted at epoch 1");
    assert_eq!(stale_ev.turn_epoch, TurnEpoch(1));

    // Hard barge-in occurs BEFORE turn 1 transcript is delivered to core -> cancels epoch 1!
    let mut barge = make_chunk_output(2, 1, P1aLiveState::BargeIn);
    barge.event = Some("YIELD_BARGE_IN".into());
    barge.flush_playback = true;
    barge.barge_in_interrupted_source = Some("model");
    let d_barge = step_audio_sync(&mut core, 320, barge, &mut audit, &mut records);
    let rest_barge = dispatch_transcriber_effects(d_barge.effects, &transcriber);
    surrender_all_effects(rest_barge);
    assert_eq!(transcriber.recorded_cancellations(), vec![TurnEpoch(1)]);

    // Late arrival of stale epoch 1 transcript MUST be dropped by TurnStateCore's epoch fence!
    let d_late = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 340,
            turn_id: stale_ev.turn_id,
            turn_epoch: stale_ev.turn_epoch,
            source: stale_ev.source,
            transcript: stale_ev.transcript,
        },
        &mut audit,
        &mut records,
    );
    assert!(d_late.effects.is_empty());
    assert!(d_late.egress.is_empty());
    assert_eq!(core.snapshot().cached_m4_transcripts, 0);

    // Also test Reset epoch isolation: even a late forced injection from epoch 2 is rejected!
    let d_reset = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 400,
            ingress: TransportIngress::Control(P1aClientControl::Reset {
                seed: None,
                audio_temperature: None,
            }),
        },
        &mut audit,
        &mut records,
    );
    let rest_reset = dispatch_transcriber_effects(d_reset.effects, &transcriber);
    surrender_all_effects(rest_reset);
    assert_eq!(
        transcriber.recorded_cancellations(),
        vec![TurnEpoch(1), TurnEpoch(2)]
    );

    transcriber.inject_event(
        TranscriptReadyEvent {
            turn_id: 2,
            turn_epoch: TurnEpoch(2),
            source: TranscriptSource::ParallelSidecarAsr { is_final: true },
            transcript: make_transcript(2, "重置前的陈旧转写"),
        },
        true,
    );
    let forced_stale = rx.try_recv().expect("bypassed late race event");
    let d_after_reset = feed_and_audit(
        &mut core,
        TurnEvent::TranscriptReady {
            now_ms: 420,
            turn_id: forced_stale.turn_id,
            turn_epoch: forced_stale.turn_epoch,
            source: forced_stale.source,
            transcript: forced_stale.transcript,
        },
        &mut audit,
        &mut records,
    );
    assert!(d_after_reset.effects.is_empty());
    assert_eq!(core.snapshot().cached_m4_transcripts, 0);
    audit.assert_all_ok();
}

#[test]
fn m4_transcriber_port_fail_open_timeout_falls_back_to_gpu_post_turn_asr() {
    let mut cfg = build_config_with_tools(true, true);
    cfg.sidecar_asr_enabled = true;
    cfg.sidecar_asr_timeout_ms = 200;
    let mut core = TurnStateCore::new(cfg);
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // Script sidecar to stall on utterance end (simulating slow/hung CPU sidecar).
    let transcriber = ScriptedTestTranscriberAdapter::new();
    transcriber.script_turn(1, ScriptedTurnBehavior::stall_final());
    let mut rx = transcriber.subscribe();

    let mut pre = make_chunk_output(1, 1, P1aLiveState::Listening);
    pre.event = Some("PRE_SPEAK_ROUTE_ONSET".into());
    pre.pre_speak_trigger = Some(PreSpeakRouteTrigger {
        turn_epoch: 0,
        turn_id: 1,
        chunk_index: 1,
        p_spk: 0.93,
        p_bc: 0.01,
        onset_h_t: vec![0.2, 0.8],
    });
    let d_pre = step_audio_sync(&mut core, 1_000, pre, &mut audit, &mut records);
    let rest_pre = dispatch_transcriber_effects(d_pre.effects, &transcriber);
    assert!(
        !rest_pre
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
        "must wait bounded sidecar_asr_timeout_ms before falling back"
    );
    assert!(rx.try_recv().is_err(), "stalled sidecar emitted nothing");
    assert_eq!(core.snapshot().next_deadline_ms, Some(1_205));

    // Before timeout (1_150 ms): still waiting, no GPU fallback yet.
    let d_early = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 1_150,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    assert!(d_early.effects.is_empty());

    // At timeout (1_205 ms): FAIL-OPEN automatically mints GPU SessionAction::RunPostTurnAsr!
    let d_timeout = feed_and_audit(
        &mut core,
        TurnEvent::Tick {
            now_ms: 1_205,
            inbound_queue_empty: true,
        },
        &mut audit,
        &mut records,
    );
    let asr_cap = d_timeout
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::RunPostTurnAsr { cap }) => Some(cap),
            _ => None,
        })
        .expect("fail-open timeout must mint GPU RunPostTurnAsr fallback");

    // Completing GPU fallback resolves UnifiedPreSpeak cleanly.
    let d_gpu = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 1_280,
            outcome: SessionOutcome::PostTurnAsrDone {
                receipt: asr_cap.consume_into_receipt(),
                transcript: Some(make_transcript(1, "兜底转写成功")),
            },
        },
        &mut audit,
        &mut records,
    );
    assert!(
        d_gpu.effects.iter().any(|e| matches!(
            e,
            TurnEffect::Session(SessionAction::FetchConversationContext { .. })
        )),
        "GPU fallback must resume UnifiedPreSpeak routing cleanly"
    );
    surrender_all_effects(d_gpu.effects);
    audit.assert_all_ok();
}

#[tokio::test]
async fn m4_transcriber_port_async_contract_short_circuits_idle_model_turn_asr_and_legacy_fallback_runs_gpu_asr()
 {
    // Part A: Parallel sidecar short-circuits idle ModelTurn post_turn_asr asynchronously.
    let cfg_sidecar = TurnCoreConfig {
        sidecar_asr_enabled: true,
        ..TurnCoreConfig::default()
    };
    let mut core_m4 = TurnStateCore::new(cfg_sidecar);
    let mut audit_m4 = InvariantAuditProjection::default();
    let mut records_m4 = Vec::new();

    let scripted = Arc::new(ScriptedTestTranscriberAdapter::new());
    scripted.script_turn(1, ScriptedTurnBehavior::final_only("旁路直出空闲轮转写"));
    let mut rx_m4 = scripted.subscribe();

    let mut eos = make_chunk_output(4, 1, P1aLiveState::Speaking);
    eos.event = Some("UTTERANCE_EOS".into());
    eos.response_source = Some("front_2b".into());
    let d_eos = step_audio_sync(&mut core_m4, 640, eos, &mut audit_m4, &mut records_m4);
    let rest = dispatch_transcriber_effects(d_eos.effects, scripted.as_ref());
    surrender_all_effects(rest);

    let ev = rx_m4.recv().await.expect("async recv final transcript");
    let d_tr = feed_and_audit(
        &mut core_m4,
        TurnEvent::TranscriptReady {
            now_ms: 660,
            turn_id: ev.turn_id,
            turn_epoch: ev.turn_epoch,
            source: ev.source,
            transcript: ev.transcript,
        },
        &mut audit_m4,
        &mut records_m4,
    );
    assert!(d_tr.effects.iter().any(|e| matches!(
        e,
        TurnEffect::Session(SessionAction::CommitExternalTranscript { turn_id: 1, text })
            if text == "旁路直出空闲轮转写"
    )));
    surrender_all_effects(d_tr.effects);

    // 2 silent listening chunks + idle timer tick -> ZERO GPU RunPostTurnAsr minted!
    for (idx, now_ms) in [(5u64, 800u64), (6u64, 960u64)] {
        let d_sil = step_audio_sync(
            &mut core_m4,
            now_ms,
            make_chunk_output(idx, 1, P1aLiveState::Listening),
            &mut audit_m4,
            &mut records_m4,
        );
        assert!(
            !d_sil
                .effects
                .iter()
                .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
            "M4 committed idle transcript must skip GPU RunPostTurnAsr"
        );
        surrender_all_effects(d_sil.effects);
    }
    let d_tick = feed_and_audit(
        &mut core_m4,
        TurnEvent::Tick {
            now_ms: 2_000,
            inbound_queue_empty: true,
        },
        &mut audit_m4,
        &mut records_m4,
    );
    assert!(d_tick.effects.is_empty());
    audit_m4.assert_all_ok();

    // Part B: LegacyFrontModelAsrAdapter (default sidecar_asr_enabled=false) mints GPU RunPostTurnAsr
    // purely from TurnStateCore's absorbed IdleAsrSchedule (zero leaked chunk flags).
    let legacy = LegacyFrontModelAsrAdapter::new();
    let _legacy_rx = legacy.subscribe();
    let mut core_legacy = TurnStateCore::new(TurnCoreConfig::default());
    let mut audit_leg = InvariantAuditProjection::default();
    let mut records_leg = Vec::new();

    let mut eos_leg = make_chunk_output(4, 1, P1aLiveState::Speaking);
    eos_leg.event = Some("UTTERANCE_EOS".into());
    eos_leg.response_source = Some("front_2b".into());
    let d_e = step_audio_sync(
        &mut core_legacy,
        640,
        eos_leg,
        &mut audit_leg,
        &mut records_leg,
    );
    assert!(d_e.effects.is_empty());
    let d_s1 = step_audio_sync(
        &mut core_legacy,
        800,
        make_chunk_output(5, 1, P1aLiveState::Listening),
        &mut audit_leg,
        &mut records_leg,
    );
    assert!(
        d_s1.effects.is_empty(),
        "1 silent chunk (160ms) not ready yet"
    );
    let d_s2 = step_audio_sync(
        &mut core_legacy,
        960,
        make_chunk_output(6, 1, P1aLiveState::Listening),
        &mut audit_leg,
        &mut records_leg,
    );
    assert!(
        d_s2.effects
            .iter()
            .any(|e| matches!(e, TurnEffect::Session(SessionAction::RunPostTurnAsr { .. }))),
        "Legacy fallback must mint GPU RunPostTurnAsr after 2 silent listening chunks"
    );
    surrender_all_effects(d_s2.effects);
    audit_leg.assert_all_ok();
}

#[test]
fn uplink_pcm_forwarded_during_backchannel_and_suppressed_during_speaking() {
    let cfg = TurnCoreConfig {
        sidecar_asr_enabled: true,
        ..TurnCoreConfig::default()
    };
    let mut core = TurnStateCore::new(cfg);
    let mut audit = InvariantAuditProjection::default();
    let mut records = Vec::new();

    // 1. In Listening state: uplink PCM is forwarded to sidecar ASR.
    let d_listen = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 160,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.1_f32; 2560],
                inbound_queue_empty: true,
            },
        },
        &mut audit,
        &mut records,
    );
    assert!(
        d_listen
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::PushTranscriberPcm { .. })),
        "Listening state must forward uplink PCM to ASR sidecar"
    );
    let cap1 = d_listen
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            other => {
                surrender_all_effects(vec![other]);
                None
            }
        })
        .expect("StepChunk cap 1");

    // Transition live_state to Backchannel (brief mid-utterance "嗯").
    let mut bc_out = make_chunk_output(1, 1, P1aLiveState::Backchannel);
    bc_out.event = Some("BACKCHANNEL".into());
    let d_bc_step = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 180,
            outcome: SessionOutcome::ChunkStepped {
                receipt: cap1.consume_into_receipt(),
                output: bc_out,
            },
        },
        &mut audit,
        &mut records,
    );
    surrender_all_effects(d_bc_step.effects);

    // 2. During Backchannel state: uplink PCM MUST still be forwarded so user command words are not dropped!
    let d_bc_pcm = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 320,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.2_f32; 2560],
                inbound_queue_empty: true,
            },
        },
        &mut audit,
        &mut records,
    );
    assert!(
        d_bc_pcm
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::PushTranscriberPcm { .. })),
        "Backchannel state must keep forwarding user PCM to ASR sidecar"
    );
    let cap2 = d_bc_pcm
        .effects
        .into_iter()
        .find_map(|e| match e {
            TurnEffect::Session(SessionAction::StepChunk { cap, .. }) => Some(cap),
            other => {
                surrender_all_effects(vec![other]);
                None
            }
        })
        .expect("StepChunk cap 2");

    // Transition live_state to Speaking.
    let mut spk_out = make_chunk_output(2, 1, P1aLiveState::Speaking);
    spk_out.event = Some("SPEAK_ONSET".into());
    let d_spk_step = feed_and_audit(
        &mut core,
        TurnEvent::SessionDone {
            now_ms: 340,
            outcome: SessionOutcome::ChunkStepped {
                receipt: cap2.consume_into_receipt(),
                output: spk_out,
            },
        },
        &mut audit,
        &mut records,
    );
    surrender_all_effects(d_spk_step.effects);

    // 3. During Speaking state: uplink PCM MUST remain suppressed from sidecar ASR.
    let d_spk_pcm = feed_and_audit(
        &mut core,
        TurnEvent::Transport {
            now_ms: 480,
            ingress: TransportIngress::AudioChunk16k {
                pcm_16k: vec![0.3_f32; 2560],
                inbound_queue_empty: true,
            },
        },
        &mut audit,
        &mut records,
    );
    assert!(
        !d_spk_pcm
            .effects
            .iter()
            .any(|e| matches!(e, TurnEffect::PushTranscriberPcm { .. })),
        "Speaking state must suppress sidecar ASR PCM forwarding"
    );
    surrender_all_effects(d_spk_pcm.effects);
    audit.assert_all_ok();
}
