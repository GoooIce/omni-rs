//! Crate-private deep module consolidating per-connection full-duplex turn orchestration and
//! holding the single `turn_epoch` sovereignty for `serve-p1a` (ADR-0021, ADR-0022, ADR-0023).
//!
//! Behind a narrow event-driven interface (`handle_audio_chunk`, `handle_control`,
//! `on_idle_asr_timeout`, `on_announcement_idle_timeout`, `on_proactive_speaking_tick`,
//! `shutdown`), [`TurnOrchestrator`] owns:
//! - The sole mutable `turn_epoch` (`AtomicU64`) for the WebSocket connection;
//! - Unified pre-speak (`UnifiedPreSpeak`) and post-trigger (`PostArbitrate` / `TwoStage` /
//!   legacy intent guard) `Tool router` decision & fallback pipeline reading shared
//!   `recent_conversation_context` (including optional `Session summary`);
//! - `Foreground tool call` execution (`250 ms` silent grace, pre-cached filler, `turn_epoch`
//!   fencing, G1 cancelled `<tool_response>` pairing);
//! - `Side-effect gate` confirmation flow & single-shot timeout expiration;
//! - Foreground `Model escalation` SSE streaming (`250 ms` thinking filler, `6 s` first-clause /
//!   `30 s` total fail-open fallback, cooperative `AtomicBool` barge-in cancellation);
//! - `Backend delegation` dispatch/cancellation (explicitly isolated from ordinary voice
//!   barge-in) and proactive `Pending announcement` idle playback;
//! - Preemptible `>= 320 ms` idle `post_turn_asr` & asynchronous rolling `Session summary`.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use serde_json::json;
use tokio::sync::{Notify, mpsc as tokio_mpsc};

use crate::{
    background_tasks::{
        CANCEL_BACKGROUND_TASK_TOOL_NAME, DELEGATE_BACKGROUND_TOOL_NAME, MAX_BACKEND_HISTORY_TURNS,
    },
    eval_io::round3,
    execution_harness::ExecutionHarness,
    live_session::{
        ConversationContextSnapshot, LiveP1aChunkOutput, LiveUserTranscript, P1aLiveState,
        PreSpeakRouteTrigger,
    },
    model_escalation::{
        ConversationContext, EscalationRequest, EscalationStreamEvent,
        MAX_ESCALATION_HISTORY_TURNS, UserUtteranceSignals,
        classify_conversation_context_with_harness,
    },
    p1a_event_log::{EventLogger, FlywheelAudioRecorder, InterfaceMismatchKind},
    p1a_protocol::{
        AsyncTaskStatus, P1aClientControl, P1aServerMessage, ToolExecMode, ToolSideEffect,
    },
    p1a_server::{P1aServerPush, P1aSessionPort, P1aToolRuntimeHandle},
    protocol::{AUDIO_IN_SAMPLES_PER_CHUNK, CHUNK_MS},
    tool_router::{
        REQUEST_TOOL_TRIGGER_NAME, ToolCatalogEntry, ToolRouteDecision, ToolRouteRequest,
        ToolRoutingMode, UnifiedRouteTarget, classify_tool_router_interface_mismatch,
        format_lfm3_tool_call_xml, format_recent_history_snippets_with_harness,
        is_empty_or_punctuation_only, l2_norm_f32, tool_spec_requires_arguments,
    },
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, ConfirmResolution, FillerKind, ForegroundToolTrigger,
        GateDecision, ParsedToolCall, SideEffectGate, ToolExecutor,
        builtin_tool_matches_user_intent, trim_tool_response, validate_tool_call_arguments,
    },
};

const IDLE_ASR_WALL_CLOCK_MS: u64 = 320;
/// Maximum 24 kHz assistant samples buffered per turn for optional flywheel WAV capture (60 s).
const MAX_FLYWHEEL_ASST_TURN_SAMPLES: usize = 24_000 * 60;

/// Next wait deadlines exposed to the WebSocket `tokio::select!` forwarder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TurnTimerState {
    pub(crate) idle_asr_wait: Option<Duration>,
    pub(crate) announcement_wait: Option<Duration>,
    pub(crate) has_pending_announcement: bool,
    pub(crate) proactive_speaking_active: bool,
}

struct TurnClockState {
    idle_since: Option<Instant>,
    pending_idle_asr_since: Option<Instant>,
    proactive_speaking_active: bool,
    user_speech_chunks: u64,
    user_speech_rms_db_sum: f64,
    last_turn_barged_in: bool,
    last_turn_id: u64,
    asst_turn_pcm_24k: Vec<f32>,
}

struct ActiveForegroundTool {
    call_id: String,
    tool_name: String,
    side_effect: ToolSideEffect,
    turn_epoch: u64,
    user_text: String,
    raw_xml: String,
    started_at: Instant,
    abort_handle: tokio::task::AbortHandle,
}

struct ActiveForegroundEscalation {
    turn_epoch: u64,
    cancel_flag: Arc<AtomicBool>,
    abort_handle: tokio::task::AbortHandle,
}

enum RoutedTurnAction {
    ResumeListening,
    EscalateForeground {
        turn_id: u64,
        turn_epoch: u64,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
    },
    ExecuteTool {
        trigger: ForegroundToolTrigger,
    },
    FallbackDirectSpeak {
        turn_epoch: u64,
        user_text: String,
        trigger_label: &'static str,
    },
}

/// Per-connection turn orchestrator and sole `turn_epoch` sovereign for `serve-p1a`.
pub(crate) struct TurnOrchestrator {
    ws_epoch: u64,
    active_ws_epoch: Arc<AtomicU64>,
    tools_enabled: bool,
    current_turn_epoch: AtomicU64,
    uplink_dropped_chunks_total: AtomicU64,
    active_tool: Mutex<Option<ActiveForegroundTool>>,
    active_escalation: Mutex<Option<ActiveForegroundEscalation>>,
    side_effect_gate: Mutex<SideEffectGate>,
    clock: Mutex<TurnClockState>,
    session: Arc<dyn P1aSessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
    event_logger: Arc<EventLogger>,
    route_feature_dumper: Arc<EventLogger>,
    flywheel_audio: Arc<FlywheelAudioRecorder>,
    harness: Arc<ExecutionHarness>,
    push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
}

impl TurnOrchestrator {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ws_epoch: u64,
        active_ws_epoch: Arc<AtomicU64>,
        tools_enabled: bool,
        session: Arc<dyn P1aSessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) -> Arc<Self> {
        Self::new_with_harness(
            ws_epoch,
            active_ws_epoch,
            tools_enabled,
            session,
            tool_runtime,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            ExecutionHarness::shared_default(),
            push_tx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_harness(
        ws_epoch: u64,
        active_ws_epoch: Arc<AtomicU64>,
        tools_enabled: bool,
        session: Arc<dyn P1aSessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        harness: Arc<ExecutionHarness>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) -> Arc<Self> {
        let confirmation_timeout = tool_runtime.confirmation_timeout;
        Arc::new(Self {
            ws_epoch,
            active_ws_epoch,
            tools_enabled,
            current_turn_epoch: AtomicU64::new(0),
            uplink_dropped_chunks_total: AtomicU64::new(0),
            active_tool: Mutex::new(None),
            active_escalation: Mutex::new(None),
            side_effect_gate: Mutex::new(SideEffectGate::new(confirmation_timeout)),
            clock: Mutex::new(TurnClockState {
                idle_since: Some(Instant::now()),
                pending_idle_asr_since: None,
                proactive_speaking_active: false,
                user_speech_chunks: 0,
                user_speech_rms_db_sum: 0.0,
                last_turn_barged_in: false,
                last_turn_id: 0,
                asst_turn_pcm_24k: Vec::new(),
            }),
            session,
            tool_runtime,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            harness,
            push_tx,
        })
    }

    #[cfg(test)]
    pub(crate) fn harness(&self) -> &Arc<ExecutionHarness> {
        &self.harness
    }

    /// Returns the connection's current authoritative `turn_epoch`.
    #[cfg(test)]
    pub(crate) fn current_turn_epoch(&self) -> u64 {
        self.current_turn_epoch.load(Ordering::Acquire)
    }

    /// Returns the notification handle triggered when a `Backend delegation` enqueues a
    /// `Pending announcement`.
    pub(crate) fn announcement_notify(&self) -> Arc<Notify> {
        self.tool_runtime
            .background_hub
            .announcements()
            .notify_handle()
    }

    /// Computes active timer waits for the connection's `tokio::select!` loop.
    pub(crate) fn timer_state(&self) -> TurnTimerState {
        let has_pending_announcement = self.tools_enabled
            && self
                .tool_runtime
                .background_hub
                .pending_announcement_count()
                > 0;
        let announce_idle_dur = Duration::from_millis(self.tool_runtime.announcement_idle_ms);
        let idle_asr_dur = Duration::from_millis(IDLE_ASR_WALL_CLOCK_MS);

        let (idle_since, pending_idle_asr_since, proactive_speaking_active) = self
            .clock
            .lock()
            .map(|c| {
                (
                    c.idle_since,
                    c.pending_idle_asr_since,
                    c.proactive_speaking_active,
                )
            })
            .unwrap_or((None, None, false));

        let announcement_wait = if has_pending_announcement && !proactive_speaking_active {
            idle_since.map(|since| announce_idle_dur.saturating_sub(since.elapsed()))
        } else {
            None
        };
        let idle_asr_wait = if !proactive_speaking_active {
            pending_idle_asr_since.map(|since| idle_asr_dur.saturating_sub(since.elapsed()))
        } else {
            None
        };

        TurnTimerState {
            idle_asr_wait,
            announcement_wait,
            has_pending_announcement,
            proactive_speaking_active,
        }
    }

    /// Handles a client JSON control message (`Ping`, `Reset`, `Config`, `CancelTask`,
    /// `ConfirmTool`) and returns ordered downlink frames to transmit.
    pub(crate) async fn handle_control(
        self: &Arc<Self>,
        ctrl: P1aClientControl,
    ) -> Vec<P1aServerPush> {
        match ctrl {
            P1aClientControl::Ping { ts } => {
                vec![P1aServerPush::Message(P1aServerMessage::pong(ts))]
            }
            P1aClientControl::Reset {
                seed,
                audio_temperature,
            } => {
                self.cancel_all_foreground_silent(false);
                let next_ep = if self.current_turn_epoch.load(Ordering::Acquire) > 0 {
                    self.current_turn_epoch.fetch_add(1, Ordering::AcqRel) + 1
                } else {
                    0
                };
                self.tool_runtime.background_hub.cancel_all();
                self.tool_runtime
                    .summary_coordinator
                    .reset_epoch(self.ws_epoch, u64::MAX);
                self.uplink_dropped_chunks_total.store(0, Ordering::Release);
                self.event_logger.log(
                    self.ws_epoch,
                    "session_reset",
                    json!({ "turn_epoch": next_ep }),
                );
                if let Ok(mut c) = self.clock.lock() {
                    c.idle_since = Some(Instant::now());
                    c.pending_idle_asr_since = None;
                    c.proactive_speaking_active = false;
                    c.user_speech_chunks = 0;
                    c.user_speech_rms_db_sum = 0.0;
                    c.last_turn_barged_in = false;
                    c.last_turn_id = 0;
                    c.asst_turn_pcm_24k.clear();
                }
                match self.session.reset(seed, audio_temperature).await {
                    Ok(temp) => vec![P1aServerPush::Message(P1aServerMessage::reset_ok(temp))],
                    Err(err) => vec![P1aServerPush::Message(P1aServerMessage::error(
                        err.to_string(),
                    ))],
                }
            }
            P1aClientControl::Config { audio_temperature } => {
                let Some(temp) = audio_temperature else {
                    return Vec::new();
                };
                match self.session.set_audio_temperature(temp).await {
                    Ok(applied) => {
                        self.event_logger.log_config_updated(self.ws_epoch, applied);
                        vec![P1aServerPush::Message(P1aServerMessage::config_ok(applied))]
                    }
                    Err(err) => vec![P1aServerPush::Message(P1aServerMessage::error(
                        err.to_string(),
                    ))],
                }
            }
            P1aClientControl::CancelTask { task_id } => {
                self.event_logger
                    .log(self.ws_epoch, "cancel_task", json!({ "task_id": task_id }));
                if let Some(cancelled_ev) = self
                    .tool_runtime
                    .background_hub
                    .cancel_task(Some(&task_id), None)
                {
                    return vec![P1aServerPush::Message(cancelled_ev)];
                }
                vec![P1aServerPush::Message(default_cancel_task_ack(task_id))]
            }
            P1aClientControl::ConfirmTool { call_id, approved } => {
                self.event_logger.log(
                    self.ws_epoch,
                    "confirm_tool",
                    json!({ "call_id": call_id, "approved": approved }),
                );
                match self.handle_confirm_tool(&call_id, approved).await {
                    Some(msg) => vec![P1aServerPush::Message(msg)],
                    None => Vec::new(),
                }
            }
            P1aClientControl::ClientTelemetry {
                dropped_chunks,
                in_flight_chunks,
                client_ts_ms,
            } => {
                if dropped_chunks > 0 {
                    let total = self
                        .uplink_dropped_chunks_total
                        .fetch_add(dropped_chunks, Ordering::AcqRel)
                        .saturating_add(dropped_chunks);
                    let turn_epoch = self.current_turn_epoch.load(Ordering::Acquire);
                    let turn_id = self.clock.lock().map(|c| c.last_turn_id).unwrap_or(0);
                    self.event_logger.log_uplink_dropped_chunks(
                        self.ws_epoch,
                        turn_id,
                        turn_epoch,
                        dropped_chunks,
                        total,
                        in_flight_chunks,
                        client_ts_ms,
                    );
                }
                Vec::new()
            }
        }
    }

    /// Processes one 160 ms 16 kHz mono PCM chunk end-to-end and returns ordered downlink frames.
    pub(crate) async fn handle_audio_chunk(
        self: &Arc<Self>,
        pcm_16k: Vec<f32>,
        inbound_queue_empty: bool,
    ) -> Vec<P1aServerPush> {
        let out = match self.session.step_chunk(pcm_16k).await {
            Ok(out) => out,
            Err(err) => {
                return vec![P1aServerPush::Message(P1aServerMessage::error(
                    err.to_string(),
                ))];
            }
        };

        self.update_idle_clock_after_step(&out);
        self.observe_user_turn_acoustics(&out);
        self.record_and_log_chunk(&out);
        if out.kv_compacted {
            self.maybe_spawn_session_summary().await;
        }

        let mut outgoing = Vec::new();
        push_chunk_output(&mut outgoing, &out);
        for skipped_tr in &out.skipped_user_transcripts {
            self.record_user_transcript_into(&mut outgoing, skipped_tr)
                .await;
        }

        // Branch 1: UnifiedPreSpeak pre-speak interception.
        if let Some(pre) = out.pre_speak_trigger {
            self.clear_pending_idle_asr();
            self.handle_pre_speak_trigger(pre, out.rms_db, &mut outgoing)
                .await;
            return outgoing;
        }

        // Branch 2: Immediate / idle ASR handling + PostArbitrate / TwoStage / barge-in handling.
        let mut post_turn_asr_text: Option<String> = None;
        let mut routing_filler_sent = false;
        let tool_grace_start = out.tool_trigger.as_ref().map(|_| Instant::now());

        if out.needs_post_turn_asr && out.tool_trigger.is_some() {
            self.clear_pending_idle_asr();
            let grace_ms = self.tool_runtime.filler_grace_ms;
            let asr_fut = self.session.run_post_turn_asr();
            tokio::pin!(asr_fut);
            let filler_timer = tokio::time::sleep(Duration::from_millis(grace_ms));
            tokio::pin!(filler_timer);
            let asr_res = loop {
                tokio::select! {
                    biased;
                    res = &mut asr_fut => break res,
                    _ = &mut filler_timer, if !routing_filler_sent => {
                        routing_filler_sent = true;
                        if let Some(mut selected) =
                            self.tool_runtime.filler_cache.next_clip_with_meta(FillerKind::Tool)
                        {
                            let first = selected.chunks_i16.remove(0);
                            let turn_ep = out.tool_trigger.as_ref().map(|t| t.turn_epoch).unwrap_or(0);
                            let turn_id = out.tool_trigger.as_ref().map(|t| t.turn_id).unwrap_or(out.turn_id);
                            let _ = self.push_tx.send(P1aServerPush::AudioPcm24kI16(first.clone()));
                            self.session.register_external_filler_playback(
                                turn_ep,
                                first,
                                selected.chunks_i16,
                            );
                            self.event_logger.log_filler_emit(
                                self.ws_epoch,
                                turn_id,
                                turn_ep,
                                "tool",
                                selected.phrase_index,
                                &selected.phrase_text,
                                "tool",
                            );
                        }
                    }
                }
            };
            if let Ok(Some(tr)) = asr_res {
                post_turn_asr_text = Some(tr.text.clone());
                self.record_user_transcript_into(&mut outgoing, &tr).await;
            }
        } else if out.ready_for_idle_asr && inbound_queue_empty {
            self.clear_pending_idle_asr();
            if let Ok(Some(tr)) = self.session.run_post_turn_asr().await {
                post_turn_asr_text = Some(tr.text.clone());
                self.record_user_transcript_into(&mut outgoing, &tr).await;
            }
        } else if out.has_pending_idle_asr
            || (out.needs_post_turn_asr && out.tool_trigger.is_none())
        {
            let can_arm_idle_asr = (out.needs_post_turn_asr && out.tool_trigger.is_none())
                || (out.state == P1aLiveState::Listening && !out.is_speech)
                || matches!(
                    out.event.as_deref(),
                    Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                );
            if let Ok(mut c) = self.clock.lock() {
                if can_arm_idle_asr {
                    if c.pending_idle_asr_since.is_none() {
                        c.pending_idle_asr_since = Some(Instant::now());
                    }
                } else {
                    c.pending_idle_asr_since = None;
                }
            }
        } else {
            self.clear_pending_idle_asr();
        }

        if let Some(ref cancel) = out.cancelled_external_speak {
            self.event_logger.log(
                self.ws_epoch,
                "external_speak_cancelled",
                json!({
                    "turn_epoch": cancel.turn_epoch,
                    "source": cancel.source,
                    "spoken_prefix": cancel.spoken_prefix,
                    "reason": "user_barge_in",
                }),
            );
        }

        let session_already_bumped_epoch = out.flush_playback
            || out.state == P1aLiveState::BargeIn
            || matches!(out.event.as_deref(), Some("YIELD_BARGE_IN" | "SPEAK_ONSET"));
        let is_barge_in_or_onset =
            out.cancelled_external_speak.is_some() || session_already_bumped_epoch;

        if self.tools_enabled
            && let Some(mut trigger) = out.tool_trigger
        {
            if trigger.user_text.trim().is_empty()
                && let Some(ref text) = post_turn_asr_text
            {
                trigger.user_text = text.clone();
            }
            self.handle_post_tool_trigger(
                trigger,
                tool_grace_start,
                routing_filler_sent,
                &mut outgoing,
            )
            .await;
        } else if is_barge_in_or_onset {
            // Single authoritative epoch transition invalidating BOTH in-flight Model escalation
            // AND in-flight Foreground tool call + stale SideEffectGate confirmations at once.
            // Never touches BackgroundTaskHub (ordinary voice barge-in must not kill delegations).
            let min_prior_epoch = out.cancelled_external_speak.as_ref().map(|c| c.turn_epoch);
            self.advance_epoch_and_cancel_barge_in(session_already_bumped_epoch, min_prior_epoch)
                .await;
        }

        outgoing
    }

    /// Handles the preemptible `>= 320 ms` wall-clock idle ASR timer firing.
    pub(crate) async fn on_idle_asr_timeout(
        self: &Arc<Self>,
        inbound_queue_empty: bool,
    ) -> Vec<P1aServerPush> {
        self.clear_pending_idle_asr();
        let mut outgoing = Vec::new();
        if inbound_queue_empty && let Ok(Some(tr)) = self.session.run_post_turn_asr().await {
            self.record_user_transcript_into(&mut outgoing, &tr).await;
        }
        outgoing
    }

    /// Handles the proactive `Pending announcement` idle timer firing (`>= 1.0 s` idle).
    pub(crate) async fn on_announcement_idle_timeout(self: &Arc<Self>) -> Vec<P1aServerPush> {
        let elapsed_ms = self
            .clock
            .lock()
            .ok()
            .and_then(|c| c.idle_since)
            .map(|since| since.elapsed().as_millis() as u64)
            .unwrap_or(0)
            .max(self.tool_runtime.announcement_idle_ms);

        let mut outgoing = Vec::new();
        match self.session.poll_pending_announcement(elapsed_ms).await {
            Ok(Some(out)) => {
                self.record_and_log_chunk(&out);
                self.event_logger.log(
                    self.ws_epoch,
                    "background_announcement_speak",
                    json!({
                        "chunk_index": out.chunk_index,
                        "turn_id": out.turn_id,
                        "turn_epoch": out.turn_epoch,
                        "event": out.event,
                        "text_delta": out.text_delta,
                    }),
                );
                push_chunk_output(&mut outgoing, &out);
                let still_speaking = out.state == P1aLiveState::Speaking
                    && !matches!(
                        out.event.as_deref(),
                        Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                    );
                if let Ok(mut c) = self.clock.lock() {
                    if still_speaking {
                        c.proactive_speaking_active = true;
                        c.idle_since = None;
                    } else {
                        c.proactive_speaking_active = false;
                        c.idle_since = Some(Instant::now());
                    }
                }
            }
            Ok(None) => {
                // Session is busy or has not met the idle threshold yet; re-check briefly.
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(err) => {
                outgoing.push(P1aServerPush::Message(P1aServerMessage::error(
                    err.to_string(),
                )));
                if let Ok(mut c) = self.clock.lock() {
                    c.idle_since = Some(Instant::now());
                }
            }
        }
        outgoing
    }

    /// Drives one 160 ms silent step to continue an active multi-chunk proactive announcement
    /// while the client microphone is paused.
    pub(crate) async fn on_proactive_speaking_tick(self: &Arc<Self>) -> Vec<P1aServerPush> {
        let silent_pcm = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];
        let mut outgoing = Vec::new();
        match self.session.step_chunk(silent_pcm).await {
            Ok(out) => {
                self.record_and_log_chunk(&out);
                push_chunk_output(&mut outgoing, &out);
                let finished = out.state != P1aLiveState::Speaking
                    || matches!(
                        out.event.as_deref(),
                        Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                    );
                if finished && let Ok(mut c) = self.clock.lock() {
                    c.proactive_speaking_active = false;
                    c.idle_since = Some(Instant::now());
                }
            }
            Err(_) => {
                if let Ok(mut c) = self.clock.lock() {
                    c.proactive_speaking_active = false;
                    c.idle_since = Some(Instant::now());
                }
            }
        }
        outgoing
    }

    /// Disconnect teardown: silently aborts in-flight foreground tool/escalation work, and clears
    /// shared `BackgroundTaskHub` / `SessionSummaryCoordinator` only if this `ws_epoch` is still
    /// the active owner.
    pub(crate) fn shutdown(&self) {
        self.cancel_all_foreground_silent(false);
        if self.active_ws_epoch.load(Ordering::Acquire) == self.ws_epoch {
            self.tool_runtime.background_hub.cancel_all();
            self.tool_runtime
                .summary_coordinator
                .reset_epoch(self.ws_epoch, u64::MAX);
        }
    }

    // -------------------------------------------------------------------------
    // Single turn_epoch sovereignty & barge-in cancellation internals
    // -------------------------------------------------------------------------

    /// Monotonically advances the sole `turn_epoch` for a newly triggered turn and silently
    /// cancels any stale foreground work belonging to an earlier epoch.
    fn sync_turn_epoch_for_new_turn(&self, trigger_epoch: u64, always_cancel_escalation: bool) {
        let prev = self
            .current_turn_epoch
            .fetch_max(trigger_epoch, Ordering::AcqRel);
        if trigger_epoch > prev {
            if let Ok(mut guard) = self.active_tool.lock()
                && let Some(active) = guard.take()
            {
                active.abort_handle.abort();
            }
            self.cancel_escalation_slot_silent();
        } else if always_cancel_escalation {
            self.cancel_escalation_slot_silent();
        }
    }

    fn cancel_escalation_slot_silent(&self) {
        if let Ok(mut guard) = self.active_escalation.lock()
            && let Some(active) = guard.take()
        {
            active.cancel_flag.store(true, Ordering::Release);
            active.abort_handle.abort();
        }
    }

    fn cancel_all_foreground_silent(&self, reset_epoch: bool) {
        if let Ok(mut guard) = self.active_tool.lock()
            && let Some(active) = guard.take()
        {
            active.abort_handle.abort();
        }
        self.cancel_escalation_slot_silent();
        if let Ok(mut gate) = self.side_effect_gate.lock() {
            let _ = gate.cancel_all(CANCELLED_BARGE_IN_TOOL_RESPONSE);
        }
        if reset_epoch {
            self.current_turn_epoch.store(0, Ordering::Release);
        }
    }

    /// Single authoritative barge-in / speak-onset epoch bump + synchronous invalidation of all
    /// in-flight foreground work (`Model escalation`, `Foreground tool call`, and stale
    /// `Side-effect gate` confirmations). Never bumps `turn_epoch` twice and never touches
    /// `Backend delegation` tasks.
    async fn advance_epoch_and_cancel_barge_in(
        &self,
        session_already_bumped: bool,
        min_prior_epoch: Option<u64>,
    ) -> u64 {
        // 1. Atomically advance the single sovereign `turn_epoch` strictly once.
        let mut new_epoch = self.current_turn_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(prior) = min_prior_epoch
            && prior.saturating_add(1) > new_epoch
        {
            let target = prior.saturating_add(1);
            self.current_turn_epoch.fetch_max(target, Ordering::AcqRel);
            new_epoch = self.current_turn_epoch.load(Ordering::Acquire);
        }
        if !session_already_bumped
            && let Ok(session_epoch) = self.session.bump_turn_epoch().await
            && session_epoch > new_epoch
        {
            self.current_turn_epoch
                .fetch_max(session_epoch, Ordering::AcqRel);
        }
        let effective_epoch = self.current_turn_epoch.load(Ordering::Acquire);

        // 2. Immediately cancel any in-flight foreground Model escalation SSE stream.
        self.cancel_escalation_slot_silent();

        // 3. Immediately abort any in-flight foreground tool and record G1 cancelled response.
        let aborted = self.active_tool.lock().ok().and_then(|mut g| g.take());
        if let Some(active) = aborted {
            active.abort_handle.abort();
            let elapsed_ms = active.started_at.elapsed().as_millis() as u64;
            let ev = P1aServerMessage::ToolCallEvent {
                call_id: active.call_id.clone(),
                tool_name: active.tool_name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: active.side_effect,
                status: AsyncTaskStatus::Cancelled,
                turn_epoch: Some(active.turn_epoch),
                task_id: None,
                elapsed_ms: Some(elapsed_ms),
                summary: Some("cancelled due to user barge-in".into()),
                error: None,
                awaiting_confirmation: false,
            };
            let _ = self.push_tx.send(P1aServerPush::Message(ev));
            self.event_logger.log(
                self.ws_epoch,
                "tool_call_cancelled",
                json!({
                    "call_id": active.call_id,
                    "tool_name": active.tool_name,
                    "turn_epoch": active.turn_epoch,
                    "reason": "user_barge_in",
                }),
            );
            let _ = self
                .session
                .record_cancelled_tool_response(
                    active.call_id,
                    active.turn_epoch,
                    active.user_text,
                    active.raw_xml,
                    CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string(),
                )
                .await;
        }

        // 4. Cancel any pending SideEffectGate confirmations from older turn epochs.
        let cancelled_pending = self
            .side_effect_gate
            .lock()
            .map(|mut gate| gate.cancel_for_turn_epoch_before(effective_epoch))
            .unwrap_or_default();
        for (pending, cancelled_resp) in cancelled_pending {
            let ev = P1aServerMessage::ToolCallEvent {
                call_id: pending.call_id.clone(),
                tool_name: pending.tool_spec.name.clone(),
                mode: pending.tool_spec.mode,
                side_effect: pending.tool_spec.side_effect,
                status: AsyncTaskStatus::Cancelled,
                turn_epoch: Some(pending.turn_epoch),
                task_id: None,
                elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                summary: Some("confirmation cancelled due to user barge-in".into()),
                error: None,
                awaiting_confirmation: false,
            };
            let _ = self.push_tx.send(P1aServerPush::Message(ev));
            let _ = self
                .session
                .record_cancelled_tool_response(
                    pending.call_id,
                    pending.turn_epoch,
                    pending.user_text,
                    pending.call.raw_xml,
                    cancelled_resp,
                )
                .await;
        }

        effective_epoch
    }

    // -------------------------------------------------------------------------
    // Unified routing & fallback pipeline (pre_speak_trigger + tool_trigger)
    // -------------------------------------------------------------------------

    async fn build_router_recent_history(&self, max_turns: usize) -> Vec<String> {
        let ctx: ConversationContextSnapshot = self
            .session
            .recent_conversation_context(max_turns)
            .await
            .unwrap_or_default();
        let mut snippets = Vec::new();
        if let Some(summary) = ctx
            .session_summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            snippets.push(format!("Summary:{summary}"));
        }
        snippets.extend(format_recent_history_snippets_with_harness(
            &ctx.recent_entries,
            &self.harness,
        ));
        snippets
    }

    fn build_tool_catalog(&self) -> Vec<ToolCatalogEntry> {
        if self.tools_enabled {
            self.tool_runtime
                .registry
                .specs_for_front_model()
                .iter()
                .map(ToolCatalogEntry::from_spec)
                .collect()
        } else {
            Vec::new()
        }
    }

    fn observe_user_turn_acoustics(&self, out: &LiveP1aChunkOutput) {
        let Ok(mut c) = self.clock.lock() else {
            return;
        };
        if out.turn_id > 0 {
            c.last_turn_id = out.turn_id;
        }
        let is_barge_in = out.flush_playback
            || out.state == P1aLiveState::BargeIn
            || out.cancelled_external_speak.is_some()
            || matches!(out.event.as_deref(), Some("YIELD_BARGE_IN"));
        if is_barge_in {
            c.last_turn_barged_in = true;
            c.user_speech_chunks = 0;
            c.user_speech_rms_db_sum = 0.0;
        } else if out.state == P1aLiveState::Listening && out.is_speech && out.rms_db.is_finite() {
            c.user_speech_chunks = c.user_speech_chunks.saturating_add(1);
            c.user_speech_rms_db_sum += f64::from(out.rms_db);
        }
    }

    fn record_and_log_chunk(&self, out: &LiveP1aChunkOutput) {
        let mut asst_audio_file: Option<String> = None;
        if self.flywheel_audio.is_enabled()
            && let Ok(mut c) = self.clock.lock()
        {
            let ev = out.event.as_deref();
            if matches!(
                ev,
                Some(
                    "SPEAK_ONSET"
                        | "EXTERNAL_SPEAK_ONSET"
                        | "TOOL_RESPONSE_SPEAK_ONSET"
                        | "BACKGROUND_ANNOUNCEMENT_ONSET"
                )
            ) {
                c.asst_turn_pcm_24k.clear();
            }
            if ev != Some("BACKCHANNEL")
                && let Some(ref pcm) = out.audio_pcm_24k
                && !pcm.is_empty()
                && c.asst_turn_pcm_24k.len() < MAX_FLYWHEEL_ASST_TURN_SAMPLES
            {
                let remain = MAX_FLYWHEEL_ASST_TURN_SAMPLES - c.asst_turn_pcm_24k.len();
                let take = remain.min(pcm.len());
                c.asst_turn_pcm_24k.extend_from_slice(&pcm[..take]);
            }
            if matches!(
                ev,
                Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP" | "YIELD_BARGE_IN")
            ) {
                let captured = std::mem::take(&mut c.asst_turn_pcm_24k);
                if !captured.is_empty() {
                    asst_audio_file = self.flywheel_audio.try_enqueue_asst_wav(
                        self.ws_epoch,
                        out.turn_id,
                        out.turn_epoch,
                        captured,
                    );
                }
            }
        }
        self.event_logger.log_chunk_observability_with_audio(
            self.ws_epoch,
            out,
            asst_audio_file.as_deref(),
        );
    }

    fn take_turn_acoustic_snapshot(&self, fallback_rms_db: f32) -> (u64, Option<f32>, bool) {
        let Ok(mut c) = self.clock.lock() else {
            return (
                0,
                fallback_rms_db.is_finite().then_some(fallback_rms_db),
                false,
            );
        };
        let est_audio_ms = c.user_speech_chunks.saturating_mul(u64::from(CHUNK_MS));
        let mean_rms_db = if c.user_speech_chunks > 0 {
            Some((c.user_speech_rms_db_sum / (c.user_speech_chunks as f64)) as f32)
        } else {
            fallback_rms_db.is_finite().then_some(fallback_rms_db)
        };
        let just_barged_in = c.last_turn_barged_in;
        c.user_speech_chunks = 0;
        c.user_speech_rms_db_sum = 0.0;
        c.last_turn_barged_in = false;
        (est_audio_ms, mean_rms_db, just_barged_in)
    }

    async fn handle_pre_speak_trigger(
        self: &Arc<Self>,
        pre: PreSpeakRouteTrigger,
        fallback_rms_db: f32,
        outgoing: &mut Vec<P1aServerPush>,
    ) {
        self.sync_turn_epoch_for_new_turn(pre.turn_epoch, true);
        let asr_tr = self.session.run_post_turn_asr().await.ok().flatten();
        let (user_text, asr_ms, asr_audio_ms) = match asr_tr.as_ref() {
            Some(tr) => (tr.text.clone(), tr.asr_ms, tr.audio_ms),
            None => (String::new(), 0.0, 0),
        };
        let (est_audio_ms, mean_rms_db, just_barged_in) =
            self.take_turn_acoustic_snapshot(fallback_rms_db);
        let effective_audio_ms = if asr_audio_ms > 0 {
            asr_audio_ms
        } else {
            est_audio_ms
        };
        let h_t_dim = pre.onset_h_t.len();
        let h_t_l2_norm = round3(l2_norm_f32(&pre.onset_h_t));

        let action = if is_empty_or_punctuation_only(&user_text) {
            self.event_logger.log_unified_route_empty_asr(
                &self.route_feature_dumper,
                self.ws_epoch,
                pre.turn_id,
                pre.turn_epoch,
                pre.chunk_index,
                &user_text,
                asr_ms,
                h_t_dim,
                h_t_l2_norm,
                &pre.onset_h_t,
            );
            RoutedTurnAction::ResumeListening
        } else {
            if let Some(ref tr) = asr_tr {
                self.record_user_transcript_into(outgoing, tr).await;
            }

            let recent_history = self.build_router_recent_history(2).await;
            let catalog = self.build_tool_catalog();
            let bg_cfg = self.tool_runtime.background_hub.config();
            let allow_background_delegation = self.tools_enabled
                && !bg_cfg.base_url.trim().is_empty()
                && !bg_cfg.model.trim().is_empty()
                && !bg_cfg.model.trim().eq_ignore_ascii_case("off");
            let route_req = ToolRouteRequest {
                user_text: user_text.clone(),
                recent_history,
                candidate_tool: None,
                catalog,
                unified_mode: true,
                allow_escalation: self.tool_runtime.escalation_provider.is_enabled(),
                allow_background_delegation,
            };
            let decision = if self.tool_runtime.tool_router.is_enabled() {
                self.tool_runtime.tool_router.route(route_req).await
            } else {
                ToolRouteDecision {
                    selected_tool: None,
                    escalate_foreground: false,
                    raw_choice: "disabled".into(),
                    confidence: 0.0,
                    probabilities: BTreeMap::new(),
                    latency_ms: 0.0,
                    fallback_reason: Some("router_disabled".into()),
                }
            };
            let target = decision.unified_target();
            let resolved_route = match &target {
                UnifiedRouteTarget::FrontDirect => "front_direct".to_string(),
                UnifiedRouteTarget::EscalateForeground => "escalate_foreground".to_string(),
                UnifiedRouteTarget::Tool(name) => format!("tool:{name}"),
            };
            let context = classify_conversation_context_with_harness(
                &UserUtteranceSignals {
                    text: &user_text,
                    audio_ms: effective_audio_ms,
                    mean_rms_db,
                    just_barged_in,
                },
                &self.harness,
            );
            self.event_logger.log_unified_route_decision(
                &self.route_feature_dumper,
                self.ws_epoch,
                pre.turn_id,
                pre.turn_epoch,
                pre.chunk_index,
                &user_text,
                asr_ms,
                &decision,
                &resolved_route,
                context.as_str(),
                h_t_dim,
                h_t_l2_norm,
                &pre.onset_h_t,
            );
            if let Some(detail_code) = classify_tool_router_interface_mismatch(&decision) {
                self.event_logger.log_interface_mismatch(
                    self.ws_epoch,
                    pre.turn_id,
                    pre.turn_epoch,
                    InterfaceMismatchKind::ToolRouterParseError,
                    detail_code,
                );
            }

            match target {
                UnifiedRouteTarget::EscalateForeground
                    if self.tool_runtime.escalation_provider.is_enabled() =>
                {
                    RoutedTurnAction::EscalateForeground {
                        turn_id: pre.turn_id,
                        turn_epoch: pre.turn_epoch,
                        user_text,
                        context,
                        just_barged_in,
                    }
                }
                UnifiedRouteTarget::Tool(selected_name)
                    if self.tools_enabled
                        && self.tool_runtime.registry.get(&selected_name).is_some() =>
                {
                    let call = self
                        .build_routed_tool_call(
                            &selected_name,
                            &user_text,
                            pre.turn_id,
                            pre.turn_epoch,
                        )
                        .await;
                    RoutedTurnAction::ExecuteTool {
                        trigger: ForegroundToolTrigger {
                            call_id: format!("tc-{}-{}", pre.turn_epoch, pre.turn_id),
                            turn_epoch: pre.turn_epoch,
                            turn_id: pre.turn_id,
                            user_text,
                            call,
                        },
                    }
                }
                UnifiedRouteTarget::Tool(_) if self.tools_enabled => {
                    self.event_logger.log_interface_mismatch(
                        self.ws_epoch,
                        pre.turn_id,
                        pre.turn_epoch,
                        InterfaceMismatchKind::UnknownToolName,
                        "routed_tool_unregistered",
                    );
                    RoutedTurnAction::FallbackDirectSpeak {
                        turn_epoch: pre.turn_epoch,
                        user_text,
                        trigger_label: "unified_pre_speak_front_direct",
                    }
                }
                UnifiedRouteTarget::FrontDirect
                | UnifiedRouteTarget::EscalateForeground
                | UnifiedRouteTarget::Tool(_) => RoutedTurnAction::FallbackDirectSpeak {
                    turn_epoch: pre.turn_epoch,
                    user_text,
                    trigger_label: "unified_pre_speak_front_direct",
                },
            }
        };

        self.dispatch_routed_action(action, outgoing).await;
    }

    async fn handle_post_tool_trigger(
        self: &Arc<Self>,
        mut trigger: ForegroundToolTrigger,
        tool_grace_start: Option<Instant>,
        mut routing_filler_sent: bool,
        outgoing: &mut Vec<P1aServerPush>,
    ) {
        self.sync_turn_epoch_for_new_turn(trigger.turn_epoch, false);
        let mut suppress_reason: Option<String> = None;

        if self.tool_runtime.tool_router.is_enabled() {
            let routing_mode = self.tool_runtime.tool_router.routing_mode();
            let recent_history = self.build_router_recent_history(2).await;
            let catalog = self.build_tool_catalog();
            let route_req = ToolRouteRequest {
                user_text: trigger.user_text.clone(),
                recent_history,
                candidate_tool: Some(trigger.call.name.clone()),
                catalog,
                ..ToolRouteRequest::default()
            };
            let remaining_grace_ms = tool_grace_start
                .map(|t0| {
                    self.tool_runtime
                        .filler_grace_ms
                        .saturating_sub(t0.elapsed().as_millis() as u64)
                })
                .unwrap_or(self.tool_runtime.filler_grace_ms);
            let route_fut = self.tool_runtime.tool_router.route(route_req);
            tokio::pin!(route_fut);
            let route_timer = tokio::time::sleep(Duration::from_millis(remaining_grace_ms));
            tokio::pin!(route_timer);
            let decision = loop {
                tokio::select! {
                    biased;
                    dec = &mut route_fut => break dec,
                    _ = &mut route_timer, if !routing_filler_sent => {
                        routing_filler_sent = true;
                        if let Some(selected) =
                            self.tool_runtime.filler_cache.next_clip_with_meta(FillerKind::Tool)
                            && let Ok(Some(first_chunk_i16)) = self
                                .session
                                .play_filler_clip(trigger.turn_epoch, selected.chunks_i16)
                                .await
                        {
                            let _ = self.push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                            self.event_logger.log_filler_emit(
                                self.ws_epoch,
                                trigger.turn_id,
                                trigger.turn_epoch,
                                "tool",
                                selected.phrase_index,
                                &selected.phrase_text,
                                "tool",
                            );
                        }
                    }
                }
            };
            self.event_logger.log_tool_router_decision(
                self.ws_epoch,
                &trigger.call_id,
                routing_mode,
                &trigger.call.name,
                &trigger.user_text,
                &decision,
            );
            if let Some(detail_code) = classify_tool_router_interface_mismatch(&decision) {
                self.event_logger.log_interface_mismatch(
                    self.ws_epoch,
                    trigger.turn_id,
                    trigger.turn_epoch,
                    InterfaceMismatchKind::ToolRouterParseError,
                    detail_code,
                );
            }
            if let Some(selected_name) = decision.selected_tool {
                if selected_name != trigger.call.name {
                    if self.tool_runtime.registry.get(&selected_name).is_some() {
                        trigger.call = self
                            .build_routed_tool_call(
                                &selected_name,
                                &trigger.user_text,
                                trigger.turn_id,
                                trigger.turn_epoch,
                            )
                            .await;
                    } else {
                        self.event_logger.log_interface_mismatch(
                            self.ws_epoch,
                            trigger.turn_id,
                            trigger.turn_epoch,
                            InterfaceMismatchKind::UnknownToolName,
                            "routed_tool_unregistered",
                        );
                    }
                }
            } else if decision.is_fail_open()
                && routing_mode == ToolRoutingMode::PostArbitrate
                && trigger.call.name != REQUEST_TOOL_TRIGGER_NAME
            {
                // Fail-open degradation in post-arbitrate mode: keep the front model's concrete
                // tool guarded by the legacy matcher.
                if !builtin_tool_matches_user_intent(&trigger.call.name, &trigger.user_text) {
                    suppress_reason = Some("fail_open_legacy_guard".into());
                }
            } else {
                suppress_reason = Some(
                    decision
                        .fallback_reason
                        .unwrap_or_else(|| "tool_router_none".into()),
                );
            }
        } else if trigger.call.name == REQUEST_TOOL_TRIGGER_NAME
            || !builtin_tool_matches_user_intent(&trigger.call.name, &trigger.user_text)
        {
            suppress_reason = Some("legacy_intent_guard".into());
        }

        let action = if let Some(reason) = suppress_reason {
            eprintln!(
                "[serve-p1a ws#{}] TOOL_CALL_SUPPRESSED tool={} reason={} user_text={:?}",
                self.ws_epoch, trigger.call.name, reason, trigger.user_text,
            );
            self.event_logger.log(
                self.ws_epoch,
                "tool_call_suppressed",
                json!({
                    "call_id": trigger.call_id,
                    "tool_name": trigger.call.name,
                    "turn_epoch": trigger.turn_epoch,
                    "reason": reason,
                    "user_text": trigger.user_text,
                }),
            );
            RoutedTurnAction::FallbackDirectSpeak {
                turn_epoch: trigger.turn_epoch,
                user_text: trigger.user_text,
                trigger_label: "suppressed_tool_direct_speak",
            }
        } else {
            RoutedTurnAction::ExecuteTool { trigger }
        };

        self.dispatch_routed_action(action, outgoing).await;
    }

    async fn dispatch_routed_action(
        self: &Arc<Self>,
        action: RoutedTurnAction,
        outgoing: &mut Vec<P1aServerPush>,
    ) {
        match action {
            RoutedTurnAction::ResumeListening => {}
            RoutedTurnAction::EscalateForeground {
                turn_id,
                turn_epoch,
                user_text,
                context,
                just_barged_in,
            } => {
                self.start_escalation(turn_id, turn_epoch, user_text, context, just_barged_in);
            }
            RoutedTurnAction::ExecuteTool { trigger } => {
                self.execute_tool_trigger(trigger).await;
            }
            RoutedTurnAction::FallbackDirectSpeak {
                turn_epoch,
                user_text,
                trigger_label,
            } => {
                if let Ok(Some(direct_out)) = self
                    .session
                    .speak_direct_for_suppressed_tool(turn_epoch, user_text)
                    .await
                {
                    let _ = trigger_label;
                    self.record_and_log_chunk(&direct_out);
                    push_chunk_output(outgoing, &direct_out);
                }
            }
        }
    }

    async fn build_routed_tool_call(
        &self,
        selected_name: &str,
        user_text: &str,
        turn_id: u64,
        turn_epoch: u64,
    ) -> ParsedToolCall {
        let spec_opt = self
            .tool_runtime
            .registry
            .get(selected_name)
            .map(|exec| exec.spec().clone());
        if selected_name == DELEGATE_BACKGROUND_TOOL_NAME {
            let mut args = BTreeMap::new();
            args.insert("goal".to_string(), user_text.to_string());
            ParsedToolCall {
                raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                name: selected_name.to_string(),
                arguments: args,
            }
        } else if selected_name == CANCEL_BACKGROUND_TASK_TOOL_NAME
            || spec_opt
                .as_ref()
                .is_none_or(|spec| !tool_spec_requires_arguments(spec))
        {
            let args = BTreeMap::new();
            ParsedToolCall {
                raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                name: selected_name.to_string(),
                arguments: args,
            }
        } else if let Some(spec) = spec_opt {
            match self
                .session
                .extract_single_tool_call(spec, user_text.to_string())
                .await
            {
                Ok(Some(extracted)) => extracted,
                Ok(None) => {
                    let args = BTreeMap::new();
                    ParsedToolCall {
                        raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                        name: selected_name.to_string(),
                        arguments: args,
                    }
                }
                Err(_) => {
                    self.event_logger.log_interface_mismatch(
                        self.ws_epoch,
                        turn_id,
                        turn_epoch,
                        InterfaceMismatchKind::ToolArgSchemaMismatch,
                        "arg_extraction_error",
                    );
                    let args = BTreeMap::new();
                    ParsedToolCall {
                        raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                        name: selected_name.to_string(),
                        arguments: args,
                    }
                }
            }
        } else {
            let args = BTreeMap::new();
            ParsedToolCall {
                raw_xml: format_lfm3_tool_call_xml(selected_name, &args),
                name: selected_name.to_string(),
                arguments: args,
            }
        }
    }

    // -------------------------------------------------------------------------
    // Foreground tool call + Side-effect gate + Backend delegation dispatch
    // -------------------------------------------------------------------------

    async fn execute_tool_trigger(self: &Arc<Self>, trigger: ForegroundToolTrigger) {
        self.sync_turn_epoch_for_new_turn(trigger.turn_epoch, false);

        let Some(tool) = self.tool_runtime.registry.get(&trigger.call.name) else {
            self.event_logger.log_interface_mismatch(
                self.ws_epoch,
                trigger.turn_id,
                trigger.turn_epoch,
                InterfaceMismatchKind::UnknownToolName,
                "unregistered_tool",
            );
            let err_text = format!("unknown tool: {}", trigger.call.name);
            let _ = self
                .push_tx
                .send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                    call_id: trigger.call_id.clone(),
                    tool_name: trigger.call.name.clone(),
                    mode: ToolExecMode::Foreground,
                    side_effect: ToolSideEffect::ReadOnly,
                    status: AsyncTaskStatus::Failed,
                    turn_epoch: Some(trigger.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(0),
                    summary: None,
                    error: Some(err_text.clone()),
                    awaiting_confirmation: false,
                }));
            let _ = self
                .session
                .inject_tool_response_and_speak(
                    trigger.call_id,
                    trigger.turn_epoch,
                    trigger.user_text,
                    trigger.call.raw_xml,
                    format!(r#"{{"error":"{err_text}"}}"#),
                )
                .await;
            return;
        };

        let spec = tool.spec().clone();
        if let Err(arg_err) = validate_tool_call_arguments(&spec, &trigger.call.arguments) {
            self.event_logger.log_interface_mismatch(
                self.ws_epoch,
                trigger.turn_id,
                trigger.turn_epoch,
                InterfaceMismatchKind::ToolArgSchemaMismatch,
                arg_err.detail_code(),
            );
        }
        let decision = self
            .side_effect_gate
            .lock()
            .map(|mut gate| {
                gate.evaluate(
                    trigger.call_id.clone(),
                    trigger.turn_epoch,
                    trigger.user_text.clone(),
                    &spec,
                    trigger.call.clone(),
                    Instant::now(),
                )
            })
            .unwrap_or(GateDecision::AllowImmediate);

        match decision {
            GateDecision::AllowImmediate => {
                self.dispatch_approved_tool(
                    trigger.call_id,
                    trigger.turn_epoch,
                    trigger.user_text,
                    trigger.call,
                    tool,
                )
                .await;
            }
            GateDecision::RequireConfirmation {
                call_id,
                tool_name,
                summary,
            } => {
                let _ =
                    self.push_tx
                        .send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                            call_id: call_id.clone(),
                            tool_name: tool_name.clone(),
                            mode: spec.mode,
                            side_effect: spec.side_effect,
                            status: AsyncTaskStatus::AwaitingConfirmation,
                            turn_epoch: Some(trigger.turn_epoch),
                            task_id: None,
                            elapsed_ms: Some(0),
                            summary: Some(summary.clone()),
                            error: None,
                            awaiting_confirmation: true,
                        }));
                self.event_logger.log(
                    self.ws_epoch,
                    "tool_call_awaiting_confirmation",
                    json!({
                        "call_id": call_id,
                        "tool_name": tool_name,
                        "turn_epoch": trigger.turn_epoch,
                        "summary": summary,
                    }),
                );

                // Single-shot confirmation expiration watcher.
                let orch = Arc::clone(self);
                let timeout = self.tool_runtime.confirmation_timeout;
                tokio::spawn(async move {
                    tokio::time::sleep(timeout).await;
                    let expired = orch
                        .side_effect_gate
                        .lock()
                        .map(|mut gate| gate.expire_timed_out(Instant::now()))
                        .unwrap_or_default();
                    for (pending, cancelled_resp) in expired {
                        let _ = orch.push_tx.send(P1aServerPush::Message(
                            P1aServerMessage::ToolCallEvent {
                                call_id: pending.call_id.clone(),
                                tool_name: pending.tool_spec.name.clone(),
                                mode: pending.tool_spec.mode,
                                side_effect: pending.tool_spec.side_effect,
                                status: AsyncTaskStatus::TimedOut,
                                turn_epoch: Some(pending.turn_epoch),
                                task_id: None,
                                elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                                summary: Some(cancelled_resp.clone()),
                                error: Some("confirmation_timeout".into()),
                                awaiting_confirmation: false,
                            },
                        ));
                        let _ = orch
                            .session
                            .record_cancelled_tool_response(
                                pending.call_id,
                                pending.turn_epoch,
                                pending.user_text,
                                pending.call.raw_xml,
                                cancelled_resp,
                            )
                            .await;
                    }
                });
            }
        }
    }

    async fn handle_confirm_tool(
        self: &Arc<Self>,
        call_id: &str,
        approved: bool,
    ) -> Option<P1aServerMessage> {
        let resolution = self
            .side_effect_gate
            .lock()
            .map(|mut gate| gate.resolve_confirmation(call_id, approved, Instant::now()))
            .unwrap_or_else(|_| ConfirmResolution::NotFound {
                call_id: call_id.to_string(),
            });

        match resolution {
            ConfirmResolution::Approved(pending) => {
                if pending.turn_epoch != self.current_turn_epoch.load(Ordering::Acquire) {
                    let _ = self
                        .session
                        .record_cancelled_tool_response(
                            pending.call_id.clone(),
                            pending.turn_epoch,
                            pending.user_text,
                            pending.call.raw_xml,
                            CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string(),
                        )
                        .await;
                    return Some(P1aServerMessage::ToolCallEvent {
                        call_id: pending.call_id,
                        tool_name: pending.tool_spec.name,
                        mode: pending.tool_spec.mode,
                        side_effect: pending.tool_spec.side_effect,
                        status: AsyncTaskStatus::Cancelled,
                        turn_epoch: Some(pending.turn_epoch),
                        task_id: None,
                        elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                        summary: Some("confirmation arrived after turn epoch changed".into()),
                        error: None,
                        awaiting_confirmation: false,
                    });
                }
                if let Some(tool) = self.tool_runtime.registry.get(&pending.tool_spec.name) {
                    self.dispatch_approved_tool(
                        pending.call_id,
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call,
                        tool,
                    )
                    .await;
                    None
                } else {
                    let turn_id = self.clock.lock().map(|c| c.last_turn_id).unwrap_or(0);
                    self.event_logger.log_interface_mismatch(
                        self.ws_epoch,
                        turn_id,
                        pending.turn_epoch,
                        InterfaceMismatchKind::UnknownToolName,
                        "confirmed_tool_unregistered",
                    );
                    Some(P1aServerMessage::error(format!(
                        "confirmed tool {:?} is no longer registered",
                        pending.tool_spec.name
                    )))
                }
            }
            ConfirmResolution::Rejected {
                pending,
                cancelled_response,
            } => {
                let _ = self
                    .session
                    .record_cancelled_tool_response(
                        pending.call_id.clone(),
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call.raw_xml,
                        cancelled_response.clone(),
                    )
                    .await;
                Some(P1aServerMessage::ToolCallEvent {
                    call_id: pending.call_id,
                    tool_name: pending.tool_spec.name,
                    mode: pending.tool_spec.mode,
                    side_effect: pending.tool_spec.side_effect,
                    status: AsyncTaskStatus::Cancelled,
                    turn_epoch: Some(pending.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                    summary: Some(cancelled_response),
                    error: None,
                    awaiting_confirmation: false,
                })
            }
            ConfirmResolution::TimedOut {
                pending,
                cancelled_response,
            } => {
                let _ = self
                    .session
                    .record_cancelled_tool_response(
                        pending.call_id.clone(),
                        pending.turn_epoch,
                        pending.user_text,
                        pending.call.raw_xml,
                        cancelled_response.clone(),
                    )
                    .await;
                Some(P1aServerMessage::ToolCallEvent {
                    call_id: pending.call_id,
                    tool_name: pending.tool_spec.name,
                    mode: pending.tool_spec.mode,
                    side_effect: pending.tool_spec.side_effect,
                    status: AsyncTaskStatus::TimedOut,
                    turn_epoch: Some(pending.turn_epoch),
                    task_id: None,
                    elapsed_ms: Some(pending.created_at.elapsed().as_millis() as u64),
                    summary: Some(cancelled_response),
                    error: Some("confirmation_timeout".into()),
                    awaiting_confirmation: false,
                })
            }
            ConfirmResolution::AlreadyConsumed { call_id } => Some(P1aServerMessage::error(
                format!("tool confirmation {call_id} already consumed"),
            )),
            ConfirmResolution::NotFound { call_id } => {
                Some(default_confirm_tool_ack(call_id, approved))
            }
        }
    }

    async fn dispatch_approved_tool(
        self: &Arc<Self>,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        call: ParsedToolCall,
        tool: Arc<dyn ToolExecutor>,
    ) {
        let spec = tool.spec().clone();
        let started_at = Instant::now();

        if call.name == CANCEL_BACKGROUND_TASK_TOOL_NAME {
            let target_id = call
                .arguments
                .get("task_id")
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let cancelled = self
                .tool_runtime
                .background_hub
                .cancel_task(target_id, Some(&self.push_tx));
            let resp_text = match &cancelled {
                Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => {
                    format!("已取消后台任务 {task_id}。")
                }
                _ => match target_id {
                    Some(id) => format!("没有找到正在运行的后台任务 {id}。"),
                    None => "当前没有正在运行的后台任务。".to_string(),
                },
            };
            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            let _ = self
                .push_tx
                .send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                    call_id: call_id.clone(),
                    tool_name: spec.name.clone(),
                    mode: ToolExecMode::Foreground,
                    side_effect: spec.side_effect,
                    status: AsyncTaskStatus::Completed,
                    turn_epoch: Some(turn_epoch),
                    task_id: match &cancelled {
                        Some(P1aServerMessage::BackgroundTaskEvent { task_id, .. }) => {
                            Some(task_id.clone())
                        }
                        _ => target_id.map(ToString::to_string),
                    },
                    elapsed_ms: Some(elapsed_ms),
                    summary: Some(resp_text.clone()),
                    error: None,
                    awaiting_confirmation: false,
                }));
            self.inject_and_push_immediate_reply(
                call_id,
                turn_epoch,
                user_text,
                call.raw_xml,
                resp_text,
            )
            .await;
            return;
        }

        if call.name == DELEGATE_BACKGROUND_TOOL_NAME || spec.mode == ToolExecMode::Background {
            let submit_res = if call.name == DELEGATE_BACKGROUND_TOOL_NAME {
                let goal = call
                    .arguments
                    .get("goal")
                    .or_else(|| call.arguments.get("query"))
                    .or_else(|| call.arguments.get("prompt"))
                    .or_else(|| call.arguments.get("task"))
                    .cloned()
                    .unwrap_or_else(|| user_text.clone());
                let ctx = self
                    .session
                    .recent_conversation_context(MAX_BACKEND_HISTORY_TURNS)
                    .await
                    .unwrap_or_default();
                self.tool_runtime.background_hub.submit_delegation(
                    goal,
                    user_text.clone(),
                    ctx.session_summary,
                    ctx.recent_entries,
                    self.push_tx.clone(),
                )
            } else {
                self.tool_runtime.background_hub.submit_background_tool(
                    tool,
                    call.arguments.clone(),
                    self.push_tx.clone(),
                )
            };

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            match submit_res {
                Ok((task_id, ack_text)) => {
                    let _ = self.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::ToolCallEvent {
                            call_id: call_id.clone(),
                            tool_name: spec.name.clone(),
                            mode: ToolExecMode::Background,
                            side_effect: spec.side_effect,
                            status: AsyncTaskStatus::Completed,
                            turn_epoch: Some(turn_epoch),
                            task_id: Some(task_id.clone()),
                            elapsed_ms: Some(elapsed_ms),
                            summary: Some(ack_text.clone()),
                            error: None,
                            awaiting_confirmation: false,
                        },
                    ));
                    self.event_logger.log(
                        self.ws_epoch,
                        "background_task_submitted",
                        json!({
                            "call_id": call_id,
                            "task_id": task_id,
                            "tool_name": spec.name,
                            "turn_epoch": turn_epoch,
                        }),
                    );
                    self.inject_and_push_immediate_reply(
                        call_id,
                        turn_epoch,
                        user_text,
                        call.raw_xml,
                        ack_text,
                    )
                    .await;
                }
                Err(cap_msg) => {
                    let _ = self.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::ToolCallEvent {
                            call_id: call_id.clone(),
                            tool_name: spec.name.clone(),
                            mode: ToolExecMode::Background,
                            side_effect: spec.side_effect,
                            status: AsyncTaskStatus::Failed,
                            turn_epoch: Some(turn_epoch),
                            task_id: None,
                            elapsed_ms: Some(elapsed_ms),
                            summary: Some(cap_msg.clone()),
                            error: Some(cap_msg.clone()),
                            awaiting_confirmation: false,
                        },
                    ));
                    self.inject_and_push_immediate_reply(
                        call_id,
                        turn_epoch,
                        user_text,
                        call.raw_xml,
                        cap_msg,
                    )
                    .await;
                }
            }
            return;
        }

        self.spawn_foreground_tool(call_id, turn_epoch, user_text, call, tool);
    }

    async fn inject_and_push_immediate_reply(
        &self,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        raw_xml: String,
        response_text: String,
    ) {
        if let Ok(Some(spoken_out)) = self
            .session
            .inject_tool_response_and_speak(
                call_id,
                turn_epoch,
                user_text,
                raw_xml,
                trim_tool_response(&response_text),
            )
            .await
        {
            if self.current_turn_epoch.load(Ordering::Acquire) != turn_epoch {
                return;
            }
            if spoken_out.kv_compacted {
                self.event_logger.log_kv_compacted(
                    self.ws_epoch,
                    Some(spoken_out.chunk_index),
                    spoken_out.turn_id,
                    "tool_response_speak",
                    spoken_out.kv_compaction,
                );
            }
            let _ = self
                .push_tx
                .send(P1aServerPush::Message(P1aServerMessage::from_chunk_output(
                    &spoken_out,
                )));
            if let Some(pcm) = spoken_out.audio_pcm_24k
                && !pcm.is_empty()
            {
                let _ = self.push_tx.send(P1aServerPush::AudioPcm24k(pcm));
            }
        }
    }

    fn spawn_foreground_tool(
        self: &Arc<Self>,
        call_id: String,
        turn_epoch: u64,
        user_text: String,
        call: ParsedToolCall,
        tool: Arc<dyn ToolExecutor>,
    ) {
        let spec = tool.spec().clone();
        let started_at = Instant::now();
        let _ = self
            .push_tx
            .send(P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id: call_id.clone(),
                tool_name: spec.name.clone(),
                mode: ToolExecMode::Foreground,
                side_effect: spec.side_effect,
                status: AsyncTaskStatus::Running,
                turn_epoch: Some(turn_epoch),
                task_id: None,
                elapsed_ms: Some(0),
                summary: Some(call.concise_summary()),
                error: None,
                awaiting_confirmation: false,
            }));
        self.event_logger.log(
            self.ws_epoch,
            "tool_call_running",
            json!({
                "call_id": call_id,
                "tool_name": spec.name,
                "turn_epoch": turn_epoch,
            }),
        );

        let orch = Arc::clone(self);
        let call_id_task = call_id.clone();
        let user_text_task = user_text.clone();
        let raw_xml_task = call.raw_xml.clone();
        let spec_task = spec.clone();

        let handle = tokio::spawn(async move {
            let grace_ms = orch.tool_runtime.filler_grace_ms;
            let mut exec_fut = std::pin::pin!(tool.invoke(call.arguments));
            let filler_sleep = tokio::time::sleep(Duration::from_millis(grace_ms));
            tokio::pin!(filler_sleep);
            let mut filler_sent = false;

            let exec_result = loop {
                tokio::select! {
                    biased;
                    res = &mut exec_fut => break res,
                    _ = &mut filler_sleep, if !filler_sent => {
                        filler_sent = true;
                        if orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                            && let Some(selected) =
                                orch.tool_runtime.filler_cache.next_clip_with_meta(FillerKind::Tool)
                            && let Ok(Some(first_chunk_i16)) =
                                orch.session.play_filler_clip(turn_epoch, selected.chunks_i16).await
                            && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                        {
                            let _ = orch.push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                            let tid = orch.clock.lock().map(|c| c.last_turn_id).unwrap_or(0);
                            orch.event_logger.log_filler_emit(
                                orch.ws_epoch,
                                tid,
                                turn_epoch,
                                "tool",
                                selected.phrase_index,
                                &selected.phrase_text,
                                "tool",
                            );
                        }
                    }
                }
            };

            if let Ok(mut guard) = orch.active_tool.lock()
                && guard.as_ref().is_some_and(|a| a.call_id == call_id_task)
            {
                *guard = None;
            }

            if orch.current_turn_epoch.load(Ordering::Acquire) != turn_epoch {
                let _ = orch
                    .session
                    .record_cancelled_tool_response(
                        call_id_task,
                        turn_epoch,
                        user_text_task,
                        raw_xml_task,
                        CANCELLED_BARGE_IN_TOOL_RESPONSE.to_string(),
                    )
                    .await;
                return;
            }

            let elapsed_ms = started_at.elapsed().as_millis() as u64;
            let (status, trimmed_resp, error_opt) = match exec_result {
                Ok(raw) => (AsyncTaskStatus::Completed, trim_tool_response(&raw), None),
                Err(err) => {
                    let msg = err.to_string();
                    (
                        AsyncTaskStatus::Failed,
                        trim_tool_response(&format!(r#"{{"error":"{msg}"}}"#)),
                        Some(msg),
                    )
                }
            };

            match orch
                .session
                .inject_tool_response_and_speak(
                    call_id_task.clone(),
                    turn_epoch,
                    user_text_task,
                    raw_xml_task,
                    trimmed_resp.clone(),
                )
                .await
            {
                Ok(Some(spoken_out)) => {
                    if orch.current_turn_epoch.load(Ordering::Acquire) != turn_epoch {
                        return;
                    }
                    let _ = orch.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::ToolCallEvent {
                            call_id: call_id_task.clone(),
                            tool_name: spec_task.name.clone(),
                            mode: ToolExecMode::Foreground,
                            side_effect: spec_task.side_effect,
                            status,
                            turn_epoch: Some(turn_epoch),
                            task_id: None,
                            elapsed_ms: Some(elapsed_ms),
                            summary: Some(trimmed_resp),
                            error: error_opt,
                            awaiting_confirmation: false,
                        },
                    ));
                    orch.record_and_log_chunk(&spoken_out);
                    let _ = orch.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::from_chunk_output(&spoken_out),
                    ));
                    if let Some(pcm) = spoken_out.audio_pcm_24k
                        && !pcm.is_empty()
                    {
                        let _ = orch.push_tx.send(P1aServerPush::AudioPcm24k(pcm));
                    }
                    orch.event_logger.log(
                        orch.ws_epoch,
                        "tool_call_completed",
                        json!({
                            "call_id": call_id_task,
                            "tool_name": spec_task.name,
                            "turn_id": spoken_out.turn_id,
                            "turn_epoch": turn_epoch,
                            "elapsed_ms": elapsed_ms,
                            "filler_sent": filler_sent,
                        }),
                    );
                }
                Ok(None) => {
                    // Session rejected stale turn_epoch silently; G1 cancelled response already recorded.
                }
                Err(err) => {
                    let _ = orch.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::ToolCallEvent {
                            call_id: call_id_task,
                            tool_name: spec_task.name,
                            mode: ToolExecMode::Foreground,
                            side_effect: spec_task.side_effect,
                            status: AsyncTaskStatus::Failed,
                            turn_epoch: Some(turn_epoch),
                            task_id: None,
                            elapsed_ms: Some(elapsed_ms),
                            summary: None,
                            error: Some(err.to_string()),
                            awaiting_confirmation: false,
                        },
                    ));
                }
            }
        });

        if let Ok(mut guard) = self.active_tool.lock()
            && let Some(prev) = guard.replace(ActiveForegroundTool {
                call_id,
                tool_name: spec.name,
                side_effect: spec.side_effect,
                turn_epoch,
                user_text,
                raw_xml: call.raw_xml,
                started_at,
                abort_handle: handle.abort_handle(),
            })
        {
            prev.abort_handle.abort();
        }
    }

    // -------------------------------------------------------------------------
    // Foreground Model escalation streaming (ADR-0023)
    // -------------------------------------------------------------------------

    fn start_escalation(
        self: &Arc<Self>,
        turn_id: u64,
        turn_epoch: u64,
        user_text: String,
        context: ConversationContext,
        just_barged_in: bool,
    ) {
        self.sync_turn_epoch_for_new_turn(turn_epoch, true);

        let orch = Arc::clone(self);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_task = Arc::clone(&cancel_flag);
        let started_at = Instant::now();

        let handle = tokio::spawn(async move {
            let cfg = orch.tool_runtime.escalation_provider.config().clone();
            let ctx = orch
                .session
                .recent_conversation_context(MAX_ESCALATION_HISTORY_TURNS)
                .await
                .unwrap_or_default();
            if cancel_task.load(Ordering::Acquire)
                || orch.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
            {
                cancel_task.store(true, Ordering::Release);
                return;
            }

            let req = EscalationRequest {
                turn_epoch,
                user_text: user_text.clone(),
                session_summary: ctx.session_summary,
                recent_entries: ctx.recent_entries,
                max_chars: cfg.max_chars,
                context,
                just_barged_in,
            };
            let mut rx = orch
                .tool_runtime
                .escalation_provider
                .start_stream(req, Arc::clone(&cancel_task));

            let first_timeout_dur = Duration::from_millis(cfg.first_clause_timeout_ms.max(100));
            let total_timeout_dur = Duration::from_millis(
                cfg.total_timeout_ms
                    .max(cfg.first_clause_timeout_ms.max(100)),
            );
            let filler_sleep = tokio::time::sleep(Duration::from_millis(cfg.filler_grace_ms));
            tokio::pin!(filler_sleep);
            let first_timeout = tokio::time::sleep(first_timeout_dur);
            tokio::pin!(first_timeout);
            let total_timeout = tokio::time::sleep(total_timeout_dur);
            tokio::pin!(total_timeout);

            let allow_thinking_filler = cfg.filler_enabled && context.should_play_thinking_filler();
            let mut filler_sent = false;
            let mut first_clause_opt: Option<String> = None;
            let mut fallback_reason: Option<String> = None;

            // Phase 1: wait for 1st clause with 250 ms context-bucketed thinking filler
            // (skipped automatically for UrgentFollowUp) & 6 s first-clause timeout.
            loop {
                tokio::select! {
                    biased;
                    ev = rx.recv() => {
                        match ev {
                            Some(EscalationStreamEvent::Clause(clause)) => {
                                let trimmed = clause.trim().to_string();
                                if !trimmed.is_empty() {
                                    first_clause_opt = Some(trimmed);
                                    break;
                                }
                            }
                            Some(EscalationStreamEvent::ParseError(detail_code)) => {
                                orch.event_logger.log_interface_mismatch(
                                    orch.ws_epoch,
                                    turn_id,
                                    turn_epoch,
                                    InterfaceMismatchKind::MagpieSseParseError,
                                    detail_code,
                                );
                            }
                            Some(EscalationStreamEvent::Done { .. }) | None => {
                                fallback_reason = Some("empty_stream".into());
                                break;
                            }
                            Some(EscalationStreamEvent::Error(err)) => {
                                if is_escalation_sse_parse_error(&err) {
                                    orch.event_logger.log_interface_mismatch(
                                        orch.ws_epoch,
                                        turn_id,
                                        turn_epoch,
                                        InterfaceMismatchKind::MagpieSseParseError,
                                        "stream_decode_error",
                                    );
                                }
                                fallback_reason = Some(err);
                                break;
                            }
                        }
                    }
                    _ = &mut filler_sleep, if allow_thinking_filler && !filler_sent => {
                        filler_sent = true;
                        if !cancel_task.load(Ordering::Acquire)
                            && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                            && let Some(selected) = orch
                                .tool_runtime
                                .filler_cache
                                .next_thinking_clip_with_meta_for_bucket(context.filler_bucket())
                            && let Ok(Some(first_chunk_i16)) =
                                orch.session.play_filler_clip(turn_epoch, selected.chunks_i16).await
                            && !cancel_task.load(Ordering::Acquire)
                            && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                        {
                            let _ = orch.push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                            orch.event_logger.log_filler_emit(
                                orch.ws_epoch,
                                turn_id,
                                turn_epoch,
                                "thinking",
                                selected.phrase_index,
                                &selected.phrase_text,
                                context.as_str(),
                            );
                            orch.event_logger.log(
                                orch.ws_epoch,
                                "escalation_thinking_filler",
                                json!({
                                    "turn_id": turn_id,
                                    "turn_epoch": turn_epoch,
                                    "context_state": context.as_str(),
                                    "just_barged_in": just_barged_in,
                                    "phrase_index": selected.phrase_index,
                                    "phrase_text": selected.phrase_text,
                                    "elapsed_ms": started_at.elapsed().as_millis() as u64,
                                }),
                            );
                        }
                    }
                    _ = &mut first_timeout => {
                        fallback_reason = Some("first_clause_timeout".into());
                        break;
                    }
                }
            }

            if cancel_task.load(Ordering::Acquire)
                || orch.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
            {
                cancel_task.store(true, Ordering::Release);
                return;
            }

            // Fail-open fallback to local 2B if no first clause arrived before error/EOF/6s timeout.
            let Some(first_clause) = first_clause_opt else {
                cancel_task.store(true, Ordering::Release);
                let reason = fallback_reason.unwrap_or_else(|| "escalation_unavailable".into());
                let elapsed_ms = started_at.elapsed().as_millis() as u64;
                eprintln!(
                    "[serve-p1a ws#{}] ESCALATION_FALLBACK_LOCAL epoch={} ms={} filler={} reason={} user={:?}",
                    orch.ws_epoch, turn_epoch, elapsed_ms, filler_sent, reason, user_text,
                );
                orch.event_logger.log(
                    orch.ws_epoch,
                    "escalation_fallback_local",
                    json!({
                        "turn_id": turn_id,
                        "turn_epoch": turn_epoch,
                        "context_state": context.as_str(),
                        "model": cfg.model,
                        "reason": reason,
                        "elapsed_ms": elapsed_ms,
                        "filler_sent": filler_sent,
                        "user_text": user_text,
                    }),
                );
                if let Ok(Some(direct_out)) = orch
                    .session
                    .speak_direct_for_suppressed_tool(turn_epoch, user_text)
                    .await
                    && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                {
                    orch.record_and_log_chunk(&direct_out);
                    let _ = orch.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::from_chunk_output(&direct_out),
                    ));
                    if let Some(pcm) = direct_out.audio_pcm_24k
                        && !pcm.is_empty()
                    {
                        let _ = orch.push_tx.send(P1aServerPush::AudioPcm24k(pcm));
                    }
                }
                if let Ok(mut guard) = orch.active_escalation.lock()
                    && guard.as_ref().is_some_and(|a| a.turn_epoch == turn_epoch)
                {
                    *guard = None;
                }
                return;
            };

            // Phase 2: 1st clause arrived -> open external ClauseAudio TTS & stream remaining clauses.
            let first_clause_ms = started_at.elapsed().as_millis() as u64;
            match orch
                .session
                .begin_external_speak(
                    turn_epoch,
                    user_text.clone(),
                    "model_escalation".into(),
                    Some(first_clause.clone()),
                )
                .await
            {
                Ok(Some(onset_out)) => {
                    if cancel_task.load(Ordering::Acquire)
                        || orch.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
                    {
                        cancel_task.store(true, Ordering::Release);
                        return;
                    }
                    eprintln!(
                        "[serve-p1a ws#{}] ESCALATION_ONSET epoch={} model={} first_clause_ms={} filler={} text={:?}",
                        orch.ws_epoch,
                        turn_epoch,
                        cfg.model,
                        first_clause_ms,
                        filler_sent,
                        first_clause,
                    );
                    orch.event_logger.log(
                        orch.ws_epoch,
                        "escalation_speak_onset",
                        json!({
                            "turn_id": turn_id,
                            "turn_epoch": turn_epoch,
                            "context_state": context.as_str(),
                            "model": cfg.model,
                            "first_clause_ms": first_clause_ms,
                            "filler_sent": filler_sent,
                            "first_clause": first_clause,
                            "user_text": user_text,
                        }),
                    );
                    orch.record_and_log_chunk(&onset_out);
                    let _ = orch.push_tx.send(P1aServerPush::Message(
                        P1aServerMessage::from_chunk_output(&onset_out),
                    ));
                    if let Some(pcm) = onset_out.audio_pcm_24k
                        && !pcm.is_empty()
                    {
                        let _ = orch.push_tx.send(P1aServerPush::AudioPcm24k(pcm));
                    }
                }
                Ok(None) | Err(_) => {
                    cancel_task.store(true, Ordering::Release);
                    return;
                }
            }

            let mut pushed_clauses = 1usize;
            let mut total_chars = first_clause.chars().count();
            let mut truncated_at_limit = false;
            loop {
                tokio::select! {
                    biased;
                    ev = rx.recv() => {
                        if cancel_task.load(Ordering::Acquire)
                            || orch.current_turn_epoch.load(Ordering::Acquire) != turn_epoch
                        {
                            cancel_task.store(true, Ordering::Release);
                            break;
                        }
                        match ev {
                            Some(EscalationStreamEvent::Clause(clause)) => {
                                total_chars += clause.chars().count();
                                match orch.session.push_external_clause(turn_epoch, clause).await {
                                    Ok(true) => pushed_clauses += 1,
                                    Ok(false) | Err(_) => {
                                        cancel_task.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                            }
                            Some(EscalationStreamEvent::ParseError(detail_code)) => {
                                orch.event_logger.log_interface_mismatch(
                                    orch.ws_epoch,
                                    turn_id,
                                    turn_epoch,
                                    InterfaceMismatchKind::MagpieSseParseError,
                                    detail_code,
                                );
                            }
                            Some(EscalationStreamEvent::Done { total_chars: tc, truncated_at_limit: trunc }) => {
                                total_chars = total_chars.max(tc);
                                truncated_at_limit = trunc;
                                let _ = orch.session.finish_external_stream(turn_epoch).await;
                                break;
                            }
                            None => {
                                let _ = orch.session.finish_external_stream(turn_epoch).await;
                                break;
                            }
                            Some(EscalationStreamEvent::Error(err)) => {
                                if is_escalation_sse_parse_error(&err) {
                                    orch.event_logger.log_interface_mismatch(
                                        orch.ws_epoch,
                                        turn_id,
                                        turn_epoch,
                                        InterfaceMismatchKind::MagpieSseParseError,
                                        "stream_decode_error",
                                    );
                                }
                                orch.event_logger.log(
                                    orch.ws_epoch,
                                    "escalation_stream_error_after_onset",
                                    json!({
                                        "turn_id": turn_id,
                                        "turn_epoch": turn_epoch,
                                        "context_state": context.as_str(),
                                        "error": err,
                                        "pushed_clauses": pushed_clauses,
                                    }),
                                );
                                let _ = orch.session.finish_external_stream(turn_epoch).await;
                                break;
                            }
                        }
                    }
                    _ = &mut total_timeout => {
                        cancel_task.store(true, Ordering::Release);
                        orch.event_logger.log(
                            orch.ws_epoch,
                            "escalation_total_timeout",
                            json!({
                                "turn_id": turn_id,
                                "turn_epoch": turn_epoch,
                                "context_state": context.as_str(),
                                "elapsed_ms": started_at.elapsed().as_millis() as u64,
                                "pushed_clauses": pushed_clauses,
                            }),
                        );
                        let _ = orch.session.finish_external_stream(turn_epoch).await;
                        break;
                    }
                }
            }

            orch.event_logger.log(
                orch.ws_epoch,
                "escalation_stream_done",
                json!({
                    "turn_id": turn_id,
                    "turn_epoch": turn_epoch,
                    "context_state": context.as_str(),
                    "model": cfg.model,
                    "elapsed_ms": started_at.elapsed().as_millis() as u64,
                    "clauses": pushed_clauses,
                    "total_chars": total_chars,
                    "truncated_at_limit": truncated_at_limit,
                    "cancelled": cancel_task.load(Ordering::Acquire),
                }),
            );

            if let Ok(mut guard) = orch.active_escalation.lock()
                && guard.as_ref().is_some_and(|a| a.turn_epoch == turn_epoch)
            {
                *guard = None;
            }
        });

        if let Ok(mut guard) = self.active_escalation.lock()
            && let Some(prev) = guard.replace(ActiveForegroundEscalation {
                turn_epoch,
                cancel_flag,
                abort_handle: handle.abort_handle(),
            })
        {
            prev.cancel_flag.store(true, Ordering::Release);
            prev.abort_handle.abort();
        }
    }

    // -------------------------------------------------------------------------
    // Helpers: clock, user transcript, async Session summary
    // -------------------------------------------------------------------------

    fn update_idle_clock_after_step(&self, out: &LiveP1aChunkOutput) {
        if let Ok(mut c) = self.clock.lock() {
            if out.state == P1aLiveState::Listening && !out.is_speech {
                if c.idle_since.is_none() {
                    c.idle_since = Some(Instant::now());
                }
                c.proactive_speaking_active = false;
            } else {
                c.idle_since = None;
                if out.flush_playback
                    || out.state == P1aLiveState::BargeIn
                    || matches!(
                        out.event.as_deref(),
                        Some("UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP")
                    )
                {
                    c.proactive_speaking_active = false;
                }
            }
        }
    }

    fn clear_pending_idle_asr(&self) {
        if let Ok(mut c) = self.clock.lock() {
            c.pending_idle_asr_since = None;
        }
    }

    async fn record_user_transcript_into(
        &self,
        outgoing: &mut Vec<P1aServerPush>,
        tr: &LiveUserTranscript,
    ) {
        let turn_epoch = self.current_turn_epoch.load(Ordering::Acquire);
        let audio_file = if !tr.skipped
            && let Some(ref pcm_16k) = tr.captured_pcm_16k
        {
            self.flywheel_audio.try_enqueue_user_wav(
                self.ws_epoch,
                tr.turn_id,
                turn_epoch,
                pcm_16k.clone(),
            )
        } else {
            None
        };
        self.event_logger.log_user_asr_with_audio(
            self.ws_epoch,
            turn_epoch,
            tr,
            audio_file.as_deref(),
        );
        if tr.kv_compacted {
            self.maybe_spawn_session_summary().await;
        }
        outgoing.push(P1aServerPush::Message(
            P1aServerMessage::from_user_transcript(tr),
        ));
    }

    async fn maybe_spawn_session_summary(&self) {
        if !self.tool_runtime.summary_coordinator.is_enabled()
            || self.tool_runtime.summary_coordinator.is_in_flight()
        {
            return;
        }
        let Ok(Some((summary_epoch, job))) = self.session.poll_summary_job().await else {
            return;
        };
        let evicted_count = job.evicted_entries.len();
        let pending_tokens = job.pending_tokens;
        let my_epoch = self.ws_epoch;
        let active_ws_epoch = Arc::clone(&self.active_ws_epoch);
        let session = Arc::clone(&self.session);
        let event_logger = Arc::clone(&self.event_logger);
        let _ = self.tool_runtime.summary_coordinator.maybe_spawn_http(
            my_epoch,
            summary_epoch,
            job,
            move |epoch, up_to_seq, res| async move {
                if active_ws_epoch.load(Ordering::Acquire) != my_epoch {
                    return;
                }
                match res {
                    Ok(summary) => {
                        let chars = summary.chars().count();
                        if let Ok(true) = session
                            .apply_session_summary(epoch, up_to_seq, summary)
                            .await
                        {
                            event_logger.log(
                                my_epoch,
                                "session_summary_updated",
                                json!({
                                    "summary_epoch": epoch,
                                    "up_to_seq": up_to_seq,
                                    "evicted_count": evicted_count,
                                    "pending_tokens": pending_tokens,
                                    "summary_chars": chars,
                                }),
                            );
                        }
                    }
                    Err(err) => {
                        event_logger.log(
                            my_epoch,
                            "session_summary_failed",
                            json!({
                                "summary_epoch": epoch,
                                "error": err.to_string(),
                            }),
                        );
                    }
                }
            },
        );
    }
}

fn is_escalation_sse_parse_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("invalid json")
        || lower.contains("invalidjson")
        || lower.contains("parse")
        || lower.contains("escalation_stream_read_error")
}

fn push_chunk_output(outgoing: &mut Vec<P1aServerPush>, out: &LiveP1aChunkOutput) {
    outgoing.push(P1aServerPush::Message(P1aServerMessage::from_chunk_output(
        out,
    )));
    if let Some(ref pcm_24k) = out.audio_pcm_24k
        && !pcm_24k.is_empty()
    {
        outgoing.push(P1aServerPush::AudioPcm24k(pcm_24k.clone()));
    }
}

fn default_cancel_task_ack(task_id: String) -> P1aServerMessage {
    P1aServerMessage::BackgroundTaskEvent {
        task_id,
        tool_name: None,
        status: AsyncTaskStatus::Cancelled,
        elapsed_ms: Some(0),
        summary: Some("task cancellation acknowledged".into()),
        error: None,
        queued_for_announcement: false,
    }
}

fn default_confirm_tool_ack(call_id: String, approved: bool) -> P1aServerMessage {
    P1aServerMessage::ToolCallEvent {
        call_id,
        tool_name: String::new(),
        mode: ToolExecMode::Foreground,
        side_effect: ToolSideEffect::Mutating,
        status: if approved {
            AsyncTaskStatus::Running
        } else {
            AsyncTaskStatus::Cancelled
        },
        turn_epoch: None,
        task_id: None,
        elapsed_ms: Some(0),
        summary: Some(if approved {
            "tool confirmation approved".into()
        } else {
            "tool confirmation rejected".into()
        }),
        error: None,
        awaiting_confirmation: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        background_tasks::{BackendDelegationConfig, BackgroundTaskHub},
        clause_audio::{ClauseAudioConfig, SpeakMode},
        live_mic::{LiveHistoryEntry, LiveMicConditionerConfig},
        live_session::LiveP1aSession,
        model_escalation::{EscalationStreamProvider, ModelEscalationConfig},
        p1a_gate::P1aGateConfigV2,
        p1a_server::WorkerP1aSessionPort,
        p1a_stepper::{
            DirectProbGateScorer, InMemoryP1aFrontModel, ScriptedChunkSignal, ScriptedSpeakStep,
            ScriptedUtterance,
        },
        protocol::AUDIO_IN_SAMPLE_RATE,
        tool_router::{ESCALATE_FOREGROUND_CHOICE, StaticToolRouter},
        tool_runtime::{AsyncToolExecutor, FillerAudioCache, ToolRegistry, ToolSpec},
    };

    type CapturedCancelFlags = Arc<Mutex<Vec<(u64, Arc<AtomicBool>)>>>;
    type CapturedRouteHistories = Arc<Mutex<Vec<(bool, Vec<String>)>>>;

    fn orch_gate_cfg() -> P1aGateConfigV2 {
        P1aGateConfigV2 {
            speak_confirm_chunks: 1,
            speak_min_speech_chunks: 2,
            barge_min_speaking_chunks: 1,
            barge_confirm_chunks: 1,
            barge_min_snr_db: 4.0,
            tau_barge: 0.60,
            ..P1aGateConfigV2::default()
        }
    }

    fn sil_pcm() -> Vec<f32> {
        vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK]
    }

    fn voiced_pcm() -> Vec<f32> {
        (0..AUDIO_IN_SAMPLES_PER_CHUNK)
            .map(|i| {
                let t = (i as f32) / (AUDIO_IN_SAMPLE_RATE as f32);
                0.30 * (2.0 * std::f32::consts::PI * (240.0 + 420.0 * t) * t).sin()
            })
            .collect()
    }

    fn push_turn_onset_signals(signals: &mut Vec<ScriptedChunkSignal>, with_initial_sil: bool) {
        if with_initial_sil {
            signals.push(ScriptedChunkSignal::default());
            signals.push(ScriptedChunkSignal::default());
        }
        signals.push(ScriptedChunkSignal::default());
        signals.push(ScriptedChunkSignal::default());
        signals.push(ScriptedChunkSignal {
            p_bc: 0.04,
            p_spk: 0.94,
            p_barge: 0.0,
        });
    }

    async fn feed_turn_onset(
        orch: &Arc<TurnOrchestrator>,
        with_initial_sil: bool,
    ) -> Vec<P1aServerPush> {
        let sil = sil_pcm();
        let voiced = voiced_pcm();
        if with_initial_sil {
            let _ = orch.handle_audio_chunk(sil.clone(), true).await;
            let _ = orch.handle_audio_chunk(sil.clone(), true).await;
        }
        let _ = orch.handle_audio_chunk(voiced.clone(), true).await;
        let _ = orch.handle_audio_chunk(voiced, true).await;
        orch.handle_audio_chunk(sil, true).await
    }

    fn spawn_real_orch_port(
        front: InMemoryP1aFrontModel,
        pre_speak_intercept: bool,
    ) -> Arc<WorkerP1aSessionPort> {
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(orch_gate_cfg()),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .expect("build real LiveP1aSession");
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        live.set_pre_speak_intercept(pre_speak_intercept);
        Arc::new(WorkerP1aSessionPort::spawn(live).expect("spawn worker"))
    }

    struct ScriptedEscalationProvider {
        cfg: ModelEscalationConfig,
        cancel_flags: CapturedCancelFlags,
        late_clause_delay_ms: u64,
    }

    impl EscalationStreamProvider for ScriptedEscalationProvider {
        fn config(&self) -> &ModelEscalationConfig {
            &self.cfg
        }

        fn start_stream(
            &self,
            request: EscalationRequest,
            cancel_flag: Arc<AtomicBool>,
        ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
            self.cancel_flags
                .lock()
                .unwrap()
                .push((request.turn_epoch, Arc::clone(&cancel_flag)));
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            let delay_ms = self.late_clause_delay_ms;
            tokio::spawn(async move {
                let _ = tx.send(EscalationStreamEvent::Clause(format!(
                    "升级首句({})。",
                    request.turn_epoch
                )));
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                let _ = tx.send(EscalationStreamEvent::Clause(format!(
                    "迟到分句({})不应入队。",
                    request.turn_epoch
                )));
                let _ = tx.send(EscalationStreamEvent::Done {
                    total_chars: 24,
                    truncated_at_limit: false,
                });
            });
            rx
        }
    }

    /// Deterministic regression test verifying through real `LiveP1aSession` + `WorkerP1aSessionPort`:
    /// 1. In-flight `Model escalation` interrupted by barge-in strictly increments `turn_epoch`
    ///    ONCE (no double increment between orchestrator and session), flips `cancel_flag=true`,
    ///    and fences out late clauses;
    /// 2. In-flight slow `Foreground tool call` interrupted by barge-in during filler playback is
    ///    aborted atomically, records the G1 cancelled `<tool_response>`, and drops its late result;
    /// 3. An already-dispatched `Backend delegation` survives ordinary voice barge-ins and
    ///    delivers its `Pending announcement` on the next idle window.
    #[tokio::test]
    async fn concurrent_escalation_and_foreground_tool_barge_in_bumps_epoch_once_and_preserves_backend_delegation()
     {
        let mut signals = Vec::new();
        // Turn 1 (epoch=1): PRE_SPEAK_ROUTE_ONSET -> bg_research (1-chunk ack -> Listening)
        push_turn_onset_signals(&mut signals, true);
        // Turn 2 (epoch=2): PRE_SPEAK_ROUTE_ONSET -> Model escalation (2 chunks/clause)
        push_turn_onset_signals(&mut signals, false);
        // Barge-in #1 (epoch=3): YIELD_BARGE_IN mid-clause-1
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.96,
        });
        // Turn 3 (epoch=4): PRE_SPEAK_ROUTE_ONSET -> slow_fg_lookup (filler plays at 30ms)
        push_turn_onset_signals(&mut signals, false);
        // Barge-in #2 (epoch=5): YIELD_BARGE_IN during filler playback!
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.96,
        });
        // Idle listening chunk before announcement
        signals.push(ScriptedChunkSignal::default());

        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                // Turn 1 immediate bg_research ack (1 chunk -> EOS -> Listening)
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "好的，我放后台调研。",
                    2,
                    true,
                )]),
                // Final proactive announcement utterance after idle window
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk(
                    "后台调研已完成，结论是零漂移。",
                    2,
                    true,
                )]),
            ],
        );
        front.set_external_chunks_per_clause(2);
        front.set_asr_transcripts([
            "帮我在后台调研架构",
            "帮我做个深度升级推理",
            "顺便查一下状态",
        ]);

        let port = spawn_real_orch_port(front, true);
        let bg_hub = Arc::new(BackgroundTaskHub::new(BackendDelegationConfig::default()));
        port.attach_pending_announcements(bg_hub.announcements().clone());

        let bg_completed = Arc::new(AtomicBool::new(false));
        let bg_completed_tool = Arc::clone(&bg_completed);
        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(AsyncToolExecutor::new(
            ToolSpec {
                name: "bg_research".into(),
                description: "耗时后台调研任务".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Background,
            },
            move |_| {
                let done = Arc::clone(&bg_completed_tool);
                async move {
                    tokio::time::sleep(Duration::from_millis(220)).await;
                    done.store(true, Ordering::Release);
                    Ok("后台调研已完成，结论是零漂移。".to_string())
                }
            },
        )));
        registry.register(Arc::new(AsyncToolExecutor::new(
            ToolSpec {
                name: "slow_fg_lookup".into(),
                description: "耗时前台工具".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |_| async move {
                tokio::time::sleep(Duration::from_millis(240)).await;
                Ok("过期前台工具结果不应播报".to_string())
            },
        )));

        let cancel_flags = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(ScriptedEscalationProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: false,
                ..ModelEscalationConfig::default()
            },
            cancel_flags: Arc::clone(&cancel_flags),
            late_clause_delay_ms: 120,
        });
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |req| {
                if req.user_text.contains("升级") {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: true,
                        raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                        confidence: 0.99,
                        probabilities: BTreeMap::new(),
                        latency_ms: 5.0,
                        fallback_reason: None,
                    }
                } else if req.user_text.contains("后台") {
                    ToolRouteDecision {
                        selected_tool: Some("bg_research".into()),
                        escalate_foreground: false,
                        raw_choice: "tool:bg_research".into(),
                        confidence: 0.99,
                        probabilities: BTreeMap::new(),
                        latency_ms: 5.0,
                        fallback_reason: None,
                    }
                } else {
                    ToolRouteDecision {
                        selected_tool: Some("slow_fg_lookup".into()),
                        escalate_foreground: false,
                        raw_choice: "tool:slow_fg_lookup".into(),
                        confidence: 0.99,
                        probabilities: BTreeMap::new(),
                        latency_ms: 5.0,
                        fallback_reason: None,
                    }
                }
            },
        ));

        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            tool_router: router,
            escalation_provider: provider,
            filler_cache: Arc::new(FillerAudioCache::from_i16_clips(vec![vec![555i16; 3840]])),
            filler_grace_ms: 30,
            confirmation_timeout: Duration::from_secs(30),
            background_hub: Arc::clone(&bg_hub),
            announcement_idle_ms: crate::background_tasks::PROACTIVE_ANNOUNCEMENT_IDLE_MS,
            ..P1aToolRuntimeHandle::default()
        };

        let (push_tx, mut push_rx) = tokio_mpsc::unbounded_channel();
        let active_ws_epoch = Arc::new(AtomicU64::new(1));
        let orch = TurnOrchestrator::new(
            1,
            active_ws_epoch,
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(FlywheelAudioRecorder::disabled()),
            push_tx,
        );

        // Turn 1 (epoch=1): dispatch a Backend delegation (`bg_research`).
        let _ = feed_turn_onset(&orch, true).await;
        assert_eq!(orch.current_turn_epoch(), 1);
        assert_eq!(bg_hub.running_count(), 1);

        // Turn 2 (epoch=2): start foreground Model escalation.
        let _ = feed_turn_onset(&orch, false).await;
        assert_eq!(orch.current_turn_epoch(), 2);

        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(cancel_flags.lock().unwrap().len(), 1);
        assert!(!cancel_flags.lock().unwrap()[0].1.load(Ordering::Acquire));

        // Barge-in #1: MUST advance turn_epoch strictly ONCE (2 -> 3) and flip cancel_flag=true!
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        assert_eq!(
            orch.current_turn_epoch(),
            3,
            "barge-in must advance orchestrator turn_epoch strictly once (2 -> 3)"
        );
        assert!(
            cancel_flags.lock().unwrap()[0].1.load(Ordering::Acquire),
            "escalation cancel_flag must flip immediately on barge-in"
        );
        // Stale escalation clause (epoch=2) is rejected by real LiveP1aSession epoch=3 fence!
        assert!(
            !port
                .push_external_clause(2, "越栏分句".into())
                .await
                .unwrap(),
            "stale turn_epoch external clause must be rejected"
        );

        // Turn 3 (epoch=4): trigger slow_fg_lookup; wait for filler (30ms) so session enters Filler speaking.
        let _ = feed_turn_onset(&orch, false).await;
        assert_eq!(orch.current_turn_epoch(), 4);
        tokio::time::sleep(Duration::from_millis(60)).await;
        while push_rx.try_recv().is_ok() {}

        // Barge-in #2 (epoch=5): YIELD_BARGE_IN during filler aborts slow_fg_lookup atomically!
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        assert_eq!(
            orch.current_turn_epoch(),
            5,
            "filler barge-in must advance turn_epoch strictly once (4 -> 5)"
        );

        let mut saw_fg_cancelled = false;
        let mut saw_late_fg_completed = false;
        while let Ok(ev) = push_rx.try_recv() {
            if let P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                tool_name, status, ..
            }) = ev
                && tool_name == "slow_fg_lookup"
            {
                if status == AsyncTaskStatus::Cancelled {
                    saw_fg_cancelled = true;
                } else if status == AsyncTaskStatus::Completed {
                    saw_late_fg_completed = true;
                }
            }
        }
        assert!(
            saw_fg_cancelled,
            "expected Cancelled ToolCallEvent for slow_fg_lookup"
        );

        // Wait past late escalation clause, slow_fg_lookup (240ms), and bg_research (220ms).
        tokio::time::sleep(Duration::from_millis(280)).await;
        while let Ok(ev) = push_rx.try_recv() {
            if let P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                tool_name,
                status: AsyncTaskStatus::Completed,
                ..
            }) = ev
                && tool_name == "slow_fg_lookup"
            {
                saw_late_fg_completed = true;
            }
        }
        assert!(
            !saw_late_fg_completed,
            "stale foreground tool must never emit Completed after barge-in"
        );

        let ctx = port.recent_conversation_context(16).await.unwrap();
        assert!(
            ctx.recent_entries.iter().any(|e| matches!(
                e,
                LiveHistoryEntry::ToolInteraction {
                    tool_call_xml,
                    tool_response_text,
                    final_assistant_text: None,
                    ..
                } if tool_call_xml.contains("slow_fg_lookup")
                    && tool_response_text == CANCELLED_BARGE_IN_TOOL_RESPONSE
            )),
            "expected G1 cancelled ToolInteraction in real LiveTextHistory: {:?}",
            ctx.recent_entries
        );
        assert!(
            !ctx.recent_entries.iter().any(|e| matches!(
                e,
                LiveHistoryEntry::Qa { assistant_text, .. } if assistant_text.contains("迟到分句")
            )),
            "late escalation clause after barge-in must never enter LiveTextHistory"
        );

        // Backend delegation MUST have survived BOTH barge-ins and queued its announcement!
        assert!(
            bg_completed.load(Ordering::Acquire),
            "ordinary voice barge-in must NOT cancel dispatched Backend delegation"
        );
        assert_eq!(bg_hub.pending_announcement_count(), 1);
        // Step one silent Listening chunk so session leaves speech state before idle announcement.
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;
        let ann_out = orch.on_announcement_idle_timeout().await;
        assert!(
            ann_out.iter().any(|p| matches!(
                p,
                P1aServerPush::Message(P1aServerMessage::Telemetry { text_delta, .. })
                    if text_delta.contains("后台调研已完成")
            )),
            "surviving Backend delegation must announce via on_announcement_idle_timeout"
        );

        orch.shutdown();
    }

    /// Verifies through real `LiveP1aSession` + `WorkerP1aSessionPort` that alternating
    /// `Model escalation` <-> `Foreground tool call` barge-ins keep `turn_epoch` strictly +1 per
    /// step without drift, reject stale `ConfirmTool` approvals, and pass
    /// `recent_conversation_context` (including `Session summary`) to both `UnifiedPreSpeak` and
    /// `PostArbitrate` routing paths.
    #[tokio::test]
    async fn alternating_barge_ins_maintain_monotonic_epoch_and_unified_context_with_session_summary()
     {
        let mut signals = Vec::new();
        // Step 1 (epoch=1): UnifiedPreSpeak -> Model escalation
        push_turn_onset_signals(&mut signals, true);
        // Step 2 (epoch=2): Barge-in #1
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.96,
        });
        // Step 3 (epoch=3): UnifiedPreSpeak -> mut_delete (AwaitingConfirmation)
        push_turn_onset_signals(&mut signals, false);
        // Step 4 (epoch=4): New turn while awaiting confirmation (cancels confirmation & escalates)
        push_turn_onset_signals(&mut signals, false);
        // Step 5 (epoch=5): Barge-in #2 during second Model escalation
        signals.push(ScriptedChunkSignal {
            p_bc: 0.0,
            p_spk: 0.0,
            p_barge: 0.96,
        });

        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                // Seed turn 0 via speak_direct_for_suppressed_tool
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("你好小明", 2, true)]),
            ],
        );
        front.set_external_chunks_per_clause(2);
        front.set_asr_transcripts(["解释一下共识算法", "帮我删掉旧记录", "再解释一遍 Raft"]);

        let port = spawn_real_orch_port(front, true);
        // Seed one real QA turn into LiveTextHistory and apply a rolling Session summary.
        let seeded = port
            .speak_direct_for_suppressed_tool(0, "我叫小明".into())
            .await
            .unwrap();
        assert!(seeded.is_some());
        assert!(
            port.apply_session_summary(0, 1, "用户小明正在研究全双工语音路由。".into())
                .await
                .unwrap()
        );

        let seen_histories: CapturedRouteHistories = Arc::new(Mutex::new(Vec::new()));
        let seen_histories_router = Arc::clone(&seen_histories);

        let mut registry = ToolRegistry::with_builtins();
        registry.register(Arc::new(AsyncToolExecutor::new(
            ToolSpec {
                name: "mut_delete".into(),
                description: "需要确认的变更工具".into(),
                parameters_schema: json!({"type": "object"}),
                side_effect: ToolSideEffect::Mutating,
                mode: ToolExecMode::Foreground,
            },
            |_| async move { Ok("deleted".into()) },
        )));

        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            move |req| {
                seen_histories_router
                    .lock()
                    .unwrap()
                    .push((req.unified_mode, req.recent_history.clone()));
                if req.user_text.contains("删掉") {
                    ToolRouteDecision {
                        selected_tool: Some("mut_delete".into()),
                        escalate_foreground: false,
                        raw_choice: "tool:mut_delete".into(),
                        confidence: 0.98,
                        probabilities: BTreeMap::new(),
                        latency_ms: 4.0,
                        fallback_reason: None,
                    }
                } else {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: true,
                        raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                        confidence: 0.98,
                        probabilities: BTreeMap::new(),
                        latency_ms: 4.0,
                        fallback_reason: None,
                    }
                }
            },
        ));
        let cancel_flags = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(ScriptedEscalationProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: false,
                ..ModelEscalationConfig::default()
            },
            cancel_flags: Arc::clone(&cancel_flags),
            late_clause_delay_ms: 200,
        });

        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(registry),
            tool_router: router,
            escalation_provider: provider,
            ..P1aToolRuntimeHandle::default()
        };
        let (push_tx, mut push_rx) = tokio_mpsc::unbounded_channel();
        let orch = TurnOrchestrator::new(
            1,
            Arc::new(AtomicU64::new(1)),
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(FlywheelAudioRecorder::disabled()),
            push_tx,
        );

        // Step 1 (epoch=1): UnifiedPreSpeak -> Model escalation
        let _ = feed_turn_onset(&orch, true).await;
        assert_eq!(orch.current_turn_epoch(), 1);
        tokio::time::sleep(Duration::from_millis(20)).await;

        // Step 2 (epoch=2): Barge-in #1
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        assert_eq!(orch.current_turn_epoch(), 2);

        // Step 3 (epoch=3): Mutating foreground tool (AwaitingConfirmation)
        let step3_out = feed_turn_onset(&orch, false).await;
        assert_eq!(orch.current_turn_epoch(), 3);
        let mut pending_call_id = None;
        for p in step3_out {
            if let P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::AwaitingConfirmation,
                ..
            }) = p
            {
                pending_call_id = Some(call_id);
            }
        }
        while let Ok(p) = push_rx.try_recv() {
            if let P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::AwaitingConfirmation,
                ..
            }) = p
            {
                pending_call_id = Some(call_id);
            }
        }
        let pending_call_id = pending_call_id.expect("expected AwaitingConfirmation call_id");

        // Step 4 (epoch=4): User starts a new turn (Model escalation) -> supersedes pending confirmation!
        let _ = feed_turn_onset(&orch, false).await;
        assert_eq!(orch.current_turn_epoch(), 4);
        tokio::time::sleep(Duration::from_millis(20)).await;

        // Late ConfirmTool for epoch=3 must NOT execute the mutating tool!
        let confirm_out = orch
            .handle_control(P1aClientControl::ConfirmTool {
                call_id: pending_call_id.clone(),
                approved: true,
            })
            .await;
        assert!(
            confirm_out.iter().any(|p| matches!(
                p,
                P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                    call_id,
                    status: AsyncTaskStatus::Cancelled,
                    ..
                }) if call_id == &pending_call_id
            )),
            "late confirmation for stale epoch must be cancelled cleanly: {confirm_out:?}"
        );

        // Step 5 (epoch=5): Barge-in #2 during second Model escalation
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        assert_eq!(orch.current_turn_epoch(), 5);

        // Verify all route calls read shared `recent_conversation_context` containing Session summary + near window!
        let captured = seen_histories.lock().unwrap();
        assert_eq!(captured.len(), 3);
        for (idx, (_, hist)) in captured.iter().enumerate() {
            assert!(
                hist.iter()
                    .any(|s| s.contains("Summary:") && s.contains("全双工语音路由")),
                "route call {idx} missing Session summary in recent_history: {hist:?}"
            );
            assert!(
                hist.iter().any(|s| s.contains("我叫小明")),
                "route call {idx} missing near-window turn in recent_history: {hist:?}"
            );
        }

        orch.shutdown();
    }

    #[tokio::test]
    async fn urgent_followup_context_skips_thinking_filler_and_forwards_context_to_escalation() {
        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        let mut front = InMemoryP1aFrontModel::new(signals, Vec::new());
        front.set_external_chunks_per_clause(1);
        front.set_asr_transcripts(["不对，直接说重点"]);
        let port = spawn_real_orch_port(front, true);
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |_| ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                confidence: 0.99,
                probabilities: BTreeMap::new(),
                latency_ms: 2.0,
                fallback_reason: None,
            },
        ));

        struct RecordingEscalationProvider {
            cfg: ModelEscalationConfig,
            seen_requests: Arc<Mutex<Vec<EscalationRequest>>>,
        }
        impl EscalationStreamProvider for RecordingEscalationProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }
            fn start_stream(
                &self,
                request: EscalationRequest,
                _cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                self.seen_requests.lock().unwrap().push(request);
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    // Delay longer than filler_grace_ms (20 ms) so filler WOULD fire if not skipped.
                    tokio::time::sleep(Duration::from_millis(65)).await;
                    let _ = tx.send(EscalationStreamEvent::Clause("重点就是直接看配置。".into()));
                    let _ = tx.send(EscalationStreamEvent::Done {
                        total_chars: 10,
                        truncated_at_limit: false,
                    });
                });
                rx
            }
        }

        let seen_requests = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(RecordingEscalationProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: true,
                filler_grace_ms: 20,
                first_clause_timeout_ms: 2_000,
                total_timeout_ms: 5_000,
                ..ModelEscalationConfig::default()
            },
            seen_requests: Arc::clone(&seen_requests),
        });

        let tool_runtime = P1aToolRuntimeHandle {
            tool_router: router,
            escalation_provider: provider,
            filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
                vec![vec![111i16; 320]],
                vec![
                    vec![1_000i16; 320],
                    vec![2_000i16; 320],
                    vec![3_000i16; 320],
                    vec![4_000i16; 320],
                ],
            )),
            ..P1aToolRuntimeHandle::default()
        };
        let (push_tx, mut push_rx) = tokio_mpsc::unbounded_channel();
        let orch = TurnOrchestrator::new(
            1,
            Arc::new(AtomicU64::new(1)),
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(FlywheelAudioRecorder::disabled()),
            push_tx,
        );

        let _ = feed_turn_onset(&orch, true).await;
        tokio::time::sleep(Duration::from_millis(120)).await;

        let mut saw_filler_i16 = false;
        let mut saw_ext_onset = false;
        while let Ok(item) = push_rx.try_recv() {
            match item {
                P1aServerPush::AudioPcm24kI16(_) => saw_filler_i16 = true,
                P1aServerPush::Message(P1aServerMessage::Telemetry { event, .. })
                    if event.as_deref() == Some("EXTERNAL_SPEAK_ONSET") =>
                {
                    saw_ext_onset = true;
                }
                _ => {}
            }
        }
        assert!(
            !saw_filler_i16,
            "UrgentFollowUp must skip thinking filler even when 1st clause exceeds filler_grace_ms"
        );
        assert!(saw_ext_onset, "expected EXTERNAL_SPEAK_ONSET after wait");

        let reqs = seen_requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].context, ConversationContext::UrgentFollowUp);
        orch.shutdown();
    }

    #[tokio::test]
    async fn l1_flywheel_captures_cross_turn_keys_filler_config_escalation_and_bidirectional_wavs()
    {
        use crate::p1a_event_log::resolve_flywheel_paths;

        let flywheel_dir = std::env::temp_dir().join(format!(
            "lfm3_duplex_orch_flywheel_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&flywheel_dir);
        let (log_file, route_file, audio_dir) =
            resolve_flywheel_paths(Some(&flywheel_dir), None, None, false);

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        // 1 extra silent chunk after escalation onset to drain EOS & flush asst WAV.
        signals.push(ScriptedChunkSignal::default());

        let mut front = InMemoryP1aFrontModel::new(signals, Vec::new());
        front.set_external_chunks_per_clause(1);
        front.set_asr_transcripts(["解释一下 Rust 异步并发原理"]);
        let port = spawn_real_orch_port(front, true);

        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |_| ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                confidence: 0.97,
                probabilities: BTreeMap::new(),
                latency_ms: 3.0,
                fallback_reason: None,
            },
        ));

        struct DelayedEscalationProvider {
            cfg: ModelEscalationConfig,
        }
        impl EscalationStreamProvider for DelayedEscalationProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }
            fn start_stream(
                &self,
                _request: EscalationRequest,
                _cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(55)).await;
                    let _ = tx.send(EscalationStreamEvent::Clause(
                        "核心是无栈协程加事件轮询。".into(),
                    ));
                    let _ = tx.send(EscalationStreamEvent::Clause("这样零额外线程开销。".into()));
                    let _ = tx.send(EscalationStreamEvent::Done {
                        total_chars: 22,
                        truncated_at_limit: false,
                    });
                });
                rx
            }
        }

        let provider = Arc::new(DelayedEscalationProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: true,
                filler_grace_ms: 15,
                first_clause_timeout_ms: 2_000,
                total_timeout_ms: 5_000,
                ..ModelEscalationConfig::default()
            },
        });
        let tool_runtime = P1aToolRuntimeHandle {
            tool_router: router,
            escalation_provider: provider,
            filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips(
                vec![vec![111i16; 320]],
                vec![
                    vec![1_000i16; 320],
                    vec![2_000i16; 320],
                    vec![3_000i16; 320],
                    vec![4_000i16; 320],
                ],
            )),
            ..P1aToolRuntimeHandle::default()
        };

        let event_logger = Arc::new(EventLogger::open(log_file.clone()).unwrap());
        let route_dumper = Arc::new(EventLogger::open(route_file.clone()).unwrap());
        let flywheel_audio = Arc::new(FlywheelAudioRecorder::open(audio_dir.clone(), 16).unwrap());
        let (push_tx, _push_rx) = tokio_mpsc::unbounded_channel();
        let orch = TurnOrchestrator::new(
            1,
            Arc::new(AtomicU64::new(1)),
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::clone(&event_logger),
            Arc::clone(&route_dumper),
            Arc::clone(&flywheel_audio),
            push_tx,
        );

        // 1. Runtime WS Config update logs `config_updated`.
        let _ = orch
            .handle_control(P1aClientControl::Config {
                audio_temperature: Some(0.5),
            })
            .await;

        // 2. Analytical escalation turn fires thinking filler -> escalation onset -> EOS.
        let _ = feed_turn_onset(&orch, true).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;

        orch.shutdown();
        flywheel_audio.finish_and_join();

        let raw = std::fs::read_to_string(log_file.unwrap()).unwrap();
        let events: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .collect();

        assert!(
            events
                .iter()
                .any(|e| e["event"] == "config_updated" && e["data"]["audio_temperature"] == 0.5),
            "expected config_updated event: {events:?}"
        );
        let route_ev = events
            .iter()
            .find(|e| e["event"] == "unified_route_trace")
            .expect("unified_route_trace");
        assert_eq!(route_ev["data"]["context_state"], "analytical");

        let filler_ev = events
            .iter()
            .find(|e| e["event"] == "filler_emit")
            .expect("filler_emit");
        assert_eq!(filler_ev["data"]["turn_id"], 1);
        assert_eq!(filler_ev["data"]["turn_epoch"], 1);
        assert_eq!(filler_ev["data"]["filler_kind"], "thinking");
        assert_eq!(filler_ev["data"]["context_state"], "analytical");

        for ev_name in [
            "escalation_thinking_filler",
            "escalation_speak_onset",
            "escalation_stream_done",
        ] {
            let ev = events
                .iter()
                .find(|e| e["event"] == ev_name)
                .unwrap_or_else(|| panic!("missing {ev_name}"));
            assert_eq!(
                ev["data"]["turn_id"], 1,
                "{ev_name} missing turn_id: {ev:?}"
            );
            assert_eq!(ev["data"]["turn_epoch"], 1);
        }

        let user_asr = events
            .iter()
            .find(|e| e["event"] == "user_asr")
            .expect("user_asr");
        let user_wav_rel = user_asr["data"]["audio_file"]
            .as_str()
            .expect("user_asr audio_file");
        assert_eq!(user_wav_rel, "audio/ws1_turn1_ep1_user.wav");

        let speak_done = events
            .iter()
            .find(|e| e["event"] == "speak_done")
            .expect("speak_done");
        assert_eq!(speak_done["data"]["turn_epoch"], 1);
        assert_eq!(speak_done["data"]["response_source"], "model_escalation");
        let asst_wav_rel = speak_done["data"]["audio_file"]
            .as_str()
            .expect("speak_done audio_file");
        assert_eq!(asst_wav_rel, "audio/ws1_turn1_ep1_asst.wav");

        // Verify both bidirectional WAV files exist and have valid RIFF headers.
        let user_wav = std::fs::read(flywheel_dir.join(user_wav_rel)).unwrap();
        let asst_wav = std::fs::read(flywheel_dir.join(asst_wav_rel)).unwrap();
        assert_eq!(&user_wav[0..4], b"RIFF");
        assert_eq!(&asst_wav[0..4], b"RIFF");
        assert!(
            std::fs::read_to_string(route_file.unwrap())
                .unwrap()
                .contains("\"context_state\":\"analytical\"")
        );

        let _ = std::fs::remove_dir_all(&flywheel_dir);
    }

    #[tokio::test]
    async fn turn_orchestrator_with_custom_harness_applies_context_lexicon_and_filler_phrases() {
        let custom_harness = Arc::new(
            ExecutionHarness::from_json_str(
                r#"{
                    "model_escalation": {
                        "context_classifier": {
                            "analytical_zh_cues": ["超导量子"]
                        }
                    },
                    "fillers": {
                        "thinking_phrases": ["软垫一", "软垫二", "定制思考一", "定制思考二"]
                    }
                }"#,
            )
            .expect("custom harness"),
        );

        let mut signals = Vec::new();
        push_turn_onset_signals(&mut signals, true);
        signals.push(ScriptedChunkSignal::default());
        let mut front = InMemoryP1aFrontModel::new(signals, Vec::new());
        front.set_external_chunks_per_clause(1);
        front.set_asr_transcripts(["讲一下超导量子"]);
        let port = spawn_real_orch_port(front, true);
        let (push_tx, _push_rx) = tokio_mpsc::unbounded_channel();
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            |_| ToolRouteDecision {
                selected_tool: None,
                escalate_foreground: true,
                raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                confidence: 0.94,
                probabilities: BTreeMap::new(),
                latency_ms: 5.0,
                fallback_reason: None,
            },
        ));
        struct CustomHarnessEscProvider {
            cfg: ModelEscalationConfig,
        }
        impl EscalationStreamProvider for CustomHarnessEscProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }
            fn start_stream(
                &self,
                _request: EscalationRequest,
                _cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(55)).await;
                    let _ = tx.send(EscalationStreamEvent::Clause("超导量子是前沿方向。".into()));
                    let _ = tx.send(EscalationStreamEvent::Done {
                        total_chars: 10,
                        truncated_at_limit: false,
                    });
                });
                rx
            }
        }
        let esc = Arc::new(CustomHarnessEscProvider {
            cfg: ModelEscalationConfig {
                model: "auto/deepseek-flash".into(),
                filler_enabled: true,
                filler_grace_ms: 15,
                first_clause_timeout_ms: 2_000,
                total_timeout_ms: 5_000,
                ..ModelEscalationConfig::default()
            },
        });
        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(ToolRegistry::with_builtins()),
            tool_router: router,
            escalation_provider: esc,
            filler_cache: Arc::new(FillerAudioCache::from_tool_and_thinking_clips_with_harness(
                vec![vec![111i16; 3840]],
                vec![
                    vec![201i16; 3840],
                    vec![202i16; 3840],
                    vec![203i16; 3840],
                    vec![204i16; 3840],
                ],
                &custom_harness,
            )),
            ..P1aToolRuntimeHandle::default()
        };

        let log_path =
            std::env::temp_dir().join(format!("lfm3_orch_harness_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&log_path);
        let event_logger = Arc::new(
            EventLogger::open_with_harness(Some(log_path.clone()), Arc::clone(&custom_harness))
                .unwrap(),
        );
        let route_dumper = Arc::new(EventLogger::open(None).unwrap());
        let flywheel_audio = Arc::new(FlywheelAudioRecorder::disabled());

        let orch = TurnOrchestrator::new_with_harness(
            1,
            Arc::new(AtomicU64::new(1)),
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::clone(&event_logger),
            Arc::clone(&route_dumper),
            Arc::clone(&flywheel_audio),
            Arc::clone(&custom_harness),
            push_tx,
        );
        assert_eq!(orch.harness().fingerprint(), custom_harness.fingerprint());

        let _ = feed_turn_onset(&orch, true).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;
        orch.shutdown();

        let raw = std::fs::read_to_string(&log_path).unwrap();
        let events: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .collect();
        let route_ev = events
            .iter()
            .find(|e| e["event"] == "unified_route_trace")
            .expect("unified_route_trace");
        assert_eq!(route_ev["data"]["context_state"], "analytical");
        let filler_ev = events
            .iter()
            .find(|e| e["event"] == "filler_emit")
            .expect("filler_emit");
        assert_eq!(filler_ev["data"]["phrase_text"], "定制思考一");
        let _ = std::fs::remove_file(&log_path);
    }

    #[tokio::test]
    async fn client_telemetry_and_timr_interface_mismatches_log_structured_privacy_safe_events() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_orch_wave0c_timr_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);
        let event_logger = Arc::new(EventLogger::open(Some(log_path.clone())).unwrap());
        let route_dumper = Arc::new(EventLogger::open(None).unwrap());
        let flywheel_audio = Arc::new(FlywheelAudioRecorder::disabled());

        // Scripted front model with 3 turns:
        // Turn 1: UnifiedPreSpeak router returns invalid JSON fallback -> ToolRouterParseError
        // Turn 2: UnifiedPreSpeak escalates to Magpie SSE emitting ParseError + valid clause -> MagpieSseParseError
        // Turn 3: UnifiedPreSpeak routes to unregistered tool -> UnknownToolName
        let mut signals = vec![ScriptedChunkSignal::default(); 24];
        for idx in [1, 5, 9] {
            signals[idx] = ScriptedChunkSignal {
                p_bc: 0.0,
                p_spk: 0.92,
                p_barge: 0.0,
            };
        }
        let mut front = InMemoryP1aFrontModel::new(
            signals,
            [
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("兜底回复一。", 2, true)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("兜底回复二。", 2, true)]),
                ScriptedUtterance::from_steps([ScriptedSpeakStep::chunk("兜底回复三。", 2, true)]),
            ],
        );
        front.set_asr_transcripts([
            "秘密口令ALPHA路由测试",
            "秘密口令BETA升级流测试",
            "秘密口令GAMMA未知工具",
        ]);
        let mut live = LiveP1aSession::with_parts(
            front,
            DirectProbGateScorer::new(orch_gate_cfg()),
            SpeakMode::ClauseAudio,
            ClauseAudioConfig::default(),
            42,
            0.4,
        )
        .unwrap();
        live.set_live_mic_conditioner_config(LiveMicConditionerConfig {
            enabled: false,
            ..LiveMicConditionerConfig::default()
        });
        live.set_pre_speak_intercept(true);
        let port = Arc::new(WorkerP1aSessionPort::spawn(live).unwrap());
        let (push_tx, _push_rx) = tokio_mpsc::unbounded_channel::<P1aServerPush>();

        let call_seq = Arc::new(AtomicU64::new(0));
        let call_seq_r = Arc::clone(&call_seq);
        let router = Arc::new(StaticToolRouter::new(
            ToolRoutingMode::UnifiedPreSpeak,
            move |_req| {
                let n = call_seq_r.fetch_add(1, Ordering::AcqRel);
                match n {
                    0 => ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: false,
                        raw_choice: "fail_open".into(),
                        confidence: 0.0,
                        probabilities: BTreeMap::new(),
                        latency_ms: 4.0,
                        fallback_reason: Some(
                            "systemone response missing answers.tool_choice".into(),
                        ),
                    },
                    1 => ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: true,
                        raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                        confidence: 0.95,
                        probabilities: BTreeMap::new(),
                        latency_ms: 5.0,
                        fallback_reason: None,
                    },
                    _ => ToolRouteDecision {
                        selected_tool: Some("ghost_unregistered_tool".into()),
                        escalate_foreground: false,
                        raw_choice: "ghost_unregistered_tool".into(),
                        confidence: 0.92,
                        probabilities: BTreeMap::new(),
                        latency_ms: 4.0,
                        fallback_reason: None,
                    },
                }
            },
        ));

        struct MalformedSseProvider {
            cfg: ModelEscalationConfig,
        }
        impl EscalationStreamProvider for MalformedSseProvider {
            fn config(&self) -> &ModelEscalationConfig {
                &self.cfg
            }
            fn start_stream(
                &self,
                _request: EscalationRequest,
                _cancel_flag: Arc<AtomicBool>,
            ) -> tokio_mpsc::UnboundedReceiver<EscalationStreamEvent> {
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                tokio::spawn(async move {
                    let _ = tx.send(EscalationStreamEvent::ParseError("sse_invalid_json"));
                    let _ = tx.send(EscalationStreamEvent::Clause("恢复后的回答。".into()));
                    let _ = tx.send(EscalationStreamEvent::Done {
                        total_chars: 7,
                        truncated_at_limit: false,
                    });
                });
                rx
            }
        }

        let mut reg = ToolRegistry::with_builtins();
        reg.register(Arc::new(AsyncToolExecutor::new(
            ToolSpec {
                name: "strict_weather".into(),
                description: "weather".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" }
                    },
                    "required": ["city"]
                }),
                side_effect: ToolSideEffect::ReadOnly,
                mode: ToolExecMode::Foreground,
            },
            |_args| async { Ok(r#"{"ok":true}"#.to_string()) },
        )));

        let tool_runtime = P1aToolRuntimeHandle {
            registry: Arc::new(reg),
            tool_router: router,
            escalation_provider: Arc::new(MalformedSseProvider {
                cfg: ModelEscalationConfig {
                    model: "auto/deepseek-flash".into(),
                    filler_enabled: false,
                    first_clause_timeout_ms: 2_000,
                    total_timeout_ms: 5_000,
                    ..ModelEscalationConfig::default()
                },
            }),
            ..P1aToolRuntimeHandle::default()
        };

        let orch = TurnOrchestrator::new(
            7,
            Arc::new(AtomicU64::new(7)),
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::clone(&event_logger),
            Arc::clone(&route_dumper),
            Arc::clone(&flywheel_audio),
            push_tx,
        );

        // 1. Report dropped chunks via backward-compatible ClientTelemetry control frame
        let out_ctrl = orch
            .handle_control(P1aClientControl::ClientTelemetry {
                dropped_chunks: 3,
                in_flight_chunks: Some(3),
                client_ts_ms: Some(1_735_000_000_500),
            })
            .await;
        assert!(out_ctrl.is_empty());

        // 2. Drive Turn 1 (ToolRouterParseError)
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;

        // 3. Drive Turn 2 (MagpieSseParseError)
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;

        // 4. Drive Turn 3 (UnknownToolName from router)
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        let _ = orch.handle_audio_chunk(voiced_pcm(), true).await;
        let _ = orch.handle_audio_chunk(sil_pcm(), true).await;

        // 5. Direct execute_tool_trigger with schema mismatch (missing required `city`) + unknown tool
        orch.execute_tool_trigger(ForegroundToolTrigger {
            call_id: "tc-schema-1".into(),
            turn_epoch: orch.current_turn_epoch() + 1,
            turn_id: 99,
            user_text: "秘密口令DELTA".into(),
            call: ParsedToolCall {
                name: "strict_weather".into(),
                arguments: BTreeMap::from([("days".into(), "not_an_int".into())]),
                raw_xml: "<tool_call><function=strict_weather></function></tool_call>".into(),
            },
        })
        .await;
        orch.execute_tool_trigger(ForegroundToolTrigger {
            call_id: "tc-unknown-1".into(),
            turn_epoch: orch.current_turn_epoch() + 1,
            turn_id: 100,
            user_text: "秘密口令EPSILON".into(),
            call: ParsedToolCall {
                name: "nonexistent_tool".into(),
                arguments: BTreeMap::new(),
                raw_xml: "<tool_call><function=nonexistent_tool></function></tool_call>".into(),
            },
        })
        .await;
        tokio::time::sleep(Duration::from_millis(40)).await;
        orch.shutdown();

        let raw = std::fs::read_to_string(&log_path).unwrap();
        let events: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .collect();

        let drop_ev = events
            .iter()
            .find(|e| e["event"] == "uplink_dropped_chunks")
            .expect("uplink_dropped_chunks event");
        assert_eq!(drop_ev["ws_epoch"], 7);
        assert_eq!(drop_ev["data"]["dropped_chunks"], 3);
        assert_eq!(drop_ev["data"]["session_dropped_chunks_total"], 3);

        let mm_events: Vec<&serde_json::Value> = events
            .iter()
            .filter(|e| e["event"] == "interface_mismatch")
            .collect();
        let kinds_and_codes: Vec<(&str, &str)> = mm_events
            .iter()
            .map(|e| {
                (
                    e["data"]["mismatch_kind"].as_str().unwrap(),
                    e["data"]["detail_code"].as_str().unwrap(),
                )
            })
            .collect();
        assert!(
            kinds_and_codes.contains(&("tool_router_parse_error", "missing_tool_choice")),
            "missing tool_router_parse_error: {kinds_and_codes:?}"
        );
        assert!(
            kinds_and_codes.contains(&("magpie_sse_parse_error", "sse_invalid_json")),
            "missing magpie_sse_parse_error: {kinds_and_codes:?}"
        );
        assert!(
            kinds_and_codes.contains(&("unknown_tool_name", "routed_tool_unregistered")),
            "missing routed unknown_tool_name: {kinds_and_codes:?}"
        );
        assert!(
            kinds_and_codes.contains(&("tool_arg_schema_mismatch", "missing_required_param")),
            "missing tool_arg_schema_mismatch: {kinds_and_codes:?}"
        );
        assert!(
            kinds_and_codes.contains(&("unknown_tool_name", "unregistered_tool")),
            "missing direct unknown_tool_name: {kinds_and_codes:?}"
        );

        // Privacy check: none of the interface_mismatch lines may leak raw user secrets/XML.
        for mm in &mm_events {
            let line = mm.to_string();
            for forbidden in ["秘密口令", "<tool_call>", "nonexistent_tool", "not_an_int"] {
                assert!(
                    !line.contains(forbidden),
                    "interface_mismatch leaked {forbidden:?}: {line}"
                );
            }
            assert!(mm["data"]["turn_id"].is_u64());
            assert!(mm["data"]["turn_epoch"].is_u64());
        }

        let _ = std::fs::remove_file(&log_path);
    }
}
