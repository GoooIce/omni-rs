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
    live_session::{
        ConversationContextSnapshot, LiveP1aChunkOutput, LiveUserTranscript, P1aLiveState,
        PreSpeakRouteTrigger,
    },
    model_escalation::{EscalationRequest, EscalationStreamEvent, MAX_ESCALATION_HISTORY_TURNS},
    p1a_event_log::EventLogger,
    p1a_protocol::{
        AsyncTaskStatus, P1aClientControl, P1aServerMessage, ToolExecMode, ToolSideEffect,
    },
    p1a_server::{P1aServerPush, P1aSessionPort, P1aToolRuntimeHandle},
    protocol::AUDIO_IN_SAMPLES_PER_CHUNK,
    tool_router::{
        REQUEST_TOOL_TRIGGER_NAME, ToolCatalogEntry, ToolRouteDecision, ToolRouteRequest,
        ToolRoutingMode, UnifiedRouteTarget, format_lfm3_tool_call_xml,
        format_recent_history_snippets, is_empty_or_punctuation_only, l2_norm_f32,
        tool_spec_requires_arguments,
    },
    tool_runtime::{
        CANCELLED_BARGE_IN_TOOL_RESPONSE, ConfirmResolution, FillerKind, ForegroundToolTrigger,
        GateDecision, ParsedToolCall, SideEffectGate, ToolExecutor,
        builtin_tool_matches_user_intent, trim_tool_response,
    },
};

const IDLE_ASR_WALL_CLOCK_MS: u64 = 320;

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
        turn_epoch: u64,
        user_text: String,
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
    active_tool: Mutex<Option<ActiveForegroundTool>>,
    active_escalation: Mutex<Option<ActiveForegroundEscalation>>,
    side_effect_gate: Mutex<SideEffectGate>,
    clock: Mutex<TurnClockState>,
    session: Arc<dyn P1aSessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
    event_logger: Arc<EventLogger>,
    route_feature_dumper: Arc<EventLogger>,
    push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
}

impl TurnOrchestrator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ws_epoch: u64,
        active_ws_epoch: Arc<AtomicU64>,
        tools_enabled: bool,
        session: Arc<dyn P1aSessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ) -> Arc<Self> {
        let confirmation_timeout = tool_runtime.confirmation_timeout;
        Arc::new(Self {
            ws_epoch,
            active_ws_epoch,
            tools_enabled,
            current_turn_epoch: AtomicU64::new(0),
            active_tool: Mutex::new(None),
            active_escalation: Mutex::new(None),
            side_effect_gate: Mutex::new(SideEffectGate::new(confirmation_timeout)),
            clock: Mutex::new(TurnClockState {
                idle_since: Some(Instant::now()),
                pending_idle_asr_since: None,
                proactive_speaking_active: false,
            }),
            session,
            tool_runtime,
            event_logger,
            route_feature_dumper,
            push_tx,
        })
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
                self.cancel_all_foreground_silent(true);
                self.tool_runtime.background_hub.cancel_all();
                self.tool_runtime
                    .summary_coordinator
                    .reset_epoch(self.ws_epoch, u64::MAX);
                if let Ok(mut c) = self.clock.lock() {
                    c.idle_since = Some(Instant::now());
                    c.pending_idle_asr_since = None;
                    c.proactive_speaking_active = false;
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
        self.event_logger
            .log_chunk_observability(self.ws_epoch, &out);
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
            self.handle_pre_speak_trigger(pre, &mut outgoing).await;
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
                        let mut chunks_i16 = self.tool_runtime.filler_cache.next_clip_i16_chunks();
                        if !chunks_i16.is_empty() {
                            let first = chunks_i16.remove(0);
                            let turn_ep = out.tool_trigger.as_ref().map(|t| t.turn_epoch).unwrap_or(0);
                            let _ = self.push_tx.send(P1aServerPush::AudioPcm24kI16(first.clone()));
                            self.session.register_external_filler_playback(turn_ep, first, chunks_i16);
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
                self.event_logger.log(
                    self.ws_epoch,
                    "background_announcement_speak",
                    json!({
                        "chunk_index": out.chunk_index,
                        "event": out.event,
                        "text_delta": out.text_delta,
                    }),
                );
                if out.kv_compacted {
                    self.event_logger.log_kv_compacted(
                        self.ws_epoch,
                        Some(out.chunk_index),
                        out.turn_id,
                        "background_announcement_speak",
                        out.kv_compaction,
                    );
                }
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
        snippets.extend(format_recent_history_snippets(&ctx.recent_entries));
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

    async fn handle_pre_speak_trigger(
        self: &Arc<Self>,
        pre: PreSpeakRouteTrigger,
        outgoing: &mut Vec<P1aServerPush>,
    ) {
        self.sync_turn_epoch_for_new_turn(pre.turn_epoch, true);
        let asr_tr = self.session.run_post_turn_asr().await.ok().flatten();
        let (user_text, asr_ms) = match asr_tr.as_ref() {
            Some(tr) => (tr.text.clone(), tr.asr_ms),
            None => (String::new(), 0.0),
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
                h_t_dim,
                h_t_l2_norm,
                &pre.onset_h_t,
            );

            match target {
                UnifiedRouteTarget::EscalateForeground
                    if self.tool_runtime.escalation_provider.is_enabled() =>
                {
                    RoutedTurnAction::EscalateForeground {
                        turn_epoch: pre.turn_epoch,
                        user_text,
                    }
                }
                UnifiedRouteTarget::Tool(selected_name)
                    if self.tools_enabled
                        && self.tool_runtime.registry.get(&selected_name).is_some() =>
                {
                    let call = self
                        .build_routed_tool_call(&selected_name, &user_text)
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
                        let chunks_i16 = self.tool_runtime.filler_cache.next_clip_i16_chunks();
                        if !chunks_i16.is_empty()
                            && let Ok(Some(first_chunk_i16)) = self
                                .session
                                .play_filler_clip(trigger.turn_epoch, chunks_i16)
                                .await
                        {
                            let _ = self.push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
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
            if let Some(selected_name) = decision.selected_tool {
                if selected_name != trigger.call.name
                    && self.tool_runtime.registry.get(&selected_name).is_some()
                {
                    trigger.call = self
                        .build_routed_tool_call(&selected_name, &trigger.user_text)
                        .await;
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
                turn_epoch,
                user_text,
            } => {
                self.start_escalation(turn_epoch, user_text);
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
                    if direct_out.kv_compacted {
                        self.event_logger.log_kv_compacted(
                            self.ws_epoch,
                            Some(direct_out.chunk_index),
                            direct_out.turn_id,
                            trigger_label,
                            direct_out.kv_compaction,
                        );
                    }
                    push_chunk_output(outgoing, &direct_out);
                }
            }
        }
    }

    async fn build_routed_tool_call(&self, selected_name: &str, user_text: &str) -> ParsedToolCall {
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
                _ => {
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
                        if orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch {
                            let chunks_i16 = orch.tool_runtime.filler_cache.next_clip_i16_chunks();
                            if !chunks_i16.is_empty()
                                && let Ok(Some(first_chunk_i16)) =
                                    orch.session.play_filler_clip(turn_epoch, chunks_i16).await
                                && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                            {
                                let _ = orch.push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                            }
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
                            "turn_epoch": turn_epoch,
                            "elapsed_ms": elapsed_ms,
                            "filler_sent": filler_sent,
                        }),
                    );
                    if spoken_out.kv_compacted {
                        orch.event_logger.log_kv_compacted(
                            orch.ws_epoch,
                            Some(spoken_out.chunk_index),
                            spoken_out.turn_id,
                            "tool_response_speak",
                            spoken_out.kv_compaction,
                        );
                    }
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

    fn start_escalation(self: &Arc<Self>, turn_epoch: u64, user_text: String) {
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

            let mut filler_sent = false;
            let mut first_clause_opt: Option<String> = None;
            let mut fallback_reason: Option<String> = None;

            // Phase 1: wait for 1st clause with 250 ms thinking filler & 6 s first-clause timeout.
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
                            Some(EscalationStreamEvent::Done { .. }) | None => {
                                fallback_reason = Some("empty_stream".into());
                                break;
                            }
                            Some(EscalationStreamEvent::Error(err)) => {
                                fallback_reason = Some(err);
                                break;
                            }
                        }
                    }
                    _ = &mut filler_sleep, if cfg.filler_enabled && !filler_sent => {
                        filler_sent = true;
                        if !cancel_task.load(Ordering::Acquire)
                            && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                        {
                            let chunks_i16 = orch
                                .tool_runtime
                                .filler_cache
                                .next_clip_i16_chunks_for(FillerKind::Thinking);
                            if !chunks_i16.is_empty()
                                && let Ok(Some(first_chunk_i16)) =
                                    orch.session.play_filler_clip(turn_epoch, chunks_i16).await
                                && !cancel_task.load(Ordering::Acquire)
                                && orch.current_turn_epoch.load(Ordering::Acquire) == turn_epoch
                            {
                                let _ = orch.push_tx.send(P1aServerPush::AudioPcm24kI16(first_chunk_i16));
                                orch.event_logger.log(
                                    orch.ws_epoch,
                                    "escalation_thinking_filler",
                                    json!({
                                        "turn_epoch": turn_epoch,
                                        "elapsed_ms": started_at.elapsed().as_millis() as u64,
                                    }),
                                );
                            }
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
                        "turn_epoch": turn_epoch,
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
                            "turn_epoch": turn_epoch,
                            "model": cfg.model,
                            "first_clause_ms": first_clause_ms,
                            "filler_sent": filler_sent,
                            "first_clause": first_clause,
                            "user_text": user_text,
                        }),
                    );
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
                                orch.event_logger.log(
                                    orch.ws_epoch,
                                    "escalation_stream_error_after_onset",
                                    json!({
                                        "turn_epoch": turn_epoch,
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
                                "turn_epoch": turn_epoch,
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
                    "turn_epoch": turn_epoch,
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
        self.event_logger.log_user_asr(self.ws_epoch, tr);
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
        model_escalation::{EscalationStreamProvider, ModelEscalationConfig},
        p1a_server::InMemoryP1aSessionPort,
        p1a_stepper::ExternalSpeakCancellation,
        tool_router::{ESCALATE_FOREGROUND_CHOICE, StaticToolRouter},
        tool_runtime::{AsyncToolExecutor, FillerAudioCache, ToolRegistry, ToolSpec},
    };

    fn make_base_chunk(chunk_index: u64, turn_id: u64) -> LiveP1aChunkOutput {
        LiveP1aChunkOutput {
            chunk_index,
            turn_id,
            state: P1aLiveState::Listening,
            event: None,
            flush_playback: false,
            text_delta: String::new(),
            audio_pcm_24k: None,
            p_spk: 0.05,
            p_bc: 0.02,
            p_barge: 0.0,
            rms_db: -40.0,
            snr_db: 0.0,
            is_speech: false,
            latency_ms: 2.0,
            gate_ms: 0.1,
            ttfa_mixed_ms: None,
            ttfa_first_audio_ms: None,
            audio_temperature: 0.4,
            clause_index: 0,
            turn_audio_ms: 0,
            echo_corr: 0.0,
            echo_resid_rms_db: -40.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            has_pending_idle_asr: false,
            ready_for_idle_asr: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: None,
        }
    }

    fn make_barge_in_chunk(
        chunk_index: u64,
        turn_id: u64,
        cancelled_external: Option<ExternalSpeakCancellation>,
    ) -> LiveP1aChunkOutput {
        LiveP1aChunkOutput {
            state: P1aLiveState::BargeIn,
            event: Some("YIELD_BARGE_IN".into()),
            flush_playback: true,
            p_barge: 0.96,
            is_speech: true,
            cancelled_external_speak: cancelled_external,
            ..make_base_chunk(chunk_index, turn_id)
        }
    }

    fn make_pre_speak_chunk(chunk_index: u64, turn_epoch: u64, turn_id: u64) -> LiveP1aChunkOutput {
        LiveP1aChunkOutput {
            event: Some("PRE_SPEAK_ROUTE_ONSET".into()),
            needs_post_turn_asr: true,
            pre_speak_trigger: Some(PreSpeakRouteTrigger {
                turn_epoch,
                turn_id,
                chunk_index,
                p_spk: 0.94,
                p_bc: 0.04,
                onset_h_t: vec![0.1, -0.2, 0.3],
            }),
            ..make_base_chunk(chunk_index, turn_id)
        }
    }

    fn make_tool_chunk(
        chunk_index: u64,
        call_id: &str,
        turn_epoch: u64,
        user_text: &str,
        tool_name: &str,
        raw_xml: &str,
    ) -> LiveP1aChunkOutput {
        let call = crate::tool_runtime::parse_lfm3_tool_call(raw_xml).unwrap();
        assert_eq!(call.name, tool_name);
        LiveP1aChunkOutput {
            event: Some("TOOL_CALL_TRIGGERED".into()),
            tool_trigger: Some(ForegroundToolTrigger {
                call_id: call_id.into(),
                turn_epoch,
                turn_id: turn_epoch,
                user_text: user_text.into(),
                call,
            }),
            ..make_base_chunk(chunk_index, turn_epoch)
        }
    }

    fn make_asr(turn_id: u64, text: &str) -> LiveUserTranscript {
        LiveUserTranscript {
            turn_id,
            text: text.into(),
            asr_ms: 15.0,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 2.0,
            prefill_ms: 5.0,
            decode_ms: 8.0,
            decode_steps: 4,
            audio_ms: 640,
            kv_compacted: false,
            kv_compaction: None,
        }
    }

    type CapturedCancelFlags = Arc<Mutex<Vec<(u64, Arc<AtomicBool>)>>>;
    type CapturedRouteHistories = Arc<Mutex<Vec<(bool, Vec<String>)>>>;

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

    /// Deterministic regression test verifying:
    /// 1. Concurrent in-flight `Model escalation` + `Foreground tool call` interrupted by a single
    ///    barge-in strictly increments `turn_epoch` ONCE (no double increment between orchestrator
    ///    and session port);
    /// 2. Both the escalation SSE stream (`cancel_flag=true`, late clause fenced out) and the
    ///    foreground tool (aborted, G1 cancelled response written, late result dropped) are
    ///    invalidated atomically;
    /// 3. An already-dispatched `Backend delegation` survives the ordinary voice barge-in and
    ///    delivers its `Pending announcement` on the next idle window.
    #[tokio::test]
    async fn concurrent_escalation_and_foreground_tool_barge_in_bumps_epoch_once_and_preserves_backend_delegation()
     {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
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
                    tokio::time::sleep(Duration::from_millis(180)).await;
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
                tokio::time::sleep(Duration::from_millis(250)).await;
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
            filler_cache: Arc::new(FillerAudioCache::default()),
            filler_grace_ms: 250,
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
            push_tx,
        );

        let dummy_pcm = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];

        // Turn 1 (epoch=1): dispatch a Backend delegation (`bg_research`).
        port.push_chunk_outcome(Ok(make_tool_chunk(
            0,
            "tc-bg-1",
            1,
            "帮我在后台调研架构",
            "bg_research",
            "<tool_call>\n<function=bg_research>\n</function>\n</tool_call>",
        )));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 1);
        assert_eq!(port.turn_epoch(), 1);
        assert_eq!(bg_hub.running_count(), 1);

        // Turn 2 (epoch=2): start foreground Model escalation AND concurrent slow foreground tool
        // on the same epoch=2 to stress-test unified single-sovereign barge-in!
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(1, 2, 2)));
        port.push_asr_outcome(Ok(Some(make_asr(2, "帮我做个深度升级推理"))));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 2);
        assert_eq!(port.turn_epoch(), 2);

        // Wait briefly for escalation clause 1 onset so cancel_flag is armed.
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(cancel_flags.lock().unwrap().len(), 1);
        assert!(!cancel_flags.lock().unwrap()[0].1.load(Ordering::Acquire));

        // Concurrently arm a slow foreground tool on the SAME turn_epoch=2.
        port.push_chunk_outcome(Ok(make_tool_chunk(
            2,
            "tc-fg-2",
            2,
            "顺便查一下状态",
            "slow_fg_lookup",
            "<tool_call>\n<function=slow_fg_lookup>\n</function>\n</tool_call>",
        )));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 2);
        assert_eq!(port.turn_epoch(), 2);

        // Drain pre-barge-in pushes.
        while push_rx.try_recv().is_ok() {}

        // Single user hard barge-in chunk -> MUST advance turn_epoch strictly ONCE (2 -> 3)!
        port.push_chunk_outcome(Ok(make_barge_in_chunk(
            3,
            3,
            Some(ExternalSpeakCancellation {
                turn_epoch: 2,
                source: "model_escalation".into(),
                spoken_prefix: "升级首句(2)。".into(),
            }),
        )));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;

        assert_eq!(
            orch.current_turn_epoch(),
            3,
            "barge-in must advance orchestrator turn_epoch strictly once (2 -> 3)"
        );
        assert_eq!(
            port.turn_epoch(),
            3,
            "barge-in must NOT double-increment session turn_epoch (must stay 3, not 4)"
        );

        // Escalation upstream cancel_flag flipped immediately.
        assert!(
            cancel_flags.lock().unwrap()[0].1.load(Ordering::Acquire),
            "escalation cancel_flag must flip immediately on barge-in"
        );

        // Stale escalation clause (epoch=2) is reliably rejected by the epoch=3 fence.
        assert!(
            !port
                .push_external_clause(2, "越栏分句".into())
                .await
                .unwrap(),
            "stale turn_epoch external clause must be rejected"
        );

        // Foreground tool cancellation event emitted + G1 cancelled response recorded.
        let mut saw_fg_cancelled = false;
        let mut saw_late_fg_completed = false;
        while let Ok(ev) = push_rx.try_recv() {
            if let P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id, status, ..
            }) = ev
                && call_id == "tc-fg-2"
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
            "expected Cancelled ToolCallEvent for tc-fg-2"
        );
        assert!(
            port.cancelled_tool_responses()
                .iter()
                .any(|(id, ep, resp)| id == "tc-fg-2"
                    && *ep == 2
                    && resp == CANCELLED_BARGE_IN_TOOL_RESPONSE)
        );
        assert!(port.text_history().validate_g1_integrity());

        // Wait past BOTH late escalation clause (120ms), slow fg tool (250ms), and bg_research (180ms).
        tokio::time::sleep(Duration::from_millis(320)).await;
        while let Ok(ev) = push_rx.try_recv() {
            if let P1aServerPush::Message(P1aServerMessage::ToolCallEvent {
                call_id,
                status: AsyncTaskStatus::Completed,
                ..
            }) = ev
                && call_id == "tc-fg-2"
            {
                saw_late_fg_completed = true;
            }
        }
        assert!(
            !saw_late_fg_completed,
            "stale foreground tool must never emit Completed after barge-in"
        );
        assert!(
            !port
                .injected_tool_responses()
                .iter()
                .any(|(id, _, _)| id == "tc-fg-2"),
            "stale foreground tool result must never be injected"
        );
        assert!(
            !port
                .active_external_clauses()
                .is_some_and(|(_, clauses)| clauses.iter().any(|c| c.contains("迟到分句"))),
            "late escalation clause after barge-in must never enter session"
        );

        // Backend delegation MUST have survived ordinary voice barge-in and queued its announcement!
        assert!(
            bg_completed.load(Ordering::Acquire),
            "ordinary voice barge-in must NOT cancel dispatched Backend delegation"
        );
        assert_eq!(bg_hub.pending_announcement_count(), 1);
        // Step one silent Listening chunk so the session leaves speech state before idle announcement.
        port.push_chunk_outcome(Ok(make_base_chunk(4, 3)));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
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

    /// Verifies alternating `Model escalation` <-> `Foreground tool call` barge-ins keep
    /// `turn_epoch` strictly +1 per step without drift, reject stale `ConfirmTool` approvals,
    /// and pass `recent_conversation_context` (including `Session summary`) to both
    /// `UnifiedPreSpeak` and `PostArbitrate` routing paths.
    #[tokio::test]
    async fn alternating_barge_ins_maintain_monotonic_epoch_and_unified_context_with_session_summary()
     {
        let port = Arc::new(InMemoryP1aSessionPort::new(0.4));
        port.seed_qa_history("我叫小明", "你好小明");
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
            ToolRoutingMode::PostArbitrate,
            move |req| {
                seen_histories_router
                    .lock()
                    .unwrap()
                    .push((req.unified_mode, req.recent_history.clone()));
                if req.unified_mode {
                    ToolRouteDecision {
                        selected_tool: None,
                        escalate_foreground: true,
                        raw_choice: ESCALATE_FOREGROUND_CHOICE.into(),
                        confidence: 0.98,
                        probabilities: BTreeMap::new(),
                        latency_ms: 4.0,
                        fallback_reason: None,
                    }
                } else {
                    ToolRouteDecision {
                        selected_tool: Some("mut_delete".into()),
                        escalate_foreground: false,
                        raw_choice: "tool:mut_delete".into(),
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
        let (push_tx, _push_rx) = tokio_mpsc::unbounded_channel();
        let orch = TurnOrchestrator::new(
            1,
            Arc::new(AtomicU64::new(1)),
            true,
            Arc::clone(&port) as Arc<dyn P1aSessionPort>,
            tool_runtime,
            Arc::new(EventLogger::open(None).unwrap()),
            Arc::new(EventLogger::open(None).unwrap()),
            push_tx,
        );
        let dummy_pcm = vec![0.0_f32; AUDIO_IN_SAMPLES_PER_CHUNK];

        // Step 1 (epoch=1): UnifiedPreSpeak -> Model escalation
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(0, 1, 1)));
        port.push_asr_outcome(Ok(Some(make_asr(1, "解释一下共识算法"))));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 1);
        assert_eq!(port.turn_epoch(), 1);

        // Step 2 (epoch=2): Barge-in #1
        port.push_chunk_outcome(Ok(make_barge_in_chunk(1, 2, None)));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 2);
        assert_eq!(port.turn_epoch(), 2);

        // Step 3 (epoch=3): PostArbitrate -> Mutating foreground tool (AwaitingConfirmation)
        port.push_chunk_outcome(Ok(make_tool_chunk(
            2,
            "tc-mut-ep3",
            3,
            "帮我删掉旧记录",
            "mut_delete",
            "<tool_call>\n<function=mut_delete>\n</function>\n</tool_call>",
        )));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 3);
        assert_eq!(port.turn_epoch(), 3);

        // Step 4 (epoch=4): Barge-in #2 -> cancels pending confirmation and bumps strictly 3 -> 4
        port.push_chunk_outcome(Ok(make_barge_in_chunk(3, 4, None)));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 4);
        assert_eq!(port.turn_epoch(), 4);

        // Late ConfirmTool for epoch=3 must NOT execute the mutating tool (already cancelled/stale).
        let confirm_out = orch
            .handle_control(P1aClientControl::ConfirmTool {
                call_id: "tc-mut-ep3".into(),
                approved: true,
            })
            .await;
        assert!(
            !confirm_out.is_empty(),
            "late confirmation for cancelled call must be rejected cleanly"
        );
        assert!(port.injected_tool_responses().is_empty());

        // Step 5 (epoch=5): Second Model escalation -> Step 6 (epoch=6): Barge-in #3
        port.push_chunk_outcome(Ok(make_pre_speak_chunk(4, 5, 5)));
        port.push_asr_outcome(Ok(Some(make_asr(5, "再解释一遍 Raft"))));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 5);
        assert_eq!(port.turn_epoch(), 5);

        port.push_chunk_outcome(Ok(make_barge_in_chunk(5, 6, None)));
        let _ = orch.handle_audio_chunk(dummy_pcm.clone(), true).await;
        assert_eq!(orch.current_turn_epoch(), 6);
        assert_eq!(port.turn_epoch(), 6);

        // Verify BOTH UnifiedPreSpeak (unified_mode=true) and PostArbitrate (unified_mode=false)
        // read shared `recent_conversation_context` containing the Session summary + near window!
        let captured = seen_histories.lock().unwrap();
        assert_eq!(captured.len(), 3);
        assert!(captured[0].0, "call 0 must be UnifiedPreSpeak");
        assert!(!captured[1].0, "call 1 must be PostArbitrate");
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
}
