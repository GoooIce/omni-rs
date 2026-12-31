//! Thin asynchronous Tokio effect-pump shell (`TurnSessionShell`) driving the pure Sans-I/O
//! [`crate::turn_core::TurnStateCore`] kernel, linear [`crate::turn_core::ExternalStreamTicket`],
//! narrow 2-entry-point [`crate::turn_core::SessionPort`], and unified
//! [`crate::turn_core::FlywheelJsonlProjection`] persistence.
//!
//! Zero business-logic locks, zero duplicate `turn_epoch` counters, and zero wall-clock state
//! machines live here: all turn invariants reside exclusively inside `turn_core`.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::sync::{Notify, mpsc as tokio_mpsc};

use crate::{
    audio_transport::{DownlinkPacket, DuplexAudioTransport},
    error::Result,
    execution_harness::ExecutionHarness,
    model_escalation::EscalationStreamEvent,
    p1a_event_log::{EventLogger, FlywheelAudioRecorder},
    p1a_protocol::P1aClientControl,
    p1a_server::{P1aServerMetadata, P1aServerPush, P1aToolRuntimeHandle},
    transcriber::{TranscriptReceiver, TurnTranscriberPort},
    turn_core::{
        ExternalStreamTicket, SessionAction, SessionOutcome, SessionPort, TransportEgress,
        TransportIngress, TurnCoreConfig, TurnEffect, TurnEvent, TurnPolicyHook, TurnSnapshot,
        TurnStateCore,
    },
    voice_mem_hook::RuntimePolicyHook,
};

/// Transport-neutral egress action emitted by [`TurnSessionShell`] for any
/// [`DuplexAudioTransport`] adapter (`WebSocketBrowserAdapter`, `InMemoryChannelTransportAdapter`,
/// or `MacOsCoreAudioVpioAdapter`).
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum ShellEgressAction {
    Send(DownlinkPacket),
    FlushPlayback { turn_epoch: u64 },
}

/// Dispatches a batch of [`ShellEgressAction`]s over any [`DuplexAudioTransport`], returning
/// the number of atomic `flush_playback` barriers executed.
pub(crate) async fn dispatch_shell_egress_batch<T: DuplexAudioTransport + ?Sized>(
    transport: &mut T,
    actions: &[ShellEgressAction],
) -> Result<u64> {
    let mut flushes = 0u64;
    for action in actions {
        match action {
            ShellEgressAction::Send(pkt) => {
                transport.send_downlink(pkt.clone()).await?;
            }
            ShellEgressAction::FlushPlayback { turn_epoch } => {
                transport.flush_playback(*turn_epoch)?;
                flushes = flushes.saturating_add(1);
            }
        }
    }
    Ok(flushes)
}

/// Dispatches one out-of-band [`P1aServerPush`] (e.g. background task status update) over any
/// [`DuplexAudioTransport`].
pub(crate) async fn dispatch_server_push<T: DuplexAudioTransport + ?Sized>(
    transport: &mut T,
    turn_epoch: u64,
    push: P1aServerPush,
) -> Result<()> {
    let pkt = match push {
        P1aServerPush::Message(msg) => DownlinkPacket::Control(msg),
        P1aServerPush::AudioPcm24k(pcm_24k) => DownlinkPacket::AudioPcm24k {
            turn_epoch,
            pcm_24k,
        },
        P1aServerPush::AudioPcm24kI16(pcm_24k_i16) => DownlinkPacket::AudioPcm24kI16 {
            turn_epoch,
            pcm_24k_i16,
        },
    };
    transport.send_downlink(pkt).await
}

struct ForegroundTaskHandle {
    abort_handle: tokio::task::AbortHandle,
    cancel_flag: Option<Arc<AtomicBool>>,
}

/// Thin single-owner Tokio event-loop shell around [`TurnStateCore`].
///
/// Owned exclusively by the active duplex session task (no internal `Mutex`), translating
/// transport frames, timer deadlines, and async adapter results into `TurnEvent`s and executing
/// capability-authorized `TurnEffect`s.
pub(crate) struct TurnSessionShell<P: TurnPolicyHook = RuntimePolicyHook> {
    core: Option<TurnStateCore<P>>,
    t0: Instant,
    session: Arc<dyn SessionPort>,
    tool_runtime: P1aToolRuntimeHandle,
    event_logger: Arc<EventLogger>,
    route_feature_dumper: Arc<EventLogger>,
    flywheel_audio: Arc<FlywheelAudioRecorder>,
    push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
    ev_tx: tokio_mpsc::UnboundedSender<TurnEvent>,
    ev_rx: tokio_mpsc::UnboundedReceiver<TurnEvent>,
    transcriber: Arc<dyn TurnTranscriberPort>,
    transcript_rx: Option<TranscriptReceiver>,
    in_flight_fg: HashMap<u64, ForegroundTaskHandle>,
    external_ticket: Option<ExternalStreamTicket>,
    pending_announcements_gauge: Arc<AtomicUsize>,
}

impl TurnSessionShell<RuntimePolicyHook> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ws_epoch: u64,
        meta: &P1aServerMetadata,
        active_audio_temperature: f32,
        session: Arc<dyn SessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        harness: Arc<ExecutionHarness>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
        pending_announcements_gauge: Arc<AtomicUsize>,
    ) -> Self {
        let policy = tool_runtime.policy.clone();
        Self::new_with_policy(
            ws_epoch,
            meta,
            active_audio_temperature,
            session,
            tool_runtime,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            harness,
            push_tx,
            pending_announcements_gauge,
            policy,
        )
    }
}

impl<P: TurnPolicyHook> TurnSessionShell<P> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_policy(
        ws_epoch: u64,
        meta: &P1aServerMetadata,
        active_audio_temperature: f32,
        session: Arc<dyn SessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        harness: Arc<ExecutionHarness>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
        pending_announcements_gauge: Arc<AtomicUsize>,
        policy: P,
    ) -> Self {
        let core_cfg = Self::build_core_config(
            ws_epoch,
            meta,
            active_audio_temperature,
            &tool_runtime,
            harness,
        );
        Self::from_core(
            TurnStateCore::with_policy(core_cfg, policy),
            session,
            tool_runtime,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            push_tx,
            pending_announcements_gauge,
        )
    }

    pub(crate) fn build_core_config(
        ws_epoch: u64,
        meta: &P1aServerMetadata,
        active_audio_temperature: f32,
        tool_runtime: &P1aToolRuntimeHandle,
        harness: Arc<ExecutionHarness>,
    ) -> TurnCoreConfig {
        let bg_cfg = tool_runtime.background_hub.config();
        let background_delegation_enabled = !bg_cfg.base_url.trim().is_empty()
            && !bg_cfg.model.trim().is_empty()
            && !bg_cfg.model.trim().eq_ignore_ascii_case("off");
        let esc_cfg = tool_runtime.escalation_provider.config().clone();
        let tool_specs = tool_runtime.registry.specs_for_front_model();

        TurnCoreConfig {
            ws_epoch,
            tools_enabled: meta.tools_enabled,
            tool_routing_mode: tool_runtime.tool_router.routing_mode(),
            tool_router_enabled: meta.tools_enabled && tool_runtime.tool_router.is_enabled(),
            escalation_enabled: tool_runtime.escalation_provider.is_enabled(),
            escalation_model: esc_cfg.model,
            escalation_max_chars: esc_cfg.max_chars,
            escalation_filler_enabled: esc_cfg.filler_enabled,
            escalation_filler_grace_ms: esc_cfg.filler_grace_ms,
            escalation_first_clause_ms: esc_cfg.first_clause_timeout_ms,
            escalation_total_ms: esc_cfg.total_timeout_ms,
            background_delegation_enabled,
            summary_enabled: tool_runtime.summary_coordinator.is_enabled(),
            filler_grace_ms: tool_runtime.filler_grace_ms,
            idle_asr_delay_ms: 320,
            sidecar_asr_enabled: tool_runtime.sidecar_asr_enabled,
            sidecar_asr_timeout_ms: tool_runtime.sidecar_asr_timeout_ms,
            announcement_idle_ms: tool_runtime.announcement_idle_ms,
            confirmation_timeout_ms: tool_runtime.confirmation_timeout.as_millis() as u64,
            max_concurrent_background: bg_cfg.max_concurrent,
            initial_harness: harness,
            filler_cache: Arc::clone(&tool_runtime.filler_cache),
            tool_specs,
            speak_mode: meta.run_spec.speak_mode.as_str().to_string(),
            live_mic_conditioner: meta.live_mic_conditioner_enabled,
            audio_temperature: active_audio_temperature,
            tau_speak: meta.tau_speak,
            tau_bc: meta.tau_bc,
            tau_barge: meta.tau_barge,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_core(
        core: TurnStateCore<P>,
        session: Arc<dyn SessionPort>,
        tool_runtime: P1aToolRuntimeHandle,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        push_tx: tokio_mpsc::UnboundedSender<P1aServerPush>,
        pending_announcements_gauge: Arc<AtomicUsize>,
    ) -> Self {
        let transcriber = Arc::clone(&tool_runtime.transcriber);
        let transcript_rx = transcriber.subscribe();
        let (ev_tx, ev_rx) = tokio_mpsc::unbounded_channel();
        Self {
            core: Some(core),
            t0: Instant::now(),
            session,
            tool_runtime,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            push_tx,
            ev_tx,
            ev_rx,
            transcriber,
            transcript_rx: Some(transcript_rx),
            in_flight_fg: HashMap::new(),
            external_ticket: None,
            pending_announcements_gauge,
        }
    }

    /// Consumes the shell and returns the underlying [`TurnStateCore`] for `DuplexHost::close_session`.
    pub(crate) fn into_core(mut self) -> TurnStateCore<P> {
        for (_, h) in self.in_flight_fg.drain() {
            if let Some(flag) = h.cancel_flag {
                flag.store(true, Ordering::Release);
            }
            h.abort_handle.abort();
        }
        if let Some(ticket) = self.external_ticket.take() {
            ticket.surrender();
        }
        self.core
            .take()
            .expect("TurnSessionShell core already extracted")
    }

    #[inline]
    fn core_ref(&self) -> &TurnStateCore<P> {
        self.core
            .as_ref()
            .expect("TurnSessionShell core already extracted")
    }

    #[inline]
    fn core_mut(&mut self) -> &mut TurnStateCore<P> {
        self.core
            .as_mut()
            .expect("TurnSessionShell core already extracted")
    }

    #[inline]
    pub(crate) fn now_ms(&self) -> u64 {
        self.t0.elapsed().as_millis() as u64
    }

    pub(crate) fn snapshot(&self) -> TurnSnapshot {
        self.core_ref().snapshot()
    }

    pub(crate) fn announcement_notify(&self) -> Arc<Notify> {
        self.tool_runtime
            .background_hub
            .announcements()
            .notify_handle()
    }

    pub(crate) fn next_deadline_wait(&self) -> Option<Duration> {
        let deadline = self.core_ref().snapshot().next_deadline_ms?;
        let now = self.now_ms();
        Some(Duration::from_millis(deadline.saturating_sub(now)))
    }

    pub(crate) async fn recv_internal_event(&mut self) -> Option<TurnEvent> {
        loop {
            tokio::select! {
                biased;
                ev = self.ev_rx.recv() => return ev,
                tr = async {
                    match self.transcript_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                }, if self.transcript_rx.is_some() => {
                    match tr {
                        Some(ev) => {
                            return Some(TurnEvent::TranscriptReady {
                                now_ms: self.now_ms(),
                                turn_id: ev.turn_id,
                                turn_epoch: ev.turn_epoch,
                                source: ev.source,
                                transcript: ev.transcript,
                            });
                        }
                        None => {
                            self.transcript_rx = None;
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn on_connected(&mut self, ws_epoch: u64) -> Vec<ShellEgressAction> {
        self.drive(TurnEvent::Transport {
            now_ms: self.now_ms(),
            ingress: TransportIngress::Connected { ws_epoch },
        })
    }

    pub(crate) fn on_disconnected(
        &mut self,
        ws_epoch: u64,
        reason: String,
        is_active_owner: bool,
    ) -> Vec<ShellEgressAction> {
        let out = self.drive(TurnEvent::Transport {
            now_ms: self.now_ms(),
            ingress: TransportIngress::Disconnected {
                ws_epoch,
                reason,
                is_active_owner,
            },
        });
        if is_active_owner {
            self.pending_announcements_gauge.store(0, Ordering::Release);
        }
        out
    }

    pub(crate) fn on_control(&mut self, control: P1aClientControl) -> Vec<ShellEgressAction> {
        self.drive(TurnEvent::Transport {
            now_ms: self.now_ms(),
            ingress: TransportIngress::Control(control),
        })
    }

    pub(crate) fn on_uplink_audio_chunk(
        &mut self,
        seq: u64,
        dropped_before: u64,
        pcm_16k: Vec<f32>,
        capture_ts_ms: u64,
        inbound_queue_empty: bool,
    ) -> Vec<ShellEgressAction> {
        self.drive(TurnEvent::Transport {
            now_ms: self.now_ms(),
            ingress: TransportIngress::UplinkAudioChunk {
                seq,
                dropped_before,
                pcm_16k,
                capture_ts_ms,
                inbound_queue_empty,
            },
        })
    }

    pub(crate) fn on_tick(&mut self, inbound_queue_empty: bool) -> Vec<ShellEgressAction> {
        self.drive(TurnEvent::Tick {
            now_ms: self.now_ms(),
            inbound_queue_empty,
        })
    }

    pub(crate) fn on_internal_event(&mut self, event: TurnEvent) -> Vec<ShellEgressAction> {
        self.drive(event)
    }

    /// Drains any newly settled background announcements from `BackgroundTaskHub` into
    /// `TurnStateCore`'s exclusive single-writer FIFO queue.
    pub(crate) fn drain_background_announcements(&mut self) -> Vec<ShellEgressAction> {
        let mut outgoing = Vec::new();
        while let Some(ann) = self.tool_runtime.background_hub.announcements().pop_front() {
            let ev = TurnEvent::BackgroundTaskSettled {
                now_ms: self.now_ms(),
                task_id: ann.task_id.clone(),
                tool_name: ann.tool_name.clone(),
                status: ann.status,
                elapsed_ms: ann.elapsed_ms,
                announcement: Some(ann),
            };
            outgoing.extend(self.drive(ev));
        }
        outgoing
    }

    fn drive(&mut self, initial: TurnEvent) -> Vec<ShellEgressAction> {
        let mut outgoing = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(initial);

        while let Some(ev) = queue.pop_front() {
            let delta = self.core_mut().reduce(ev);
            let turn_epoch = self.core_ref().snapshot().turn_epoch.0;

            // 1. Persist strongly-typed LedgerRecord<DuplexEvent> via FlywheelJsonlProjection.
            if !delta.audit_records.is_empty() {
                self.event_logger.persist_ledger_records(
                    &self.route_feature_dumper,
                    &self.flywheel_audio,
                    &delta.audit_records,
                    self.core_ref().media_slab(),
                );
            }

            // 2. Translate transport-neutral egress frames into DuplexAudioTransport actions.
            for frame in delta.egress {
                match frame {
                    TransportEgress::Control(msg) => {
                        outgoing.push(ShellEgressAction::Send(DownlinkPacket::Control(msg)));
                    }
                    TransportEgress::AudioPcm24k(pcm_24k) => {
                        outgoing.push(ShellEgressAction::Send(DownlinkPacket::AudioPcm24k {
                            turn_epoch,
                            pcm_24k,
                        }));
                    }
                    TransportEgress::AudioPcm24kI16(pcm_24k_i16) => {
                        outgoing.push(ShellEgressAction::Send(DownlinkPacket::AudioPcm24kI16 {
                            turn_epoch,
                            pcm_24k_i16,
                        }));
                    }
                    TransportEgress::FlushPlayback => {
                        outgoing.push(ShellEgressAction::FlushPlayback { turn_epoch });
                    }
                    TransportEgress::CloseSuperseded => {
                        outgoing.push(ShellEgressAction::Send(DownlinkPacket::CloseSuperseded));
                    }
                }
            }

            // 3. Execute capability-authorized effects via narrow SessionPort & async adapters.
            for effect in delta.effects {
                self.dispatch_effect(effect, &mut queue);
            }
        }

        self.pending_announcements_gauge.store(
            self.core_ref().snapshot().pending_announcements,
            Ordering::Release,
        );
        outgoing
    }

    fn dispatch_effect(&mut self, effect: TurnEffect, sync_queue: &mut VecDeque<TurnEvent>) {
        match effect {
            TurnEffect::Session(action) => {
                // If opening an external TTS stream, create the linear ExternalStreamTicket now
                // right as BeginExternalSpeak is synchronously enqueued onto the worker FIFO.
                if let SessionAction::BeginExternalSpeak { ref cap, .. } = action {
                    if let Some(prev) = self.external_ticket.take() {
                        prev.surrender();
                    }
                    self.external_ticket = Some(ExternalStreamTicket::from_stamp(cap.stamp()));
                }
                let fut = self.session.execute(action);
                let tx = self.ev_tx.clone();
                let t0 = self.t0;
                tokio::spawn(async move {
                    let outcome = match fut.await {
                        Ok(o) => o,
                        Err(e) => SessionOutcome::Error {
                            message: e.to_string(),
                        },
                    };
                    let _ = tx.send(TurnEvent::SessionDone {
                        now_ms: t0.elapsed().as_millis() as u64,
                        outcome,
                    });
                });
            }
            TurnEffect::PushExternalClause {
                turn_epoch,
                clause_text,
            } => {
                if let Some(ref mut ticket) = self.external_ticket
                    && ticket.stamp().turn_epoch == turn_epoch
                {
                    let action = ticket.push_clause(clause_text);
                    let fut = self.session.execute(action);
                    let tx = self.ev_tx.clone();
                    let t0 = self.t0;
                    tokio::spawn(async move {
                        let outcome = match fut.await {
                            Ok(o) => o,
                            Err(e) => SessionOutcome::Error {
                                message: e.to_string(),
                            },
                        };
                        let _ = tx.send(TurnEvent::SessionDone {
                            now_ms: t0.elapsed().as_millis() as u64,
                            outcome,
                        });
                    });
                }
            }
            TurnEffect::FinishExternalStream { turn_epoch } => {
                if self
                    .external_ticket
                    .as_ref()
                    .is_some_and(|t| t.stamp().turn_epoch == turn_epoch)
                    && let Some(ticket) = self.external_ticket.take()
                {
                    let action = ticket.finish();
                    let fut = self.session.execute(action);
                    let tx = self.ev_tx.clone();
                    let t0 = self.t0;
                    tokio::spawn(async move {
                        let outcome = match fut.await {
                            Ok(o) => o,
                            Err(e) => SessionOutcome::Error {
                                message: e.to_string(),
                            },
                        };
                        let _ = tx.send(TurnEvent::SessionDone {
                            now_ms: t0.elapsed().as_millis() as u64,
                            outcome,
                        });
                    });
                }
            }
            TurnEffect::PushTranscriberPcm {
                turn_id,
                turn_epoch,
                pcm_16k,
                is_utterance_end,
            } => {
                self.transcriber
                    .push_user_pcm(turn_id, turn_epoch, &pcm_16k, is_utterance_end);
            }
            TurnEffect::CancelTranscriberEpoch { turn_epoch } => {
                self.transcriber.cancel_epoch(turn_epoch);
            }
            TurnEffect::RouteTurn {
                route_id,
                turn_epoch,
                harness: _,
                req,
            } => {
                let router = Arc::clone(&self.tool_runtime.tool_router);
                let tx = self.ev_tx.clone();
                let t0 = self.t0;
                tokio::spawn(async move {
                    let decision = router.route(req).await;
                    let _ = tx.send(TurnEvent::RouteDecided {
                        now_ms: t0.elapsed().as_millis() as u64,
                        route_id,
                        turn_epoch,
                        decision,
                    });
                });
            }
            TurnEffect::InvokeTool { cap, call_id, call } => {
                let receipt = cap.consume_into_receipt();
                let cap_id = receipt.stamp().cap_id;
                let Some(tool) = self.tool_runtime.registry.get(&call.name) else {
                    sync_queue.push_back(TurnEvent::ToolFinished {
                        now_ms: self.now_ms(),
                        receipt,
                        call_id,
                        result: Err(format!("unknown tool: {}", call.name)),
                    });
                    return;
                };
                let tx = self.ev_tx.clone();
                let t0 = self.t0;
                let handle = tokio::spawn(async move {
                    let res = tool.invoke(call.arguments).await.map_err(|e| e.to_string());
                    let _ = tx.send(TurnEvent::ToolFinished {
                        now_ms: t0.elapsed().as_millis() as u64,
                        receipt,
                        call_id,
                        result: res,
                    });
                });
                self.in_flight_fg.insert(
                    cap_id,
                    ForegroundTaskHandle {
                        abort_handle: handle.abort_handle(),
                        cancel_flag: None,
                    },
                );
            }
            TurnEffect::StartEscalation {
                cap,
                harness: _,
                req,
            } => {
                let stamp = cap.consume_into_receipt().stamp();
                let cancel_flag = Arc::new(AtomicBool::new(false));
                let cancel_task = Arc::clone(&cancel_flag);
                let provider = Arc::clone(&self.tool_runtime.escalation_provider);
                let tx = self.ev_tx.clone();
                let t0 = self.t0;
                let handle = tokio::spawn(async move {
                    let mut rx = provider.start_stream(req, Arc::clone(&cancel_task));
                    let mut terminal_sent = false;
                    while let Some(ev) = rx.recv().await {
                        if cancel_task.load(Ordering::Acquire) {
                            return;
                        }
                        if matches!(
                            ev,
                            EscalationStreamEvent::Done { .. } | EscalationStreamEvent::Error(_)
                        ) {
                            terminal_sent = true;
                        }
                        let _ = tx.send(TurnEvent::EscalationStream {
                            now_ms: t0.elapsed().as_millis() as u64,
                            stamp,
                            event: ev,
                        });
                        if terminal_sent {
                            return;
                        }
                    }
                    if !terminal_sent && !cancel_task.load(Ordering::Acquire) {
                        let _ = tx.send(TurnEvent::EscalationStream {
                            now_ms: t0.elapsed().as_millis() as u64,
                            stamp,
                            event: EscalationStreamEvent::Done {
                                total_chars: 0,
                                truncated_at_limit: false,
                            },
                        });
                    }
                });
                self.in_flight_fg.insert(
                    stamp.cap_id,
                    ForegroundTaskHandle {
                        abort_handle: handle.abort_handle(),
                        cancel_flag: Some(cancel_flag),
                    },
                );
            }
            TurnEffect::SubmitDelegation {
                cap,
                harness: _,
                spec,
            } => {
                let receipt = cap.consume_into_receipt();
                let submit_res = if spec.is_builtin_delegation {
                    self.tool_runtime.background_hub.submit_delegation(
                        spec.goal,
                        spec.user_text.clone(),
                        spec.session_summary,
                        spec.recent_entries,
                        self.push_tx.clone(),
                    )
                } else if let Some(tool) = self.tool_runtime.registry.get(&spec.tool_name) {
                    self.tool_runtime.background_hub.submit_background_tool(
                        tool,
                        spec.arguments,
                        self.push_tx.clone(),
                    )
                } else {
                    Err(format!("unknown background tool: {}", spec.tool_name))
                };
                sync_queue.push_back(TurnEvent::DelegationSubmitResult {
                    now_ms: self.now_ms(),
                    receipt,
                    call_id: spec.call_id,
                    tool_name: spec.tool_name,
                    side_effect: spec.side_effect,
                    user_text: spec.user_text,
                    tool_call_xml: spec.tool_call_xml,
                    result: submit_res,
                });
            }
            TurnEffect::CancelDelegation {
                call_id,
                turn_epoch,
                user_text,
                tool_call_xml,
                task_id,
                cancel_all,
            } => {
                if cancel_all {
                    self.tool_runtime.background_hub.cancel_all();
                } else {
                    let cancelled_event = self
                        .tool_runtime
                        .background_hub
                        .cancel_task(task_id.as_deref(), None);
                    sync_queue.push_back(TurnEvent::BackgroundTaskCancelled {
                        now_ms: self.now_ms(),
                        call_id,
                        turn_epoch,
                        user_text,
                        tool_call_xml,
                        requested_task_id: task_id,
                        cancelled_event,
                    });
                }
            }
            TurnEffect::AbortForeground { cap_id } => {
                if let Some(h) = self.in_flight_fg.remove(&cap_id) {
                    if let Some(flag) = h.cancel_flag {
                        flag.store(true, Ordering::Release);
                    }
                    h.abort_handle.abort();
                }
                if let Some(ticket) = self.external_ticket.take() {
                    ticket.surrender();
                }
            }
            TurnEffect::ComputeSummary {
                ws_epoch,
                summary_epoch,
                harness: _,
                job,
            } => {
                if self.tool_runtime.summary_coordinator.is_in_flight() {
                    return;
                }
                let evicted_count = job.evicted_entries.len();
                let pending_tokens = job.pending_tokens;
                let tx = self.ev_tx.clone();
                let t0 = self.t0;
                let _ = self.tool_runtime.summary_coordinator.maybe_spawn_http(
                    ws_epoch,
                    summary_epoch,
                    job,
                    move |epoch, up_to_seq, res| async move {
                        let _ = tx.send(TurnEvent::SummaryComputed {
                            now_ms: t0.elapsed().as_millis() as u64,
                            summary_epoch: epoch,
                            up_to_seq,
                            evicted_count,
                            pending_tokens,
                            result: res.map_err(|e| e.to_string()),
                        });
                    },
                );
            }
            TurnEffect::ResetSummaryEpoch {
                ws_epoch,
                summary_epoch,
            } => {
                self.tool_runtime
                    .summary_coordinator
                    .reset_epoch(ws_epoch, summary_epoch);
            }
        }
    }
}

impl<P: TurnPolicyHook> Drop for TurnSessionShell<P> {
    fn drop(&mut self) {
        for (_, h) in self.in_flight_fg.drain() {
            if let Some(flag) = h.cancel_flag {
                flag.store(true, Ordering::Release);
            }
            h.abort_handle.abort();
        }
        if let Some(ticket) = self.external_ticket.take() {
            ticket.surrender();
        }
    }
}
