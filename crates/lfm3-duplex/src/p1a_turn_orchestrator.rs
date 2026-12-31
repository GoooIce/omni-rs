//! Thin asynchronous Tokio effect-pump shell (`TurnSessionShell`) driving the pure Sans-I/O
//! [`crate::turn_core::TurnStateCore`] kernel, unified 3-entry [`crate::execution::ExecutionRuntime`],
//! linear [`crate::turn_core::ExternalStreamTicket`], narrow 2-entry-point
//! [`crate::turn_core::SessionPort`], and unified [`crate::turn_core::FlywheelJsonlProjection`]
//! persistence (`ADR-0025`).
//!
//! Zero business-logic locks, zero duplicate `turn_epoch` counters, zero `push_tx` bypass,
//! zero duplicate announcement queues, and zero foreground task maps live here: all turn
//! invariants reside exclusively inside `turn_core`, and all execution runners reside exclusively
//! inside `execution/`.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::sync::mpsc as tokio_mpsc;

use crate::{
    audio_transport::{DownlinkPacket, DuplexAudioTransport},
    error::Result,
    execution::{ExecEventStream, ExecutionRuntime},
    execution_harness::ExecutionHarness,
    p1a_event_log::{EventLogger, FlywheelAudioRecorder},
    p1a_protocol::P1aClientControl,
    p1a_server::{P1aHostServices, P1aServerMetadata},
    transcriber::{TranscriptReceiver, TurnTranscriberPort},
    turn_core::{
        ExecCommand, ExternalStreamTicket, SessionAction, SessionOutcome, SessionPort,
        TransportEgress, TransportIngress, TurnCoreConfig, TurnEffect, TurnEvent, TurnPolicyHook,
        TurnSnapshot, TurnStateCore,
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

/// Thin single-owner Tokio event-loop shell around [`TurnStateCore`] and [`ExecutionRuntime`].
///
/// Owned exclusively by the active duplex session task (no internal `Mutex`), translating
/// transport frames, timer deadlines, `ExecutionRuntime` events, and `SessionPort` outcomes into
/// `TurnEvent`s and executing capability-authorized `TurnEffect`s.
pub(crate) struct TurnSessionShell<P: TurnPolicyHook = RuntimePolicyHook> {
    core: Option<TurnStateCore<P>>,
    t0: Instant,
    session: Arc<dyn SessionPort>,
    exec_runtime: Arc<ExecutionRuntime>,
    exec_rx: Option<ExecEventStream>,
    event_logger: Arc<EventLogger>,
    route_feature_dumper: Arc<EventLogger>,
    flywheel_audio: Arc<FlywheelAudioRecorder>,
    ev_tx: tokio_mpsc::UnboundedSender<TurnEvent>,
    ev_rx: tokio_mpsc::UnboundedReceiver<TurnEvent>,
    transcriber: Arc<dyn TurnTranscriberPort>,
    transcript_rx: Option<TranscriptReceiver>,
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
        exec_runtime: Arc<ExecutionRuntime>,
        host_services: &P1aHostServices,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        harness: Arc<ExecutionHarness>,
        pending_announcements_gauge: Arc<AtomicUsize>,
    ) -> Self {
        let policy = host_services.policy.clone();
        Self::new_with_policy(
            ws_epoch,
            meta,
            active_audio_temperature,
            session,
            exec_runtime,
            host_services,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            harness,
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
        exec_runtime: Arc<ExecutionRuntime>,
        host_services: &P1aHostServices,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        harness: Arc<ExecutionHarness>,
        pending_announcements_gauge: Arc<AtomicUsize>,
        policy: P,
    ) -> Self {
        let core_cfg = Self::build_core_config(
            ws_epoch,
            meta,
            active_audio_temperature,
            &exec_runtime,
            host_services,
            harness,
        );
        Self::from_core(
            ws_epoch,
            TurnStateCore::with_policy(core_cfg, policy),
            session,
            exec_runtime,
            host_services,
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            pending_announcements_gauge,
        )
    }

    pub(crate) fn build_core_config(
        ws_epoch: u64,
        meta: &P1aServerMetadata,
        active_audio_temperature: f32,
        exec_runtime: &ExecutionRuntime,
        host_services: &P1aHostServices,
        harness: Arc<ExecutionHarness>,
    ) -> TurnCoreConfig {
        let snap = exec_runtime.snapshot();
        TurnCoreConfig {
            ws_epoch,
            tools_enabled: meta.tools_enabled,
            tool_routing_mode: snap.tool_routing_mode,
            tool_router_enabled: meta.tools_enabled && snap.tool_router_enabled,
            escalation_enabled: snap.escalation_enabled,
            escalation_model: snap.escalation_model,
            escalation_max_chars: snap.escalation_max_chars,
            escalation_filler_enabled: snap.escalation_filler_enabled,
            escalation_filler_grace_ms: snap.escalation_filler_grace_ms,
            escalation_first_clause_ms: snap.escalation_first_clause_ms,
            escalation_total_ms: snap.escalation_total_ms,
            tier1_single_tool_budget_ms: snap.tier1_single_tool_budget_ms,
            tier1_total_tool_budget_ms: snap.tier1_total_tool_budget_ms,
            tier1_max_tool_rounds: snap.tier1_max_tool_rounds,
            background_delegation_enabled: snap.background_delegation_enabled,
            summary_enabled: snap.summary_enabled,
            filler_grace_ms: host_services.filler_grace_ms,
            idle_asr_delay_ms: 320,
            sidecar_asr_enabled: host_services.sidecar_asr_enabled,
            sidecar_asr_timeout_ms: host_services.sidecar_asr_timeout_ms,
            announcement_idle_ms: host_services.announcement_idle_ms,
            confirmation_timeout_ms: host_services.confirmation_timeout.as_millis() as u64,
            max_concurrent_background: snap.max_concurrent_background,
            initial_harness: harness,
            filler_cache: Arc::clone(&host_services.filler_cache),
            tool_specs: snap.tool_specs,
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
        ws_epoch: u64,
        core: TurnStateCore<P>,
        session: Arc<dyn SessionPort>,
        exec_runtime: Arc<ExecutionRuntime>,
        host_services: &P1aHostServices,
        event_logger: Arc<EventLogger>,
        route_feature_dumper: Arc<EventLogger>,
        flywheel_audio: Arc<FlywheelAudioRecorder>,
        pending_announcements_gauge: Arc<AtomicUsize>,
    ) -> Self {
        let transcriber = Arc::clone(&host_services.transcriber);
        let transcript_rx = transcriber.subscribe();
        let exec_rx = exec_runtime.bind_session(ws_epoch);
        let (ev_tx, ev_rx) = tokio_mpsc::unbounded_channel();
        Self {
            core: Some(core),
            t0: Instant::now(),
            session,
            exec_runtime,
            exec_rx: Some(exec_rx),
            event_logger,
            route_feature_dumper,
            flywheel_audio,
            ev_tx,
            ev_rx,
            transcriber,
            transcript_rx: Some(transcript_rx),
            external_ticket: None,
            pending_announcements_gauge,
        }
    }

    /// Consumes the shell and returns the underlying [`TurnStateCore`] for `DuplexHost::close_session`.
    pub(crate) fn into_core(mut self) -> TurnStateCore<P> {
        let _ = self.exec_runtime.dispatch(ExecCommand::CancelAllBackground);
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
                exec_ev = async {
                    match self.exec_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                }, if self.exec_rx.is_some() => {
                    match exec_ev {
                        Some(event) => {
                            return Some(TurnEvent::Exec {
                                now_ms: self.now_ms(),
                                event,
                            });
                        }
                        None => {
                            self.exec_rx = None;
                        }
                    }
                }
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
        media_ref_16k: Option<Vec<f32>>,
        capture_ts_ms: u64,
        inbound_queue_empty: bool,
    ) -> Vec<ShellEgressAction> {
        self.drive(TurnEvent::Transport {
            now_ms: self.now_ms(),
            ingress: TransportIngress::UplinkAudioChunk {
                seq,
                dropped_before,
                pcm_16k,
                media_ref_16k,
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
                    TransportEgress::PlaybackGain(directive) => {
                        outgoing.push(ShellEgressAction::Send(DownlinkPacket::PlaybackGain(
                            directive,
                        )));
                    }
                    TransportEgress::CloseSuperseded => {
                        outgoing.push(ShellEgressAction::Send(DownlinkPacket::CloseSuperseded));
                    }
                }
            }

            // 3. Execute capability-authorized effects via SessionPort & ExecutionRuntime.
            for effect in delta.effects {
                self.dispatch_effect(effect);
            }
        }

        self.pending_announcements_gauge.store(
            self.core_ref().snapshot().pending_announcements,
            Ordering::Release,
        );
        outgoing
    }

    fn dispatch_effect(&mut self, effect: TurnEffect) {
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
            TurnEffect::Exec(cmd) => {
                if matches!(cmd, ExecCommand::CancelForegroundEpoch { .. })
                    && let Some(ticket) = self.external_ticket.take()
                {
                    ticket.surrender();
                }
                let _ = self.exec_runtime.dispatch(cmd);
            }
        }
    }
}

impl<P: TurnPolicyHook> Drop for TurnSessionShell<P> {
    fn drop(&mut self) {
        if let Some(ticket) = self.external_ticket.take() {
            ticket.surrender();
        }
    }
}
