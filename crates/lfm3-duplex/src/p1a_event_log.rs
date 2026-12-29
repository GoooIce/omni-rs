//! Crate-private structured JSONL observability logger and canonical payload builders for
//! `serve-p1a` (UTC ISO-8601 timestamps, `kv_compacted`, chunk telemetry, user ASR, and route
//! feature traces).

use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};

use crate::{
    error::{DuplexError, Result},
    live_session::{LiveP1aChunkOutput, LiveUserTranscript},
    p1a_stepper::KvCompactionStats,
    protocol::AUDIO_OUT_SAMPLE_RATE,
    tool_router::{ToolRouteDecision, ToolRoutingMode},
};

/// Formats a `SystemTime` as a UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`)
/// using Howard Hinnant's civil-from-days conversion (zero external dependencies).
pub(crate) fn format_utc_iso8601(time: SystemTime) -> String {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();
    let days = (total_secs / 86_400) as i64;
    let rem = total_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Constructs the canonical `kv_compacted` JSON payload shared across all compaction sites
/// (`step_chunk`, `post_turn_asr`, `tool_response_speak`, `background_announcement_speak`,
/// and direct-speak fallbacks).
pub(crate) fn build_kv_compacted_payload(
    chunk_index: Option<u64>,
    turn_id: u64,
    trigger: &str,
    stats: Option<KvCompactionStats>,
) -> Value {
    let mut payload = match chunk_index {
        Some(chunk_index) => json!({
            "chunk_index": chunk_index,
            "turn_id": turn_id,
            "trigger": trigger,
        }),
        None => json!({
            "turn_id": turn_id,
            "trigger": trigger,
        }),
    };
    if let Some(stats) = stats {
        payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
        payload["prefill_tokens"] = json!(stats.prefill_tokens);
        payload["rebuild_ms"] = json!(stats.rebuild_ms);
    }
    payload
}

/// Thread-safe append-only JSONL structured event logger for `serve-p1a` sessions and route
/// feature dumps.
pub(crate) struct EventLogger {
    path: Option<PathBuf>,
    writer: Mutex<Option<BufWriter<File>>>,
}

impl EventLogger {
    pub(crate) fn open(path: Option<PathBuf>) -> Result<Self> {
        let writer = if let Some(ref p) = path {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    DuplexError::Protocol(format!(
                        "create log-file parent dir {}: {e}",
                        parent.display()
                    ))
                })?;
            }
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .map_err(|e| {
                    DuplexError::Protocol(format!("open log-file {}: {e}", p.display()))
                })?;
            Some(BufWriter::new(file))
        } else {
            None
        };
        Ok(Self {
            path,
            writer: Mutex::new(writer),
        })
    }

    pub(crate) fn path_string(&self) -> Option<String> {
        self.path.as_ref().map(|p| p.display().to_string())
    }

    pub(crate) fn log(&self, ws_epoch: u64, event: &str, data: Value) {
        let Ok(mut guard) = self.writer.lock() else {
            return;
        };
        let Some(writer) = guard.as_mut() else {
            return;
        };
        let record = json!({
            "ts": format_utc_iso8601(SystemTime::now()),
            "ws_epoch": ws_epoch,
            "event": event,
            "data": data,
        });
        if let Ok(line) = serde_json::to_string(&record) {
            let _ = writeln!(writer, "{line}");
            let _ = writer.flush();
        }
    }

    pub(crate) fn log_raw(&self, record: Value) {
        let Ok(mut guard) = self.writer.lock() else {
            return;
        };
        let Some(writer) = guard.as_mut() else {
            return;
        };
        if let Ok(line) = serde_json::to_string(&record) {
            let _ = writeln!(writer, "{line}");
            let _ = writer.flush();
        }
    }

    /// Emits a unified `kv_compacted` event using [`build_kv_compacted_payload`].
    pub(crate) fn log_kv_compacted(
        &self,
        ws_epoch: u64,
        chunk_index: Option<u64>,
        turn_id: u64,
        trigger: &str,
        stats: Option<KvCompactionStats>,
    ) {
        let payload = build_kv_compacted_payload(chunk_index, turn_id, trigger, stats);
        self.log(ws_epoch, "kv_compacted", payload);
    }

    /// Logs all high-frequency per-chunk observability events (`speak_onset`, `barge_in`,
    /// `speak_done`, `backchannel`, `idle_lead_reset`, `listen_guardrail_reset`, `kv_compacted`,
    /// `clause_emit`, `echo_suppressed`) and mirrors concise diagnostics to `stderr`.
    pub(crate) fn log_chunk_observability(&self, ws_epoch: u64, out: &LiveP1aChunkOutput) {
        let audio_samples = out.audio_pcm_24k.as_ref().map_or(0, Vec::len);
        let chunk_audio_ms = ((audio_samples as u64) * 1000) / u64::from(AUDIO_OUT_SAMPLE_RATE);
        if let Some(ref ev_name) = out.event {
            match ev_name.as_str() {
                "SPEAK_ONSET" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] SPEAK_ONSET ch=#{} p_spk={:.3} rms={:.1}dB snr={:+.1}dB ttfa={:.1}ms",
                        out.chunk_index,
                        out.p_spk,
                        out.rms_db,
                        out.snr_db,
                        out.ttfa_first_audio_ms.unwrap_or(0.0),
                    );
                    self.log(
                        ws_epoch,
                        "speak_onset",
                        json!({
                            "chunk_index": out.chunk_index,
                            "turn_id": out.turn_id,
                            "p_spk": out.p_spk,
                            "rms_db": out.rms_db,
                            "snr_db": out.snr_db,
                            "ttfa_first_audio_ms": out.ttfa_first_audio_ms,
                        }),
                    );
                }
                "YIELD_BARGE_IN" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] BARGE_IN ch=#{} clause=#{} p_barge={:.3} rms={:.1}dB snr={:+.1}dB resid={:.1}dB corr={:.2} flush={}",
                        out.chunk_index,
                        out.clause_index,
                        out.p_barge,
                        out.rms_db,
                        out.snr_db,
                        out.echo_resid_rms_db,
                        out.echo_corr,
                        out.flush_playback,
                    );
                    self.log(
                        ws_epoch,
                        "barge_in",
                        json!({
                            "chunk_index": out.chunk_index,
                            "turn_id": out.turn_id,
                            "clause_index": out.clause_index,
                            "p_barge": out.p_barge,
                            "rms_db": out.rms_db,
                            "snr_db": out.snr_db,
                            "echo_resid_rms_db": out.echo_resid_rms_db,
                            "echo_corr": out.echo_corr,
                            "flush_playback": out.flush_playback,
                        }),
                    );
                }
                "UTTERANCE_EOS" | "UTTERANCE_MAXLEN_STOP" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] SPEAK_DONE ch=#{} event={} clauses={} total_audio_ms={}",
                        out.chunk_index, ev_name, out.clause_index, out.turn_audio_ms,
                    );
                    self.log(
                        ws_epoch,
                        "speak_done",
                        json!({
                            "chunk_index": out.chunk_index,
                            "turn_id": out.turn_id,
                            "reason": ev_name,
                            "clauses": out.clause_index,
                            "total_audio_ms": out.turn_audio_ms,
                        }),
                    );
                }
                "BACKCHANNEL" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] BACKCHANNEL ch=#{} p_bc={:.3} text={:?}",
                        out.chunk_index, out.p_bc, out.text_delta,
                    );
                    self.log(
                        ws_epoch,
                        "backchannel",
                        json!({
                            "chunk_index": out.chunk_index,
                            "p_bc": out.p_bc,
                            "text": out.text_delta,
                        }),
                    );
                }
                "IDLE_LEAD_RESET" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] IDLE_LEAD_RESET ch=#{} rms={:.1}dB",
                        out.chunk_index, out.rms_db,
                    );
                    self.log(
                        ws_epoch,
                        "idle_lead_reset",
                        json!({
                            "chunk_index": out.chunk_index,
                            "rms_db": out.rms_db,
                        }),
                    );
                }
                "LISTEN_GUARDRAIL_RESET" => {
                    eprintln!(
                        "[serve-p1a ws#{ws_epoch}] LISTEN_GUARDRAIL_RESET ch=#{} rms={:.1}dB",
                        out.chunk_index, out.rms_db,
                    );
                    let mut payload = json!({
                        "chunk_index": out.chunk_index,
                        "rms_db": out.rms_db,
                    });
                    if let Some(stats) = out.kv_compaction {
                        payload["rebuild_mode"] = json!(stats.rebuild_mode.as_str());
                        payload["prefill_tokens"] = json!(stats.prefill_tokens);
                        payload["rebuild_ms"] = json!(stats.rebuild_ms);
                    }
                    self.log(ws_epoch, "listen_guardrail_reset", payload);
                }
                _ => {}
            }
        }
        if out.kv_compacted {
            if let Some(stats) = out.kv_compaction {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?} mode={} prefill_tokens={} rebuild_ms={:.3}",
                    out.chunk_index,
                    out.turn_id,
                    out.event,
                    stats.rebuild_mode.as_str(),
                    stats.prefill_tokens,
                    stats.rebuild_ms,
                );
            } else {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] KV_COMPACTED ch=#{} turn=#{} event={:?}",
                    out.chunk_index, out.turn_id, out.event,
                );
            }
            self.log_kv_compacted(
                ws_epoch,
                Some(out.chunk_index),
                out.turn_id,
                out.event.as_deref().unwrap_or("step_chunk"),
                out.kv_compaction,
            );
        }
        if !out.text_delta.is_empty()
            && out.event.as_deref() != Some("BACKCHANNEL")
            && crate::clause_audio::count_visible_chars(&out.text_delta) > 0
        {
            eprintln!(
                "[serve-p1a ws#{ws_epoch}] CLAUSE_EMIT ch=#{} clause=#{} chars={} audio_ms={} text={:?}",
                out.chunk_index,
                out.clause_index,
                out.text_delta.chars().count(),
                chunk_audio_ms,
                out.text_delta,
            );
            self.log(
                ws_epoch,
                "clause_emit",
                json!({
                    "chunk_index": out.chunk_index,
                    "turn_id": out.turn_id,
                    "clause_index": out.clause_index,
                    "chars": out.text_delta.chars().count(),
                    "audio_ms": chunk_audio_ms,
                    "text": out.text_delta,
                }),
            );
        }
        if out.echo_suppressed {
            eprintln!(
                "[serve-p1a ws#{ws_epoch}] ECHO_SUPPRESSED ch=#{} clause=#{} p_barge={:.3} rms={:.1}dB resid={:.1}dB corr={:.2}",
                out.chunk_index,
                out.clause_index,
                out.p_barge,
                out.rms_db,
                out.echo_resid_rms_db,
                out.echo_corr,
            );
            self.log(
                ws_epoch,
                "echo_suppressed",
                json!({
                    "chunk_index": out.chunk_index,
                    "turn_id": out.turn_id,
                    "clause_index": out.clause_index,
                    "p_barge": out.p_barge,
                    "rms_db": out.rms_db,
                    "echo_resid_rms_db": out.echo_resid_rms_db,
                    "echo_corr": out.echo_corr,
                }),
            );
        }
    }

    /// Logs a `user_asr` event (and matching `kv_compacted` if compaction occurred).
    pub(crate) fn log_user_asr(&self, ws_epoch: u64, tr: &LiveUserTranscript) {
        eprintln!(
            "[serve-p1a ws#{ws_epoch}] USER_ASR turn=#{} ms={:.1} (prep={:.1} prefill={:.1} dec={:.1} steps={} audio={}ms) interrupted={} skipped={} kv_compacted={} text={:?}",
            tr.turn_id,
            tr.asr_ms,
            tr.prepare_audio_ms,
            tr.prefill_ms,
            tr.decode_ms,
            tr.decode_steps,
            tr.audio_ms,
            tr.interrupted,
            tr.skipped,
            tr.kv_compacted,
            tr.text,
        );
        self.log(
            ws_epoch,
            "user_asr",
            json!({
                "turn_id": tr.turn_id,
                "asr_ms": tr.asr_ms,
                "prepare_audio_ms": tr.prepare_audio_ms,
                "prefill_ms": tr.prefill_ms,
                "decode_ms": tr.decode_ms,
                "decode_steps": tr.decode_steps,
                "audio_ms": tr.audio_ms,
                "interrupted": tr.interrupted,
                "skipped": tr.skipped,
                "text": tr.text,
            }),
        );
        if tr.kv_compacted {
            if let Some(stats) = tr.kv_compaction {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] KV_COMPACTED turn=#{} trigger=post_turn_asr mode={} prefill_tokens={} rebuild_ms={:.3}",
                    tr.turn_id,
                    stats.rebuild_mode.as_str(),
                    stats.prefill_tokens,
                    stats.rebuild_ms,
                );
            } else {
                eprintln!(
                    "[serve-p1a ws#{ws_epoch}] KV_COMPACTED turn=#{} trigger=post_turn_asr",
                    tr.turn_id,
                );
            }
            self.log_kv_compacted(
                ws_epoch,
                None,
                tr.turn_id,
                "post_turn_asr",
                tr.kv_compaction,
            );
        }
    }

    /// Logs an empty-ASR `unified_route_trace` event and matching raw route feature record.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn log_unified_route_empty_asr(
        &self,
        route_feature_dumper: &EventLogger,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        chunk_index: u64,
        user_text: &str,
        asr_ms: f64,
        h_t_dim: usize,
        h_t_l2_norm: f64,
        onset_h_t: &[f32],
    ) {
        eprintln!(
            "[serve-p1a ws#{ws_epoch}] UNIFIED_ROUTE turn=#{} ch=#{} asr_ms={:.1} empty_asr={:?} -> resume_listening (h_dim={} l2={:.3})",
            turn_id, chunk_index, asr_ms, user_text, h_t_dim, h_t_l2_norm,
        );
        self.log(
            ws_epoch,
            "unified_route_trace",
            json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "chunk_index": chunk_index,
                "user_text": user_text,
                "asr_ms": asr_ms,
                "raw_choice": "empty_asr_resume_listening",
                "resolved_route": "resume_listening",
                "confidence": 1.0,
                "probabilities": {},
                "router_latency_ms": 0.0,
                "h_t_dim": h_t_dim,
                "h_t_l2_norm": h_t_l2_norm,
            }),
        );
        route_feature_dumper.log_raw(json!({
            "ts": format_utc_iso8601(SystemTime::now()),
            "ws_epoch": ws_epoch,
            "turn_id": turn_id,
            "turn_epoch": turn_epoch,
            "chunk_index": chunk_index,
            "user_text": user_text,
            "asr_ms": asr_ms,
            "raw_choice": "empty_asr_resume_listening",
            "resolved_route": "resume_listening",
            "confidence": 1.0,
            "probabilities": {},
            "router_latency_ms": 0.0,
            "h_t_dim": h_t_dim,
            "h_t_l2_norm": h_t_l2_norm,
            "h_t": onset_h_t,
        }));
    }

    /// Logs a routed `unified_route_trace` event and matching raw route feature record.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn log_unified_route_decision(
        &self,
        route_feature_dumper: &EventLogger,
        ws_epoch: u64,
        turn_id: u64,
        turn_epoch: u64,
        chunk_index: u64,
        user_text: &str,
        asr_ms: f64,
        decision: &ToolRouteDecision,
        resolved_route: &str,
        h_t_dim: usize,
        h_t_l2_norm: f64,
        onset_h_t: &[f32],
    ) {
        eprintln!(
            "[serve-p1a ws#{ws_epoch}] UNIFIED_ROUTE turn=#{} ch=#{} asr_ms={:.1} choice={} -> {} conf={:.3} router_ms={:.1} fallback={:?} h_dim={} l2={:.3} user={:?}",
            turn_id,
            chunk_index,
            asr_ms,
            decision.raw_choice,
            resolved_route,
            decision.confidence,
            decision.latency_ms,
            decision.fallback_reason,
            h_t_dim,
            h_t_l2_norm,
            user_text,
        );
        self.log(
            ws_epoch,
            "unified_route_trace",
            json!({
                "turn_id": turn_id,
                "turn_epoch": turn_epoch,
                "chunk_index": chunk_index,
                "user_text": user_text,
                "asr_ms": asr_ms,
                "raw_choice": decision.raw_choice,
                "resolved_route": resolved_route,
                "selected_tool": decision.selected_tool,
                "escalate_foreground": decision.escalate_foreground,
                "confidence": decision.confidence,
                "probabilities": decision.probabilities,
                "router_latency_ms": decision.latency_ms,
                "fallback_reason": decision.fallback_reason,
                "h_t_dim": h_t_dim,
                "h_t_l2_norm": h_t_l2_norm,
            }),
        );
        route_feature_dumper.log_raw(json!({
            "ts": format_utc_iso8601(SystemTime::now()),
            "ws_epoch": ws_epoch,
            "turn_id": turn_id,
            "turn_epoch": turn_epoch,
            "chunk_index": chunk_index,
            "user_text": user_text,
            "asr_ms": asr_ms,
            "raw_choice": decision.raw_choice,
            "resolved_route": resolved_route,
            "selected_tool": decision.selected_tool,
            "escalate_foreground": decision.escalate_foreground,
            "confidence": decision.confidence,
            "probabilities": decision.probabilities,
            "router_latency_ms": decision.latency_ms,
            "fallback_reason": decision.fallback_reason,
            "h_t_dim": h_t_dim,
            "h_t_l2_norm": h_t_l2_norm,
            "h_t": onset_h_t,
        }));
    }

    /// Logs a post-arbitrate / two-stage `tool_router_decision` event.
    pub(crate) fn log_tool_router_decision(
        &self,
        ws_epoch: u64,
        call_id: &str,
        routing_mode: ToolRoutingMode,
        candidate_tool: &str,
        user_text: &str,
        decision: &ToolRouteDecision,
    ) {
        eprintln!(
            "[serve-p1a ws#{ws_epoch}] TOOL_ROUTER mode={} candidate={} -> selected={:?} raw={} conf={:.3} ms={:.1} fallback={:?} user={:?}",
            routing_mode.as_str(),
            candidate_tool,
            decision.selected_tool,
            decision.raw_choice,
            decision.confidence,
            decision.latency_ms,
            decision.fallback_reason,
            user_text,
        );
        self.log(
            ws_epoch,
            "tool_router_decision",
            json!({
                "call_id": call_id,
                "routing_mode": routing_mode.as_str(),
                "candidate_tool": candidate_tool,
                "selected_tool": decision.selected_tool,
                "raw_choice": decision.raw_choice,
                "confidence": decision.confidence,
                "probabilities": decision.probabilities,
                "latency_ms": decision.latency_ms,
                "fallback_reason": decision.fallback_reason,
                "user_text": user_text,
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p1a_stepper::KvRebuildMode;
    use std::time::Duration;

    #[test]
    fn kv_compacted_payload_matches_chunk_and_asr_schemas() {
        let stats = KvCompactionStats {
            rebuild_mode: KvRebuildMode::PrefixRebuild,
            prefill_tokens: 42,
            rebuild_ms: 12.5,
        };
        let with_chunk = build_kv_compacted_payload(Some(7), 3, "tool_response_speak", Some(stats));
        assert_eq!(with_chunk["chunk_index"], 7);
        assert_eq!(with_chunk["turn_id"], 3);
        assert_eq!(with_chunk["trigger"], "tool_response_speak");
        assert_eq!(with_chunk["rebuild_mode"], "prefix_rebuild");
        assert_eq!(with_chunk["prefill_tokens"], 42);
        assert_eq!(with_chunk["rebuild_ms"], 12.5);

        let without_chunk = build_kv_compacted_payload(None, 4, "post_turn_asr", None);
        assert!(without_chunk.get("chunk_index").is_none());
        assert_eq!(without_chunk["turn_id"], 4);
        assert_eq!(without_chunk["trigger"], "post_turn_asr");
        assert!(without_chunk.get("rebuild_mode").is_none());
    }

    #[test]
    fn event_logger_writes_kv_compacted_jsonl_line() {
        let log_path = std::env::temp_dir().join(format!(
            "lfm3_duplex_event_log_test_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);

        let logger = EventLogger::open(Some(log_path.clone())).unwrap();
        logger.log_kv_compacted(
            2,
            Some(9),
            1,
            "step_chunk",
            Some(KvCompactionStats {
                rebuild_mode: KvRebuildMode::CheckpointRestore,
                prefill_tokens: 16,
                rebuild_ms: 3.25,
            }),
        );

        let raw = std::fs::read_to_string(&log_path).unwrap();
        let rec: Value = serde_json::from_str(raw.trim()).unwrap();
        assert_eq!(rec["ws_epoch"], 2);
        assert_eq!(rec["event"], "kv_compacted");
        assert_eq!(rec["data"]["chunk_index"], 9);
        assert_eq!(rec["data"]["turn_id"], 1);
        assert_eq!(rec["data"]["trigger"], "step_chunk");
        assert_eq!(rec["data"]["rebuild_mode"], "checkpoint_restore");
        assert_eq!(rec["data"]["prefill_tokens"], 16);
        assert!(rec["ts"].as_str().unwrap().ends_with('Z'));

        let _ = std::fs::remove_file(&log_path);
    }

    #[test]
    fn utc_iso8601_handles_epoch_and_leap_day() {
        assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2024-02-29T23:59:59.999Z
        let leap = UNIX_EPOCH + Duration::from_secs(1_709_251_199) + Duration::from_millis(999);
        assert_eq!(format_utc_iso8601(leap), "2024-02-29T23:59:59.999Z");
    }
}
