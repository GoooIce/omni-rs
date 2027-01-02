//! Strongly-typed RFC 6455 WebSocket & HTTP `/api/health` wire protocol contracts for
//! `lfm3-duplex serve-p1a`.
//!
//! Single source of truth for all server-to-client (downlink) JSON message variants
//! (`ready`, `telemetry`, `user_transcript`, `reset_ok`, `config_ok`, `pong`, `error`,
//! `superseded`, `tool_call_event`, `background_task_event`) and all client-to-server (uplink)
//! JSON control commands (`reset`, `config`, `ping`, `cancel_task`, `confirm_tool`,
//! `client_telemetry`).
//! Wire keys and nullable fields are kept 100% compatible with `p1a_ui.html`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    acoustic_frontend::PlaybackGainDirective,
    live_session::{LiveP1aChunkOutput, LiveUserTranscript},
};

fn is_false(v: &bool) -> bool {
    !*v
}

/// Executor side-effect classification enforced by the `Side-effect gate` (ADR-0021).
///
/// `ReadOnly` tools run without user confirmation; `Mutating` tools require single-use spoken
/// or UI approval. MCP tools without `readOnlyHint: true` default conservatively to `Mutating`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSideEffect {
    ReadOnly,
    Mutating,
}

impl ToolSideEffect {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Mutating => "mutating",
        }
    }
}

/// Execution lifecycle mode for dual-mode async tools (ADR-0021).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecMode {
    /// Bound to the current `turn_epoch`; cancelled immediately on hard barge-in.
    Foreground,
    /// Bound to a cross-turn `task_id`; survives ordinary turns until finished, timed out,
    /// or explicitly cancelled.
    Background,
}

impl ToolExecMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::Background => "background",
        }
    }
}

/// Lifecycle state shared by foreground tool calls and background delegation tasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncTaskStatus {
    Running,
    AwaitingConfirmation,
    Completed,
    Cancelled,
    Failed,
    TimedOut,
}

impl AsyncTaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::AwaitingConfirmation => "awaiting_confirmation",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
        }
    }
}

/// All client-to-server JSON control commands accepted on `GET /ws`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum P1aClientControl {
    Reset {
        #[serde(default)]
        seed: Option<u64>,
        #[serde(default)]
        audio_temperature: Option<f32>,
    },
    Config {
        #[serde(default)]
        audio_temperature: Option<f32>,
    },
    Ping {
        #[serde(default)]
        ts: Option<Value>,
    },
    CancelTask {
        task_id: String,
    },
    ConfirmTool {
        call_id: String,
        approved: bool,
    },
    /// Backward-compatible client telemetry frame reporting backpressure dropped uplink chunks.
    ClientTelemetry {
        #[serde(default)]
        dropped_chunks: u64,
        #[serde(default)]
        in_flight_chunks: Option<u32>,
        #[serde(default)]
        client_ts_ms: Option<u64>,
    },
}

/// All server-to-client JSON messages emitted on `GET /ws`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum P1aServerMessage {
    Ready {
        protocol: String,
        model: String,
        gates: String,
        backend: String,
        precision: String,
        audio_in_hz: u32,
        audio_out_hz: u32,
        chunk_ms: u32,
        in_samples_per_chunk: usize,
        audio_temperature: f32,
        speak_mode: String,
        live_mic_conditioner: bool,
        tau_speak: f32,
        tau_bc: f32,
        tau_barge: f32,
        session_epoch: u64,
    },
    Telemetry {
        chunk_index: u64,
        turn_id: u64,
        state: String,
        event: Option<String>,
        flush_playback: bool,
        text_delta: String,
        audio_samples: usize,
        clause_index: usize,
        p_spk: f64,
        p_bc: f64,
        p_barge: f64,
        echo_corr: f64,
        echo_suppressed: bool,
        rms_db: f64,
        snr_db: f64,
        is_speech: bool,
        latency_ms: f64,
        gate_ms: f64,
        ttfa_mixed_ms: Option<f64>,
        ttfa_first_audio_ms: Option<f64>,
        audio_temperature: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        response_source: Option<String>,
    },
    UserTranscript {
        turn_id: u64,
        text: String,
        asr_ms: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        eou_ms: Option<f64>,
        interrupted: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        skipped: bool,
    },
    ResetOk {
        audio_temperature: f32,
    },
    ConfigOk {
        audio_temperature: f32,
    },
    Pong {
        ts: Option<Value>,
    },
    Error {
        message: String,
    },
    Superseded {
        message: String,
    },
    ToolCallEvent {
        call_id: String,
        tool_name: String,
        mode: ToolExecMode,
        side_effect: ToolSideEffect,
        status: AsyncTaskStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_epoch: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        task_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elapsed_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        awaiting_confirmation: bool,
    },
    BackgroundTaskEvent {
        task_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_name: Option<String>,
        status: AsyncTaskStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elapsed_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        queued_for_announcement: bool,
    },
    /// Smooth playback gain ramp directive (`SoftDuck` / `Resume` / `RestoreUnity`) for Defense Line 2.
    PlaybackGain {
        #[serde(flatten)]
        directive: PlaybackGainDirective,
    },
}

impl P1aServerMessage {
    /// Builds a `telemetry` downlink message from one 160 ms `LiveP1aChunkOutput`, preserving
    /// the exact decimal rounding used on the wire.
    pub fn from_chunk_output(out: &LiveP1aChunkOutput) -> Self {
        let audio_samples = out.audio_pcm_24k.as_ref().map_or(0, Vec::len);
        Self::Telemetry {
            chunk_index: out.chunk_index,
            turn_id: out.turn_id,
            state: out.state.as_str().to_string(),
            event: out.event.clone(),
            flush_playback: out.flush_playback,
            text_delta: out.text_delta.clone(),
            audio_samples,
            clause_index: out.clause_index,
            p_spk: (f64::from(out.p_spk) * 10000.0).round() / 10000.0,
            p_bc: (f64::from(out.p_bc) * 10000.0).round() / 10000.0,
            p_barge: (f64::from(out.p_barge) * 10000.0).round() / 10000.0,
            echo_corr: (f64::from(out.echo_corr) * 1000.0).round() / 1000.0,
            echo_suppressed: out.echo_suppressed,
            rms_db: (f64::from(out.rms_db) * 10.0).round() / 10.0,
            snr_db: (f64::from(out.snr_db) * 10.0).round() / 10.0,
            is_speech: out.is_speech,
            latency_ms: out.latency_ms,
            gate_ms: out.gate_ms,
            ttfa_mixed_ms: out.ttfa_mixed_ms,
            ttfa_first_audio_ms: out.ttfa_first_audio_ms,
            audio_temperature: out.audio_temperature,
            response_source: out.response_source.clone(),
        }
    }

    pub fn from_user_transcript(tr: &LiveUserTranscript) -> Self {
        Self::UserTranscript {
            turn_id: tr.turn_id,
            text: tr.text.clone(),
            asr_ms: tr.asr_ms,
            eou_ms: tr.eou_ms,
            interrupted: tr.interrupted,
            skipped: tr.skipped,
        }
    }

    pub fn reset_ok(audio_temperature: f32) -> Self {
        Self::ResetOk { audio_temperature }
    }

    pub fn config_ok(audio_temperature: f32) -> Self {
        Self::ConfigOk { audio_temperature }
    }

    pub fn pong(ts: Option<Value>) -> Self {
        Self::Pong { ts }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self::Error {
            message: message.into(),
        }
    }

    pub fn superseded(message: impl Into<String>) -> Self {
        Self::Superseded {
            message: message.into(),
        }
    }

    pub fn playback_gain(directive: PlaybackGainDirective) -> Self {
        Self::PlaybackGain { directive }
    }

    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

fn default_vocoder_backend() -> String {
    "liquid_codec".into()
}

fn default_acp_mode() -> String {
    "off".into()
}

/// Strongly-typed `GET /api/health` response payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct P1aHealthResponse {
    pub ok: bool,
    pub protocol: String,
    pub model: String,
    pub gates: String,
    pub backend: String,
    pub precision: String,
    pub loop_depth: usize,
    pub barge_enc_dim: usize,
    pub audio_in_sample_rate: u32,
    pub audio_out_sample_rate: u32,
    pub chunk_ms: u32,
    pub audio_temperature: f32,
    pub audio_rep_penalty: f32,
    pub audio_rep_window: usize,
    pub text_rep_penalty: f32,
    pub first_clause_max_chars: usize,
    pub clause_max_chars: usize,
    pub speak_mode: String,
    pub live_mic_conditioner: bool,
    pub tau_speak: f32,
    pub tau_bc: f32,
    pub tau_barge: f32,
    pub ws_path: String,
    pub active_connections: usize,
    pub session_state: String,
    pub completed_turns: usize,
    pub echo_suppressed_total: u64,
    pub barge_in_total: u64,
    pub log_file: Option<String>,
    pub tools_enabled: bool,
    pub tool_count: usize,
    #[serde(default)]
    pub mcp_server_count: usize,
    #[serde(default)]
    pub background_tasks_running: usize,
    #[serde(default)]
    pub pending_announcements: usize,
    #[serde(default)]
    pub tool_router_enabled: bool,
    #[serde(default)]
    pub tool_routing_mode: String,
    #[serde(default)]
    pub escalation_enabled: bool,
    #[serde(default)]
    pub escalation_model: String,
    #[serde(default)]
    pub acp_enabled: bool,
    #[serde(default = "default_acp_mode")]
    pub acp_mode: String,
    #[serde(default)]
    pub harness_fingerprint: String,
    #[serde(default)]
    pub harness_name: String,
    #[serde(default)]
    pub harness_schema_version: u32,
    #[serde(default)]
    pub harness_profile: Option<String>,
    #[serde(default)]
    pub harness_reload_count: u64,
    #[serde(default)]
    pub harness_last_reload_status: String,
    #[serde(default)]
    pub harness_last_reload_error: Option<String>,
    #[serde(default = "default_vocoder_backend")]
    pub vocoder_backend: String,
    #[serde(default)]
    pub vocoder_degraded: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_session::P1aLiveState;
    use serde_json::json;

    #[test]
    fn client_control_enum_parses_all_5_uplink_types_and_rejects_unknown() {
        let reset: P1aClientControl =
            serde_json::from_str(r#"{"type":"reset","seed":42,"audio_temperature":0.55}"#).unwrap();
        assert_eq!(
            reset,
            P1aClientControl::Reset {
                seed: Some(42),
                audio_temperature: Some(0.55),
            }
        );

        let config: P1aClientControl =
            serde_json::from_str(r#"{"type":"config","audio_temperature":0.7}"#).unwrap();
        assert_eq!(
            config,
            P1aClientControl::Config {
                audio_temperature: Some(0.7),
            }
        );

        let ping: P1aClientControl =
            serde_json::from_str(r#"{"type":"ping","ts":123456}"#).unwrap();
        assert_eq!(
            ping,
            P1aClientControl::Ping {
                ts: Some(json!(123456)),
            }
        );

        let cancel: P1aClientControl =
            serde_json::from_str(r#"{"type":"cancel_task","task_id":"bg-42"}"#).unwrap();
        assert_eq!(
            cancel,
            P1aClientControl::CancelTask {
                task_id: "bg-42".into(),
            }
        );

        let confirm: P1aClientControl =
            serde_json::from_str(r#"{"type":"confirm_tool","call_id":"tc-7","approved":true}"#)
                .unwrap();
        assert_eq!(
            confirm,
            P1aClientControl::ConfirmTool {
                call_id: "tc-7".into(),
                approved: true,
            }
        );

        let telemetry: P1aClientControl = serde_json::from_str(
            r#"{"type":"client_telemetry","dropped_chunks":3,"in_flight_chunks":3,"client_ts_ms":1700000000123}"#,
        )
        .unwrap();
        assert_eq!(
            telemetry,
            P1aClientControl::ClientTelemetry {
                dropped_chunks: 3,
                in_flight_chunks: Some(3),
                client_ts_ms: Some(1_700_000_000_123),
            }
        );
        let telemetry_min: P1aClientControl =
            serde_json::from_str(r#"{"type":"client_telemetry","dropped_chunks":1}"#).unwrap();
        assert_eq!(
            telemetry_min,
            P1aClientControl::ClientTelemetry {
                dropped_chunks: 1,
                in_flight_chunks: None,
                client_ts_ms: None,
            }
        );

        assert!(serde_json::from_str::<P1aClientControl>(r#"{"type":"bogus"}"#).is_err());
        assert!(serde_json::from_str::<P1aClientControl>("not-json").is_err());
    }

    #[test]
    fn server_message_enum_roundtrips_all_10_downlink_types_with_exact_wire_tags() {
        let chunk = LiveP1aChunkOutput {
            chunk_index: 7,
            turn_id: 2,
            turn_epoch: 1,
            state: P1aLiveState::Speaking,
            event: Some("SPEAK_ONSET".into()),
            flush_playback: false,
            text_delta: "你好".into(),
            audio_pcm_24k: Some(vec![0.1; 3840]),
            audio_frame_count: 2,
            p_spk: 0.91234,
            p_bc: 0.04567,
            p_barge: 0.01234,
            rms_db: -23.45,
            snr_db: 14.24,
            is_speech: true,
            latency_ms: 42.125,
            stage_timings: Default::default(),
            gate_ms: 0.321,
            ttfa_mixed_ms: Some(18.5),
            ttfa_first_audio_ms: Some(36.2),
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.1234,
            echo_resid_rms_db: -24.0,
            echo_suppressed: false,
            skipped_user_transcripts: Vec::new(),
            kv_compacted: false,
            kv_compaction: None,
            tool_trigger: None,
            pre_speak_trigger: None,
            cancelled_external_speak: None,
            response_source: Some("front_2b".into()),
            completed_clauses: Vec::new(),
            is_clause_audio_chunk: false,
            barge_in_flushed_samples: 0,
            barge_in_interrupted_source: None,
            barge_in_spoken_prefix: None,
            interface_mismatch: None,
            playback_gain: None,
            acoustic_trace: Default::default(),
        };
        let tr = LiveUserTranscript {
            turn_id: 2,
            text: "今天天气怎么样".into(),
            asr_ms: 85.4,
            eou_ms: None,
            interrupted: false,
            skipped: false,
            prepare_audio_ms: 0.0,
            prefill_ms: 14.2,
            decode_ms: 71.2,
            decode_steps: 7,
            audio_ms: 1280,
            kv_compacted: true,
            kv_compaction: None,
            captured_pcm_16k: None,
        };

        let samples: Vec<(&str, P1aServerMessage)> = vec![
            (
                "ready",
                P1aServerMessage::Ready {
                    protocol: "p1a_continuous".into(),
                    model: "v19_merged".into(),
                    gates: "gates.safetensors".into(),
                    backend: "metal".into(),
                    precision: "f16".into(),
                    audio_in_hz: 16_000,
                    audio_out_hz: 24_000,
                    chunk_ms: 160,
                    in_samples_per_chunk: 2560,
                    audio_temperature: 0.4,
                    speak_mode: "clause-audio".into(),
                    live_mic_conditioner: true,
                    tau_speak: 0.48,
                    tau_bc: 0.52,
                    tau_barge: 0.60,
                    session_epoch: 1,
                },
            ),
            ("telemetry", P1aServerMessage::from_chunk_output(&chunk)),
            (
                "user_transcript",
                P1aServerMessage::from_user_transcript(&tr),
            ),
            ("reset_ok", P1aServerMessage::reset_ok(0.45)),
            ("config_ok", P1aServerMessage::config_ok(0.65)),
            ("pong", P1aServerMessage::pong(Some(json!(999)))),
            ("error", P1aServerMessage::error("bad payload")),
            ("superseded", P1aServerMessage::superseded("replaced")),
            (
                "tool_call_event",
                P1aServerMessage::ToolCallEvent {
                    call_id: "tc-1".into(),
                    tool_name: "mcp.calendar.create".into(),
                    mode: ToolExecMode::Foreground,
                    side_effect: ToolSideEffect::Mutating,
                    status: AsyncTaskStatus::AwaitingConfirmation,
                    turn_epoch: Some(4),
                    task_id: None,
                    elapsed_ms: Some(12),
                    summary: Some("Create meeting tomorrow at 10:00".into()),
                    error: None,
                    awaiting_confirmation: true,
                },
            ),
            (
                "background_task_event",
                P1aServerMessage::BackgroundTaskEvent {
                    task_id: "bg-1".into(),
                    tool_name: Some("delegate_background".into()),
                    status: AsyncTaskStatus::Completed,
                    elapsed_ms: Some(4_210),
                    summary: Some("已汇总三条方案".into()),
                    error: None,
                    queued_for_announcement: true,
                },
            ),
            (
                "playback_gain",
                P1aServerMessage::playback_gain(PlaybackGainDirective::SoftDuck {
                    target_db: -18.0,
                    ramp_ms: 18,
                }),
            ),
        ];

        for (expected_tag, msg) in samples {
            let wire = msg.to_json_string().unwrap();
            let val: Value = serde_json::from_str(&wire).unwrap();
            assert_eq!(val["type"], expected_tag, "wire tag mismatch: {wire}");
            let decoded: P1aServerMessage = serde_json::from_str(&wire).unwrap();
            assert_eq!(decoded, msg);
        }
    }

    #[test]
    fn browser_ui_html_stays_aligned_with_protocol_message_types_and_fields() {
        let ui = include_str!("p1a_ui.html");
        for expected in [
            "msg.type === 'ready'",
            "msg.type === 'telemetry'",
            "msg.type === 'user_transcript'",
            "msg.type === 'reset_ok'",
            "msg.type === 'config_ok'",
            "msg.type === 'tool_call_event' || msg.type === 'background_task_event'",
            "msg.type === 'playback_gain'",
            "applyPlaybackGain(",
            "msg.type === 'error' || msg.type === 'superseded'",
            "type: 'reset'",
            "type: 'config'",
            "type: 'cancel_task'",
            "type: 'confirm_tool'",
            "type: 'client_telemetry'",
            "dropped_chunks",
            "stat-dropped",
            "drop-badge",
            "awaiting_confirmation",
            "queued_for_announcement",
            "BACKGROUND_ANNOUNCEMENT_ONSET",
            "EXTERNAL_SPEAK_ONSET",
            "TOOL_RESPONSE_SPEAK_ONSET",
            "response_source",
            "本地 2B",
            "大模型接管",
            "工具回复",
            "后台汇报",
            "前台工具",
            "后台委派",
            "确认执行",
            "拒绝",
            "取消任务",
            "clearTaskCards()",
            "acp-badge",
            "diag-acp-status",
            "empty-acp-note",
            "桌面控屏 · 实操",
            "桌面控屏 · 演练",
            "桌面控屏 · 关闭",
        ] {
            assert!(
                ui.contains(expected),
                "p1a_ui.html missing expected protocol branch {expected:?}"
            );
        }
    }

    #[test]
    fn tool_protocol_enums_serialize_to_canonical_snake_case() {
        assert_eq!(ToolSideEffect::ReadOnly.as_str(), "read_only");
        assert_eq!(ToolSideEffect::Mutating.as_str(), "mutating");
        assert_eq!(ToolExecMode::Foreground.as_str(), "foreground");
        assert_eq!(ToolExecMode::Background.as_str(), "background");
        for (status, expected) in [
            (AsyncTaskStatus::Running, "running"),
            (
                AsyncTaskStatus::AwaitingConfirmation,
                "awaiting_confirmation",
            ),
            (AsyncTaskStatus::Completed, "completed"),
            (AsyncTaskStatus::Cancelled, "cancelled"),
            (AsyncTaskStatus::Failed, "failed"),
            (AsyncTaskStatus::TimedOut, "timed_out"),
        ] {
            assert_eq!(status.as_str(), expected);
            assert_eq!(serde_json::to_value(status).unwrap(), json!(expected));
            let parsed: AsyncTaskStatus = serde_json::from_value(json!(expected)).unwrap();
            assert_eq!(parsed, status);
        }
    }
}
