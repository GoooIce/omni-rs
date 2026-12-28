//! Strongly-typed RFC 6455 WebSocket & HTTP `/api/health` wire protocol contracts for
//! `lfm3-duplex serve-p1a`.
//!
//! Single source of truth for all 8 server-to-client (downlink) JSON message variants
//! (`ready`, `telemetry`, `user_transcript`, `reset_ok`, `config_ok`, `pong`, `error`,
//! `superseded`) and all 3 client-to-server (uplink) JSON control commands (`reset`, `config`,
//! `ping`). Wire keys and nullable fields are kept 100% compatible with `p1a_ui.html`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::live_session::{LiveP1aChunkOutput, LiveUserTranscript};

/// All 3 client-to-server JSON control commands accepted on `GET /ws`.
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
}

/// All 8 server-to-client JSON messages emitted on `GET /ws`.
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
    },
    UserTranscript {
        turn_id: u64,
        text: String,
        asr_ms: f64,
        interrupted: bool,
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
        }
    }

    pub fn from_user_transcript(tr: &LiveUserTranscript) -> Self {
        Self::UserTranscript {
            turn_id: tr.turn_id,
            text: tr.text.clone(),
            asr_ms: tr.asr_ms,
            interrupted: tr.interrupted,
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

    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_session::P1aLiveState;
    use serde_json::json;

    #[test]
    fn client_control_enum_parses_all_3_uplink_types_and_rejects_unknown() {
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

        assert!(serde_json::from_str::<P1aClientControl>(r#"{"type":"bogus"}"#).is_err());
        assert!(serde_json::from_str::<P1aClientControl>("not-json").is_err());
    }

    #[test]
    fn server_message_enum_roundtrips_all_8_downlink_types_with_exact_wire_tags() {
        let chunk = LiveP1aChunkOutput {
            chunk_index: 7,
            turn_id: 2,
            state: P1aLiveState::Speaking,
            event: Some("SPEAK_ONSET".into()),
            flush_playback: false,
            text_delta: "你好".into(),
            audio_pcm_24k: Some(vec![0.1; 3840]),
            p_spk: 0.91234,
            p_bc: 0.04567,
            p_barge: 0.01234,
            rms_db: -23.45,
            snr_db: 14.24,
            is_speech: true,
            latency_ms: 42.125,
            gate_ms: 0.321,
            ttfa_mixed_ms: Some(18.5),
            ttfa_first_audio_ms: Some(36.2),
            audio_temperature: 0.4,
            clause_index: 1,
            turn_audio_ms: 160,
            echo_corr: 0.1234,
            echo_resid_rms_db: -24.0,
            echo_suppressed: false,
            needs_post_turn_asr: false,
            kv_compacted: false,
        };
        let tr = LiveUserTranscript {
            turn_id: 2,
            text: "今天天气怎么样".into(),
            asr_ms: 85.4,
            interrupted: false,
            kv_compacted: true,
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
            "msg.type === 'error' || msg.type === 'superseded'",
            "type: 'reset'",
            "type: 'config'",
        ] {
            assert!(
                ui.contains(expected),
                "p1a_ui.html missing expected protocol branch {expected:?}"
            );
        }
    }
}
