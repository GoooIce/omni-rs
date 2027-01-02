//! CLI for inspecting the `lfm3-duplex-v1` contract, validating `FrontModelPolicy`,
//! and running real compiled Metal/CPU `P1aContinuous` full-duplex evaluation & live serving.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Parser, Subcommand};
use lfm3_duplex::{
    AUDIO_OUT_SAMPLE_RATE, AcpConfig, BackendDelegationConfig, CODEBOOKS_PER_FRAME,
    DEFAULT_ACP_TIMEOUT_SECS, DEFAULT_BACKEND_BASE_URL, DEFAULT_BACKEND_MODEL,
    DEFAULT_BACKEND_TIMEOUT_SECS, DEFAULT_VOCOS_SIDECAR_SCRIPT, DEFAULT_VPIO_PLAYBACK_BUFFER_MS,
    DEFAULT_VPIO_UPLINK_CAPACITY_CHUNKS, DuplexContract, DuplexRuntimeConfig, ExecutionHarness,
    ExecutionHarnessError, FrontModelPolicy, FrontModelSpec, HarnessReplayOptions,
    LiveMicConditionerConfig, LiveNativeConfig, LiveNativeTransportConfig, MacOsAecMode,
    MacOsVpioConfig, MockSidecarOptions, MockVocosWorkerOptions, P1aDuplexEngine, P1aRunSpec,
    P1aServerConfig, R2t2SidecarBackend, R2t2SidecarIsolation, SubprocessVocosV2Client,
    VocosSidecarConfig, VoiceprintProfile, WebSocketServeConfig, live_native, load_episodes_jsonl,
    replay_flywheel_path, run_mock_vocos_sidecar_worker, run_r2t2_sidecar_worker, serve_p1a,
    summarize_p1a_outputs, transcribe_24k_batch_with_stock_lfm3,
    validate_front_model_spec_with_policy,
};
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(
    name = "lfm3-duplex",
    about = "160 ms P1aContinuous full-duplex contract inspector, policy guard, evaluator, and live server"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Print or write the canonical cross-language `lfm3-duplex-v1` JSON contract.
    Contract {
        /// Optional output path; writes to stdout when omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Print or write the canonical cross-language `p1a-run-spec-v1` JSON contract.
    RunSpecContract {
        /// Optional output path; writes to stdout when omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Inspect and validate a candidate front-model configuration against `FrontModelPolicy`,
    /// or validate an `ExecutionHarness` JSON profile + `PronunciationTable` (`--profile <path>`,
    /// zero weights, zero GPU).
    CheckPolicy {
        /// Optional `ExecutionHarness` JSON profile path to validate without loading weights or GPU.
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
        #[arg(long)]
        allow_experimental_loop: bool,
        /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
        #[arg(long, default_value_t = 2)]
        max_loop_passes: usize,
        /// Candidate front-model active loop depth (`T`).
        #[arg(long, default_value_t = 1)]
        loop_depth: usize,
        /// Whether a `loop-lfm3-v1` LoopAdapter is installed on the candidate front model.
        #[arg(long)]
        loop_adapter_installed: bool,
        /// Emit structured JSON instead of a human-readable summary.
        #[arg(long)]
        json: bool,
    },
    /// Run real compiled Metal/CPU `P1aContinuous` closed-loop full-duplex evaluation on frozen V14c + P1aGatesV2.
    EvalP1a(Box<EvalP1aArgs>),
    /// Launch a local WebSocket + Browser AEC voice console running real-time `P1aContinuous` on frozen V14c.
    ServeP1a(Box<ServeP1aArgs>),
    /// Launch a browser-free native macOS CoreAudio VoiceProcessingIO (hardware AEC) full-duplex
    /// resident voice session (`#83`), reusing the same `DuplexHost` + `TurnStateCore` + `SessionPort`.
    LiveNative(Box<LiveNativeArgs>),
    /// Zero-weight, zero-GPU, zero-network offline Execution Harness policy replay over daily flywheel traces.
    ReplayHarness(Box<ReplayHarnessArgs>),
    /// Enroll a local owner `VoiceprintProfile` JSON from one or more WAV recordings using the
    /// pure-Rust Burn CPU `flex` speaker encoder (`CAM++` / `WeSpeaker ECAPA-TDNN` `.safetensors`).
    EnrollVoice(Box<EnrollVoiceArgs>),
    /// Internal child-process worker spawned automatically by `SubprocessR2t2AsrAdapter` to run
    /// `Confucius4-R2T2` in an isolated OS process with its own Metal command queue.
    #[command(hide = true)]
    AsrSidecarWorker(AsrSidecarWorkerArgs),
    /// Internal zero-Python OS-pipe mock worker for Vocos V2 sidecar lifecycle tests.
    #[command(hide = true)]
    VocosMockWorker(VocosMockWorkerArgs),
}

#[derive(clap::Args, Debug)]
struct VocosMockWorkerArgs {
    #[arg(long, hide = true)]
    pollute_stdout: bool,
    #[arg(long, hide = true)]
    crash_after_renders: Option<usize>,
    #[arg(long, hide = true)]
    hang_on_render: Option<usize>,
    #[arg(long, hide = true)]
    hang_startup: bool,
    #[arg(long, hide = true)]
    bad_epoch_on_render: Option<usize>,
}

#[derive(clap::Args, Debug)]
struct AsrSidecarWorkerArgs {
    /// Run a weight-free deterministic mock worker (used by subprocess lifecycle tests).
    #[arg(long, hide = true)]
    mock_sidecar: bool,
    /// Deliberately write garbage bytes to OS `fd 1` to test stdout wire-purity isolation.
    #[arg(long, hide = true)]
    mock_pollute_stdout: bool,
    /// Exit abruptly with status 42 after this many `Push` frames (crash fail-open test).
    #[arg(long, hide = true)]
    mock_crash_after_pushes: Option<usize>,
    /// Hang silently before sending `Ready` (startup handshake timeout test).
    #[arg(long, hide = true)]
    mock_hang_startup: bool,
}

#[derive(clap::Args, Debug)]
struct EnrollVoiceArgs {
    /// Speaker encoder `.safetensors` model file (`CAM++` / `WeSpeaker ECAPA-TDNN`).
    #[arg(long)]
    speaker_model: PathBuf,
    /// One or more owner speech WAV files (PCM16 or IEEE F32; auto-resampled to 16 kHz mono).
    #[arg(long, num_args = 1.., required = true)]
    wav: Vec<PathBuf>,
    /// Output `VoiceprintProfile` JSON file path.
    #[arg(short, long)]
    output: PathBuf,
    /// Cosine similarity threshold for accepting owner barge-in (default: 0.62).
    #[arg(long, default_value_t = 0.62)]
    threshold: f32,
    /// Optional human-readable speaker label stored in the profile.
    #[arg(long)]
    label: Option<String>,
}

#[derive(clap::Args, Debug)]
struct ReplayHarnessArgs {
    /// Daily flywheel directory (containing `events.jsonl`) or direct `events.jsonl` file path.
    #[arg(long, alias = "flywheel-dir", alias = "events-jsonl")]
    input: Option<PathBuf>,
    /// Positional input path (daily flywheel directory or `events.jsonl` file).
    #[arg(value_name = "INPUT", conflicts_with = "input")]
    positional_input: Option<PathBuf>,
    /// Optional baseline Execution Harness JSON file (defaults to built-in zero-drift baseline).
    #[arg(long)]
    base_harness: Option<PathBuf>,
    /// Candidate Execution Harness JSON file to compare against the baseline.
    #[arg(long)]
    candidate_harness: PathBuf,
    /// Optional output JSON path (writes pretty JSON to stdout when omitted).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Decision model ID written into offline `Tool router` request bodies.
    #[arg(long, default_value = "devnas/spark-nv35/nemotron-3.5-decision-8b")]
    decision_model: String,
    /// Exclude foreground `Model escalation` option from offline `Tool router` criteria comparison.
    #[arg(long)]
    no_escalation: bool,
    /// Exclude `delegate_background` option from offline `Tool router` criteria comparison.
    #[arg(long)]
    no_background_delegation: bool,
}

#[derive(clap::Args, Debug)]
struct EvalP1aArgs {
    /// Static-merged `V14c` LFM3-Omni-2B checkpoint directory.
    #[arg(long)]
    model: PathBuf,
    /// `p1a_gates_v2_postproj.safetensors` path (containing `DuplexListenGateV2` + `BargeInGateV2`).
    #[arg(long)]
    gates: PathBuf,
    /// Held-out episodes JSONL (e.g. `artifacts/lfm3_duplex/minimax_batch1_eval_e01_e10/test.jsonl`).
    #[arg(long)]
    test_jsonl: PathBuf,
    /// Dataset root for resolving relative `audio_in_wav` paths (defaults to parent of `--test-jsonl`).
    #[arg(long)]
    dataset_dir: Option<PathBuf>,
    /// Output per-episode predictions JSONL (compatible with `eval_zh_duplex.py`).
    #[arg(long)]
    output_preds: PathBuf,
    /// Optional directory to export native Rust/Metal 24 kHz time-aligned assistant WAVs for every episode.
    #[arg(long)]
    samples_dir: Option<PathBuf>,
    /// Optional filename prefix for exported WAV samples.
    #[arg(long, default_value = "p1a_rust")]
    sample_prefix: String,
    /// Optional path to write the P1a latency & TTFA summary JSON.
    #[arg(long)]
    summary_json: Option<PathBuf>,
    /// Optional path to write per-episode events & TTFA telemetry JSON.
    #[arg(long)]
    events_json: Option<PathBuf>,
    /// Optional unmodified stock LFM3-Omni-2B directory for post-run Chinese ASR transcription.
    #[arg(long)]
    asr_model: Option<PathBuf>,
    /// Optional limit on the number of episodes evaluated.
    #[arg(long)]
    max_episodes: Option<usize>,
    /// Optional limit on the number of chunks evaluated per episode.
    #[arg(long)]
    max_chunks: Option<usize>,
    /// Shared P1a inference, clause-audio, seed, and front-model policy options.
    #[command(flatten)]
    run_spec: P1aRunSpec,
    /// Opt-in Vocos V2 sidecar executable (e.g. `.venv/bin/python`). Off by default (`LiquidCodec`).
    #[arg(long, value_name = "PATH")]
    vocoder_sidecar_cmd: Option<PathBuf>,
    /// Worker script passed to `--vocoder-sidecar-cmd` (defaults to `experiments/lfm3_duplex/vocos_v2_sidecar_worker.py`).
    #[arg(long, value_name = "PATH")]
    vocoder_sidecar_script: Option<PathBuf>,
    /// Repeatable extra argument forwarded to the Vocos V2 sidecar worker.
    #[arg(
        long = "vocoder-sidecar-arg",
        value_name = "ARG",
        action = clap::ArgAction::Append,
        allow_hyphen_values = true
    )]
    vocoder_sidecar_args: Vec<String>,
    /// Optional Vocos V2 `.safetensors` weights file (e.g. `best_post_gan.safetensors`).
    #[arg(long, value_name = "PATH")]
    vocoder_weights: Option<PathBuf>,
    /// Device for the Vocos V2 sidecar (`auto`, `mps`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    vocoder_device: String,
    /// Precision for the Vocos V2 sidecar (`bf16` or `fp32`).
    #[arg(long, default_value = "bf16")]
    vocoder_dtype: String,
    /// Per-chunk RPC timeout in ms for the Vocos V2 sidecar (default: 500).
    #[arg(long, default_value_t = 500)]
    vocoder_chunk_timeout_ms: u64,
}

/// Shared CLI runtime arguments flattened identically into `serve-p1a` and `live-native`.
#[derive(clap::Args, Debug)]
struct SharedDuplexRuntimeArgs {
    /// Static-merged `V14c` LFM3-Omni-2B checkpoint directory.
    #[arg(
        long,
        default_value = "artifacts/lfm3_duplex/stage3_rust_metal_v14c/v14c_merged_model"
    )]
    model: PathBuf,
    /// `p1a_gates_v2_postproj.safetensors` path (containing `DuplexListenGateV2` + `BargeInGateV2`).
    #[arg(
        long,
        default_value = "artifacts/lfm3_duplex/stage3_rust_metal_v14c/p1a_gates_v2_postproj.safetensors"
    )]
    gates: PathBuf,
    /// Shared P1a inference, clause-audio, seed, and front-model policy options.
    #[command(flatten)]
    run_spec: P1aRunSpec,
    /// Disable live-mic 80 Hz HPF + conservative speech-only AGC conditioning.
    #[arg(long)]
    no_live_mic_conditioner: bool,
    /// Disable native XML `<tool_call>` built-in tools.
    #[arg(long)]
    no_tools: bool,
    /// Optional MCP `mcpServers` JSON configuration file path (`stdio` + Streamable HTTP).
    #[arg(long)]
    mcp_config: Option<PathBuf>,
    /// OpenAI-compatible `Capability provider` base URL for `delegate_background`.
    #[arg(long, default_value = DEFAULT_BACKEND_BASE_URL)]
    backend_base_url: String,
    /// Backend model identifier sent to the `Capability provider`.
    #[arg(long, default_value = DEFAULT_BACKEND_MODEL)]
    backend_model: String,
    /// Optional Bearer API key for the `Capability provider` (falls back to env vars).
    #[arg(long)]
    backend_api_key: Option<String>,
    /// Per-background-task timeout in seconds for `delegate_background` and background MCP tools.
    #[arg(long, default_value_t = DEFAULT_BACKEND_TIMEOUT_SECS)]
    backend_timeout_secs: u64,
    /// Optional JSONL file path to append structured timestamped lifecycle events.
    #[arg(long)]
    log_file: Option<PathBuf>,
    /// Optional JSONL file path to dump full onset `h_t` feature vectors + unified route labels
    /// for offline distillation of a local `<0.1 ms` `DifficultyGate` (disabled by default).
    #[arg(long)]
    dump_route_features: Option<PathBuf>,
    /// Optional L1 daily telemetry flywheel directory (`events.jsonl`, `route_features.jsonl`,
    /// and asynchronous ring-buffered `audio/*.wav` capture; disabled by default).
    #[arg(long)]
    flywheel_dir: Option<PathBuf>,
    /// Disable asynchronous WAV audio capture when `--flywheel-dir` is enabled.
    #[arg(long)]
    no_flywheel_audio: bool,
    /// FIFO ring-buffer storage quota (MB) for asynchronous flywheel audio capture (default: 512).
    #[arg(long, default_value_t = 512)]
    flywheel_audio_max_mb: u64,
    /// Optional Confucius4-R2T2 model directory enabling the M4 parallel streaming ASR sidecar on
    /// a dedicated background thread (`lfm3-duplex-r2t2-asr`; omitted = legacy fallback).
    #[arg(long)]
    asr_sidecar_model: Option<PathBuf>,
    /// Compute backend for `--asr-sidecar-model` (`auto` prefers CPU `burn/flex`).
    #[arg(long, value_enum, default_value_t = R2t2SidecarBackend::Auto)]
    asr_sidecar_backend: R2t2SidecarBackend,
    /// Process-isolation policy for `--asr-sidecar-model` (`auto` isolates Metal/WGPU into a
    /// dedicated OS subprocess and keeps CPU in-process).
    #[arg(long, value_enum, default_value_t = R2t2SidecarIsolation::Auto)]
    asr_sidecar_isolation: R2t2SidecarIsolation,
    /// Optional dual-hemisphere `VoiceMemStore` JSONL path (or directory) mounted via M3
    /// `TurnPolicyHook` for bounded `<5 ms` pure-text route-context recall (disabled by default).
    #[arg(long)]
    voice_mem: Option<PathBuf>,
    /// Optional local owner `VoiceprintProfile` JSON path enabling Defense Line 2 `Speaker gate`.
    #[arg(long)]
    voiceprint: Option<PathBuf>,
    /// Optional Burn CPU `flex` speaker-encoder `.safetensors` model path (`CAM++` / `WeSpeaker`).
    #[arg(long)]
    speaker_model: Option<PathBuf>,
    /// Optional Tier 2B ACP `stdio` external agent executable path (disabled when omitted).
    #[arg(long, value_name = "PATH")]
    acp_command: Option<String>,
    /// Repeatable argument passed to `--acp-command` (may be specified multiple times, including
    /// hyphen-prefixed child flags such as `--acp-arg --dry-run`).
    #[arg(
        long = "acp-arg",
        value_name = "ARG",
        action = clap::ArgAction::Append,
        allow_hyphen_values = true
    )]
    acp_args: Vec<String>,
    /// Optional working directory for the Tier 2B ACP `stdio` subprocess.
    #[arg(long, value_name = "DIR")]
    acp_cwd: Option<PathBuf>,
    /// Per-session timeout in seconds for Tier 2B ACP `stdio` jobs (default: 120).
    #[arg(long, default_value_t = DEFAULT_ACP_TIMEOUT_SECS)]
    acp_timeout_secs: u64,
    /// Pre-warm the resident Tier 2B ACP worker with one idempotent `initialize` pass at startup
    /// before advertising `READY` (default: false).
    #[arg(long)]
    acp_prewarm: bool,
    /// Opt-in Vocos V2 sidecar executable (e.g. `.venv/bin/python`). Off by default (`LiquidCodec`).
    #[arg(long, value_name = "PATH")]
    vocoder_sidecar_cmd: Option<PathBuf>,
    /// Worker script passed to `--vocoder-sidecar-cmd` (defaults to `experiments/lfm3_duplex/vocos_v2_sidecar_worker.py`).
    #[arg(long, value_name = "PATH")]
    vocoder_sidecar_script: Option<PathBuf>,
    /// Repeatable extra argument forwarded to the Vocos V2 sidecar worker.
    #[arg(
        long = "vocoder-sidecar-arg",
        value_name = "ARG",
        action = clap::ArgAction::Append,
        allow_hyphen_values = true
    )]
    vocoder_sidecar_args: Vec<String>,
    /// Optional Vocos V2 `.safetensors` weights file (e.g. `best_post_gan.safetensors`).
    #[arg(long, value_name = "PATH")]
    vocoder_weights: Option<PathBuf>,
    /// Device for the Vocos V2 sidecar (`auto`, `mps`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    vocoder_device: String,
    /// Precision for the Vocos V2 sidecar (`bf16` or `fp32`).
    #[arg(long, default_value = "bf16")]
    vocoder_dtype: String,
    /// Per-chunk RPC timeout in ms for the Vocos V2 sidecar (default: 500).
    #[arg(long, default_value_t = 500)]
    vocoder_chunk_timeout_ms: u64,
}

fn build_optional_vocoder_sidecar_config(
    cmd: Option<PathBuf>,
    script: Option<PathBuf>,
    extra_args: Vec<String>,
    weights: Option<PathBuf>,
    device: String,
    dtype: String,
    chunk_timeout_ms: u64,
) -> Option<VocosSidecarConfig> {
    if cmd.is_none() && weights.is_none() && script.is_none() {
        return None;
    }
    Some(VocosSidecarConfig {
        command: cmd.unwrap_or_else(|| PathBuf::from("python3")),
        script_path: Some(script.unwrap_or_else(|| PathBuf::from(DEFAULT_VOCOS_SIDECAR_SCRIPT))),
        weights_path: weights,
        extra_args,
        device,
        dtype,
        chunk_timeout: std::time::Duration::from_millis(chunk_timeout_ms.max(10)),
        ..VocosSidecarConfig::default()
    })
}

impl SharedDuplexRuntimeArgs {
    fn into_runtime_config(self) -> Result<DuplexRuntimeConfig, Box<dyn std::error::Error>> {
        self.run_spec.validate()?;
        let device = self.run_spec.resolve_device()?;
        let precision = self.run_spec.precision_value();
        precision.validate_device(&device)?;
        let vocoder_sidecar = build_optional_vocoder_sidecar_config(
            self.vocoder_sidecar_cmd,
            self.vocoder_sidecar_script,
            self.vocoder_sidecar_args,
            self.vocoder_weights,
            self.vocoder_device,
            self.vocoder_dtype,
            self.vocoder_chunk_timeout_ms,
        );
        Ok(DuplexRuntimeConfig {
            model_dir: self.model,
            gates_path: self.gates,
            device,
            run_spec: self.run_spec,
            live_mic_conditioner: LiveMicConditionerConfig {
                enabled: !self.no_live_mic_conditioner,
                ..LiveMicConditionerConfig::default()
            },
            tools_enabled: !self.no_tools,
            mcp_config: self.mcp_config,
            backend_delegation: BackendDelegationConfig {
                base_url: self.backend_base_url,
                model: self.backend_model,
                api_key: self.backend_api_key,
                timeout: std::time::Duration::from_secs(self.backend_timeout_secs.max(1)),
                ..BackendDelegationConfig::default()
            },
            acp: AcpConfig {
                command: self.acp_command.unwrap_or_default(),
                args: self.acp_args,
                cwd: self.acp_cwd,
                timeout: std::time::Duration::from_secs(self.acp_timeout_secs.max(1)),
                persistent: true,
            },
            acp_prewarm: self.acp_prewarm,
            log_file: self.log_file,
            dump_route_features: self.dump_route_features,
            flywheel_dir: self.flywheel_dir,
            no_flywheel_audio: self.no_flywheel_audio,
            flywheel_audio_max_mb: self.flywheel_audio_max_mb,
            asr_sidecar_model: self.asr_sidecar_model,
            asr_sidecar_backend: self.asr_sidecar_backend,
            asr_sidecar_isolation: self.asr_sidecar_isolation,
            voice_mem: self.voice_mem,
            voiceprint: self.voiceprint,
            speaker_model: self.speaker_model,
            vocoder_sidecar,
        })
    }
}

#[derive(clap::Args, Debug)]
struct ServeP1aArgs {
    /// Host interface to bind (defaults to localhost `127.0.0.1`).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port to listen on.
    #[arg(long, default_value_t = 8765)]
    port: u16,
    #[command(flatten)]
    runtime: SharedDuplexRuntimeArgs,
}

#[derive(clap::Args, Debug)]
struct LiveNativeArgs {
    #[command(flatten)]
    runtime: SharedDuplexRuntimeArgs,
    /// CoreAudio audio I/O backend mode: `vpio` (`VoiceProcessingIO` hardware AEC + macOS 14+
    /// minimal ducking) or `hal` (dual independent `HALOutput` devices, 0 dB zero-ducking
    /// recommended mode preserving music/video volume while keeping `LiveEchoGuard` active).
    #[arg(long, value_enum, default_value_t = MacOsAecMode::Vpio)]
    aec_mode: MacOsAecMode,
    /// Optional explicit CoreAudio device sample rate in Hz (auto-detected by default).
    #[arg(long)]
    device_sample_rate: Option<u32>,
    /// Bypass macOS CoreAudio VoiceProcessingIO hardware AEC (`--aec-mode vpio` only; default: enabled).
    #[arg(long)]
    bypass_aec: bool,
    /// Enable macOS VoiceProcessingIO built-in AGC (`--aec-mode vpio` only; default: disabled).
    #[arg(long)]
    enable_vpio_agc: bool,
    /// Bounded uplink chunk ring capacity (160 ms chunks; overflow counts `dropped_before`).
    #[arg(long, default_value_t = DEFAULT_VPIO_UPLINK_CAPACITY_CHUNKS)]
    uplink_ring_chunks: usize,
    /// Bounded downlink playback ring capacity in milliseconds.
    #[arg(long, default_value_t = DEFAULT_VPIO_PLAYBACK_BUFFER_MS)]
    playback_buffer_ms: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct PolicyFieldError {
    kind: &'static str,
    field: String,
    message: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ProfilePolicyCheckReport {
    valid: bool,
    ok: bool,
    profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    schema_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    short_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pronunciation_entries: Option<usize>,
    errors: Vec<PolicyFieldError>,
}

fn extract_json_error_field(message: &str) -> String {
    if let Some(idx) = message.find("unknown field `") {
        let rest = &message[idx + "unknown field `".len()..];
        if let Some(end) = rest.find('`') {
            return rest[..end].to_string();
        }
    }
    if let Some(idx) = message.find("missing field `") {
        let rest = &message[idx + "missing field `".len()..];
        if let Some(end) = rest.find('`') {
            return rest[..end].to_string();
        }
    }
    "$".to_string()
}

fn validate_pronunciation_table(harness: &ExecutionHarness) -> Vec<PolicyFieldError> {
    let mut errors = Vec::new();
    let entries = &harness.snapshot().pronunciation;
    for (key, spoken) in entries {
        if key.chars().any(char::is_control) {
            errors.push(PolicyFieldError {
                kind: "validation",
                field: format!("pronunciation.entries.{key}"),
                message: "pronunciation source key must not contain control characters".to_string(),
            });
        }
        if spoken.chars().any(char::is_control) {
            errors.push(PolicyFieldError {
                kind: "validation",
                field: format!("pronunciation.entries.{key}"),
                message: "pronunciation spoken replacement must not contain control characters"
                    .to_string(),
            });
        }
    }
    if harness.pronunciation_table().len() != entries.len() {
        errors.push(PolicyFieldError {
            kind: "validation",
            field: "pronunciation.entries".to_string(),
            message: format!(
                "compiled PronunciationTable entry count ({}) does not match resolved pronunciation map ({})",
                harness.pronunciation_table().len(),
                entries.len()
            ),
        });
    }
    errors
}

fn check_harness_profile(profile: &Path) -> ProfilePolicyCheckReport {
    let profile_str = profile.display().to_string();
    match ExecutionHarness::load_from_file(profile) {
        Ok(harness) => {
            let pron_errors = validate_pronunciation_table(&harness);
            if pron_errors.is_empty() {
                ProfilePolicyCheckReport {
                    valid: true,
                    ok: true,
                    profile: profile_str,
                    schema_version: Some(harness.schema_version()),
                    name: Some(harness.name().to_string()),
                    fingerprint: Some(harness.fingerprint().to_string()),
                    short_fingerprint: Some(harness.short_fingerprint().to_string()),
                    pronunciation_entries: Some(harness.pronunciation_table().len()),
                    errors: Vec::new(),
                }
            } else {
                ProfilePolicyCheckReport {
                    valid: false,
                    ok: false,
                    profile: profile_str,
                    schema_version: Some(harness.schema_version()),
                    name: Some(harness.name().to_string()),
                    fingerprint: None,
                    short_fingerprint: None,
                    pronunciation_entries: Some(harness.pronunciation_table().len()),
                    errors: pron_errors,
                }
            }
        }
        Err(err) => {
            let field_error = match err {
                ExecutionHarnessError::Validation { field, reason } => PolicyFieldError {
                    kind: "validation",
                    field,
                    message: reason,
                },
                ExecutionHarnessError::PathTraversal {
                    field,
                    path,
                    reason,
                } => PolicyFieldError {
                    kind: "path_traversal",
                    field,
                    message: format!("{reason} ({path})"),
                },
                ExecutionHarnessError::JsonParse { message } => PolicyFieldError {
                    kind: "json_parse",
                    field: extract_json_error_field(&message),
                    message,
                },
                ExecutionHarnessError::Io { path, message } => PolicyFieldError {
                    kind: "io",
                    field: "profile".to_string(),
                    message: format!("{}: {message}", path.display()),
                },
            };
            ProfilePolicyCheckReport {
                valid: false,
                ok: false,
                profile: profile_str,
                schema_version: None,
                name: None,
                fingerprint: None,
                short_fingerprint: None,
                pronunciation_entries: None,
                errors: vec![field_error],
            }
        }
    }
}

fn resolve_front_model_policy(
    allow_experimental_loop: bool,
    max_loop_passes: usize,
) -> Result<FrontModelPolicy, Box<dyn std::error::Error>> {
    let policy = if allow_experimental_loop {
        FrontModelPolicy::ExperimentalLoop {
            max_passes: max_loop_passes,
        }
    } else {
        FrontModelPolicy::SinglePassOnly
    };
    policy.validate()?;
    Ok(policy)
}

fn write_parent_dir(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("lfm3-duplex error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Contract { output } => {
            let json = DuplexContract::canonical().to_json_pretty()?;
            if let Some(path) = output {
                fs::write(&path, format!("{json}\n"))?;
                println!("Wrote lfm3-duplex-v1 contract to {}", path.display());
            } else {
                println!("{json}");
            }
        }
        Command::RunSpecContract { output } => {
            let json = P1aRunSpec::canonical_contract_json_pretty()?;
            if let Some(path) = output {
                write_parent_dir(&path)?;
                fs::write(&path, format!("{json}\n"))?;
                println!("Wrote p1a-run-spec-v1 contract to {}", path.display());
            } else {
                println!("{json}");
            }
        }
        Command::CheckPolicy {
            profile,
            allow_experimental_loop,
            max_loop_passes,
            loop_depth,
            loop_adapter_installed,
            json,
        } => {
            if let Some(profile_path) = profile {
                let report = check_harness_profile(&profile_path);
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else if report.valid {
                    println!(
                        "ExecutionHarness OK: {} (schema_version={}, fingerprint={}, pronunciation_entries={})",
                        report.name.as_deref().unwrap_or("unknown"),
                        report.schema_version.unwrap_or(0),
                        report.short_fingerprint.as_deref().unwrap_or("none"),
                        report.pronunciation_entries.unwrap_or(0),
                    );
                } else {
                    for err in &report.errors {
                        eprintln!(
                            "ExecutionHarness INVALID [{}] {}: {}",
                            err.kind, err.field, err.message
                        );
                    }
                }
                if !report.valid {
                    std::process::exit(1);
                }
            } else {
                let policy = resolve_front_model_policy(allow_experimental_loop, max_loop_passes)?;
                let spec = FrontModelSpec {
                    num_hidden_layers: 24,
                    loop_adapter_installed,
                    active_loop_depth: loop_depth,
                    codec_sample_rate: Some(AUDIO_OUT_SAMPLE_RATE),
                    depth_codebooks: Some(CODEBOOKS_PER_FRAME),
                };
                let guard = validate_front_model_spec_with_policy(&spec, policy)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&guard)?);
                } else {
                    println!(
                        "FrontModelPolicy: {} | loop_depth={} | experimental_loop_active={}",
                        guard.policy, guard.loop_depth, guard.experimental_loop_active
                    );
                }
            }
        }
        Command::EvalP1a(args) => run_eval_p1a(*args)?,
        Command::ServeP1a(args) => run_serve_p1a(*args)?,
        Command::LiveNative(args) => run_live_native(*args)?,
        Command::ReplayHarness(args) => run_replay_harness(*args)?,
        Command::EnrollVoice(args) => run_enroll_voice(*args)?,
        Command::AsrSidecarWorker(args) => {
            let mock = args.mock_sidecar.then_some(MockSidecarOptions {
                pollute_stdout: args.mock_pollute_stdout,
                crash_after_pushes: args.mock_crash_after_pushes,
                hang_startup: args.mock_hang_startup,
            });
            run_r2t2_sidecar_worker(mock)?;
        }
        Command::VocosMockWorker(args) => {
            run_mock_vocos_sidecar_worker(MockVocosWorkerOptions {
                pollute_stdout: args.pollute_stdout,
                crash_after_renders: args.crash_after_renders,
                hang_on_render: args.hang_on_render,
                hang_startup: args.hang_startup,
                bad_epoch_on_render: args.bad_epoch_on_render,
            })?;
        }
    }
    Ok(())
}

fn run_enroll_voice(args: EnrollVoiceArgs) -> Result<(), Box<dyn std::error::Error>> {
    let profile = VoiceprintProfile::enroll_from_wav_paths(
        &args.speaker_model,
        &args.wav,
        args.threshold,
        args.label,
    )?;
    profile.save_to_file(&args.output)?;
    println!(
        "Enrolled VoiceprintProfile -> {} (dim={}, utterances={}, threshold={:.3}, model_sha256={})",
        args.output.display(),
        profile.embedding_dim,
        profile.enrolled_utterances,
        profile.cosine_threshold,
        &profile.model_sha256[..profile.model_sha256.len().min(12)],
    );
    Ok(())
}

fn run_replay_harness(args: ReplayHarnessArgs) -> Result<(), Box<dyn std::error::Error>> {
    let input_path = args.input.or(args.positional_input).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing replay input: provide <INPUT> or --input <flywheel_dir_or_events_jsonl>",
        )
    })?;
    let options = HarnessReplayOptions {
        decision_model: args.decision_model,
        allow_escalation: !args.no_escalation,
        allow_background_delegation: !args.no_background_delegation,
    };
    let report = replay_flywheel_path(
        &input_path,
        args.base_harness.as_deref(),
        &args.candidate_harness,
        &options,
    )?;
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(ref out_path) = args.output {
        write_parent_dir(out_path)?;
        fs::write(out_path, format!("{rendered}\n"))?;
    } else {
        println!("{rendered}");
    }
    Ok(())
}

fn run_eval_p1a(args: EvalP1aArgs) -> Result<(), Box<dyn std::error::Error>> {
    args.run_spec.validate()?;
    let policy = args.run_spec.front_model_policy()?;
    let harness = args.run_spec.load_execution_harness()?;
    let device = args.run_spec.resolve_device()?;
    let precision = args.run_spec.precision_value();
    precision.validate_device(&device)?;

    let vocoder_client = if let Some(cfg) = build_optional_vocoder_sidecar_config(
        args.vocoder_sidecar_cmd,
        args.vocoder_sidecar_script,
        args.vocoder_sidecar_args,
        args.vocoder_weights,
        args.vocoder_device,
        args.vocoder_dtype,
        args.vocoder_chunk_timeout_ms,
    ) {
        Some(std::sync::Arc::new(SubprocessVocosV2Client::spawn(cfg)?))
    } else {
        None
    };

    let load_t0 = Instant::now();
    eprintln!(
        "[lfm3-duplex/p1a] Loading model={} gates={} ({precision:?}, device={device:?}, policy={policy}, harness={}#{})",
        args.model.display(),
        args.gates.display(),
        harness.name(),
        harness.short_fingerprint(),
    );
    let mut engine = P1aDuplexEngine::load_with_harness_and_vocoder(
        &args.model,
        &args.gates,
        precision,
        &device,
        policy,
        harness,
        vocoder_client,
    )?;
    engine.apply_run_spec(&args.run_spec)?;
    eprintln!(
        "[lfm3-duplex/p1a] Loaded in {:.2}s (speak_mode={}, guard: loop_depth={}, barge_enc_dim={}, tau_speak={:.3}, tau_bc={:.3}, tau_barge={:.3}, audio_rep={:.2}/{}, text_rep={:.2})",
        load_t0.elapsed().as_secs_f64(),
        engine.speak_mode().as_str(),
        engine.guard().loop_depth,
        engine.gates().config.enc_hidden_dim,
        engine.gates().config.tau_speak,
        engine.gates().config.tau_bc,
        engine.gates().config.tau_barge,
        engine.gates().config.audio_repetition_penalty,
        engine.gates().config.audio_repetition_window,
        engine.gates().config.text_repetition_penalty,
    );

    let warm_t0 = Instant::now();
    engine.warmup()?;
    eprintln!(
        "[lfm3-duplex/p1a] Warmup complete in {:.2}s",
        warm_t0.elapsed().as_secs_f64()
    );

    let dataset_dir = match args.dataset_dir {
        Some(dir) => dir,
        None => args
            .test_jsonl
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    let mut episodes = load_episodes_jsonl(&args.test_jsonl)?;
    if let Some(limit) = args.max_episodes {
        episodes.truncate(limit);
    }
    if let Some(ref samples_dir) = args.samples_dir {
        fs::create_dir_all(samples_dir)?;
    }

    let eval_t0 = Instant::now();
    let mut outputs = Vec::with_capacity(episodes.len());
    let mut recordings_for_asr: Vec<(usize, Vec<f32>)> = Vec::new();

    for (ep_idx, ep) in episodes.iter().enumerate() {
        let wav_path = args
            .samples_dir
            .as_ref()
            .map(|dir| dir.join(format!("{}_{}.wav", args.sample_prefix, ep.episode_id)));
        let ep_t0 = Instant::now();
        let (out, pcm_24k_opt) = engine.run_episode(
            ep,
            &dataset_dir,
            wav_path.as_deref(),
            args.run_spec
                .seed
                .wrapping_add((ep_idx as u64).wrapping_mul(997)),
            args.max_chunks,
        )?;
        if let Some(pcm_24k) = pcm_24k_opt {
            recordings_for_asr.push((ep_idx, pcm_24k));
        }

        let ep_lats: Vec<f64> = out.prediction.chunks.iter().map(|c| c.latency_ms).collect();
        let spk_ch = out
            .prediction
            .chunks
            .iter()
            .filter(|c| !c.is_silent)
            .count();
        let txt: String = out
            .prediction
            .chunks
            .iter()
            .filter(|c| !c.is_silent)
            .map(|c| c.spoken_text.as_str())
            .collect();
        let ev_str: Vec<String> = out
            .events
            .iter()
            .map(|e| {
                format!(
                    "{}@{}({}ms)",
                    e.get("event").and_then(|v| v.as_str()).unwrap_or("?"),
                    e.get("chunk").and_then(|v| v.as_u64()).unwrap_or(0),
                    e.get("ms").and_then(|v| v.as_u64()).unwrap_or(0),
                )
            })
            .collect();
        eprintln!(
            "  [{:>2}/{}] {:<24} spk={:>2}/{:<3} fr={:<3} p50={:>5.1}ms p95={:>5.1}ms wall={:>4.2}s events=[{}] | {}",
            ep_idx + 1,
            episodes.len(),
            ep.episode_id,
            spk_ch,
            out.prediction.chunks.len(),
            out.prediction.num_decoded_audio_frames,
            lfm3_duplex::percentile(&ep_lats, 50.0),
            lfm3_duplex::percentile(&ep_lats, 95.0),
            ep_t0.elapsed().as_secs_f64(),
            ev_str.join(", "),
            txt.chars().take(50).collect::<String>(),
        );
        outputs.push(out);
    }
    let eval_wall_s = (eval_t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let summary = summarize_p1a_outputs(&outputs, precision);

    // Drop merged V14c before loading stock LFM3-Omni for ASR so peak unified GPU memory stays bounded.
    drop(engine);

    let mut preds: Vec<_> = outputs.iter().map(|o| o.prediction.clone()).collect();
    if let Some(ref stock_model_dir) = args.asr_model {
        let asr_t0 = Instant::now();
        eprintln!(
            "[lfm3-duplex/p1a] Transcribing {} spoken episodes via frozen stock {} ({precision:?})...",
            recordings_for_asr.len(),
            stock_model_dir.display(),
        );
        let transcripts = transcribe_24k_batch_with_stock_lfm3(
            stock_model_dir,
            precision,
            &device,
            &recordings_for_asr,
            128,
        )?;
        for (ep_idx, text) in transcripts {
            preds[ep_idx].asr_transcript = Some(text);
        }
        for pred in &mut preds {
            if pred.asr_transcript.is_none() {
                pred.asr_transcript = Some(String::new());
            }
        }
        eprintln!(
            "[lfm3-duplex/p1a] Stock ASR finished in {:.2}s",
            asr_t0.elapsed().as_secs_f64()
        );
    }

    write_parent_dir(&args.output_preds)?;
    let mut sorted_preds = preds;
    sorted_preds.sort_by(|a, b| a.episode_id.cmp(&b.episode_id));
    let mut lines = String::new();
    for pred in &sorted_preds {
        lines.push_str(&serde_json::to_string(pred)?);
        lines.push('\n');
    }
    fs::write(&args.output_preds, lines)?;

    if let Some(ref events_path) = args.events_json {
        write_parent_dir(events_path)?;
        let mut events_by_ep = BTreeMap::new();
        let mut ttfas_by_ep = BTreeMap::new();
        let mut gate_latencies_ms = Vec::new();
        for out in &outputs {
            events_by_ep.insert(out.prediction.episode_id.clone(), out.events.clone());
            ttfas_by_ep.insert(out.prediction.episode_id.clone(), out.turn_ttfas.clone());
            gate_latencies_ms.extend_from_slice(&out.gate_latencies_ms);
        }
        let telemetry = serde_json::json!({
            "wall_seconds": eval_wall_s,
            "events_by_ep": events_by_ep,
            "ttfas_by_ep": ttfas_by_ep,
            "gate_latencies_ms": gate_latencies_ms,
        });
        fs::write(
            events_path,
            format!("{}\n", serde_json::to_string_pretty(&telemetry)?),
        )?;
    }

    let summary_json = serde_json::to_string_pretty(&summary)?;
    if let Some(ref summary_path) = args.summary_json {
        write_parent_dir(summary_path)?;
        fs::write(summary_path, format!("{summary_json}\n"))?;
    }
    println!("{summary_json}");
    Ok(())
}

fn run_serve_p1a(args: ServeP1aArgs) -> Result<(), Box<dyn std::error::Error>> {
    serve_p1a(P1aServerConfig {
        runtime: args.runtime.into_runtime_config()?,
        transport: WebSocketServeConfig {
            host: args.host,
            port: args.port,
        },
    })?;
    Ok(())
}

fn run_live_native(args: LiveNativeArgs) -> Result<(), Box<dyn std::error::Error>> {
    live_native(LiveNativeConfig {
        runtime: args.runtime.into_runtime_config()?,
        transport: LiveNativeTransportConfig {
            vpio: MacOsVpioConfig {
                aec_mode: args.aec_mode,
                device_sample_rate_hz: args.device_sample_rate,
                enable_hardware_aec: !args.bypass_aec,
                enable_vpio_agc: args.enable_vpio_agc,
                uplink_capacity_chunks: args.uplink_ring_chunks,
                playback_buffer_ms: args.playback_buffer_ms,
            },
        },
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lfm3_duplex::{P1aBackend, P1aPrecision, SpeakMode};

    #[test]
    fn retired_legacy_subcommands_are_rejected_while_contract_and_policy_remain() {
        for retired in ["demo", "eval-real", "simulate"] {
            assert!(
                Cli::try_parse_from(["lfm3-duplex", retired]).is_err(),
                "retired subcommand {retired} must be rejected"
            );
        }
        assert!(matches!(
            Cli::try_parse_from(["lfm3-duplex", "contract"])
                .expect("parse contract")
                .command,
            Command::Contract { output: None }
        ));
        assert!(matches!(
            Cli::try_parse_from(["lfm3-duplex", "run-spec-contract"])
                .expect("parse run-spec-contract")
                .command,
            Command::RunSpecContract { output: None }
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "lfm3-duplex",
                "run-spec-contract",
                "--output",
                "out/run_spec.json"
            ])
            .expect("parse run-spec-contract --output")
            .command,
            Command::RunSpecContract { output: Some(_) }
        ));
        assert!(matches!(
            Cli::try_parse_from(["lfm3-duplex", "check-policy", "--json"])
                .expect("parse check-policy")
                .command,
            Command::CheckPolicy {
                profile: None,
                json: true,
                ..
            }
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "lfm3-duplex",
                "check-policy",
                "--profile",
                "profiles/candidate.json",
                "--json"
            ])
            .expect("parse check-policy --profile")
            .command,
            Command::CheckPolicy {
                profile: Some(_),
                json: true,
                ..
            }
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "lfm3-duplex",
                "replay-harness",
                "flywheel/events.jsonl",
                "--candidate-harness",
                "cand.json"
            ])
            .expect("parse positional replay-harness")
            .command,
            Command::ReplayHarness(_)
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "lfm3-duplex",
                "replay-harness",
                "--input",
                "flywheel_dir",
                "--base-harness",
                "base.json",
                "--candidate-harness",
                "cand.json",
                "--output",
                "report.json"
            ])
            .expect("parse flagged replay-harness")
            .command,
            Command::ReplayHarness(_)
        ));
    }

    #[test]
    fn eval_p1a_and_serve_p1a_cli_defaults_match_p1a_run_spec() {
        let eval_cli = Cli::try_parse_from([
            "lfm3-duplex",
            "eval-p1a",
            "--model",
            "model_dir",
            "--gates",
            "gates.safetensors",
            "--test-jsonl",
            "test.jsonl",
            "--output-preds",
            "preds.jsonl",
        ])
        .expect("parse eval-p1a defaults");
        let Command::EvalP1a(eval_args) = eval_cli.command else {
            panic!("expected EvalP1a command");
        };
        assert_eq!(eval_args.run_spec, P1aRunSpec::default());
        assert_eq!(eval_args.sample_prefix, "p1a_rust");

        let serve_cli =
            Cli::try_parse_from(["lfm3-duplex", "serve-p1a"]).expect("parse serve-p1a defaults");
        let Command::ServeP1a(serve_args) = serve_cli.command else {
            panic!("expected ServeP1a command");
        };
        assert_eq!(serve_args.runtime.run_spec, P1aRunSpec::default());
        assert_eq!(serve_args.host, "127.0.0.1");
        assert_eq!(serve_args.port, 8765);
        assert!(!serve_args.runtime.no_live_mic_conditioner);
        assert!(!serve_args.runtime.no_tools);
        assert!(serve_args.runtime.mcp_config.is_none());
        assert!(serve_args.runtime.flywheel_dir.is_none());
        assert!(!serve_args.runtime.no_flywheel_audio);
        assert_eq!(serve_args.runtime.flywheel_audio_max_mb, 512);
        assert!(serve_args.runtime.asr_sidecar_model.is_none());
        assert_eq!(
            serve_args.runtime.asr_sidecar_backend,
            R2t2SidecarBackend::Auto
        );
        assert_eq!(
            serve_args.runtime.backend_base_url,
            DEFAULT_BACKEND_BASE_URL
        );
        assert_eq!(serve_args.runtime.backend_model, DEFAULT_BACKEND_MODEL);
        assert_eq!(
            serve_args.runtime.backend_timeout_secs,
            DEFAULT_BACKEND_TIMEOUT_SECS
        );
        assert_eq!(
            serve_args.runtime.model,
            PathBuf::from("artifacts/lfm3_duplex/stage3_rust_metal_v14c/v14c_merged_model")
        );
        assert_eq!(
            serve_args.runtime.gates,
            PathBuf::from(
                "artifacts/lfm3_duplex/stage3_rust_metal_v14c/p1a_gates_v2_postproj.safetensors"
            )
        );
    }

    #[test]
    fn eval_p1a_and_serve_p1a_accept_identical_backward_compatible_flags() {
        let shared_flags = [
            "--backend",
            "metal",
            "--precision",
            "f32",
            "--audio-temperature",
            "0.6",
            "--audio-rep-penalty",
            "1.3",
            "--audio-rep-window",
            "80",
            "--text-rep-penalty",
            "1.15",
            "--speak-mode",
            "clause-audio",
            "--first-clause-max-chars",
            "12",
            "--clause-max-chars",
            "20",
            "--seed",
            "12345",
            "--allow-experimental-loop",
            "--max-loop-passes",
            "4",
            "--harness-profile",
            "profiles/my_harness.json",
        ];

        let mut eval_argv = vec![
            "lfm3-duplex",
            "eval-p1a",
            "--model",
            "m",
            "--gates",
            "g",
            "--test-jsonl",
            "t",
            "--output-preds",
            "o",
        ];
        eval_argv.extend_from_slice(&shared_flags);
        let Command::EvalP1a(eval_args) = Cli::try_parse_from(eval_argv).unwrap().command else {
            panic!("expected EvalP1a");
        };

        let mut serve_argv = vec![
            "lfm3-duplex",
            "serve-p1a",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--no-live-mic-conditioner",
            "--no-tools",
            "--mcp-config",
            "mcp.json",
            "--backend-base-url",
            "http://127.0.0.1:4321/v1",
            "--backend-model",
            "custom/model",
            "--backend-timeout-secs",
            "45",
        ];
        serve_argv.extend_from_slice(&shared_flags);
        let Command::ServeP1a(serve_args) = Cli::try_parse_from(serve_argv).unwrap().command else {
            panic!("expected ServeP1a");
        };

        assert_eq!(eval_args.run_spec, serve_args.runtime.run_spec);
        assert_eq!(eval_args.run_spec.backend, P1aBackend::Metal);
        assert_eq!(eval_args.run_spec.precision, P1aPrecision::F32);
        assert!((eval_args.run_spec.audio_temperature - 0.6).abs() < 1e-6);
        assert!((eval_args.run_spec.audio_rep_penalty - 1.3).abs() < 1e-6);
        assert_eq!(eval_args.run_spec.audio_rep_window, 80);
        assert!((eval_args.run_spec.text_rep_penalty - 1.15).abs() < 1e-6);
        assert_eq!(eval_args.run_spec.speak_mode, SpeakMode::ClauseAudio);
        assert_eq!(eval_args.run_spec.first_clause_max_chars, 12);
        assert_eq!(eval_args.run_spec.clause_max_chars, 20);
        assert_eq!(eval_args.run_spec.seed, 12345);
        assert!(eval_args.run_spec.allow_experimental_loop);
        assert_eq!(eval_args.run_spec.max_loop_passes, 4);
        assert_eq!(
            eval_args.run_spec.harness_profile,
            Some(PathBuf::from("profiles/my_harness.json"))
        );
        assert!(serve_args.runtime.no_live_mic_conditioner);
        assert!(serve_args.runtime.no_tools);
        assert_eq!(
            serve_args.runtime.mcp_config,
            Some(PathBuf::from("mcp.json"))
        );
        assert_eq!(
            serve_args.runtime.backend_base_url,
            "http://127.0.0.1:4321/v1"
        );
        assert_eq!(serve_args.runtime.backend_model, "custom/model");
        assert_eq!(serve_args.runtime.backend_timeout_secs, 45);
        eval_args.run_spec.validate().unwrap();

        let Command::ServeP1a(sidecar_args) = Cli::try_parse_from([
            "lfm3-duplex",
            "serve-p1a",
            "--asr-sidecar-model",
            "models/Confucius4-R2T2",
            "--asr-sidecar-backend",
            "cpu",
        ])
        .expect("parse serve-p1a --asr-sidecar-model")
        .command
        else {
            panic!("expected ServeP1a");
        };
        assert_eq!(
            sidecar_args.runtime.asr_sidecar_model,
            Some(PathBuf::from("models/Confucius4-R2T2"))
        );
        assert_eq!(
            sidecar_args.runtime.asr_sidecar_backend,
            R2t2SidecarBackend::Cpu
        );
    }

    #[test]
    fn live_native_cli_defaults_and_flags_match_serve_p1a_and_vpio_contract() {
        let default_cli = Cli::try_parse_from(["lfm3-duplex", "live-native"])
            .expect("parse live-native defaults");
        let Command::LiveNative(def) = default_cli.command else {
            panic!("expected LiveNative command");
        };
        assert_eq!(def.runtime.run_spec, P1aRunSpec::default());
        assert!(!def.runtime.no_live_mic_conditioner);
        assert!(!def.runtime.no_tools);
        assert!(def.runtime.voice_mem.is_none());
        assert_eq!(def.aec_mode, MacOsAecMode::Vpio);
        assert!(def.device_sample_rate.is_none());
        assert!(!def.bypass_aec);
        assert!(!def.enable_vpio_agc);
        assert_eq!(def.uplink_ring_chunks, DEFAULT_VPIO_UPLINK_CAPACITY_CHUNKS);
        assert_eq!(def.playback_buffer_ms, DEFAULT_VPIO_PLAYBACK_BUFFER_MS);
        assert_eq!(def.runtime.flywheel_audio_max_mb, 512);

        let custom_cli = Cli::try_parse_from([
            "lfm3-duplex",
            "live-native",
            "--backend",
            "cpu",
            "--precision",
            "f32",
            "--harness-profile",
            "profiles/h.json",
            "--flywheel-dir",
            "flywheel_out",
            "--voice-mem",
            "mem/voicemem_store.jsonl",
            "--asr-sidecar-model",
            "models/r2t2",
            "--asr-sidecar-backend",
            "cpu",
            "--aec-mode",
            "hal",
            "--device-sample-rate",
            "44100",
            "--bypass-aec",
            "--enable-vpio-agc",
            "--uplink-ring-chunks",
            "4",
            "--playback-buffer-ms",
            "1500",
        ])
        .expect("parse custom live-native flags");
        let Command::LiveNative(custom) = custom_cli.command else {
            panic!("expected LiveNative command");
        };
        assert_eq!(custom.runtime.run_spec.backend, P1aBackend::Cpu);
        assert_eq!(custom.runtime.run_spec.precision, P1aPrecision::F32);
        assert_eq!(
            custom.runtime.run_spec.harness_profile,
            Some(PathBuf::from("profiles/h.json"))
        );
        assert_eq!(
            custom.runtime.flywheel_dir,
            Some(PathBuf::from("flywheel_out"))
        );
        assert_eq!(
            custom.runtime.voice_mem,
            Some(PathBuf::from("mem/voicemem_store.jsonl"))
        );
        assert_eq!(
            custom.runtime.asr_sidecar_model,
            Some(PathBuf::from("models/r2t2"))
        );
        assert_eq!(custom.runtime.asr_sidecar_backend, R2t2SidecarBackend::Cpu);
        assert_eq!(custom.aec_mode, MacOsAecMode::Hal);
        assert_eq!(custom.device_sample_rate, Some(44_100));
        assert!(custom.bypass_aec);
        assert!(custom.enable_vpio_agc);
        assert_eq!(custom.uplink_ring_chunks, 4);
        assert_eq!(custom.playback_buffer_ms, 1500);
        custom.runtime.run_spec.validate().unwrap();

        let Command::LiveNative(explicit_vpio) =
            Cli::try_parse_from(["lfm3-duplex", "live-native", "--aec-mode", "vpio"])
                .expect("parse --aec-mode vpio")
                .command
        else {
            panic!("expected LiveNative command");
        };
        assert_eq!(explicit_vpio.aec_mode, MacOsAecMode::Vpio);
        assert!(
            Cli::try_parse_from(["lfm3-duplex", "live-native", "--aec-mode", "invalid"]).is_err(),
            "invalid --aec-mode value must be rejected"
        );

        let serve_vm = Cli::try_parse_from([
            "lfm3-duplex",
            "serve-p1a",
            "--voice-mem",
            "mem/voicemem_store.jsonl",
        ])
        .expect("parse serve-p1a --voice-mem");
        let Command::ServeP1a(serve_args) = serve_vm.command else {
            panic!("expected ServeP1a command");
        };
        assert_eq!(
            serve_args.runtime.voice_mem,
            Some(PathBuf::from("mem/voicemem_store.jsonl"))
        );
    }

    #[test]
    fn speaker_gate_and_enroll_voice_cli_flags_parse_cleanly() {
        let Command::EnrollVoice(enroll) = Cli::try_parse_from([
            "lfm3-duplex",
            "enroll-voice",
            "--speaker-model",
            "models/campp.safetensors",
            "--wav",
            "utt1.wav",
            "--wav",
            "utt2.wav",
            "--output",
            "owner_voiceprint.json",
            "--threshold",
            "0.62",
            "--label",
            "owner",
        ])
        .expect("parse enroll-voice")
        .command
        else {
            panic!("expected EnrollVoice command");
        };
        assert_eq!(
            enroll.speaker_model,
            PathBuf::from("models/campp.safetensors")
        );
        assert_eq!(
            enroll.wav,
            vec![PathBuf::from("utt1.wav"), PathBuf::from("utt2.wav")]
        );
        assert_eq!(enroll.output, PathBuf::from("owner_voiceprint.json"));
        assert!((enroll.threshold - 0.62).abs() < 1e-6);
        assert_eq!(enroll.label.as_deref(), Some("owner"));

        let Command::ServeP1a(serve_vp) = Cli::try_parse_from([
            "lfm3-duplex",
            "serve-p1a",
            "--voiceprint",
            "owner_voiceprint.json",
            "--speaker-model",
            "models/campp.safetensors",
        ])
        .expect("parse serve-p1a voiceprint flags")
        .command
        else {
            panic!("expected ServeP1a command");
        };
        assert_eq!(
            serve_vp.runtime.voiceprint,
            Some(PathBuf::from("owner_voiceprint.json"))
        );
        assert_eq!(
            serve_vp.runtime.speaker_model,
            Some(PathBuf::from("models/campp.safetensors"))
        );

        let Command::LiveNative(native_vp) = Cli::try_parse_from([
            "lfm3-duplex",
            "live-native",
            "--voiceprint",
            "owner_voiceprint.json",
            "--speaker-model",
            "models/campp.safetensors",
        ])
        .expect("parse live-native voiceprint flags")
        .command
        else {
            panic!("expected LiveNative command");
        };
        assert_eq!(
            native_vp.runtime.voiceprint,
            Some(PathBuf::from("owner_voiceprint.json"))
        );
        assert_eq!(
            native_vp.runtime.speaker_model,
            Some(PathBuf::from("models/campp.safetensors"))
        );
    }

    #[test]
    fn serve_p1a_cli_parses_acp_flags_and_exposes_health_acp_enabled() {
        // Default: ACP disabled
        let Command::ServeP1a(def_serve) = Cli::try_parse_from(["lfm3-duplex", "serve-p1a"])
            .expect("parse default serve-p1a")
            .command
        else {
            panic!("expected ServeP1a command");
        };
        assert!(def_serve.runtime.acp_command.is_none());
        assert!(def_serve.runtime.acp_args.is_empty());
        assert!(def_serve.runtime.acp_cwd.is_none());
        assert_eq!(def_serve.runtime.acp_timeout_secs, DEFAULT_ACP_TIMEOUT_SECS);
        assert!(!def_serve.runtime.acp_prewarm);

        // Custom repeatable --acp-arg + --acp-cwd + --acp-timeout-secs + --acp-prewarm
        let Command::ServeP1a(custom_serve) = Cli::try_parse_from([
            "lfm3-duplex",
            "serve-p1a",
            "--acp-command",
            "/opt/venv/bin/python",
            "--acp-arg",
            "experiments/lfm3_duplex/acp_vl_worker.py",
            "--acp-arg",
            "--dry-run",
            "--acp-cwd",
            "/tmp/acp_work",
            "--acp-timeout-secs",
            "90",
            "--acp-prewarm",
        ])
        .expect("parse serve-p1a ACP flags")
        .command
        else {
            panic!("expected ServeP1a command");
        };
        assert_eq!(
            custom_serve.runtime.acp_command.as_deref(),
            Some("/opt/venv/bin/python")
        );
        assert_eq!(
            custom_serve.runtime.acp_args,
            vec![
                "experiments/lfm3_duplex/acp_vl_worker.py".to_string(),
                "--dry-run".to_string()
            ]
        );
        assert_eq!(
            custom_serve.runtime.acp_cwd,
            Some(PathBuf::from("/tmp/acp_work"))
        );
        assert_eq!(custom_serve.runtime.acp_timeout_secs, 90);
        assert!(custom_serve.runtime.acp_prewarm);

        // Verify live-native inherits identical SharedDuplexRuntimeArgs ACP flags
        let Command::LiveNative(custom_native) = Cli::try_parse_from([
            "lfm3-duplex",
            "live-native",
            "--acp-command",
            "python3",
            "--acp-arg",
            "worker.py",
            "--acp-prewarm",
        ])
        .expect("parse live-native ACP flags")
        .command
        else {
            panic!("expected LiveNative command");
        };
        assert_eq!(
            custom_native.runtime.acp_command.as_deref(),
            Some("python3")
        );
        assert_eq!(
            custom_native.runtime.acp_args,
            vec!["worker.py".to_string()]
        );
        assert!(custom_native.runtime.acp_prewarm);

        // Verify P1aHealthResponse serde defaults acp_enabled=false when omitted and roundtrips acp_enabled=true.
        let mut health_json = serde_json::json!({
            "ok": true,
            "protocol": "p1a_continuous",
            "model": "v19",
            "gates": "gates.safetensors",
            "backend": "metal",
            "precision": "f16",
            "loop_depth": 1,
            "barge_enc_dim": 2048,
            "audio_in_sample_rate": 16000,
            "audio_out_sample_rate": 24000,
            "chunk_ms": 160,
            "audio_temperature": 0.4,
            "audio_rep_penalty": 1.2,
            "audio_rep_window": 64,
            "text_rep_penalty": 1.1,
            "first_clause_max_chars": 16,
            "clause_max_chars": 24,
            "speak_mode": "clause-audio",
            "live_mic_conditioner": true,
            "tau_speak": 0.48,
            "tau_bc": 0.52,
            "tau_barge": 0.60,
            "ws_path": "/ws",
            "active_connections": 0,
            "session_state": "LISTENING",
            "completed_turns": 0,
            "echo_suppressed_total": 0,
            "barge_in_total": 0,
            "log_file": null,
            "tools_enabled": true,
            "tool_count": 3
        });
        let parsed_default: lfm3_duplex::P1aHealthResponse =
            serde_json::from_value(health_json.clone())
                .expect("deserialize health without acp_enabled");
        assert!(
            !parsed_default.acp_enabled,
            "omitted acp_enabled must default to false"
        );
        assert_eq!(parsed_default.vocoder_backend, "liquid_codec");
        assert!(!parsed_default.vocoder_degraded);

        health_json["tool_count"] = serde_json::json!(4);
        health_json["acp_enabled"] = serde_json::json!(true);
        health_json["vocoder_backend"] = serde_json::json!("vocos_v2_sidecar");
        health_json["vocoder_degraded"] = serde_json::json!(true);
        let parsed: lfm3_duplex::P1aHealthResponse =
            serde_json::from_value(health_json).expect("deserialize health with acp_enabled");
        assert!(parsed.acp_enabled);
        assert_eq!(parsed.vocoder_backend, "vocos_v2_sidecar");
        assert!(parsed.vocoder_degraded);

        // Verify opt-in --vocoder-sidecar-* flags default to off (LiquidCodec) and parse cleanly.
        let Command::ServeP1a(def_voc) = Cli::try_parse_from(["lfm3-duplex", "serve-p1a"])
            .expect("parse serve-p1a default vocoder")
            .command
        else {
            panic!("expected ServeP1a");
        };
        assert!(
            def_voc
                .runtime
                .into_runtime_config()
                .unwrap()
                .vocoder_sidecar
                .is_none()
        );
        let Command::ServeP1a(custom_voc) = Cli::try_parse_from([
            "lfm3-duplex",
            "serve-p1a",
            "--vocoder-sidecar-cmd",
            "/venv/bin/python",
            "--vocoder-weights",
            "/weights/best_post_gan.safetensors",
            "--vocoder-device",
            "mps",
            "--vocoder-dtype",
            "bf16",
            "--vocoder-chunk-timeout-ms",
            "350",
            "--vocoder-sidecar-arg",
            "--random-weights-test",
        ])
        .expect("parse serve-p1a vocoder flags")
        .command
        else {
            panic!("expected ServeP1a");
        };
        let voc_cfg = custom_voc
            .runtime
            .into_runtime_config()
            .unwrap()
            .vocoder_sidecar
            .expect("vocoder_sidecar enabled");
        assert_eq!(voc_cfg.command, PathBuf::from("/venv/bin/python"));
        assert_eq!(
            voc_cfg.weights_path,
            Some(PathBuf::from("/weights/best_post_gan.safetensors"))
        );
        assert_eq!(voc_cfg.device, "mps");
        assert_eq!(voc_cfg.dtype, "bf16");
        assert_eq!(voc_cfg.chunk_timeout, std::time::Duration::from_millis(350));
        assert_eq!(voc_cfg.extra_args, vec!["--random-weights-test"]);
    }

    #[test]
    fn asr_sidecar_isolation_cli_flag_defaults_to_auto_and_parses_all_modes() {
        let Command::ServeP1a(def_serve) = Cli::try_parse_from(["lfm3-duplex", "serve-p1a"])
            .expect("parse serve-p1a default isolation")
            .command
        else {
            panic!("expected ServeP1a");
        };
        assert_eq!(
            def_serve.runtime.asr_sidecar_isolation,
            R2t2SidecarIsolation::Auto
        );
        assert!(
            def_serve
                .runtime
                .asr_sidecar_isolation
                .resolves_to_subprocess(R2t2SidecarBackend::Metal)
        );
        assert!(
            !def_serve
                .runtime
                .asr_sidecar_isolation
                .resolves_to_subprocess(R2t2SidecarBackend::Cpu)
        );

        let Command::ServeP1a(sub_serve) = Cli::try_parse_from([
            "lfm3-duplex",
            "serve-p1a",
            "--asr-sidecar-backend",
            "cpu",
            "--asr-sidecar-isolation",
            "subprocess",
        ])
        .expect("parse --asr-sidecar-isolation subprocess")
        .command
        else {
            panic!("expected ServeP1a");
        };
        assert_eq!(
            sub_serve.runtime.asr_sidecar_isolation,
            R2t2SidecarIsolation::Subprocess
        );
        assert!(
            sub_serve
                .runtime
                .asr_sidecar_isolation
                .resolves_to_subprocess(sub_serve.runtime.asr_sidecar_backend)
        );

        let Command::LiveNative(inproc_native) = Cli::try_parse_from([
            "lfm3-duplex",
            "live-native",
            "--asr-sidecar-backend",
            "metal",
            "--asr-sidecar-isolation",
            "in-process",
        ])
        .expect("parse --asr-sidecar-isolation in-process")
        .command
        else {
            panic!("expected LiveNative");
        };
        assert_eq!(
            inproc_native.runtime.asr_sidecar_isolation,
            R2t2SidecarIsolation::InProcess
        );
        assert!(
            !inproc_native
                .runtime
                .asr_sidecar_isolation
                .resolves_to_subprocess(inproc_native.runtime.asr_sidecar_backend)
        );

        let Command::AsrSidecarWorker(worker) = Cli::try_parse_from([
            "lfm3-duplex",
            "asr-sidecar-worker",
            "--mock-sidecar",
            "--mock-pollute-stdout",
            "--mock-crash-after-pushes",
            "2",
        ])
        .expect("parse hidden asr-sidecar-worker subcommand")
        .command
        else {
            panic!("expected AsrSidecarWorker");
        };
        assert!(worker.mock_sidecar);
        assert!(worker.mock_pollute_stdout);
        assert_eq!(worker.mock_crash_after_pushes, Some(2));
    }
}
