//! CLI for inspecting the `lfm3-duplex-v1` contract, running deterministic offline Chinese
//! full-duplex simulations, and running real compiled Metal/CPU `LFM3-Omni-2B` 160 ms evaluation.

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use burn::tensor::Device;
use clap::{Parser, Subcommand, ValueEnum};
use lfm3_duplex::{
    AUDIO_OUT_SAMPLE_RATE, CODEBOOKS_PER_FRAME, ClauseAudioConfig, DEFAULT_DUPLEX_SYSTEM_PROMPT,
    DemoScenario, DemoServerConfig, DuplexContract, DuplexEngineConfig, DuplexLayout,
    FrontModelPolicy, FrontModelSpec, Lfm3DuplexEngine, LiveMicConditionerConfig, P1aDuplexEngine,
    P1aServerConfig, SpeakMode, load_episodes_jsonl, run_demo_scenario, serve_demo, serve_p1a,
    summarize_eval_predictions, summarize_p1a_outputs, transcribe_24k_batch_with_stock_lfm3,
    validate_front_model_spec_with_policy,
};
use omni_lfm3::Precision;

#[derive(Parser, Debug)]
#[command(
    name = "lfm3-duplex",
    about = "Time-sliced 160 ms full-duplex contract inspector, simulator, and Metal/CPU runner"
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
    /// Run deterministic offline Chinese duplex simulation scenarios.
    Simulate {
        /// Scenario to execute (defaults to all scenarios).
        #[arg(short, long, value_enum, default_value_t = ScenarioArg::All)]
        scenario: ScenarioArg,
        /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
        #[arg(long)]
        allow_experimental_loop: bool,
        /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
        #[arg(long, default_value_t = 2)]
        max_loop_passes: usize,
        /// Emit structured JSON instead of a human-readable summary.
        #[arg(long)]
        json: bool,
    },
    /// Inspect and validate a candidate front-model configuration against `FrontModelPolicy`.
    CheckPolicy {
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
    /// Run real compiled Metal/CPU LFM3-Omni 160 ms full-duplex inference on held-out JSONL episodes.
    EvalReal(Box<EvalRealArgs>),
    /// Run real compiled Metal/CPU `P1aContinuous` closed-loop full-duplex evaluation on frozen V14c + P1aGatesV2.
    EvalP1a(Box<EvalP1aArgs>),
    /// Launch a local WebSocket + Browser AEC voice console running real-time `P1aContinuous` on frozen V14c.
    ServeP1a(Box<ServeP1aArgs>),
    /// Launch a local interactive web UI for live 160 ms Chinese full-duplex voice & preset replay.
    Demo(Box<DemoArgs>),
}

#[derive(clap::Args, Debug)]
struct DemoArgs {
    /// Standalone or merged LFM3-Omni-2B checkpoint directory.
    #[arg(long)]
    model: PathBuf,
    /// Host interface to bind (defaults to localhost `127.0.0.1`).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port to listen on.
    #[arg(long, default_value_t = 8866)]
    port: u16,
    /// Compute backend (`auto`, `metal`, or `cpu`).
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// Floating-point precision (`f16` or `f32`).
    #[arg(long, value_enum, default_value_t = PrecisionArg::F16)]
    precision: PrecisionArg,
    /// Optional dataset directory containing `test.jsonl` & `audio_cache/` for 1-click real-audio presets.
    /// Defaults to `artifacts/lfm3_duplex/synth_real_v6` when present on disk.
    #[arg(long)]
    dataset_dir: Option<PathBuf>,
    /// Optional override for max spoken text tokens decoded per 160 ms chunk.
    #[arg(long)]
    max_text_tokens: Option<usize>,
    /// Optional layout override (`v6_onset_only`, `v4_compact`, or `v3`).
    #[arg(long)]
    layout: Option<String>,
    /// DepthDecoder sampling temperature (official LFM3-Omni default: 0.4).
    #[arg(long, default_value_t = 0.4)]
    audio_temperature: f32,
    /// DepthDecoder repetition penalty (official LFM3-Omni default: 1.2).
    #[arg(long, default_value_t = 1.2)]
    audio_rep_penalty: f32,
    /// DepthDecoder repetition window in frames (official LFM3-Omni default: 64).
    #[arg(long, default_value_t = 64)]
    audio_rep_window: usize,
    /// Deterministic base seed for DepthDecoder sampling.
    #[arg(long, default_value_t = 20_261_218)]
    seed: u64,
    /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
    #[arg(long)]
    allow_experimental_loop: bool,
    /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
    #[arg(long, default_value_t = 2)]
    max_loop_passes: usize,
}

#[derive(clap::Args, Debug)]
struct EvalRealArgs {
    /// Standalone or merged LFM3-Omni-2B checkpoint directory.
    #[arg(long)]
    model: PathBuf,
    /// Held-out episodes JSONL (e.g. `artifacts/lfm3_duplex/synth_real_v6/test.jsonl`).
    #[arg(long)]
    test_jsonl: PathBuf,
    /// Dataset root for resolving relative `audio_in_wav` paths (defaults to parent of `--test-jsonl`).
    #[arg(long)]
    dataset_dir: Option<PathBuf>,
    /// Output per-episode predictions JSONL (compatible with `eval_zh_duplex.py`).
    #[arg(long)]
    output_preds: PathBuf,
    /// Optional directory to export Rust-synthesized 24 kHz WAV samples.
    #[arg(long)]
    samples_dir: Option<PathBuf>,
    /// Optional path to write the latency & 3-way decision summary JSON.
    #[arg(long)]
    summary_json: Option<PathBuf>,
    /// Optional unmodified stock LFM3-Omni-2B directory for post-run Chinese ASR transcription.
    #[arg(long)]
    asr_model: Option<PathBuf>,
    /// Compute backend (`auto`, `metal`, or `cpu`).
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// Floating-point precision (`f16` or `f32`).
    #[arg(long, value_enum, default_value_t = PrecisionArg::F16)]
    precision: PrecisionArg,
    /// Optional limit on the number of episodes evaluated.
    #[arg(long)]
    max_episodes: Option<usize>,
    /// Optional limit on the number of chunks evaluated per episode (useful for fast parity checks).
    #[arg(long)]
    max_chunks: Option<usize>,
    /// Optional override for max spoken text tokens decoded per 160 ms chunk.
    #[arg(long)]
    max_text_tokens: Option<usize>,
    /// Max 24 kHz WAV samples saved to `--samples-dir` (prioritizes 1 per spoken family first).
    #[arg(long, default_value_t = 4)]
    save_sample_limit: usize,
    /// Optional filename prefix for exported WAV samples.
    #[arg(long, default_value = "rust_metal_v6")]
    sample_prefix: String,
    /// Optional layout override (`v6_onset_only`, `v4_compact`, or `v3`).
    #[arg(long)]
    layout: Option<String>,
    /// DepthDecoder sampling temperature (official LFM3-Omni default: 0.4).
    #[arg(long, default_value_t = 0.4)]
    audio_temperature: f32,
    /// DepthDecoder repetition penalty (official LFM3-Omni default: 1.2).
    #[arg(long, default_value_t = 1.2)]
    audio_rep_penalty: f32,
    /// DepthDecoder repetition window in frames (official LFM3-Omni default: 64).
    #[arg(long, default_value_t = 64)]
    audio_rep_window: usize,
    /// Deterministic base seed for DepthDecoder sampling.
    #[arg(long, default_value_t = 20_261_218)]
    seed: u64,
    /// Capture per-chunk decision logits, text token IDs, and top-1 logits for parity checks.
    #[arg(long)]
    capture_parity: bool,
    /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
    #[arg(long)]
    allow_experimental_loop: bool,
    /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
    #[arg(long, default_value_t = 2)]
    max_loop_passes: usize,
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
    /// Compute backend (`auto`, `metal`, or `cpu`).
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// Floating-point precision (`f16` or `f32`).
    #[arg(long, value_enum, default_value_t = PrecisionArg::F16)]
    precision: PrecisionArg,
    /// Optional limit on the number of episodes evaluated.
    #[arg(long)]
    max_episodes: Option<usize>,
    /// Optional limit on the number of chunks evaluated per episode.
    #[arg(long)]
    max_chunks: Option<usize>,
    /// DepthDecoder sampling temperature (official LFM3-Omni default: 0.4).
    #[arg(long, default_value_t = 0.4)]
    audio_temperature: f32,
    /// DepthDecoder repetition penalty (official LFM3-Omni default: 1.2).
    #[arg(long, default_value_t = 1.2)]
    audio_rep_penalty: f32,
    /// DepthDecoder repetition window in frames (official LFM3-Omni default: 64).
    #[arg(long, default_value_t = 64)]
    audio_rep_window: usize,
    /// Text decoding repetition penalty applied over the recent text window (default: 1.1).
    #[arg(long, default_value_t = 1.1)]
    text_rep_penalty: f32,
    /// Speaking generation strategy (`interleaved` legacy 6:12 or `clause-audio` M3).
    #[arg(long, value_enum, default_value_t = SpeakModeArg::Interleaved)]
    speak_mode: SpeakModeArg,
    /// Soft max visible chars for the first clause in `clause-audio` mode (default: 16).
    #[arg(long, default_value_t = 16)]
    first_clause_max_chars: usize,
    /// Soft max visible chars for subsequent clauses in `clause-audio` mode (default: 24).
    #[arg(long, default_value_t = 24)]
    clause_max_chars: usize,
    /// Deterministic base seed matching Python Stage-2b (`20261225`).
    #[arg(long, default_value_t = 20_261_225)]
    seed: u64,
    /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
    #[arg(long)]
    allow_experimental_loop: bool,
    /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
    #[arg(long, default_value_t = 2)]
    max_loop_passes: usize,
}

#[derive(clap::Args, Debug)]
struct ServeP1aArgs {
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
    /// Host interface to bind (defaults to localhost `127.0.0.1`).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port to listen on.
    #[arg(long, default_value_t = 8765)]
    port: u16,
    /// Compute backend (`auto`, `metal`, or `cpu`).
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// Floating-point precision (`f16` or `f32`).
    #[arg(long, value_enum, default_value_t = PrecisionArg::F16)]
    precision: PrecisionArg,
    /// DepthDecoder sampling temperature (V14c recommended default: 0.4).
    #[arg(long, default_value_t = 0.4)]
    audio_temperature: f32,
    /// DepthDecoder repetition penalty (official LFM3-Omni default: 1.2).
    #[arg(long, default_value_t = 1.2)]
    audio_rep_penalty: f32,
    /// DepthDecoder repetition window in frames (official LFM3-Omni default: 64).
    #[arg(long, default_value_t = 64)]
    audio_rep_window: usize,
    /// Text decoding repetition penalty applied over the recent text window (default: 1.1).
    #[arg(long, default_value_t = 1.1)]
    text_rep_penalty: f32,
    /// Speaking generation strategy (`interleaved` legacy 6:12 or `clause-audio` M3).
    #[arg(long, value_enum, default_value_t = SpeakModeArg::Interleaved)]
    speak_mode: SpeakModeArg,
    /// Soft max visible chars for the first clause in `clause-audio` mode (default: 16).
    #[arg(long, default_value_t = 16)]
    first_clause_max_chars: usize,
    /// Soft max visible chars for subsequent clauses in `clause-audio` mode (default: 24).
    #[arg(long, default_value_t = 24)]
    clause_max_chars: usize,
    /// Disable live-mic 80 Hz HPF + conservative speech-only AGC conditioning on `serve-p1a`.
    #[arg(long)]
    no_live_mic_conditioner: bool,
    /// Optional JSONL file path to append structured timestamped lifecycle events.
    #[arg(long)]
    log_file: Option<PathBuf>,
    /// Deterministic base seed for DepthDecoder sampling.
    #[arg(long, default_value_t = 20_261_225)]
    seed: u64,
    /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
    #[arg(long)]
    allow_experimental_loop: bool,
    /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
    #[arg(long, default_value_t = 2)]
    max_loop_passes: usize,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ScenarioArg {
    All,
    Backchannel,
    BargeIn,
    SideTalk,
    AsyncDelegation,
    Compaction,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendArg {
    Auto,
    Metal,
    Cpu,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PrecisionArg {
    F16,
    F32,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SpeakModeArg {
    Interleaved,
    #[value(name = "clause-audio")]
    ClauseAudio,
}

impl From<SpeakModeArg> for SpeakMode {
    fn from(v: SpeakModeArg) -> Self {
        match v {
            SpeakModeArg::Interleaved => SpeakMode::Interleaved,
            SpeakModeArg::ClauseAudio => SpeakMode::ClauseAudio,
        }
    }
}

fn resolve_device(backend: BackendArg) -> Result<Device, Box<dyn std::error::Error>> {
    match backend {
        BackendArg::Auto => {
            #[cfg(feature = "metal")]
            {
                Ok(omni_r2t2::metal_device())
            }
            #[cfg(all(not(feature = "metal"), feature = "cpu"))]
            {
                Ok(Device::flex())
            }
            #[cfg(all(not(feature = "metal"), not(feature = "cpu")))]
            {
                Err("no compute backend compiled (enable `metal` or `cpu` feature)".into())
            }
        }
        BackendArg::Metal => {
            #[cfg(feature = "metal")]
            {
                Ok(omni_r2t2::metal_device())
            }
            #[cfg(not(feature = "metal"))]
            {
                Err("Metal backend not compiled (build with `--features native,metal`)".into())
            }
        }
        BackendArg::Cpu => {
            #[cfg(feature = "cpu")]
            {
                Ok(Device::flex())
            }
            #[cfg(not(feature = "cpu"))]
            {
                Err(
                    "CPU backend not compiled (build with `--no-default-features --features native,cpu`)"
                        .into(),
                )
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
        Command::Simulate {
            scenario,
            allow_experimental_loop,
            max_loop_passes,
            json,
        } => {
            let policy = resolve_front_model_policy(allow_experimental_loop, max_loop_passes)?;
            let selected: Vec<DemoScenario> = match scenario {
                ScenarioArg::All => DemoScenario::ALL.to_vec(),
                ScenarioArg::Backchannel => vec![DemoScenario::Backchannel],
                ScenarioArg::BargeIn => vec![DemoScenario::BargeIn],
                ScenarioArg::SideTalk => vec![DemoScenario::SideTalk],
                ScenarioArg::AsyncDelegation => vec![DemoScenario::AsyncDelegation],
                ScenarioArg::Compaction => vec![DemoScenario::Compaction],
            };
            let mut summaries = Vec::with_capacity(selected.len());
            for item in selected {
                summaries.push(run_demo_scenario(item)?);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&summaries)?);
            } else {
                println!("FrontModelPolicy: {policy}");
                for summary in summaries {
                    println!(
                        "[{}] {} (chunks={}, spoken={}, silent={}, depth_calls={}, depth_skips={}, actions={}, payloads={}, compactions={}, deferred={})",
                        summary.scenario.id(),
                        summary.description,
                        summary.telemetry.chunks_processed,
                        summary.telemetry.spoken_chunks,
                        summary.telemetry.silent_chunks,
                        summary.telemetry.depth_decoder_calls,
                        summary.telemetry.depth_decoder_skips,
                        summary.telemetry.actions_dispatched,
                        summary.telemetry.external_payloads_drained,
                        summary.telemetry.compactions_executed,
                        summary.telemetry.compactions_deferred_for_speech,
                    );
                    for entry in &summary.timeline {
                        println!(
                            "  #{:02} {:>4}ms | {:<6} | skip_dd={:<5} | actions={} | payloads={:?} | compact={}/pending={} | {}",
                            entry.chunk_index,
                            entry.timestamp_ms,
                            entry.mode,
                            entry.depth_decoder_skipped,
                            entry.dispatched_actions,
                            entry.drained_payload_statuses,
                            entry.compaction_triggered,
                            entry.compaction_pending,
                            if entry.spoken_text.is_empty() {
                                "<silent>"
                            } else {
                                &entry.spoken_text
                            }
                        );
                    }
                }
            }
        }
        Command::CheckPolicy {
            allow_experimental_loop,
            max_loop_passes,
            loop_depth,
            loop_adapter_installed,
            json,
        } => {
            let policy = resolve_front_model_policy(allow_experimental_loop, max_loop_passes)?;
            let spec = FrontModelSpec {
                num_hidden_layers: 24,
                loop_adapter_installed,
                active_loop_depth: loop_depth,
                umolt_adapter_installed: false,
                umolt_is_single_pass_ced: true,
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
        Command::EvalReal(args) => run_eval_real(*args)?,
        Command::EvalP1a(args) => run_eval_p1a(*args)?,
        Command::ServeP1a(args) => run_serve_p1a(*args)?,
        Command::Demo(args) => run_demo(*args)?,
    }
    Ok(())
}

fn backend_label(backend: BackendArg) -> &'static str {
    match backend {
        BackendArg::Auto => {
            #[cfg(feature = "metal")]
            {
                "metal"
            }
            #[cfg(all(not(feature = "metal"), feature = "cpu"))]
            {
                "cpu"
            }
            #[cfg(all(not(feature = "metal"), not(feature = "cpu")))]
            {
                "none"
            }
        }
        BackendArg::Metal => "metal",
        BackendArg::Cpu => "cpu",
    }
}

fn run_demo(args: DemoArgs) -> Result<(), Box<dyn std::error::Error>> {
    let policy = resolve_front_model_policy(args.allow_experimental_loop, args.max_loop_passes)?;
    let device = resolve_device(args.backend)?;
    let precision = match args.precision {
        PrecisionArg::F16 => Precision::F16,
        PrecisionArg::F32 => Precision::F32,
    };
    precision.validate_device(&device)?;

    let layout = match args.layout.as_deref() {
        Some(name) => DuplexLayout::from_name(name)?,
        None => DuplexLayout::V6OnsetOnly,
    };
    let max_text_tokens = args
        .max_text_tokens
        .unwrap_or_else(|| layout.default_max_text_tokens());

    let dataset_dir = match args.dataset_dir {
        Some(dir) => Some(dir),
        None => {
            let default_dir = PathBuf::from("artifacts/lfm3_duplex/synth_real_v6");
            default_dir.is_dir().then_some(default_dir)
        }
    };

    let engine_config = DuplexEngineConfig {
        layout,
        system_prompt: DEFAULT_DUPLEX_SYSTEM_PROMPT.into(),
        max_text_tokens_per_chunk: max_text_tokens,
        max_action_tokens: 28,
        audio_temperature: args.audio_temperature,
        audio_repetition_penalty: args.audio_rep_penalty,
        audio_repetition_window: args.audio_rep_window,
        seed: args.seed,
        capture_parity: false,
        policy,
    };

    serve_demo(DemoServerConfig {
        model_dir: args.model,
        host: args.host,
        port: args.port,
        backend_label: backend_label(args.backend).to_string(),
        precision,
        device,
        engine_config,
        dataset_dir,
    })?;
    Ok(())
}

fn run_eval_real(args: EvalRealArgs) -> Result<(), Box<dyn std::error::Error>> {
    let policy = resolve_front_model_policy(args.allow_experimental_loop, args.max_loop_passes)?;
    let device = resolve_device(args.backend)?;
    let precision = match args.precision {
        PrecisionArg::F16 => Precision::F16,
        PrecisionArg::F32 => Precision::F32,
    };
    precision.validate_device(&device)?;

    let layout = match args.layout.as_deref() {
        Some(name) => DuplexLayout::from_name(name)?,
        None => DuplexLayout::V6OnsetOnly,
    };
    let max_text_tokens = args
        .max_text_tokens
        .unwrap_or_else(|| layout.default_max_text_tokens());

    let cfg = DuplexEngineConfig {
        layout,
        system_prompt: DEFAULT_DUPLEX_SYSTEM_PROMPT.into(),
        max_text_tokens_per_chunk: max_text_tokens,
        max_action_tokens: 28,
        audio_temperature: args.audio_temperature,
        audio_repetition_penalty: args.audio_rep_penalty,
        audio_repetition_window: args.audio_rep_window,
        seed: args.seed,
        capture_parity: args.capture_parity,
        policy,
    };

    let load_t0 = Instant::now();
    eprintln!(
        "[lfm3-duplex] Loading {} ({precision:?}, device={device:?}, policy={policy})",
        args.model.display()
    );
    let engine = Lfm3DuplexEngine::load(&args.model, precision, &device, cfg)?;
    eprintln!(
        "[lfm3-duplex] Loaded in {:.2}s (guard: loop_depth={}, layout={}, max_text_tokens={})",
        load_t0.elapsed().as_secs_f64(),
        engine.guard().loop_depth,
        engine.config().layout.as_str(),
        engine.config().max_text_tokens_per_chunk,
    );

    let warm_t0 = Instant::now();
    engine.warmup()?;
    eprintln!(
        "[lfm3-duplex] Warmup complete in {:.2}s",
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

    let mut preds = Vec::with_capacity(episodes.len());
    let mut recordings_for_asr: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut saved_samples = 0usize;
    let mut saved_families: HashSet<String> = HashSet::new();

    let eval_layout = engine.config().layout;
    for (ep_idx, ep) in episodes.iter().enumerate() {
        let should_save = args.samples_dir.is_some()
            && ep.family != "side_talk"
            && ((!saved_families.contains(&ep.family) && saved_samples < args.save_sample_limit)
                || (saved_families.len() >= 4 && saved_samples < args.save_sample_limit));
        let wav_path = if should_save {
            args.samples_dir
                .as_ref()
                .map(|dir| dir.join(format!("{}_{}.wav", args.sample_prefix, ep.episode_id)))
        } else {
            None
        };

        let ep_t0 = Instant::now();
        let (pred, pcm_24k_opt) = engine.run_episode(
            ep,
            &dataset_dir,
            wav_path.as_deref(),
            ep_idx,
            args.max_chunks,
        )?;
        if pred.decoded_audio_wav.is_some() {
            saved_samples += 1;
            saved_families.insert(ep.family.clone());
        }
        if let Some(pcm_24k) = pcm_24k_opt {
            recordings_for_asr.push((ep_idx, pcm_24k));
        }

        let ep_lats: Vec<f64> = pred.chunks.iter().map(|c| c.latency_ms).collect();
        eprintln!(
            "  [{:>2}/{}] {:<28} chunks={:<3} frames={:<3} p50={:>6.2}ms p95={:>6.2}ms wall={:.2}s",
            ep_idx + 1,
            episodes.len(),
            ep.episode_id,
            pred.chunks.len(),
            pred.num_decoded_audio_frames,
            lfm3_duplex::percentile(&ep_lats, 50.0),
            lfm3_duplex::percentile(&ep_lats, 95.0),
            ep_t0.elapsed().as_secs_f64(),
        );
        preds.push(pred);
    }

    let summary = summarize_eval_predictions(&preds, precision, eval_layout);

    // Drop the merged duplex model before loading stock LFM3-Omni for frozen ASR scoring so peak
    // unified GPU memory stays bounded to one checkpoint.
    drop(engine);

    if let Some(ref stock_model_dir) = args.asr_model {
        let asr_t0 = Instant::now();
        eprintln!(
            "[lfm3-duplex] Transcribing {} spoken episodes via frozen stock {} ({precision:?})...",
            recordings_for_asr.len(),
            stock_model_dir.display()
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
        // Populate empty string for silent-only episodes to match Python's prediction schema.
        for pred in &mut preds {
            if pred.asr_transcript.is_none() {
                pred.asr_transcript = Some(String::new());
            }
        }
        eprintln!(
            "[lfm3-duplex] Stock ASR finished in {:.2}s",
            asr_t0.elapsed().as_secs_f64()
        );
    }

    // Write sorted JSONL predictions (compatible with `eval_zh_duplex.py`).
    write_parent_dir(&args.output_preds)?;
    let mut sorted_preds = preds;
    sorted_preds.sort_by(|a, b| a.episode_id.cmp(&b.episode_id));
    let mut lines = String::new();
    for pred in &sorted_preds {
        lines.push_str(&serde_json::to_string(pred)?);
        lines.push('\n');
    }
    fs::write(&args.output_preds, lines)?;

    let summary_json = serde_json::to_string_pretty(&summary)?;
    if let Some(ref summary_path) = args.summary_json {
        write_parent_dir(summary_path)?;
        fs::write(summary_path, format!("{summary_json}\n"))?;
    }
    println!("{summary_json}");
    Ok(())
}

fn run_eval_p1a(args: EvalP1aArgs) -> Result<(), Box<dyn std::error::Error>> {
    let policy = resolve_front_model_policy(args.allow_experimental_loop, args.max_loop_passes)?;
    let device = resolve_device(args.backend)?;
    let precision = match args.precision {
        PrecisionArg::F16 => Precision::F16,
        PrecisionArg::F32 => Precision::F32,
    };
    precision.validate_device(&device)?;

    let load_t0 = Instant::now();
    eprintln!(
        "[lfm3-duplex/p1a] Loading model={} gates={} ({precision:?}, device={device:?}, policy={policy})",
        args.model.display(),
        args.gates.display(),
    );
    let mut engine = P1aDuplexEngine::load(&args.model, &args.gates, precision, &device, policy)?;
    engine.set_audio_temperature(args.audio_temperature);
    engine.set_audio_repetition_penalty(args.audio_rep_penalty);
    engine.set_audio_repetition_window(args.audio_rep_window);
    engine.set_text_repetition_penalty(args.text_rep_penalty);
    engine.set_speak_mode(args.speak_mode.into());
    engine.set_clause_audio_config(ClauseAudioConfig {
        first_clause_max_chars: args.first_clause_max_chars.max(6),
        clause_max_chars: args.clause_max_chars.max(8),
        ..ClauseAudioConfig::default()
    });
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
            args.seed.wrapping_add((ep_idx as u64).wrapping_mul(997)),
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
    let policy = resolve_front_model_policy(args.allow_experimental_loop, args.max_loop_passes)?;
    let device = resolve_device(args.backend)?;
    let precision = match args.precision {
        PrecisionArg::F16 => Precision::F16,
        PrecisionArg::F32 => Precision::F32,
    };
    precision.validate_device(&device)?;

    serve_p1a(P1aServerConfig {
        model_dir: args.model,
        gates_path: args.gates,
        host: args.host,
        port: args.port,
        backend_label: backend_label(args.backend).to_string(),
        precision,
        device,
        policy,
        audio_temperature: args.audio_temperature,
        audio_repetition_penalty: args.audio_rep_penalty,
        audio_repetition_window: args.audio_rep_window,
        text_repetition_penalty: args.text_rep_penalty,
        speak_mode: args.speak_mode.into(),
        clause_audio_config: ClauseAudioConfig {
            first_clause_max_chars: args.first_clause_max_chars.max(6),
            clause_max_chars: args.clause_max_chars.max(8),
            ..ClauseAudioConfig::default()
        },
        live_mic_conditioner: LiveMicConditionerConfig {
            enabled: !args.no_live_mic_conditioner,
            ..LiveMicConditionerConfig::default()
        },
        log_file: args.log_file,
        seed: args.seed,
    })?;
    Ok(())
}
