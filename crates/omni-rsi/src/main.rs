use clap::{Parser, Subcommand};
use omni_lfm3::Precision;
use omni_rsi::lease::ensure_private_dir as private_state_directory;
use serde_json::json;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

fn model_device() -> burn::tensor::Device {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        omni_r2t2::metal_device()
    }
    #[cfg(all(feature = "wgpu", not(all(feature = "metal", target_os = "macos"))))]
    {
        burn::tensor::Device::wgpu(Default::default())
    }
    #[cfg(all(not(any(feature = "wgpu", feature = "metal")), feature = "cpu"))]
    {
        burn::tensor::Device::flex()
    }
}

#[derive(Parser)]
#[command(about = "Pure-Rust dual verifiable outer-loop evolution on LoopLFM3")]
struct Args {
    /// Official LFM3 Omni checkpoint directory.
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    /// Local candidate, report and state directory.
    #[arg(long, global = true, default_value = "artifacts/rsi")]
    state: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::enum_variant_names)]
enum Command {
    /// Run pure-Rust multi-round dual verifiable outer-loop + BaseRSI evolution on LoopLFM3.
    DualRun {
        #[arg(long, default_value_t = 2)]
        rounds: usize,
        #[arg(long, default_value_t = 72)]
        budget: usize,
        /// Optional loop-lfm3-v1 adapter directory (defaults to v2_stage1 if present).
        #[arg(long)]
        loop_adapter: Option<PathBuf>,
        /// Recurrent core pass depth T (default 2 -> 36 unrolled steps).
        #[arg(long, default_value_t = 2)]
        depth: usize,
        #[arg(long)]
        forma_bin: Option<PathBuf>,
        #[arg(long, default_value = "target/release/r2t2")]
        r2t2_bin: PathBuf,
        #[arg(long, default_value = "models/Confucius4-R2T2")]
        r2t2_model: PathBuf,
        #[arg(long, default_value = "target/release/breeze-tts")]
        breeze_bin: PathBuf,
        #[arg(long, default_value_t = 128)]
        dd_rank: usize,
        #[arg(long, default_value_t = 64)]
        lm_rank: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional declarative HarnessCatalog JSON (e.g. `<state>/verified_harness_catalog.json`).
        #[arg(long)]
        harness_catalog: Option<PathBuf>,
        /// Optional pre-tokenized rollout traces JSONL captured via `dual-capture`.
        #[arg(long)]
        teacher_traces: Option<PathBuf>,
        /// Enable Channel C Vision `View edit` (patchifier box resample + Image/VideoConfig scaling).
        #[arg(long)]
        enable_view_edit: bool,
        /// Maximum holdout text output token inflation ratio allowed under FinaleCostPolicy.
        #[arg(long, default_value_t = 1.15)]
        max_token_inflation: f64,
        /// Maximum holdout TTS codec frame inflation ratio allowed under FinaleCostPolicy.
        #[arg(long, default_value_t = 1.15)]
        max_tts_frame_inflation: f64,
        /// Maximum encoded vision token budget per image allowed under FinaleCostPolicy.
        #[arg(long, default_value_t = 1024.0)]
        max_vision_tokens: f64,
        /// Archive stale ledger and start clean if `InputsFingerprint` changed.
        #[arg(long)]
        reset_on_stale: bool,
    },
    /// Run built-in axum/tokio `RolloutGateway` + `LocalReconciler` to capture pre-tokenized traces.
    DualCapture {
        #[arg(long)]
        loop_adapter: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        depth: usize,
        #[arg(long)]
        forma_bin: Option<PathBuf>,
        /// Agent binary invoked per rollout episode against ephemeral loopback `OPENAI_BASE_URL`.
        #[arg(long)]
        agent_cmd: PathBuf,
        /// Arguments forwarded to `--agent-cmd`.
        #[arg(long = "agent-arg")]
        agent_args: Vec<String>,
        #[arg(long, default_value_t = 4)]
        rollouts_per_task: usize,
        #[arg(long, default_value_t = 8)]
        limit_tasks: usize,
        #[arg(long, default_value_t = 2)]
        pool_size: usize,
        #[arg(long, default_value_t = 60)]
        timeout_secs: u64,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run budget-tracked AGL-SKILL outer `Proposer` loop to evolve `verified_harness_catalog.json`.
    DualPropose {
        #[arg(long)]
        loop_adapter: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        depth: usize,
        #[arg(long)]
        forma_bin: Option<PathBuf>,
        #[arg(long)]
        harness_catalog: Option<PathBuf>,
        /// Optional external coding agent subprocess; omit to propose in-process on `LoopLFM3`.
        #[arg(long)]
        agent_cmd: Option<PathBuf>,
        #[arg(long = "agent-arg")]
        agent_args: Vec<String>,
        #[arg(long, default_value_t = 4)]
        max_iters: usize,
        #[arg(long, default_value_t = 2)]
        patience: usize,
        #[arg(long, default_value_t = 16)]
        budget_calls: usize,
        #[arg(long, default_value_t = 32768)]
        budget_tokens: usize,
        #[arg(long)]
        enable_view_edit: bool,
        #[arg(long, default_value_t = 1024.0)]
        max_vision_tokens: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Inspect dual-loop weakness weights, verified gaps, quarantined families, and active snapshot.
    DualStatus,
    /// Atomically roll back the dual-loop active snapshot to a promoted round (or base M_0).
    DualRollback {
        /// Target promoted round number; omit to roll back to frozen base M_0.
        #[arg(long)]
        round: Option<usize>,
    },
    /// Export promoted dual-loop artifacts (standalone checkpoint + byte_check + rekey-lfm3-v1).
    DualExport {
        #[arg(long)]
        round: Option<usize>,
        #[arg(long)]
        output: PathBuf,
    },
}

fn model_directory(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    if let Some(path) = std::env::var_os("LFM3_MODEL_DIR") {
        return Ok(path.into());
    }
    let local = PathBuf::from("models/LFM3-Omni-2B");
    if local.is_dir() {
        return Ok(local);
    }
    let home = std::env::var_os("HOME").ok_or("model directory not provided")?;
    Ok(PathBuf::from(home).join("models/LiquidAI/LFM3-Omni-2B"))
}

fn precision() -> Precision {
    if cfg!(any(feature = "wgpu", feature = "metal")) {
        Precision::F16
    } else {
        Precision::F32
    }
}

fn execute() -> Result<(), String> {
    let args = Args::parse();
    private_state_directory(&args.state)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = shutdown.clone();
    ctrlc::set_handler(move || flag.store(true, Ordering::Release)).map_err(|e| e.to_string())?;
    match args.command {
        Command::DualRun {
            rounds,
            budget,
            loop_adapter,
            depth,
            forma_bin,
            r2t2_bin,
            r2t2_model,
            breeze_bin,
            dd_rank,
            lm_rank,
            seed,
            harness_catalog,
            teacher_traces,
            enable_view_edit,
            max_token_inflation,
            max_tts_frame_inflation,
            max_vision_tokens,
            reset_on_stale,
        } => {
            let model = model_directory(args.model)?;
            let mut cfg = omni_rsi::dual_loop::engine::DualLoopConfig::default_with_paths(
                model,
                args.state.clone(),
            );
            if loop_adapter.is_some() {
                cfg.loop_adapter_dir = loop_adapter;
            }
            cfg.loop_depth = depth;
            if let Some(fb) = forma_bin {
                cfg.forma_bin = fb;
            }
            cfg.r2t2_bin = r2t2_bin;
            cfg.r2t2_model = r2t2_model;
            cfg.breeze_bin = breeze_bin;
            cfg.rounds = rounds;
            cfg.round_budget = budget;
            cfg.dd_rank = dd_rank;
            cfg.lm_rank = lm_rank;
            cfg.seed = seed;
            cfg.harness_catalog_path = harness_catalog;
            cfg.teacher_traces_path = teacher_traces;
            cfg.enable_view_edit = enable_view_edit;
            cfg.reset_on_stale = reset_on_stale;
            cfg.finale_cost_policy = omni_rsi::dual_loop::planner::FinaleCostPolicy {
                max_text_token_inflation: max_token_inflation,
                max_tts_frame_inflation,
                max_vision_token_budget: max_vision_tokens,
            };
            let device = model_device();
            let ledger =
                omni_rsi::dual_loop::engine::run_dual_loop(&cfg, precision(), &device, &shutdown)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&ledger).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Command::DualCapture {
            loop_adapter,
            depth,
            forma_bin,
            agent_cmd,
            agent_args,
            rollouts_per_task,
            limit_tasks,
            pool_size,
            timeout_secs,
            output,
            seed,
        } => {
            let model = model_directory(args.model)?;
            let base = omni_rsi::dual_loop::engine::DualLoopConfig::default_with_paths(
                model.clone(),
                args.state.clone(),
            );
            let cap_cfg = omni_rsi::dual_loop::engine::DualCaptureConfig {
                model_dir: model,
                loop_adapter_dir: loop_adapter.or(base.loop_adapter_dir),
                loop_depth: depth,
                state_dir: args.state.clone(),
                forma_bin: forma_bin.unwrap_or(base.forma_bin),
                agent_program: agent_cmd,
                agent_args,
                rollouts_per_task,
                limit_tasks,
                pool_size,
                timeout_secs,
                output_path: output.unwrap_or_else(|| args.state.join("teacher_traces.jsonl")),
                seed,
            };
            let device = model_device();
            let summary = omni_rsi::dual_loop::engine::run_dual_capture(
                &cap_cfg,
                precision(),
                &device,
                &shutdown,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Command::DualPropose {
            loop_adapter,
            depth,
            forma_bin,
            harness_catalog,
            agent_cmd,
            agent_args,
            max_iters,
            patience,
            budget_calls,
            budget_tokens,
            enable_view_edit,
            max_vision_tokens,
            seed,
        } => {
            let model = model_directory(args.model)?;
            let mut dcfg = omni_rsi::dual_loop::engine::DualLoopConfig::default_with_paths(
                model,
                args.state.clone(),
            );
            if loop_adapter.is_some() {
                dcfg.loop_adapter_dir = loop_adapter;
            }
            dcfg.loop_depth = depth;
            if let Some(fb) = forma_bin {
                dcfg.forma_bin = fb;
            }
            dcfg.harness_catalog_path = harness_catalog;
            dcfg.enable_view_edit = enable_view_edit;
            dcfg.finale_cost_policy.max_vision_token_budget = max_vision_tokens;
            dcfg.seed = seed;
            let prop_cfg = omni_rsi::dual_loop::engine::DualProposeConfig {
                dual_cfg: dcfg,
                agent_cmd,
                agent_args,
                max_iters,
                patience,
                budget_calls,
                budget_tokens,
            };
            let device = model_device();
            let report = omni_rsi::dual_loop::engine::run_dual_propose(
                &prop_cfg,
                precision(),
                &device,
                &shutdown,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Command::DualStatus => {
            let path = args.state.join("ledger.json");
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("no dual-loop ledger at {}: {e}", path.display()))?;
            let ledger: omni_rsi::dual_loop::planner::DualLoopLedger =
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&ledger).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Command::DualRollback { round } => {
            let path = args.state.join("ledger.json");
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("no dual-loop ledger at {}: {e}", path.display()))?;
            let mut ledger: omni_rsi::dual_loop::planner::DualLoopLedger =
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            ledger.rollback(round)?;
            ledger.save(&args.state)?;
            println!(
                "{}",
                json!({"active_round": ledger.active_round, "rolled_back": true})
            );
            Ok(())
        }
        Command::DualExport { round, output } => {
            let summary = omni_rsi::dual_loop::engine::export_promoted_artifacts(
                &args.state,
                round,
                &output,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
            Ok(())
        }
    }
}

fn main() {
    if let Err(error) = execute() {
        eprintln!("omni-rsi: {error}");
        std::process::exit(1);
    }
}
