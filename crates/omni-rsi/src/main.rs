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
        burn::tensor::Device::metal(Default::default())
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
    },
    /// Inspect dual-loop weakness weights, verified gaps, quarantined families, and active snapshot.
    DualStatus,
    /// Atomically roll back the dual-loop active snapshot to a promoted round (or base M_0).
    DualRollback {
        /// Target promoted round number; omit to roll back to frozen base M_0.
        #[arg(long)]
        round: Option<usize>,
    },
    /// Export promoted dual-loop artifacts (standalone in-place DepthDecoder checkpoint + rekey-lfm3-v1).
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
            let device = model_device();
            let ledger =
                omni_rsi::dual_loop::engine::run_dual_loop(&cfg, precision(), &device, &shutdown)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&ledger).map_err(|e| e.to_string())?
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
