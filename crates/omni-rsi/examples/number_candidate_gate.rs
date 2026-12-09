//! Method-agnostic CLI for candidate preregistration, verification, and native
//! `lfm3-omni` development evaluation (#90, ADR-0009).
//!
//! Requires no `training` / `AutodiffBackend` feature and never reads private
//! blind holdout secrets or activates any candidate.

use burn::tensor::Device;
use omni_lfm3::LoopCdRef;
use omni_rsi::number_candidate_gate::{
    CandidateArtifact, CandidatePrecision, GateOptions, ToolPaths,
    evaluate_chinese_regression_native, evaluate_development_native, preregister_candidate,
    recheck_candidate_report, verify_candidate_registration,
};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(not(any(feature = "metal", feature = "cpu")))]
compile_error!("select the cpu or metal feature");

fn eval_device() -> Device {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        Device::metal(Default::default())
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        Device::flex()
    }
}

fn backend_name() -> &'static str {
    if cfg!(all(feature = "metal", target_os = "macos")) {
        "metal"
    } else if cfg!(feature = "wgpu") {
        "wgpu"
    } else {
        "flex"
    }
}

const USAGE: &str = "\
Usage:
  number_candidate_gate <preregister|verify|dev|recheck|chinese-regression> \\
    --model BASE_MODEL_DIR --data V3_DATA_DIR --registration REG_DIR \\
    [--report-dir REPORT_DIR] \\
    [--candidate-model STANDALONE_MODEL_DIR | --loop-adapter LOOP_ADAPTER_DIR] \\
    [--loop-depth N] [--loop-cd-omega F32] [--loop-cd-ref prev|first] [--loop-anchor-only] \\
    [--precision f16|f32] \\
    [--r2t2-model DIR --r2t2-binary BIN] [--breeze-model DIR --breeze-binary BIN]

Supports unmodified base models, BaseRSI standalone rewritten model directories,
and base + loop-lfm3-v1 adapter directories without Burn training checkpoints.
Reports never activate a candidate or read blind holdout secrets.";

#[derive(Default)]
struct CliArgs {
    command: String,
    model: Option<PathBuf>,
    data: Option<PathBuf>,
    registration: Option<PathBuf>,
    report_dir: Option<PathBuf>,
    candidate_model: Option<PathBuf>,
    loop_adapter: Option<PathBuf>,
    loop_depth: Option<usize>,
    loop_cd_omega: Option<f32>,
    loop_cd_ref: Option<LoopCdRef>,
    loop_anchor_only: bool,
    precision: Option<CandidatePrecision>,
    r2t2_model: Option<PathBuf>,
    r2t2_binary: Option<PathBuf>,
    breeze_model: Option<PathBuf>,
    breeze_binary: Option<PathBuf>,
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let raw: Vec<_> = std::env::args_os().skip(1).collect();
    if raw.is_empty() || raw[0] == "--help" || raw[0] == "-h" {
        println!("{USAGE}");
        return Ok(None);
    }
    let mut cli = CliArgs {
        command: raw[0].to_str().ok_or("non-UTF8 command")?.to_owned(),
        ..Default::default()
    };
    let mut idx = 1;
    while idx < raw.len() {
        let flag = raw[idx].to_str().ok_or("non-UTF8 option")?;
        if flag == "--loop-anchor-only" {
            cli.loop_anchor_only = true;
            idx += 1;
            continue;
        }
        if idx + 1 >= raw.len() {
            return Err(format!("missing value for {flag}"));
        }
        let val = &raw[idx + 1];
        let val_str = val.to_str().ok_or("non-UTF8 option value")?;
        match flag {
            "--model" => cli.model = Some(PathBuf::from(val)),
            "--data" => cli.data = Some(PathBuf::from(val)),
            "--registration" => cli.registration = Some(PathBuf::from(val)),
            "--report-dir" => cli.report_dir = Some(PathBuf::from(val)),
            "--candidate-model" => cli.candidate_model = Some(PathBuf::from(val)),
            "--loop-adapter" => cli.loop_adapter = Some(PathBuf::from(val)),
            "--loop-depth" => {
                cli.loop_depth = Some(
                    val_str
                        .parse::<usize>()
                        .map_err(|_| "invalid --loop-depth")?,
                )
            }
            "--loop-cd-omega" => {
                cli.loop_cd_omega = Some(
                    val_str
                        .parse::<f32>()
                        .map_err(|_| "invalid --loop-cd-omega")?,
                )
            }
            "--loop-cd-ref" => {
                cli.loop_cd_ref = Some(match val_str {
                    "prev" => LoopCdRef::Prev,
                    "first" => LoopCdRef::First,
                    _ => return Err("invalid --loop-cd-ref (use prev|first)".into()),
                })
            }
            "--precision" => {
                cli.precision = Some(match val_str {
                    "f16" => CandidatePrecision::F16,
                    "f32" => CandidatePrecision::F32,
                    _ => return Err("invalid --precision (use f16|f32)".into()),
                })
            }
            "--r2t2-model" => cli.r2t2_model = Some(PathBuf::from(val)),
            "--r2t2-binary" => cli.r2t2_binary = Some(PathBuf::from(val)),
            "--breeze-model" => cli.breeze_model = Some(PathBuf::from(val)),
            "--breeze-binary" => cli.breeze_binary = Some(PathBuf::from(val)),
            _ => return Err(format!("unknown option: {flag}")),
        }
        idx += 2;
    }
    Ok(Some(cli))
}

fn execute() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };
    if cli.candidate_model.is_some() && cli.loop_adapter.is_some() {
        return Err("--candidate-model and --loop-adapter are mutually exclusive".into());
    }
    let has_loop_override = cli.loop_depth.is_some()
        || cli.loop_cd_omega.is_some()
        || cli.loop_cd_ref.is_some()
        || cli.loop_anchor_only;
    if has_loop_override && cli.loop_adapter.is_none() {
        return Err("--loop-* options require --loop-adapter".into());
    }
    if cli.r2t2_model.is_some() != cli.r2t2_binary.is_some()
        || cli.breeze_model.is_some() != cli.breeze_binary.is_some()
    {
        return Err("tool options require both model and binary paths".into());
    }

    let model = cli.model.ok_or("missing --model")?;
    let data = cli.data.ok_or("missing --data")?;
    let registration = cli.registration.ok_or("missing --registration")?;
    let precision = cli.precision.unwrap_or(if cfg!(feature = "metal") {
        CandidatePrecision::F16
    } else {
        CandidatePrecision::F32
    });

    let candidate = if let Some(dir) = cli.candidate_model {
        CandidateArtifact::StandaloneWeights { model_dir: dir }
    } else if let Some(dir) = cli.loop_adapter {
        let runtime = if has_loop_override {
            let cfg_bytes = std::fs::read(dir.join("loop_config.json"))
                .map_err(|e| format!("read loop_config.json: {e}"))?;
            let cfg: omni_lfm3::LoopAdapterConfig =
                serde_json::from_slice(&cfg_bytes).map_err(|e| e.to_string())?;
            let mut rt = cfg.default_runtime();
            if let Some(depth) = cli.loop_depth {
                rt.depth = depth;
            }
            if let Some(omega) = cli.loop_cd_omega {
                rt.cd_omega = omega;
            }
            if let Some(cd_ref) = cli.loop_cd_ref {
                rt.cd_ref = cd_ref;
            }
            if cli.loop_anchor_only {
                rt.anchor_only = true;
            }
            Some(rt)
        } else {
            None
        };
        CandidateArtifact::LoopAdapter {
            adapter_dir: dir,
            runtime,
        }
    } else {
        CandidateArtifact::StockBase
    };

    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(feature = "native")]
    {
        let signal = Arc::clone(&stop);
        ctrlc::set_handler(move || signal.store(true, Ordering::Release))
            .map_err(|e| e.to_string())?;
    }

    let device = eval_device();
    let backend = backend_name();
    let evaluator = std::env::current_exe().map_err(|e| e.to_string())?;
    let options = GateOptions {
        data_root: &data,
        base_model_dir: &model,
        candidate: &candidate,
        evaluator_file: &evaluator,
        backend,
        precision,
        r2t2: cli.r2t2_model.zip(cli.r2t2_binary).map(|(m, b)| ToolPaths {
            model: m,
            binary: b,
        }),
        breeze: cli
            .breeze_model
            .zip(cli.breeze_binary)
            .map(|(m, b)| ToolPaths {
                model: m,
                binary: b,
            }),
    };

    let output = match cli.command.as_str() {
        "preregister" => {
            let reg = preregister_candidate(&options, &registration, &stop)?;
            serde_json::json!({
                "status": reg.status(),
                "candidate_eligible": reg.candidate_eligible(),
                "protocol_sha256": reg.protocol_sha256(),
                "candidate": reg.candidate(),
                "dev_cases": reg.data().dev().len(),
            })
        }
        "verify" => {
            let reg = verify_candidate_registration(&options, &registration, &stop)?;
            serde_json::json!({
                "verified": true,
                "status": reg.status(),
                "candidate_eligible": reg.candidate_eligible(),
                "protocol_sha256": reg.protocol_sha256(),
                "candidate": reg.candidate(),
                "dev_cases": reg.data().dev().len(),
            })
        }
        "dev" => {
            let report_dir = cli.report_dir.ok_or("dev requires --report-dir")?;
            evaluate_development_native(&options, &registration, &report_dir, &device, &stop)?
        }
        "recheck" => {
            let report_dir = cli.report_dir.ok_or("recheck requires --report-dir")?;
            let reg = verify_candidate_registration(&options, &registration, &stop)?;
            recheck_candidate_report(&reg, &report_dir, &stop)?
        }
        "chinese-regression" => {
            let report_dir = cli
                .report_dir
                .ok_or("chinese-regression requires --report-dir")?;
            evaluate_chinese_regression_native(
                &options,
                &registration,
                &report_dir,
                &device,
                &stop,
            )?
        }
        other => return Err(format!("unknown command: {other}\n\n{USAGE}")),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&output).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() {
    if let Err(error) = execute() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
