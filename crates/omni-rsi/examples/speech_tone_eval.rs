//! CLI bridge for running `#86` (`omni_rsi::speech_tone` and `speech_tone_input`)
//! on real tone datasets, evaluation plans, and model predictions.
//!
//! Usage:
//!   speech_tone_eval prepare-dev --dataset <path> --plan <path> --root <dir> [--out <path>]
//!   speech_tone_eval evaluate    --dataset <path> --plan <path> --predictions <path> --root <dir> --out <path>

use omni_rsi::{
    speech_tone::{ToneDataset, ToneEvaluationPlan, TonePrediction},
    speech_tone_input::{ToneInputLimits, prepare_development_inputs},
};
use serde_json::json;
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

fn arg_value(args: &[String], flag: &str) -> Result<String, String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
        .ok_or_else(|| format!("missing required flag {flag}"))
}

fn opt_arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(value).map_err(|e| format!("serialize json: {e}"))?;
    fs::write(path, body).map_err(|e| format!("write {}: {e}", path.display()))
}

fn cmd_prepare_dev(args: &[String]) -> Result<(), String> {
    let dataset_path = PathBuf::from(arg_value(args, "--dataset")?);
    let plan_path = PathBuf::from(arg_value(args, "--plan")?);
    let root = PathBuf::from(arg_value(args, "--root")?);
    let out_path = opt_arg_value(args, "--out").map(PathBuf::from);

    let dataset: ToneDataset = read_json(&dataset_path)?;
    let plan: ToneEvaluationPlan = read_json(&plan_path)?;
    let stop = AtomicBool::new(false);
    let prepared =
        prepare_development_inputs(&dataset, &plan, &root, &ToneInputLimits::default(), &stop)?;

    let cases: Vec<_> = prepared
        .cases()
        .iter()
        .map(|case| {
            json!({
                "case_id": case.case_id(),
                "record_id": case.record_id(),
                "condition": case.condition(),
                "instruction": case.instruction(),
                "transcript_present": case.transcript().is_some(),
                "sample_rate": case.sample_rate(),
                "sample_count": case.samples().len(),
                "source_audio_sha256": case.source_audio_sha256(),
                "pcm_sha256": case.pcm_sha256(),
                "input_sha256": case.input_sha256(),
            })
        })
        .collect();

    let summary = json!({
        "run_id": plan.run_id,
        "split": plan.split,
        "case_count": cases.len(),
        "declaration_sha256": prepared.declaration_sha256(),
        "holdout_pcm_independence": prepared.holdout_pcm_independence(),
        "execution_provenance": prepared.execution_provenance(),
        "cases": cases,
    });

    if let Some(out) = out_path {
        write_json(&out, &summary)?;
    }
    println!(
        "prepare-dev OK: run_id={} cases={} declaration_sha256={} holdout_pcm_independence={}",
        plan.run_id,
        prepared.cases().len(),
        prepared.declaration_sha256(),
        prepared.holdout_pcm_independence(),
    );
    Ok(())
}

fn cmd_evaluate(args: &[String]) -> Result<(), String> {
    let dataset_path = PathBuf::from(arg_value(args, "--dataset")?);
    let plan_path = PathBuf::from(arg_value(args, "--plan")?);
    let preds_path = PathBuf::from(arg_value(args, "--predictions")?);
    let root = PathBuf::from(arg_value(args, "--root")?);
    let out_path = PathBuf::from(arg_value(args, "--out")?);

    let dataset: ToneDataset = read_json(&dataset_path)?;
    let plan: ToneEvaluationPlan = read_json(&plan_path)?;
    let predictions: Vec<TonePrediction> = read_json(&preds_path)?;

    let report = plan.evaluate(&dataset, &root, &predictions)?;
    write_json(&out_path, &report)?;

    let full_recall = report
        .by_input
        .get(&omni_rsi::speech_tone::ToneInput::Full)
        .and_then(|m| m.macro_recall);
    let full_ece = report
        .by_input
        .get(&omni_rsi::speech_tone::ToneInput::Full)
        .and_then(|m| m.calibration.ece);
    println!(
        "evaluate OK: run_id={} rows={} pairs={} full_macro_recall={:?} full_ece={:?} -> {}",
        report.run_id,
        report.rows.len(),
        report.pairs.len(),
        full_recall,
        full_ece,
        out_path.display(),
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("prepare-dev") => cmd_prepare_dev(&args[1..]),
        Some("evaluate") => cmd_evaluate(&args[1..]),
        _ => Err("usage: speech_tone_eval <prepare-dev|evaluate> --dataset <p> --plan <p> [--predictions <p>] --root <dir> [--out <p>]".into()),
    };
    if let Err(err) = result {
        eprintln!("speech_tone_eval error: {err}");
        std::process::exit(1);
    }
}
