//! Method-agnostic native Rust development gate and holdout inference runner.
//!
//! Decouples candidate identity, protocol preregistration, development
//! recomputation, and one-use blind holdout execution from legacy Rust/Burn
//! training checkpoints and offline Python fitting scripts (ADR-0009, #90).
//!
//! A candidate is any frozen artifact runnable by native `omni-lfm3`:
//! - unmodified base model (`StockBase`)
//! - standalone rewritten checkpoint directory (`StandaloneWeights`, e.g.
//!   BaseRSI in-place `model.safetensors` or bundled loop checkpoint)
//! - base model plus validated `loop-lfm3-v1` adapter (`LoopAdapter`)
//!
//! Injected/mock runs and any run with missing regressions or unverified
//! provenance always return `status = "insufficient_evidence"`,
//! `candidate_eligible = false`, and never issue a holdout qualification.

use crate::{
    number_blind_holdout::PublicMetadata,
    number_development::{
        CaseIdentity, DevelopmentData, FrozenSwap, RegressionIdentity, ToolPaths, case_identities,
        check_artifact_tree, check_tool_binary, create_registration_directory, hash_regular_path,
        model_and_codec_fingerprints, open_root, read_single_link_child, regression_identities,
        swap_mapping, update_pcm_digest,
    },
    number_formal_holdout::{
        HoldoutInference,
        journal::{CommittedText, Journal, ObservationStream, end_value},
    },
    number_gate::{
        PairedCase, PairedOutcome, PairedStatistics, gain_at_least_five_points, paired_statistics,
    },
    number_regression::{self, Arm, ChineseManifest},
    number_v3_evaluation::{DecodedText, TextEnd},
    number_v3_voice_recheck::strict_json,
    safe_fs::{AnchoredDir, read_single_link_child as anchored_single_link_child},
    speech_number_evaluation::{answer_number, mentions_number},
};
use burn::tensor::backend::Backend;
use omni_lfm3::{
    LoopAdapterConfig, LoopCdRef, LoopRuntimeOptions, Precision,
    config::Config as Lfm3Config,
    generate::{EndReason, GenerationOptions, generate_greedy},
    model::OmniModel,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::{self, File},
    io::Write,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

const INSTRUCTION: &str = "把听到的数字加一，用中文回答。";
const PROTOCOL_VERSION: u32 = 2;
const PROTOCOL_DOMAIN: &[u8] = b"omni-rsi-number-candidate-preregistration-v2\0";
const CANDIDATE_DOMAIN: &[u8] = b"omni-rsi/number-candidate/v1\0";
const EVAL_CODE_DOMAIN: &[u8] = b"omni-rsi/number-candidate-eval-code/v1\0";
const MAX_PROTOCOL_BYTES: usize = 32 * 1024 * 1024;
const MAX_REPORT_BYTES: usize = 64 * 1024 * 1024;
const MAX_JOURNAL_READ_BYTES: u64 = 128 * 1024 * 1024;
const MAX_CONFIG_BYTES: u64 = 8 * 1024 * 1024;
const MAX_LOOP_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_LOOP_WEIGHTS_BYTES: u64 = 512 * 1024 * 1024;
const MAX_TEXT_BYTES_PER_OBS: usize = 4096;
const MAX_TOTAL_TEXT_BYTES: usize = 16 * 1024 * 1024;
const MAX_PROTOCOL_NODES: usize = 1_000_000;
const MAX_REPORT_NODES: usize = 750_000;

/// Method-agnostic evaluation source files hashed into `evaluation_code_sha256`.
/// Explicitly excludes offline Python fitting scripts and legacy Rust/Burn
/// training source files so trainer or script edits do not break registrations.
const EVALUATION_CODE_SOURCES: &[(&str, &[u8])] = &[
    (
        "number_candidate_gate.rs",
        include_bytes!("number_candidate_gate.rs"),
    ),
    ("number_gate.rs", include_bytes!("number_gate.rs")),
    (
        "number_blind_holdout.rs",
        include_bytes!("number_blind_holdout.rs"),
    ),
    (
        "number_holdout_ledger.rs",
        include_bytes!("number_holdout_ledger.rs"),
    ),
    (
        "number_formal_holdout.rs",
        include_bytes!("number_formal_holdout.rs"),
    ),
    (
        "number_formal_holdout_identity.rs",
        include_bytes!("number_formal_holdout_identity.rs"),
    ),
    (
        "number_formal_holdout_journal.rs",
        include_bytes!("number_formal_holdout_journal.rs"),
    ),
    (
        "number_formal_holdout_scoring.rs",
        include_bytes!("number_formal_holdout_scoring.rs"),
    ),
    (
        "number_development.rs",
        include_bytes!("number_development.rs"),
    ),
    (
        "number_regression.rs",
        include_bytes!("number_regression.rs"),
    ),
    (
        "speech_number_evaluation.rs",
        include_bytes!("speech_number_evaluation.rs"),
    ),
    (
        "speech_audio_data.rs",
        include_bytes!("speech_audio_data.rs"),
    ),
    ("safe_fs.rs", include_bytes!("safe_fs.rs")),
    ("private_acl.rs", include_bytes!("private_acl.rs")),
];

/// Names of the evaluation-only Rust source files bound by this gate.
pub fn evaluation_code_source_names() -> Vec<&'static str> {
    EVALUATION_CODE_SOURCES
        .iter()
        .map(|(name, _)| *name)
        .collect()
}

/// Deterministic SHA-256 of the method-agnostic evaluation implementation only.
pub fn evaluation_code_sha256() -> String {
    let mut hash = Sha256::new();
    hash.update(EVAL_CODE_DOMAIN);
    for (name, bytes) in EVALUATION_CODE_SOURCES {
        feed_part(&mut hash, name.as_bytes());
        feed_part(&mut hash, bytes);
    }
    format!("{:x}", hash.finalize())
}

fn feed_part(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
}

fn interrupted(stop: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::Acquire) {
        Err("interrupted".into())
    } else {
        Ok(())
    }
}

/// Frozen inference precision for native `lfm3-omni` execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CandidatePrecision {
    F32,
    F16,
}

impl CandidatePrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    pub fn to_lfm3(self) -> Precision {
        match self {
            Self::F32 => Precision::F32,
            Self::F16 => Precision::F16,
        }
    }
}

/// Any frozen inference artifact runnable by native `lfm3-omni`.
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateArtifact {
    /// Unmodified base `LFM3-Omni` checkpoint directory (control arm).
    StockBase,
    /// Standalone `LFM3-Omni` checkpoint directory (e.g. BaseRSI in-place
    /// rewritten `model.safetensors` or bundled loop checkpoint).
    StandaloneWeights { model_dir: PathBuf },
    /// Base `LFM3-Omni` checkpoint plus a validated `loop-lfm3-v1` adapter.
    LoopAdapter {
        adapter_dir: PathBuf,
        runtime: Option<LoopRuntimeOptions>,
    },
}

/// Canonical frozen loop runtime parameters (including IEEE-754 bit pattern).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenLoopRuntime {
    pub depth: usize,
    pub cd_omega_bits: u32,
    pub cd_ref: String,
    pub anchor_only: bool,
}

impl FrozenLoopRuntime {
    fn from_options(options: LoopRuntimeOptions) -> Result<Self, String> {
        options.validate().map_err(|e| e.to_string())?;
        let cd_omega = if options.cd_omega == 0.0 {
            0.0_f32
        } else {
            options.cd_omega
        };
        Ok(Self {
            depth: options.depth,
            cd_omega_bits: cd_omega.to_bits(),
            cd_ref: match options.cd_ref {
                LoopCdRef::Prev => "prev".into(),
                LoopCdRef::First => "first".into(),
            },
            anchor_only: options.anchor_only,
        })
    }
}

/// Method-agnostic cryptographic identity of a frozen candidate artifact.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateIdentity {
    pub kind: String,
    pub candidate_sha256: String,
    pub base_model_sha256: String,
    pub codec_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standalone_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standalone_codec_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_config_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_runtime: Option<FrozenLoopRuntime>,
}

/// Inputs for candidate-agnostic preregistration, verification, and dev runs.
pub struct GateOptions<'a> {
    pub data_root: &'a Path,
    pub base_model_dir: &'a Path,
    pub candidate: &'a CandidateArtifact,
    pub evaluator_file: &'a Path,
    pub backend: &'a str,
    pub precision: CandidatePrecision,
    pub r2t2: Option<ToolPaths>,
    pub breeze: Option<ToolPaths>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FrozenDecodePolicy {
    backend: String,
    precision: CandidatePrecision,
    decode: String,
    max_tokens: usize,
    input_sample_rate: u32,
    context: String,
    max_context_tokens: u64,
    stop_tokens: Vec<u32>,
    suppress_tokens: Vec<u32>,
    instruction: String,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FrozenCandidateProtocol {
    version: u32,
    rule: String,
    answer_scoring: String,
    silence_scoring: String,
    statistics_method: String,
    minimum_independent_cases: usize,
    minimum_gain_percentage_points: usize,
    swap_mapping_method: String,
    evaluation_code_sha256: String,
    evaluator_sha256: String,
    decode: FrozenDecodePolicy,
    candidate: CandidateIdentity,
    train_manifest_sha256: String,
    dev_manifest_sha256: String,
    train_groups_sha256: String,
    dev_groups_sha256: String,
    train_cases: Vec<CaseIdentity>,
    dev_cases: Vec<CaseIdentity>,
    swaps: Vec<FrozenSwap>,
    blind_public_fingerprint: String,
    r2t2_sha256: Option<String>,
    breeze_sha256: Option<String>,
    regression_plan_sha256: String,
    regression_inputs: Vec<RegressionIdentity>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ProtocolEnvelope {
    version: u32,
    status: String,
    candidate_eligible: bool,
    protocol_sha256: String,
    protocol: FrozenCandidateProtocol,
}

/// Verified frozen registration for any `lfm3-omni`-runnable candidate.
/// Holding this value never authorizes holdout access or candidate activation.
pub struct RegisteredCandidate {
    data: DevelopmentData,
    protocol_sha256: String,
    candidate: CandidateIdentity,
    swaps: Vec<FrozenSwap>,
    decode: FrozenDecodePolicy,
    regression_inputs: Vec<RegressionIdentity>,
}

impl RegisteredCandidate {
    pub fn data(&self) -> &DevelopmentData {
        &self.data
    }
    pub fn protocol_sha256(&self) -> &str {
        &self.protocol_sha256
    }
    pub fn candidate(&self) -> &CandidateIdentity {
        &self.candidate
    }
    pub fn candidate_sha256(&self) -> &str {
        &self.candidate.candidate_sha256
    }
    pub fn swaps(&self) -> &[FrozenSwap] {
        &self.swaps
    }
    pub fn stop_tokens(&self) -> &[u32] {
        &self.decode.stop_tokens
    }
    pub fn public_holdout(&self) -> &PublicMetadata {
        self.data.blind()
    }
    pub fn status(&self) -> &'static str {
        "insufficient_evidence"
    }
    pub fn candidate_eligible(&self) -> bool {
        false
    }

    fn generation_options(&self) -> GenerationOptions {
        GenerationOptions {
            max_tokens: self.decode.max_tokens,
            stop_tokens: self.decode.stop_tokens.clone(),
            suppress_tokens: self.decode.suppress_tokens.clone(),
        }
    }
}

fn valid_simple_filename(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(parts.next(), Some(Component::Normal(part)) if part == name)
        && parts.next().is_none()
        && !name.is_empty()
        && name.len() <= 255
        && !name.contains('\\')
        && !name.chars().any(char::is_control)
}

fn read_anchored_json(
    dir: &AnchoredDir,
    name: &str,
    limit: u64,
    stop: &AtomicBool,
) -> Result<(Vec<u8>, serde_json::Value), String> {
    let bytes = anchored_single_link_child(dir.as_file(), OsStr::new(name), limit, None, stop)?;
    let value = strict_json(&bytes, 200_000, stop)?;
    Ok((bytes, value))
}

fn parse_decode_policy(
    model_dir: &Path,
    backend: &str,
    precision: CandidatePrecision,
    stop: &AtomicBool,
) -> Result<FrozenDecodePolicy, String> {
    if backend.trim().is_empty()
        || backend.trim() != backend
        || backend.len() > 256
        || backend.chars().any(char::is_control)
    {
        return Err("invalid preregistered backend".into());
    }
    let dir = AnchoredDir::open_selected(model_dir)?;
    let (_, config) = read_anchored_json(&dir, "config.json", MAX_CONFIG_BYTES, stop)?;
    let (_, generation) =
        read_anchored_json(&dir, "generation_config.json", MAX_CONFIG_BYTES, stop)?;
    let number = |value: &serde_json::Value| {
        value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "invalid generation token ID".to_owned())
    };
    let mut stops = match &generation["eos_token_id"] {
        serde_json::Value::Array(values) => {
            values.iter().map(number).collect::<Result<Vec<_>, _>>()?
        }
        value => vec![number(value)?],
    };
    stops.sort_unstable();
    stops.dedup();
    let suppress = [
        "image_token_id",
        "audio_token_id",
        "video_token_id",
        "audio_out_token_id",
        "audio_start_token_id",
        "mixed_start_token_id",
    ]
    .iter()
    .map(|key| number(&config[*key]))
    .collect::<Result<Vec<_>, _>>()?;
    let vocab = config
        .pointer("/text_config/vocab_size")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing text vocabulary")?;
    let context = config
        .pointer("/text_config/max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or("missing context limit")?;
    if stops.is_empty()
        || suppress[..3].iter().collect::<HashSet<_>>().len() != 3
        || stops
            .iter()
            .chain(&suppress)
            .any(|token| u64::from(*token) >= vocab)
    {
        return Err("invalid registered generation parameters".into());
    }
    Ok(FrozenDecodePolicy {
        backend: backend.to_owned(),
        precision,
        decode: "greedy".into(),
        max_tokens: 32,
        input_sample_rate: 16_000,
        context: "fresh_per_input".into(),
        max_context_tokens: context,
        stop_tokens: stops,
        suppress_tokens: suppress,
        instruction: INSTRUCTION.into(),
    })
}

fn load_base_lfm3_config(model_dir: &Path, stop: &AtomicBool) -> Result<Lfm3Config, String> {
    let dir = AnchoredDir::open_selected(model_dir)?;
    let bytes = anchored_single_link_child(
        dir.as_file(),
        OsStr::new("config.json"),
        MAX_CONFIG_BYTES,
        None,
        stop,
    )?;
    let config: Lfm3Config =
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid LFM3 config.json: {e}"))?;
    if config.model_type != "lfm3_omni" {
        return Err(format!("unexpected model_type {:?}", config.model_type));
    }
    Ok(config)
}

fn inspect_loop_config_in_dir(
    dir_path: &Path,
    base_config: &Lfm3Config,
    runtime_override: Option<LoopRuntimeOptions>,
    allow_embedded_model_weights: bool,
    stop: &AtomicBool,
) -> Result<(String, String, FrozenLoopRuntime), String> {
    check_artifact_tree(dir_path, stop)?;
    let dir = AnchoredDir::open_selected(dir_path)?;
    let cfg_bytes = anchored_single_link_child(
        dir.as_file(),
        OsStr::new("loop_config.json"),
        MAX_LOOP_CONFIG_BYTES,
        None,
        stop,
    )?;
    let _ = strict_json(&cfg_bytes, 50_000, stop)?;
    let config: LoopAdapterConfig =
        serde_json::from_slice(&cfg_bytes).map_err(|e| format!("invalid loop_config.json: {e}"))?;
    config
        .validate(&base_config.text_config)
        .map_err(|e| e.to_string())?;
    let runtime = runtime_override.unwrap_or_else(|| config.default_runtime());
    let frozen_runtime = FrozenLoopRuntime::from_options(runtime)?;
    if !valid_simple_filename(&config.weights_file) {
        return Err("loop adapter weights_file must be a simple filename".into());
    }
    if !allow_embedded_model_weights && config.weights_file == "model.safetensors" {
        return Err("external loop adapter cannot reference model.safetensors".into());
    }
    let weights_sha256 =
        if allow_embedded_model_weights && config.weights_file == "model.safetensors" {
            config.weights_sha256.clone()
        } else {
            let weights_bytes = anchored_single_link_child(
                dir.as_file(),
                OsStr::new(&config.weights_file),
                MAX_LOOP_WEIGHTS_BYTES,
                None,
                stop,
            )?;
            let actual = format!("{:x}", Sha256::digest(&weights_bytes));
            if actual != config.weights_sha256 {
                return Err("loop adapter weights SHA-256 mismatch".into());
            }
            actual
        };
    let loop_config_sha256 = format!("{:x}", Sha256::digest(&cfg_bytes));
    Ok((loop_config_sha256, weights_sha256, frozen_runtime))
}

/// Compute a strict, method-agnostic cryptographic identity for any candidate
/// runnable by native `lfm3-omni`.
pub fn fingerprint_candidate(
    base_model_dir: &Path,
    candidate: &CandidateArtifact,
    backend: &str,
    precision: CandidatePrecision,
    stop: &AtomicBool,
) -> Result<CandidateIdentity, String> {
    interrupted(stop)?;
    let (base_model_sha256, codec_sha256) = model_and_codec_fingerprints(base_model_dir, stop)?;
    let base_decode = parse_decode_policy(base_model_dir, backend, precision, stop)?;

    match candidate {
        CandidateArtifact::StockBase => {
            let mut hash = Sha256::new();
            hash.update(CANDIDATE_DOMAIN);
            feed_part(&mut hash, b"stock_base");
            feed_part(&mut hash, base_model_sha256.as_bytes());
            feed_part(&mut hash, codec_sha256.as_bytes());
            Ok(CandidateIdentity {
                kind: "stock_base".into(),
                candidate_sha256: format!("{:x}", hash.finalize()),
                base_model_sha256,
                codec_sha256,
                standalone_model_sha256: None,
                standalone_codec_sha256: None,
                loop_config_sha256: None,
                loop_weights_sha256: None,
                loop_runtime: None,
            })
        }
        CandidateArtifact::StandaloneWeights { model_dir } => {
            let (cand_model_sha256, cand_codec_sha256) =
                model_and_codec_fingerprints(model_dir, stop)?;
            let cand_decode = parse_decode_policy(model_dir, backend, precision, stop)?;
            if cand_decode != base_decode {
                return Err(
                    "standalone candidate decode/token configuration differs from base model"
                        .into(),
                );
            }
            let (loop_config_sha256, loop_weights_sha256, loop_runtime) =
                match fs::symlink_metadata(model_dir.join("loop_config.json")) {
                    Ok(_) => {
                        let cand_cfg = load_base_lfm3_config(model_dir, stop)?;
                        let (cfg_sha, w_sha, rt) =
                            inspect_loop_config_in_dir(model_dir, &cand_cfg, None, true, stop)?;
                        (Some(cfg_sha), Some(w_sha), Some(rt))
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, None, None),
                    Err(e) => return Err(e.to_string()),
                };
            let mut hash = Sha256::new();
            hash.update(CANDIDATE_DOMAIN);
            feed_part(&mut hash, b"standalone_weights");
            feed_part(&mut hash, base_model_sha256.as_bytes());
            feed_part(&mut hash, codec_sha256.as_bytes());
            feed_part(&mut hash, cand_model_sha256.as_bytes());
            feed_part(&mut hash, cand_codec_sha256.as_bytes());
            if let Some(cfg_sha) = &loop_config_sha256 {
                feed_part(&mut hash, cfg_sha.as_bytes());
            }
            if let Some(w_sha) = &loop_weights_sha256 {
                feed_part(&mut hash, w_sha.as_bytes());
            }
            if let Some(rt) = &loop_runtime {
                let rt_bytes = serde_json::to_vec(rt).map_err(|e| e.to_string())?;
                feed_part(&mut hash, &rt_bytes);
            }
            Ok(CandidateIdentity {
                kind: "standalone_weights".into(),
                candidate_sha256: format!("{:x}", hash.finalize()),
                base_model_sha256,
                codec_sha256,
                standalone_model_sha256: Some(cand_model_sha256),
                standalone_codec_sha256: Some(cand_codec_sha256),
                loop_config_sha256,
                loop_weights_sha256,
                loop_runtime,
            })
        }
        CandidateArtifact::LoopAdapter {
            adapter_dir,
            runtime,
        } => {
            if fs::symlink_metadata(base_model_dir.join("loop_config.json")).is_ok() {
                return Err(
                    "base model already contains a bundled loop_config.json; use StandaloneWeights or an unmodified base model"
                        .into(),
                );
            }
            let base_cfg = load_base_lfm3_config(base_model_dir, stop)?;
            let (loop_config_sha256, loop_weights_sha256, frozen_runtime) =
                inspect_loop_config_in_dir(adapter_dir, &base_cfg, *runtime, false, stop)?;
            let rt_bytes = serde_json::to_vec(&frozen_runtime).map_err(|e| e.to_string())?;
            let mut hash = Sha256::new();
            hash.update(CANDIDATE_DOMAIN);
            feed_part(&mut hash, b"loop_lfm3_v1");
            feed_part(&mut hash, base_model_sha256.as_bytes());
            feed_part(&mut hash, codec_sha256.as_bytes());
            feed_part(&mut hash, loop_config_sha256.as_bytes());
            feed_part(&mut hash, loop_weights_sha256.as_bytes());
            feed_part(&mut hash, &rt_bytes);
            Ok(CandidateIdentity {
                kind: "loop_lfm3_v1".into(),
                candidate_sha256: format!("{:x}", hash.finalize()),
                base_model_sha256,
                codec_sha256,
                standalone_model_sha256: None,
                standalone_codec_sha256: None,
                loop_config_sha256: Some(loop_config_sha256),
                loop_weights_sha256: Some(loop_weights_sha256),
                loop_runtime: Some(frozen_runtime),
            })
        }
    }
}

fn protocol_hash(protocol: &FrozenCandidateProtocol) -> Result<String, String> {
    let bytes = serde_json::to_vec(protocol).map_err(|e| e.to_string())?;
    let mut hash = Sha256::new();
    hash.update(PROTOCOL_DOMAIN);
    feed_part(&mut hash, &bytes);
    Ok(format!("{:x}", hash.finalize()))
}

fn build_protocol_snapshot(
    options: &GateOptions<'_>,
    data: &DevelopmentData,
    stop: &AtomicBool,
) -> Result<FrozenCandidateProtocol, String> {
    interrupted(stop)?;
    let swaps = swap_mapping(data.dev())?;
    let (regression_plan_sha256, regression_inputs) =
        regression_identities(options.data_root, stop)?;
    let decode = parse_decode_policy(
        options.base_model_dir,
        options.backend,
        options.precision,
        stop,
    )?;
    let candidate = fingerprint_candidate(
        options.base_model_dir,
        options.candidate,
        options.backend,
        options.precision,
        stop,
    )?;
    if data
        .target_model_fingerprints()
        .is_some_and(|(base, codec)| {
            base != candidate.base_model_sha256 || codec != candidate.codec_sha256
        })
    {
        return Err("target model or codec changed during loading".into());
    }
    let anchor = if options.evaluator_file.starts_with(options.data_root) {
        Some(options.data_root)
    } else if options.evaluator_file.starts_with(options.base_model_dir) {
        Some(options.base_model_dir)
    } else {
        None
    };
    let evaluator_sha256 =
        hash_regular_path(options.evaluator_file, anchor, 2 * 1024 * 1024 * 1024, stop)?;
    let r2t2_sha256 = options
        .r2t2
        .as_ref()
        .map(|tool| {
            interrupted(stop)?;
            check_artifact_tree(&tool.model, stop)?;
            check_tool_binary(&tool.binary)?;
            let value = crate::speech_asr::fingerprints(&tool.model, &tool.binary)?.native;
            interrupted(stop)?;
            Ok::<_, String>(value)
        })
        .transpose()?;
    let breeze_sha256 = options
        .breeze
        .as_ref()
        .map(|tool| {
            interrupted(stop)?;
            check_artifact_tree(&tool.model, stop)?;
            check_tool_binary(&tool.binary)?;
            let value = crate::speech_seed::teacher_fingerprint(&tool.model, &tool.binary)?;
            interrupted(stop)?;
            Ok::<_, String>(value)
        })
        .transpose()?;
    let [train_m, dev_m, train_g, dev_g] = data.manifest_fingerprints();
    Ok(FrozenCandidateProtocol {
        version: PROTOCOL_VERSION,
        rule: "number-plus-one-v1".into(),
        answer_scoring: "single-integer-or-answer-label-0-100-v1".into(),
        silence_scoring: "numeric-mention-v1".into(),
        statistics_method: "bonferroni-clopper-pearson-95-v1".into(),
        minimum_independent_cases: 30,
        minimum_gain_percentage_points: 5,
        swap_mapping_method: "different-answer-bijection-v1".into(),
        evaluation_code_sha256: evaluation_code_sha256(),
        evaluator_sha256,
        decode,
        candidate,
        train_manifest_sha256: train_m.into(),
        dev_manifest_sha256: dev_m.into(),
        train_groups_sha256: train_g.into(),
        dev_groups_sha256: dev_g.into(),
        train_cases: case_identities(data.train())?,
        dev_cases: case_identities(data.dev())?,
        swaps,
        blind_public_fingerprint: data.blind_fingerprint(),
        r2t2_sha256,
        breeze_sha256,
        regression_plan_sha256,
        regression_inputs,
    })
}

/// Freeze a method-agnostic candidate evaluation protocol in a new directory.
/// Never reads private holdout secrets, never overwrites existing directories.
pub fn preregister_candidate(
    options: &GateOptions<'_>,
    registration_dir: &Path,
    stop: &AtomicBool,
) -> Result<RegisteredCandidate, String> {
    interrupted(stop)?;
    match fs::symlink_metadata(registration_dir) {
        Ok(_) => return Err("candidate preregistration directory already exists".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.to_string()),
    }
    let first_data =
        DevelopmentData::load_with_model(options.data_root, options.base_model_dir, stop)?;
    let first = build_protocol_snapshot(options, &first_data, stop)?;
    drop(first_data);
    interrupted(stop)?;
    create_registration_directory(registration_dir)?;
    let data = DevelopmentData::load_with_model(options.data_root, options.base_model_dir, stop)?;
    let protocol = build_protocol_snapshot(options, &data, stop)?;
    if first != protocol {
        return Err("preregistration inputs changed during freezing".into());
    }
    interrupted(stop)?;
    let protocol_sha256 = protocol_hash(&protocol)?;
    let envelope = ProtocolEnvelope {
        version: PROTOCOL_VERSION,
        status: "insufficient_evidence".into(),
        candidate_eligible: false,
        protocol_sha256: protocol_sha256.clone(),
        protocol,
    };
    let bytes = serde_json::to_vec_pretty(&envelope).map_err(|e| e.to_string())?;
    let mut temporary = tempfile::Builder::new()
        .prefix(".candidate-protocol-")
        .tempfile_in(registration_dir)
        .map_err(|e| e.to_string())?;
    temporary
        .write_all(&bytes)
        .and_then(|_| temporary.as_file().sync_all())
        .map_err(|e| e.to_string())?;
    interrupted(stop)?;
    temporary
        .persist_noclobber(registration_dir.join("protocol.json"))
        .map_err(|e| e.error.to_string())?;
    File::open(registration_dir)
        .and_then(|file| file.sync_all())
        .map_err(|e| e.to_string())?;
    let parent = registration_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    File::open(parent)
        .and_then(|file| file.sync_all())
        .map_err(|e| e.to_string())?;
    Ok(RegisteredCandidate {
        data,
        protocol_sha256,
        candidate: envelope.protocol.candidate,
        swaps: envelope.protocol.swaps,
        decode: envelope.protocol.decode,
        regression_inputs: envelope.protocol.regression_inputs,
    })
}

/// Re-read and verify a frozen candidate registration against actual disk files.
pub fn verify_candidate_registration(
    options: &GateOptions<'_>,
    registration_dir: &Path,
    stop: &AtomicBool,
) -> Result<RegisteredCandidate, String> {
    interrupted(stop)?;
    let directory = open_root(registration_dir)?;
    let bytes = read_single_link_child(&directory, "protocol.json", MAX_PROTOCOL_BYTES, stop)?;
    let _ = strict_json(&bytes, MAX_PROTOCOL_NODES, stop)?;
    let envelope: ProtocolEnvelope =
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid candidate protocol: {e}"))?;
    if envelope.version != PROTOCOL_VERSION
        || envelope.protocol.version != PROTOCOL_VERSION
        || envelope.status != "insufficient_evidence"
        || envelope.candidate_eligible
        || protocol_hash(&envelope.protocol)? != envelope.protocol_sha256
    {
        return Err("invalid candidate preregistration checksum or status".into());
    }
    let data = DevelopmentData::load_with_model(options.data_root, options.base_model_dir, stop)?;
    let current = build_protocol_snapshot(options, &data, stop)?;
    if current != envelope.protocol {
        return Err("preregistered candidate inputs or parameters changed".into());
    }
    interrupted(stop)?;
    directory.sync_all().map_err(|e| e.to_string())?;
    let parent = registration_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    File::open(parent)
        .and_then(|file| file.sync_all())
        .map_err(|e| e.to_string())?;
    Ok(RegisteredCandidate {
        data,
        protocol_sha256: envelope.protocol_sha256,
        candidate: envelope.protocol.candidate,
        swaps: envelope.protocol.swaps,
        decode: envelope.protocol.decode,
        regression_inputs: envelope.protocol.regression_inputs,
    })
}

#[cfg(unix)]
fn reserve_report_directory(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::DirBuilderExt;
    match fs::symlink_metadata(path) {
        Ok(_) => return Err("report directory already exists".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    crate::private_acl::checked_directory(parent)?;
    fs::DirBuilder::new()
        .mode(0o700)
        .create(path)
        .map_err(|error| format!("reserve report directory: {error}"))?;
    let report_directory = crate::private_acl::checked_directory(path)?;
    report_directory
        .sync_all()
        .and_then(|_| File::open(parent))
        .and_then(|file| file.sync_all())
        .map_err(|error| format!("sync report directory: {error}"))
}

#[cfg(not(unix))]
fn reserve_report_directory(_: &Path) -> Result<(), String> {
    Err("development reports require Unix file durability".into())
}

fn publish_private_file(
    directory: &Path,
    filename: &str,
    prefix: &str,
    bytes: &[u8],
    stop: &AtomicBool,
) -> Result<(), String> {
    interrupted(stop)?;
    crate::private_acl::checked_directory(directory)?;
    let mut temporary = tempfile::Builder::new()
        .prefix(prefix)
        .tempfile_in(directory)
        .map_err(|e| e.to_string())?;
    crate::private_acl::ensure_safe_acl(temporary.as_file())?;
    let metadata = temporary.as_file().metadata().map_err(|e| e.to_string())?;
    crate::private_acl::ensure_current_owner(&metadata)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if !metadata.is_file() || metadata.permissions().mode() & 0o777 != 0o600 {
            return Err("report file lacks owner-only 0600 permissions".into());
        }
    }
    temporary
        .write_all(bytes)
        .and_then(|_| temporary.as_file().sync_all())
        .map_err(|e| e.to_string())?;
    interrupted(stop)?;
    temporary
        .persist_noclobber(directory.join(filename))
        .map_err(|e| e.error.to_string())?;
    File::open(directory)
        .and_then(|file| file.sync_all())
        .map_err(|e| format!("report published but directory sync failed: {e}"))
}

fn validate_swap_map(registered: &RegisteredCandidate) -> Result<HashMap<String, String>, String> {
    let cases = registered.data().dev();
    if cases.len() < 2 || registered.swaps().len() != cases.len() {
        return Err("invalid frozen development swap mapping".into());
    }
    let by_id: HashMap<_, _> = cases.iter().map(|c| (c.id(), c)).collect();
    let mut mapping = HashMap::with_capacity(cases.len());
    let mut targets = HashSet::with_capacity(cases.len());
    for entry in registered.swaps() {
        let prompt = by_id.get(entry.case_id()).ok_or("unknown frozen case")?;
        let audio = by_id
            .get(entry.audio_case_id())
            .ok_or("unknown frozen swap audio")?;
        if entry.case_id() == entry.audio_case_id()
            || prompt.answer() == audio.answer()
            || mapping
                .insert(entry.case_id().to_owned(), entry.audio_case_id().to_owned())
                .is_some()
            || !targets.insert(entry.audio_case_id())
        {
            return Err("invalid one-to-one frozen swap mapping".into());
        }
    }
    Ok(mapping)
}

fn pcm_digest(samples: &[f32], stop: &AtomicBool) -> Result<String, String> {
    let mut digest = Sha256::new();
    for chunk in samples.chunks(4096) {
        interrupted(stop)?;
        update_pcm_digest(&mut digest, chunk);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn score_text(text: &str, normal_end: bool, expected: Option<u32>) -> Option<bool> {
    expected.map(|answer| {
        normal_end && answer_number(text) == Some(u16::try_from(answer).unwrap_or(u16::MAX))
    })
}

fn control_metrics(values: [usize; 6], cases: usize) -> serde_json::Value {
    serde_json::json!({
        "original_correct": values[0],
        "swapped_correct": values[1],
        "silence_numeric_responses": values[2],
        "original_accuracy": values[0] as f64 / cases as f64,
        "swapped_accuracy": values[1] as f64 / cases as f64,
        "silence_numeric_rate": values[2] as f64 / cases as f64,
        "normal_end": {
            "original": values[3],
            "swapped": values[4],
            "silence": values[5],
        }
    })
}

fn paired_metrics(stats: &PairedStatistics) -> serde_json::Value {
    serde_json::json!({
        "n": stats.n,
        "baseline_correct": stats.baseline_correct,
        "candidate_correct": stats.candidate_correct,
        "candidate_only": stats.candidate_only,
        "baseline_only": stats.baseline_only,
        "both_correct": stats.both_correct,
        "both_wrong": stats.both_wrong,
        "baseline_normal_end": stats.baseline_normal_end,
        "candidate_normal_end": stats.candidate_normal_end,
        "improvement": stats.improvement,
        "interval_95": stats.interval_95,
    })
}

fn build_gate_summary(
    stats: &PairedStatistics,
    counts: [[usize; 6]; 2],
    execution: &str,
) -> (serde_json::Value, Vec<String>, Vec<String>) {
    let enough_cases_30 = stats.n >= 30;
    let independent_groups = stats.interval_95.is_some();
    let gain_five_points = gain_at_least_five_points(stats);
    let confidence_lower_positive = stats.interval_95.is_some_and(|(lower, _)| lower > 0.0);
    let normal_end_original = counts[1][3] >= counts[0][3];
    let normal_end_swapped = counts[1][4] >= counts[0][4];
    let normal_end_silence = counts[1][5] >= counts[0][5];
    let normal_end_no_degradation = normal_end_original && normal_end_swapped && normal_end_silence;

    let mut missing = Vec::new();
    if execution != "local_rust_lfm3_omni" {
        missing.push("real native lfm3-omni execution".into());
    }
    if !enough_cases_30 {
        missing.push("at least 30 independent paired cases".into());
    }
    if !independent_groups {
        missing.push("independent speakers, sessions, recordings and families".into());
    }
    for item in [
        "independent_human_references",
        "source_authorization",
        "output_speech_and_asr",
        "chinese_regression",
        "english_regression",
        "other_omni_regression",
        "reading_regression",
        "dialogue_regression",
    ] {
        missing.push(item.into());
    }

    let mut failures = Vec::new();
    if enough_cases_30 && independent_groups {
        if !gain_five_points {
            failures.push("accuracy improvement below five percentage points".into());
        }
        if !confidence_lower_positive {
            failures.push("paired 95% confidence lower bound is not positive".into());
        }
    }
    if !normal_end_original {
        failures.push("normal-end rate regressed on original audio".into());
    }
    if !normal_end_swapped {
        failures.push("normal-end rate regressed on swapped audio".into());
    }
    if !normal_end_silence {
        failures.push("normal-end rate regressed on silence".into());
    }

    let numeric_gate_passed = enough_cases_30
        && independent_groups
        && gain_five_points
        && confidence_lower_positive
        && normal_end_no_degradation;

    let gate = serde_json::json!({
        "n": stats.n,
        "enough_cases_30": enough_cases_30,
        "independent_groups": independent_groups,
        "gain_at_least_five_points": gain_five_points,
        "confidence_lower_positive": confidence_lower_positive,
        "normal_end_no_degradation": {
            "original": normal_end_original,
            "swapped": normal_end_swapped,
            "silence": normal_end_silence,
            "all_conditions": normal_end_no_degradation,
        },
        "numeric_gate_passed": numeric_gate_passed,
    });
    (gate, missing, failures)
}

fn infer_lfm3_audio_streaming<B: Backend>(
    model: &OmniModel<B>,
    instruction: &str,
    samples: &[f32],
    options: &GenerationOptions,
    stop: &AtomicBool,
    mut stream: ObservationStream<'_>,
) -> Result<CommittedText, String> {
    interrupted(stop)?;
    let messages = [serde_json::json!({
        "role": "user",
        "content": [
            {"type": "text", "text": instruction},
            {"type": "audio"}
        ]
    })];
    let media = [model
        .prepare_audio(samples, 16_000)
        .map_err(|e| e.to_string())?];
    let prompt = model
        .prepare_prompt(&messages, None, &media)
        .map_err(|e| e.to_string())?;
    let mut cache = model.new_text_cache();
    let mut tokens = Vec::new();
    let mut emitted = String::new();
    let mut stream_error: Option<String> = None;
    let result = generate_greedy(
        &model.text,
        prompt.embeddings,
        &mut cache,
        options,
        stop,
        |token| {
            tokens.push(token);
            match model.tokenizer.decode(&tokens, true) {
                Ok(text) if !text.contains('\u{fffd}') && text.starts_with(&emitted) => {
                    let delta = &text[emitted.len()..];
                    if !delta.is_empty() {
                        if let Err(error) = stream.push(delta) {
                            stream_error = Some(error);
                            return false;
                        }
                        emitted = text;
                    }
                    true
                }
                Ok(_) => true,
                Err(error) => {
                    stream_error = Some(error.to_string());
                    false
                }
            }
        },
    )
    .map_err(|e| e.to_string())?;
    if let Some(error) = stream_error {
        return Err(error);
    }
    let final_text = model
        .tokenizer
        .decode(&result.tokens, true)
        .map_err(|e| e.to_string())?;
    if !final_text.starts_with(&emitted) {
        return Err("streamed decoded text diverged from final token sequence".into());
    }
    let remaining = &final_text[emitted.len()..];
    if !remaining.is_empty() {
        stream.push(remaining)?;
    }
    let end = match result.reason {
        EndReason::Stop(id) => TextEnd::Stop(id),
        EndReason::Limit => TextEnd::Limit,
        EndReason::Cancelled => TextEnd::Cancelled,
    };
    stream.finish(end)
}

/// Reusable arm-by-arm native `lfm3-omni` model lifecycle (`baseline` then
/// `candidate`) supporting `StockBase`, `StandaloneWeights`, and `LoopAdapter`.
struct NativeArmModel<B: Backend> {
    base_model_dir: PathBuf,
    candidate: CandidateArtifact,
    precision: Precision,
    device: B::Device,
    options: GenerationOptions,
    instruction: String,
    active_arm: Option<String>,
    model: Option<OmniModel<B>>,
}

impl<B: Backend> NativeArmModel<B> {
    fn new(
        base_model_dir: PathBuf,
        candidate: CandidateArtifact,
        precision: CandidatePrecision,
        device: B::Device,
        options: GenerationOptions,
    ) -> Self {
        Self {
            base_model_dir,
            candidate,
            precision: precision.to_lfm3(),
            device,
            options,
            instruction: INSTRUCTION.into(),
            active_arm: None,
            model: None,
        }
    }

    fn ensure_arm(&mut self, arm: &str) -> Result<&OmniModel<B>, String> {
        if self.active_arm.as_deref() == Some(arm) {
            return self
                .model
                .as_ref()
                .ok_or_else(|| "native model missing".to_owned());
        }
        match (self.active_arm.as_deref(), arm) {
            (None, "baseline") => {
                let mut model =
                    OmniModel::<B>::load(&self.base_model_dir, self.precision, &self.device)
                        .map_err(|e| e.to_string())?;
                model.text.clear_loop_adapter();
                self.model = Some(model);
                self.active_arm = Some("baseline".into());
            }
            (Some("baseline") | None, "candidate") => match &self.candidate {
                CandidateArtifact::StockBase => {
                    if self.model.is_none() {
                        let mut model = OmniModel::<B>::load(
                            &self.base_model_dir,
                            self.precision,
                            &self.device,
                        )
                        .map_err(|e| e.to_string())?;
                        model.text.clear_loop_adapter();
                        self.model = Some(model);
                    }
                    self.active_arm = Some("candidate".into());
                }
                CandidateArtifact::LoopAdapter {
                    adapter_dir,
                    runtime,
                } => {
                    if self.model.is_none() {
                        let model = OmniModel::<B>::load(
                            &self.base_model_dir,
                            self.precision,
                            &self.device,
                        )
                        .map_err(|e| e.to_string())?;
                        self.model = Some(model);
                    }
                    let model = self
                        .model
                        .as_mut()
                        .ok_or_else(|| "missing base model".to_owned())?;
                    model
                        .text
                        .install_loop_adapter_from_dir(adapter_dir, *runtime)
                        .map_err(|e| e.to_string())?;
                    self.active_arm = Some("candidate".into());
                }
                CandidateArtifact::StandaloneWeights { model_dir } => {
                    // Release base weights before loading standalone candidate weights
                    // to avoid holding two 2B models in device memory simultaneously.
                    self.model = None;
                    let model = OmniModel::<B>::load(model_dir, self.precision, &self.device)
                        .map_err(|e| e.to_string())?;
                    self.model = Some(model);
                    self.active_arm = Some("candidate".into());
                }
            },
            _ => return Err(format!("invalid native arm transition to {arm:?}")),
        }
        self.model
            .as_ref()
            .ok_or_else(|| "native model missing".to_owned())
    }

    fn infer_audio(
        &mut self,
        arm: &str,
        samples: &[f32],
        stop: &AtomicBool,
        stream: ObservationStream<'_>,
    ) -> Result<CommittedText, String> {
        let instruction = self.instruction.clone();
        let options = GenerationOptions {
            max_tokens: self.options.max_tokens,
            stop_tokens: self.options.stop_tokens.clone(),
            suppress_tokens: self.options.suppress_tokens.clone(),
        };
        let model = self.ensure_arm(arm)?;
        infer_lfm3_audio_streaming(model, &instruction, samples, &options, stop, stream)
    }
}

/// Native `lfm3-omni` holdout executor implementing `number_formal_holdout::HoldoutInference`.
/// Can only be paired with an internally issued `VerifiedDevelopment` permit.
#[allow(dead_code)]
pub(crate) struct NativeHoldoutRunner<B: Backend> {
    runner: NativeArmModel<B>,
}

#[allow(dead_code)]
impl<B: Backend> NativeHoldoutRunner<B> {
    pub(crate) fn new(
        base_model_dir: PathBuf,
        candidate: CandidateArtifact,
        precision: CandidatePrecision,
        device: B::Device,
        options: GenerationOptions,
    ) -> Self {
        Self {
            runner: NativeArmModel::new(base_model_dir, candidate, precision, device, options),
        }
    }
}

impl<B: Backend> HoldoutInference for NativeHoldoutRunner<B> {
    fn infer(
        &mut self,
        arm: &str,
        samples: &[f32],
        stop: &AtomicBool,
        stream: ObservationStream<'_>,
    ) -> Result<CommittedText, String> {
        self.runner.infer_audio(arm, samples, stop, stream)
    }
}

fn run_development_core(
    registered: &RegisteredCandidate,
    report_dir: &Path,
    execution: &str,
    stop: &AtomicBool,
    mut infer: impl FnMut(&str, &[f32], ObservationStream<'_>) -> Result<CommittedText, String>,
    mut post_verify: impl FnMut() -> Result<(), String>,
) -> Result<serde_json::Value, String> {
    interrupted(stop)?;
    let mapping = validate_swap_map(registered)?;
    let cases = registered.data().dev();
    let by_id: HashMap<_, _> = cases.iter().map(|c| (c.id(), c)).collect();
    let stop_tokens = registered.stop_tokens();
    if stop_tokens.is_empty() {
        return Err("frozen stop policy is empty".into());
    }

    reserve_report_directory(report_dir)?;
    let binding = serde_json::json!({
        "protocol_sha256": registered.protocol_sha256(),
        "candidate_sha256": registered.candidate_sha256(),
        "candidate_kind": registered.candidate().kind,
        "execution": execution,
        "stop_tokens": stop_tokens,
        "evaluation_code_sha256": evaluation_code_sha256(),
    });
    let mut journal = Journal::create(report_dir, &binding)?;

    let outcome = (|| -> Result<serde_json::Value, String> {
        let mut observations = Vec::with_capacity(cases.len() * 6);
        let mut counts = [[0_usize; 6]; 2];
        let mut originals = vec![
            [
                PairedOutcome {
                    correct: false,
                    normal_end: false,
                },
                PairedOutcome {
                    correct: false,
                    normal_end: false,
                },
            ];
            cases.len()
        ];
        let mut total_text_bytes = 0_usize;

        for (arm_index, arm) in ["baseline", "candidate"].into_iter().enumerate() {
            for (case_index, case) in cases.iter().enumerate() {
                let swapped_id = mapping.get(case.id()).ok_or("missing frozen swap")?;
                let swapped = by_id
                    .get(swapped_id.as_str())
                    .ok_or("missing frozen swap case")?;
                let silence = vec![0.0_f32; case.samples().len()];
                for (condition_index, condition, audio_id, samples, expected) in [
                    (
                        0,
                        "original",
                        Some(case.id()),
                        case.samples(),
                        Some(case.answer()),
                    ),
                    (
                        1,
                        "swapped",
                        Some(swapped.id()),
                        swapped.samples(),
                        Some(swapped.answer()),
                    ),
                    (2, "silence", None, silence.as_slice(), None),
                ] {
                    interrupted(stop)?;
                    let pcm = pcm_digest(samples, stop)?;
                    let observation_id = observations.len();
                    let identity = serde_json::json!({
                        "observation_id": observation_id,
                        "arm": arm,
                        "case_id": case.id(),
                        "condition": condition,
                        "audio_case_id": audio_id,
                        "expected_answer": expected,
                        "audio_pcm_sha256": pcm,
                        "samples": samples.len(),
                    });
                    let mut started = identity.clone();
                    started["record"] = "inference_started".into();
                    journal.append(&started)?;

                    let committed = infer(arm, samples, journal.stream(observation_id))?;
                    let (text, text_end) = committed.into_parts();

                    let mut raw = identity.clone();
                    raw["record"] = "observation".into();
                    raw["text"] = serde_json::json!(text);
                    raw["text_complete"] = true.into();
                    raw["text_bytes"] = serde_json::json!(text.len());
                    raw["end"] = end_value(&text_end);
                    journal.append(&raw)?;

                    interrupted(stop)?;
                    total_text_bytes = total_text_bytes
                        .checked_add(text.len())
                        .ok_or("development text byte overflow")?;
                    if text.len() > MAX_TEXT_BYTES_PER_OBS
                        || total_text_bytes > MAX_TOTAL_TEXT_BYTES
                    {
                        return Err("development output text exceeds limit".into());
                    }

                    let (normal_end, end_json) = match text_end {
                        TextEnd::Stop(token) if stop_tokens.contains(&token) => {
                            (true, serde_json::json!({"stop_token": token}))
                        }
                        TextEnd::Stop(_) => {
                            return Err("stop token is not in the frozen policy".into());
                        }
                        TextEnd::Limit => (false, serde_json::json!({"kind": "limit"})),
                        TextEnd::Cancelled => return Err("interrupted".into()),
                    };
                    let correct = score_text(&text, normal_end, expected);
                    if condition_index < 2 {
                        counts[arm_index][condition_index] += usize::from(correct == Some(true));
                    } else {
                        counts[arm_index][2] += usize::from(mentions_number(&text));
                    }
                    counts[arm_index][3 + condition_index] += usize::from(normal_end);
                    if condition_index == 0 {
                        originals[case_index][arm_index] = PairedOutcome {
                            correct: correct == Some(true),
                            normal_end,
                        };
                    }
                    let mut obs = identity;
                    obs["text"] = serde_json::json!(text);
                    obs["end"] = end_json;
                    obs["normal_end"] = serde_json::json!(normal_end);
                    obs["correct"] = serde_json::json!(correct);
                    observations.push(obs);
                }
            }
        }

        let pairs: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(case_index, case)| {
                let source = case.source();
                PairedCase {
                    case_id: case.id().into(),
                    original_id: source.recording_sha256.clone(),
                    family_id: source.family_sha256.clone(),
                    speaker_id: source.speaker_sha256.clone(),
                    session_id: source.session_sha256.clone(),
                    baseline: originals[case_index][0].clone(),
                    candidate: originals[case_index][1].clone(),
                }
            })
            .collect();
        let stats = paired_statistics(&pairs)?;
        interrupted(stop)?;
        post_verify()?;

        let (gate_evaluation, missing_evidence, failures) =
            build_gate_summary(&stats, counts, execution);
        let report = serde_json::json!({
            "version": PROTOCOL_VERSION,
            "status": "insufficient_evidence",
            "candidate_eligible": false,
            "execution": execution,
            "protocol_sha256": registered.protocol_sha256(),
            "candidate": registered.candidate(),
            "decode": registered.decode,
            "binding": binding,
            "baseline": control_metrics(counts[0], cases.len()),
            "candidate_metrics": control_metrics(counts[1], cases.len()),
            "paired_statistics": paired_metrics(&stats),
            "gate_evaluation": gate_evaluation,
            "missing_evidence": missing_evidence,
            "failures": failures,
            "regressions": {
                "chinese": "not_run",
                "english": "not_run",
                "other_omni": "not_run",
                "reading": "not_run",
                "dialogue": "not_run",
            },
            "output_speech_r2t2_cer": "not_run",
            "independent_human_references": "not_verified",
            "source_authorization": "not_verified",
            "raw_observations": {
                "file": "raw-observations.jsonl",
                "sha256": journal.sha256(),
                "status": "attempt_log_not_a_success_report",
            },
            "observations": observations,
        });
        let bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
        publish_private_file(report_dir, "report.json", ".candidate-dev-", &bytes, stop)?;
        Ok(report)
    })();

    match outcome {
        Ok(report) => {
            // Independently re-verify the persisted report and raw-observations.jsonl
            // before returning success.
            let _ = recheck_candidate_report(registered, report_dir, stop)?;
            Ok(report)
        }
        Err(error) => {
            let message = match journal.failure(&error) {
                Ok(()) => error,
                Err(audit) => format!("{error}; attempt journal persistence failed: {audit}"),
            };
            Err(message)
        }
    }
}

/// Execute a real native Rust `lfm3-omni` development comparison on a frozen
/// candidate registration, writing synced `raw-observations.jsonl` and
/// recomputing all controls and paired 95% Clopper–Pearson statistics.
///
/// Works with any `B: Backend` (CPU or Metal, no `AutodiffBackend` / training).
/// Never opens private holdout answers or activates any candidate.
pub fn evaluate_development_native<B: Backend>(
    options: &GateOptions<'_>,
    registration_dir: &Path,
    report_dir: &Path,
    device: &B::Device,
    stop: &AtomicBool,
) -> Result<serde_json::Value, String> {
    let registered = verify_candidate_registration(options, registration_dir, stop)?;
    let mut native = NativeArmModel::<B>::new(
        options.base_model_dir.to_path_buf(),
        options.candidate.clone(),
        options.precision,
        device.clone(),
        registered.generation_options(),
    );
    run_development_core(
        &registered,
        report_dir,
        "local_rust_lfm3_omni",
        stop,
        |arm, samples, stream| native.infer_audio(arm, samples, stop, stream),
        || {
            let after = verify_candidate_registration(options, registration_dir, stop)?;
            if after.protocol_sha256() != registered.protocol_sha256()
                || after.candidate_sha256() != registered.candidate_sha256()
            {
                return Err("registered protocol or candidate changed during execution".into());
            }
            Ok(())
        },
    )
}

/// Execute an injected/mock development comparison for deterministic CPU/mock
/// boundary tests. Always records `execution = "injected_unverified"`,
/// `status = "insufficient_evidence"`, `candidate_eligible = false`, and can
/// never produce a holdout qualification.
pub fn evaluate_development_with(
    options: &GateOptions<'_>,
    registration_dir: &Path,
    report_dir: &Path,
    stop: &AtomicBool,
    mut infer: impl FnMut(
        &str,
        &str,
        &[f32],
        &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<TextEnd, String>,
) -> Result<serde_json::Value, String> {
    let registered = verify_candidate_registration(options, registration_dir, stop)?;
    let instruction = registered.decode.instruction.clone();
    run_development_core(
        &registered,
        report_dir,
        "injected_unverified",
        stop,
        |arm, samples, mut stream| {
            let end = infer(arm, &instruction, samples, &mut |fragment| {
                stream.push(fragment)
            })?;
            stream.finish(end)
        },
        || Ok(()),
    )
}

/// Independently verify a persisted development `report.json` and its
/// `raw-observations.jsonl` audit log against a verified registration.
pub fn recheck_candidate_report(
    registered: &RegisteredCandidate,
    report_dir: &Path,
    stop: &AtomicBool,
) -> Result<serde_json::Value, String> {
    interrupted(stop)?;
    let dir = AnchoredDir::open_selected(report_dir)?;
    let report_bytes = anchored_single_link_child(
        dir.as_file(),
        OsStr::new("report.json"),
        MAX_REPORT_BYTES as u64,
        None,
        stop,
    )?;
    let report = strict_json(&report_bytes, MAX_REPORT_NODES, stop)?;
    let journal_bytes = anchored_single_link_child(
        dir.as_file(),
        OsStr::new("raw-observations.jsonl"),
        MAX_JOURNAL_READ_BYTES,
        None,
        stop,
    )?;
    let actual_journal_sha256 = format!("{:x}", Sha256::digest(&journal_bytes));
    if report["version"].as_u64() != Some(u64::from(PROTOCOL_VERSION)) {
        return Err("unsupported candidate report version".into());
    }
    if report["protocol_sha256"].as_str() != Some(registered.protocol_sha256()) {
        return Err("report protocol_sha256 differs from registration".into());
    }
    if report["candidate"]["candidate_sha256"].as_str() != Some(registered.candidate_sha256()) {
        return Err("report candidate_sha256 differs from registration".into());
    }
    let execution = report["execution"]
        .as_str()
        .ok_or("missing report execution field")?;
    if !matches!(execution, "local_rust_lfm3_omni" | "injected_unverified") {
        return Err(format!("unsupported report execution: {execution}"));
    }
    if report["raw_observations"]["file"].as_str() != Some("raw-observations.jsonl")
        || report["raw_observations"]["sha256"].as_str() != Some(actual_journal_sha256.as_str())
    {
        return Err("raw-observations.jsonl SHA-256 mismatch".into());
    }

    // Verify journal structure: header, per-observation stream_end hashes, and observation records.
    let journal_text = std::str::from_utf8(&journal_bytes)
        .map_err(|_| "raw-observations.jsonl is not valid UTF-8")?;
    let mut journal_lines = journal_text.lines();
    let header_line = journal_lines
        .next()
        .ok_or("raw-observations.jsonl is empty")?;
    let header = strict_json(header_line.as_bytes(), 10_000, stop)?;
    if header["record"].as_str() != Some("incomplete_attempt")
        || header["binding"]["protocol_sha256"].as_str() != Some(registered.protocol_sha256())
        || header["binding"]["candidate_sha256"].as_str() != Some(registered.candidate_sha256())
    {
        return Err("raw-observations.jsonl header binding mismatch".into());
    }
    let mut journal_observations = Vec::new();
    let mut stream_end_hashes: HashMap<usize, String> = HashMap::new();
    for line in journal_lines {
        interrupted(stop)?;
        let row = strict_json(line.as_bytes(), 10_000, stop)?;
        match row["record"].as_str() {
            Some("stream_end") => {
                let id = row["observation_id"]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or("invalid stream_end observation_id")?;
                let sha = row["text_sha256"]
                    .as_str()
                    .ok_or("missing stream_end text_sha256")?;
                if stream_end_hashes.insert(id, sha.to_owned()).is_some() {
                    return Err("duplicate stream_end record in journal".into());
                }
            }
            Some("observation") => journal_observations.push(row),
            Some("failure") => {
                return Err("raw-observations.jsonl contains a failure record".into());
            }
            Some("inference_started" | "stream_fragment") => {}
            _ => return Err("unexpected record type in raw-observations.jsonl".into()),
        }
    }

    let cases = registered.data().dev();
    let mapping = validate_swap_map(registered)?;
    let by_id: HashMap<_, _> = cases.iter().map(|c| (c.id(), c)).collect();
    let stop_tokens = registered.stop_tokens();

    let mut silence_pcm = HashMap::new();
    for case in cases {
        let len = case.samples().len();
        if let std::collections::hash_map::Entry::Vacant(entry) = silence_pcm.entry(len) {
            let zeros = vec![0.0_f32; len];
            entry.insert(pcm_digest(&zeros, stop)?);
        }
    }

    let observations = report["observations"]
        .as_array()
        .ok_or("missing observations array in report")?;
    let expected_len = cases
        .len()
        .checked_mul(6)
        .ok_or("observation count overflow")?;
    if observations.len() != expected_len || journal_observations.len() != expected_len {
        return Err("observation count differs from registered development cases".into());
    }

    let mut counts = [[0_usize; 6]; 2];
    let mut originals = vec![
        [
            PairedOutcome {
                correct: false,
                normal_end: false,
            },
            PairedOutcome {
                correct: false,
                normal_end: false,
            },
        ];
        cases.len()
    ];
    let mut index = 0_usize;
    for (arm_index, arm) in ["baseline", "candidate"].into_iter().enumerate() {
        for (case_index, case) in cases.iter().enumerate() {
            let swapped_id = mapping.get(case.id()).ok_or("missing frozen swap")?;
            let swapped = by_id
                .get(swapped_id.as_str())
                .ok_or("missing frozen swap case")?;
            let silence_hash = silence_pcm
                .get(&case.samples().len())
                .ok_or("missing silence digest")?;
            for (
                condition_index,
                condition,
                expected_audio_id,
                expected_pcm,
                expected_samples,
                expected_answer,
            ) in [
                (
                    0,
                    "original",
                    Some(case.id()),
                    case.pcm_sha256(),
                    case.samples().len(),
                    Some(case.answer()),
                ),
                (
                    1,
                    "swapped",
                    Some(swapped.id()),
                    swapped.pcm_sha256(),
                    swapped.samples().len(),
                    Some(swapped.answer()),
                ),
                (
                    2,
                    "silence",
                    None,
                    silence_hash.as_str(),
                    case.samples().len(),
                    None,
                ),
            ] {
                interrupted(stop)?;
                let obs = &observations[index];
                let j_obs = &journal_observations[index];
                if obs["observation_id"].as_u64() != Some(index as u64)
                    || obs["arm"].as_str() != Some(arm)
                    || obs["case_id"].as_str() != Some(case.id())
                    || obs["condition"].as_str() != Some(condition)
                    || obs["audio_case_id"].as_str() != expected_audio_id
                    || obs["audio_pcm_sha256"].as_str() != Some(expected_pcm)
                    || obs["samples"].as_u64() != Some(expected_samples as u64)
                    || obs["expected_answer"].as_u64() != expected_answer.map(u64::from)
                {
                    return Err(format!("observation {index} input identity mismatch"));
                }
                let text = obs["text"]
                    .as_str()
                    .ok_or_else(|| format!("observation {index} missing text"))?;
                if text.len() > MAX_TEXT_BYTES_PER_OBS {
                    return Err(format!("observation {index} text exceeds limit"));
                }
                if j_obs["observation_id"] != obs["observation_id"]
                    || j_obs["arm"] != obs["arm"]
                    || j_obs["case_id"] != obs["case_id"]
                    || j_obs["condition"] != obs["condition"]
                    || j_obs["audio_pcm_sha256"] != obs["audio_pcm_sha256"]
                    || j_obs["text"] != obs["text"]
                    || j_obs["end"] != obs["end"]
                {
                    return Err(format!(
                        "observation {index} differs between report.json and raw-observations.jsonl"
                    ));
                }
                let expected_text_sha = format!("{:x}", Sha256::digest(text.as_bytes()));
                if stream_end_hashes.get(&index).map(String::as_str)
                    != Some(expected_text_sha.as_str())
                {
                    return Err(format!(
                        "observation {index} stream_end text digest mismatch in journal"
                    ));
                }

                let normal_end = if let Some(tok) = obs["end"]["stop_token"].as_u64() {
                    let tok = u32::try_from(tok).map_err(|_| "invalid stop_token")?;
                    if !stop_tokens.contains(&tok) {
                        return Err(format!(
                            "observation {index} stop token not in frozen policy"
                        ));
                    }
                    true
                } else if obs["end"]["kind"].as_str() == Some("limit") {
                    false
                } else {
                    return Err(format!("observation {index} invalid end marker"));
                };
                let correct = score_text(text, normal_end, expected_answer);
                if obs["normal_end"].as_bool() != Some(normal_end)
                    || obs["correct"] != serde_json::json!(correct)
                {
                    return Err(format!("observation {index} recomputed score mismatch"));
                }
                if condition_index < 2 {
                    counts[arm_index][condition_index] += usize::from(correct == Some(true));
                } else {
                    counts[arm_index][2] += usize::from(mentions_number(text));
                }
                counts[arm_index][3 + condition_index] += usize::from(normal_end);
                if condition_index == 0 {
                    originals[case_index][arm_index] = PairedOutcome {
                        correct: correct == Some(true),
                        normal_end,
                    };
                }
                index += 1;
            }
        }
    }

    let pairs: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(case_index, case)| {
            let source = case.source();
            PairedCase {
                case_id: case.id().into(),
                original_id: source.recording_sha256.clone(),
                family_id: source.family_sha256.clone(),
                speaker_id: source.speaker_sha256.clone(),
                session_id: source.session_sha256.clone(),
                baseline: originals[case_index][0].clone(),
                candidate: originals[case_index][1].clone(),
            }
        })
        .collect();
    let stats = paired_statistics(&pairs)?;
    let expected_baseline = control_metrics(counts[0], cases.len());
    let expected_candidate = control_metrics(counts[1], cases.len());
    let expected_paired = paired_metrics(&stats);
    let (expected_gate, expected_missing, expected_failures) =
        build_gate_summary(&stats, counts, execution);

    if report["baseline"] != expected_baseline
        || report["candidate_metrics"] != expected_candidate
        || report["paired_statistics"] != expected_paired
        || report["gate_evaluation"] != expected_gate
    {
        return Err("recomputed aggregate metrics differ from report.json".into());
    }
    if report["status"].as_str() != Some("insufficient_evidence")
        || report["candidate_eligible"].as_bool() != Some(false)
    {
        return Err("report forged candidate eligibility despite missing evidence".into());
    }

    Ok(serde_json::json!({
        "recheck": "verified",
        "status": "insufficient_evidence",
        "candidate_eligible": false,
        "execution": execution,
        "protocol_sha256": registered.protocol_sha256(),
        "candidate_sha256": registered.candidate_sha256(),
        "raw_observations_sha256": actual_journal_sha256,
        "gate_evaluation": expected_gate,
        "missing_evidence": expected_missing,
        "failures": expected_failures,
    }))
}

/// Run the frozen Chinese text regression for any `CandidateArtifact` using
/// native `lfm3-omni` (no `AutodiffBackend` / Burn training required).
pub fn evaluate_chinese_regression_native<B: Backend>(
    options: &GateOptions<'_>,
    registration_dir: &Path,
    report_dir: &Path,
    device: &B::Device,
    stop: &AtomicBool,
) -> Result<serde_json::Value, String> {
    let registered = verify_candidate_registration(options, registration_dir, stop)?;
    let chinese_entry = registered
        .regression_inputs
        .iter()
        .find(|entry| entry.name == "chinese")
        .ok_or("missing frozen chinese regression manifest in protocol")?;
    let data_dir = AnchoredDir::open_selected(options.data_root)?;
    let reg_dir = data_dir.open_dir(OsStr::new("regression-inputs"))?;
    let manifest_bytes = anchored_single_link_child(
        reg_dir.as_file(),
        OsStr::new(&chinese_entry.manifest_file),
        256 * 1024,
        None,
        stop,
    )?;
    if format!("{:x}", Sha256::digest(&manifest_bytes)) != chinese_entry.sha256 {
        return Err("chinese regression manifest changed after preregistration".into());
    }
    let manifest = ChineseManifest::from_bytes(&manifest_bytes)?;
    let stops = registered.stop_tokens().to_vec();
    let gen_options = registered.generation_options();

    reserve_report_directory(report_dir)?;
    let mut native = NativeArmModel::<B>::new(
        options.base_model_dir.to_path_buf(),
        options.candidate.clone(),
        options.precision,
        device.clone(),
        registered.generation_options(),
    );
    let report = number_regression::compare_real(&manifest, &stops, stop, |arm, _id, prompt| {
        interrupted(stop)?;
        let arm_name = match arm {
            Arm::Baseline => "baseline",
            Arm::Candidate => "candidate",
        };
        let model = native.ensure_arm(arm_name)?;
        let messages = [serde_json::json!({
            "role": "user",
            "content": [{"type": "text", "text": prompt}]
        })];
        let prepared = model
            .prepare_prompt(&messages, None, &[])
            .map_err(|e| e.to_string())?;
        let mut cache = model.new_text_cache();
        let result = generate_greedy(
            &model.text,
            prepared.embeddings,
            &mut cache,
            &gen_options,
            stop,
            |_| true,
        )
        .map_err(|e| e.to_string())?;
        let text = model
            .tokenizer
            .decode(&result.tokens, true)
            .map_err(|e| e.to_string())?;
        let end = match result.reason {
            EndReason::Stop(id) => TextEnd::Stop(id),
            EndReason::Limit => TextEnd::Limit,
            EndReason::Cancelled => TextEnd::Cancelled,
        };
        Ok(DecodedText { text, end })
    })?;
    let after = verify_candidate_registration(options, registration_dir, stop)?;
    if after.protocol_sha256() != registered.protocol_sha256()
        || after.candidate_sha256() != registered.candidate_sha256()
    {
        return Err("registered protocol or candidate changed during Chinese regression".into());
    }
    let bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    number_regression::recheck(&manifest, &stops, &bytes)?;
    publish_private_file(
        report_dir,
        "chinese-regression-report.json",
        ".candidate-zh-",
        &bytes,
        stop,
    )?;
    Ok(report)
}

#[cfg(all(test, unix))]
mod native_holdout_wiring_tests {
    use super::*;
    use crate::number_blind_holdout::{
        BlindCase, BlindManifest, seal_for_custodian_with_media_metadata,
        synthetic_verified_development,
    };
    use crate::number_formal_holdout::{
        HoldoutError, HoldoutPaths, QualifiedSession, run_holdout_once,
    };

    struct TestStreamingNative {
        seen_arms: Vec<String>,
    }

    impl HoldoutInference for TestStreamingNative {
        fn infer(
            &mut self,
            arm: &str,
            _samples: &[f32],
            stop: &AtomicBool,
            mut stream: ObservationStream<'_>,
        ) -> Result<CommittedText, String> {
            interrupted(stop)?;
            if self.seen_arms.last().map(String::as_str) != Some(arm) {
                self.seen_arms.push(arm.to_owned());
            }
            if arm == "baseline" {
                stream.push("零")?;
            } else {
                stream.push("十三")?;
            }
            stream.finish(TextEnd::Stop(7))
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn native_holdout_seam_runs_arm_by_arm_streams_journal_and_consumes_ledger_once() {
        let root = tempfile::tempdir_in(fs::canonicalize(std::env::temp_dir()).unwrap()).unwrap();
        let media = root.path().join("media");
        fs::create_dir(&media).unwrap();
        let mut cases = Vec::new();
        for (idx, (num, amp)) in [(12_u8, 1000_i16), (3, -1200)].into_iter().enumerate() {
            let mut cursor = std::io::Cursor::new(Vec::new());
            let mut writer = hound::WavWriter::new(
                &mut cursor,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 16_000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .unwrap();
            for _ in 0..1600 {
                writer.write_sample(amp).unwrap();
            }
            writer.finalize().unwrap();
            let bytes = cursor.into_inner();
            let name = format!("case-{idx}.wav");
            fs::write(media.join(&name), &bytes).unwrap();
            let id = format!("{:x}", idx + 1).repeat(64);
            cases.push(BlindCase {
                case_id: format!("case-{idx}"),
                spoken_number: num,
                answer: u16::from(num) + 1,
                audio_file: name,
                audio_sha256: format!("{:x}", Sha256::digest(&bytes)),
                recording_sha256: id.clone(),
                family_sha256: id.clone(),
                speaker_sha256: id.clone(),
                session_sha256: id,
                private_source: serde_json::Map::new(),
            });
        }
        let seal =
            seal_for_custodian_with_media_metadata(&BlindManifest { cases }, &media).unwrap();
        let private = root.path().join("private");
        seal.persist_private(&private).unwrap();
        for idx in 0..2 {
            let name = format!("case-{idx}.wav");
            fs::copy(media.join(&name), private.join(&name)).unwrap();
        }
        let ledger = root.path().join("ledger");
        let report = root.path().join("report");
        let paths = HoldoutPaths {
            ledger: &ledger,
            private: &private,
            report: &report,
        };
        let verified = synthetic_verified_development(seal.public());
        let session = QualifiedSession::from_verified_native(
            seal.public().clone(),
            verified,
            &paths,
            vec![7],
            Box::new(TestStreamingNative {
                seen_arms: Vec::new(),
            }),
        )
        .unwrap();
        let mut opt = Some(session);
        let stop = AtomicBool::new(false);
        run_holdout_once(&mut opt, &paths, &stop).unwrap();
        assert!(opt.is_none());
        let report_val: serde_json::Value =
            serde_json::from_slice(&fs::read(report.join("report.json")).unwrap()).unwrap();
        assert_eq!(report_val["execution"], "local_rust_lfm3_omni");
        assert_eq!(report_val["baseline"]["original_correct"], 0);
        assert_eq!(report_val["candidate"]["original_correct"], 1);
        assert_eq!(report_val["status"], "insufficient_evidence");
        assert_eq!(report_val["candidate_eligible"], false);

        // Second attempt against the same ledger must fail closed as already consumed.
        let retry_report = root.path().join("retry-report");
        let retry_paths = HoldoutPaths {
            ledger: &ledger,
            private: &private,
            report: &retry_report,
        };
        let retry_session = QualifiedSession::from_verified_native(
            seal.public().clone(),
            synthetic_verified_development(seal.public()),
            &retry_paths,
            vec![7],
            Box::new(TestStreamingNative {
                seen_arms: Vec::new(),
            }),
        )
        .unwrap();
        let err = run_holdout_once(&mut Some(retry_session), &retry_paths, &stop).unwrap_err();
        assert!(
            matches!(err, HoldoutError::ConsumedOrUncertain(ref m) if m.contains("already consumed")),
            "{err:?}"
        );
        assert!(!retry_report.exists());
    }
}
