//! Unified `P1aContinuous` inference, clause-audio, seed, and front-model policy specification
//! shared across offline `eval-p1a` and live `serve-p1a`.
//!
//! Single source of truth for CLI flag definitions (`#[command(flatten)]` under the `native`
//! feature), authoritative defaults aligned with `clause_audio.rs` and `p1a_gate.rs`, and
//! boundary validation.

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use burn::tensor::Device;
use omni_lfm3::Precision;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    clause_audio::{
        ClauseAudioConfig, DEFAULT_CLAUSE_MAX_CHARS, DEFAULT_FIRST_CLAUSE_MAX_CHARS,
        MAX_CLAUSE_MAX_CHARS, MIN_CLAUSE_MAX_CHARS, MIN_FIRST_CLAUSE_MAX_CHARS, SpeakMode,
    },
    error::{DuplexError, Result},
    execution_harness::ExecutionHarness,
    model_escalation::{
        DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS, DEFAULT_ESCALATION_MAX_CHARS,
        DEFAULT_ESCALATION_MODEL, DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS, ModelEscalationConfig,
    },
    p1a_gate::{
        DEFAULT_LIVE_BC_COOLDOWN_CHUNKS, DEFAULT_OFFLINE_BC_COOLDOWN_CHUNKS, MAX_BC_COOLDOWN_CHUNKS,
    },
    runtime::FrontModelPolicy,
    tool_router::{
        DEFAULT_DECISION_BASE_URL, DEFAULT_DECISION_MODEL, ToolRouterConfig, ToolRoutingMode,
    },
};

/// Canonical cross-language contract identifier for `P1aRunSpec`.
pub const P1A_RUN_SPEC_CONTRACT_FORMAT: &str = "p1a-run-spec-v1";
/// Canonical schema version for `p1a-run-spec-v1`.
pub const P1A_RUN_SPEC_CONTRACT_VERSION: u32 = 1;
/// Minimum allowed `escalation_first_clause_timeout_ms`.
pub const MIN_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS: u64 = 100;
/// Minimum allowed `escalation_max_chars`.
pub const MIN_ESCALATION_MAX_CHARS: usize = 32;

/// Official LFM3-Omni DepthDecoder sampling temperature default.
pub const DEFAULT_P1A_AUDIO_TEMPERATURE: f32 = 0.4;
/// Minimum valid DepthDecoder sampling temperature (inclusive; `0.0` = greedy).
pub const MIN_P1A_AUDIO_TEMPERATURE: f32 = 0.0;
/// Maximum valid DepthDecoder sampling temperature (inclusive).
pub const MAX_P1A_AUDIO_TEMPERATURE: f32 = 2.0;

/// Official LFM3-Omni DepthDecoder repetition penalty default.
pub const DEFAULT_P1A_AUDIO_REP_PENALTY: f32 = 1.2;
/// Official LFM3-Omni DepthDecoder repetition window in frames.
pub const DEFAULT_P1A_AUDIO_REP_WINDOW: usize = 64;
/// Minimum valid DepthDecoder repetition window in frames.
pub const MIN_P1A_AUDIO_REP_WINDOW: usize = 1;
/// Maximum valid DepthDecoder repetition window in frames.
pub const MAX_P1A_AUDIO_REP_WINDOW: usize = 4096;

/// Default text decoding repetition penalty applied over the recent text window.
pub const DEFAULT_P1A_TEXT_REP_PENALTY: f32 = 1.1;
/// Minimum valid repetition penalty (`1.0` = disabled).
pub const MIN_P1A_REP_PENALTY: f32 = 1.0;
/// Maximum valid repetition penalty.
pub const MAX_P1A_REP_PENALTY: f32 = 10.0;

/// Deterministic base seed matching Python Stage-2b (`20261225`).
pub const DEFAULT_P1A_SEED: u64 = 20_261_225;
/// Default maximum allowed loop passes when `--allow-experimental-loop` is enabled.
pub const DEFAULT_P1A_MAX_LOOP_PASSES: usize = 2;

/// Compute backend selection shared by `lfm3-duplex` subcommands and runtime config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum P1aBackend {
    #[default]
    Auto,
    Metal,
    Cpu,
}

impl P1aBackend {
    /// Returns the resolved runtime backend label (`"metal"`, `"cpu"`, or `"none"`).
    pub fn resolved_label(self) -> &'static str {
        match self {
            Self::Auto => {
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
            Self::Metal => "metal",
            Self::Cpu => "cpu",
        }
    }

    /// Resolves the Burn compute [`Device`] for the compiled feature set.
    pub fn resolve_device(self) -> Result<Device> {
        match self {
            Self::Auto => {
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
                    Err(DuplexError::Protocol(
                        "no compute backend compiled (enable `metal` or `cpu` feature)".into(),
                    ))
                }
            }
            Self::Metal => {
                #[cfg(feature = "metal")]
                {
                    Ok(omni_r2t2::metal_device())
                }
                #[cfg(not(feature = "metal"))]
                {
                    Err(DuplexError::Protocol(
                        "Metal backend not compiled (build with `--features native,metal`)".into(),
                    ))
                }
            }
            Self::Cpu => {
                #[cfg(feature = "cpu")]
                {
                    Ok(Device::flex())
                }
                #[cfg(not(feature = "cpu"))]
                {
                    Err(DuplexError::Protocol(
                        "CPU backend not compiled (build with `--no-default-features --features native,cpu`)"
                            .into(),
                    ))
                }
            }
        }
    }
}

/// Floating-point precision selection shared by `lfm3-duplex` subcommands and runtime config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "native", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum P1aPrecision {
    #[default]
    F16,
    F32,
}

impl P1aPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    pub fn to_omni_precision(self) -> Precision {
        match self {
            Self::F16 => Precision::F16,
            Self::F32 => Precision::F32,
        }
    }
}

impl From<P1aPrecision> for Precision {
    fn from(value: P1aPrecision) -> Self {
        value.to_omni_precision()
    }
}

impl From<Precision> for P1aPrecision {
    fn from(value: Precision) -> Self {
        match value {
            Precision::F16 => Self::F16,
            Precision::F32 => Self::F32,
        }
    }
}

fn default_audio_temperature() -> f32 {
    DEFAULT_P1A_AUDIO_TEMPERATURE
}

fn default_audio_rep_penalty() -> f32 {
    DEFAULT_P1A_AUDIO_REP_PENALTY
}

fn default_audio_rep_window() -> usize {
    DEFAULT_P1A_AUDIO_REP_WINDOW
}

fn default_text_rep_penalty() -> f32 {
    DEFAULT_P1A_TEXT_REP_PENALTY
}

fn default_first_clause_max_chars() -> usize {
    DEFAULT_FIRST_CLAUSE_MAX_CHARS
}

fn default_clause_max_chars() -> usize {
    DEFAULT_CLAUSE_MAX_CHARS
}

fn default_seed() -> u64 {
    DEFAULT_P1A_SEED
}

fn default_max_loop_passes() -> usize {
    DEFAULT_P1A_MAX_LOOP_PASSES
}

fn default_decision_base_url() -> String {
    DEFAULT_DECISION_BASE_URL.to_string()
}

fn default_decision_model() -> String {
    DEFAULT_DECISION_MODEL.to_string()
}

fn default_escalation_model() -> String {
    DEFAULT_ESCALATION_MODEL.to_string()
}

fn default_escalation_first_clause_timeout_ms() -> u64 {
    DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS
}

fn default_escalation_total_timeout_ms() -> u64 {
    DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS
}

fn default_escalation_max_chars() -> usize {
    DEFAULT_ESCALATION_MAX_CHARS
}

/// Unified `P1aContinuous` inference, clause segmentation, and front-model policy specification.
///
/// Flattened directly into both `eval-p1a` and `serve-p1a` CLI definitions under `feature = "native"`
/// and nested directly inside `P1aServerConfig`, worker ready metadata, and `P1aServerMetadata`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "native", derive(clap::Args))]
pub struct P1aRunSpec {
    /// Compute backend (`auto`, `metal`, or `cpu`).
    #[cfg_attr(
        feature = "native",
        arg(long, value_enum, default_value_t = P1aBackend::Auto)
    )]
    #[serde(default)]
    pub backend: P1aBackend,

    /// Floating-point precision (`f16` or `f32`).
    #[cfg_attr(
        feature = "native",
        arg(long, value_enum, default_value_t = P1aPrecision::F16)
    )]
    #[serde(default)]
    pub precision: P1aPrecision,

    /// DepthDecoder sampling temperature (official LFM3-Omni default: 0.4).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_P1A_AUDIO_TEMPERATURE)
    )]
    #[serde(default = "default_audio_temperature")]
    pub audio_temperature: f32,

    /// DepthDecoder repetition penalty (official LFM3-Omni default: 1.2).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_P1A_AUDIO_REP_PENALTY)
    )]
    #[serde(default = "default_audio_rep_penalty")]
    pub audio_rep_penalty: f32,

    /// DepthDecoder repetition window in frames (official LFM3-Omni default: 64).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_P1A_AUDIO_REP_WINDOW)
    )]
    #[serde(default = "default_audio_rep_window")]
    pub audio_rep_window: usize,

    /// Text decoding repetition penalty applied over the recent text window (default: 1.1).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_P1A_TEXT_REP_PENALTY)
    )]
    #[serde(default = "default_text_rep_penalty")]
    pub text_rep_penalty: f32,

    /// Speaking generation strategy (`interleaved` legacy 6:12 or `clause-audio` M3).
    #[cfg_attr(
        feature = "native",
        arg(long, value_enum, default_value_t = SpeakMode::Interleaved)
    )]
    #[serde(default)]
    pub speak_mode: SpeakMode,

    /// Soft max visible chars for the first clause in `clause-audio` mode (default: 12).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_FIRST_CLAUSE_MAX_CHARS)
    )]
    #[serde(default = "default_first_clause_max_chars")]
    pub first_clause_max_chars: usize,

    /// Soft max visible chars for subsequent clauses in `clause-audio` mode (default: 28).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_CLAUSE_MAX_CHARS)
    )]
    #[serde(default = "default_clause_max_chars")]
    pub clause_max_chars: usize,

    /// Deterministic base seed matching Python Stage-2b (`20261225`).
    #[cfg_attr(feature = "native", arg(long, default_value_t = DEFAULT_P1A_SEED))]
    #[serde(default = "default_seed")]
    pub seed: u64,

    /// Opt in to the experimental LoopAdapter front-model policy (ADR-0017 A/B arm).
    #[cfg_attr(feature = "native", arg(long))]
    #[serde(default)]
    pub allow_experimental_loop: bool,

    /// Maximum allowed loop passes when `--allow-experimental-loop` is set (must be >= 2).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_P1A_MAX_LOOP_PASSES)
    )]
    #[serde(default = "default_max_loop_passes")]
    pub max_loop_passes: usize,

    /// Magpie System One decision endpoint base URL for `Tool router` (`POST /v1/systemone`).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value = DEFAULT_DECISION_BASE_URL)
    )]
    #[serde(default = "default_decision_base_url")]
    pub decision_base_url: String,

    /// Decision model ID for `Tool router` (`off` or empty disables; default: `devnas/spark-nv35/nemotron-3.5-decision-8b`).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value = DEFAULT_DECISION_MODEL)
    )]
    #[serde(default = "default_decision_model")]
    pub decision_model: String,

    /// Tool routing mode (`unified-pre-speak`, `post-arbitrate`, or `two-stage`).
    #[cfg_attr(
        feature = "native",
        arg(long, value_enum, default_value_t = ToolRoutingMode::default())
    )]
    #[serde(default)]
    pub tool_routing_mode: ToolRoutingMode,

    /// Optional OpenAI-compatible SSE base URL for foreground `Model escalation`
    /// (defaults to `--backend-base-url`, i.e. `http://127.0.0.1:3425/v1`).
    #[cfg_attr(feature = "native", arg(long))]
    #[serde(default)]
    pub escalation_base_url: Option<String>,

    /// Foreground `Model escalation` model ID (`off` or empty disables; default `auto/deepseek-flash`).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value = DEFAULT_ESCALATION_MODEL)
    )]
    #[serde(default = "default_escalation_model")]
    pub escalation_model: String,

    /// Maximum wait (ms) for the first spoken clause from `Model escalation` before fail-open to local 2B (default: 6000).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS)
    )]
    #[serde(default = "default_escalation_first_clause_timeout_ms")]
    pub escalation_first_clause_timeout_ms: u64,

    /// End-to-end streaming timeout (ms) for foreground `Model escalation` (default: 30000).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS)
    )]
    #[serde(default = "default_escalation_total_timeout_ms")]
    pub escalation_total_timeout_ms: u64,

    /// Hard spoken character limit for foreground `Model escalation` (default: 450).
    #[cfg_attr(
        feature = "native",
        arg(long, default_value_t = DEFAULT_ESCALATION_MAX_CHARS)
    )]
    #[serde(default = "default_escalation_max_chars")]
    pub escalation_max_chars: usize,

    /// Disable the 250 ms pre-cached thinking filler clip during foreground `Model escalation`.
    #[cfg_attr(feature = "native", arg(long))]
    #[serde(default)]
    pub no_escalation_filler: bool,

    /// Optional override for backchannel cooldown in 160 ms chunks (`None` keeps gate default
    /// `12` chunks = `1.92 s` in offline `eval-p1a`, and uses `25` chunks = `4.0 s` in live
    /// `serve-p1a`).
    #[cfg_attr(feature = "native", arg(long))]
    #[serde(default)]
    pub bc_cooldown_chunks: Option<usize>,

    /// Optional external Execution Harness JSON policy file path (`None` uses the built-in
    /// zero-drift baseline).
    #[cfg_attr(feature = "native", arg(long))]
    #[serde(default)]
    pub harness_profile: Option<PathBuf>,
}

impl Default for P1aRunSpec {
    fn default() -> Self {
        Self {
            backend: P1aBackend::Auto,
            precision: P1aPrecision::F16,
            audio_temperature: DEFAULT_P1A_AUDIO_TEMPERATURE,
            audio_rep_penalty: DEFAULT_P1A_AUDIO_REP_PENALTY,
            audio_rep_window: DEFAULT_P1A_AUDIO_REP_WINDOW,
            text_rep_penalty: DEFAULT_P1A_TEXT_REP_PENALTY,
            speak_mode: SpeakMode::Interleaved,
            first_clause_max_chars: DEFAULT_FIRST_CLAUSE_MAX_CHARS,
            clause_max_chars: DEFAULT_CLAUSE_MAX_CHARS,
            seed: DEFAULT_P1A_SEED,
            allow_experimental_loop: false,
            max_loop_passes: DEFAULT_P1A_MAX_LOOP_PASSES,
            decision_base_url: default_decision_base_url(),
            decision_model: default_decision_model(),
            tool_routing_mode: ToolRoutingMode::default(),
            escalation_base_url: None,
            escalation_model: default_escalation_model(),
            escalation_first_clause_timeout_ms: DEFAULT_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS,
            escalation_total_timeout_ms: DEFAULT_ESCALATION_TOTAL_TIMEOUT_MS,
            escalation_max_chars: DEFAULT_ESCALATION_MAX_CHARS,
            no_escalation_filler: false,
            bc_cooldown_chunks: None,
            harness_profile: None,
        }
    }
}

impl P1aRunSpec {
    /// Validates all numeric hyperparameters, clause limits, and front-model policy invariants.
    pub fn validate(&self) -> Result<()> {
        if !self.audio_temperature.is_finite()
            || !(MIN_P1A_AUDIO_TEMPERATURE..=MAX_P1A_AUDIO_TEMPERATURE)
                .contains(&self.audio_temperature)
        {
            return Err(DuplexError::Protocol(format!(
                "invalid audio_temperature {}: expected finite value in [{}, {}]",
                self.audio_temperature, MIN_P1A_AUDIO_TEMPERATURE, MAX_P1A_AUDIO_TEMPERATURE
            )));
        }
        if !self.audio_rep_penalty.is_finite()
            || !(MIN_P1A_REP_PENALTY..=MAX_P1A_REP_PENALTY).contains(&self.audio_rep_penalty)
        {
            return Err(DuplexError::Protocol(format!(
                "invalid audio_rep_penalty {}: expected finite value in [{}, {}]",
                self.audio_rep_penalty, MIN_P1A_REP_PENALTY, MAX_P1A_REP_PENALTY
            )));
        }
        if !(MIN_P1A_AUDIO_REP_WINDOW..=MAX_P1A_AUDIO_REP_WINDOW).contains(&self.audio_rep_window) {
            return Err(DuplexError::Protocol(format!(
                "invalid audio_rep_window {}: expected value in [{}, {}]",
                self.audio_rep_window, MIN_P1A_AUDIO_REP_WINDOW, MAX_P1A_AUDIO_REP_WINDOW
            )));
        }
        if !self.text_rep_penalty.is_finite()
            || !(MIN_P1A_REP_PENALTY..=MAX_P1A_REP_PENALTY).contains(&self.text_rep_penalty)
        {
            return Err(DuplexError::Protocol(format!(
                "invalid text_rep_penalty {}: expected finite value in [{}, {}]",
                self.text_rep_penalty, MIN_P1A_REP_PENALTY, MAX_P1A_REP_PENALTY
            )));
        }
        if !(MIN_FIRST_CLAUSE_MAX_CHARS..=MAX_CLAUSE_MAX_CHARS)
            .contains(&self.first_clause_max_chars)
        {
            return Err(DuplexError::Protocol(format!(
                "invalid first_clause_max_chars {}: expected value in [{}, {}]",
                self.first_clause_max_chars, MIN_FIRST_CLAUSE_MAX_CHARS, MAX_CLAUSE_MAX_CHARS
            )));
        }
        if !(MIN_CLAUSE_MAX_CHARS..=MAX_CLAUSE_MAX_CHARS).contains(&self.clause_max_chars) {
            return Err(DuplexError::Protocol(format!(
                "invalid clause_max_chars {}: expected value in [{}, {}]",
                self.clause_max_chars, MIN_CLAUSE_MAX_CHARS, MAX_CLAUSE_MAX_CHARS
            )));
        }
        if self.escalation_first_clause_timeout_ms < MIN_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS {
            return Err(DuplexError::Protocol(format!(
                "invalid escalation_first_clause_timeout_ms {}: expected >= {}",
                self.escalation_first_clause_timeout_ms, MIN_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS
            )));
        }
        if self.escalation_total_timeout_ms < self.escalation_first_clause_timeout_ms {
            return Err(DuplexError::Protocol(format!(
                "invalid escalation_total_timeout_ms {}: expected >= escalation_first_clause_timeout_ms ({})",
                self.escalation_total_timeout_ms, self.escalation_first_clause_timeout_ms
            )));
        }
        if self.escalation_max_chars < MIN_ESCALATION_MAX_CHARS {
            return Err(DuplexError::Protocol(format!(
                "invalid escalation_max_chars {}: expected >= {}",
                self.escalation_max_chars, MIN_ESCALATION_MAX_CHARS
            )));
        }
        if let Some(bc_cd) = self.bc_cooldown_chunks
            && bc_cd > MAX_BC_COOLDOWN_CHUNKS
        {
            return Err(DuplexError::Protocol(format!(
                "invalid bc_cooldown_chunks {bc_cd}: expected value in [0, {MAX_BC_COOLDOWN_CHUNKS}]"
            )));
        }
        if let Some(ref path) = self.harness_profile
            && path.to_string_lossy().trim().is_empty()
        {
            return Err(DuplexError::Protocol(
                "invalid harness_profile: path must not be empty".into(),
            ));
        }
        self.front_model_policy()?;
        Ok(())
    }

    /// Loads the configured external [`ExecutionHarness`] file if `harness_profile` is set,
    /// otherwise returns the process-wide zero-drift built-in baseline.
    pub fn load_execution_harness(&self) -> Result<Arc<ExecutionHarness>> {
        match self.harness_profile.as_deref() {
            Some(path) => ExecutionHarness::load_from_file(path)
                .map(Arc::new)
                .map_err(|e| DuplexError::Protocol(format!("load execution harness: {e}"))),
            None => Ok(ExecutionHarness::shared_default()),
        }
    }

    /// Resolves the effective backchannel cooldown (in 160 ms chunks), distinguishing offline
    /// `eval-p1a` (`gate_default`, e.g. `12` = 1.92 s for E03/E04 parity) from live `serve-p1a`
    /// (`DEFAULT_LIVE_BC_COOLDOWN_CHUNKS` = `25` = 4.0 s) while honoring explicit overrides.
    pub fn effective_bc_cooldown_chunks(&self, is_live_server: bool, gate_default: usize) -> usize {
        self.bc_cooldown_chunks.unwrap_or(if is_live_server {
            DEFAULT_LIVE_BC_COOLDOWN_CHUNKS
        } else {
            gate_default
        })
    }

    /// Resolves and validates the [`FrontModelPolicy`] from the loop flags.
    pub fn front_model_policy(&self) -> Result<FrontModelPolicy> {
        let policy = if self.allow_experimental_loop {
            FrontModelPolicy::ExperimentalLoop {
                max_passes: self.max_loop_passes,
            }
        } else {
            FrontModelPolicy::SinglePassOnly
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Builds a [`ClauseAudioConfig`] inheriting authoritative defaults from `clause_audio.rs`
    /// while applying the configured first-clause and subsequent-clause character budgets.
    pub fn clause_audio_config(&self) -> ClauseAudioConfig {
        ClauseAudioConfig {
            first_clause_max_chars: self.first_clause_max_chars.max(MIN_FIRST_CLAUSE_MAX_CHARS),
            clause_max_chars: self.clause_max_chars.max(MIN_CLAUSE_MAX_CHARS),
            ..ClauseAudioConfig::default()
        }
    }

    /// Returns the `omni_lfm3::Precision` corresponding to `self.precision`.
    pub fn precision_value(&self) -> Precision {
        self.precision.to_omni_precision()
    }

    /// Returns the resolved runtime backend label (`"metal"`, `"cpu"`, or `"none"`).
    pub fn resolved_backend_label(&self) -> &'static str {
        self.backend.resolved_label()
    }

    /// Resolves the Burn compute [`Device`] for `self.backend`.
    pub fn resolve_device(&self) -> Result<Device> {
        self.backend.resolve_device()
    }

    /// Builds a [`ToolRouterConfig`] from the decision endpoint, model, and routing mode flags.
    pub fn tool_router_config(&self) -> ToolRouterConfig {
        ToolRouterConfig {
            decision_base_url: self.decision_base_url.clone(),
            decision_model: self.decision_model.clone(),
            routing_mode: self.tool_routing_mode,
            ..ToolRouterConfig::default()
        }
    }

    /// Builds a [`ModelEscalationConfig`] resolving `--escalation-base-url` (falling back to
    /// `fallback_base_url`, i.e. `--backend-base-url`) and all escalation timeout/cap flags.
    pub fn model_escalation_config(
        &self,
        fallback_base_url: &str,
        api_key: Option<String>,
    ) -> ModelEscalationConfig {
        let base_url = self
            .escalation_base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_base_url)
            .to_string();
        ModelEscalationConfig {
            base_url,
            model: self.escalation_model.clone(),
            api_key,
            first_clause_timeout_ms: self.escalation_first_clause_timeout_ms,
            total_timeout_ms: self.escalation_total_timeout_ms,
            max_chars: self.escalation_max_chars,
            filler_enabled: !self.no_escalation_filler,
            ..ModelEscalationConfig::default()
        }
    }

    /// Returns the deterministic cross-language `p1a-run-spec-v1` contract JSON object.
    ///
    /// Serves as the single authoritative source of truth for Python RSI adapters and
    /// cross-language parity tests, exporting all active `P1aRunSpec` defaults, enum values,
    /// numeric validation bounds, backchannel cooldown policy defaults, and CLI flag names.
    pub fn canonical_contract_value() -> Result<Value> {
        let json = Self::canonical_contract_json_pretty()?;
        Ok(serde_json::from_str(&json)?)
    }

    /// Serializes the validated cross-language `p1a-run-spec-v1` contract to deterministic
    /// pretty-printed JSON.
    pub fn canonical_contract_json_pretty() -> Result<String> {
        let contract = P1aRunSpecContract::canonical();
        contract.defaults.validate()?;
        Ok(serde_json::to_string_pretty(&contract)?)
    }
}

#[derive(Clone, Debug, Serialize)]
struct FloatRange {
    min: f32,
    max: f32,
}

#[derive(Clone, Debug, Serialize)]
struct UsizeRange {
    min: usize,
    max: usize,
}

#[derive(Clone, Debug, Serialize)]
struct BcCooldownBounds {
    min: usize,
    max: usize,
    offline_default: usize,
    live_default: usize,
}

#[derive(Clone, Debug, Serialize)]
struct P1aRunSpecEnums {
    backend: [&'static str; 3],
    precision: [&'static str; 2],
    speak_mode: [&'static str; 2],
    tool_routing_mode: [&'static str; 3],
}

#[derive(Clone, Debug, Serialize)]
struct P1aRunSpecBounds {
    audio_temperature: FloatRange,
    audio_rep_penalty: FloatRange,
    audio_rep_window: UsizeRange,
    text_rep_penalty: FloatRange,
    first_clause_max_chars: UsizeRange,
    clause_max_chars: UsizeRange,
    max_loop_passes_when_enabled_min: usize,
    escalation_first_clause_timeout_ms_min: u64,
    escalation_max_chars_min: usize,
    bc_cooldown_chunks: BcCooldownBounds,
}

#[derive(Clone, Debug, Serialize)]
struct P1aRunSpecContract {
    format: &'static str,
    version: u32,
    defaults: P1aRunSpec,
    enums: P1aRunSpecEnums,
    bounds: P1aRunSpecBounds,
    cli_flags: BTreeMap<&'static str, &'static str>,
}

impl P1aRunSpecContract {
    fn canonical() -> Self {
        let cli_flags = BTreeMap::from([
            ("backend", "--backend"),
            ("precision", "--precision"),
            ("audio_temperature", "--audio-temperature"),
            ("audio_rep_penalty", "--audio-rep-penalty"),
            ("audio_rep_window", "--audio-rep-window"),
            ("text_rep_penalty", "--text-rep-penalty"),
            ("speak_mode", "--speak-mode"),
            ("first_clause_max_chars", "--first-clause-max-chars"),
            ("clause_max_chars", "--clause-max-chars"),
            ("seed", "--seed"),
            ("allow_experimental_loop", "--allow-experimental-loop"),
            ("max_loop_passes", "--max-loop-passes"),
            ("decision_base_url", "--decision-base-url"),
            ("decision_model", "--decision-model"),
            ("tool_routing_mode", "--tool-routing-mode"),
            ("escalation_base_url", "--escalation-base-url"),
            ("escalation_model", "--escalation-model"),
            (
                "escalation_first_clause_timeout_ms",
                "--escalation-first-clause-timeout-ms",
            ),
            (
                "escalation_total_timeout_ms",
                "--escalation-total-timeout-ms",
            ),
            ("escalation_max_chars", "--escalation-max-chars"),
            ("no_escalation_filler", "--no-escalation-filler"),
            ("bc_cooldown_chunks", "--bc-cooldown-chunks"),
            ("harness_profile", "--harness-profile"),
        ]);
        Self {
            format: P1A_RUN_SPEC_CONTRACT_FORMAT,
            version: P1A_RUN_SPEC_CONTRACT_VERSION,
            defaults: P1aRunSpec::default(),
            enums: P1aRunSpecEnums {
                backend: ["auto", "metal", "cpu"],
                precision: ["f16", "f32"],
                speak_mode: ["interleaved", "clause-audio"],
                tool_routing_mode: [
                    ToolRoutingMode::UnifiedPreSpeak.as_str(),
                    ToolRoutingMode::TwoStage.as_str(),
                    ToolRoutingMode::PostArbitrate.as_str(),
                ],
            },
            bounds: P1aRunSpecBounds {
                audio_temperature: FloatRange {
                    min: MIN_P1A_AUDIO_TEMPERATURE,
                    max: MAX_P1A_AUDIO_TEMPERATURE,
                },
                audio_rep_penalty: FloatRange {
                    min: MIN_P1A_REP_PENALTY,
                    max: MAX_P1A_REP_PENALTY,
                },
                audio_rep_window: UsizeRange {
                    min: MIN_P1A_AUDIO_REP_WINDOW,
                    max: MAX_P1A_AUDIO_REP_WINDOW,
                },
                text_rep_penalty: FloatRange {
                    min: MIN_P1A_REP_PENALTY,
                    max: MAX_P1A_REP_PENALTY,
                },
                first_clause_max_chars: UsizeRange {
                    min: MIN_FIRST_CLAUSE_MAX_CHARS,
                    max: MAX_CLAUSE_MAX_CHARS,
                },
                clause_max_chars: UsizeRange {
                    min: MIN_CLAUSE_MAX_CHARS,
                    max: MAX_CLAUSE_MAX_CHARS,
                },
                max_loop_passes_when_enabled_min: 2,
                escalation_first_clause_timeout_ms_min: MIN_ESCALATION_FIRST_CLAUSE_TIMEOUT_MS,
                escalation_max_chars_min: MIN_ESCALATION_MAX_CHARS,
                bc_cooldown_chunks: BcCooldownBounds {
                    min: 0,
                    max: MAX_BC_COOLDOWN_CHUNKS,
                    offline_default: DEFAULT_OFFLINE_BC_COOLDOWN_CHUNKS,
                    live_default: DEFAULT_LIVE_BC_COOLDOWN_CHUNKS,
                },
            },
            cli_flags,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p1a_gate::P1aGateConfigV2;

    #[test]
    fn default_run_spec_matches_clause_audio_and_gate_config_defaults() {
        let spec = P1aRunSpec::default();
        let clause = ClauseAudioConfig::default();
        let gate = P1aGateConfigV2::default();

        spec.validate().expect("default P1aRunSpec must be valid");
        assert_eq!(spec.backend, P1aBackend::Auto);
        assert_eq!(spec.precision, P1aPrecision::F16);
        assert_eq!(spec.audio_temperature, gate.audio_temperature);
        assert_eq!(spec.audio_rep_penalty, gate.audio_repetition_penalty);
        assert_eq!(spec.audio_rep_window, gate.audio_repetition_window);
        assert_eq!(spec.text_rep_penalty, gate.text_repetition_penalty);
        assert_eq!(spec.speak_mode, SpeakMode::Interleaved);
        assert_eq!(spec.first_clause_max_chars, clause.first_clause_max_chars);
        assert_eq!(spec.clause_max_chars, clause.clause_max_chars);
        assert_eq!(spec.seed, DEFAULT_P1A_SEED);
        assert!(!spec.allow_experimental_loop);
        assert_eq!(spec.max_loop_passes, DEFAULT_P1A_MAX_LOOP_PASSES);
        assert_eq!(
            spec.front_model_policy().unwrap(),
            FrontModelPolicy::SinglePassOnly
        );

        let rebuilt_clause = spec.clause_audio_config();
        assert_eq!(
            rebuilt_clause.first_clause_max_chars,
            clause.first_clause_max_chars
        );
        assert_eq!(rebuilt_clause.clause_max_chars, clause.clause_max_chars);
        assert_eq!(rebuilt_clause.min_clause_chars, clause.min_clause_chars);
    }

    #[test]
    fn serde_empty_object_deserializes_to_default_run_spec() {
        let from_empty: P1aRunSpec = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, P1aRunSpec::default());

        let roundtrip: P1aRunSpec =
            serde_json::from_str(&serde_json::to_string(&from_empty).unwrap()).unwrap();
        assert_eq!(roundtrip, from_empty);
    }

    #[test]
    fn validate_accepts_boundary_values_and_rejects_extremes() {
        let valid_min = P1aRunSpec {
            audio_temperature: MIN_P1A_AUDIO_TEMPERATURE,
            audio_rep_penalty: MIN_P1A_REP_PENALTY,
            audio_rep_window: MIN_P1A_AUDIO_REP_WINDOW,
            text_rep_penalty: MIN_P1A_REP_PENALTY,
            first_clause_max_chars: MIN_FIRST_CLAUSE_MAX_CHARS,
            clause_max_chars: MIN_CLAUSE_MAX_CHARS,
            allow_experimental_loop: true,
            max_loop_passes: 2,
            ..P1aRunSpec::default()
        };
        valid_min.validate().expect("min boundary values valid");

        let valid_max = P1aRunSpec {
            audio_temperature: MAX_P1A_AUDIO_TEMPERATURE,
            audio_rep_penalty: MAX_P1A_REP_PENALTY,
            audio_rep_window: MAX_P1A_AUDIO_REP_WINDOW,
            text_rep_penalty: MAX_P1A_REP_PENALTY,
            first_clause_max_chars: MAX_CLAUSE_MAX_CHARS,
            clause_max_chars: MAX_CLAUSE_MAX_CHARS,
            ..P1aRunSpec::default()
        };
        valid_max.validate().expect("max boundary values valid");

        let invalid_cases: Vec<(&str, P1aRunSpec)> = vec![
            (
                "negative audio_temperature",
                P1aRunSpec {
                    audio_temperature: -0.01,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "too high audio_temperature",
                P1aRunSpec {
                    audio_temperature: 2.01,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "NaN audio_temperature",
                P1aRunSpec {
                    audio_temperature: f32::NAN,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "infinite audio_temperature",
                P1aRunSpec {
                    audio_temperature: f32::INFINITY,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "audio_rep_penalty below 1.0",
                P1aRunSpec {
                    audio_rep_penalty: 0.99,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "audio_rep_penalty above 10.0",
                P1aRunSpec {
                    audio_rep_penalty: 10.5,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "NaN audio_rep_penalty",
                P1aRunSpec {
                    audio_rep_penalty: f32::NAN,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "zero audio_rep_window",
                P1aRunSpec {
                    audio_rep_window: 0,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "huge audio_rep_window",
                P1aRunSpec {
                    audio_rep_window: MAX_P1A_AUDIO_REP_WINDOW + 1,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "text_rep_penalty below 1.0",
                P1aRunSpec {
                    text_rep_penalty: 0.5,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "text_rep_penalty above 10.0",
                P1aRunSpec {
                    text_rep_penalty: 12.0,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "first_clause_max_chars below min",
                P1aRunSpec {
                    first_clause_max_chars: MIN_FIRST_CLAUSE_MAX_CHARS - 1,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "first_clause_max_chars above max",
                P1aRunSpec {
                    first_clause_max_chars: MAX_CLAUSE_MAX_CHARS + 1,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "clause_max_chars below min",
                P1aRunSpec {
                    clause_max_chars: MIN_CLAUSE_MAX_CHARS - 1,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "clause_max_chars above max",
                P1aRunSpec {
                    clause_max_chars: MAX_CLAUSE_MAX_CHARS + 1,
                    ..P1aRunSpec::default()
                },
            ),
            (
                "experimental loop with max_loop_passes < 2",
                P1aRunSpec {
                    allow_experimental_loop: true,
                    max_loop_passes: 1,
                    ..P1aRunSpec::default()
                },
            ),
        ];

        for (label, case) in invalid_cases {
            assert!(
                case.validate().is_err(),
                "expected validate() error for {label}, got Ok"
            );
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn clap_flatten_parses_defaults_and_all_shared_cli_flags() {
        use clap::Parser;

        #[derive(Parser, Debug)]
        struct Harness {
            #[command(flatten)]
            spec: P1aRunSpec,
        }

        let defaults = Harness::try_parse_from(["harness"]).unwrap();
        assert_eq!(defaults.spec, P1aRunSpec::default());

        let parsed = Harness::try_parse_from([
            "harness",
            "--backend",
            "cpu",
            "--precision",
            "f32",
            "--audio-temperature",
            "0.55",
            "--audio-rep-penalty",
            "1.35",
            "--audio-rep-window",
            "96",
            "--text-rep-penalty",
            "1.15",
            "--speak-mode",
            "clause-audio",
            "--first-clause-max-chars",
            "14",
            "--clause-max-chars",
            "28",
            "--seed",
            "42",
            "--allow-experimental-loop",
            "--max-loop-passes",
            "3",
            "--decision-base-url",
            "http://127.0.0.1:4444",
            "--decision-model",
            "devnas/spark-thx02/THX-02",
            "--tool-routing-mode",
            "two-stage",
            "--escalation-base-url",
            "http://127.0.0.1:5555/v1",
            "--escalation-model",
            "auto/deepseek-flash",
            "--escalation-first-clause-timeout-ms",
            "4500",
            "--escalation-total-timeout-ms",
            "20000",
            "--escalation-max-chars",
            "320",
            "--no-escalation-filler",
            "--harness-profile",
            "profiles/custom_harness.json",
        ])
        .unwrap();

        assert_eq!(parsed.spec.backend, P1aBackend::Cpu);
        assert_eq!(parsed.spec.precision, P1aPrecision::F32);
        assert!((parsed.spec.audio_temperature - 0.55).abs() < 1e-6);
        assert!((parsed.spec.audio_rep_penalty - 1.35).abs() < 1e-6);
        assert_eq!(parsed.spec.audio_rep_window, 96);
        assert!((parsed.spec.text_rep_penalty - 1.15).abs() < 1e-6);
        assert_eq!(parsed.spec.speak_mode, SpeakMode::ClauseAudio);
        assert_eq!(parsed.spec.first_clause_max_chars, 14);
        assert_eq!(parsed.spec.clause_max_chars, 28);
        assert_eq!(parsed.spec.seed, 42);
        assert!(parsed.spec.allow_experimental_loop);
        assert_eq!(parsed.spec.decision_base_url, "http://127.0.0.1:4444");
        assert_eq!(parsed.spec.decision_model, "devnas/spark-thx02/THX-02");
        assert_eq!(parsed.spec.tool_routing_mode, ToolRoutingMode::TwoStage);
        assert!(parsed.spec.tool_router_config().is_enabled());
        let esc_cfg = parsed
            .spec
            .model_escalation_config("http://127.0.0.1:3425/v1", None);
        assert!(esc_cfg.is_enabled());
        assert_eq!(esc_cfg.base_url, "http://127.0.0.1:5555/v1");
        assert_eq!(esc_cfg.model, "auto/deepseek-flash");
        assert_eq!(esc_cfg.first_clause_timeout_ms, 4500);
        assert_eq!(esc_cfg.total_timeout_ms, 20000);
        assert_eq!(esc_cfg.max_chars, 320);
        assert!(!esc_cfg.filler_enabled);
        assert_eq!(
            parsed.spec.harness_profile,
            Some(PathBuf::from("profiles/custom_harness.json"))
        );

        let off = Harness::try_parse_from([
            "harness",
            "--decision-model",
            "off",
            "--escalation-model",
            "off",
        ])
        .unwrap();
        assert!(!off.spec.tool_router_config().is_enabled());
        assert_eq!(off.spec.tool_routing_mode, ToolRoutingMode::UnifiedPreSpeak);
        let esc_off = off
            .spec
            .model_escalation_config("http://127.0.0.1:9999/v1", None);
        assert!(!esc_off.is_enabled());
        assert_eq!(esc_off.base_url, "http://127.0.0.1:9999/v1");
        assert_eq!(parsed.spec.max_loop_passes, 3);
        parsed.spec.validate().unwrap();
        assert_eq!(
            parsed.spec.front_model_policy().unwrap(),
            FrontModelPolicy::ExperimentalLoop { max_passes: 3 }
        );
    }

    #[test]
    fn bc_cooldown_distinguishes_offline_eval_and_live_serve_defaults_with_override() {
        let gate_def = P1aGateConfigV2::default();
        assert_eq!(
            gate_def.bc_cooldown_chunks, 12,
            "offline eval-p1a default bc_cooldown must remain 12 chunks (1.92 s) for E03/E04 parity"
        );

        let spec = P1aRunSpec::default();
        assert_eq!(spec.bc_cooldown_chunks, None);
        assert_eq!(
            spec.effective_bc_cooldown_chunks(false, gate_def.bc_cooldown_chunks),
            12
        );
        assert_eq!(
            spec.effective_bc_cooldown_chunks(true, gate_def.bc_cooldown_chunks),
            DEFAULT_LIVE_BC_COOLDOWN_CHUNKS
        );
        assert_eq!(DEFAULT_LIVE_BC_COOLDOWN_CHUNKS, 25);

        let custom = P1aRunSpec {
            bc_cooldown_chunks: Some(30),
            ..P1aRunSpec::default()
        };
        custom.validate().expect("custom bc_cooldown_chunks valid");
        assert_eq!(custom.effective_bc_cooldown_chunks(false, 12), 30);
        assert_eq!(custom.effective_bc_cooldown_chunks(true, 12), 30);

        let too_large = P1aRunSpec {
            bc_cooldown_chunks: Some(MAX_BC_COOLDOWN_CHUNKS + 1),
            ..P1aRunSpec::default()
        };
        assert!(too_large.validate().is_err());
    }

    #[test]
    fn canonical_contract_covers_all_serialized_fields_and_matches_python_snapshot() {
        let contract_val = P1aRunSpec::canonical_contract_value().expect("contract value");
        let contract_json = P1aRunSpec::canonical_contract_json_pretty().expect("contract json");
        let reparsed: Value = serde_json::from_str(&contract_json).expect("valid JSON");
        assert_eq!(reparsed, contract_val);
        assert_eq!(
            contract_val["format"].as_str(),
            Some(P1A_RUN_SPEC_CONTRACT_FORMAT)
        );
        assert_eq!(
            contract_val["version"].as_u64(),
            Some(u64::from(P1A_RUN_SPEC_CONTRACT_VERSION))
        );

        let defaults_obj = contract_val["defaults"]
            .as_object()
            .expect("defaults must be a JSON object");
        let cli_flags_obj = contract_val["cli_flags"]
            .as_object()
            .expect("cli_flags must be a JSON object");

        // Every serialized field of P1aRunSpec (including nullable fields such as
        // `escalation_base_url` and `bc_cooldown_chunks`) must be present in both
        // `defaults` and `cli_flags` with 1:1 key parity.
        let default_keys: std::collections::BTreeSet<&str> =
            defaults_obj.keys().map(String::as_str).collect();
        let cli_flag_keys: std::collections::BTreeSet<&str> =
            cli_flags_obj.keys().map(String::as_str).collect();
        assert_eq!(
            default_keys, cli_flag_keys,
            "P1aRunSpec serialized fields and contract cli_flags must stay 1:1 aligned"
        );
        assert_eq!(default_keys.len(), 23);
        assert!(defaults_obj.contains_key("escalation_base_url"));
        assert!(defaults_obj["escalation_base_url"].is_null());
        assert!(defaults_obj.contains_key("bc_cooldown_chunks"));
        assert!(defaults_obj["bc_cooldown_chunks"].is_null());
        assert!(defaults_obj.contains_key("harness_profile"));
        assert!(defaults_obj["harness_profile"].is_null());
        assert_eq!(
            defaults_obj["first_clause_max_chars"].as_u64(),
            Some(DEFAULT_FIRST_CLAUSE_MAX_CHARS as u64)
        );
        assert_eq!(defaults_obj["first_clause_max_chars"].as_u64(), Some(12));
        assert_eq!(
            defaults_obj["clause_max_chars"].as_u64(),
            Some(DEFAULT_CLAUSE_MAX_CHARS as u64)
        );
        assert_eq!(defaults_obj["clause_max_chars"].as_u64(), Some(28));
        assert_eq!(defaults_obj["backend"].as_str(), Some("auto"));

        let decoded_defaults: P1aRunSpec = serde_json::from_value(contract_val["defaults"].clone())
            .expect("defaults must deserialize back to P1aRunSpec");
        assert_eq!(decoded_defaults, P1aRunSpec::default());

        // Cross-language lock: Python `p1a_run_spec.py` embeds the exact authoritative snapshot.
        let py_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../experiments/lfm3_duplex/rsi/p1a_run_spec.py");
        if py_path.is_file() {
            let py_src = std::fs::read_to_string(&py_path).expect("read p1a_run_spec.py");
            let marker = "AUTHORITATIVE_CONTRACT_JSON: str = r\"\"\"";
            let start = py_src
                .find(marker)
                .expect("p1a_run_spec.py must define AUTHORITATIVE_CONTRACT_JSON")
                + marker.len();
            let rest = &py_src[start..];
            let end = rest
                .find("\"\"\"")
                .expect("unterminated AUTHORITATIVE_CONTRACT_JSON");
            let py_json: Value = serde_json::from_str(rest[..end].trim())
                .expect("Python AUTHORITATIVE_CONTRACT_JSON must be valid JSON");
            assert_eq!(
                py_json, contract_val,
                "Rust P1aRunSpec contract drifted from Python experiments/lfm3_duplex/rsi/p1a_run_spec.py; \
                 re-export via `lfm3-duplex run-spec-contract` and sync Python snapshot"
            );
        }
    }
}
