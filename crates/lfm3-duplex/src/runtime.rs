//! Thin integration seam connecting `lfm3-duplex` to `omni-lfm3`.
//!
//! Enforces the ADR-0017 default single-pass `T=1` front-model production policy while
//! supporting an explicit opt-in experimental `LoopAdapter` policy for paired A/B evaluation,
//! without duplicating any model operators or modifying `crates/lfm3-omni`.

use std::fmt;

use omni_lfm3::{TextModel, model::OmniModel};
use serde::{Deserialize, Serialize};

use crate::{
    error::{DuplexError, Result},
    protocol::{AUDIO_OUT_SAMPLE_RATE, CODEBOOKS_PER_FRAME, FRONT_MODEL_LOOP_DEPTH},
};

/// Policy governing whether a `FrontModel` is restricted to single-pass `T=1` execution
/// or explicitly opts into experimental `LoopAdapter` (`T >= 2`) A/B evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrontModelPolicy {
    /// Default ADR-0017 real-time production policy: single-pass `T=1`, rejecting active
    /// `loop-lfm3-v1` `LoopAdapter` and multi-pass `U-MoLT` adapters.
    #[default]
    SinglePassOnly,
    /// Opt-in experimental A/B policy: permits an active `loop-lfm3-v1` `LoopAdapter`
    /// with `1 <= active_loop_depth <= max_passes` (requires `max_passes >= 2`).
    ExperimentalLoop { max_passes: usize },
}

impl FrontModelPolicy {
    /// Validates internal policy invariants (e.g. `max_passes >= 2` for `ExperimentalLoop`).
    pub fn validate(self) -> Result<()> {
        match self {
            Self::SinglePassOnly => Ok(()),
            Self::ExperimentalLoop { max_passes } => {
                if max_passes < 2 {
                    return Err(DuplexError::FrontModel(format!(
                        "FrontModelPolicy::ExperimentalLoop requires max_passes >= 2, got {max_passes}"
                    )));
                }
                Ok(())
            }
        }
    }
}

impl fmt::Display for FrontModelPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SinglePassOnly => write!(f, "SinglePassOnly(T={FRONT_MODEL_LOOP_DEPTH})"),
            Self::ExperimentalLoop { max_passes } => {
                write!(f, "ExperimentalLoop(max_passes={max_passes})")
            }
        }
    }
}

/// Inspectable structural properties of a candidate `FrontModel`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontModelSpec {
    pub num_hidden_layers: usize,
    pub loop_adapter_installed: bool,
    pub active_loop_depth: usize,
    pub umolt_adapter_installed: bool,
    pub umolt_is_single_pass_ced: bool,
    pub codec_sample_rate: Option<u32>,
    pub depth_codebooks: Option<usize>,
}

/// Verified proof that a candidate `FrontModel` satisfies ADR-0017's selected `FrontModelPolicy`
/// and native 12.5 Hz audio-grid invariants.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontModelGuard {
    spec: FrontModelSpec,
    /// Policy under which this front model was validated.
    pub policy: FrontModelPolicy,
    /// Active forward-pass depth (`T = 1` in production; `1..=max_passes` under `ExperimentalLoop`).
    pub loop_depth: usize,
    /// `true` when an opt-in experimental `LoopAdapter` is installed and active on this model.
    pub experimental_loop_active: bool,
}

impl FrontModelGuard {
    /// Returns the validated front-model specification snapshot.
    pub fn spec(&self) -> &FrontModelSpec {
        &self.spec
    }
}

/// Validates a `FrontModelSpec` against the default ADR-0017 single-pass `T=1` policy
/// (`FrontModelPolicy::SinglePassOnly`).
pub fn validate_front_model_spec(spec: &FrontModelSpec) -> Result<FrontModelGuard> {
    validate_front_model_spec_with_policy(spec, FrontModelPolicy::SinglePassOnly)
}

/// Validates a `FrontModelSpec` against an explicit `FrontModelPolicy`:
/// - `SinglePassOnly` (default): enforces `active_loop_depth == 1` and forbids any installed
///   `loop-lfm3-v1` `LoopAdapter`.
/// - `ExperimentalLoop { max_passes }`: requires `max_passes >= 2`, permits an installed
///   `LoopAdapter` with `1 <= active_loop_depth <= max_passes`, and rejects `active_loop_depth == 0`,
///   `active_loop_depth > max_passes`, or `active_loop_depth > 1` without a `LoopAdapter`.
/// - Under all policies: rejects multi-pass `U-MoLT` (only single-pass `CED-Hybrid` is permitted)
///   and verifies 24 kHz / 12-codebook codec dimensions when supplied.
pub fn validate_front_model_spec_with_policy(
    spec: &FrontModelSpec,
    policy: FrontModelPolicy,
) -> Result<FrontModelGuard> {
    policy.validate()?;

    if spec.num_hidden_layers == 0 {
        return Err(DuplexError::FrontModel(
            "front model must have at least one transformer/hybrid layer".into(),
        ));
    }

    let experimental_loop_active = match policy {
        FrontModelPolicy::SinglePassOnly => {
            if spec.loop_adapter_installed {
                return Err(DuplexError::FrontModel(
                    "ADR-0017 default SinglePassOnly policy forbids coupling a loop-lfm3-v1 LoopAdapter into the real-time FrontModel (use FrontModelPolicy::ExperimentalLoop for opt-in A/B testing)"
                        .into(),
                ));
            }
            if spec.active_loop_depth != FRONT_MODEL_LOOP_DEPTH {
                return Err(DuplexError::FrontModel(format!(
                    "ADR-0017 default SinglePassOnly policy requires single-pass front model (loop_depth={FRONT_MODEL_LOOP_DEPTH}), got loop_depth={}",
                    spec.active_loop_depth
                )));
            }
            false
        }
        FrontModelPolicy::ExperimentalLoop { max_passes } => {
            if spec.active_loop_depth == 0 {
                return Err(DuplexError::FrontModel(
                    "ExperimentalLoop front model active_loop_depth must be at least 1, got 0"
                        .into(),
                ));
            }
            if spec.active_loop_depth > max_passes {
                return Err(DuplexError::FrontModel(format!(
                    "ExperimentalLoop front model active_loop_depth={} exceeds policy max_passes={max_passes}",
                    spec.active_loop_depth
                )));
            }
            if spec.active_loop_depth > FRONT_MODEL_LOOP_DEPTH && !spec.loop_adapter_installed {
                return Err(DuplexError::FrontModel(format!(
                    "ExperimentalLoop front model active_loop_depth={} > 1 requires an installed loop-lfm3-v1 LoopAdapter",
                    spec.active_loop_depth
                )));
            }
            spec.loop_adapter_installed
        }
    };

    if spec.umolt_adapter_installed && !spec.umolt_is_single_pass_ced {
        return Err(DuplexError::FrontModel(
            "ADR-0017 permits u-lfm3-v1 on the FrontModel only in single-pass CED-Hybrid mode (R=1, empty mola_layers)"
                .into(),
        ));
    }
    if let Some(rate) = spec.codec_sample_rate
        && rate != AUDIO_OUT_SAMPLE_RATE
    {
        return Err(DuplexError::FrontModel(format!(
            "FrontModel codec sample rate must be {AUDIO_OUT_SAMPLE_RATE} Hz, got {rate} Hz"
        )));
    }
    if let Some(books) = spec.depth_codebooks
        && books != CODEBOOKS_PER_FRAME
    {
        return Err(DuplexError::FrontModel(format!(
            "FrontModel DepthDecoder must emit {CODEBOOKS_PER_FRAME} codebooks per frame, got {books}"
        )));
    }

    Ok(FrontModelGuard {
        spec: spec.clone(),
        policy,
        loop_depth: spec.active_loop_depth,
        experimental_loop_active,
    })
}

fn front_model_spec_from_text_model(text: &TextModel) -> FrontModelSpec {
    let umolt_cfg = text.umolt_adapter_config();
    let umolt_is_single_pass_ced = umolt_cfg.is_none_or(|cfg| {
        cfg.mola_layers.is_empty()
            && cfg.default_prefill_depth == 1
            && cfg.default_text_decode_depth == 1
            && cfg.default_audio_decode_depth == 1
    });

    FrontModelSpec {
        num_hidden_layers: text.text_config().num_hidden_layers,
        loop_adapter_installed: text.loop_adapter_config().is_some()
            || text.loop_runtime().is_some(),
        active_loop_depth: text.active_depth(),
        umolt_adapter_installed: umolt_cfg.is_some(),
        umolt_is_single_pass_ced,
        codec_sample_rate: None,
        depth_codebooks: None,
    }
}

/// Validates a loaded `omni_lfm3::TextModel` against the default ADR-0017 single-pass `T=1` policy.
pub fn validate_front_text_model(text: &TextModel) -> Result<FrontModelGuard> {
    validate_front_text_model_with_policy(text, FrontModelPolicy::SinglePassOnly)
}

/// Validates a loaded `omni_lfm3::TextModel` against an explicit `FrontModelPolicy`.
pub fn validate_front_text_model_with_policy(
    text: &TextModel,
    policy: FrontModelPolicy,
) -> Result<FrontModelGuard> {
    let spec = front_model_spec_from_text_model(text);
    validate_front_model_spec_with_policy(&spec, policy)
}

/// Validates a loaded `omni_lfm3::model::OmniModel` against the default ADR-0017 single-pass `T=1`
/// and native 12.5 Hz `LiquidCodec` / `DepthDecoder` invariants.
pub fn validate_front_model(model: &OmniModel) -> Result<FrontModelGuard> {
    validate_front_model_with_policy(model, FrontModelPolicy::SinglePassOnly)
}

/// Validates a loaded `omni_lfm3::model::OmniModel` against an explicit `FrontModelPolicy`
/// and native 12.5 Hz `LiquidCodec` / `DepthDecoder` invariants.
pub fn validate_front_model_with_policy(
    model: &OmniModel,
    policy: FrontModelPolicy,
) -> Result<FrontModelGuard> {
    let mut spec = front_model_spec_from_text_model(&model.text);
    spec.codec_sample_rate = Some(model.codec.sample_rate());
    spec.depth_codebooks = Some(model.depth.num_codebooks());
    validate_front_model_spec_with_policy(&spec, policy)
}
