//! Training-free Harness Internalization (`rekey-lfm3-v1` & `depth-inplace-lfm3-v1`)
//! runtime, serialization, validation, and standalone checkpoint export for `LoopLFM3`.
//!
//! Implements ADR-0011:
//! - `rekey-lfm3-v1`: per-unrolled-step post-`post_ffn_norm` gated SwiGLU residual key bank
//!   composing with `loop-lfm3-v1` and mutually exclusive with legacy speech `ConvLoRA`.
//! - `depth-inplace-lfm3-v1`: compact reversible delta targeting dormant SwiGLU neurons inside
//!   `DepthDecoder` (`use_sandwich_norm = false`, zero extra FLOPs at deploy), plus standalone
//!   standard `model.safetensors` export.

use crate::{config::TextConfig, loop_adapter::LoopAdapterConfig};
use burn::tensor::{FloatDType, Tensor, TensorData, activation::silu, backend::Backend};
use half::{bf16, f16};
use omni_r2t2::{Error, Result};
use safetensors::{Dtype as SafeDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::Write,
    path::{Component, Path},
};

pub const REKEY_FORMAT_NAME: &str = "rekey-lfm3-v1";
pub const REKEY_FORMAT_VERSION: u32 = 1;
pub const DEPTH_PATCH_FORMAT_NAME: &str = "depth-inplace-lfm3-v1";
pub const DEPTH_PATCH_FORMAT_VERSION: u32 = 1;

const MAX_CONFIG_BYTES: u64 = 2 * 1024 * 1024;
const MAX_WEIGHTS_BYTES: u64 = 512 * 1024 * 1024;

/// Exact `silu(slope * (1 - threshold))` normalization factor matching `basersi_lfm3.py`.
pub fn unit_gate_scale(slope: f32, threshold: f32) -> f32 {
    let z = f64::from(slope) * (1.0 - f64::from(threshold));
    let s = z / (1.0 + (-z).exp());
    s as f32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum UnrolledStage {
    Prelude,
    Core,
    Coda,
}

/// One step in the unrolled `LoopLFM3` computation graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub struct UnrolledStep {
    pub step_idx: usize,
    pub stage: UnrolledStage,
    pub layer_idx: usize,
    pub pass_idx: usize,
    pub core_offset: i32,
}

/// Enumerate the deterministic unrolled steps for either a looped or linear backbone.
pub fn unrolled_steps(
    num_layers: usize,
    core_start: usize,
    core_end: usize,
    depth: usize,
) -> Vec<UnrolledStep> {
    if depth <= 1 || core_start >= core_end || core_end > num_layers {
        return (0..num_layers)
            .map(|l| UnrolledStep {
                step_idx: l,
                stage: if l < core_start {
                    UnrolledStage::Prelude
                } else if l < core_end {
                    UnrolledStage::Core
                } else {
                    UnrolledStage::Coda
                },
                layer_idx: l,
                pass_idx: 0,
                core_offset: if l >= core_start && l < core_end {
                    (l - core_start) as i32
                } else {
                    -1
                },
            })
            .collect();
    }
    let mut steps = Vec::with_capacity(num_layers + (depth - 1) * (core_end - core_start));
    let mut idx = 0usize;
    for l in 0..core_start {
        steps.push(UnrolledStep {
            step_idx: idx,
            stage: UnrolledStage::Prelude,
            layer_idx: l,
            pass_idx: 0,
            core_offset: -1,
        });
        idx += 1;
    }
    for p in 0..depth {
        for (c_off, l) in (core_start..core_end).enumerate() {
            steps.push(UnrolledStep {
                step_idx: idx,
                stage: UnrolledStage::Core,
                layer_idx: l,
                pass_idx: p,
                core_offset: c_off as i32,
            });
            idx += 1;
        }
    }
    for l in core_end..num_layers {
        steps.push(UnrolledStep {
            step_idx: idx,
            stage: UnrolledStage::Coda,
            layer_idx: l,
            pass_idx: 0,
            core_offset: -1,
        });
        idx += 1;
    }
    steps
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReKeyConfig {
    pub format: String,
    pub version: u32,
    pub base_model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub loop_depth: usize,
    pub rank: usize,
    pub slope: f32,
    pub threshold: f32,
    pub unit_gate_scale: f32,
    pub gamma: f32,
    pub steps: Vec<UnrolledStep>,
    #[serde(default = "default_rekey_weights_file")]
    pub weights_file: String,
    pub weights_sha256: String,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

fn default_rekey_weights_file() -> String {
    "rekey.safetensors".into()
}

fn is_safe_filename(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let path = Path::new(name);
    let mut components = path.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn is_hex_sha256(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_bounded_regular(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return Err(Error::Checkpoint(format!(
            "{label} file missing, non-regular or oversized: {}",
            path.display()
        )));
    }
    Ok(fs::read(path)?)
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|e| Error::Io(e.error))?;
    Ok(())
}

impl ReKeyConfig {
    pub fn validate(
        &self,
        text: &TextConfig,
        loop_cfg: Option<&LoopAdapterConfig>,
        active_depth: usize,
    ) -> Result<()> {
        let invalid = |msg: &str| Error::Checkpoint(format!("rekey bank: {msg}"));
        if self.format != REKEY_FORMAT_NAME || self.version != REKEY_FORMAT_VERSION {
            return Err(invalid("unsupported format or version"));
        }
        if self.base_model_type != "lfm3_omni" {
            return Err(invalid("unexpected base_model_type"));
        }
        if self.hidden_size != text.hidden_size || self.num_hidden_layers != text.num_hidden_layers
        {
            return Err(invalid("dimensions do not match loaded LFM3 text backbone"));
        }
        if self.loop_depth == 0 || self.loop_depth != active_depth {
            return Err(invalid(
                "rekey loop_depth does not match active LoopLFM3 depth",
            ));
        }
        if let Some(lc) = loop_cfg {
            if self.core_start != lc.core_start || self.core_end != lc.core_end {
                return Err(invalid("core_start..core_end mismatch with loop adapter"));
            }
        } else if self.loop_depth != 1 {
            return Err(invalid(
                "rekey bank with loop_depth > 1 requires an installed loop adapter",
            ));
        }
        if self.rank == 0 || self.rank > self.hidden_size {
            return Err(invalid("invalid rank"));
        }
        if !self.slope.is_finite()
            || self.slope <= 0.0
            || !self.threshold.is_finite()
            || !self.unit_gate_scale.is_finite()
            || self.unit_gate_scale.abs() < 1e-6
            || !self.gamma.is_finite()
        {
            return Err(invalid("non-finite or invalid scalar parameters"));
        }
        if !is_safe_filename(&self.weights_file) {
            return Err(invalid("invalid weights_file path"));
        }
        if !is_hex_sha256(&self.weights_sha256) {
            return Err(invalid("invalid weights_sha256 digest"));
        }
        let expected_steps = unrolled_steps(
            self.num_hidden_layers,
            self.core_start,
            self.core_end,
            self.loop_depth,
        );
        let expected_by_idx: HashMap<usize, UnrolledStep> = expected_steps
            .into_iter()
            .map(|s| (s.step_idx, s))
            .collect();
        let mut seen = HashSet::new();
        for step in &self.steps {
            if !seen.insert(step.step_idx) {
                return Err(invalid("duplicate step_idx in rekey config"));
            }
            let Some(exp) = expected_by_idx.get(&step.step_idx) else {
                return Err(invalid("step_idx out of range for active unrolled graph"));
            };
            if exp.stage != step.stage
                || exp.layer_idx != step.layer_idx
                || exp.pass_idx != step.pass_idx
            {
                return Err(invalid("step metadata disagrees with unrolled graph"));
            }
        }
        Ok(())
    }
}

/// Host FP32 parameters for one unrolled step of a `ReKeyBank`.
#[derive(Clone, Debug)]
pub struct ReKeyStepHost {
    pub step: UnrolledStep,
    /// `[rank, hidden]` with orthogonal mean-direction projection folded in.
    pub up: Vec<f32>,
    /// `[rank, hidden]`
    pub down: Vec<f32>,
    /// `[hidden]`
    pub bias: Vec<f32>,
    /// `[hidden]`
    pub k_const: Vec<f32>,
    /// `[hidden]`
    pub k_route: Vec<f32>,
    /// `[hidden]` (`slope * (k_route - threshold * k_const)`)
    pub w_gate: Vec<f32>,
}

impl ReKeyStepHost {
    pub fn validate(&self, hidden: usize, rank: usize) -> Result<()> {
        let rh = rank
            .checked_mul(hidden)
            .ok_or_else(|| Error::Checkpoint("rekey tensor size overflow".into()))?;
        if self.up.len() != rh
            || self.down.len() != rh
            || self.bias.len() != hidden
            || self.k_const.len() != hidden
            || self.k_route.len() != hidden
            || self.w_gate.len() != hidden
        {
            return Err(Error::Checkpoint(format!(
                "rekey step {} tensor length mismatch",
                self.step.step_idx
            )));
        }
        if self
            .up
            .iter()
            .chain(&self.down)
            .chain(&self.bias)
            .chain(&self.k_const)
            .chain(&self.k_route)
            .chain(&self.w_gate)
            .any(|v| !v.is_finite())
        {
            return Err(Error::Checkpoint(format!(
                "rekey step {} contains non-finite values",
                self.step.step_idx
            )));
        }
        Ok(())
    }
}

/// Serializable host representation of `rekey-lfm3-v1`.
#[derive(Clone, Debug)]
pub struct ReKeyBankHost {
    pub config: ReKeyConfig,
    pub steps: Vec<ReKeyStepHost>,
}

fn f32_slice_as_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .map_err(|e| Error::Checkpoint(format!("missing tensor {name}: {e}")))?;
    if view.shape() != expected_shape {
        return Err(Error::Checkpoint(format!(
            "tensor {name} shape {:?} != expected {:?}",
            view.shape(),
            expected_shape
        )));
    }
    if view.dtype() != SafeDtype::F32 {
        return Err(Error::Checkpoint(format!(
            "tensor {name} dtype {:?} != F32",
            view.dtype()
        )));
    }
    let data = view.data();
    let count = expected_shape.iter().product::<usize>();
    if data.len() != count * 4 {
        return Err(Error::Checkpoint(format!(
            "tensor {name} byte length mismatch"
        )));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in data.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(Error::Checkpoint(format!(
                "tensor {name} has non-finite value"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

impl ReKeyBankHost {
    /// Save `rekey.safetensors` and `rekey_config.json` with freshly computed SHA-256.
    pub fn save(&self, dir: &Path) -> Result<ReKeyConfig> {
        let h = self.config.hidden_size;
        let r = self.config.rank;
        for step in &self.steps {
            step.validate(h, r)?;
        }
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for step in &self.steps {
            let p = format!("steps.{}", step.step.step_idx);
            owned.insert(
                format!("{p}.up"),
                (vec![r, h], f32_slice_as_le_bytes(&step.up)),
            );
            owned.insert(
                format!("{p}.down"),
                (vec![r, h], f32_slice_as_le_bytes(&step.down)),
            );
            owned.insert(
                format!("{p}.bias"),
                (vec![h], f32_slice_as_le_bytes(&step.bias)),
            );
            owned.insert(
                format!("{p}.k_const"),
                (vec![h], f32_slice_as_le_bytes(&step.k_const)),
            );
            owned.insert(
                format!("{p}.k_route"),
                (vec![h], f32_slice_as_le_bytes(&step.k_route)),
            );
            owned.insert(
                format!("{p}.w_gate"),
                (vec![h], f32_slice_as_le_bytes(&step.w_gate)),
            );
        }
        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, (shape, bytes)) in &owned {
            let view = TensorView::new(SafeDtype::F32, shape.clone(), bytes)
                .map_err(|e| Error::Checkpoint(format!("safetensors view {name}: {e}")))?;
            views.insert(name.clone(), view);
        }
        let st_bytes = safetensors::serialize(&views, None)
            .map_err(|e| Error::Checkpoint(format!("serialize rekey.safetensors: {e}")))?;
        let sha = sha256_hex(&st_bytes);
        let mut cfg = self.config.clone();
        cfg.format = REKEY_FORMAT_NAME.into();
        cfg.version = REKEY_FORMAT_VERSION;
        cfg.weights_file = if cfg.weights_file.is_empty() {
            default_rekey_weights_file()
        } else {
            cfg.weights_file
        };
        cfg.weights_sha256 = sha;
        cfg.steps = self.steps.iter().map(|s| s.step).collect();

        fs::create_dir_all(dir)?;
        atomic_write_bytes(&dir.join(&cfg.weights_file), &st_bytes)?;
        let cfg_json = serde_json::to_vec_pretty(&cfg)?;
        atomic_write_bytes(&dir.join("rekey_config.json"), &cfg_json)?;
        Ok(cfg)
    }

    pub fn load(
        dir: &Path,
        text: &TextConfig,
        loop_cfg: Option<&LoopAdapterConfig>,
        active_depth: usize,
    ) -> Result<Self> {
        let cfg_bytes = read_bounded_regular(
            &dir.join("rekey_config.json"),
            MAX_CONFIG_BYTES,
            "rekey config",
        )?;
        let config: ReKeyConfig = serde_json::from_slice(&cfg_bytes)?;
        config.validate(text, loop_cfg, active_depth)?;
        let st_bytes = read_bounded_regular(
            &dir.join(&config.weights_file),
            MAX_WEIGHTS_BYTES,
            "rekey weights",
        )?;
        let actual_sha = sha256_hex(&st_bytes);
        if actual_sha != config.weights_sha256 {
            return Err(Error::Checkpoint(format!(
                "rekey weights SHA-256 mismatch: expected {}, got {}",
                config.weights_sha256, actual_sha
            )));
        }
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| Error::Checkpoint(format!("parse rekey safetensors: {e}")))?;
        let h = config.hidden_size;
        let r = config.rank;
        let mut steps = Vec::with_capacity(config.steps.len());
        for &step in &config.steps {
            let p = format!("steps.{}", step.step_idx);
            let s = ReKeyStepHost {
                step,
                up: read_f32_tensor(&st, &format!("{p}.up"), &[r, h])?,
                down: read_f32_tensor(&st, &format!("{p}.down"), &[r, h])?,
                bias: read_f32_tensor(&st, &format!("{p}.bias"), &[h])?,
                k_const: read_f32_tensor(&st, &format!("{p}.k_const"), &[h])?,
                k_route: read_f32_tensor(&st, &format!("{p}.k_route"), &[h])?,
                w_gate: read_f32_tensor(&st, &format!("{p}.w_gate"), &[h])?,
            };
            s.validate(h, r)?;
            steps.push(s);
        }
        Ok(Self { config, steps })
    }

    pub fn to_device<B: Backend>(&self, device: &B::Device) -> Result<LoadedReKeyBank<B>> {
        let h = self.config.hidden_size;
        let r = self.config.rank;
        let mut blocks = HashMap::with_capacity(self.steps.len());
        for s in &self.steps {
            s.validate(h, r)?;
            // Pack [up (r, h); w_gate (1, h); k_const (1, h)] into one [h, r + 2] FP32 projection
            // so `apply_step` performs 1 matmul instead of 3 on the same `x_mlpin` tensor.
            let mut packed_rows = Vec::with_capacity((r + 2) * h);
            packed_rows.extend_from_slice(&s.up);
            packed_rows.extend_from_slice(&s.w_gate);
            packed_rows.extend_from_slice(&s.k_const);
            let packed_up_t =
                Tensor::<B, 2>::from_data(TensorData::new(packed_rows, [r + 2, h]), device)
                    .transpose();
            let down = Tensor::<B, 2>::from_data(TensorData::new(s.down.clone(), [r, h]), device);
            let bias =
                Tensor::<B, 3>::from_data(TensorData::new(s.bias.clone(), [1, 1, h]), device);
            blocks.insert(
                s.step.step_idx,
                ReKeyBlock {
                    packed_up_t,
                    down,
                    bias,
                    rank: r,
                },
            );
        }
        Ok(LoadedReKeyBank {
            config: self.config.clone(),
            gamma: self.config.gamma,
            blocks,
        })
    }
}

struct ReKeyBlock<B: Backend> {
    packed_up_t: Tensor<B, 2>, // [H, r + 2] FP32 = [up^T, w_gate, k_const]
    down: Tensor<B, 2>,        // [r, H] FP32
    bias: Tensor<B, 3>,        // [1, 1, H] FP32
    rank: usize,
}

/// Device-resident `rekey-lfm3-v1` residual key bank attached to `TextModel`.
pub struct LoadedReKeyBank<B: Backend> {
    pub config: ReKeyConfig,
    pub gamma: f32,
    blocks: HashMap<usize, ReKeyBlock<B>>,
}

impl<B: Backend> LoadedReKeyBank<B> {
    pub fn load(
        dir: &Path,
        text: &TextConfig,
        loop_cfg: Option<&LoopAdapterConfig>,
        active_depth: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let host = ReKeyBankHost::load(dir, text, loop_cfg, active_depth)?;
        host.to_device(device)
    }

    pub fn has_step(&self, step_idx: usize) -> bool {
        self.blocks.contains_key(&step_idx)
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Inject gated SwiGLU residual edit AFTER `post_ffn_norm` in FP32, rounded once to `out.dtype()`.
    ///
    /// Exact formula matching `basersi_lfm3.py`:
    /// `E_l(x) = gamma * (silu(x · w_gate) / unit_gate_scale) * ((x · k_const) * bias + (x @ up^T) @ down)`
    pub fn apply_step(
        &self,
        step_idx: usize,
        x_mlpin: Tensor<B, 3>,
        out: Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        if self.gamma == 0.0 {
            return out;
        }
        let Some(blk) = self.blocks.get(&step_idx) else {
            return out;
        };
        let [b, n, _] = x_mlpin.dims();
        let r = blk.rank;
        let out_dtype = out.dtype();
        let x32 = x_mlpin.cast(FloatDType::F32);
        let proj = x32.matmul(blk.packed_up_t.clone().unsqueeze_dim(0));
        let u_act = proj.clone().slice([0..b, 0..n, 0..r]);
        let gate_pre = proj.clone().slice([0..b, 0..n, r..r + 1]);
        let c_act = proj.slice([0..b, 0..n, r + 1..r + 2]);
        let g_act = silu(gate_pre) * (self.gamma / self.config.unit_gate_scale);
        let val_lr = u_act.matmul(blk.down.clone().unsqueeze_dim(0));
        let val = val_lr + c_act * blk.bias.clone();
        let edit = g_act * val;
        (out.cast(FloatDType::F32) + edit).cast(out_dtype)
    }
}

// ---------------------------------------------------------------------------
// DepthDecoder In-Place SwiGLU Neuron Rewrite (`depth-inplace-lfm3-v1`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DepthPatchLayerMeta {
    pub layer_idx: usize,
    pub gamma: f32,
    pub neuron_indices: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DepthPatchConfig {
    pub format: String,
    pub version: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub layers: Vec<DepthPatchLayerMeta>,
    #[serde(default = "default_depth_weights_file")]
    pub weights_file: String,
    pub weights_sha256: String,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

fn default_depth_weights_file() -> String {
    "depth_patch.safetensors".into()
}

/// Host delta for one `DepthDecoder` layer's dormant SwiGLU neurons (`r + 1` rows/cols).
#[derive(Clone, Debug)]
pub struct DepthLayerPatch {
    pub layer_idx: usize,
    pub gamma: f32,
    /// Indices in `0..intermediate_size`, length `k = rank + 1`, all distinct.
    pub neuron_indices: Vec<usize>,
    /// Row-major `[k, hidden_size]` replacement rows for `feed_forward.w1.weight`.
    pub w1_rows: Vec<f32>,
    /// Row-major `[k, hidden_size]` replacement rows for `feed_forward.w3.weight`.
    pub w3_rows: Vec<f32>,
    /// Row-major `[hidden_size, k]` replacement columns for `feed_forward.w2.weight`.
    pub w2_cols: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct DepthInplacePatch {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub layers: Vec<DepthLayerPatch>,
    pub metadata: serde_json::Value,
}

impl DepthInplacePatch {
    pub fn validate(&self) -> Result<()> {
        let invalid = |msg: &str| Error::Checkpoint(format!("depth inplace patch: {msg}"));
        if self.hidden_size == 0 || self.intermediate_size == 0 || self.num_layers == 0 {
            return Err(invalid("invalid depth decoder dimensions"));
        }
        let mut seen_layers = HashSet::new();
        for lp in &self.layers {
            if lp.layer_idx >= self.num_layers || !seen_layers.insert(lp.layer_idx) {
                return Err(invalid("invalid or duplicate depth layer index"));
            }
            if !lp.gamma.is_finite() {
                return Err(invalid("non-finite gamma"));
            }
            let k = lp.neuron_indices.len();
            if k == 0 || k > self.intermediate_size {
                return Err(invalid("invalid neuron count"));
            }
            let mut seen_n = HashSet::with_capacity(k);
            for &ni in &lp.neuron_indices {
                if ni >= self.intermediate_size || !seen_n.insert(ni) {
                    return Err(invalid("neuron index out of range or duplicated"));
                }
            }
            let kh = k
                .checked_mul(self.hidden_size)
                .ok_or_else(|| invalid("size overflow"))?;
            if lp.w1_rows.len() != kh || lp.w3_rows.len() != kh || lp.w2_cols.len() != kh {
                return Err(invalid("replacement tensor length mismatch"));
            }
            if lp
                .w1_rows
                .iter()
                .chain(&lp.w3_rows)
                .chain(&lp.w2_cols)
                .any(|v| !v.is_finite())
            {
                return Err(invalid("non-finite replacement weights"));
            }
        }
        Ok(())
    }

    pub fn save(&self, dir: &Path) -> Result<DepthPatchConfig> {
        self.validate()?;
        let h = self.hidden_size;
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut metas = Vec::with_capacity(self.layers.len());
        for lp in &self.layers {
            let k = lp.neuron_indices.len();
            let p = format!("depth.{}", lp.layer_idx);
            owned.insert(
                format!("{p}.w1_rows"),
                (vec![k, h], f32_slice_as_le_bytes(&lp.w1_rows)),
            );
            owned.insert(
                format!("{p}.w3_rows"),
                (vec![k, h], f32_slice_as_le_bytes(&lp.w3_rows)),
            );
            owned.insert(
                format!("{p}.w2_cols"),
                (vec![h, k], f32_slice_as_le_bytes(&lp.w2_cols)),
            );
            metas.push(DepthPatchLayerMeta {
                layer_idx: lp.layer_idx,
                gamma: lp.gamma,
                neuron_indices: lp.neuron_indices.clone(),
            });
        }
        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, (shape, bytes)) in &owned {
            let view = TensorView::new(SafeDtype::F32, shape.clone(), bytes)
                .map_err(|e| Error::Checkpoint(format!("depth patch view {name}: {e}")))?;
            views.insert(name.clone(), view);
        }
        let st_bytes = safetensors::serialize(&views, None)
            .map_err(|e| Error::Checkpoint(format!("serialize depth_patch.safetensors: {e}")))?;
        let sha = sha256_hex(&st_bytes);
        let cfg = DepthPatchConfig {
            format: DEPTH_PATCH_FORMAT_NAME.into(),
            version: DEPTH_PATCH_FORMAT_VERSION,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_layers: self.num_layers,
            layers: metas,
            weights_file: default_depth_weights_file(),
            weights_sha256: sha,
            metadata: self.metadata.clone(),
        };
        fs::create_dir_all(dir)?;
        atomic_write_bytes(&dir.join(&cfg.weights_file), &st_bytes)?;
        atomic_write_bytes(
            &dir.join("depth_patch_config.json"),
            &serde_json::to_vec_pretty(&cfg)?,
        )?;
        Ok(cfg)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_bytes = read_bounded_regular(
            &dir.join("depth_patch_config.json"),
            MAX_CONFIG_BYTES,
            "depth patch config",
        )?;
        let cfg: DepthPatchConfig = serde_json::from_slice(&cfg_bytes)?;
        if cfg.format != DEPTH_PATCH_FORMAT_NAME || cfg.version != DEPTH_PATCH_FORMAT_VERSION {
            return Err(Error::Checkpoint(
                "unsupported depth inplace patch format or version".into(),
            ));
        }
        if !is_safe_filename(&cfg.weights_file) || !is_hex_sha256(&cfg.weights_sha256) {
            return Err(Error::Checkpoint(
                "invalid depth patch weights filename or digest".into(),
            ));
        }
        let st_bytes = read_bounded_regular(
            &dir.join(&cfg.weights_file),
            MAX_WEIGHTS_BYTES,
            "depth patch weights",
        )?;
        let actual_sha = sha256_hex(&st_bytes);
        if actual_sha != cfg.weights_sha256 {
            return Err(Error::Checkpoint(format!(
                "depth patch SHA-256 mismatch: expected {}, got {}",
                cfg.weights_sha256, actual_sha
            )));
        }
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| Error::Checkpoint(format!("parse depth patch safetensors: {e}")))?;
        let h = cfg.hidden_size;
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for lm in cfg.layers {
            let k = lm.neuron_indices.len();
            let p = format!("depth.{}", lm.layer_idx);
            layers.push(DepthLayerPatch {
                layer_idx: lm.layer_idx,
                gamma: lm.gamma,
                neuron_indices: lm.neuron_indices,
                w1_rows: read_f32_tensor(&st, &format!("{p}.w1_rows"), &[k, h])?,
                w3_rows: read_f32_tensor(&st, &format!("{p}.w3_rows"), &[k, h])?,
                w2_cols: read_f32_tensor(&st, &format!("{p}.w2_cols"), &[h, k])?,
            });
        }
        let patch = Self {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_layers: cfg.num_layers,
            layers,
            metadata: cfg.metadata,
        };
        patch.validate()?;
        Ok(patch)
    }
}

fn encode_f32_as_dtype(value: f32, dtype: SafeDtype, dst: &mut [u8]) -> Result<()> {
    match dtype {
        SafeDtype::F32 => dst.copy_from_slice(&value.to_le_bytes()),
        SafeDtype::F16 => dst.copy_from_slice(&f16::from_f32(value).to_le_bytes()),
        SafeDtype::BF16 => dst.copy_from_slice(&bf16::from_f32(value).to_le_bytes()),
        other => {
            return Err(Error::Checkpoint(format!(
                "unsupported safetensors dtype {other:?} for in-place depth export"
            )));
        }
    }
    Ok(())
}

/// Materialize a standalone standard `LFM3-Omni-2B` checkpoint directory by applying
/// `DepthInplacePatch` directly into `model.safetensors` (zero hooks, zero extra FLOPs).
pub fn export_standalone_depth_checkpoint(
    base_model_dir: &Path,
    patch: &DepthInplacePatch,
    out_dir: &Path,
) -> Result<()> {
    patch.validate()?;
    let base_st_path = base_model_dir.join("model.safetensors");
    if !base_st_path.is_file() {
        return Err(Error::Checkpoint(format!(
            "standalone export expects single-file model.safetensors in {}",
            base_model_dir.display()
        )));
    }
    fs::create_dir_all(out_dir)?;

    // Copy metadata files and symlink audio_tokenizer to avoid duplicating untouched assets.
    for entry in fs::read_dir(base_model_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "model.safetensors" || name_str == "__pycache__" || name_str.starts_with('.')
        {
            continue;
        }
        let src = entry.path();
        let dst = out_dir.join(&name);
        if dst.exists() || dst.symlink_metadata().is_ok() {
            if dst.is_dir() && !dst.symlink_metadata()?.file_type().is_symlink() {
                fs::remove_dir_all(&dst)?;
            } else {
                fs::remove_file(&dst)?;
            }
        }
        if src.is_dir() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(src.canonicalize()?, &dst)?;
            #[cfg(not(unix))]
            return Err(Error::Checkpoint(
                "directory copy fallback not implemented on non-unix".into(),
            ));
        } else if src.is_file() {
            fs::copy(&src, &dst)?;
        }
    }

    let raw_bytes = fs::read(&base_st_path)?;
    let st = SafeTensors::deserialize(&raw_bytes)
        .map_err(|e| Error::Checkpoint(format!("parse base model.safetensors: {e}")))?;

    let mut patch_map: HashMap<usize, &DepthLayerPatch> = HashMap::new();
    for lp in &patch.layers {
        patch_map.insert(lp.layer_idx, lp);
    }

    let mut modified_buffers: HashMap<String, (SafeDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
    for (&l_idx, lp) in &patch_map {
        let prefix = format!("model.depth_decoder.model.layers.{l_idx}.feed_forward");
        let h = patch.hidden_size;
        let inter = patch.intermediate_size;
        let k = lp.neuron_indices.len();

        // Patch w1 and w3: shape [inter, h], replace rows neuron_indices[j]
        for (suffix, rows_data) in [("w1.weight", &lp.w1_rows), ("w3.weight", &lp.w3_rows)] {
            let tname = format!("{prefix}.{suffix}");
            let view = st
                .tensor(&tname)
                .map_err(|e| Error::Checkpoint(format!("missing {tname}: {e}")))?;
            if view.shape() != [inter, h] {
                return Err(Error::Checkpoint(format!(
                    "{tname} shape {:?} != [{inter}, {h}]",
                    view.shape()
                )));
            }
            let dt = view.dtype();
            let elem_bytes = dt.bitsize() / 8;
            let mut buf = view.data().to_vec();
            for (j, &row_idx) in lp.neuron_indices.iter().enumerate() {
                for col in 0..h {
                    let off = (row_idx * h + col) * elem_bytes;
                    encode_f32_as_dtype(
                        rows_data[j * h + col],
                        dt,
                        &mut buf[off..off + elem_bytes],
                    )?;
                }
            }
            modified_buffers.insert(tname, (dt, vec![inter, h], buf));
        }

        // Patch w2: shape [h, inter], replace columns neuron_indices[j]
        let tname = format!("{prefix}.w2.weight");
        let view = st
            .tensor(&tname)
            .map_err(|e| Error::Checkpoint(format!("missing {tname}: {e}")))?;
        if view.shape() != [h, inter] {
            return Err(Error::Checkpoint(format!(
                "{tname} shape {:?} != [{h}, {inter}]",
                view.shape()
            )));
        }
        let dt = view.dtype();
        let elem_bytes = dt.bitsize() / 8;
        let mut buf = view.data().to_vec();
        for row in 0..h {
            for (j, &col_idx) in lp.neuron_indices.iter().enumerate() {
                let off = (row * inter + col_idx) * elem_bytes;
                encode_f32_as_dtype(lp.w2_cols[row * k + j], dt, &mut buf[off..off + elem_bytes])?;
            }
        }
        modified_buffers.insert(tname, (dt, vec![h, inter], buf));
    }

    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for name in st.names() {
        if let Some((dt, shape, buf)) = modified_buffers.get(name) {
            let view = TensorView::new(*dt, shape.clone(), buf)
                .map_err(|e| Error::Checkpoint(format!("export view {name}: {e}")))?;
            views.insert(name.to_string(), view);
        } else {
            let orig = st
                .tensor(name)
                .map_err(|e| Error::Checkpoint(format!("orig view {name}: {e}")))?;
            let view = TensorView::new(orig.dtype(), orig.shape().to_vec(), orig.data())
                .map_err(|e| Error::Checkpoint(format!("clone view {name}: {e}")))?;
            views.insert(name.to_string(), view);
        }
    }

    let out_st_path = out_dir.join("model.safetensors");
    let temp = tempfile::NamedTempFile::new_in(out_dir)?;
    safetensors::serialize_to_file(&views, None, temp.path())
        .map_err(|e| Error::Checkpoint(format!("write standalone model.safetensors: {e}")))?;
    temp.persist(&out_st_path).map_err(|e| Error::Io(e.error))?;
    Ok(())
}

/// Captured per-step MLP input & residual gap from a paired Student/Teacher forward pass.
#[derive(Clone, Debug)]
pub struct ReGapPairCapture {
    pub stream_len: usize,
    pub tail_len: usize,
    /// `step_idx -> flattened [stream_len, hidden]` FP32 MLP input (`ffn_norm` output on hybrid path).
    pub mlpin_by_step: HashMap<usize, Vec<f32>>,
    /// `step_idx -> flattened [stream_len, hidden]` FP32 telescopic residual gap `h_t - h_hyb_out`.
    pub gap_by_step: HashMap<usize, Vec<f32>>,
    /// Optional exactness diagnostics when `check_exactness = true`.
    pub exact_max_abs_diff: Option<f32>,
}

/// Captured per-step MLP input & 3-class route labels (`0=ctx, 1=routed, 2=unrouted`) for key fitting.
#[derive(Clone, Debug)]
pub struct RouteKeyCapture {
    pub total_tokens: usize,
    /// Class per token (`0 = context`, `1 = routed_stream`, `2 = unrouted_protection`).
    pub classes: Vec<u8>,
    /// `step_idx -> flattened [total_tokens, hidden]` FP32 MLP input (`ffn_norm` output).
    pub mlpin_by_step: HashMap<usize, Vec<f32>>,
}
