//! Zero-initialized external Loop adapter (`loop-lfm3-v1`) for LFM3 recurrent depth.
//!
//! Implements the cross-language adapter contract in `docs/adr/0008-looplfm3-recurrent-adapter.md`:
//! - Strict manifest + SHA-256 + tensor-finiteness validation on load.
//! - FP32 internal math for `WorkspaceEntry`, `CrossPassMixer`, pass-conditioned `LoopLoRA`,
//!   and `LoopCD-Hidden`, rounded once to the activation dtype at module boundaries.
use crate::config::TextConfig;
use burn::tensor::{FloatDType, Tensor, backend::Backend};
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{self, Linear},
    weights::{WeightSource, Weights},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Component, Path},
};

pub const FORMAT_NAME: &str = "loop-lfm3-v1";
pub const FORMAT_VERSION: u32 = 1;
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_WEIGHTS_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LoopCdRef {
    Prev,
    First,
}

/// Inference-time controls for an installed loop adapter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopRuntimeOptions {
    pub depth: usize,
    pub cd_omega: f32,
    pub cd_ref: LoopCdRef,
    pub anchor_only: bool,
}
impl LoopRuntimeOptions {
    pub fn validate(&self) -> Result<()> {
        if self.depth == 0 {
            return Err(Error::Config("loop depth must be at least 1".into()));
        }
        if !self.cd_omega.is_finite() {
            return Err(Error::Config("loop_cd_omega must be finite".into()));
        }
        Ok(())
    }
}

/// Manifest stored in `loop_config.json` alongside the adapter safetensors file.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LoopAdapterConfig {
    pub format: String,
    pub version: u32,
    pub base_model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub default_passes: usize,
    pub max_trained_passes: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    pub use_cross_pass_mixer: bool,
    pub per_pass_conditioning: bool,
    pub core_lora_rank: usize,
    pub core_lora_alpha: f32,
    pub coda_lora_rank: usize,
    pub coda_lora_alpha: f32,
    pub coda_lora_layers: usize,
    #[serde(default = "default_lora_targets")]
    pub lora_targets: String,
    pub norm_eps: f64,
    #[serde(default)]
    pub default_cd_omega: f32,
    #[serde(default = "default_cd_ref")]
    pub default_cd_ref: LoopCdRef,
    #[serde(default = "default_weights_file")]
    pub weights_file: String,
    pub weights_sha256: String,
}
fn default_lora_targets() -> String {
    "all_linear".into()
}
fn default_cd_ref() -> LoopCdRef {
    LoopCdRef::Prev
}
fn default_weights_file() -> String {
    "adapter.safetensors".into()
}

impl LoopAdapterConfig {
    pub fn default_runtime(&self) -> LoopRuntimeOptions {
        LoopRuntimeOptions {
            depth: self.default_passes,
            cd_omega: self.default_cd_omega,
            cd_ref: self.default_cd_ref,
            anchor_only: false,
        }
    }
    pub fn max_extra_passes(&self) -> usize {
        if self.per_pass_conditioning {
            self.max_trained_passes.saturating_sub(1)
        } else {
            0
        }
    }
    pub fn validate(&self, text: &TextConfig) -> Result<()> {
        let invalid = |msg: &str| Error::Checkpoint(format!("loop adapter: {msg}"));
        if self.format != FORMAT_NAME || self.version != FORMAT_VERSION {
            return Err(invalid("unsupported format or version"));
        }
        if self.base_model_type != "lfm3_omni" {
            return Err(invalid("unexpected base_model_type"));
        }
        if self.hidden_size != text.hidden_size
            || self.intermediate_size != text.intermediate_size
            || self.num_hidden_layers != text.num_hidden_layers
        {
            return Err(invalid("dimensions do not match loaded LFM3 text backbone"));
        }
        if self.core_start == 0
            || self.core_start >= self.core_end
            || self.core_end >= self.num_hidden_layers
        {
            return Err(invalid("invalid core_start..core_end bounds"));
        }
        if self.max_trained_passes < 2 || self.default_passes == 0 {
            return Err(invalid("invalid trained or default pass count"));
        }
        if self.entry_rank == 0 || self.entry_rank > self.hidden_size {
            return Err(invalid("invalid entry_rank"));
        }
        if self.use_cross_pass_mixer && (self.mixer_rank == 0 || self.mixer_rank > self.hidden_size)
        {
            return Err(invalid("invalid mixer_rank"));
        }
        if self.core_lora_rank > self.hidden_size
            || self.coda_lora_rank > self.hidden_size
            || !self.core_lora_alpha.is_finite()
            || !self.coda_lora_alpha.is_finite()
        {
            return Err(invalid("invalid LoRA rank or alpha"));
        }
        if self.coda_lora_layers > self.num_hidden_layers - self.core_end {
            return Err(invalid("coda_lora_layers exceeds coda length"));
        }
        if self.lora_targets != "all_linear" {
            return Err(invalid("unsupported lora_targets"));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 || !self.default_cd_omega.is_finite()
        {
            return Err(invalid("invalid norm_eps or default_cd_omega"));
        }
        if !is_safe_filename(&self.weights_file) {
            return Err(invalid("invalid weights_file path"));
        }
        if self.weights_sha256.len() != 64
            || !self
                .weights_sha256
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        {
            return Err(invalid("invalid weights_sha256 digest"));
        }
        Ok(())
    }
}

fn is_safe_filename(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let path = Path::new(name);
    let mut components = path.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn read_bounded_regular(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return Err(Error::Checkpoint(format!(
            "loop adapter file missing, non-regular or oversized: {}",
            path.display()
        )));
    }
    Ok(fs::read(path)?)
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_finite_f32<B: Backend, const D: usize>(
    w: &impl WeightSource<B>,
    name: &str,
    shape: [usize; D],
    device: &B::Device,
) -> Result<Tensor<B, D>> {
    let tensor = w.tensor(name, shape, Precision::F32, device)?;
    let values = tensor
        .clone()
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| Error::Checkpoint(format!("loop adapter tensor readback {name}: {e}")))?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Checkpoint(format!(
            "non-finite value in loop adapter tensor {name}"
        )));
    }
    Ok(tensor)
}

fn rms_fp32<B: Backend>(x: &Tensor<B, 3>, eps: f64) -> Tensor<B, 3> {
    (x.clone().square().mean_dim(2) + eps).sqrt()
}

fn rms_norm_fp32<B: Backend>(x: Tensor<B, 3>, weight: &Tensor<B, 1>, eps: f64) -> Tensor<B, 3> {
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    if let Some(out) = crate::metal_ops::try_rms_norm_f16(&x, weight, eps as f32, FloatDType::F32) {
        return out;
    }
    let xf = x.cast(FloatDType::F32);
    let inv = rms_fp32(&xf, eps).recip();
    (xf * inv) * weight.clone().unsqueeze::<3>()
}

/// LoopCD-Hidden: extrapolate `final_state` away from `ref_state` and match per-token RMS in FP32.
pub(crate) fn loop_cd_hidden<B: Backend>(
    final_state: Tensor<B, 3>,
    ref_state: Tensor<B, 3>,
    omega: f32,
    eps: f64,
) -> Tensor<B, 3> {
    if omega == 0.0 {
        return final_state;
    }
    let out_dtype = tensor::dtype(&final_state);
    let mf = final_state.cast(FloatDType::F32);
    let rf = ref_state.cast(FloatDType::F32);
    let pushed = mf.clone() + (mf.clone() - rf) * omega;
    let scale = rms_fp32(&mf, eps) / rms_fp32(&pushed, eps);
    (pushed * scale).cast(out_dtype)
}

pub(crate) struct LoopLoRA<B: Backend> {
    a: Linear<B>,
    b: Linear<B>,
    scale: f32,
    pass_delta: Option<Tensor<B, 2>>,
    rem_delta: Option<Tensor<B, 2>>,
    max_extra: usize,
}
impl<B: Backend> LoopLoRA<B> {
    fn load(
        w: &impl WeightSource<B>,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        max_extra: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let a_w = load_finite_f32(w, &format!("{prefix}.lora_a"), [rank, in_dim], device)?;
        let b_w = load_finite_f32(w, &format!("{prefix}.lora_b"), [out_dim, rank], device)?;
        let (pass_delta, rem_delta) = if max_extra > 0 {
            (
                Some(load_finite_f32(
                    w,
                    &format!("{prefix}.pass_delta"),
                    [max_extra, rank],
                    device,
                )?),
                Some(load_finite_f32(
                    w,
                    &format!("{prefix}.rem_delta"),
                    [max_extra, rank],
                    device,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            a: Linear::from_parts(a_w, None),
            b: Linear::from_parts(b_w, None),
            scale: alpha / rank as f32,
            pass_delta,
            rem_delta,
            max_extra,
        })
    }

    pub(crate) fn merged_delta_out_in(&self, pass_ctx: Option<(usize, usize)>) -> Tensor<B, 2> {
        // Linear::weight() has shape [in_dim, out_dim]; transpose back to checkpoint [out_dim, in_dim].
        let a_w = self.a.weight().clone().transpose().cast(FloatDType::F32); // [rank, in_dim]
        let b_w = self.b.weight().clone().transpose().cast(FloatDType::F32); // [out_dim, rank]
        let scaled_a = if let (Some(pd), Some(rd), Some((p_idx, rem_idx))) =
            (&self.pass_delta, &self.rem_delta, pass_ctx)
        {
            let cap = self.max_extra - 1;
            let pi = p_idx.min(cap);
            let ri = rem_idx.min(cap);
            let r = pd.dims()[1];
            let p_row = pd.clone().slice([pi..pi + 1, 0..r]);
            let r_row = rd.clone().slice([ri..ri + 1, 0..r]);
            let gate = (p_row + r_row + 1.0).transpose(); // [rank, 1]
            a_w * gate * self.scale
        } else {
            a_w * self.scale
        };
        b_w.matmul(scaled_a) // [out_dim, in_dim] FP32
    }

    pub(crate) fn apply(
        &self,
        input: Tensor<B, 3>,
        base: Tensor<B, 3>,
        pass_ctx: Option<(usize, usize)>,
    ) -> Tensor<B, 3> {
        let out_dtype = tensor::dtype(&base);
        let mut h = self.a.forward(input.cast(FloatDType::F32));
        if let (Some(pd), Some(rd), Some((p_idx, rem_idx))) =
            (&self.pass_delta, &self.rem_delta, pass_ctx)
        {
            let cap = self.max_extra - 1;
            let pi = p_idx.min(cap);
            let ri = rem_idx.min(cap);
            let r = pd.dims()[1];
            let p_row = pd.clone().slice([pi..pi + 1, 0..r]);
            let r_row = rd.clone().slice([ri..ri + 1, 0..r]);
            let gate = (p_row + r_row + 1.0).unsqueeze_dim::<3>(0);
            h = h * gate;
        }
        let delta = self.b.forward(h) * self.scale;
        base + delta.cast(out_dtype)
    }
}

pub(crate) struct LayerLoopLoRA<B: Backend> {
    pub(crate) conv_in: Option<LoopLoRA<B>>,
    pub(crate) conv_out: Option<LoopLoRA<B>>,
    pub(crate) q_proj: Option<LoopLoRA<B>>,
    pub(crate) k_proj: Option<LoopLoRA<B>>,
    pub(crate) v_proj: Option<LoopLoRA<B>>,
    pub(crate) o_proj: Option<LoopLoRA<B>>,
    pub(crate) w1: Option<LoopLoRA<B>>,
    pub(crate) w2: Option<LoopLoRA<B>>,
    pub(crate) w3: Option<LoopLoRA<B>>,
}
impl<B: Backend> LayerLoopLoRA<B> {
    fn empty() -> Self {
        Self {
            conv_in: None,
            conv_out: None,
            q_proj: None,
            k_proj: None,
            v_proj: None,
            o_proj: None,
            w1: None,
            w2: None,
            w3: None,
        }
    }

    fn load(
        w: &impl WeightSource<B>,
        prefix: &str,
        text: &TextConfig,
        layer_idx: usize,
        rank: usize,
        alpha: f32,
        max_extra: usize,
        device: &B::Device,
    ) -> Result<Self> {
        if rank == 0 {
            return Ok(Self::empty());
        }
        let h = text.hidden_size;
        let m = text.intermediate_size;
        let q_width = text.num_attention_heads * text.head_dim;
        let kv_width = text.num_key_value_heads * text.head_dim;
        let is_conv = text.layer_types[layer_idx] == "conv";

        let mut layer = Self::empty();
        if is_conv {
            layer.conv_in = Some(LoopLoRA::load(
                w,
                &format!("{prefix}.conv.in_proj"),
                h,
                3 * h,
                rank,
                alpha,
                max_extra,
                device,
            )?);
            layer.conv_out = Some(LoopLoRA::load(
                w,
                &format!("{prefix}.conv.out_proj"),
                h,
                h,
                rank,
                alpha,
                max_extra,
                device,
            )?);
        } else {
            layer.q_proj = Some(LoopLoRA::load(
                w,
                &format!("{prefix}.self_attn.q_proj"),
                h,
                q_width,
                rank,
                alpha,
                max_extra,
                device,
            )?);
            layer.k_proj = Some(LoopLoRA::load(
                w,
                &format!("{prefix}.self_attn.k_proj"),
                h,
                kv_width,
                rank,
                alpha,
                max_extra,
                device,
            )?);
            layer.v_proj = Some(LoopLoRA::load(
                w,
                &format!("{prefix}.self_attn.v_proj"),
                h,
                kv_width,
                rank,
                alpha,
                max_extra,
                device,
            )?);
            layer.o_proj = Some(LoopLoRA::load(
                w,
                &format!("{prefix}.self_attn.o_proj"),
                q_width,
                h,
                rank,
                alpha,
                max_extra,
                device,
            )?);
        }
        layer.w1 = Some(LoopLoRA::load(
            w,
            &format!("{prefix}.feed_forward.w1"),
            h,
            m,
            rank,
            alpha,
            max_extra,
            device,
        )?);
        layer.w2 = Some(LoopLoRA::load(
            w,
            &format!("{prefix}.feed_forward.w2"),
            m,
            h,
            rank,
            alpha,
            max_extra,
            device,
        )?);
        layer.w3 = Some(LoopLoRA::load(
            w,
            &format!("{prefix}.feed_forward.w3"),
            h,
            m,
            rank,
            alpha,
            max_extra,
            device,
        )?);
        Ok(layer)
    }
}

pub(crate) struct WorkspaceEntry<B: Backend> {
    norm_s: Tensor<B, 1>,
    norm_a: Tensor<B, 1>,
    entry_a: Linear<B>,
    entry_b: Linear<B>,
    g_state_tanh_base: Tensor<B, 3>,
    g_mix_base: Tensor<B, 3>,
    precomputed: Vec<(Tensor<B, 3>, Tensor<B, 3>)>,
    max_extra: usize,
    eps: f64,
}
impl<B: Backend> WorkspaceEntry<B> {
    fn load(w: &impl WeightSource<B>, cfg: &LoopAdapterConfig, device: &B::Device) -> Result<Self> {
        let h = cfg.hidden_size;
        let r = cfg.entry_rank;
        let max_extra = cfg.max_extra_passes();
        let norm_s = load_finite_f32(w, "workspace_entry.norm_s.weight", [h], device)?;
        let norm_a = load_finite_f32(w, "workspace_entry.norm_a.weight", [h], device)?;
        let entry_a = Linear::from_parts(
            load_finite_f32(w, "workspace_entry.entry_a", [r, 2 * h], device)?,
            None,
        );
        let entry_b = Linear::from_parts(
            load_finite_f32(w, "workspace_entry.entry_b", [h, r], device)?,
            None,
        );
        let g_state_base = load_finite_f32(w, "workspace_entry.g_state_base", [h], device)?;
        let g_mix_base = load_finite_f32(w, "workspace_entry.g_mix_base", [h], device)?;
        let gs0 = g_state_base.unsqueeze::<3>();
        let gm0 = g_mix_base.unsqueeze::<3>();
        let mut precomputed = Vec::new();
        if max_extra > 0 {
            let gsp = load_finite_f32(w, "workspace_entry.g_state_pass", [max_extra, h], device)?;
            let gsr = load_finite_f32(w, "workspace_entry.g_state_rem", [max_extra, h], device)?;
            let gmp = load_finite_f32(w, "workspace_entry.g_mix_pass", [max_extra, h], device)?;
            let gmr = load_finite_f32(w, "workspace_entry.g_mix_rem", [max_extra, h], device)?;
            precomputed.reserve(max_extra * max_extra);
            for pi in 0..max_extra {
                let gsp_row = gsp.clone().slice([pi..pi + 1, 0..h]).unsqueeze_dim::<3>(0);
                let gmp_row = gmp.clone().slice([pi..pi + 1, 0..h]).unsqueeze_dim::<3>(0);
                for ri in 0..max_extra {
                    let gs = gs0.clone()
                        + gsp_row.clone()
                        + gsr.clone().slice([ri..ri + 1, 0..h]).unsqueeze_dim::<3>(0);
                    let gm = gm0.clone()
                        + gmp_row.clone()
                        + gmr.clone().slice([ri..ri + 1, 0..h]).unsqueeze_dim::<3>(0);
                    precomputed.push((gs.tanh(), gm));
                }
            }
        }
        Ok(Self {
            norm_s,
            norm_a,
            entry_a,
            entry_b,
            g_state_tanh_base: gs0.tanh(),
            g_mix_base: gm0,
            precomputed,
            max_extra,
            eps: cfg.norm_eps,
        })
    }

    pub(crate) fn forward(
        &self,
        anchor: &Tensor<B, 3>,
        s_prev: &Tensor<B, 3>,
        p_idx: usize,
        rem_idx: usize,
        anchor_only: bool,
    ) -> Tensor<B, 3> {
        let out_dtype = tensor::dtype(anchor);
        let af = anchor.clone().cast(FloatDType::F32);
        let ns = rms_norm_fp32(s_prev.clone(), &self.norm_s, self.eps);
        let na = rms_norm_fp32(anchor.clone(), &self.norm_a, self.eps);
        let s_hat = ns.clone() * (rms_fp32(&af, self.eps) / rms_fp32(&ns, self.eps));

        let pair = if anchor_only {
            Tensor::cat(vec![Tensor::zeros_like(&ns), na], 2)
        } else {
            Tensor::cat(vec![ns, na], 2)
        };
        let delta = self.entry_b.forward(self.entry_a.forward(pair));

        let (gs_tanh, gm) = if self.max_extra > 0 {
            let cap = self.max_extra - 1;
            let pi = p_idx.min(cap);
            let ri = rem_idx.min(cap);
            let (gs, gm) = &self.precomputed[pi * self.max_extra + ri];
            (gs.clone(), gm.clone())
        } else {
            (self.g_state_tanh_base.clone(), self.g_mix_base.clone())
        };

        let out = if anchor_only {
            af + gm * delta
        } else {
            af.clone() + gs_tanh * (s_hat - af) + gm * delta
        };
        out.cast(out_dtype)
    }
}

pub(crate) struct CrossPassMixer<B: Backend> {
    norm: Tensor<B, 1>,
    mix_a: Linear<B>,
    mix_b: Linear<B>,
    gamma_base: Tensor<B, 3>,
    delta_kappa_base: Tensor<B, 3>,
    precomputed: Vec<(Tensor<B, 3>, Tensor<B, 3>)>,
    max_extra: usize,
    eps: f64,
}
impl<B: Backend> CrossPassMixer<B> {
    fn load(
        w: &impl WeightSource<B>,
        layer_idx: usize,
        cfg: &LoopAdapterConfig,
        device: &B::Device,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let r = cfg.mixer_rank;
        let max_extra = cfg.max_extra_passes();
        let pfx = format!("core.layers.{layer_idx}.mixer");
        let norm = load_finite_f32(w, &format!("{pfx}.norm.weight"), [h], device)?;
        let mix_a = Linear::from_parts(
            load_finite_f32(w, &format!("{pfx}.mix_a"), [r, h], device)?,
            None,
        );
        let mix_b = Linear::from_parts(
            load_finite_f32(w, &format!("{pfx}.mix_b"), [h, r], device)?,
            None,
        );
        let gamma = load_finite_f32(w, &format!("{pfx}.gamma"), [h], device)?;
        let delta_kappa = load_finite_f32(w, &format!("{pfx}.delta_kappa"), [h], device)?;
        let g0 = gamma.unsqueeze::<3>();
        let dk0 = delta_kappa.unsqueeze::<3>();
        let mut precomputed = Vec::new();
        if max_extra > 0 {
            let gp = load_finite_f32(w, &format!("{pfx}.gamma_pass"), [max_extra, h], device)?;
            let gr = load_finite_f32(w, &format!("{pfx}.gamma_rem"), [max_extra, h], device)?;
            let dp = load_finite_f32(w, &format!("{pfx}.dkappa_pass"), [max_extra, h], device)?;
            let dr = load_finite_f32(w, &format!("{pfx}.dkappa_rem"), [max_extra, h], device)?;
            precomputed.reserve(max_extra * max_extra);
            for pi in 0..max_extra {
                let gp_row = gp.clone().slice([pi..pi + 1, 0..h]).unsqueeze_dim::<3>(0);
                let dp_row = dp.clone().slice([pi..pi + 1, 0..h]).unsqueeze_dim::<3>(0);
                for ri in 0..max_extra {
                    let g = g0.clone()
                        + gp_row.clone()
                        + gr.clone().slice([ri..ri + 1, 0..h]).unsqueeze_dim::<3>(0);
                    let dk = dk0.clone()
                        + dp_row.clone()
                        + dr.clone().slice([ri..ri + 1, 0..h]).unsqueeze_dim::<3>(0);
                    precomputed.push((g, dk));
                }
            }
        }
        Ok(Self {
            norm,
            mix_a,
            mix_b,
            gamma_base: g0,
            delta_kappa_base: dk0,
            precomputed,
            max_extra,
            eps: cfg.norm_eps,
        })
    }

    pub(crate) fn forward(
        &self,
        x: Tensor<B, 3>,
        m_prev: &Tensor<B, 3>,
        p_idx: usize,
        rem_idx: usize,
        anchor_only: bool,
    ) -> Tensor<B, 3> {
        let out_dtype = tensor::dtype(&x);
        let xf = x.cast(FloatDType::F32);
        let (g, dk) = if self.max_extra > 0 {
            let cap = self.max_extra - 1;
            let pi = p_idx.min(cap);
            let ri = rem_idx.min(cap);
            let (g, dk) = &self.precomputed[pi * self.max_extra + ri];
            (g.clone(), dk.clone())
        } else {
            (self.gamma_base.clone(), self.delta_kappa_base.clone())
        };

        let out = if anchor_only {
            xf.clone() + dk * xf
        } else {
            let u = rms_norm_fp32(m_prev.clone(), &self.norm, self.eps);
            let delta = self.mix_b.forward(self.mix_a.forward(u));
            xf.clone() + dk * xf + g * delta
        };
        out.cast(out_dtype)
    }
}

/// Device-resident validated Loop adapter ready to attach to `TextModel`.
pub struct LoadedLoopAdapter<B: Backend> {
    pub(crate) config: LoopAdapterConfig,
    pub(crate) runtime: LoopRuntimeOptions,
    pub(crate) workspace_entry: WorkspaceEntry<B>,
    pub(crate) core_mixers: Vec<CrossPassMixer<B>>,
    pub(crate) core_loras: Vec<LayerLoopLoRA<B>>,
    pub(crate) coda_loras: Vec<Option<LayerLoopLoRA<B>>>,
}
impl<B: Backend> LoadedLoopAdapter<B> {
    pub fn load(
        directory: &Path,
        text_config: &TextConfig,
        runtime_override: Option<LoopRuntimeOptions>,
        device: &B::Device,
    ) -> Result<Self> {
        let cfg_bytes =
            read_bounded_regular(&directory.join("loop_config.json"), MAX_CONFIG_BYTES)?;
        let config: LoopAdapterConfig = serde_json::from_slice(&cfg_bytes)?;
        config.validate(text_config)?;

        let runtime = runtime_override.unwrap_or_else(|| config.default_runtime());
        runtime.validate()?;

        let weights_path = directory.join(&config.weights_file);
        let weights_bytes = read_bounded_regular(&weights_path, MAX_WEIGHTS_BYTES)?;
        if sha256_hex(&weights_bytes) != config.weights_sha256 {
            return Err(Error::Checkpoint(
                "loop adapter weights SHA-256 mismatch".into(),
            ));
        }
        let weights = Weights::from_bytes(vec![weights_bytes])?;
        Self::from_weights(&weights, config, text_config, runtime, device)
    }

    /// Load a Loop adapter bundled inside a standalone checkpoint directory.
    /// When `loop_config.json` sets `weights_file = "model.safetensors"`, reads the loop tensors
    /// directly from the already-opened base `weights` handle (single unified safetensors file);
    /// otherwise loads and SHA-256-verifies the separate adapter file in `directory`.
    pub fn load_embedded(
        directory: &Path,
        weights: &impl WeightSource<B>,
        text_config: &TextConfig,
        runtime_override: Option<LoopRuntimeOptions>,
        device: &B::Device,
    ) -> Result<Self> {
        let cfg_bytes =
            read_bounded_regular(&directory.join("loop_config.json"), MAX_CONFIG_BYTES)?;
        let config: LoopAdapterConfig = serde_json::from_slice(&cfg_bytes)?;
        config.validate(text_config)?;

        let runtime = runtime_override.unwrap_or_else(|| config.default_runtime());
        runtime.validate()?;

        if config.weights_file == "model.safetensors" {
            Self::from_weights(weights, config, text_config, runtime, device)
        } else {
            Self::load(directory, text_config, runtime_override, device)
        }
    }

    pub fn from_weights(
        weights: &impl WeightSource<B>,
        config: LoopAdapterConfig,
        text_config: &TextConfig,
        runtime: LoopRuntimeOptions,
        device: &B::Device,
    ) -> Result<Self> {
        config.validate(text_config)?;
        runtime.validate()?;

        let max_extra = config.max_extra_passes();
        let workspace_entry = WorkspaceEntry::load(weights, &config, device)?;
        let mut core_mixers = Vec::new();
        if config.use_cross_pass_mixer {
            core_mixers.reserve(config.core_end - config.core_start);
            for l in config.core_start..config.core_end {
                core_mixers.push(CrossPassMixer::load(weights, l, &config, device)?);
            }
        }
        let mut core_loras = Vec::with_capacity(config.core_end - config.core_start);
        for l in config.core_start..config.core_end {
            core_loras.push(LayerLoopLoRA::load(
                weights,
                &format!("core.layers.{l}"),
                text_config,
                l,
                config.core_lora_rank,
                config.core_lora_alpha,
                max_extra,
                device,
            )?);
        }
        let coda_len = config.num_hidden_layers - config.core_end;
        let mut coda_loras = Vec::with_capacity(coda_len);
        for offset in 0..coda_len {
            let l = config.core_end + offset;
            if offset < config.coda_lora_layers && config.coda_lora_rank > 0 {
                coda_loras.push(Some(LayerLoopLoRA::load(
                    weights,
                    &format!("coda.layers.{l}"),
                    text_config,
                    l,
                    config.coda_lora_rank,
                    config.coda_lora_alpha,
                    0,
                    device,
                )?));
            } else {
                coda_loras.push(None);
            }
        }

        Ok(Self {
            config,
            runtime,
            workspace_entry,
            core_mixers,
            core_loras,
            coda_loras,
        })
    }

    pub fn config(&self) -> &LoopAdapterConfig {
        &self.config
    }
    pub fn runtime(&self) -> LoopRuntimeOptions {
        self.runtime
    }
}
