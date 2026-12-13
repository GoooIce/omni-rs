//! LFM3's per-frame vision tower and multimodal projector.
use crate::text::{RmsNorm, norm};
use burn::tensor::{
    Device, FloatDType, Tensor, TensorData, activation::silu, module, ops::ConvOptions,
};
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{self, AttentionOptions, GeluApproximation, Linear, Norm, NormKind, NormReduction},
    weights::{WeightSource, Weights},
};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Debug, Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}
#[derive(Clone, Debug, Deserialize)]
struct VisionConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    layer_types: Vec<String>,
    patch_size: usize,
    temporal_patch_size: usize,
    in_channels: usize,
    spatial_merge_size: usize,
    conv_kernel_size: usize,
    norm_eps: f64,
    rope_parameters: Rope,
}
#[derive(Clone, Debug, Deserialize)]
struct TextWidth {
    hidden_size: usize,
}
/// The vision-specific portion of an Omni `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct VisionEncoderConfig {
    vision_config: VisionConfig,
    text_config: TextWidth,
    downsample_factor: usize,
    projector_layer_norm_eps: f64,
    projector_hidden_size: usize,
    projector_bias: bool,
    projector_hidden_act: String,
}
impl VisionEncoderConfig {
    pub fn load(directory: &Path) -> Result<Self> {
        let value: Self = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        value.validate()?;
        Ok(value)
    }
    fn validate(&self) -> Result<()> {
        let c = &self.vision_config;
        if c.hidden_size == 0
            || c.intermediate_size == 0
            || c.num_hidden_layers == 0
            || c.num_attention_heads == 0
            || c.num_key_value_heads == 0
            || !c.hidden_size.is_multiple_of(c.num_attention_heads)
            || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
            || !(c.hidden_size / c.num_attention_heads).is_multiple_of(4)
            || c.layer_types.len() != c.num_hidden_layers
            || !c
                .layer_types
                .iter()
                .all(|v| v == "conv" || v == "full_attention")
            || c.patch_size == 0
            || c.temporal_patch_size == 0
            || c.in_channels == 0
            || c.spatial_merge_size == 0
            || c.spatial_merge_size != self.downsample_factor
            || c.conv_kernel_size == 0
            || c.conv_kernel_size.is_multiple_of(2)
            || !c.norm_eps.is_finite()
            || c.norm_eps <= 0.0
            || c.rope_parameters.rope_type != "axial"
            || !c.rope_parameters.rope_theta.is_finite()
            || c.rope_parameters.rope_theta <= 0.0
            || self.projector_hidden_size == 0
            || self.text_config.hidden_size == 0
            || !self.projector_layer_norm_eps.is_finite()
            || self.projector_layer_norm_eps <= 0.0
            || self.projector_hidden_act != "gelu"
        {
            return Err(Error::Config(
                "invalid or unsupported LFM3 vision configuration".into(),
            ));
        }
        Ok(())
    }
}
struct VisionConv {
    input: Linear,
    output: Linear,
    weight: Tensor<4>,
    width: usize,
    kernel: usize,
    merge: usize,
}
impl VisionConv {
    fn load(
        w: &impl WeightSource,
        name: &str,
        c: &VisionConfig,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let h = c.hidden_size;
        Ok(Self {
            input: Linear::load(w, &format!("{name}.in_proj"), h, 3 * h, false, p, d)?,
            output: Linear::load(w, &format!("{name}.out_proj"), h, h, false, p, d)?,
            weight: w.tensor(
                &format!("{name}.spatial_conv.weight"),
                [h, 1, c.conv_kernel_size, c.conv_kernel_size],
                p,
                d,
            )?,
            width: h,
            kernel: c.conv_kernel_size,
            merge: c.spatial_merge_size,
        })
    }
    fn forward(&self, x: Tensor<3>, height: usize, width: usize) -> Tensor<3> {
        let (h, n, m) = (self.width, height * width, self.merge);
        let projected = self.input.forward(x);
        let b = projected.clone().slice([0..1, 0..n, 0..h]);
        let c = projected.clone().slice([0..1, 0..n, h..2 * h]);
        let value = projected.slice([0..1, 0..n, 2 * h..3 * h]);
        let grid = (b * value)
            .reshape([1, height / m, width / m, m, m, h])
            .permute([0, 5, 1, 3, 2, 4])
            .reshape([1, h, height, width]);
        let grid = module::conv2d(
            grid,
            self.weight.clone(),
            None,
            ConvOptions::new([1; 2], [self.kernel / 2; 2], [1; 2], h),
        );
        let patches = grid
            .reshape([1, h, height / m, m, width / m, m])
            .permute([0, 2, 4, 3, 5, 1])
            .reshape([1, n, h]);
        self.output.forward(c * patches)
    }
}
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    theta: f64,
    merge: usize,
}
impl Attention {
    fn load(
        w: &impl WeightSource,
        name: &str,
        c: &VisionConfig,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let h = c.hidden_size;
        let dim = h / c.num_attention_heads;
        let kv = c.num_key_value_heads * dim;
        Ok(Self {
            q: Linear::load(w, &format!("{name}.q_proj"), h, h, false, p, d)?,
            k: Linear::load(w, &format!("{name}.k_proj"), h, kv, false, p, d)?,
            v: Linear::load(w, &format!("{name}.v_proj"), h, kv, false, p, d)?,
            out: Linear::load(w, &format!("{name}.out_proj"), h, h, false, p, d)?,
            q_norm: norm(w, &format!("{name}.q_layernorm"), dim, c.norm_eps, d)?,
            k_norm: norm(w, &format!("{name}.k_layernorm"), dim, c.norm_eps, d)?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            dim,
            theta: c.rope_parameters.rope_theta,
            merge: c.spatial_merge_size,
        })
    }
    fn forward(&self, x: Tensor<3>, height: usize, width: usize) -> Tensor<3> {
        let n = height * width;
        let dtype = tensor::dtype(&x);
        let q = self
            .q_norm
            .forward(
                self.q
                    .forward(x.clone())
                    .reshape([1, n, self.heads, self.dim]),
                dtype,
            )
            .swap_dims(1, 2);
        let k = self
            .k_norm
            .forward(
                self.k
                    .forward(x.clone())
                    .reshape([1, n, self.kv_heads, self.dim]),
                dtype,
            )
            .swap_dims(1, 2);
        let v = self
            .v
            .forward(x.clone())
            .reshape([1, n, self.kv_heads, self.dim])
            .swap_dims(1, 2);
        let mut cos = Vec::with_capacity(n * self.dim);
        let mut sin = Vec::with_capacity(n * self.dim);
        for block_y in 0..height / self.merge {
            for block_x in 0..width / self.merge {
                for dy in 0..self.merge {
                    for dx in 0..self.merge {
                        let y = block_y * self.merge + dy;
                        let x = block_x * self.merge + dx;
                        let mut angles = Vec::with_capacity(self.dim / 2);
                        for pos in [y, x] {
                            for i in 0..self.dim / 4 {
                                angles.push(
                                    pos as f64 * self.theta.powf(-4.0 * i as f64 / self.dim as f64),
                                );
                            }
                        }
                        for angle in angles.iter().cycle().take(self.dim) {
                            cos.push(angle.cos() as f32);
                            sin.push(angle.sin() as f32);
                        }
                    }
                }
            }
        }
        let cos = Tensor::from_data(TensorData::new(cos, [1, 1, n, self.dim]), &x.device());
        let sin = Tensor::from_data(TensorData::new(sin, [1, 1, n, self.dim]), &x.device());
        let rotate = |v: Tensor<4>| {
            tensor::rope(
                v.cast(FloatDType::F32),
                &cos,
                &sin,
                tensor::RotaryLayout::SplitHalf,
            )
            .cast(dtype)
        };
        let result = tensor::attention(rotate(q), rotate(k), v, AttentionOptions::default());
        self.out.forward(
            result
                .swap_dims(1, 2)
                .reshape([1, n, self.heads * self.dim]),
        )
    }
}
enum Operator {
    Conv(VisionConv),
    Attention(Attention),
}
struct Layer {
    op: Operator,
    op_norm: RmsNorm,
    ffn_norm: RmsNorm,
    w1: Linear,
    w2: Linear,
    w3: Linear,
}
impl Layer {
    fn load(
        w: &impl WeightSource,
        c: &VisionConfig,
        i: usize,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let (h, m) = (c.hidden_size, c.intermediate_size);
        let name = format!("model.vision_tower.layers.{i}");
        let op = if c.layer_types[i] == "conv" {
            Operator::Conv(VisionConv::load(w, &format!("{name}.conv"), c, p, d)?)
        } else {
            Operator::Attention(Attention::load(w, &format!("{name}.self_attn"), c, p, d)?)
        };
        Ok(Self {
            op,
            op_norm: norm(w, &format!("{name}.operator_norm"), h, c.norm_eps, d)?,
            ffn_norm: norm(w, &format!("{name}.ffn_norm"), h, c.norm_eps, d)?,
            w1: Linear::load(w, &format!("{name}.feed_forward.w1"), h, m, false, p, d)?,
            w2: Linear::load(w, &format!("{name}.feed_forward.w2"), m, h, false, p, d)?,
            w3: Linear::load(w, &format!("{name}.feed_forward.w3"), h, m, false, p, d)?,
        })
    }
    fn forward(&self, x: Tensor<3>, height: usize, width: usize) -> Tensor<3> {
        let dtype = tensor::dtype(&x);
        let normalized = self.op_norm.forward(x.clone(), dtype);
        let y = match &self.op {
            Operator::Conv(conv) => conv.forward(normalized, height, width),
            Operator::Attention(attn) => attn.forward(normalized, height, width),
        };
        let x = x + y;
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        x + self
            .w2
            .forward(silu(self.w1.forward(normalized.clone())) * self.w3.forward(normalized))
    }
}

/// Encodes one image or one video frame; frames never attend across each other.
pub struct VisionEncoder {
    config: VisionEncoderConfig,
    precision: Precision,
    patchifier: Linear,
    initial_norm: RmsNorm,
    layers: Vec<Layer>,
    projector_norm: Norm,
    projector_1: Linear,
    projector_2: Linear,
}
impl VisionEncoder {
    pub fn load(directory: &Path, precision: Precision, device: &Device) -> Result<Self> {
        let config = VisionEncoderConfig::load(directory)?;
        let weights = Weights::open(directory)?;
        Self::from_weights(&weights, config, precision, device)
    }
    pub fn from_weights(
        w: &impl WeightSource,
        config: VisionEncoderConfig,
        precision: Precision,
        device: &Device,
    ) -> Result<Self> {
        config.validate()?;
        let c = &config.vision_config;
        let h = c.hidden_size;
        let patch_dim = c.in_channels * c.temporal_patch_size * c.patch_size * c.patch_size;
        let patchifier = Linear::load(
            w,
            "model.vision_tower.patchifier",
            patch_dim,
            h,
            false,
            precision,
            device,
        )?;
        let initial_norm = norm(
            w,
            "model.vision_tower.embedding_norm",
            h,
            c.norm_eps,
            device,
        )?;
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load(w, c, i, precision, device))
            .collect::<Result<Vec<_>>>()?;
        let projector_norm = Norm::load(
            w,
            "model.multi_modal_projector.layer_norm",
            h,
            config.projector_layer_norm_eps,
            NormKind::Layer,
            NormReduction::MultiplyReciprocal,
            device,
        )?;
        let projector_1 = Linear::load(
            w,
            "model.multi_modal_projector.linear_1",
            h * config.downsample_factor * config.downsample_factor,
            config.projector_hidden_size,
            config.projector_bias,
            precision,
            device,
        )?;
        let projector_2 = Linear::load(
            w,
            "model.multi_modal_projector.linear_2",
            config.projector_hidden_size,
            config.text_config.hidden_size,
            config.projector_bias,
            precision,
            device,
        )?;
        Ok(Self {
            config,
            precision,
            patchifier,
            initial_norm,
            layers,
            projector_norm,
            projector_1,
            projector_2,
        })
    }
    /// `patches` is `[grid_h * grid_w, patch_dim]` in merge-block order.
    pub fn encode_frame(
        &self,
        patches: Tensor<2>,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor<2>> {
        let c = &self.config.vision_config;
        let expected_width = c.in_channels * c.temporal_patch_size * c.patch_size * c.patch_size;
        let n = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| Error::Inference("vision grid overflow".into()))?;
        if n == 0
            || !grid_h.is_multiple_of(c.spatial_merge_size)
            || !grid_w.is_multiple_of(c.spatial_merge_size)
            || patches.dims() != [n, expected_width]
        {
            return Err(Error::Inference(
                "invalid vision patch grid or shape".into(),
            ));
        }
        let mut x = self
            .patchifier
            .forward(patches.cast(self.precision.dtype()))
            .reshape([1, n, c.hidden_size]);
        let dtype = tensor::dtype(&x);
        x = self.initial_norm.forward(x, dtype);
        for layer in &self.layers {
            x = layer.forward(x, grid_h, grid_w);
        }
        x = self.projector_norm.forward(x, dtype);
        let merge = self.config.downsample_factor * self.config.downsample_factor;
        let x = self
            .projector_1
            .forward(x.reshape([n / merge, c.hidden_size * merge]));
        let x = tensor::gelu(x, GeluApproximation::Erf, dtype);
        Ok(self.projector_2.forward(x))
    }

    /// `(hidden_size, in_channels, temporal_patch_size, patch_size)` of the loaded patchifier.
    pub fn patch_shape(&self) -> (usize, usize, usize, usize) {
        let c = &self.config.vision_config;
        (
            c.hidden_size,
            c.in_channels,
            c.temporal_patch_size,
            c.patch_size,
        )
    }

    pub fn spatial_merge_size(&self) -> usize {
        self.config.vision_config.spatial_merge_size
    }

    /// Capture an O(1) reversible backup of the base `patchifier` and `patch_size`.
    pub fn snapshot_patchifier(&self) -> VisionPatchBackup {
        VisionPatchBackup {
            patch_size: self.config.vision_config.patch_size,
            checkpoint_weight: self.patchifier.weight().clone().transpose(),
        }
    }

    /// Restore the base `patchifier` and `patch_size` from a backup.
    pub fn restore_patchifier(&mut self, backup: &VisionPatchBackup) {
        self.config.vision_config.patch_size = backup.patch_size;
        self.patchifier = Linear::from_parts(backup.checkpoint_weight.clone(), None);
    }

    /// Apply a `View edit` spatial box resampling from `base` onto `self.patchifier`,
    /// returning the measured `flat_patch_response_change`.
    pub fn apply_patch_resample(
        &mut self,
        base: &VisionPatchBackup,
        new_patch: usize,
    ) -> Result<f64> {
        if new_patch == base.patch_size {
            self.restore_patchifier(base);
            return Ok(0.0);
        }
        let c = &self.config.vision_config;
        let h = c.hidden_size;
        let ch = c.in_channels;
        let t = c.temporal_patch_size;
        let old_p = base.patch_size;
        let raw = base
            .checkpoint_weight
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read base patchifier weights: {e}")))?;
        let (resampled, flat_diff) = box_resample_patchifier(&raw, h, ch, t, old_p, new_patch)?;
        let new_dim = ch * t * new_patch * new_patch;
        let device = base.checkpoint_weight.device();
        let tensor = Tensor::<2>::from_data(TensorData::new(resampled, [h, new_dim]), &device)
            .cast(self.precision.dtype());
        self.patchifier = Linear::from_parts(tensor, None);
        self.config.vision_config.patch_size = new_patch;
        Ok(flat_diff)
    }
}

/// Reversible backup of `VisionEncoder`'s spatial patchifier weight (`[hidden_size, patch_dim]`).
#[derive(Clone)]
pub struct VisionPatchBackup {
    patch_size: usize,
    checkpoint_weight: Tensor<2>,
}

/// Resample a `[hidden_size, in_channels * temporal * old_patch * old_patch]` patchifier weight
/// to `new_patch` (`old_patch % new_patch == 0`) via 2D spatial box summation (`factor x factor`
/// sum), preserving uniform/flat patch responses (`W_new * 1 == W_old * 1`).
pub fn box_resample_patchifier(
    weight: &[f32],
    hidden_size: usize,
    in_channels: usize,
    temporal_patch_size: usize,
    old_patch: usize,
    new_patch: usize,
) -> Result<(Vec<f32>, f64)> {
    if hidden_size == 0
        || in_channels == 0
        || temporal_patch_size == 0
        || old_patch == 0
        || new_patch == 0
        || !old_patch.is_multiple_of(new_patch)
    {
        return Err(Error::Config(format!(
            "box resampling requires new_patch ({new_patch}) > 0 dividing old_patch ({old_patch})"
        )));
    }
    let planes = hidden_size
        .checked_mul(in_channels)
        .and_then(|n| n.checked_mul(temporal_patch_size))
        .ok_or_else(|| Error::Config("patchifier plane count overflow".into()))?;
    let old_area = old_patch
        .checked_mul(old_patch)
        .ok_or_else(|| Error::Config("old patch area overflow".into()))?;
    let expected = planes
        .checked_mul(old_area)
        .ok_or_else(|| Error::Config("patchifier element count overflow".into()))?;
    if weight.len() != expected || weight.iter().any(|v| !v.is_finite()) {
        return Err(Error::Config(
            "patchifier weight shape mismatch or non-finite values".into(),
        ));
    }
    if new_patch == old_patch {
        return Ok((weight.to_vec(), 0.0));
    }
    let factor = old_patch / new_patch;
    let new_area = new_patch * new_patch;
    let mut out = vec![0.0_f32; planes * new_area];
    let mut max_flat_diff = 0.0_f64;

    for plane in 0..planes {
        let src = &weight[plane * old_area..(plane + 1) * old_area];
        let dst = &mut out[plane * new_area..(plane + 1) * new_area];
        let old_sum: f64 = src.iter().map(|&v| f64::from(v)).sum();
        let mut new_sum = 0.0_f64;
        for ny in 0..new_patch {
            for nx in 0..new_patch {
                let mut block = 0.0_f64;
                for fy in 0..factor {
                    let oy = ny * factor + fy;
                    for fx in 0..factor {
                        let ox = nx * factor + fx;
                        block += f64::from(src[oy * old_patch + ox]);
                    }
                }
                let val = block as f32;
                dst[ny * new_patch + nx] = val;
                new_sum += f64::from(val);
            }
        }
        max_flat_diff = max_flat_diff.max((new_sum - old_sum).abs());
    }
    Ok((out, max_flat_diff))
}
