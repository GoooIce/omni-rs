//! Shared low-level primitives for the LFM3 language backbone and sub-towers.
use crate::{
    config::TextConfig,
    loop_adapter::{LayerLoopLoRA, LoopLoRA},
};
use burn::tensor::{
    Device, FloatDType, Tensor,
    activation::{sigmoid, silu},
    module,
    ops::ConvOptions,
};
use omni_r2t2::{
    Precision, Result,
    tensor::{self, AttentionOptions, DecodeCache, KvCache, Linear, Norm, NormKind, NormReduction},
    weights::WeightSource,
};

#[inline]
pub(super) fn fast_linear<const D: usize>(linear: &Linear, x: Tensor<D>) -> Tensor<D> {
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    if !linear.has_bias() {
        if let Some(out) = crate::metal_ops::try_linear_f16_gemv(&x, linear.weight()) {
            return out;
        }
    }
    linear.forward(x)
}

pub(super) fn concat_linear_outputs(linears: &[&Linear]) -> Linear {
    let rows: Vec<Tensor<2>> = linears
        .iter()
        .map(|l| l.weight().clone().transpose())
        .collect();
    Linear::from_parts(Tensor::cat(rows, 0), None)
}

pub(super) fn merge_linear_with_lora(
    base: &Linear,
    lora: Option<&LoopLoRA>,
    pass_ctx: Option<(usize, usize)>,
) -> Linear {
    let Some(lora) = lora else {
        return Linear::from_parts(base.weight().clone().transpose(), None);
    };
    let out_dtype = tensor::dtype(base.weight());
    let w_f32 = base.weight().clone().transpose().cast(FloatDType::F32);
    let delta = lora.merged_delta_out_in(pass_ctx);
    Linear::from_parts((w_f32 + delta).cast(out_dtype), None)
}

pub(super) fn apply_linear_with_lora(
    linear: &Linear,
    lora: Option<&LoopLoRA>,
    x: Tensor<3>,
    pass_ctx: Option<(usize, usize)>,
) -> Tensor<3> {
    if let Some(lora) = lora {
        let base = fast_linear(linear, x.clone());
        lora.apply(x, base, pass_ctx)
    } else {
        fast_linear(linear, x)
    }
}

/// Unified SwiGLU split activation over fused `[w1; w3]` output `[B, N, 2M]`.
#[inline]
pub(super) fn swiglu_split(gate_up: Tensor<3>) -> Tensor<3> {
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    if let Some(act) = crate::metal_ops::try_swiglu_split_f16(&gate_up) {
        return act;
    }
    let [b, n, two_m] = gate_up.dims();
    let half = two_m / 2;
    silu(gate_up.clone().slice([0..b, 0..n, 0..half])) * gate_up.slice([0..b, 0..n, half..two_m])
}

/// RMSNorm wrapper that dispatches to a single fused CubeCL Metal kernel on FP16 GPU inputs,
/// avoiding Burn 0.21's FP16->FP32 reduction fusion bug while collapsing ~10 ops into 1.
pub(crate) struct RmsNorm(Norm);

impl RmsNorm {
    #[inline]
    pub(crate) fn forward<const D: usize>(&self, x: Tensor<D>, output: FloatDType) -> Tensor<D> {
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if let Some(out) =
            crate::metal_ops::try_rms_norm_f16(&x, self.0.weight(), self.0.epsilon() as f32, output)
        {
            return out;
        }
        self.0.forward(x, output)
    }
}

pub(crate) fn norm(
    w: &impl WeightSource,
    name: &str,
    size: usize,
    eps: f64,
    d: &Device,
) -> Result<RmsNorm> {
    Ok(RmsNorm(Norm::load(
        w,
        name,
        size,
        eps,
        NormKind::Rms,
        NormReduction::MultiplyReciprocal,
        d,
    )?))
}

pub(crate) enum LayerState {
    Conv(Option<Tensor<3>>),
    PagedAttention(DecodeCache),
    WindowedAttention(KvCache),
}

pub(crate) struct ShortConv {
    pub(super) input: Linear,
    pub(super) output: Linear,
    pub(super) weight: Tensor<3>,
    bias: Option<Tensor<1>>,
    width: usize,
    kernel: usize,
    pub(super) lora: Option<ConvLoRA>,
}

pub(super) struct ConvLoRA {
    pub(super) a: Linear,
    pub(super) b: Linear,
}

impl ShortConv {
    pub(super) fn load(
        w: &impl WeightSource,
        prefix: &str,
        c: &TextConfig,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        Self::load_parts(
            w,
            prefix,
            c.hidden_size,
            c.conv_cache_length,
            c.conv_bias,
            p,
            d,
        )
    }

    pub(crate) fn load_parts(
        w: &impl WeightSource,
        prefix: &str,
        width: usize,
        kernel: usize,
        bias: bool,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        Ok(Self {
            input: Linear::load(
                w,
                &format!("{prefix}.in_proj"),
                width,
                3 * width,
                bias,
                p,
                d,
            )?,
            output: Linear::load(w, &format!("{prefix}.out_proj"), width, width, bias, p, d)?,
            weight: w.tensor(&format!("{prefix}.conv.weight"), [width, 1, kernel], p, d)?,
            bias: if bias {
                Some(w.tensor(&format!("{prefix}.conv.bias"), [width], p, d)?)
            } else {
                None
            },
            width,
            kernel,
            lora: None,
        })
    }

    pub(crate) fn forward(&self, x: Tensor<3>, state: &mut Option<Tensor<3>>) -> Tensor<3> {
        self.forward_with_lora(x, state, None, None, None)
    }

    pub(super) fn forward_with_lora(
        &self,
        x: Tensor<3>,
        state: &mut Option<Tensor<3>>,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged_override: Option<(&Linear, &Linear)>,
    ) -> Tensor<3> {
        let n = x.dims()[1];
        let h = self.width;
        let projected = if let Some((in_m, _)) = merged_override {
            fast_linear(in_m, x)
        } else {
            apply_linear_with_lora(
                &self.input,
                loop_lora.and_then(|l| l.conv_in.as_ref()),
                x,
                pass_ctx,
            )
        };
        let input = {
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            let fused_out = if n == 1 && self.bias.is_none() && self.kernel > 1 {
                if let Some(prev_state) = state.take() {
                    if let Some((out, next_state)) = crate::metal_ops::try_short_conv_decode_f16(
                        &projected,
                        &prev_state,
                        &self.weight,
                    ) {
                        *state = Some(next_state);
                        Some(out)
                    } else {
                        *state = Some(prev_state);
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(not(any(feature = "wgpu", feature = "metal")))]
            let fused_out: Option<Tensor<3>> = None;

            if let Some(out) = fused_out {
                out
            } else {
                let b = projected.clone().slice([0..1, 0..n, 0..h]);
                let c = projected.clone().slice([0..1, 0..n, h..2 * h]);
                let value = projected.slice([0..1, 0..n, 2 * h..3 * h]);
                let value = (b * value).swap_dims(1, 2);
                let context = self.kernel - 1;
                let padded = if context > 0 {
                    let history = state.take().unwrap_or_else(|| {
                        Tensor::zeros([1, h, context], (&value.device(), value.dtype()))
                    });
                    let joined = Tensor::cat(vec![history, value], 2);
                    *state = Some(joined.clone().slice([0..1, 0..h, n..n + context]));
                    joined
                } else {
                    value
                };
                let convolved = module::conv1d(
                    padded,
                    self.weight.clone(),
                    self.bias.clone(),
                    ConvOptions::new([1], [0], [1], h),
                );
                c * convolved.swap_dims(1, 2)
            }
        };
        let base = if let Some((_, out_m)) = merged_override {
            fast_linear(out_m, input.clone())
        } else {
            apply_linear_with_lora(
                &self.output,
                loop_lora.and_then(|l| l.conv_out.as_ref()),
                input.clone(),
                pass_ctx,
            )
        };
        if let Some(lora) = &self.lora {
            let dtype = tensor::dtype(&base);
            let delta = lora.b.forward(lora.a.forward(input.cast(FloatDType::F32)));
            base + delta.cast(dtype)
        } else {
            base
        }
    }
}

pub(super) struct Attention {
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) out: Linear,
    pub(super) gate: Linear,
    qkv_gate: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) frequencies: Vec<f64>,
    pub(super) rope_cos: Tensor<2>,
    pub(super) rope_sin: Tensor<2>,
    pub(super) window: Option<usize>,
}

impl Attention {
    pub(super) fn load(
        w: &impl WeightSource,
        prefix: &str,
        c: &TextConfig,
        kind: &str,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let h = c.hidden_size;
        let q_width = c.num_attention_heads * c.head_dim;
        let kv_width = c.num_key_value_heads * c.head_dim;
        let rope = &c.rope_parameters[kind];
        let angles = (rope.partial_rotary_factor * c.head_dim as f64) as usize / 2;
        let frequencies: Vec<f64> = (0..c.head_dim / 2)
            .map(|i| {
                if i < angles {
                    rope.rope_theta.powf(-2.0 * i as f64 / c.head_dim as f64)
                } else {
                    0.0
                }
            })
            .collect();
        let q = Linear::load(w, &format!("{prefix}.q_proj"), h, q_width, false, p, d)?;
        let k = Linear::load(w, &format!("{prefix}.k_proj"), h, kv_width, false, p, d)?;
        let v = Linear::load(w, &format!("{prefix}.v_proj"), h, kv_width, false, p, d)?;
        let out = Linear::load(w, &format!("{prefix}.o_proj"), q_width, h, false, p, d)?;
        let gate = Linear::load(
            w,
            &format!("{prefix}.gate_proj"),
            h,
            c.num_attention_heads,
            false,
            p,
            d,
        )?;
        let qkv_gate = concat_linear_outputs(&[&q, &k, &v, &gate]);
        let table_len = c.max_position_embeddings.clamp(1, 4096);
        let (cos4, sin4) = tensor::rope_tables(&frequencies, 0, table_len, FloatDType::F32, d);
        let rope_cos = cos4.reshape([table_len, c.head_dim]);
        let rope_sin = sin4.reshape([table_len, c.head_dim]);
        Ok(Self {
            q,
            k,
            v,
            out,
            gate,
            qkv_gate,
            q_norm: norm(w, &format!("{prefix}.q_norm"), c.head_dim, c.norm_eps, d)?,
            k_norm: norm(w, &format!("{prefix}.k_norm"), c.head_dim, c.norm_eps, d)?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            frequencies,
            rope_cos,
            rope_sin,
            window: (kind == "sliding_attention").then_some(c.sliding_window),
        })
    }

    pub(super) fn rope_slice(
        &self,
        position: usize,
        n: usize,
        device: &Device,
    ) -> (Tensor<2>, Tensor<2>) {
        if position + n <= self.rope_cos.dims()[0] {
            (
                self.rope_cos
                    .clone()
                    .slice([position..position + n, 0..self.head_dim]),
                self.rope_sin
                    .clone()
                    .slice([position..position + n, 0..self.head_dim]),
            )
        } else {
            let (cos4, sin4) =
                tensor::rope_tables(&self.frequencies, position, n, FloatDType::F32, device);
            (
                cos4.reshape([n, self.head_dim]),
                sin4.reshape([n, self.head_dim]),
            )
        }
    }

    fn apply_rope_bnhd(
        &self,
        t_bnhd: Tensor<4>,
        cos2: &Tensor<2>,
        sin2: &Tensor<2>,
        output_dtype: FloatDType,
    ) -> Tensor<4> {
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if let Some(rotated) = crate::metal_ops::try_rope_bnhd_f16(&t_bnhd, cos2, sin2) {
            return rotated.swap_dims(1, 2);
        }
        let [n, dim] = cos2.dims();
        let cos4 = cos2.clone().reshape([1, 1, n, dim]);
        let sin4 = sin2.clone().reshape([1, 1, n, dim]);
        tensor::rope(
            t_bnhd.swap_dims(1, 2).cast(FloatDType::F32),
            &cos4,
            &sin4,
            tensor::RotaryLayout::SplitHalf,
        )
        .cast(output_dtype)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_lora(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged_override: Option<(&Linear, &Linear)>,
    ) -> Tensor<3> {
        let [b, n, _] = x.dims();
        let (heads, kv, dim) = (self.heads, self.kv_heads, self.head_dim);
        let q_w = heads * dim;
        let kv_w = kv * dim;
        let output_dtype = tensor::dtype(&x);
        let device = x.device();

        let (q_raw, k_raw, v_raw, gate_raw) = if let Some((qkv_m, _)) = merged_override {
            let proj = fast_linear(qkv_m, x);
            (
                proj.clone().slice([0..b, 0..n, 0..q_w]),
                proj.clone().slice([0..b, 0..n, q_w..q_w + kv_w]),
                proj.clone().slice([0..b, 0..n, q_w + kv_w..q_w + 2 * kv_w]),
                proj.slice([0..b, 0..n, q_w + 2 * kv_w..q_w + 2 * kv_w + heads]),
            )
        } else if loop_lora.is_none() {
            let proj = fast_linear(&self.qkv_gate, x);
            (
                proj.clone().slice([0..b, 0..n, 0..q_w]),
                proj.clone().slice([0..b, 0..n, q_w..q_w + kv_w]),
                proj.clone().slice([0..b, 0..n, q_w + kv_w..q_w + 2 * kv_w]),
                proj.slice([0..b, 0..n, q_w + 2 * kv_w..q_w + 2 * kv_w + heads]),
            )
        } else {
            let q = apply_linear_with_lora(
                &self.q,
                loop_lora.and_then(|l| l.q_proj.as_ref()),
                x.clone(),
                pass_ctx,
            );
            let k = apply_linear_with_lora(
                &self.k,
                loop_lora.and_then(|l| l.k_proj.as_ref()),
                x.clone(),
                pass_ctx,
            );
            let v = apply_linear_with_lora(
                &self.v,
                loop_lora.and_then(|l| l.v_proj.as_ref()),
                x.clone(),
                pass_ctx,
            );
            let gate = fast_linear(&self.gate, x);
            (q, k, v, gate)
        };

        let q_normed = self
            .q_norm
            .forward(q_raw.reshape([b, n, heads, dim]), output_dtype);
        let k_normed = self
            .k_norm
            .forward(k_raw.reshape([b, n, kv, dim]), output_dtype);
        let v = v_raw.reshape([b, n, kv, dim]).swap_dims(1, 2);
        let (cos2, sin2) = self.rope_slice(position, n, &device);
        let q = self.apply_rope_bnhd(q_normed, &cos2, &sin2, output_dtype);
        let k = self.apply_rope_bnhd(k_normed, &cos2, &sin2, output_dtype);

        let attended = match state {
            LayerState::PagedAttention(dc) => {
                let previous = dc.len();
                dc.forward(
                    q,
                    k,
                    v,
                    AttentionOptions {
                        causal,
                        offset: previous,
                        window: None,
                        ..Default::default()
                    },
                )
            }
            LayerState::WindowedAttention(cache) => {
                let previous = cache.len();
                let (k, v) = cache.append(k, v, previous);
                let out = tensor::attention(
                    q,
                    k,
                    v,
                    AttentionOptions {
                        causal,
                        offset: previous,
                        window: self.window,
                        ..Default::default()
                    },
                );
                if let Some(window) = self.window {
                    cache.retain_last(window.saturating_sub(1));
                }
                out
            }
            LayerState::Conv(_) => unreachable!("attention cache created for this layer"),
        };

        let gated = attended.swap_dims(1, 2) * sigmoid(gate_raw).reshape([b, n, heads, 1]);
        let gated_flat = gated.reshape([b, n, q_w]);
        if let Some((_, out_m)) = merged_override {
            fast_linear(out_m, gated_flat)
        } else {
            apply_linear_with_lora(
                &self.out,
                loop_lora.and_then(|l| l.o_proj.as_ref()),
                gated_flat,
                pass_ctx,
            )
        }
    }
}
