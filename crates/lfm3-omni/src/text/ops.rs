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
            let fused_out = if (1..=4).contains(&n) && self.bias.is_none() && self.kernel > 1 {
                let context = self.kernel - 1;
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
                } else if crate::metal_ops::can_short_conv_decode_f16(
                    &projected,
                    &self.weight,
                    context,
                ) {
                    let zeros =
                        Tensor::zeros([1, h, context], (&projected.device(), projected.dtype()));
                    if let Some((out, next_state)) = crate::metal_ops::try_short_conv_decode_f16(
                        &projected,
                        &zeros,
                        &self.weight,
                    ) {
                        *state = Some(next_state);
                        Some(out)
                    } else {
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

#[cfg(all(test, feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn short_conv_fused_metal_f16_matches_portable_burn_for_n_1_to_4() {
        let cpu = Device::flex();
        let metal = omni_r2t2::metal_device();
        for &(h, ctx) in &[(16usize, 6usize), (256, 2), (512, 3)] {
            let kernel = ctx + 1;
            let weight_vals: Vec<f32> = (0..h * kernel)
                .map(|i| ((i * 17 + 5) as f32 * 0.037).sin() * 0.4)
                .collect();
            let weight_cpu =
                Tensor::<3>::from_data(TensorData::new(weight_vals.clone(), [h, 1, kernel]), &cpu);
            let weight_metal =
                Tensor::<3>::from_data(TensorData::new(weight_vals, [h, 1, kernel]), &metal)
                    .cast(FloatDType::F16);

            let state_vals: Vec<f32> = (0..h * ctx)
                .map(|i| ((i * 13 + 3) as f32 * 0.051).cos() * 0.6)
                .collect();

            for n in 1..=4usize {
                let proj_vals: Vec<f32> = (0..n * 3 * h)
                    .map(|i| ((i * 23 + n * 41 + 7) as f32 * 0.043).sin() * 0.7)
                    .collect();

                let proj_cpu =
                    Tensor::<3>::from_data(TensorData::new(proj_vals.clone(), [1, n, 3 * h]), &cpu);
                let state_cpu =
                    Tensor::<3>::from_data(TensorData::new(state_vals.clone(), [1, h, ctx]), &cpu);
                // Portable Burn reference on CPU F32.
                let b = proj_cpu.clone().slice([0..1, 0..n, 0..h]);
                let c = proj_cpu.clone().slice([0..1, 0..n, h..2 * h]);
                let v = proj_cpu.slice([0..1, 0..n, 2 * h..3 * h]);
                let bv = (b * v).swap_dims(1, 2);
                let joined = Tensor::cat(vec![state_cpu, bv], 2);
                let ref_next_state = joined.clone().slice([0..1, 0..h, n..n + ctx]);
                let ref_out = c * module::conv1d(
                    joined,
                    weight_cpu.clone(),
                    None,
                    ConvOptions::new([1], [0], [1], h),
                )
                .swap_dims(1, 2);

                let proj_metal =
                    Tensor::<3>::from_data(TensorData::new(proj_vals, [1, n, 3 * h]), &metal)
                        .cast(FloatDType::F16);
                let state_metal = Tensor::<3>::from_data(
                    TensorData::new(state_vals.clone(), [1, h, ctx]),
                    &metal,
                )
                .cast(FloatDType::F16);
                let (act_out, act_next_state) = crate::metal_ops::try_short_conv_decode_f16(
                    &proj_metal,
                    &state_metal,
                    &weight_metal,
                )
                .expect("fused Metal FP16 ShortConv kernel must accept n in 1..=4");

                let to_vec =
                    |t: Tensor<3>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
                let max_err = |a: &[f32], b: &[f32]| -> f32 {
                    assert_eq!(a.len(), b.len());
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max)
                };
                let out_err = max_err(&to_vec(act_out), &to_vec(ref_out));
                let state_err = max_err(&to_vec(act_next_state), &to_vec(ref_next_state));
                eprintln!(
                    "short_conv fused (h={h}, ctx={ctx}, n={n}): out_err={out_err:.6}, state_err={state_err:.6}"
                );
                assert!(
                    out_err < 1e-3 && state_err < 1e-3,
                    "short_conv mismatch h={h} ctx={ctx} n={n}: out_err={out_err}, state_err={state_err}"
                );
            }
        }
    }

    #[test]
    #[ignore = "interleaved Metal micro-benchmark for ShortConv n=2 and COW DecodeCache"]
    fn bench_short_conv_n2_and_cow_decode_cache_metal() {
        use std::time::Instant;
        let metal = omni_r2t2::metal_device();

        // 1. Interleaved A/B: ShortConv n=2 (h=2048, ctx=2, LFM3-Omni production shape), 160 steps.
        let (h, ctx, n) = (2048usize, 2usize, 2usize);
        let kernel = ctx + 1;
        let projected = Tensor::<3>::zeros([1, n, 3 * h], (&metal, burn::tensor::DType::F16));
        let init_state = Tensor::<3>::zeros([1, h, ctx], (&metal, burn::tensor::DType::F16));
        let weight = Tensor::<3>::zeros([h, 1, kernel], (&metal, burn::tensor::DType::F16));
        let sync = |t: &Tensor<3>| {
            let _ = t
                .clone()
                .slice([0..1, 0..1, 0..1])
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
        };
        let run_fused = |iters: usize| -> f64 {
            let mut st = init_state.clone();
            let mut last = projected.clone().slice([0..1, 0..n, 0..h]);
            let t0 = Instant::now();
            for _ in 0..iters {
                let (out, next) =
                    crate::metal_ops::try_short_conv_decode_f16(&projected, &st, &weight).unwrap();
                last = out;
                st = next;
            }
            sync(&last);
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let run_portable = |iters: usize| -> f64 {
            let mut st = init_state.clone();
            let mut last = projected.clone().slice([0..1, 0..n, 0..h]);
            let t0 = Instant::now();
            for _ in 0..iters {
                let b = projected.clone().slice([0..1, 0..n, 0..h]);
                let c = projected.clone().slice([0..1, 0..n, h..2 * h]);
                let v = projected.clone().slice([0..1, 0..n, 2 * h..3 * h]);
                let bv = (b * v).swap_dims(1, 2);
                let joined = Tensor::cat(vec![st, bv], 2);
                st = joined.clone().slice([0..1, 0..h, n..n + ctx]);
                let conv = module::conv1d(
                    joined,
                    weight.clone(),
                    None,
                    ConvOptions::new([1], [0], [1], h),
                );
                last = c * conv.swap_dims(1, 2);
            }
            sync(&last);
            t0.elapsed().as_secs_f64() * 1000.0
        };
        // Warmup
        let _ = run_fused(16);
        let _ = run_portable(16);
        let iters = 160usize;
        let mut fused_ms = Vec::new();
        let mut port_ms = Vec::new();
        for _ in 0..3 {
            port_ms.push(run_portable(iters));
            fused_ms.push(run_fused(iters));
        }
        eprintln!(
            "BENCH ShortConv n=2 (h=2048, ctx=2, {iters} steps): portable_ms={port_ms:?}, fused_ms={fused_ms:?}"
        );

        // 2. Interleaved A/B: 8 paged attention layers @ L=1024+4 tokens (65 pages/layer),
        //    snapshot + restore + 1 decode step: deep_clone vs cow_clone.
        let layers = 8usize;
        let kv_heads = 8usize;
        let q_heads = 32usize;
        let head_dim = 64usize;
        let prefix_len = 1028usize; // 64 full pages + 4-token partial tail page
        let q_chunk = Tensor::<4>::zeros(
            [1, q_heads, 16, head_dim],
            (&metal, burn::tensor::DType::F16),
        );
        let kv_chunk = Tensor::<4>::zeros(
            [1, kv_heads, 16, head_dim],
            (&metal, burn::tensor::DType::F16),
        );
        let q_tail = Tensor::<4>::zeros(
            [1, q_heads, 4, head_dim],
            (&metal, burn::tensor::DType::F16),
        );
        let kv_tail = Tensor::<4>::zeros(
            [1, kv_heads, 4, head_dim],
            (&metal, burn::tensor::DType::F16),
        );
        let q_dec = Tensor::<4>::zeros(
            [1, q_heads, 1, head_dim],
            (&metal, burn::tensor::DType::F16),
        );
        let kv_dec = Tensor::<4>::zeros(
            [1, kv_heads, 1, head_dim],
            (&metal, burn::tensor::DType::F16),
        );
        let build_caches = || -> Vec<DecodeCache> {
            let mut caches: Vec<DecodeCache> =
                (0..layers).map(|_| DecodeCache::new(true)).collect();
            for c in &mut caches {
                let mut pos = 0;
                while pos + 16 <= 1024 {
                    let _ = c.forward(
                        q_chunk.clone(),
                        kv_chunk.clone(),
                        kv_chunk.clone(),
                        AttentionOptions {
                            causal: true,
                            offset: pos,
                            ..Default::default()
                        },
                    );
                    pos += 16;
                }
                let out = c.forward(
                    q_tail.clone(),
                    kv_tail.clone(),
                    kv_tail.clone(),
                    AttentionOptions {
                        causal: true,
                        offset: pos,
                        ..Default::default()
                    },
                );
                let _ = out
                    .slice([0..1, 0..1, 0..1, 0..1])
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
            }
            caches
        };
        let sync4 = |t: &Tensor<4>| {
            let _ = t
                .clone()
                .slice([0..1, 0..1, 0..1, 0..1])
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
        };
        let base_caches = build_caches();
        let mut deep_ms = Vec::new();
        let mut cow_ms = Vec::new();
        let mut cow_copies_total = 0u64;
        for _ in 0..3 {
            let t0 = Instant::now();
            let snap: Vec<DecodeCache> = base_caches.iter().map(DecodeCache::deep_clone).collect();
            let mut restored: Vec<DecodeCache> = snap.iter().map(DecodeCache::deep_clone).collect();
            let mut last = q_dec.clone();
            for c in &mut restored {
                last = c.forward(
                    q_dec.clone(),
                    kv_dec.clone(),
                    kv_dec.clone(),
                    AttentionOptions {
                        causal: true,
                        offset: prefix_len,
                        ..Default::default()
                    },
                );
            }
            sync4(&last);
            deep_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            let snap_cow: Vec<DecodeCache> =
                base_caches.iter().map(DecodeCache::cow_clone).collect();
            let mut restored_cow: Vec<DecodeCache> =
                snap_cow.iter().map(DecodeCache::cow_clone).collect();
            let mut last_cow = q_dec.clone();
            let copies_before: u64 = restored_cow.iter().map(DecodeCache::cow_page_copies).sum();
            for c in &mut restored_cow {
                last_cow = c.forward(
                    q_dec.clone(),
                    kv_dec.clone(),
                    kv_dec.clone(),
                    AttentionOptions {
                        causal: true,
                        offset: prefix_len,
                        ..Default::default()
                    },
                );
            }
            sync4(&last_cow);
            cow_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            let copies_after: u64 = restored_cow.iter().map(DecodeCache::cow_page_copies).sum();
            cow_copies_total = copies_after - copies_before;
        }
        eprintln!(
            "BENCH DecodeCache 8L@1028tok (65 pages/L) snap+restore+1decode: deep_clone_ms={deep_ms:?} (1040 page copies), cow_clone_ms={cow_ms:?} ({cow_copies_total} tail page copies)"
        );
    }
}
