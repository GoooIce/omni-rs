//! LFM3 hybrid convolution/attention language backbone.
use crate::{
    config::{Config, TextConfig},
    loop_adapter::{
        LayerLoopLoRA, LoadedLoopAdapter, LoopCdRef, LoopLoRA, LoopRuntimeOptions, loop_cd_hidden,
    },
    rekey::{
        LoadedReKeyBank, ReGapPairCapture, RouteKeyCapture, UnrolledStage, UnrolledStep,
        unrolled_steps,
    },
    umolt_adapter::{
        CrossPagedCache, LayerUMoltLoRA, LoadedUMoltAdapter, SimpleLoRA, UMoltConfig,
        UMoltRuntimeOptions,
    },
};
use burn::tensor::{
    Device, FloatDType, Tensor, TensorData,
    activation::{log_softmax, sigmoid, silu},
    module,
    ops::ConvOptions,
};
use omni_r2t2::{
    Error, Precision, Result,
    tensor::{
        self, AttentionOptions, DecodeCache, Embedding, KvCache, Linear, Norm, NormKind,
        NormReduction,
    },
    weights::{WeightSource, Weights},
};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);
const PREFIX: &str = "model.language_model";

#[inline]
pub(crate) fn fast_linear<const D: usize>(linear: &Linear, x: Tensor<D>) -> Tensor<D> {
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    if !linear.has_bias() {
        if let Some(out) = crate::metal_ops::try_linear_f16_gemv(&x, linear.weight()) {
            return out;
        }
    }
    linear.forward(x)
}

pub(crate) fn concat_linear_outputs(linears: &[&Linear]) -> Linear {
    let rows: Vec<Tensor<2>> = linears
        .iter()
        .map(|l| l.weight().clone().transpose())
        .collect();
    Linear::from_parts(Tensor::cat(rows, 0), None)
}

fn merge_linear_with_simple_lora(base: &Linear, lora: Option<&SimpleLoRA>) -> Linear {
    let Some(lora) = lora else {
        return Linear::from_parts(base.weight().clone().transpose(), None);
    };
    let out_dtype = tensor::dtype(base.weight());
    let w_f32 = base.weight().clone().transpose().cast(FloatDType::F32);
    let delta = lora.merged_delta_out_in();
    Linear::from_parts((w_f32 + delta).cast(out_dtype), None)
}

fn merge_linear_with_lora(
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

fn apply_linear_with_lora(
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

pub(crate) enum LayerState {
    Conv(Option<Tensor<3>>),
    PagedAttention(DecodeCache),
    WindowedAttention(KvCache),
}

impl LayerState {
    fn deep_clone(&self) -> Self {
        match self {
            Self::Conv(history) => Self::Conv(history.as_ref().map(|t| {
                let [b, h, ctx] = t.dims();
                if b == 0 || h == 0 || ctx == 0 {
                    t.clone()
                } else {
                    Tensor::empty([b, h, ctx], (&t.device(), t.dtype()))
                        .slice_assign([0..b, 0..h, 0..ctx], t.clone())
                }
            })),
            Self::PagedAttention(history) => Self::PagedAttention(history.deep_clone()),
            Self::WindowedAttention(history) => {
                Self::WindowedAttention(history.copy_range(0, history.len()))
            }
        }
    }
}

/// Self-contained deep-copied snapshot of a linear `TextCache`
/// (`Conversation checkpoint`, ADR-0022).
///
/// Restoring from a snapshot performs another deep copy so the snapshot
/// remains immutable and reusable across multiple restores without sharing
/// mutable paged-KV buffers.
pub struct TextCacheSnapshot {
    model_id: u64,
    length: usize,
    decoder_skipped_tokens: usize,
    layers: Vec<LayerState>,
}

impl TextCacheSnapshot {
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn decoder_skipped_tokens(&self) -> usize {
        self.decoder_skipped_tokens
    }
}

enum CacheStorage {
    Linear(Vec<LayerState>),
    Looped {
        prelude: Vec<LayerState>,
        core_passes: Vec<Vec<LayerState>>,
        coda: Vec<LayerState>,
    },
    UMolt {
        encoder: Vec<LayerState>,
        decoder_local: Vec<LayerState>,
        cross_kv: Vec<Option<CrossPagedCache>>,
        decoder_pos: usize,
        decoder_skipped_tokens: usize,
    },
}

/// Request-owned incremental state. Create a separate cache for each conversation.
pub struct TextCache {
    model_id: u64,
    length: usize,
    storage: CacheStorage,
}
impl TextCache {
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    /// Total prefix tokens skipped in the Decoder by the `u-lfm3-v1` bounded tail window.
    pub fn decoder_skipped_tokens(&self) -> usize {
        match &self.storage {
            CacheStorage::UMolt {
                decoder_skipped_tokens,
                ..
            } => *decoder_skipped_tokens,
            _ => 0,
        }
    }
    fn clear_states(states: &mut [LayerState]) {
        for layer in states {
            match layer {
                LayerState::Conv(history) => *history = None,
                LayerState::PagedAttention(history) => history.clear(),
                LayerState::WindowedAttention(history) => history.clear(),
            }
        }
    }
    /// Discard all history so this cache can be used for a new conversation.
    pub fn clear(&mut self) {
        match &mut self.storage {
            CacheStorage::Linear(layers) => Self::clear_states(layers),
            CacheStorage::Looped {
                prelude,
                core_passes,
                coda,
            } => {
                Self::clear_states(prelude);
                for pass in core_passes {
                    Self::clear_states(pass);
                }
                Self::clear_states(coda);
            }
            CacheStorage::UMolt {
                encoder,
                decoder_local,
                cross_kv,
                decoder_pos,
                decoder_skipped_tokens,
            } => {
                Self::clear_states(encoder);
                Self::clear_states(decoder_local);
                for kv in cross_kv.iter_mut().flatten() {
                    kv.clear();
                }
                *decoder_pos = 0;
                *decoder_skipped_tokens = 0;
            }
        }
        self.length = 0;
    }
    /// Capture an immutable deep-copied `Conversation checkpoint` of a linear cache.
    ///
    /// Returns an error when called on non-`Linear` (`Looped` / `UMolt`) cache storage.
    pub fn snapshot(&self) -> Result<TextCacheSnapshot> {
        let CacheStorage::Linear(layers) = &self.storage else {
            return Err(Error::Inference(
                "TextCache::snapshot only supports Linear cache storage".into(),
            ));
        };
        Ok(TextCacheSnapshot {
            model_id: self.model_id,
            length: self.length,
            decoder_skipped_tokens: self.decoder_skipped_tokens(),
            layers: layers.iter().map(LayerState::deep_clone).collect(),
        })
    }
    /// Restore this linear cache from a previously captured `TextCacheSnapshot`.
    ///
    /// Deep-copies all layer states so `snapshot` can be restored repeatedly
    /// without cross-talk or mutable paged-KV aliasing.
    pub fn restore_from(&mut self, snapshot: &TextCacheSnapshot) -> Result<()> {
        if self.model_id != snapshot.model_id {
            return Err(Error::Inference(
                "TextCache::restore_from snapshot belongs to a different model".into(),
            ));
        }
        let CacheStorage::Linear(layers) = &mut self.storage else {
            return Err(Error::Inference(
                "TextCache::restore_from only supports Linear cache storage".into(),
            ));
        };
        if layers.len() != snapshot.layers.len() {
            return Err(Error::Inference(
                "TextCache::restore_from layer count mismatch".into(),
            ));
        }
        *layers = snapshot.layers.iter().map(LayerState::deep_clone).collect();
        self.length = snapshot.length;
        Ok(())
    }
}

pub(crate) struct ShortConv {
    input: Linear,
    output: Linear,
    weight: Tensor<3>,
    bias: Option<Tensor<1>>,
    width: usize,
    kernel: usize,
    lora: Option<ConvLoRA>,
}

struct ConvLoRA {
    a: Linear,
    b: Linear,
}
impl ShortConv {
    fn load(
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
    fn forward_with_lora(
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

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    qkv_gate: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    frequencies: Vec<f64>,
    rope_cos: Tensor<2>,
    rope_sin: Tensor<2>,
    window: Option<usize>,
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
impl Attention {
    fn load(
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
    fn rope_slice(&self, position: usize, n: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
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
    fn forward_with_lora(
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
    #[allow(clippy::too_many_arguments)]
    fn forward_cross(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        cross_kv: &mut CrossPagedCache,
        position: usize,
        alpha: f32,
        cross_window: Option<usize>,
        q_gate_override: Option<&Linear>,
        merged_override: Option<(&Linear, &Linear)>,
    ) -> Tensor<3> {
        let [b, n, _] = x.dims();
        let (heads, kv, dim) = (self.heads, self.kv_heads, self.head_dim);
        let q_w = heads * dim;
        let kv_w = kv * dim;
        let output_dtype = tensor::dtype(&x);
        let device = x.device();

        let (attended, gate_raw) = if alpha >= 1.0 {
            let (q_raw, gate_raw) = if let Some(qg) = q_gate_override {
                let proj = fast_linear(qg, x);
                (
                    proj.clone().slice([0..b, 0..n, 0..q_w]),
                    proj.slice([0..b, 0..n, q_w..q_w + heads]),
                )
            } else {
                let q = fast_linear(&self.q, x.clone());
                let g = fast_linear(&self.gate, x);
                (q, g)
            };
            let q_normed = self
                .q_norm
                .forward(q_raw.reshape([b, n, heads, dim]), output_dtype);
            let (cos2, sin2) = self.rope_slice(position, n, &device);
            let q = self.apply_rope_bnhd(q_normed, &cos2, &sin2, output_dtype);
            let att = cross_kv.attend_pure(q, position, cross_window);
            (att, gate_raw)
        } else {
            let (k_cross_all, v_cross_all) = cross_kv
                .dense_snapshot()
                .expect("u-lfm3 dense cross_kv must be populated for soft blend");
            let proj = if let Some((qkv_m, _)) = merged_override {
                fast_linear(qkv_m, x)
            } else {
                fast_linear(&self.qkv_gate, x)
            };
            let q_raw = proj.clone().slice([0..b, 0..n, 0..q_w]);
            let k_raw = proj.clone().slice([0..b, 0..n, q_w..q_w + kv_w]);
            let v_raw = proj.clone().slice([0..b, 0..n, q_w + kv_w..q_w + 2 * kv_w]);
            let gate_raw = proj.slice([0..b, 0..n, q_w + 2 * kv_w..q_w + 2 * kv_w + heads]);

            let q_normed = self
                .q_norm
                .forward(q_raw.reshape([b, n, heads, dim]), output_dtype);
            let k_normed = self
                .k_norm
                .forward(k_raw.reshape([b, n, kv, dim]), output_dtype);
            let v_self = v_raw.reshape([b, n, kv, dim]).swap_dims(1, 2);
            let (cos2, sin2) = self.rope_slice(position, n, &device);
            let q = self.apply_rope_bnhd(q_normed, &cos2, &sin2, output_dtype);
            let k_self = self.apply_rope_bnhd(k_normed, &cos2, &sin2, output_dtype);

            let LayerState::WindowedAttention(self_kv) = state else {
                unreachable!("u-lfm3 soft-blend cross layer uses WindowedAttention state");
            };
            let prev = self_kv.len();
            let (k_self_all, v_self_all) = self_kv.append(k_self, v_self, prev);
            let total_k = k_self_all.dims()[2];
            let k_c = k_cross_all.clone().slice([0..b, 0..kv, 0..total_k, 0..dim]);
            let v_c = v_cross_all.clone().slice([0..b, 0..kv, 0..total_k, 0..dim]);
            let k_blend = (k_self_all.cast(FloatDType::F32) * (1.0 - alpha)
                + k_c.cast(FloatDType::F32) * alpha)
                .cast(output_dtype);
            let v_blend = (v_self_all.cast(FloatDType::F32) * (1.0 - alpha)
                + v_c.cast(FloatDType::F32) * alpha)
                .cast(output_dtype);
            let att = tensor::attention(
                q,
                k_blend,
                v_blend,
                AttentionOptions {
                    causal: true,
                    offset: position,
                    window: cross_window,
                    ..Default::default()
                },
            );
            (att, gate_raw)
        };

        let gated = attended.swap_dims(1, 2) * sigmoid(gate_raw).reshape([b, n, heads, 1]);
        let gated_flat = gated.reshape([b, n, q_w]);
        if let Some((_, out_m)) = merged_override {
            fast_linear(out_m, gated_flat)
        } else {
            fast_linear(&self.out, gated_flat)
        }
    }
}

struct MergedLayerLinears {
    op_in: Linear,
    op_out: Linear,
    cross_q_gate: Option<Linear>,
    w1_w3: Linear,
    w2: Linear,
}

enum Operator {
    Conv(ShortConv),
    Attention(Attention),
}
pub(crate) struct Layer {
    operator: Operator,
    operator_norm: RmsNorm,
    post_operator_norm: Option<RmsNorm>,
    ffn_norm: RmsNorm,
    post_ffn_norm: Option<RmsNorm>,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    fused_w1_w3: Option<Linear>,
}
struct MlpInCapture {
    start: usize,
    tensor: Option<Tensor<3>>,
}

/// Captured per-layer intermediate GPU tensors for `DepthDecoder` in-place BaseRSI fitting.
/// Kept on device so callers can batch across frames/passes before a single readback.
pub(crate) struct DepthLayerCapture {
    pub(crate) mlpin: Option<Tensor<3>>,
    pub(crate) output: Option<Tensor<3>>,
    pub(crate) neuron_abs_sum: Option<Tensor<1>>,
}

/// Cached host FP32 copies of one `Layer`'s base SwiGLU weights so gamma line search avoids
/// repeated GPU-to-CPU weight downloads.
#[derive(Clone, Debug)]
pub struct SwiGluHostBase {
    pub hidden: usize,
    pub inter: usize,
    pub w1: Vec<f32>,
    pub w3: Vec<f32>,
    pub w2: Vec<f32>,
}

/// Reversible backup of a `Layer`'s three SwiGLU projection matrices (`w1`, `w2`, `w3`).
pub struct SwiGluBackup {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl Clone for SwiGluBackup {
    fn clone(&self) -> Self {
        Self {
            w1: Linear::from_parts(self.w1.weight().clone().transpose(), None),
            w2: Linear::from_parts(self.w2.weight().clone().transpose(), None),
            w3: Linear::from_parts(self.w3.weight().clone().transpose(), None),
        }
    }
}

impl Layer {
    pub(crate) fn snapshot_swiglu(&self) -> SwiGluBackup {
        SwiGluBackup {
            w1: Linear::from_parts(self.w1.weight().clone().transpose(), None),
            w2: Linear::from_parts(self.w2.weight().clone().transpose(), None),
            w3: Linear::from_parts(self.w3.weight().clone().transpose(), None),
        }
    }

    pub(crate) fn restore_swiglu(&mut self, backup: &SwiGluBackup) {
        self.w1 = Linear::from_parts(backup.w1.weight().clone().transpose(), None);
        self.w2 = Linear::from_parts(backup.w2.weight().clone().transpose(), None);
        self.w3 = Linear::from_parts(backup.w3.weight().clone().transpose(), None);
    }

    pub(crate) fn w2_col_norms(&self) -> Result<Vec<f32>> {
        // Linear::weight is [input=inter, output=hidden]; each row j is checkpoint column j.
        let w = self.w2.weight().clone().cast(FloatDType::F32);
        let [inter, hidden] = w.dims();
        let data = w
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read w2 weights: {e}")))?;
        let mut norms = Vec::with_capacity(inter);
        for row in 0..inter {
            let mut sum = 0.0_f64;
            let base = row * hidden;
            for col in 0..hidden {
                let v = f64::from(data[base + col]);
                sum += v * v;
            }
            norms.push(sum.sqrt() as f32);
        }
        Ok(norms)
    }

    pub(crate) fn snapshot_swiglu_host(&self) -> Result<SwiGluHostBase> {
        let [hidden, inter] = self.w1.weight().dims();
        let w1 = self
            .w1
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w1: {e}")))?;
        let w3 = self
            .w3
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w3: {e}")))?;
        let w2 = self
            .w2
            .weight()
            .clone()
            .transpose()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read ffn w2: {e}")))?;
        Ok(SwiGluHostBase {
            hidden,
            inter,
            w1,
            w3,
            w2,
        })
    }

    pub(crate) fn apply_swiglu_inplace_from_base(
        &mut self,
        base: &SwiGluHostBase,
        neuron_indices: &[usize],
        w1_rows: &[f32],
        w3_rows: &[f32],
        w2_cols: &[f32],
    ) -> Result<()> {
        let (hidden, inter) = (base.hidden, base.inter);
        let k = neuron_indices.len();
        if k == 0
            || w1_rows.len() != k * hidden
            || w3_rows.len() != k * hidden
            || w2_cols.len() != hidden * k
        {
            return Err(Error::Config(
                "invalid SwiGLU in-place patch dimensions".into(),
            ));
        }
        let device = self.w1.weight().device();
        let dtype = self.w1.weight().dtype();

        let mut w1_buf = base.w1.clone();
        let mut w3_buf = base.w3.clone();
        for (j, &ni) in neuron_indices.iter().enumerate() {
            if ni >= inter {
                return Err(Error::Config("neuron index out of bounds".into()));
            }
            w1_buf[ni * hidden..(ni + 1) * hidden]
                .copy_from_slice(&w1_rows[j * hidden..(j + 1) * hidden]);
            w3_buf[ni * hidden..(ni + 1) * hidden]
                .copy_from_slice(&w3_rows[j * hidden..(j + 1) * hidden]);
        }
        let mut w2_buf = base.w2.clone();
        for row in 0..hidden {
            let row_off = row * inter;
            let src_off = row * k;
            for (j, &ni) in neuron_indices.iter().enumerate() {
                w2_buf[row_off + ni] = w2_cols[src_off + j];
            }
        }
        self.w1 = Linear::from_parts(
            Tensor::<2>::from_data(TensorData::new(w1_buf, [inter, hidden]), &device).cast(dtype),
            None,
        );
        self.w3 = Linear::from_parts(
            Tensor::<2>::from_data(TensorData::new(w3_buf, [inter, hidden]), &device).cast(dtype),
            None,
        );
        self.w2 = Linear::from_parts(
            Tensor::<2>::from_data(TensorData::new(w2_buf, [hidden, inter]), &device).cast(dtype),
            None,
        );
        Ok(())
    }

    pub(crate) fn apply_swiglu_inplace(
        &mut self,
        neuron_indices: &[usize],
        w1_rows: &[f32],
        w3_rows: &[f32],
        w2_cols: &[f32],
    ) -> Result<()> {
        let base = self.snapshot_swiglu_host()?;
        self.apply_swiglu_inplace_from_base(&base, neuron_indices, w1_rows, w3_rows, w2_cols)
    }

    pub(crate) fn forward_with_depth_trace(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        capture_io: bool,
        count_neurons: bool,
        patch_delta: Option<Tensor<3>>,
    ) -> Result<(Tensor<3>, Option<DepthLayerCapture>)> {
        let dtype = tensor::dtype(&x);
        let normalized_op = self.operator_norm.forward(x.clone(), dtype);
        let y_op = match (&self.operator, state) {
            (Operator::Conv(conv), LayerState::Conv(state)) => {
                conv.forward_with_lora(normalized_op, state, None, None, None)
            }
            (Operator::Attention(attn), attn_state) => attn.forward_with_lora(
                normalized_op,
                attn_state,
                position,
                causal,
                None,
                None,
                None,
            ),
            _ => unreachable!("cache created for this model"),
        };
        let y_op = self
            .post_operator_norm
            .as_ref()
            .map_or(y_op.clone(), |norm| norm.forward(y_op, dtype));
        let x = x + y_op;
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        let mlpin = capture_io.then(|| normalized.clone().cast(FloatDType::F32));
        let gate = silu(self.w1.forward(normalized.clone()));
        let up = self.w3.forward(normalized);
        let act = gate * up;
        let neuron_abs_sum = if count_neurons {
            let [_, _, inter] = act.dims();
            Some(
                act.clone()
                    .cast(FloatDType::F32)
                    .abs()
                    .sum_dim(0)
                    .sum_dim(1)
                    .reshape([inter]),
            )
        } else {
            None
        };
        let y = self.w2.forward(act);
        let y = self
            .post_ffn_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let mut out = x + y;
        if let Some(delta) = patch_delta {
            out = (out.cast(FloatDType::F32) + delta.cast(FloatDType::F32)).cast(dtype);
        }
        let cap = if capture_io || count_neurons {
            let output = capture_io.then(|| out.clone().cast(FloatDType::F32));
            Some(DepthLayerCapture {
                mlpin,
                output,
                neuron_abs_sum,
            })
        } else {
            None
        };
        Ok((out, cap))
    }

    pub(crate) fn load_named(
        w: &impl WeightSource,
        prefix: &str,
        c: &TextConfig,
        i: usize,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        let name = format!("{prefix}.layers.{i}");
        let h = c.hidden_size;
        let m = c.intermediate_size;
        let kind = c.layer_types[i].as_str();
        let operator = if kind == "conv" {
            Operator::Conv(ShortConv::load(w, &format!("{name}.conv"), c, p, d)?)
        } else {
            Operator::Attention(Attention::load(
                w,
                &format!("{name}.self_attn"),
                c,
                kind,
                p,
                d,
            )?)
        };
        let sandwich = |suffix: &str| -> Result<Option<RmsNorm>> {
            if c.use_sandwich_norm {
                Ok(Some(norm(
                    w,
                    &format!("{name}.{suffix}"),
                    h,
                    c.norm_eps,
                    d,
                )?))
            } else {
                Ok(None)
            }
        };
        let w1 = Linear::load(w, &format!("{name}.feed_forward.w1"), h, m, false, p, d)?;
        let w2 = Linear::load(w, &format!("{name}.feed_forward.w2"), m, h, false, p, d)?;
        let w3 = Linear::load(w, &format!("{name}.feed_forward.w3"), h, m, false, p, d)?;
        // Backbone layers keep a fused [w1; w3] projection (DepthDecoder patches w1/w2/w3 in-place).
        let fused_w1_w3 = (prefix == PREFIX).then(|| concat_linear_outputs(&[&w1, &w3]));
        Ok(Self {
            operator,
            operator_norm: norm(w, &format!("{name}.operator_norm"), h, c.norm_eps, d)?,
            post_operator_norm: sandwich("post_operator_norm")?,
            ffn_norm: norm(w, &format!("{name}.ffn_norm"), h, c.norm_eps, d)?,
            post_ffn_norm: sandwich("post_ffn_norm")?,
            w1,
            w2,
            w3,
            fused_w1_w3,
        })
    }
    fn build_merged_linears(
        &self,
        lora: &LayerLoopLoRA,
        pass_ctx: Option<(usize, usize)>,
    ) -> MergedLayerLinears {
        let (op_in, op_out) = match &self.operator {
            Operator::Conv(conv) => (
                merge_linear_with_lora(&conv.input, lora.conv_in.as_ref(), pass_ctx),
                merge_linear_with_lora(&conv.output, lora.conv_out.as_ref(), pass_ctx),
            ),
            Operator::Attention(attn) => {
                let q_m = merge_linear_with_lora(&attn.q, lora.q_proj.as_ref(), pass_ctx);
                let k_m = merge_linear_with_lora(&attn.k, lora.k_proj.as_ref(), pass_ctx);
                let v_m = merge_linear_with_lora(&attn.v, lora.v_proj.as_ref(), pass_ctx);
                (
                    concat_linear_outputs(&[&q_m, &k_m, &v_m, &attn.gate]),
                    merge_linear_with_lora(&attn.out, lora.o_proj.as_ref(), pass_ctx),
                )
            }
        };
        let w1_m = merge_linear_with_lora(&self.w1, lora.w1.as_ref(), pass_ctx);
        let w3_m = merge_linear_with_lora(&self.w3, lora.w3.as_ref(), pass_ctx);
        let w1_w3 = concat_linear_outputs(&[&w1_m, &w3_m]);
        let w2 = merge_linear_with_lora(&self.w2, lora.w2.as_ref(), pass_ctx);
        MergedLayerLinears {
            op_in,
            op_out,
            cross_q_gate: None,
            w1_w3,
            w2,
        }
    }
    fn build_merged_umolt_linears(
        &self,
        lora: &LayerUMoltLoRA,
        is_cross_layer: bool,
    ) -> MergedLayerLinears {
        let (op_in, op_out, cross_q_gate) = match &self.operator {
            Operator::Conv(conv) => (
                merge_linear_with_simple_lora(&conv.input, lora.conv_in.as_ref()),
                merge_linear_with_simple_lora(&conv.output, lora.conv_out.as_ref()),
                None,
            ),
            Operator::Attention(attn) => {
                let q_m = merge_linear_with_simple_lora(&attn.q, lora.q_proj.as_ref());
                let k_m = Linear::from_parts(attn.k.weight().clone().transpose(), None);
                let v_m = Linear::from_parts(attn.v.weight().clone().transpose(), None);
                let cross_qg = is_cross_layer.then(|| concat_linear_outputs(&[&q_m, &attn.gate]));
                (
                    concat_linear_outputs(&[&q_m, &k_m, &v_m, &attn.gate]),
                    merge_linear_with_simple_lora(&attn.out, lora.o_proj.as_ref()),
                    cross_qg,
                )
            }
        };
        let w1_m = merge_linear_with_simple_lora(&self.w1, lora.w1.as_ref());
        let w3_m = merge_linear_with_simple_lora(&self.w3, lora.w3.as_ref());
        let w1_w3 = concat_linear_outputs(&[&w1_m, &w3_m]);
        let w2 = merge_linear_with_simple_lora(&self.w2, lora.w2.as_ref());
        MergedLayerLinears {
            op_in,
            op_out,
            cross_q_gate,
            w1_w3,
            w2,
        }
    }
    fn base_cross_q_gate(&self) -> Option<Linear> {
        match &self.operator {
            Operator::Attention(attn) => Some(concat_linear_outputs(&[&attn.q, &attn.gate])),
            Operator::Conv(_) => None,
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_umolt_decoder(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        cross_kv: Option<&mut CrossPagedCache>,
        position: usize,
        alpha: f32,
        cross_window: Option<usize>,
        q_gate_override: Option<&Linear>,
        merged: Option<&MergedLayerLinears>,
        rekey: Option<(&LoadedReKeyBank, usize)>,
        capture_mlpin: Option<&mut MlpInCapture>,
    ) -> Tensor<3> {
        let dtype = tensor::dtype(&x);
        let normalized = self.operator_norm.forward(x.clone(), dtype);
        let op_override = merged.map(|m| (&m.op_in, &m.op_out));
        let y = match (&self.operator, cross_kv) {
            (Operator::Attention(attn), Some(ckv)) if alpha > 0.0 => attn.forward_cross(
                normalized,
                state,
                ckv,
                position,
                alpha,
                cross_window,
                q_gate_override,
                op_override,
            ),
            (Operator::Conv(conv), _) => {
                let LayerState::Conv(cs) = state else {
                    unreachable!("conv layer state");
                };
                conv.forward_with_lora(normalized, cs, None, None, op_override)
            }
            (Operator::Attention(attn), _) => {
                attn.forward_with_lora(normalized, state, position, true, None, None, op_override)
            }
        };
        let y = self
            .post_operator_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let x = x + y;
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        if let Some(cap) = capture_mlpin {
            let [_, seq_len, h] = normalized.dims();
            if cap.start < seq_len {
                cap.tensor = Some(
                    normalized
                        .clone()
                        .slice([0..1, cap.start..seq_len, 0..h])
                        .cast(FloatDType::F32),
                );
            }
        }
        let rekey_mlpin = rekey.map(|_| normalized.clone());
        let y = if let Some(m) = merged {
            let gate_up = fast_linear(&m.w1_w3, normalized);
            let act = {
                #[cfg(any(feature = "wgpu", feature = "metal"))]
                {
                    crate::metal_ops::try_swiglu_split_f16(&gate_up).unwrap_or_else(|| {
                        let [b, n, two_m] = gate_up.dims();
                        let half = two_m / 2;
                        silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                            * gate_up.slice([0..b, 0..n, half..two_m])
                    })
                }
                #[cfg(not(any(feature = "wgpu", feature = "metal")))]
                {
                    let [b, n, two_m] = gate_up.dims();
                    let half = two_m / 2;
                    silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                        * gate_up.slice([0..b, 0..n, half..two_m])
                }
            };
            fast_linear(&m.w2, act)
        } else if let Some(w13) = &self.fused_w1_w3 {
            let gate_up = fast_linear(w13, normalized);
            let act = {
                #[cfg(any(feature = "wgpu", feature = "metal"))]
                {
                    crate::metal_ops::try_swiglu_split_f16(&gate_up).unwrap_or_else(|| {
                        let [b, n, two_m] = gate_up.dims();
                        let half = two_m / 2;
                        silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                            * gate_up.slice([0..b, 0..n, half..two_m])
                    })
                }
                #[cfg(not(any(feature = "wgpu", feature = "metal")))]
                {
                    let [b, n, two_m] = gate_up.dims();
                    let half = two_m / 2;
                    silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                        * gate_up.slice([0..b, 0..n, half..two_m])
                }
            };
            fast_linear(&self.w2, act)
        } else {
            let gate = silu(fast_linear(&self.w1, normalized.clone()));
            let up = fast_linear(&self.w3, normalized);
            fast_linear(&self.w2, gate * up)
        };
        let y = self
            .post_ffn_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let y = if let Some((bank, step_idx)) = rekey {
            bank.apply_step(step_idx, rekey_mlpin.expect("mlpin saved for rekey"), y)
        } else {
            y
        };
        x + y
    }
    pub(crate) fn new_state(&self) -> LayerState {
        match &self.operator {
            Operator::Conv(_) => LayerState::Conv(None),
            Operator::Attention(attn) => {
                if attn.window.is_none() {
                    LayerState::PagedAttention(DecodeCache::new(true))
                } else {
                    LayerState::WindowedAttention(KvCache::default())
                }
            }
        }
    }
    pub(crate) fn forward(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
    ) -> Tensor<3> {
        self.forward_with_adapters(x, state, position, causal, None, None, None, None, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_with_adapters(
        &self,
        x: Tensor<3>,
        state: &mut LayerState,
        position: usize,
        causal: bool,
        loop_lora: Option<&LayerLoopLoRA>,
        pass_ctx: Option<(usize, usize)>,
        merged: Option<&MergedLayerLinears>,
        rekey: Option<(&LoadedReKeyBank, usize)>,
        capture_mlpin: Option<&mut MlpInCapture>,
    ) -> Tensor<3> {
        let dtype = tensor::dtype(&x);
        let normalized = self.operator_norm.forward(x.clone(), dtype);
        let op_override = merged.map(|m| (&m.op_in, &m.op_out));
        let y = match (&self.operator, state) {
            (Operator::Conv(conv), LayerState::Conv(state)) => {
                conv.forward_with_lora(normalized, state, loop_lora, pass_ctx, op_override)
            }
            (Operator::Attention(attn), attn_state) => attn.forward_with_lora(
                normalized,
                attn_state,
                position,
                causal,
                loop_lora,
                pass_ctx,
                op_override,
            ),
            _ => unreachable!("cache created for this model"),
        };
        let y = self
            .post_operator_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let x = x + y;
        let normalized = self.ffn_norm.forward(x.clone(), dtype);
        if let Some(cap) = capture_mlpin {
            let [_, seq_len, h] = normalized.dims();
            if cap.start < seq_len {
                cap.tensor = Some(
                    normalized
                        .clone()
                        .slice([0..1, cap.start..seq_len, 0..h])
                        .cast(FloatDType::F32),
                );
            }
        }
        let y = if let Some(m) = merged {
            let gate_up = fast_linear(&m.w1_w3, normalized.clone());
            let act = {
                #[cfg(any(feature = "wgpu", feature = "metal"))]
                {
                    crate::metal_ops::try_swiglu_split_f16(&gate_up).unwrap_or_else(|| {
                        let [b, n, two_m] = gate_up.dims();
                        let half = two_m / 2;
                        silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                            * gate_up.slice([0..b, 0..n, half..two_m])
                    })
                }
                #[cfg(not(any(feature = "wgpu", feature = "metal")))]
                {
                    let [b, n, two_m] = gate_up.dims();
                    let half = two_m / 2;
                    silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                        * gate_up.slice([0..b, 0..n, half..two_m])
                }
            };
            fast_linear(&m.w2, act)
        } else if loop_lora.is_none() {
            if let Some(w13) = &self.fused_w1_w3 {
                let gate_up = fast_linear(w13, normalized.clone());
                let act = {
                    #[cfg(any(feature = "wgpu", feature = "metal"))]
                    {
                        crate::metal_ops::try_swiglu_split_f16(&gate_up).unwrap_or_else(|| {
                            let [b, n, two_m] = gate_up.dims();
                            let half = two_m / 2;
                            silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                                * gate_up.slice([0..b, 0..n, half..two_m])
                        })
                    }
                    #[cfg(not(any(feature = "wgpu", feature = "metal")))]
                    {
                        let [b, n, two_m] = gate_up.dims();
                        let half = two_m / 2;
                        silu(gate_up.clone().slice([0..b, 0..n, 0..half]))
                            * gate_up.slice([0..b, 0..n, half..two_m])
                    }
                };
                fast_linear(&self.w2, act)
            } else {
                let gate = silu(fast_linear(&self.w1, normalized.clone()));
                let up = fast_linear(&self.w3, normalized.clone());
                fast_linear(&self.w2, gate * up)
            }
        } else {
            let gate = silu(apply_linear_with_lora(
                &self.w1,
                loop_lora.and_then(|l| l.w1.as_ref()),
                normalized.clone(),
                pass_ctx,
            ));
            let up = apply_linear_with_lora(
                &self.w3,
                loop_lora.and_then(|l| l.w3.as_ref()),
                normalized.clone(),
                pass_ctx,
            );
            apply_linear_with_lora(
                &self.w2,
                loop_lora.and_then(|l| l.w2.as_ref()),
                gate * up,
                pass_ctx,
            )
        };
        let y = self
            .post_ffn_norm
            .as_ref()
            .map_or(y.clone(), |norm| norm.forward(y, dtype));
        let y = if let Some((bank, step_idx)) = rekey {
            bank.apply_step(step_idx, normalized, y)
        } else {
            y
        };
        x + y
    }
}

/// The official text backbone, also used to accept projected media embeddings.
pub struct TextModel {
    id: u64,
    config: TextConfig,
    precision: Precision,
    embeddings: Embedding,
    layers: Vec<Layer>,
    final_norm: RmsNorm,
    loop_adapter: Option<LoadedLoopAdapter>,
    merged_core_passes: Vec<Vec<MergedLayerLinears>>,
    merged_coda: Vec<Option<MergedLayerLinears>>,
    umolt_adapter: Option<LoadedUMoltAdapter>,
    merged_umolt_enc_prompt: Vec<Option<MergedLayerLinears>>,
    merged_umolt_dec: Vec<Option<MergedLayerLinears>>,
    base_cross_q_gate: Vec<Option<Linear>>,
    rekey_bank: Option<LoadedReKeyBank>,
    device: Device,
}
impl TextModel {
    pub fn load(directory: &Path, precision: Precision, device: &Device) -> Result<Self> {
        let config = Config::load(directory)?;
        let weights = Weights::open(directory)?;
        let mut model =
            Self::from_weights(&weights, config.text_config.clone(), precision, device)?;
        if directory.join("loop_config.json").is_file() {
            let embedded = LoadedLoopAdapter::load_embedded(
                directory,
                &weights,
                &config.text_config,
                None,
                device,
            )?;
            model.install_loop_adapter(embedded)?;
        } else if directory.join("umolt_config.json").is_file() {
            let embedded = LoadedUMoltAdapter::load_embedded(
                directory,
                &weights,
                &config.text_config,
                precision,
                None,
                device,
            )?;
            model.install_umolt_adapter(embedded)?;
        }
        Ok(model)
    }
    pub fn from_weights(
        w: &impl WeightSource,
        config: TextConfig,
        precision: Precision,
        device: &Device,
    ) -> Result<Self> {
        // Validate even if the config was supplied by the caller.
        let checked = Config {
            model_type: "lfm3_omni".into(),
            text_config: config,
        };
        checked.validate()?;
        let c = checked.text_config;
        let embeddings = Embedding::load(
            w,
            &format!("{PREFIX}.embed_tokens.weight"),
            c.vocab_size,
            c.hidden_size,
            precision,
            device,
        )?;
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load_named(w, PREFIX, &c, i, precision, device))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = norm(
            w,
            &format!("{PREFIX}.embedding_norm"),
            c.hidden_size,
            c.norm_eps,
            device,
        )?;
        Ok(Self {
            id: NEXT_MODEL.fetch_add(1, Ordering::Relaxed),
            config: c,
            precision,
            embeddings,
            layers,
            final_norm,
            loop_adapter: None,
            merged_core_passes: Vec::new(),
            merged_coda: Vec::new(),
            umolt_adapter: None,
            merged_umolt_enc_prompt: Vec::new(),
            merged_umolt_dec: Vec::new(),
            base_cross_q_gate: Vec::new(),
            rekey_bank: None,
            device: device.clone(),
        })
    }
    pub fn new_cache(&self) -> TextCache {
        let storage = if let Some(adapter) = &self.loop_adapter {
            let cs = adapter.config.core_start;
            let ce = adapter.config.core_end;
            let depth = adapter.runtime.depth;
            let prelude = self.layers[..cs].iter().map(Layer::new_state).collect();
            let core_passes = (0..depth)
                .map(|_| self.layers[cs..ce].iter().map(Layer::new_state).collect())
                .collect();
            let coda = self.layers[ce..].iter().map(Layer::new_state).collect();
            CacheStorage::Looped {
                prelude,
                core_passes,
                coda,
            }
        } else if let Some(adapter) = &self.umolt_adapter {
            let split = adapter.config.split_layer;
            let encoder = self.layers[..split].iter().map(Layer::new_state).collect();
            let decoder_local = self.layers[split..]
                .iter()
                .enumerate()
                .map(|(d_idx, layer)| {
                    if adapter.cross_overlays[d_idx].is_some() {
                        LayerState::WindowedAttention(KvCache::default())
                    } else {
                        layer.new_state()
                    }
                })
                .collect();
            let cross_kv = adapter
                .cross_overlays
                .iter()
                .map(|ov| ov.as_ref().map(|_| CrossPagedCache::default()))
                .collect();
            CacheStorage::UMolt {
                encoder,
                decoder_local,
                cross_kv,
                decoder_pos: 0,
                decoder_skipped_tokens: 0,
            }
        } else {
            CacheStorage::Linear(self.layers.iter().map(Layer::new_state).collect())
        };
        TextCache {
            model_id: self.id,
            length: 0,
            storage,
        }
    }
    pub fn text_config(&self) -> &TextConfig {
        &self.config
    }
    fn has_any_conv_lora(&self) -> bool {
        self.layers.iter().any(|layer| {
            matches!(
                &layer.operator,
                Operator::Conv(ShortConv { lora: Some(_), .. })
            )
        })
    }
    /// Load and attach a validated `loop-lfm3-v1` adapter directory.
    /// Mutually exclusive with speech `ConvLoRA`; invalidates all existing caches.
    pub fn install_loop_adapter_from_dir(
        &mut self,
        directory: &Path,
        runtime_override: Option<LoopRuntimeOptions>,
    ) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install loop adapter while a speech ConvLoRA is active".into(),
            ));
        }
        let adapter =
            LoadedLoopAdapter::load(directory, &self.config, runtime_override, &self.device)?;
        self.install_loop_adapter(adapter)
    }
    fn rebuild_merged_loop_weights(&mut self) {
        self.merged_core_passes.clear();
        self.merged_coda.clear();
        let Some(adapter) = &self.loop_adapter else {
            return;
        };
        let depth = adapter.runtime.depth;
        if depth < 2 {
            return;
        }
        let cs = adapter.config.core_start;
        let ce = adapter.config.core_end;
        // Pre-merge Core LoRA weights for T=2 (1 extra copy of core layers) or small models;
        // Coda LoRA is depth-independent for all depth >= 2.
        if depth == 2 || self.config.hidden_size < 1024 {
            for p in 1..depth {
                let p_idx = p - 1;
                let rem_idx = depth - 1 - p;
                let pass_merged: Vec<MergedLayerLinears> = self.layers[cs..ce]
                    .iter()
                    .enumerate()
                    .map(|(idx, layer)| {
                        layer.build_merged_linears(&adapter.core_loras[idx], Some((p_idx, rem_idx)))
                    })
                    .collect();
                self.merged_core_passes.push(pass_merged);
            }
        }
        self.merged_coda = self.layers[ce..]
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                adapter.coda_loras[idx]
                    .as_ref()
                    .map(|lora| layer.build_merged_linears(lora, None))
            })
            .collect();
    }
    /// Attach an already-validated `LoadedLoopAdapter` and invalidate prior caches.
    pub fn install_loop_adapter(&mut self, adapter: LoadedLoopAdapter) -> Result<()> {
        if self.has_any_conv_lora() || self.umolt_adapter.is_some() {
            return Err(Error::Config(
                "cannot install loop adapter while a speech ConvLoRA or u-lfm3 adapter is active"
                    .into(),
            ));
        }
        adapter.config.validate(&self.config)?;
        adapter.runtime.validate()?;
        if let Some(bank) = &self.rekey_bank {
            bank.config
                .validate(&self.config, Some(&adapter.config), adapter.runtime.depth)?;
        }
        self.loop_adapter = Some(adapter);
        self.rebuild_merged_loop_weights();
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    /// Update loop inference controls (depth, LoopCD, anchor_only) and invalidate prior caches.
    pub fn set_loop_runtime(&mut self, runtime: LoopRuntimeOptions) -> Result<()> {
        runtime.validate()?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or_else(|| Error::Config("no loop adapter is installed".into()))?;
        if let Some(bank) = &self.rekey_bank {
            bank.config
                .validate(&self.config, Some(&adapter.config), runtime.depth)?;
        }
        let adapter = self
            .loop_adapter
            .as_mut()
            .ok_or_else(|| Error::Config("no loop adapter is installed".into()))?;
        adapter.runtime = runtime;
        self.rebuild_merged_loop_weights();
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    /// Remove the installed loop adapter, restoring the stock 24-layer path and invalidating caches.
    pub fn clear_loop_adapter(&mut self) {
        if self.loop_adapter.take().is_some() {
            self.merged_core_passes.clear();
            self.merged_coda.clear();
            self.rekey_bank = None;
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn loop_runtime(&self) -> Option<LoopRuntimeOptions> {
        self.loop_adapter.as_ref().map(|a| a.runtime)
    }
    pub fn loop_adapter_config(&self) -> Option<&crate::loop_adapter::LoopAdapterConfig> {
        self.loop_adapter.as_ref().map(|a| &a.config)
    }
    pub fn active_depth(&self) -> usize {
        self.loop_adapter.as_ref().map_or(1, |a| a.runtime.depth)
    }
    pub fn unrolled_steps(&self) -> Vec<UnrolledStep> {
        if let Some(adapter) = &self.loop_adapter {
            unrolled_steps(
                self.config.num_hidden_layers,
                adapter.config.core_start,
                adapter.config.core_end,
                adapter.runtime.depth,
            )
        } else {
            unrolled_steps(self.config.num_hidden_layers, 0, 0, 1)
        }
    }
    /// Load and attach a validated `rekey-lfm3-v1` residual key bank directory.
    /// Composes with `loop-lfm3-v1` and `u-lfm3-v1` (`loop_depth = 1`, e.g. 12-step Decoder `L12..23`);
    /// mutually exclusive with legacy speech `ConvLoRA`.
    pub fn install_rekey_bank_from_dir(&mut self, directory: &Path) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install rekey bank while a speech ConvLoRA is active".into(),
            ));
        }
        let bank = LoadedReKeyBank::load(
            directory,
            &self.config,
            self.loop_adapter.as_ref().map(|a| &a.config),
            self.active_depth(),
            &self.device,
        )?;
        self.install_rekey_bank(bank)
    }
    /// Attach an already-validated device-resident `LoadedReKeyBank`.
    pub fn install_rekey_bank(&mut self, bank: LoadedReKeyBank) -> Result<()> {
        if self.has_any_conv_lora() {
            return Err(Error::Config(
                "cannot install rekey bank while a speech ConvLoRA is active".into(),
            ));
        }
        bank.config.validate(
            &self.config,
            self.loop_adapter.as_ref().map(|a| &a.config),
            self.active_depth(),
        )?;
        self.rekey_bank = Some(bank);
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    /// Fast scalar gamma override for held-out KL line search without re-uploading weights.
    pub fn set_rekey_gamma(&mut self, gamma: f32) -> Result<()> {
        if !gamma.is_finite() {
            return Err(Error::Config("rekey gamma must be finite".into()));
        }
        let bank = self
            .rekey_bank
            .as_mut()
            .ok_or_else(|| Error::Config("no rekey bank is installed".into()))?;
        bank.gamma = gamma;
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    /// Remove any active `rekey-lfm3-v1` bank and invalidate caches.
    pub fn clear_rekey_bank(&mut self) {
        if self.rekey_bank.take().is_some() {
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn rebuild_merged_umolt_weights(&mut self) {
        self.merged_umolt_enc_prompt.clear();
        self.merged_umolt_dec.clear();
        self.base_cross_q_gate.clear();
        let Some(adapter) = &self.umolt_adapter else {
            return;
        };
        let split = adapter.config.split_layer;
        self.merged_umolt_enc_prompt = self.layers[..split]
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                adapter.encoder_ffn_loras[l]
                    .as_ref()
                    .map(|lora| layer.build_merged_umolt_linears(lora, false))
            })
            .collect();
        self.merged_umolt_dec = self.layers[split..]
            .iter()
            .enumerate()
            .map(|(d_idx, layer)| {
                let is_cross = adapter.cross_overlays[d_idx].is_some();
                adapter.decoder_loras[d_idx]
                    .as_ref()
                    .map(|lora| layer.build_merged_umolt_linears(lora, is_cross))
            })
            .collect();
        self.base_cross_q_gate = self.layers[split..]
            .iter()
            .enumerate()
            .map(|(d_idx, layer)| {
                adapter.cross_overlays[d_idx]
                    .as_ref()
                    .and_then(|_| layer.base_cross_q_gate())
            })
            .collect();
    }

    /// Load and attach a validated `u-lfm3-v1` adapter directory (12/12 Cross-Global + 802-tok tail skip).
    /// Composes with `rekey-lfm3-v1` (`loop_depth = 1`); mutually exclusive with `ConvLoRA` and `loop-lfm3-v1`.
    pub fn install_umolt_adapter_from_dir(
        &mut self,
        directory: &Path,
        runtime_override: Option<UMoltRuntimeOptions>,
    ) -> Result<()> {
        if self.has_any_conv_lora() || self.loop_adapter.is_some() {
            return Err(Error::Config(
                "cannot install u-lfm3 adapter while ConvLoRA or loop_adapter is active".into(),
            ));
        }
        let adapter = LoadedUMoltAdapter::load(
            directory,
            &self.config,
            self.precision,
            runtime_override,
            &self.device,
        )?;
        self.install_umolt_adapter(adapter)
    }

    /// Attach an already-validated `LoadedUMoltAdapter` and invalidate prior caches.
    pub fn install_umolt_adapter(&mut self, adapter: LoadedUMoltAdapter) -> Result<()> {
        if self.has_any_conv_lora() || self.loop_adapter.is_some() {
            return Err(Error::Config(
                "cannot install u-lfm3 adapter while ConvLoRA or loop_adapter is active".into(),
            ));
        }
        adapter.config.validate(&self.config)?;
        adapter.runtime.validate()?;
        if let Some(bank) = &self.rekey_bank {
            bank.config.validate(&self.config, None, 1)?;
        }
        self.umolt_adapter = Some(adapter);
        self.rebuild_merged_umolt_weights();
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Update `u-lfm3-v1` inference controls and invalidate prior caches.
    pub fn set_umolt_runtime(&mut self, runtime: UMoltRuntimeOptions) -> Result<()> {
        runtime.validate()?;
        let adapter = self
            .umolt_adapter
            .as_mut()
            .ok_or_else(|| Error::Config("no u-lfm3 adapter is installed".into()))?;
        adapter.runtime = runtime;
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Remove any active `u-lfm3-v1` adapter, restoring the stock 24-layer path and invalidating caches.
    pub fn clear_umolt_adapter(&mut self) {
        if self.umolt_adapter.take().is_some() {
            self.merged_umolt_enc_prompt.clear();
            self.merged_umolt_dec.clear();
            self.base_cross_q_gate.clear();
            self.rekey_bank = None;
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn umolt_adapter_config(&self) -> Option<&UMoltConfig> {
        self.umolt_adapter.as_ref().map(|a| &a.config)
    }

    pub fn umolt_runtime(&self) -> Option<UMoltRuntimeOptions> {
        self.umolt_adapter.as_ref().map(|a| a.runtime)
    }
    pub fn rekey_bank(&self) -> Option<&LoadedReKeyBank> {
        self.rekey_bank.as_ref()
    }
    /// Install explicitly supplied low-rank weights at a conversation boundary.
    /// Callers must verify provenance and their candidate gate before invoking this method.
    pub fn install_conv_lora(
        &mut self,
        layer: usize,
        rank: usize,
        a: &[f32],
        b: &[f32],
    ) -> Result<()> {
        let width = self.config.hidden_size;
        if rank == 0
            || rank > 64
            || rank > width
            || width.checked_mul(rank) != Some(a.len())
            || a.len() != b.len()
            || a.iter().chain(b).any(|value| !value.is_finite())
        {
            return Err(Error::Config(
                "invalid convolution LoRA dimensions or values".into(),
            ));
        }
        let Some(Layer {
            operator: Operator::Conv(conv),
            ..
        }) = self.layers.get_mut(layer)
        else {
            return Err(Error::Config(
                "LoRA target must be a convolution layer".into(),
            ));
        };
        let device = conv.weight.device();
        let left = Tensor::<2>::from_data(TensorData::new(a.to_vec(), [rank, width]), &device);
        let right = Tensor::<2>::from_data(TensorData::new(b.to_vec(), [width, rank]), &device);
        self.install_conv_lora_tensors(layer, left, right)
    }

    /// Install adapter tensors without severing their Burn autodiff graph.
    ///
    /// This accepts the same `[rank, width]` and `[width, rank]` layout as
    /// `install_conv_lora`; callers retain the input tensors to read gradients.
    /// A successful replacement invalidates all caches for the previous model.
    pub fn install_conv_lora_tensors(
        &mut self,
        layer: usize,
        left: Tensor<2>,
        right: Tensor<2>,
    ) -> Result<()> {
        if self.loop_adapter.is_some() || self.rekey_bank.is_some() || self.umolt_adapter.is_some()
        {
            return Err(Error::Config(
                "cannot install speech ConvLoRA while a loop adapter, rekey bank, or u-lfm3 adapter is active"
                    .into(),
            ));
        }
        let [rank, width] = left.dims();
        if width != self.config.hidden_size
            || rank == 0
            || rank > 64
            || rank > width
            || right.dims() != [width, rank]
        {
            return Err(Error::Config("invalid convolution LoRA dimensions".into()));
        }
        let Some(Layer {
            operator: Operator::Conv(conv),
            ..
        }) = self.layers.get_mut(layer)
        else {
            return Err(Error::Config(
                "LoRA target must be a convolution layer".into(),
            ));
        };
        let device = conv.weight.device();
        if left.device() != device || right.device() != device {
            return Err(Error::Config(
                "LoRA tensors must be on the model device".into(),
            ));
        }
        let left = left.cast(FloatDType::F32);
        let right = right.cast(FloatDType::F32);
        for tensor in [&left, &right] {
            let values = tensor
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|error| Error::Inference(format!("LoRA tensor readback: {error}")))?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(Error::Config("non-finite convolution LoRA tensor".into()));
            }
        }
        conv.lora = Some(ConvLoRA {
            a: Linear::from_parts(left, None),
            b: Linear::from_parts(right, None),
        });
        self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    /// Restore the base layer and invalidate caches from the previous weights.
    pub fn clear_conv_lora(&mut self, layer: usize) -> Result<()> {
        let Some(Layer {
            operator: Operator::Conv(conv),
            ..
        }) = self.layers.get_mut(layer)
        else {
            return Err(Error::Config(
                "LoRA target must be a convolution layer".into(),
            ));
        };
        if conv.lora.take().is_some() {
            self.id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Tensor<3>> {
        self.embeddings.forward(ids)
    }
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }
    pub fn forward(&self, ids: &[u32], cache: &mut TextCache) -> Result<Tensor<3>> {
        self.forward_embeddings(self.embed_tokens(ids)?, cache)
    }
    /// Predict each target using only the prompt and earlier target tokens.
    /// The prompt may already contain encoded audio or other media.
    pub fn teacher_forced_logits(&self, prompt: Tensor<3>, targets: &[u32]) -> Result<Tensor<3>> {
        let [batch, length, width] = prompt.dims();
        if batch != 1
            || length == 0
            || width != self.hidden_size()
            || targets.is_empty()
            || targets.iter().any(|id| *id as usize >= self.vocab_size())
            || length
                .checked_add(targets.len() - 1)
                .is_none_or(|n| n > self.config.max_position_embeddings)
        {
            return Err(Error::Inference("invalid teacher-forced text input".into()));
        }
        let embeddings = if targets.len() == 1 {
            prompt
        } else {
            Tensor::cat(
                vec![prompt, self.embed_tokens(&targets[..targets.len() - 1])?],
                1,
            )
        };
        let hidden = self.forward_embeddings(embeddings, &mut self.new_cache())?;
        let hidden = hidden.slice([0..1, length - 1..length - 1 + targets.len(), 0..width]);
        Ok(self.logits(hidden))
    }
    pub fn forward_embeddings(&self, x: Tensor<3>, cache: &mut TextCache) -> Result<Tensor<3>> {
        self.forward_embeddings_tail(x, cache, false)
    }
    /// Run text embeddings through the backbone. When `tail_only` is true and a `u-lfm3-v1`
    /// adapter is active at `cross_alpha == 1.0` with `use_tail_skip == true`, Decoder layers
    /// skip prefix tokens earlier than `total_len - 1 - tail_receptive_field` and return `[1, 1, H]`
    /// for the final token (bit-exact with full decoding for that position and all subsequent decode steps).
    pub fn forward_embeddings_tail(
        &self,
        mut x: Tensor<3>,
        cache: &mut TextCache,
        tail_only: bool,
    ) -> Result<Tensor<3>> {
        let [batch, n, width] = x.dims();
        if cache.model_id != self.id {
            return Err(Error::Inference(
                "text cache belongs to a different model".into(),
            ));
        }
        if batch != 1 || n == 0 || width != self.config.hidden_size {
            return Err(Error::Inference("invalid text embedding shape".into()));
        }
        if n > self
            .config
            .max_position_embeddings
            .saturating_sub(cache.length)
        {
            return Err(Error::Inference("LFM3 context limit exceeded".into()));
        }
        if let Some(adapter) = &self.umolt_adapter {
            let CacheStorage::UMolt {
                encoder,
                decoder_local,
                cross_kv,
                decoder_pos,
                decoder_skipped_tokens,
            } = &mut cache.storage
            else {
                return Err(Error::Inference(
                    "text cache layout does not match u-lfm3 adapter".into(),
                ));
            };
            let split = adapter.config.split_layer;
            let pos = cache.length;
            let total_len = pos + n;
            let alpha = adapter.effective_alpha();
            let use_dec_lora = adapter.runtime.use_decoder_lora;
            let is_prefill = (pos == 0) || (n > 1);
            let use_enc_lora = match adapter.runtime.use_encoder_lora {
                Some(v) => v,
                None => {
                    (adapter.config.always_encoder_lora
                        || (adapter.config.prompt_encoder_lora && is_prefill))
                        && use_dec_lora
                        && alpha > 0.0
                }
            };

            // 1. Single-pass Encoder (`L0..split-1`) + optional ReKeyBank (no-op for 12-step Decoder-only banks)
            let rk = self.rekey_bank.as_ref();
            for (l, (layer, state)) in self.layers[..split]
                .iter()
                .zip(encoder.iter_mut())
                .enumerate()
            {
                let merged = if use_enc_lora {
                    self.merged_umolt_enc_prompt.get(l).and_then(|m| m.as_ref())
                } else {
                    None
                };
                let step_rk = rk.map(|b| (b, l));
                x = layer
                    .forward_with_adapters(x, state, pos, true, None, None, merged, step_rk, None);
            }
            let z_new = x;
            let dtype = tensor::dtype(&z_new);
            let device = z_new.device();

            // 2. Project & cache Cross-KV (`L14/L18/L22` + optional Cross-SWA) over all `n` new tokens
            if alpha > 0.0 {
                for (d_idx, overlay_opt) in adapter.cross_overlays.iter().enumerate() {
                    let Some(overlay) = overlay_opt else {
                        continue;
                    };
                    let Operator::Attention(attn) = &self.layers[split + d_idx].operator else {
                        unreachable!("u-lfm3 cross overlay must target attention layer");
                    };
                    let (k_normed, v_new) = overlay.project_kv_prenorm(z_new.clone());
                    let (cos2, sin2) = attn.rope_slice(pos, n, &device);
                    let k_new = attn.apply_rope_bnhd(k_normed, &cos2, &sin2, dtype);
                    let kv_slot = cross_kv[d_idx]
                        .as_mut()
                        .expect("u-lfm3 cross_kv slot initialized");
                    let paged_ok = alpha >= 1.0 && overlay.window.is_none();
                    kv_slot.write_kv(k_new, v_new, pos, paged_ok);
                }
            }

            // 3. Exact 802-token Decoder tail-window skip when `tail_only && use_tail_skip && alpha >= 1.0`
            let can_skip = tail_only && adapter.runtime.use_tail_skip && alpha >= 1.0 && n > 1;
            let (mut dec_in, dec_start, skipped_now) = if can_skip {
                let t_start = total_len - 1;
                let needed_start = t_start.saturating_sub(adapter.tail_receptive_field);
                if *decoder_pos < needed_start && needed_start > pos {
                    let skip = needed_start - *decoder_pos;
                    TextCache::clear_states(decoder_local);
                    *decoder_skipped_tokens += skip;
                    *decoder_pos = needed_start;
                    let rel = needed_start - pos;
                    (z_new.slice([0..1, rel..n, 0..width]), needed_start, true)
                } else {
                    (z_new, pos, false)
                }
            } else {
                (z_new, pos, false)
            };

            // 4. Decoder (`Lsplit..L-1`) with pre-merged Decoder LoRA, Cross-Global KV, and optional ReKeyBank
            for (d_idx, (layer, state)) in self.layers[split..]
                .iter()
                .zip(decoder_local.iter_mut())
                .enumerate()
            {
                let merged = if use_dec_lora {
                    self.merged_umolt_dec.get(d_idx).and_then(|m| m.as_ref())
                } else {
                    None
                };
                let q_gate_ov = merged
                    .and_then(|m| m.cross_q_gate.as_ref())
                    .or_else(|| self.base_cross_q_gate.get(d_idx).and_then(|q| q.as_ref()));
                let cross_win = adapter.cross_overlays[d_idx]
                    .as_ref()
                    .and_then(|ov| ov.window);
                let step_rk = rk.map(|b| (b, split + d_idx));
                dec_in = layer.forward_umolt_decoder(
                    dec_in,
                    state,
                    cross_kv[d_idx].as_mut(),
                    dec_start,
                    alpha,
                    cross_win,
                    q_gate_ov,
                    merged,
                    step_rk,
                    None,
                );
            }
            *decoder_pos = total_len;
            cache.length = total_len;

            let out = if skipped_now {
                let dec_n = dec_in.dims()[1];
                dec_in.slice([0..1, dec_n - 1..dec_n, 0..width])
            } else {
                dec_in
            };
            let out_dtype = tensor::dtype(&out);
            return Ok(self.final_norm.forward(out, out_dtype));
        }
        if let Some(adapter) = &self.loop_adapter {
            let CacheStorage::Looped {
                prelude,
                core_passes,
                coda,
            } = &mut cache.storage
            else {
                return Err(Error::Inference(
                    "text cache layout does not match loop adapter".into(),
                ));
            };
            let cs = adapter.config.core_start;
            let ce = adapter.config.core_end;
            let depth = adapter.runtime.depth;
            if core_passes.len() < depth {
                return Err(Error::Inference(
                    "text cache has fewer pass slots than active loop depth".into(),
                ));
            }
            let pos = cache.length;
            let use_mixer = adapter.config.use_cross_pass_mixer;
            let anchor_only = adapter.runtime.anchor_only;

            // 1. Prelude (stock, frozen + optional ReKeyBank)
            let rk = self.rekey_bank.as_ref();
            for (idx, (layer, state)) in
                self.layers[..cs].iter().zip(prelude.iter_mut()).enumerate()
            {
                let step_rk = rk.map(|b| (b, idx));
                x = layer
                    .forward_with_adapters(x, state, pos, true, None, None, None, step_rk, None);
            }
            let anchor = x.clone();

            // 2. Core pass 0 (stock, frozen; no LoRA or CrossPassMixer + optional ReKeyBank)
            let core_len = ce - cs;
            let mut prev_layer_outs =
                Vec::with_capacity(if depth > 1 && use_mixer { core_len } else { 0 });
            for (idx, (layer, state)) in self.layers[cs..ce]
                .iter()
                .zip(core_passes[0].iter_mut())
                .enumerate()
            {
                let step_rk = rk.map(|b| (b, cs + idx));
                x = layer
                    .forward_with_adapters(x, state, pos, true, None, None, None, step_rk, None);
                if depth > 1 && use_mixer {
                    prev_layer_outs.push(x.clone());
                }
            }
            let s_first = x.clone();
            let mut s_prev = x;
            let mut s_prev_prev = s_prev.clone();

            // 3. Core passes p = 1..depth
            for p in 1..depth {
                let p_idx = p - 1;
                let rem_idx = depth - 1 - p;
                let mut h =
                    adapter
                        .workspace_entry
                        .forward(&anchor, &s_prev, p_idx, rem_idx, anchor_only);
                let mut curr_layer_outs = Vec::with_capacity(if use_mixer { core_len } else { 0 });
                let pass_merged = self.merged_core_passes.get(p_idx);
                for ((idx, layer), state) in self.layers[cs..ce]
                    .iter()
                    .enumerate()
                    .zip(core_passes[p].iter_mut())
                {
                    if use_mixer {
                        h = adapter.core_mixers[idx].forward(
                            h,
                            &prev_layer_outs[idx],
                            p_idx,
                            rem_idx,
                            anchor_only,
                        );
                    }
                    let step_idx = cs + p * core_len + idx;
                    let step_rk = rk.map(|b| (b, step_idx));
                    let merged = pass_merged.map(|pm| &pm[idx]);
                    h = layer.forward_with_adapters(
                        h,
                        state,
                        pos,
                        true,
                        if merged.is_some() {
                            None
                        } else {
                            Some(&adapter.core_loras[idx])
                        },
                        if merged.is_some() {
                            None
                        } else {
                            Some((p_idx, rem_idx))
                        },
                        merged,
                        step_rk,
                        None,
                    );
                    if use_mixer {
                        curr_layer_outs.push(h.clone());
                    }
                }
                s_prev_prev = s_prev;
                s_prev = h;
                prev_layer_outs = curr_layer_outs;
            }

            // 4. LoopCD-Hidden right before Coda
            let mut x = if depth >= 2 && adapter.runtime.cd_omega != 0.0 {
                let ref_state = match adapter.runtime.cd_ref {
                    LoopCdRef::First => s_first,
                    LoopCdRef::Prev => s_prev_prev,
                };
                loop_cd_hidden(
                    s_prev,
                    ref_state,
                    adapter.runtime.cd_omega,
                    adapter.config.norm_eps,
                )
            } else {
                s_prev
            };

            // 5. Coda (Coda LoRA enabled iff depth >= 2 + optional ReKeyBank)
            let coda_base = cs + depth * core_len;
            for ((idx, layer), state) in self.layers[ce..].iter().enumerate().zip(coda.iter_mut()) {
                let merged = if depth >= 2 {
                    self.merged_coda.get(idx).and_then(|m| m.as_ref())
                } else {
                    None
                };
                let lora = if depth >= 2 && merged.is_none() {
                    adapter.coda_loras[idx].as_ref()
                } else {
                    None
                };
                let step_rk = rk.map(|b| (b, coda_base + idx));
                x = layer
                    .forward_with_adapters(x, state, pos, true, lora, None, merged, step_rk, None);
            }
            cache.length += n;
            let dtype = tensor::dtype(&x);
            return Ok(self.final_norm.forward(x, dtype));
        }

        let CacheStorage::Linear(layers) = &mut cache.storage else {
            return Err(Error::Inference(
                "text cache layout does not match linear text model".into(),
            ));
        };
        let rk = self.rekey_bank.as_ref();
        for (idx, (layer, state)) in self.layers.iter().zip(layers.iter_mut()).enumerate() {
            let step_rk = rk.map(|b| (b, idx));
            x = layer.forward_with_adapters(
                x,
                state,
                cache.length,
                true,
                None,
                None,
                None,
                step_rk,
                None,
            );
        }
        cache.length += n;
        let dtype = tensor::dtype(&x);
        Ok(self.final_norm.forward(x, dtype))
    }

    fn run_unrolled_step(
        &self,
        step: UnrolledStep,
        x: Tensor<3>,
        anchor: Option<&Tensor<3>>,
        s_prev: Option<&Tensor<3>>,
        prev_layer_out: Option<&Tensor<3>>,
        use_rekey: bool,
        capture_mlpin: Option<&mut MlpInCapture>,
    ) -> Result<Tensor<3>> {
        let rk = if use_rekey {
            self.rekey_bank.as_ref().map(|b| (b, step.step_idx))
        } else {
            None
        };
        if let Some(adapter) = &self.loop_adapter {
            let depth = adapter.runtime.depth;
            let use_mixer = adapter.config.use_cross_pass_mixer;
            let anchor_only = adapter.runtime.anchor_only;
            let layer = &self.layers[step.layer_idx];
            let mut state = layer.new_state();
            return Ok(match step.stage {
                UnrolledStage::Prelude => layer.forward_with_adapters(
                    x,
                    &mut state,
                    0,
                    true,
                    None,
                    None,
                    None,
                    rk,
                    capture_mlpin,
                ),
                UnrolledStage::Core => {
                    if step.pass_idx == 0 {
                        layer.forward_with_adapters(
                            x,
                            &mut state,
                            0,
                            true,
                            None,
                            None,
                            None,
                            rk,
                            capture_mlpin,
                        )
                    } else {
                        let p_idx = step.pass_idx - 1;
                        let rem_idx = depth.saturating_sub(1 + step.pass_idx);
                        let mut h = x;
                        if step.core_offset == 0 {
                            let anc = anchor.ok_or_else(|| {
                                Error::Inference("missing prelude anchor for core pass".into())
                            })?;
                            let sp = s_prev.ok_or_else(|| {
                                Error::Inference("missing s_prev for core pass".into())
                            })?;
                            h = adapter.workspace_entry.forward(
                                anc,
                                sp,
                                p_idx,
                                rem_idx,
                                anchor_only,
                            );
                        }
                        let c_off = step.core_offset as usize;
                        if use_mixer {
                            let plo = prev_layer_out.ok_or_else(|| {
                                Error::Inference("missing prev_layer_out for CrossPassMixer".into())
                            })?;
                            h = adapter.core_mixers[c_off].forward(
                                h,
                                plo,
                                p_idx,
                                rem_idx,
                                anchor_only,
                            );
                        }
                        let merged = self.merged_core_passes.get(p_idx).map(|pm| &pm[c_off]);
                        layer.forward_with_adapters(
                            h,
                            &mut state,
                            0,
                            true,
                            if merged.is_some() {
                                None
                            } else {
                                Some(&adapter.core_loras[c_off])
                            },
                            if merged.is_some() {
                                None
                            } else {
                                Some((p_idx, rem_idx))
                            },
                            merged,
                            rk,
                            capture_mlpin,
                        )
                    }
                }
                UnrolledStage::Coda => {
                    let coda_idx = step.layer_idx - adapter.config.core_end;
                    let merged = if depth >= 2 {
                        self.merged_coda.get(coda_idx).and_then(|m| m.as_ref())
                    } else {
                        None
                    };
                    let lora = if depth >= 2 && merged.is_none() {
                        adapter.coda_loras[coda_idx].as_ref()
                    } else {
                        None
                    };
                    layer.forward_with_adapters(
                        x,
                        &mut state,
                        0,
                        true,
                        lora,
                        None,
                        merged,
                        rk,
                        capture_mlpin,
                    )
                }
            });
        }
        let layer = &self.layers[step.layer_idx];
        let mut state = layer.new_state();
        Ok(
            layer.forward_with_adapters(
                x,
                &mut state,
                0,
                true,
                None,
                None,
                None,
                rk,
                capture_mlpin,
            ),
        )
    }

    fn precompute_umolt_cross_kv(
        &self,
        adapter: &LoadedUMoltAdapter,
        z_enc: &Tensor<3>,
        alpha: f32,
    ) -> Vec<Option<CrossPagedCache>> {
        let split = adapter.config.split_layer;
        let [_, n, _] = z_enc.dims();
        let dtype = tensor::dtype(z_enc);
        let device = z_enc.device();
        adapter
            .cross_overlays
            .iter()
            .enumerate()
            .map(|(d_idx, overlay_opt)| {
                let overlay = overlay_opt.as_ref()?;
                let mut slot = CrossPagedCache::default();
                if alpha > 0.0 {
                    let Operator::Attention(attn) = &self.layers[split + d_idx].operator else {
                        unreachable!("u-lfm3 cross overlay must target attention layer");
                    };
                    let (k_normed, v_new) = overlay.project_kv_prenorm(z_enc.clone());
                    let (cos2, sin2) = attn.rope_slice(0, n, &device);
                    let k_new = attn.apply_rope_bnhd(k_normed, &cos2, &sin2, dtype);
                    slot.write_kv(k_new, v_new, 0, false);
                }
                Some(slot)
            })
            .collect()
    }

    /// Exact telescopic paired Student/Teacher ReGap capture on `LoopLFM3`, `U-LFM3-Omni`,
    /// or the linear 24-layer backbone.
    ///
    /// Uses `use_rekey = false` on the Teacher stream (frozen base `M_0`), and evaluates the
    /// hybrid stream `concat(h_s[:, :cut_s], h_t[:, cut_t:])` at every step so the captured
    /// residual gaps `g_res = h_t[:, cut_t:] - h_hyb_out[:, cut_s:]` telescope across layers.
    /// For `u-lfm3-v1`, when all `target_steps` lie in Decoder `Lsplit..L-1`, `Lsplit` enters
    /// on Student `z_s` so `g_res[Lsplit]` absorbs the Encoder shift `z_t - z_s` and preserves
    /// exactness with Encoder `L0..Lsplit-1` untouched.
    pub fn capture_regap_pair(
        &self,
        student_embeds: Tensor<3>,
        student_prompt_len: usize,
        teacher_embeds: Tensor<3>,
        teacher_prompt_len: usize,
        tail_positions: usize,
        target_steps: &[usize],
        check_exactness: bool,
    ) -> Result<ReGapPairCapture> {
        let [bs, t_s, h] = student_embeds.dims();
        let [bt, t_t, ht] = teacher_embeds.dims();
        if bs != 1 || bt != 1 || h != self.config.hidden_size || ht != h {
            return Err(Error::Inference("invalid ReGap embedding shape".into()));
        }
        if student_prompt_len == 0
            || teacher_prompt_len == 0
            || student_prompt_len > t_s
            || teacher_prompt_len > t_t
        {
            return Err(Error::Inference("invalid ReGap prompt lengths".into()));
        }
        let tail = tail_positions
            .min(student_prompt_len)
            .min(teacher_prompt_len)
            .max(1);
        let cut_s = student_prompt_len - tail;
        let cut_t = teacher_prompt_len - tail;
        let stream_len = t_s - cut_s;
        if stream_len != t_t - cut_t {
            return Err(Error::Inference(format!(
                "ReGap response suffix mismatch: student {stream_len} vs teacher {}",
                t_t - cut_t
            )));
        }

        let hybridize = |hs: &Tensor<3>, ht_t: &Tensor<3>| -> Tensor<3> {
            if cut_s == 0 {
                ht_t.clone().slice([0..1, cut_t..t_t, 0..h])
            } else {
                Tensor::cat(
                    vec![
                        hs.clone().slice([0..1, 0..cut_s, 0..h]),
                        ht_t.clone().slice([0..1, cut_t..t_t, 0..h]),
                    ],
                    1,
                )
            }
        };

        let target_set: HashSet<usize> = target_steps.iter().copied().collect();

        if let Some(adapter) = &self.umolt_adapter {
            let split = adapter.config.split_layer;
            let alpha = adapter.effective_alpha();
            let use_dec_lora = adapter.runtime.use_decoder_lora;
            let use_enc_lora = match adapter.runtime.use_encoder_lora {
                Some(v) => v,
                None => {
                    (adapter.config.always_encoder_lora || adapter.config.prompt_encoder_lora)
                        && use_dec_lora
                        && alpha > 0.0
                }
            };
            let decoder_only = !target_steps.is_empty() && target_steps.iter().all(|&s| s >= split);

            let mut h_s = student_embeds.clone();
            let mut h_t = teacher_embeds;
            let mut h_sum_res = check_exactness.then_some(student_embeds);
            let mut captured_steps: Vec<usize> = Vec::new();
            let mut mlpin_tensors: Vec<Tensor<3>> = Vec::new();
            let mut gap_tensors: Vec<Tensor<3>> = Vec::new();

            let (mut kv_s, mut kv_t, mut kv_hyb, mut kv_sum) = if decoder_only {
                // Run unedited Encoder `L0..split-1` once for Student and Teacher.
                for (l, layer) in self.layers[..split].iter().enumerate() {
                    let merged = if use_enc_lora {
                        self.merged_umolt_enc_prompt.get(l).and_then(|m| m.as_ref())
                    } else {
                        None
                    };
                    let mut st_s = layer.new_state();
                    h_s = layer.forward_with_adapters(
                        h_s, &mut st_s, 0, true, None, None, merged, None, None,
                    );
                    let mut st_t = layer.new_state();
                    h_t = layer.forward_with_adapters(
                        h_t, &mut st_t, 0, true, None, None, merged, None, None,
                    );
                }
                if check_exactness {
                    h_sum_res = Some(h_s.clone());
                }
                let kv_s = self.precompute_umolt_cross_kv(adapter, &h_s, alpha);
                let kv_t = self.precompute_umolt_cross_kv(adapter, &h_t, alpha);
                (kv_s, kv_t, None, None)
            } else {
                // Telescopic Encoder `L0..split-1`.
                for (l, layer) in self.layers[..split].iter().enumerate() {
                    let merged = if use_enc_lora {
                        self.merged_umolt_enc_prompt.get(l).and_then(|m| m.as_ref())
                    } else {
                        None
                    };
                    let h_hyb_in = hybridize(&h_s, &h_t);
                    let mut cap = MlpInCapture {
                        start: cut_s,
                        tensor: None,
                    };
                    let capture_this = target_set.contains(&l);
                    let mut st_h = layer.new_state();
                    let h_hyb_out = layer.forward_with_adapters(
                        h_hyb_in,
                        &mut st_h,
                        0,
                        true,
                        None,
                        None,
                        merged,
                        None,
                        capture_this.then_some(&mut cap),
                    );
                    let mut st_s = layer.new_state();
                    h_s = layer.forward_with_adapters(
                        h_s, &mut st_s, 0, true, None, None, merged, None, None,
                    );
                    let mut st_t = layer.new_state();
                    h_t = layer.forward_with_adapters(
                        h_t, &mut st_t, 0, true, None, None, merged, None, None,
                    );
                    let g_res = h_t
                        .clone()
                        .slice([0..1, cut_t..t_t, 0..h])
                        .cast(FloatDType::F32)
                        - h_hyb_out
                            .slice([0..1, cut_s..t_s, 0..h])
                            .cast(FloatDType::F32);
                    if capture_this && let Some(u_t) = cap.tensor.take() {
                        captured_steps.push(l);
                        mlpin_tensors.push(u_t);
                        gap_tensors.push(g_res.clone());
                    }
                    if let Some(hr_in) = h_sum_res.take() {
                        let mut st_r = layer.new_state();
                        let hr_step = layer.forward_with_adapters(
                            hr_in, &mut st_r, 0, true, None, None, merged, None, None,
                        );
                        let hr_dtype = hr_step.dtype();
                        let patched = (hr_step
                            .clone()
                            .slice([0..1, cut_s..t_s, 0..h])
                            .cast(FloatDType::F32)
                            + g_res)
                            .cast(hr_dtype);
                        h_sum_res = Some(if cut_s == 0 {
                            patched
                        } else {
                            Tensor::cat(vec![hr_step.slice([0..1, 0..cut_s, 0..h]), patched], 1)
                        });
                    }
                }
                let z_hyb = hybridize(&h_s, &h_t);
                let kv_s = self.precompute_umolt_cross_kv(adapter, &h_s, alpha);
                let kv_t = self.precompute_umolt_cross_kv(adapter, &h_t, alpha);
                let kv_hyb = self.precompute_umolt_cross_kv(adapter, &z_hyb, alpha);
                let kv_sum = h_sum_res
                    .as_ref()
                    .map(|hr| self.precompute_umolt_cross_kv(adapter, hr, alpha));
                (kv_s, kv_t, Some(kv_hyb), kv_sum)
            };

            // Telescopic Decoder `Lsplit..L-1`.
            for (d_idx, layer) in self.layers[split..].iter().enumerate() {
                let l = split + d_idx;
                let merged = if use_dec_lora {
                    self.merged_umolt_dec.get(d_idx).and_then(|m| m.as_ref())
                } else {
                    None
                };
                let q_gate_ov = merged
                    .and_then(|m| m.cross_q_gate.as_ref())
                    .or_else(|| self.base_cross_q_gate.get(d_idx).and_then(|q| q.as_ref()));
                let cross_win = adapter.cross_overlays[d_idx]
                    .as_ref()
                    .and_then(|ov| ov.window);

                let h_hyb_in = if decoder_only && d_idx == 0 {
                    h_s.clone()
                } else {
                    hybridize(&h_s, &h_t)
                };
                let mut cap = MlpInCapture {
                    start: cut_s,
                    tensor: None,
                };
                let capture_this = target_set.contains(&l);
                let mut st_h = layer.new_state();
                let hyb_kv = match kv_hyb.as_mut() {
                    Some(kvh) => kvh[d_idx].as_mut(),
                    None => kv_s[d_idx].as_mut(),
                };
                let h_hyb_out = layer.forward_umolt_decoder(
                    h_hyb_in,
                    &mut st_h,
                    hyb_kv,
                    0,
                    alpha,
                    cross_win,
                    q_gate_ov,
                    merged,
                    None,
                    capture_this.then_some(&mut cap),
                );
                if decoder_only && d_idx == 0 {
                    h_s = h_hyb_out.clone();
                } else {
                    let mut st_s = layer.new_state();
                    h_s = layer.forward_umolt_decoder(
                        h_s,
                        &mut st_s,
                        kv_s[d_idx].as_mut(),
                        0,
                        alpha,
                        cross_win,
                        q_gate_ov,
                        merged,
                        None,
                        None,
                    );
                }
                let mut st_t = layer.new_state();
                h_t = layer.forward_umolt_decoder(
                    h_t,
                    &mut st_t,
                    kv_t[d_idx].as_mut(),
                    0,
                    alpha,
                    cross_win,
                    q_gate_ov,
                    merged,
                    None,
                    None,
                );
                let g_res = h_t
                    .clone()
                    .slice([0..1, cut_t..t_t, 0..h])
                    .cast(FloatDType::F32)
                    - h_hyb_out
                        .slice([0..1, cut_s..t_s, 0..h])
                        .cast(FloatDType::F32);
                if capture_this && let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(l);
                    mlpin_tensors.push(u_t);
                    gap_tensors.push(g_res.clone());
                }
                if let Some(hr_in) = h_sum_res.take() {
                    let mut st_r = layer.new_state();
                    let sum_kv = match kv_sum.as_mut() {
                        Some(kvs) => kvs[d_idx].as_mut(),
                        None => kv_s[d_idx].as_mut(),
                    };
                    let hr_step = layer.forward_umolt_decoder(
                        hr_in, &mut st_r, sum_kv, 0, alpha, cross_win, q_gate_ov, merged, None,
                        None,
                    );
                    let hr_dtype = hr_step.dtype();
                    let patched = (hr_step
                        .clone()
                        .slice([0..1, cut_s..t_s, 0..h])
                        .cast(FloatDType::F32)
                        + g_res)
                        .cast(hr_dtype);
                    h_sum_res = Some(if cut_s == 0 {
                        patched
                    } else {
                        Tensor::cat(vec![hr_step.slice([0..1, 0..cut_s, 0..h]), patched], 1)
                    });
                }
            }

            let mut mlpin_by_step: HashMap<usize, Vec<f32>> =
                HashMap::with_capacity(captured_steps.len());
            let mut gap_by_step: HashMap<usize, Vec<f32>> =
                HashMap::with_capacity(captured_steps.len());
            if !captured_steps.is_empty() {
                let chunk_elems = stream_len * h;
                let all_mlpin = Tensor::cat(mlpin_tensors, 0)
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| Error::Inference(format!("read batched mlpin tensors: {e}")))?;
                let all_gaps = Tensor::cat(gap_tensors, 0)
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| Error::Inference(format!("read batched gap tensors: {e}")))?;
                for (i, &sid) in captured_steps.iter().enumerate() {
                    let off = i * chunk_elems;
                    mlpin_by_step.insert(sid, all_mlpin[off..off + chunk_elems].to_vec());
                    gap_by_step.insert(sid, all_gaps[off..off + chunk_elems].to_vec());
                }
            }
            let exact_max_abs_diff = if let Some(hr) = h_sum_res {
                let diff = (hr.slice([0..1, cut_s..t_s, 0..h]).cast(FloatDType::F32)
                    - h_t.slice([0..1, cut_t..t_t, 0..h]).cast(FloatDType::F32))
                .abs()
                .max()
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read exactness diff: {e}")))?;
                diff.into_iter().next()
            } else {
                None
            };
            return Ok(ReGapPairCapture {
                stream_len,
                tail_len: tail,
                mlpin_by_step,
                gap_by_step,
                exact_max_abs_diff,
            });
        }

        let steps = self.unrolled_steps();
        let depth = self.active_depth();
        let use_mixer = self
            .loop_adapter
            .as_ref()
            .is_some_and(|a| a.config.use_cross_pass_mixer);
        let core_start = self
            .loop_adapter
            .as_ref()
            .map_or(0, |a| a.config.core_start);

        let mut h_s = student_embeds.clone();
        let mut h_t = teacher_embeds;
        let mut h_sum_res = check_exactness.then_some(student_embeds);

        let mut anchor_s: Option<Tensor<3>> = None;
        let mut anchor_t: Option<Tensor<3>> = None;
        let mut anchor_res: Option<Tensor<3>> = None;
        let mut s_prev_s: Option<Tensor<3>> = None;
        let mut s_prev_t: Option<Tensor<3>> = None;
        let mut s_prev_res: Option<Tensor<3>> = None;
        let mut prev_s: Vec<Tensor<3>> = Vec::new();
        let mut prev_t: Vec<Tensor<3>> = Vec::new();
        let mut prev_res: Vec<Tensor<3>> = Vec::new();
        let mut curr_s: Vec<Tensor<3>> = Vec::new();
        let mut curr_t: Vec<Tensor<3>> = Vec::new();
        let mut curr_res: Vec<Tensor<3>> = Vec::new();
        let mut last_pass: i32 = -1;

        let mut captured_steps: Vec<usize> = Vec::new();
        let mut mlpin_tensors: Vec<Tensor<3>> = Vec::new();
        let mut gap_tensors: Vec<Tensor<3>> = Vec::new();

        for st in steps {
            if st.stage == UnrolledStage::Core && (st.pass_idx as i32) != last_pass {
                if last_pass >= 0 {
                    s_prev_s = Some(h_s.clone());
                    s_prev_t = Some(h_t.clone());
                    prev_s = std::mem::take(&mut curr_s);
                    prev_t = std::mem::take(&mut curr_t);
                    if let Some(ref hr) = h_sum_res {
                        s_prev_res = Some(hr.clone());
                        prev_res = std::mem::take(&mut curr_res);
                    }
                }
                curr_s.clear();
                curr_t.clear();
                curr_res.clear();
                last_pass = st.pass_idx as i32;
            }

            let need_p1 = st.stage == UnrolledStage::Core && st.pass_idx >= 1;
            let anc_hyb = if need_p1 && st.core_offset == 0 {
                Some(hybridize(
                    anchor_s.as_ref().expect("anchor_s"),
                    anchor_t.as_ref().expect("anchor_t"),
                ))
            } else {
                None
            };
            let sp_hyb = if need_p1 && st.core_offset == 0 {
                Some(hybridize(
                    s_prev_s.as_ref().expect("s_prev_s"),
                    s_prev_t.as_ref().expect("s_prev_t"),
                ))
            } else {
                None
            };
            let po_hyb = if need_p1 && use_mixer {
                let c_off = st.core_offset as usize;
                Some(hybridize(&prev_s[c_off], &prev_t[c_off]))
            } else {
                None
            };
            let po_s = (need_p1 && use_mixer).then(|| &prev_s[st.core_offset as usize]);
            let po_t = (need_p1 && use_mixer).then(|| &prev_t[st.core_offset as usize]);

            let h_hyb_in = hybridize(&h_s, &h_t);
            let mut cap = MlpInCapture {
                start: cut_s,
                tensor: None,
            };
            let capture_this = target_set.contains(&st.step_idx);
            let h_hyb_out = self.run_unrolled_step(
                st,
                h_hyb_in,
                anc_hyb.as_ref(),
                sp_hyb.as_ref(),
                po_hyb.as_ref(),
                false,
                capture_this.then_some(&mut cap),
            )?;

            h_s = self.run_unrolled_step(
                st,
                h_s,
                anchor_s.as_ref(),
                s_prev_s.as_ref(),
                po_s,
                false,
                None,
            )?;
            h_t = self.run_unrolled_step(
                st,
                h_t,
                anchor_t.as_ref(),
                s_prev_t.as_ref(),
                po_t,
                false,
                None,
            )?;

            let g_res_tensor = h_t
                .clone()
                .slice([0..1, cut_t..t_t, 0..h])
                .cast(FloatDType::F32)
                - h_hyb_out
                    .slice([0..1, cut_s..t_s, 0..h])
                    .cast(FloatDType::F32);

            // Queue captured GPU tensors across all 36 steps without flushing the command queue;
            // perform a single batched readback after the loop!
            if capture_this {
                if let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(st.step_idx);
                    mlpin_tensors.push(u_t);
                    gap_tensors.push(g_res_tensor.clone());
                }
            }

            if let Some(hr_in) = h_sum_res.take() {
                let po_r = (need_p1 && use_mixer).then(|| &prev_res[st.core_offset as usize]);
                let hr_step = self.run_unrolled_step(
                    st,
                    hr_in,
                    anchor_res.as_ref(),
                    s_prev_res.as_ref(),
                    po_r,
                    false,
                    None,
                )?;
                let hr_dtype = hr_step.dtype();
                let patched_suffix = (hr_step
                    .clone()
                    .slice([0..1, cut_s..t_s, 0..h])
                    .cast(FloatDType::F32)
                    + g_res_tensor)
                    .cast(hr_dtype);
                let hr_next = if cut_s == 0 {
                    patched_suffix
                } else {
                    Tensor::cat(
                        vec![hr_step.slice([0..1, 0..cut_s, 0..h]), patched_suffix],
                        1,
                    )
                };
                if st.stage == UnrolledStage::Prelude
                    && core_start > 0
                    && st.layer_idx == core_start - 1
                {
                    anchor_res = Some(hr_next.clone());
                }
                if st.stage == UnrolledStage::Core && depth > 1 && use_mixer {
                    curr_res.push(hr_next.clone());
                }
                h_sum_res = Some(hr_next);
            }

            if st.stage == UnrolledStage::Prelude
                && core_start > 0
                && st.layer_idx == core_start - 1
            {
                anchor_s = Some(h_s.clone());
                anchor_t = Some(h_t.clone());
            }
            if st.stage == UnrolledStage::Core && depth > 1 && use_mixer {
                curr_s.push(h_s.clone());
                curr_t.push(h_t.clone());
            }
        }

        let mut mlpin_by_step: HashMap<usize, Vec<f32>> =
            HashMap::with_capacity(captured_steps.len());
        let mut gap_by_step: HashMap<usize, Vec<f32>> =
            HashMap::with_capacity(captured_steps.len());
        if !captured_steps.is_empty() {
            let chunk_elems = stream_len * h;
            let all_mlpin = Tensor::cat(mlpin_tensors, 0)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched mlpin tensors: {e}")))?;
            let all_gaps = Tensor::cat(gap_tensors, 0)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched gap tensors: {e}")))?;
            for (i, &sid) in captured_steps.iter().enumerate() {
                let off = i * chunk_elems;
                mlpin_by_step.insert(sid, all_mlpin[off..off + chunk_elems].to_vec());
                gap_by_step.insert(sid, all_gaps[off..off + chunk_elems].to_vec());
            }
        }

        let exact_max_abs_diff = if let Some(hr) = h_sum_res {
            let diff = (hr.slice([0..1, cut_s..t_s, 0..h]).cast(FloatDType::F32)
                - h_t.slice([0..1, cut_t..t_t, 0..h]).cast(FloatDType::F32))
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read exactness diff: {e}")))?;
            diff.into_iter().next()
        } else {
            None
        };

        Ok(ReGapPairCapture {
            stream_len,
            tail_len: tail,
            mlpin_by_step,
            gap_by_step,
            exact_max_abs_diff,
        })
    }

    /// Capture per-step MLP input activations and 3-class route labels (`0=ctx, 1=routed, 2=unrouted`)
    /// on the frozen base graph (`use_rekey = false`).
    pub fn capture_route_inputs(
        &self,
        embeds: Tensor<3>,
        prompt_len: usize,
        tail_positions: usize,
        is_routed: bool,
        target_steps: &[usize],
    ) -> Result<RouteKeyCapture> {
        let [b, total, h] = embeds.dims();
        if b != 1 || total == 0 || h != self.config.hidden_size || prompt_len > total {
            return Err(Error::Inference(
                "invalid route-capture embedding shape".into(),
            ));
        }
        let tail = tail_positions.min(prompt_len).max(1);
        let cut = prompt_len - tail;
        let stream_cls: u8 = if is_routed { 1 } else { 2 };
        let mut classes = vec![0u8; total];
        for c in &mut classes[cut..total] {
            *c = stream_cls;
        }

        let target_set: HashSet<usize> = target_steps.iter().copied().collect();

        if let Some(adapter) = &self.umolt_adapter {
            let split = adapter.config.split_layer;
            let alpha = adapter.effective_alpha();
            let use_dec_lora = adapter.runtime.use_decoder_lora;
            let use_enc_lora = match adapter.runtime.use_encoder_lora {
                Some(v) => v,
                None => {
                    (adapter.config.always_encoder_lora || adapter.config.prompt_encoder_lora)
                        && use_dec_lora
                        && alpha > 0.0
                }
            };
            let mut x = embeds;
            let mut captured_steps: Vec<usize> = Vec::new();
            let mut mlpin_tensors: Vec<Tensor<3>> = Vec::new();
            for (l, layer) in self.layers[..split].iter().enumerate() {
                let merged = if use_enc_lora {
                    self.merged_umolt_enc_prompt.get(l).and_then(|m| m.as_ref())
                } else {
                    None
                };
                let mut cap = MlpInCapture {
                    start: 0,
                    tensor: None,
                };
                let capture_this = target_set.contains(&l);
                let mut st = layer.new_state();
                x = layer.forward_with_adapters(
                    x,
                    &mut st,
                    0,
                    true,
                    None,
                    None,
                    merged,
                    None,
                    capture_this.then_some(&mut cap),
                );
                if capture_this && let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(l);
                    mlpin_tensors.push(u_t);
                }
            }
            let mut kv = self.precompute_umolt_cross_kv(adapter, &x, alpha);
            for (d_idx, layer) in self.layers[split..].iter().enumerate() {
                let l = split + d_idx;
                let merged = if use_dec_lora {
                    self.merged_umolt_dec.get(d_idx).and_then(|m| m.as_ref())
                } else {
                    None
                };
                let q_gate_ov = merged
                    .and_then(|m| m.cross_q_gate.as_ref())
                    .or_else(|| self.base_cross_q_gate.get(d_idx).and_then(|q| q.as_ref()));
                let cross_win = adapter.cross_overlays[d_idx]
                    .as_ref()
                    .and_then(|ov| ov.window);
                let mut cap = MlpInCapture {
                    start: 0,
                    tensor: None,
                };
                let capture_this = target_set.contains(&l);
                let mut st = layer.new_state();
                x = layer.forward_umolt_decoder(
                    x,
                    &mut st,
                    kv[d_idx].as_mut(),
                    0,
                    alpha,
                    cross_win,
                    q_gate_ov,
                    merged,
                    None,
                    capture_this.then_some(&mut cap),
                );
                if capture_this && let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(l);
                    mlpin_tensors.push(u_t);
                }
            }
            let mut mlpin_by_step: HashMap<usize, Vec<f32>> =
                HashMap::with_capacity(captured_steps.len());
            if !captured_steps.is_empty() {
                let chunk_elems = total * h;
                let all_mlpin = Tensor::cat(mlpin_tensors, 0)
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| Error::Inference(format!("read batched route mlpin: {e}")))?;
                for (i, &sid) in captured_steps.iter().enumerate() {
                    let off = i * chunk_elems;
                    mlpin_by_step.insert(sid, all_mlpin[off..off + chunk_elems].to_vec());
                }
            }
            return Ok(RouteKeyCapture {
                total_tokens: total,
                classes,
                mlpin_by_step,
            });
        }

        let steps = self.unrolled_steps();
        let depth = self.active_depth();
        let use_mixer = self
            .loop_adapter
            .as_ref()
            .is_some_and(|a| a.config.use_cross_pass_mixer);
        let core_start = self
            .loop_adapter
            .as_ref()
            .map_or(0, |a| a.config.core_start);

        let mut x = embeds;
        let mut anchor: Option<Tensor<3>> = None;
        let mut s_prev: Option<Tensor<3>> = None;
        let mut prev_outs: Vec<Tensor<3>> = Vec::new();
        let mut curr_outs: Vec<Tensor<3>> = Vec::new();
        let mut last_pass: i32 = -1;
        let mut captured_steps: Vec<usize> = Vec::new();
        let mut mlpin_tensors: Vec<Tensor<3>> = Vec::new();

        for st in steps {
            if st.stage == UnrolledStage::Core && (st.pass_idx as i32) != last_pass {
                if last_pass >= 0 {
                    s_prev = Some(x.clone());
                    prev_outs = std::mem::take(&mut curr_outs);
                }
                curr_outs.clear();
                last_pass = st.pass_idx as i32;
            }
            let need_p1 = st.stage == UnrolledStage::Core && st.pass_idx >= 1;
            let po = (need_p1 && use_mixer).then(|| &prev_outs[st.core_offset as usize]);
            let mut cap = MlpInCapture {
                start: 0,
                tensor: None,
            };
            let capture_this = target_set.contains(&st.step_idx);
            x = self.run_unrolled_step(
                st,
                x,
                anchor.as_ref(),
                s_prev.as_ref(),
                po,
                false,
                capture_this.then_some(&mut cap),
            )?;
            if capture_this {
                if let Some(u_t) = cap.tensor.take() {
                    captured_steps.push(st.step_idx);
                    mlpin_tensors.push(u_t);
                }
            }
            if st.stage == UnrolledStage::Prelude
                && core_start > 0
                && st.layer_idx == core_start - 1
            {
                anchor = Some(x.clone());
            }
            if st.stage == UnrolledStage::Core && depth > 1 && use_mixer {
                curr_outs.push(x.clone());
            }
        }
        let mut mlpin_by_step: HashMap<usize, Vec<f32>> =
            HashMap::with_capacity(captured_steps.len());
        if !captured_steps.is_empty() {
            let chunk_elems = total * h;
            let all_mlpin = Tensor::cat(mlpin_tensors, 0)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Inference(format!("read batched route mlpin: {e}")))?;
            for (i, &sid) in captured_steps.iter().enumerate() {
                let off = i * chunk_elems;
                mlpin_by_step.insert(sid, all_mlpin[off..off + chunk_elems].to_vec());
            }
        }
        Ok(RouteKeyCapture {
            total_tokens: total,
            classes,
            mlpin_by_step,
        })
    }

    /// Forward `embeds` with the active adapters and return FP32 log-probabilities `[count, vocab]`
    /// directly on the active GPU/CPU device (avoiding multi-MB vocab downloads for KL line search).
    pub fn forward_embeddings_logp_tensor(
        &self,
        embeds: Tensor<3>,
        start_pos: usize,
    ) -> Result<Tensor<2>> {
        let [b, total, width] = embeds.dims();
        if b != 1 || start_pos >= total || width != self.config.hidden_size {
            return Err(Error::Inference("invalid logp slice bounds".into()));
        }
        let hidden = self.forward_embeddings(embeds, &mut self.new_cache())?;
        let count = total - start_pos;
        let sub = hidden.slice([0..1, start_pos..total, 0..width]);
        let logits = self.logits(sub).reshape([count, self.config.vocab_size]);
        Ok(log_softmax(logits.cast(FloatDType::F32), 1))
    }

    /// Forward `embeds` with the active adapters and return FP32 log-probabilities `[count, vocab]`
    /// for positions `start_pos..total_len` (used for held-out KL line search).
    pub fn forward_embeddings_logp(
        &self,
        embeds: Tensor<3>,
        start_pos: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let lp_t = self.forward_embeddings_logp_tensor(embeds, start_pos)?;
        let [count, vocab] = lp_t.dims();
        let lp = lp_t
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Inference(format!("read logp: {e}")))?;
        Ok((lp, count, vocab))
    }
    pub fn logits(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, n, width] = hidden.dims();
        let h2 = hidden.reshape([batch * n, width]);
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if batch * n <= 4 && h2.dtype() == burn::tensor::DType::F16 {
            let shards = self.embeddings.shards();
            let mut parts = Vec::with_capacity(shards.len());
            let mut all_gemv = true;
            for shard in shards {
                let wt = shard.clone().transpose();
                if let Some(p) = crate::metal_ops::try_linear_f16_gemv(&h2, &wt) {
                    parts.push(p);
                } else {
                    all_gemv = false;
                    break;
                }
            }
            if all_gemv {
                return Tensor::cat(parts, 1).reshape([batch, n, self.config.vocab_size]);
            }
        }
        self.embeddings
            .logits(h2)
            .reshape([batch, n, self.config.vocab_size])
    }
}

/// Compute mean KL(teacher || student) directly on GPU from two `[rows, vocab]` FP32 log-prob
/// tensors, reading back only a single scalar float instead of transferring full-vocab arrays.
pub fn mean_kl_logp_tensors(teacher_logp: &Tensor<2>, student_logp: &Tensor<2>) -> Result<f64> {
    let [rt, vt] = teacher_logp.dims();
    let [rs, vs] = student_logp.dims();
    let r = rt.min(rs);
    let v = vt.min(vs);
    if r == 0 || v == 0 {
        return Ok(0.0);
    }
    let t = teacher_logp.clone().slice([0..r, 0..v]);
    let s = student_logp.clone().slice([0..r, 0..v]);
    let kl = (t.clone().exp() * (t - s)).sum_dim(1).clamp_min(0.0).mean();
    let val = kl
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| Error::Inference(format!("read gpu kl scalar: {e}")))?[0];
    Ok(f64::from(val))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn synthetic_text_fixture() -> (Config, Weights) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text");
        let config = Config::load(&dir).expect("load synthetic text config");
        let weights = Weights::open_file(&dir.join("synthetic.bin")).expect("open synthetic.bin");
        (config, weights)
    }

    #[test]
    fn text_cache_snapshot_rejects_non_linear_storage() {
        let (config, weights) = synthetic_text_fixture();
        let model = TextModel::from_weights(
            &weights,
            config.text_config,
            Precision::F32,
            &Device::flex(),
        )
        .unwrap();
        let linear_cache = model.new_cache();
        let linear_snap = linear_cache.snapshot().unwrap();
        assert!(linear_snap.is_empty());
        assert_eq!(linear_snap.len(), 0);

        let mut looped_cache = TextCache {
            model_id: model.id,
            length: 0,
            storage: CacheStorage::Looped {
                prelude: Vec::new(),
                core_passes: Vec::new(),
                coda: Vec::new(),
            },
        };
        assert!(looped_cache.snapshot().is_err());
        assert!(looped_cache.restore_from(&linear_snap).is_err());

        let mut umolt_cache = TextCache {
            model_id: model.id,
            length: 0,
            storage: CacheStorage::UMolt {
                encoder: Vec::new(),
                decoder_local: Vec::new(),
                cross_kv: Vec::new(),
                decoder_pos: 0,
                decoder_skipped_tokens: 0,
            },
        };
        assert!(umolt_cache.snapshot().is_err());
        assert!(umolt_cache.restore_from(&linear_snap).is_err());
    }

    fn verify_rope_4096_equivalence(device: &Device, precision: FloatDType, logit_tol: f32) {
        let (mut config, weights) = synthetic_text_fixture();
        config.text_config.max_position_embeddings = 4096;
        let model_precision = match precision {
            FloatDType::F16 => Precision::F16,
            _ => Precision::F32,
        };
        let model_4096 = TextModel::from_weights(
            &weights,
            config.text_config.clone(),
            model_precision,
            device,
        )
        .unwrap();

        // Verify Attention precomputed tables reach 4096 and match on-the-fly rope_tables bit-for-bit.
        let mut attn_checked = 0usize;
        for layer in &model_4096.layers {
            if let Operator::Attention(attn) = &layer.operator {
                attn_checked += 1;
                assert_eq!(attn.rope_cos.dims(), [4096, attn.head_dim]);
                assert_eq!(attn.rope_sin.dims(), [4096, attn.head_dim]);
                for (pos, n) in [
                    (0, 16),
                    (2040, 16),
                    (2048, 24),
                    (3072, 24),
                    (4088, 8),
                    (4096, 8),
                ] {
                    let (cos_a, sin_a) = attn.rope_slice(pos, n, device);
                    let (cos_ref4, sin_ref4) =
                        tensor::rope_tables(&attn.frequencies, pos, n, FloatDType::F32, device);
                    let cos_a_v = cos_a.into_data().try_to_vec::<f32>().unwrap();
                    let cos_r_v = cos_ref4
                        .reshape([n, attn.head_dim])
                        .into_data()
                        .try_to_vec::<f32>()
                        .unwrap();
                    let sin_a_v = sin_a.into_data().try_to_vec::<f32>().unwrap();
                    let sin_r_v = sin_ref4
                        .reshape([n, attn.head_dim])
                        .into_data()
                        .try_to_vec::<f32>()
                        .unwrap();
                    assert_eq!(cos_a_v, cos_r_v, "cos mismatch at pos={pos}, n={n}");
                    assert_eq!(sin_a_v, sin_r_v, "sin mismatch at pos={pos}, n={n}");
                }
            }
        }
        assert!(
            attn_checked >= 2,
            "expected full + sliding attention layers"
        );

        // Build a control model whose precomputed RoPE tables are truncated to the old 2048 cap,
        // forcing dynamic rope_tables fallback for pos >= 2048, and verify end-to-end logit parity.
        let mut model_2048_cap =
            TextModel::from_weights(&weights, config.text_config, model_precision, device).unwrap();
        for layer in &mut model_2048_cap.layers {
            if let Operator::Attention(attn) = &mut layer.operator {
                attn.rope_cos = attn.rope_cos.clone().slice([0..2048, 0..attn.head_dim]);
                attn.rope_sin = attn.rope_sin.clone().slice([0..2048, 0..attn.head_dim]);
            }
        }

        // Advance both caches past position 2048 in 24-token chunks (respecting Metal's 24-tok cap).
        let vocab = model_4096.vocab_size() as u32;
        let total = 2072usize;
        let tokens: Vec<u32> = (0..total).map(|i| ((i * 7 + 3) as u32) % vocab).collect();
        let mut cache_4096 = model_4096.new_cache();
        let mut cache_2048 = model_2048_cap.new_cache();

        let mut pos = 0;
        let mut last_4096 = Vec::new();
        let mut last_2048 = Vec::new();
        while pos < total {
            let end = (pos + 24).min(total);
            let h4 = model_4096
                .forward(&tokens[pos..end], &mut cache_4096)
                .unwrap();
            let h2 = model_2048_cap
                .forward(&tokens[pos..end], &mut cache_2048)
                .unwrap();
            if end >= 2048 {
                let l4 = model_4096
                    .logits(h4)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let l2 = model_2048_cap
                    .logits(h2)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let max_err = l4
                    .iter()
                    .zip(&l2)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    l4.iter().all(|x| x.is_finite()) && max_err <= logit_tol,
                    "RoPE >=2048 logit drift at {pos}..{end}: max_err={max_err}"
                );
                last_4096 = l4;
                last_2048 = l2;
            }
            pos = end;
        }
        assert_eq!(cache_4096.len(), total);
        assert!(!last_4096.is_empty() && last_4096.len() == last_2048.len());
    }

    #[test]
    fn rope_4096_table_matches_dynamic_fallback_cpu() {
        verify_rope_4096_equivalence(&Device::flex(), FloatDType::F32, 0.0);
    }

    #[test]
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn rope_4096_table_matches_dynamic_fallback_metal() {
        let device = omni_r2t2::metal_device();
        verify_rope_4096_equivalence(&device, FloatDType::F32, 1e-5);
        verify_rope_4096_equivalence(&device, FloatDType::F16, 1e-3);
    }
}
