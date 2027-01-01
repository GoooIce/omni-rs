//! Shared tensor operations for speech recognition, synthesis and image models.
//!
//! Model-specific loading names, transformer order and kernel selection stay with
//! their models. Numerical policies here name intentional differences explicitly.
mod cache;
mod embedding;
mod norm;
mod radix;
#[cfg(test)]
mod tests;

use crate::{Precision, Result, weights::WeightSource};
use burn::tensor::{Bool, DType, Device, FloatDType, Tensor, TensorData, module};
pub use cache::KvCache;
use std::cell::Cell;
mod decode_cache;
pub use decode_cache::DecodeCache;
pub use embedding::Embedding;
pub use norm::{Norm, NormKind, NormReduction, layer_norm};
pub use radix::{PageId, RadixCache, RadixGuard, RadixMatch, RadixStats};

thread_local! {
    static DECODE_ROW_GEMV: Cell<bool> = const { Cell::new(false) };
    static DECODE_QUERY_ATTENTION: Cell<bool> = const { Cell::new(false) };
}

/// While this guard is alive, a sequence matmul runs one token row at a time.
///
/// A multi-row matmul and the single-token decode matmul are different kernels.
/// Speculative verification has to score and commit with the decode kernel, or a
/// later close argmax leaves the greedy stream.
pub struct DecodeRowGemv {
    previous: bool,
}

impl DecodeRowGemv {
    pub fn enter() -> Self {
        let previous = DECODE_ROW_GEMV.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for DecodeRowGemv {
    fn drop(&mut self) {
        DECODE_ROW_GEMV.with(|flag| flag.set(self.previous));
    }
}

pub fn decode_row_gemv() -> bool {
    DECODE_ROW_GEMV.with(|flag| flag.get())
}

/// While this guard is alive, each query in a verify block uses the single-token
/// attention kernel. Projections stay one matmul for the block.
pub struct DecodeQueryAttention {
    previous: bool,
}

impl DecodeQueryAttention {
    pub fn enter() -> Self {
        let previous = DECODE_QUERY_ATTENTION.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for DecodeQueryAttention {
    fn drop(&mut self) {
        DECODE_QUERY_ATTENTION.with(|flag| flag.set(self.previous));
    }
}

pub fn decode_rows() -> bool {
    DECODE_QUERY_ATTENTION.with(|flag| flag.get()) || decode_row_gemv()
}

pub fn dtype<const D: usize>(x: &Tensor<D>) -> FloatDType {
    if x.dtype() == DType::F16 {
        FloatDType::F16
    } else {
        FloatDType::F32
    }
}

#[derive(Clone, Copy, Debug)]
pub enum GeluApproximation {
    Erf,
    Tanh,
}

/// Evaluate in FP32; elementary erf operations avoid Metal's fused matmul/erf bug.
pub fn gelu<const D: usize>(
    x: Tensor<D>,
    approximation: GeluApproximation,
    output: FloatDType,
) -> Tensor<D> {
    let x = x.cast(FloatDType::F32);
    let activation = match approximation {
        GeluApproximation::Tanh => ((x.clone() + x.clone().powf_scalar(3.0) * 0.044715)
            * (2.0 / std::f64::consts::PI).sqrt())
        .tanh(),
        GeluApproximation::Erf => {
            let z = x.clone() / std::f64::consts::SQRT_2;
            let negative = z.clone().lower_elem(0.0);
            let z = z.abs();
            let t = (z.clone() * 0.3275911 + 1.0).recip();
            let poly = ((((t.clone() * 1.061405429 - 1.453152027) * t.clone() + 1.421413741)
                * t.clone()
                - 0.284496736)
                * t.clone()
                + 0.254829592)
                * t;
            let erf = (poly * (-z.square()).exp()).neg() + 1.0;
            erf.clone().mask_where(negative, -erf)
        }
    };
    (x * 0.5 * (activation + 1.0)).cast(output)
}

/// FP32 accumulation preserves the Metal matmul/residual/norm seam.
pub fn residual<const D: usize>(x: Tensor<D>, y: Tensor<D>, output: FloatDType) -> Tensor<D> {
    (x.cast(FloatDType::F32) + y.cast(FloatDType::F32)).cast(output)
}

#[derive(Clone, Copy, Debug)]
pub enum Fp16Range {
    /// Preserve the ASR encoder's existing margin below the finite FP16 limit.
    AsrHeadroom,
    Finite,
}
pub fn clamp_f16<const D: usize>(x: Tensor<D>, range: Fp16Range) -> Tensor<D> {
    let limit = match range {
        Fp16Range::AsrHeadroom => 64504.0,
        Fp16Range::Finite => 65504.0,
    };
    x.clamp(-limit, limit)
}

pub struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
}
impl Linear {
    /// Checkpoint weights use [output, input]; the executable view is [input, output].
    pub fn from_parts(weight: Tensor<2>, bias: Option<Tensor<1>>) -> Self {
        Self {
            weight: weight.transpose(),
            bias,
        }
    }
    pub fn load(
        w: &impl WeightSource,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        Ok(Self::from_parts(
            w.tensor(&format!("{name}.weight"), [output, input], p, d)?,
            if bias {
                Some(w.tensor(&format!("{name}.bias"), [output], p, d)?)
            } else {
                None
            },
        ))
    }
    /// The resident view lets kernel adapters dispatch without repacking weights.
    /// Shape is `[input, output]` — the transposed executable view, not the
    /// checkpoint's `[output, input]`; kernels indexing checkpoint-style rows
    /// must transpose (see docs/cube-dsl-pitfalls.md).
    pub fn weight(&self) -> &Tensor<2> {
        &self.weight
    }
    pub fn has_bias(&self) -> bool {
        self.bias.is_some()
    }
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        module::linear(x, self.weight.clone(), self.bias.clone())
    }

    /// `[1, seq, hidden]` projection. Under [`DecodeRowGemv`], each token is a decode matmul.
    pub fn forward_sequence(&self, x: Tensor<3>) -> Tensor<3> {
        let seq = x.dims()[1];
        if seq <= 1 || !decode_row_gemv() {
            return self.forward(x);
        }
        let width = x.dims()[2];
        let mut rows = Vec::with_capacity(seq);
        for index in 0..seq {
            rows.push(self.forward(x.clone().slice([0..1, index..index + 1, 0..width])));
        }
        Tensor::cat(rows, 1)
    }

    /// `[rows, hidden]` projection. Under [`DecodeRowGemv`], each row is a decode matmul.
    pub fn forward_rows(&self, x: Tensor<2>) -> Tensor<2> {
        let rows_n = x.dims()[0];
        if rows_n <= 1 || !decode_row_gemv() {
            return self.forward(x);
        }
        let width = x.dims()[1];
        let mut rows = Vec::with_capacity(rows_n);
        for index in 0..rows_n {
            rows.push(self.forward(x.clone().slice([index..index + 1, 0..width])));
        }
        Tensor::cat(rows, 0)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum AttentionKernel {
    #[default]
    Automatic,
    /// Burn 0.21's image attention autotune key buckets incompatible lengths.
    /// Keep masked/unaligned queries on matmul/softmax, aligned blocks fused.
    ImageAligned,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionOptions {
    pub causal: bool,
    pub offset: usize,
    pub window: Option<usize>,
    pub kernel: AttentionKernel,
}

/// Apple Metal threadgroup shared-memory budget (32 KiB).
const METAL_MAX_SHARED_MEMORY_BYTES: usize = 32 * 1024;
/// Apple Metal CMMA (`simdgroup_matrix`) tile extent used by `cubek-attention`.
const METAL_CMMA_TILE: usize = 8;
/// Plane counts registered by `burn-cubecl`'s `attention_autotune` for
/// `BlackboxAcceleratedRoutine` (`stage_seq_q = 8 * num_planes`).
const METAL_FLASH_ATTENTION_PLANE_COUNTS: [usize; 3] = [2, 4, 8];

/// Threadgroup shared-memory footprint (bytes) of `cubek-attention 0.3.1`'s
/// `BlackboxAcceleratedRoutine` on Apple Metal `8x8` CMMA tiles (`head_dim == val_dim == width`,
/// `DType::F16`, `width.is_multiple_of(8)`).
///
/// `cubek-attention` validates `query_global == F16`, `width % 8 == 0`, and
/// `seq_q % (8 * num_planes) == 0`, but does not check `max_shared_memory_size`
/// before launching the kernel. On Apple Metal with `width = 128` and
/// `num_planes = 8`, the compiled F16 MSL kernel requests 41,984 B, overflowing
/// the 32,768 B threadgroup memory limit.
fn metal_f16_flash_attention_smem_bytes(num_planes: usize, width: usize) -> usize {
    debug_assert!(width.is_multiple_of(METAL_CMMA_TILE));
    32 * width + num_planes * (640 + 32 * width)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalF16AttentionPlan {
    Direct,
    SplitQuery { head_len: usize },
    Fallback,
}

fn metal_f16_safe_attention_plan(
    q_len: usize,
    width: usize,
    dtype: DType,
) -> MetalF16AttentionPlan {
    // `BlackboxAcceleratedRoutine` rejects non-F16 inputs and non-multiple-of-8
    // head dimensions before kernel compilation.
    if dtype != DType::F16 || q_len == 0 || !width.is_multiple_of(METAL_CMMA_TILE) {
        return MetalF16AttentionPlan::Direct;
    }
    let mut largest_safe_stage: Option<usize> = None;
    let mut smallest_unsafe_stage: Option<usize> = None;
    for num_planes in METAL_FLASH_ATTENTION_PLANE_COUNTS {
        let stage_q = num_planes * METAL_CMMA_TILE;
        if metal_f16_flash_attention_smem_bytes(num_planes, width) <= METAL_MAX_SHARED_MEMORY_BYTES
        {
            largest_safe_stage = Some(stage_q);
        } else {
            smallest_unsafe_stage = Some(stage_q);
            break;
        }
    }
    let Some(unsafe_stage) = smallest_unsafe_stage else {
        return MetalF16AttentionPlan::Direct;
    };
    if !q_len.is_multiple_of(unsafe_stage) {
        return MetalF16AttentionPlan::Direct;
    }
    match largest_safe_stage {
        Some(safe_stage) => {
            debug_assert!(q_len > safe_stage);
            debug_assert!(!(q_len - safe_stage).is_multiple_of(unsafe_stage));
            debug_assert!(!safe_stage.is_multiple_of(unsafe_stage));
            MetalF16AttentionPlan::SplitQuery {
                head_len: q_len - safe_stage,
            }
        }
        None => MetalF16AttentionPlan::Fallback,
    }
}

fn is_metal_device(device: &Device) -> bool {
    #[cfg(feature = "metal")]
    {
        omni_kernel::device(device).is_some()
    }
    #[cfg(not(feature = "metal"))]
    {
        let _ = device;
        false
    }
}

#[derive(Clone, Copy)]
struct AttentionMaskSpec {
    causal: bool,
    offset: usize,
    window: Option<usize>,
}

impl AttentionMaskSpec {
    fn shifted(self, delta: usize) -> Self {
        Self {
            offset: self.offset + delta,
            ..self
        }
    }
}

fn attention_expanded(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    spec: AttentionMaskSpec,
    use_fallback: bool,
) -> Tensor<4> {
    let q_len = q.dims()[2];
    let k_len = k.dims()[2];
    let mask = if (spec.causal && (q_len > 1 || spec.offset + 1 < k_len)) || spec.window.is_some() {
        let values: Vec<bool> = (0..q_len)
            .flat_map(|q| {
                (0..k_len).map(move |k| {
                    let pos = q + spec.offset;
                    if spec.causal {
                        k > pos || spec.window.is_some_and(|w| pos >= k && pos - k >= w)
                    } else {
                        spec.window.is_some_and(|w| {
                            if k <= pos {
                                pos - k >= w.div_ceil(2)
                            } else {
                                k - pos > w / 2
                            }
                        })
                    }
                })
            })
            .collect();
        Some(Tensor::<4, Bool>::from_data(
            TensorData::new(values, [1, 1, q_len, k_len]),
            &q.device(),
        ))
    } else {
        None
    };
    if use_fallback {
        module::attention_fallback(q, k, v, mask, None, Default::default())
    } else {
        module::attention(q, k, v, mask, None, Default::default())
    }
}

/// Grouped-query expansion and offset/window masking shared by every model.
pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, options: AttentionOptions) -> Tensor<4> {
    let [b, heads, q_len, width] = q.dims();
    let [kb, kv_heads, k_len, kw] = k.dims();
    assert!(
        kv_heads > 0 && heads.is_multiple_of(kv_heads),
        "invalid attention head groups"
    );
    assert_eq!((kb, kw), (b, width));
    assert_eq!(k.dims(), v.dims());
    let repeat = |x: Tensor<4>| {
        if heads == kv_heads {
            x
        } else {
            x.reshape([b, kv_heads, 1, k_len, width])
                .repeat_dim(2, heads / kv_heads)
                .reshape([b, heads, k_len, width])
        }
    };
    let AttentionOptions {
        causal,
        offset,
        window,
        kernel,
    } = options;
    let spec = AttentionMaskSpec {
        causal,
        offset,
        window,
    };
    let use_fallback = matches!(kernel, AttentionKernel::ImageAligned)
        && (causal || window.is_some() || !q_len.is_multiple_of(256));
    let k = repeat(k);
    let v = repeat(v);
    if !use_fallback && is_metal_device(&q.device()) {
        match metal_f16_safe_attention_plan(q_len, width, q.dtype()) {
            MetalF16AttentionPlan::Direct => {}
            MetalF16AttentionPlan::SplitQuery { head_len } => {
                let q_head = q.clone().slice([0..b, 0..heads, 0..head_len, 0..width]);
                let q_tail = q.slice([0..b, 0..heads, head_len..q_len, 0..width]);
                let head = attention_expanded(q_head, k.clone(), v.clone(), spec, false);
                let tail = attention_expanded(q_tail, k, v, spec.shifted(head_len), false);
                return Tensor::cat(vec![head, tail], 2);
            }
            MetalF16AttentionPlan::Fallback => {
                return attention_expanded(q, k, v, spec, true);
            }
        }
    }
    attention_expanded(q, k, v, spec, use_fallback)
}

#[derive(Clone, Copy, Debug)]
pub enum RotaryLayout {
    SplitHalf,
    Interleaved,
}

/// Interleaved image rotary arithmetic stays in FP32; split-half follows activations.
pub fn rope(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>, layout: RotaryLayout) -> Tensor<4> {
    let output = dtype(&x);
    let x = if matches!(layout, RotaryLayout::Interleaved) {
        x.cast(FloatDType::F32)
    } else {
        x
    };
    let [b, h, n, width] = x.dims();
    assert!(width.is_multiple_of(2));
    let rotated = match layout {
        RotaryLayout::SplitHalf => {
            let left = x.clone().slice([0..b, 0..h, 0..n, 0..width / 2]);
            let right = x.clone().slice([0..b, 0..h, 0..n, width / 2..width]);
            Tensor::cat(vec![-right, left], 3)
        }
        RotaryLayout::Interleaved => {
            let pairs = x.clone().reshape([b, h, n, width / 2, 2]);
            let even = pairs.clone().slice([0..b, 0..h, 0..n, 0..width / 2, 0..1]);
            let odd = pairs.slice([0..b, 0..h, 0..n, 0..width / 2, 1..2]);
            Tensor::cat(vec![-odd, even], 4).reshape([b, h, n, width])
        }
    };
    (x * cos.clone() + rotated * sin.clone()).cast(output)
}

/// One-dimensional positions with split-half frequencies. Model-specific scaling
/// and multimodal position assignment are resolved before entering this module.
pub fn rope_tables(
    frequencies: &[f64],
    offset: usize,
    count: usize,
    output: FloatDType,
    device: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let width = frequencies.len() * 2;
    let mut cosine = Vec::with_capacity(count * width);
    let mut sine = Vec::with_capacity(count * width);
    for pos in offset..offset + count {
        for &frequency in frequencies.iter().cycle().take(width) {
            let angle = pos as f64 * frequency;
            cosine.push(angle.cos() as f32);
            sine.push(angle.sin() as f32);
        }
    }
    (
        Tensor::<4>::from_data(TensorData::new(cosine, [1, 1, count, width]), device).cast(output),
        Tensor::<4>::from_data(TensorData::new(sine, [1, 1, count, width]), device).cast(output),
    )
}
