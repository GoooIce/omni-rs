//! ASR policies and convolution shape over the shared tensor module.
use crate::{Precision, Result, tensor, weights::WeightSource};
use burn::tensor::{Device, Tensor, module, ops::ConvOptions};
pub(super) use tensor::Linear;

pub(super) fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let output = tensor::dtype(&x);
    tensor::gelu(x, tensor::GeluApproximation::Erf, output)
}
pub(super) fn residual<const D: usize>(x: Tensor<D>, y: Tensor<D>) -> Tensor<D> {
    let output = tensor::dtype(&x);
    tensor::residual(x, y, output)
}
pub(super) struct Conv2d {
    weight: Tensor<4>,
    bias: Tensor<1>,
}
impl Conv2d {
    pub fn load(
        w: &impl WeightSource,
        name: &str,
        input: usize,
        output: usize,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        Ok(Self {
            weight: w.tensor(&format!("{name}.weight"), [output, input, 3, 3], p, d)?,
            bias: w.tensor(&format!("{name}.bias"), [output], p, d)?,
        })
    }
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        module::conv2d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([2, 2], [1, 1], [1, 1], 1),
        )
    }
}

pub(super) struct Norm {
    inner: tensor::Norm,
    precision: Precision,
}
impl Norm {
    pub fn load(
        w: &impl WeightSource,
        name: &str,
        width: usize,
        layer_norm: bool,
        eps: f64,
        p: Precision,
        d: &Device,
    ) -> Result<Self> {
        Ok(Self {
            inner: tensor::Norm::load(
                w,
                name,
                width,
                eps,
                if layer_norm {
                    tensor::NormKind::Layer
                } else {
                    tensor::NormKind::Rms
                },
                tensor::NormReduction::Divide,
                d,
            )?,
            precision: p,
        })
    }
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        self.inner.forward(x, self.precision.dtype())
    }
}
pub(super) fn attention(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    causal_offset: Option<usize>,
) -> Tensor<4> {
    tensor::attention(
        q,
        k,
        v,
        tensor::AttentionOptions {
            causal: causal_offset.is_some(),
            offset: causal_offset.unwrap_or(0),
            ..Default::default()
        },
    )
}
pub(super) fn rope(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    tensor::rope(x, cos, sin, tensor::RotaryLayout::SplitHalf)
}
pub(super) fn rope_tables(
    offset: usize,
    count: usize,
    width: usize,
    theta: f64,
    p: Precision,
    d: &Device,
) -> (Tensor<4>, Tensor<4>) {
    // Audio-only Qwen3-ASR gives the same position to all MRoPE axes.
    let frequencies: Vec<_> = (0..width / 2)
        .map(|i| theta.powf(-2.0 * i as f64 / width as f64))
        .collect();
    tensor::rope_tables(&frequencies, offset, count, p.dtype(), d)
}
