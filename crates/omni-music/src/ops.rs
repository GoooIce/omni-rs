use crate::{Precision, Result};
use burn::tensor::{Device, FloatDType, Tensor, TensorData, module, ops::ConvOptions};
use omni_r2t2::{
    tensor::{self, Linear, Norm, NormKind, NormReduction},
    weights::Weights,
};

pub(crate) struct Load<'a> {
    pub w: &'a Weights,
    pub p: Precision,
    pub d: &'a Device,
}
impl Load<'_> {
    pub fn tensor<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Tensor<D>> {
        self.w.tensor(name, shape, self.p, self.d)
    }
    pub fn fp32<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Tensor<D>> {
        self.w.tensor(name, shape, Precision::F32, self.d)
    }
    pub fn linear(&self, name: &str, input: usize, output: usize, bias: bool) -> Result<Linear> {
        Linear::load(self.w, name, input, output, bias, self.p, self.d)
    }
    pub fn norm(&self, name: &str, width: usize, eps: f64) -> Result<Norm> {
        Norm::load(
            self.w,
            name,
            width,
            eps,
            NormKind::Layer,
            NormReduction::MultiplyReciprocal,
            self.d,
        )
    }
}

pub(crate) struct Conv {
    pub weight: Tensor<3>,
    bias: Option<Tensor<1>>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
}
impl Conv {
    #[allow(clippy::too_many_arguments)] // Checkpoint convolution dimensions and layout.
    pub fn load(
        l: &Load,
        name: &str,
        input: usize,
        output: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        groups: usize,
        bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            weight: l.tensor(&format!("{name}.weight"), [output, input / groups, kernel])?,
            bias: if bias {
                Some(l.tensor(&format!("{name}.bias"), [output])?)
            } else {
                None
            },
            stride,
            padding,
            dilation: 1,
            groups,
        })
    }
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        module::conv1d(
            x,
            self.weight.clone(),
            self.bias.clone(),
            ConvOptions::new([self.stride], [self.padding], [self.dilation], self.groups),
        )
    }
    pub fn sequence(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x.swap_dims(1, 2)).swap_dims(1, 2)
    }
}
pub(crate) fn values<const D: usize>(x: Tensor<D>) -> Result<Vec<f32>> {
    x.cast(FloatDType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| crate::invalid(format!("tensor readback: {e}")))
}
pub(crate) fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let dtype = tensor::dtype(&x);
    tensor::gelu(x, tensor::GeluApproximation::Erf, dtype)
}
/// Bound fallback score storage without changing the visible key set.
pub(crate) fn attend(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    causal: bool,
    offset: usize,
) -> Tensor<4> {
    let [b, h, n, d] = q.dims();
    let mut parts = Vec::new();
    for start in (0..n).step_by(256) {
        let end = (start + 256).min(n);
        parts.push(tensor::attention(
            q.clone().slice([0..b, 0..h, start..end, 0..d]),
            k.clone(),
            v.clone(),
            tensor::AttentionOptions {
                causal,
                offset: offset + start,
                kernel: tensor::AttentionKernel::ImageAligned,
                ..Default::default()
            },
        ));
    }
    Tensor::cat(parts, 2)
}
pub(crate) fn rotary(
    offset: usize,
    count: usize,
    width: usize,
    base: f64,
    p: FloatDType,
    d: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let frequencies: Vec<_> = (0..width / 2)
        .map(|i| base.powf(-2.0 * i as f64 / width as f64))
        .collect();
    tensor::rope_tables(&frequencies, offset, count, p, d)
}
pub(crate) fn rope(x: Tensor<4>, r: &(Tensor<4>, Tensor<4>)) -> Tensor<4> {
    tensor::rope(x, &r.0, &r.1, tensor::RotaryLayout::SplitHalf)
}
pub(crate) fn data<const D: usize>(
    v: Vec<f32>,
    shape: [usize; D],
    p: Precision,
    d: &Device,
) -> Tensor<D> {
    Tensor::<D>::from_data(TensorData::new(v, shape), d).cast(p.dtype())
}
