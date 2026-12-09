//! M5 FP16 GEMM on the existing CubeCL queue and buffers. No CPU copies or waits.
use burn::tensor::{DType, Shape, Tensor};
use omni_kernel::{MslKernelSource, Raw, RawTensor};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct Gemm {
    m: usize,
    n: usize,
    k: usize,
}

impl MslKernelSource for Gemm {
    const ENTRYPOINT: &'static str = "qwen_tensorops";
    const CUBE_DIM: [u32; 3] = [128, 1, 1];

    fn msl_source(&self) -> String {
        format!(
            "#define ROWS {}\n#define COLS {}\n#define INNER {}\n{}",
            self.m,
            self.n,
            self.k,
            include_str!("tensorops.metal")
        )
    }
}

fn raw_linear(x: RawTensor, w: RawTensor) -> RawTensor {
    let rank = x.meta.shape().num_dims();
    let k = x.meta.shape()[rank - 1];
    if w.meta.strides()[0] != 1 || w.meta.strides()[1] != k {
        use burn::backend::ops::ModuleOps;
        return Raw::linear(x, w, None);
    }
    let x = omni_kernel::into_contiguous(x);
    let m = x.meta.shape().iter().take(rank - 1).product::<usize>();
    let n = w.meta.shape()[1];
    let mut shape = x.meta.shape().to_vec();
    shape[rank - 1] = n;
    let out = omni_kernel::empty_tensor(&x, Shape::from(shape), DType::F16);
    // Validated FP16 dimensions/strides; MPP slices mask partial tiles;
    // all 128 threads participate. Handles retain allocations through execution.
    omni_kernel::launch_msl(
        &x,
        Gemm { m, n, k },
        [n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1],
        &[&x, &w, &out],
        &[],
    );
    out
}

pub fn try_linear<const D: usize>(x: &Tensor<D>, w: &Tensor<2>) -> Option<Tensor<D>> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !ENABLED.get_or_init(|| std::env::var("OMNI_QWEN_TENSOROPS").as_deref() != Ok("0")) {
        return None;
    }
    let last = D.checked_sub(1)?;
    let shape = x.dims();
    let [k, n] = w.dims();
    let rows = shape.iter().take(last).product::<usize>();
    if rows < 256
        || rows > 65535
        || !k.is_multiple_of(64)
        || !n.is_multiple_of(64)
        || k < 4096
        || n < 4096
        || k > 12288
        || n > 12288
        || shape[last] != k
        || x.dtype() != DType::F16
        || w.dtype() != DType::F16
    {
        return None;
    }
    if x.device() != w.device() || !omni_kernel::apple10_supported(&x.device()) {
        return None;
    }
    let inputs = [x.clone().into_dispatch(), w.clone().into_dispatch()];
    let mut shape = shape.to_vec();
    shape[last] = n;
    let output = omni_kernel::dispatch(
        "qwen_tensorops_linear",
        inputs,
        Shape::from(shape),
        |[x, w]| raw_linear(x, w),
    )?;
    Some(Tensor::from_dispatch(output))
}
