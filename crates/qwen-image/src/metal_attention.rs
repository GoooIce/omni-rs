//! Burn Fusion adapter for the precompiled Metal 4 FlashAttention-2 kernel.
use burn::tensor::{DType, Shape, Tensor};
use omni_kernel::{MslKernelSource, RawTensor};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct FlashAttention {
    causal: bool,
    align_q: bool,
    align_k: bool,
}

impl MslKernelSource for FlashAttention {
    const ENTRYPOINT: &'static str = "qwen_flash_attention";
    const CUBE_DIM: [u32; 3] = [128, 1, 1];

    fn msl_source(&self) -> String {
        format!(
            "#define CAUSAL {}\n#define ALIGN_Q {}\n#define ALIGN_K {}\n{}",
            u8::from(self.causal),
            u8::from(self.align_q),
            u8::from(self.align_k),
            include_str!("flash_attention.metal")
        )
    }
}

fn raw_attention(
    q: RawTensor,
    k: RawTensor,
    v: RawTensor,
    causal: bool,
    offset: usize,
) -> RawTensor {
    let aligned = |x: RawTensor| {
        if x.meta.strides()[3] == 1
            && x.meta.strides()[..3].iter().all(|s| s % 4 == 0)
            && x.handle.offset_start.unwrap_or(0) % 8 == 0
        {
            return x;
        }
        // Force a GPU copy even for dense slices with an unaligned byte offset.
        omni_kernel::copy_contiguous_f16(x)
    };
    let (q, k, v) = (aligned(q), aligned(k), aligned(v));
    let (b, h, ql, d) = {
        let s = q.meta.shape();
        (s[0], s[1], s[2], s[3])
    };
    let (kh, kl) = {
        let s = k.meta.shape();
        (s[1], s[2])
    };
    let out = omni_kernel::empty_tensor(&q, Shape::new([b, h, ql, d]), DType::F16);
    let qs = q.meta.strides();
    let ks = k.meta.strides();
    let vs = v.meta.strides();
    let os = out.meta.strides();
    let info = [
        ql as u64,
        kl as u64,
        (h / kh) as u64,
        offset as u64,
        (qs[0] / 4) as u64,
        (qs[1] / 4) as u64,
        (qs[2] / 4) as u64,
        (ks[0] / 4) as u64,
        (ks[1] / 4) as u64,
        (ks[2] / 4) as u64,
        (vs[0] / 4) as u64,
        (vs[1] / 4) as u64,
        (vs[2] / 4) as u64,
        os[0] as u64,
        os[1] as u64,
    ];
    omni_kernel::launch_msl(
        &q,
        FlashAttention {
            causal,
            align_q: ql.is_multiple_of(64),
            align_k: kl.is_multiple_of(32),
        },
        [ql.div_ceil(64) as u32, h as u32, b as u32],
        &[&q, &k, &v, &out],
        &info,
    );
    out
}

pub fn try_attention(
    q: &Tensor<4>,
    k: &Tensor<4>,
    v: &Tensor<4>,
    causal: bool,
    offset: usize,
) -> Option<Tensor<4>> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !ENABLED.get_or_init(|| std::env::var("OMNI_QWEN_RUST_ATTN").as_deref() != Ok("0")) {
        return None;
    }
    let [b, h, ql, d] = q.dims();
    let [kb, kh, kl, kd] = k.dims();
    if d != 128
        || kd != d
        || b != kb
        || kh == 0
        || h % kh != 0
        || ql == 0
        || kl == 0
        || h == 0
        || b == 0
        || v.dims() != k.dims()
        || [b, h, ql, kl, offset]
            .into_iter()
            .any(|x| x > i32::MAX as usize / 2)
        || [q.dtype(), k.dtype(), v.dtype()]
            .into_iter()
            .any(|x| x != DType::F16)
        || q.device() != k.device()
        || q.device() != v.device()
    {
        return None;
    }
    if !omni_kernel::apple10_supported(&q.device()) {
        return None;
    }
    let inputs = [q, k, v].map(|input| input.clone().into_dispatch());
    let output = omni_kernel::dispatch(
        "qwen_flash_attention",
        inputs,
        Shape::new([b, h, ql, d]),
        move |[q, k, v]| raw_attention(q, k, v, causal, offset),
    )?;
    Some(Tensor::from_dispatch(output))
}
