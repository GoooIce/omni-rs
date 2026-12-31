//! Fused CubeCL GPU kernels for LFM3-Omni on Burn `Fusion<CubeRuntime>` (`Metal` / `Wgpu`).
//!
//! Every entry point validates backend, dtype, layout, and hardware capabilities up front and
//! returns `None` to fall back cleanly to standard Burn ops on unsupported backends or shapes.
use burn::tensor::{DType, FloatDType, Shape, Tensor as BurnTensor, f16};
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use omni_kernel::Raw;

// ---------------------------------------------------------------------------
// 1. Fused RMSNorm (F16 -> F16 matching NormKind::Rms, and F16 -> F32 for LoopAdapter)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn rms_norm_plane1_f16(
    x: &Tensor<f16>,
    w: &Tensor<f32>,
    out: &mut Tensor<f16>,
    eps: f32,
    #[comptime] k: usize,
) {
    let lane = UNIT_POS as usize;
    let row = CUBE_POS_X as usize;
    let mut sum = 0.0;
    for i in 0..k / 32 {
        let col = i * 32 + lane;
        let value = f32::cast_from(x[row * k + col]);
        sum += value * value;
    }
    sum = plane_sum(sum);
    let inv = 1.0f32 / (sum / f32::cast_from(k) + eps).sqrt();
    for i in 0..k / 32 {
        let col = i * 32 + lane;
        let value = f32::cast_from(x[row * k + col]);
        out[row * k + col] = f16::cast_from(value * inv) * f16::cast_from(w[col]);
    }
}

#[cube(launch_unchecked)]
fn rms_norm_plane4_f16(
    x: &Tensor<f16>,
    w: &Tensor<f32>,
    out: &mut Tensor<f16>,
    eps: f32,
    #[comptime] k: usize,
) {
    let mut partials = Shared::<[f32]>::new_slice(4usize);
    let tid = UNIT_POS as usize;
    let lane = (UNIT_POS % PLANE_DIM) as usize;
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    let row = CUBE_POS_X as usize;
    let mut sum = 0.0;
    for i in 0..k / 128 {
        let col = i * 128 + tid;
        let value = f32::cast_from(x[row * k + col]);
        sum += value * value;
    }
    sum = plane_sum(sum);
    if lane == 0usize {
        partials[plane_id] = sum;
    }
    sync_cube();
    let total = partials[0usize] + partials[1usize] + partials[2usize] + partials[3usize];
    let inv = 1.0f32 / (total / f32::cast_from(k) + eps).sqrt();
    for i in 0..k / 128 {
        let col = i * 128 + tid;
        let value = f32::cast_from(x[row * k + col]);
        out[row * k + col] = f16::cast_from(value * inv) * f16::cast_from(w[col]);
    }
}

#[cube(launch_unchecked)]
fn rms_norm_plane4_f16_to_f32(
    x: &Tensor<f16>,
    w: &Tensor<f32>,
    out: &mut Tensor<f32>,
    eps: f32,
    #[comptime] k: usize,
) {
    let mut partials = Shared::<[f32]>::new_slice(4usize);
    let tid = UNIT_POS as usize;
    let lane = (UNIT_POS % PLANE_DIM) as usize;
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    let row = CUBE_POS_X as usize;
    let mut sum = 0.0;
    for i in 0..k / 128 {
        let col = i * 128 + tid;
        let value = f32::cast_from(x[row * k + col]);
        sum += value * value;
    }
    sum = plane_sum(sum);
    if lane == 0usize {
        partials[plane_id] = sum;
    }
    sync_cube();
    let total = partials[0usize] + partials[1usize] + partials[2usize] + partials[3usize];
    let inv = 1.0f32 / (total / f32::cast_from(k) + eps).sqrt();
    for i in 0..k / 128 {
        let col = i * 128 + tid;
        let value = f32::cast_from(x[row * k + col]);
        out[row * k + col] = (value * inv) * w[col];
    }
}

fn raw_rms_fallback(x: CubeTensor, w: CubeTensor, eps: f32, out_dtype: FloatDType) -> CubeTensor {
    use burn::backend::ops::FloatTensorOps;
    let rank = x.meta.shape().num_dims();
    let mut weight_shape = vec![1; rank];
    weight_shape[rank - 1] = w.meta.shape()[0];
    let x = Raw::float_cast(x, FloatDType::F32);
    let mean = Raw::float_mean_dim(Raw::float_mul(x.clone(), x.clone()), rank - 1);
    let inv = Raw::float_recip(Raw::float_sqrt(Raw::float_add_scalar(mean, eps.into())));
    let normalized = Raw::float_mul(x, inv);
    match out_dtype {
        FloatDType::F16 => {
            let normalized = Raw::float_cast(normalized, FloatDType::F16);
            let weight =
                Raw::float_reshape(Raw::float_cast(w, FloatDType::F16), weight_shape.into());
            Raw::float_mul(normalized, weight)
        }
        _ => {
            let weight = Raw::float_reshape(w, weight_shape.into());
            Raw::float_cast(Raw::float_mul(normalized, weight), out_dtype)
        }
    }
}

fn raw_rms_f16(x: CubeTensor, w: CubeTensor, eps: f32, out_dtype: FloatDType) -> CubeTensor {
    let x = burn_cubecl::kernel::into_contiguous(x);
    let w = burn_cubecl::kernel::into_contiguous(w);
    let hardware = &x.client.properties().hardware;
    if hardware.plane_size_min != 32 || hardware.plane_size_max != 32 {
        return raw_rms_fallback(x, w, eps, out_dtype);
    }
    let k = w.meta.shape()[0];
    let rows = x.meta.shape().num_elements() / k;
    if rows == 0 || rows > 65_535 {
        return raw_rms_fallback(x, w, eps, out_dtype);
    }
    match out_dtype {
        FloatDType::F16 => {
            let output = CubeTensor::new_contiguous(
                x.client.clone(),
                x.device.clone(),
                x.meta.shape().clone(),
                x.client.empty(rows * k * 2),
                DType::F16,
            );
            // SAFETY: caller validated F16 x, F32 w, k % 32 == 0, rows <= 65535, and 32-lane SIMD.
            unsafe {
                if k >= 256 && k.is_multiple_of(128) {
                    rms_norm_plane4_f16::launch_unchecked(
                        &x.client,
                        CubeCount::Static(rows as u32, 1, 1),
                        CubeDim::new_1d(128),
                        x.clone().into_tensor_arg(),
                        w.into_tensor_arg(),
                        output.clone().into_tensor_arg(),
                        eps,
                        k,
                    );
                } else {
                    rms_norm_plane1_f16::launch_unchecked(
                        &x.client,
                        CubeCount::Static(rows as u32, 1, 1),
                        CubeDim::new_1d(32),
                        x.clone().into_tensor_arg(),
                        w.into_tensor_arg(),
                        output.clone().into_tensor_arg(),
                        eps,
                        k,
                    );
                }
            }
            output
        }
        FloatDType::F32 if k >= 256 && k.is_multiple_of(128) => {
            let output = CubeTensor::new_contiguous(
                x.client.clone(),
                x.device.clone(),
                x.meta.shape().clone(),
                x.client.empty(rows * k * 4),
                DType::F32,
            );
            // SAFETY: caller validated F16 x, F32 w, k % 128 == 0, rows <= 65535, and 32-lane SIMD.
            unsafe {
                rms_norm_plane4_f16_to_f32::launch_unchecked(
                    &x.client,
                    CubeCount::Static(rows as u32, 1, 1),
                    CubeDim::new_1d(128),
                    x.clone().into_tensor_arg(),
                    w.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    eps,
                    k,
                );
            }
            output
        }
        _ => raw_rms_fallback(x, w, eps, out_dtype),
    }
}

pub(crate) fn try_rms_norm_f16<const D: usize>(
    x: &BurnTensor<D>,
    w: &BurnTensor<1>,
    eps: f32,
    out_dtype: FloatDType,
) -> Option<BurnTensor<D>> {
    if x.device() != w.device() || omni_kernel::device(&x.device()).is_none() {
        return None;
    }
    let last = D.checked_sub(1)?;
    let shape = x.dims();
    let k = shape[last];
    let rows = shape.iter().take(last).product::<usize>();
    if rows == 0
        || rows > 65_535
        || k == 0
        || !k.is_multiple_of(32)
        || w.dims() != [k]
        || x.dtype() != DType::F16
        || w.dtype() != DType::F32
        || !eps.is_finite()
        || eps <= 0.0
    {
        return None;
    }
    let target_dtype = match out_dtype {
        FloatDType::F16 => DType::F16,
        FloatDType::F32 if k >= 256 && k.is_multiple_of(128) => DType::F32,
        _ => return None,
    };
    let xp = x.clone().into_dispatch();
    let wp = w.clone().into_dispatch();
    let output = omni_kernel::dispatch_dtype(
        "lfm3_rms_norm_f16",
        [xp, wp],
        Shape::from(shape),
        target_dtype,
        move |[x, w]| raw_rms_f16(x, w, eps, out_dtype),
    )?;
    Some(BurnTensor::<D>::from_dispatch(output))
}

// ---------------------------------------------------------------------------
// 2. F16 SIMD-Group Decode GEMV (M = 1..=4, arbitrary N up to 262k incl. lm_head)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn gemv_f16_x4_kernel(
    x: &Tensor<f16>,
    w: &Tensor<f16>,
    out: &mut Tensor<f16>,
    #[comptime] k: usize,
    #[comptime] n: usize,
) {
    let lane = (UNIT_POS % PLANE_DIM) as usize;
    let row = (CUBE_POS_X * 4 + UNIT_POS / PLANE_DIM) as usize;
    let batch = CUBE_POS_Y as usize;
    let mut sum0 = 0.0;
    let mut sum1 = 0.0;
    let mut sum2 = 0.0;
    let mut sum3 = 0.0;
    if row < n {
        let x_base = batch * k;
        let w_base = row * k;
        for i in 0..k / 128 {
            let col = i * 128 + lane * 4;
            sum0 += f32::cast_from(x[x_base + col]) * f32::cast_from(w[w_base + col]);
            sum1 += f32::cast_from(x[x_base + col + 1]) * f32::cast_from(w[w_base + col + 1]);
            sum2 += f32::cast_from(x[x_base + col + 2]) * f32::cast_from(w[w_base + col + 2]);
            sum3 += f32::cast_from(x[x_base + col + 3]) * f32::cast_from(w[w_base + col + 3]);
        }
    }
    let sum = plane_sum((sum0 + sum1) + (sum2 + sum3));
    if lane == 0usize && row < n {
        out[batch * n + row] = f16::cast_from(sum);
    }
}

#[cube(launch_unchecked)]
fn gemv_f16_x1_kernel(
    x: &Tensor<f16>,
    w: &Tensor<f16>,
    out: &mut Tensor<f16>,
    #[comptime] k: usize,
    #[comptime] n: usize,
) {
    let lane = (UNIT_POS % PLANE_DIM) as usize;
    let row = (CUBE_POS_X * 4 + UNIT_POS / PLANE_DIM) as usize;
    let batch = CUBE_POS_Y as usize;
    let mut sum = 0.0;
    if row < n {
        let x_base = batch * k;
        let w_base = row * k;
        for i in 0..k / 32 {
            let col = i * 32 + lane;
            sum += f32::cast_from(x[x_base + col]) * f32::cast_from(w[w_base + col]);
        }
    }
    let sum = plane_sum(sum);
    if lane == 0usize && row < n {
        out[batch * n + row] = f16::cast_from(sum);
    }
}

fn raw_linear_f16_gemv(x: CubeTensor, w: CubeTensor) -> CubeTensor {
    let x = burn_cubecl::kernel::into_contiguous(x);
    let rank = x.meta.shape().num_dims();
    let k = x.meta.shape()[rank - 1];
    let n = w.meta.shape()[1];
    let props = &x.client.properties().hardware;
    // Linear::weight() is stored transposed: shape [k, n] with strides [1, k] (each output row contiguous).
    if props.plane_size_min != 32
        || props.plane_size_max != 32
        || w.meta.strides()[0] != 1
        || w.meta.strides()[1] != k
    {
        use burn::backend::ops::ModuleOps;
        return Raw::linear(x, w, None);
    }
    let m = x.meta.shape().iter().take(rank - 1).product::<usize>();
    let mut shape = x.meta.shape().to_vec();
    shape[rank - 1] = n;
    let out = CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        Shape::from(shape),
        x.client.empty(m * n * 2),
        DType::F16,
    );
    // SAFETY: validated F16 x/w, contiguous output-major w, k % 32 == 0, n.div_ceil(4) <= 65535, 32-lane SIMD.
    unsafe {
        if k.is_multiple_of(128) {
            gemv_f16_x4_kernel::launch_unchecked(
                &x.client,
                CubeCount::Static(n.div_ceil(4) as u32, m as u32, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                w.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                k,
                n,
            );
        } else {
            gemv_f16_x1_kernel::launch_unchecked(
                &x.client,
                CubeCount::Static(n.div_ceil(4) as u32, m as u32, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                w.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                k,
                n,
            );
        }
    }
    out
}

pub(crate) fn try_linear_f16_gemv<const D: usize>(
    x: &BurnTensor<D>,
    w: &BurnTensor<2>,
) -> Option<BurnTensor<D>> {
    if x.device() != w.device() || omni_kernel::device(&x.device()).is_none() {
        return None;
    }
    let last = D.checked_sub(1)?;
    let shape = x.dims();
    let [k, n] = w.dims();
    let rows = shape.iter().take(last).product::<usize>();
    if !(1..=4).contains(&rows)
        || k == 0
        || !k.is_multiple_of(32)
        || n == 0
        || n > 262_140
        || shape[last] != k
        || x.dtype() != DType::F16
        || w.dtype() != DType::F16
    {
        return None;
    }
    let xp = x.clone().into_dispatch();
    let wp = w.clone().into_dispatch();
    let mut output_shape = shape.to_vec();
    output_shape[last] = n;
    let output = omni_kernel::dispatch(
        "lfm3_linear_f16_gemv",
        [xp, wp],
        Shape::from(output_shape),
        |[x, w]| raw_linear_f16_gemv(x, w),
    )?;
    Some(BurnTensor::<D>::from_dispatch(output))
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU Split (input [..., 2*m] F16 -> silu(gate) * up [..., m] F16)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn swiglu_split_f16_kernel(
    x: &Tensor<f16>,
    out: &mut Tensor<f16>,
    #[comptime] m: usize,
    total: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let row = idx / m;
        let col = idx % m;
        let base = row * (2usize * m);
        let g = f32::cast_from(x[base + col]);
        let u = f32::cast_from(x[base + m + col]);
        let neg_g = -g;
        let silu_g = g / (1.0f32 + f32::exp(neg_g));
        out[idx] = f16::cast_from(silu_g * u);
    }
}

fn raw_swiglu_split_f16(x: CubeTensor) -> CubeTensor {
    let x = burn_cubecl::kernel::into_contiguous(x);
    let rank = x.meta.shape().num_dims();
    let two_m = x.meta.shape()[rank - 1];
    let m = two_m / 2;
    let rows = x.meta.shape().iter().take(rank - 1).product::<usize>();
    let total = rows * m;
    let mut out_shape = x.meta.shape().to_vec();
    out_shape[rank - 1] = m;
    let out = CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        Shape::from(out_shape),
        x.client.empty(total * 2),
        DType::F16,
    );
    // SAFETY: contiguous F16 input with even last dim, bounds checked by `idx < total`.
    unsafe {
        swiglu_split_f16_kernel::launch_unchecked(
            &x.client,
            CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            x.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            m,
            total as u32,
        );
    }
    out
}

pub(crate) fn try_swiglu_split_f16<const D: usize>(x: &BurnTensor<D>) -> Option<BurnTensor<D>> {
    if omni_kernel::device(&x.device()).is_none() || x.dtype() != DType::F16 {
        return None;
    }
    let last = D.checked_sub(1)?;
    let shape = x.dims();
    let two_m = shape[last];
    if two_m == 0 || !two_m.is_multiple_of(2) {
        return None;
    }
    let m = two_m / 2;
    let rows = shape.iter().take(last).product::<usize>();
    let total = rows.checked_mul(m)?;
    if total == 0 || total.div_ceil(256) > 65_535 {
        return None;
    }
    let mut out_shape = shape.to_vec();
    out_shape[last] = m;
    let output = omni_kernel::dispatch(
        "lfm3_swiglu_split_f16",
        [x.clone().into_dispatch()],
        Shape::from(out_shape),
        |[x]| raw_swiglu_split_f16(x),
    )?;
    Some(BurnTensor::<D>::from_dispatch(output))
}

// ---------------------------------------------------------------------------
// 4. Fused Split-Half RoPE in FP32 on [b, n, h, d] F16 with precomputed cos/sin [n, d] F32
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn rope_bnhd_f16_kernel(
    x: &Tensor<f16>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    out: &mut Tensor<f16>,
    #[comptime] heads: usize,
    #[comptime] dim: usize,
    seq_len: u32,
    total_pairs: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total_pairs as usize {
        let half = comptime!(dim / 2usize);
        let i = idx % half;
        let rem = idx / half;
        let head = rem % heads;
        let rem2 = rem / heads;
        let t = rem2 % (seq_len as usize);
        let b = rem2 / (seq_len as usize);

        let base = ((b * (seq_len as usize) + t) * heads + head) * dim;
        let cs_base = t * dim;
        let x0 = f32::cast_from(x[base + i]);
        let x1 = f32::cast_from(x[base + i + half]);
        let c0 = cos[cs_base + i];
        let s0 = sin[cs_base + i];
        let c1 = cos[cs_base + i + half];
        let s1 = sin[cs_base + i + half];
        out[base + i] = f16::cast_from(x0 * c0 - x1 * s0);
        out[base + i + half] = f16::cast_from(x1 * c1 + x0 * s1);
    }
}

fn raw_rope_bnhd_f16(x: CubeTensor, cos: CubeTensor, sin: CubeTensor) -> CubeTensor {
    let x = burn_cubecl::kernel::into_contiguous(x);
    let cos = burn_cubecl::kernel::into_contiguous(cos);
    let sin = burn_cubecl::kernel::into_contiguous(sin);
    let shape = x.meta.shape();
    let b = shape[0];
    let n = shape[1];
    let heads = shape[2];
    let dim = shape[3];
    let total_pairs = b * n * heads * (dim / 2);
    let out = CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        shape.clone(),
        x.client.empty(b * n * heads * dim * 2),
        DType::F16,
    );
    // SAFETY: contiguous F16 x [b, n, heads, dim], F32 cos/sin [n, dim], dim even, bounds checked.
    unsafe {
        rope_bnhd_f16_kernel::launch_unchecked(
            &x.client,
            CubeCount::Static(total_pairs.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            x.clone().into_tensor_arg(),
            cos.into_tensor_arg(),
            sin.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            heads,
            dim,
            n as u32,
            total_pairs as u32,
        );
    }
    out
}

pub(crate) fn try_rope_bnhd_f16(
    x: &BurnTensor<4>,
    cos: &BurnTensor<2>,
    sin: &BurnTensor<2>,
) -> Option<BurnTensor<4>> {
    if omni_kernel::device(&x.device()).is_none()
        || x.dtype() != DType::F16
        || cos.dtype() != DType::F32
        || sin.dtype() != DType::F32
    {
        return None;
    }
    let [b, n, heads, dim] = x.dims();
    if dim == 0 || !dim.is_multiple_of(2) || cos.dims() != [n, dim] || sin.dims() != [n, dim] {
        return None;
    }
    let total_pairs = b.checked_mul(n)?.checked_mul(heads)?.checked_mul(dim / 2)?;
    if total_pairs == 0 || total_pairs.div_ceil(256) > 65_535 {
        return None;
    }
    let output = omni_kernel::dispatch(
        "lfm3_rope_bnhd_f16",
        [
            x.clone().into_dispatch(),
            cos.clone().into_dispatch(),
            sin.clone().into_dispatch(),
        ],
        Shape::new([b, n, heads, dim]),
        |[x, cos, sin]| raw_rope_bnhd_f16(x, cos, sin),
    )?;
    Some(BurnTensor::<4>::from_dispatch(output))
}

// ---------------------------------------------------------------------------
// 5. Fused ShortConv Step (n in 1..=4, no bias): 1 dispatch -> (out, next_state)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn short_conv_decode_f16_kernel(
    projected: &Tensor<f16>,
    state: &Tensor<f16>,
    weight: &Tensor<f16>,
    out: &mut Tensor<f16>,
    next_state: &mut Tensor<f16>,
    #[comptime] h: usize,
    #[comptime] ctx: usize,
) {
    let ch = ABSOLUTE_POS;
    if ch < h {
        let kernel = comptime!(ctx + 1usize);
        let b_val = projected[ch];
        let c_val = projected[h + ch];
        let v_val = projected[2usize * h + ch];
        let bv = b_val * v_val;

        let s_base = ch * ctx;
        let w_base = ch * kernel;
        let mut acc = 0.0;
        #[unroll]
        for k in 0..ctx {
            let s = state[s_base + k];
            acc += f32::cast_from(s) * f32::cast_from(weight[w_base + k]);
        }
        acc += f32::cast_from(bv) * f32::cast_from(weight[w_base + ctx]);
        #[unroll]
        for k in 0..ctx - 1usize {
            next_state[s_base + k] = state[s_base + k + 1usize];
        }
        next_state[s_base + (ctx - 1usize)] = bv;
        out[ch] = c_val * f16::cast_from(acc);
    }
}

#[cube(launch_unchecked)]
fn short_conv_step_f16_kernel(
    projected: &Tensor<f16>,
    state: &Tensor<f16>,
    weight: &Tensor<f16>,
    out: &mut Tensor<f16>,
    next_state: &mut Tensor<f16>,
    #[comptime] n: usize,
    #[comptime] h: usize,
    #[comptime] ctx: usize,
) {
    let ch = ABSOLUTE_POS;
    if ch < h {
        let kernel = comptime!(ctx + 1usize);
        let seq_len = comptime!(ctx + n);
        let s_base = ch * ctx;
        let w_base = ch * kernel;

        let mut seq = Array::<f16>::new(seq_len);
        let mut w = Array::<f32>::new(kernel);
        #[unroll]
        for k in 0..ctx {
            seq[k] = state[s_base + k];
        }
        #[unroll]
        for k in 0..kernel {
            w[k] = f32::cast_from(weight[w_base + k]);
        }

        let mut c_vals = Array::<f16>::new(n);
        #[unroll]
        for t in 0..n {
            let p_base = t * (3usize * h);
            let b_val = projected[p_base + ch];
            c_vals[t] = projected[p_base + h + ch];
            let v_val = projected[p_base + 2usize * h + ch];
            seq[ctx + t] = b_val * v_val;
        }

        #[unroll]
        for t in 0..n {
            let mut acc = 0.0f32;
            #[unroll]
            for k in 0..kernel {
                acc += f32::cast_from(seq[t + k]) * w[k];
            }
            out[t * h + ch] = c_vals[t] * f16::cast_from(acc);
        }

        #[unroll]
        for j in 0..ctx {
            next_state[s_base + j] = seq[n + j];
        }
    }
}

fn raw_short_conv_decode_f16(
    projected: CubeTensor,
    state: CubeTensor,
    weight: CubeTensor,
) -> [CubeTensor; 2] {
    let projected = burn_cubecl::kernel::into_contiguous(projected);
    let state = burn_cubecl::kernel::into_contiguous(state);
    let weight = burn_cubecl::kernel::into_contiguous(weight);
    let n = projected.meta.shape()[1];
    let h = state.meta.shape()[1];
    let ctx = state.meta.shape()[2];
    let out = CubeTensor::new_contiguous(
        projected.client.clone(),
        projected.device.clone(),
        Shape::new([1, n, h]),
        projected.client.empty(n * h * 2),
        DType::F16,
    );
    let next_state = CubeTensor::new_contiguous(
        projected.client.clone(),
        projected.device.clone(),
        Shape::new([1, h, ctx]),
        projected.client.empty(h * ctx * 2),
        DType::F16,
    );
    // SAFETY: validated F16 projected [1, n, 3*h] (n in 1..=4), state [1, h, ctx],
    // weight [h, 1, ctx+1], ctx in 1..=16, and h.div_ceil(256) <= 65_535.
    unsafe {
        if n == 1 {
            short_conv_decode_f16_kernel::launch_unchecked(
                &projected.client,
                CubeCount::Static(h.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                projected.clone().into_tensor_arg(),
                state.into_tensor_arg(),
                weight.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                next_state.clone().into_tensor_arg(),
                h,
                ctx,
            );
        } else {
            short_conv_step_f16_kernel::launch_unchecked(
                &projected.client,
                CubeCount::Static(h.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                projected.clone().into_tensor_arg(),
                state.into_tensor_arg(),
                weight.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                next_state.clone().into_tensor_arg(),
                n,
                h,
                ctx,
            );
        }
    }
    [out, next_state]
}

pub(crate) fn can_short_conv_decode_f16(
    projected: &BurnTensor<3>,
    weight: &BurnTensor<3>,
    ctx: usize,
) -> bool {
    if omni_kernel::device(&projected.device()).is_none()
        || projected.device() != weight.device()
        || projected.dtype() != DType::F16
        || weight.dtype() != DType::F16
    {
        return false;
    }
    let [bp, np, w3] = projected.dims();
    let [wh, wg, wk] = weight.dims();
    bp == 1
        && (1..=4).contains(&np)
        && wh > 0
        && wh.div_ceil(256) <= 65_535
        && w3 == 3 * wh
        && (1..=16).contains(&ctx)
        && wg == 1
        && wk == ctx + 1
}

pub(crate) fn try_short_conv_decode_f16(
    projected: &BurnTensor<3>,
    state: &BurnTensor<3>,
    weight: &BurnTensor<3>,
) -> Option<(BurnTensor<3>, BurnTensor<3>)> {
    let [bs, h, ctx] = state.dims();
    if !can_short_conv_decode_f16(projected, weight, ctx)
        || state.device() != projected.device()
        || state.dtype() != DType::F16
        || bs != 1
        || h != weight.dims()[0]
    {
        return None;
    }
    let np = projected.dims()[1];
    let [out, next_state] = omni_kernel::dispatch2(
        "lfm3_short_conv_decode_f16",
        [
            projected.clone().into_dispatch(),
            state.clone().into_dispatch(),
            weight.clone().into_dispatch(),
        ],
        [Shape::new([1, np, h]), Shape::new([1, h, ctx])],
        [DType::F16, DType::F16],
        |[p, s, w]| raw_short_conv_decode_f16(p, s, w),
    )?;
    Some((
        BurnTensor::<3>::from_dispatch(out),
        BurnTensor::<3>::from_dispatch(next_state),
    ))
}
