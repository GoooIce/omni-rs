//! Fused CubeCL GPU kernels for `SpeechSynthStream` on Burn `Fusion<CubeRuntime>` (`Metal`/`Wgpu`).
//!
//! Covers GPU-resident 3-pass MaskGIT sampling (O(1) repetition window, temperature, top-k,
//! sticky EOS latch, codebook embedding sum) and GPU-resident LiquidCodec FSQ dequantization +
//! polar-to-rect + overlap-add auto-tail drain into a single packed readback buffer.
// CubeCL `#[cube]` kernels check IEEE 754 finiteness via `x - x == 0.0` / `x != x` and use
// explicit statement-level branches per `docs/cube-dsl-pitfalls.md`.
#![allow(clippy::eq_op, clippy::collapsible_if, clippy::assign_op_pattern)]
use burn::tensor::{DType, FloatDType, Shape, Tensor as BurnTensor, f16};
use cubecl::prelude::*;
use omni_kernel::RawTensor;
use omni_r2t2::tensor::Embedding;

pub(crate) const PACKED_HEADER_LEN: usize = 8;
pub(crate) const STREAM_FLAGS_LEN: usize = 5;
pub(crate) const MAX_GPU_CODEBOOK_SIZE: usize = 4096;

fn u32_metadata(reference: &RawTensor, values: &[u32]) -> RawTensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    RawTensor::new_contiguous(
        reference.client.clone(),
        reference.device.clone(),
        Shape::new([values.len()]),
        reference.client.create_from_slice(&bytes),
        DType::U32,
    )
}

fn f32_metadata(reference: &RawTensor, values: &[f32]) -> RawTensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    RawTensor::new_contiguous(
        reference.client.clone(),
        reference.device.clone(),
        Shape::new([values.len()]),
        reference.client.create_from_slice(&bytes),
        DType::F32,
    )
}

// ---------------------------------------------------------------------------
// 1. DepthDecoder GPU token gather + h_proj fusion
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn depth_gather_tokens_kernel<F: Float>(
    h_proj: &Tensor<F>,
    packed_embs: &Tensor<F>,
    mask: &Tensor<F>,
    codes_state: &Tensor<f32>,
    out: &mut Tensor<F>,
    #[comptime] num_codebooks: usize,
    #[comptime] vocab: usize,
    #[comptime] h: usize,
) {
    let idx = ABSOLUTE_POS;
    let total = comptime!(num_codebooks * h);
    if idx < total {
        let book = idx / h;
        let col = idx % h;
        let c = codes_state[book];
        let mut tok = mask[col];
        if c >= 0.0f32 {
            let code = u32::cast_from(c + 0.5f32) as usize;
            tok = packed_embs[(book * vocab + code) * h + col];
        }
        out[idx] = h_proj[idx] + tok;
    }
}

pub(crate) fn try_depth_gather_tokens(
    h_proj: &BurnTensor<3>,
    packed_embs: &BurnTensor<3>,
    mask: &BurnTensor<1>,
    codes_state: &BurnTensor<1>,
) -> Option<BurnTensor<3>> {
    if omni_kernel::device(&h_proj.device()).is_none() || codes_state.dtype() != DType::F32 {
        return None;
    }
    let [b, n, h] = h_proj.dims();
    let [pn, vocab, ph] = packed_embs.dims();
    if b != 1 || n == 0 || h == 0 || pn != n || ph != h || mask.dims() != [h] {
        return None;
    }
    let dtype = h_proj.dtype();
    if packed_embs.dtype() != dtype || mask.dtype() != dtype {
        return None;
    }
    if !matches!(dtype, DType::F16 | DType::F32) {
        return None;
    }
    let out = omni_kernel::dispatch(
        "lfm3_depth_gather_tokens",
        [
            h_proj.clone().into_dispatch(),
            packed_embs.clone().into_dispatch(),
            mask.clone().into_dispatch(),
            codes_state.clone().into_dispatch(),
        ],
        Shape::new([1, n, h]),
        move |[h_proj, packed_embs, mask, codes_state]| {
            let h_proj = burn_cubecl::kernel::into_contiguous(h_proj);
            let packed_embs = burn_cubecl::kernel::into_contiguous(packed_embs);
            let mask = burn_cubecl::kernel::into_contiguous(mask);
            let codes_state = burn_cubecl::kernel::into_contiguous(codes_state);
            let total = n * h;
            let out = omni_kernel::empty_tensor(&h_proj, Shape::new([1, n, h]), h_proj.dtype);
            // SAFETY: shapes and dtypes validated above; indices bounded by `idx < n * h`.
            unsafe {
                match h_proj.dtype {
                    DType::F16 => depth_gather_tokens_kernel::launch_unchecked::<f16>(
                        &h_proj.client,
                        CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        h_proj.clone().into_tensor_arg(),
                        packed_embs.into_tensor_arg(),
                        mask.into_tensor_arg(),
                        codes_state.into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        n,
                        vocab,
                        h,
                    ),
                    DType::F32 => depth_gather_tokens_kernel::launch_unchecked::<f32>(
                        &h_proj.client,
                        CubeCount::Static(total.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        h_proj.clone().into_tensor_arg(),
                        packed_embs.into_tensor_arg(),
                        mask.into_tensor_arg(),
                        codes_state.into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        n,
                        vocab,
                        h,
                    ),
                    _ => unreachable!("validated F16/F32"),
                }
            }
            out
        },
    )?;
    Some(BurnTensor::<3>::from_dispatch(out))
}

// ---------------------------------------------------------------------------
// 2. GPU MaskGIT pass sampler (rep penalty + temp + top-k + greedy/CDF)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn sample_pass_kernel(
    logits: &Tensor<f32>,
    rep_counts: &Tensor<f32>,
    reveal_books: &Tensor<u32>,
    draws: &Tensor<f32>,
    pass_out: &mut Tensor<f32>,
    rep_penalty: f32,
    temperature: f32,
    has_temp: u32,
    is_sampling: u32,
    top_k: u32,
    #[comptime] vocab: usize,
) {
    let tid = UNIT_POS as usize;
    let cube_idx = CUBE_POS_X as usize;
    let book = reveal_books[cube_idx] as usize;
    let block_dim = 128usize;

    let mut scores = Shared::<[f32]>::new_slice(vocab);
    let mut s_val = Shared::<[f32]>::new_slice(128usize);
    let mut s_val2 = Shared::<[f32]>::new_slice(128usize);
    let mut s_idx = Shared::<[u32]>::new_slice(128usize);
    let mut s_aux = Shared::<[u32]>::new_slice(128usize);
    let mut s_err = Shared::<[u32]>::new_slice(128usize);

    let mut local_err = 0u32;
    let mut local_fin_cnt = 0u32;
    let mut i = tid;
    while i < vocab {
        let mut s = logits[cube_idx * vocab + i];
        let diff = s - s;
        if s != s || (s > 0.0f32 && diff != 0.0f32) {
            local_err = 1u32;
        }
        if rep_penalty != 1.0f32 {
            if rep_counts[book * vocab + i] > 0.5f32 {
                if s < 0.0f32 {
                    s = s * rep_penalty;
                } else {
                    s = s / rep_penalty;
                }
            }
        }
        if is_sampling == 1u32 && has_temp == 1u32 {
            s = s / temperature;
            let diff2 = s - s;
            if s != s || (s > 0.0f32 && diff2 != 0.0f32) {
                local_err = 1u32;
            }
        }
        let d_fin = s - s;
        if d_fin == 0.0f32 {
            local_fin_cnt += 1u32;
        }
        scores[i] = s;
        i += block_dim;
    }

    s_err[tid] = local_err;
    s_aux[tid] = local_fin_cnt;
    sync_cube();

    if tid == 0usize {
        let mut any_err = 0u32;
        let mut total_fin = 0u32;
        for t in 0..128usize {
            if s_err[t] != 0u32 {
                any_err = 1u32;
            }
            total_fin += s_aux[t];
        }
        if total_fin == 0u32 {
            any_err = 1u32;
        }
        s_err[0usize] = any_err;
        s_aux[0usize] = total_fin;
    }
    sync_cube();

    let any_err = s_err[0usize];
    let total_fin = s_aux[0usize];

    if any_err == 0u32 {
        if is_sampling == 0u32 {
            let mut has_best = 0u32;
            let mut best_val = 0.0f32;
            let mut best_idx = 0u32;
            let mut j = tid;
            while j < vocab {
                let s = scores[j];
                if (s - s) == 0.0f32 {
                    if has_best == 0u32 || s > best_val || (s == best_val && (j as u32) < best_idx)
                    {
                        best_val = s;
                        best_idx = j as u32;
                        has_best = 1u32;
                    }
                }
                j += block_dim;
            }
            s_val[tid] = best_val;
            s_idx[tid] = best_idx;
            s_aux[tid] = has_best;
            sync_cube();

            if tid == 0usize {
                let mut g_has = 0u32;
                let mut g_val = 0.0f32;
                let mut g_idx = 0u32;
                for t in 0..128usize {
                    if s_aux[t] != 0u32 {
                        let v = s_val[t];
                        let id = s_idx[t];
                        if g_has == 0u32 || v > g_val || (v == g_val && id < g_idx) {
                            g_val = v;
                            g_idx = id;
                            g_has = 1u32;
                        }
                    }
                }
                pass_out[cube_idx * 2usize] = f32::cast_from(g_idx);
                pass_out[cube_idx * 2usize + 1usize] = 0.0f32;
            }
        } else {
            let mut has_local = 0u32;
            let mut l_max = 0.0f32;
            let mut l_min = 0.0f32;
            let mut j = tid;
            while j < vocab {
                let s = scores[j];
                if (s - s) == 0.0f32 {
                    if has_local == 0u32 {
                        l_max = s;
                        l_min = s;
                        has_local = 1u32;
                    } else {
                        if s > l_max {
                            l_max = s;
                        }
                        if s < l_min {
                            l_min = s;
                        }
                    }
                }
                j += block_dim;
            }
            s_val[tid] = l_max;
            s_val2[tid] = l_min;
            s_aux[tid] = has_local;
            sync_cube();

            if tid == 0usize {
                let mut g_has = 0u32;
                let mut g_max = 0.0f32;
                let mut g_min = 0.0f32;
                for t in 0..128usize {
                    if s_aux[t] != 0u32 {
                        let mx = s_val[t];
                        let mn = s_val2[t];
                        if g_has == 0u32 {
                            g_max = mx;
                            g_min = mn;
                            g_has = 1u32;
                        } else {
                            if mx > g_max {
                                g_max = mx;
                            }
                            if mn < g_min {
                                g_min = mn;
                            }
                        }
                    }
                }
                s_val[0usize] = g_max;
                s_val2[0usize] = g_min;
                s_val[1usize] = g_min;
                s_val2[1usize] = g_max;
                s_err[1usize] = 0u32;
            }
            sync_cube();

            let global_max = s_val[0usize];
            let mut apply_thresh = 0u32;
            if top_k > 0u32 && top_k < total_fin {
                apply_thresh = 1u32;
                for _iter in 0..32u32 {
                    let done = s_err[1usize];
                    if done == 0u32 {
                        let lo = s_val[1usize];
                        let hi = s_val2[1usize];
                        let mid = lo + (hi - lo) * 0.5f32;
                        let mut cnt = 0u32;
                        let mut min_ge = hi;
                        let mut max_lt = lo;
                        let mut has_ge = 0u32;
                        let mut has_lt = 0u32;
                        let mut m = tid;
                        while m < vocab {
                            let s = scores[m];
                            if (s - s) == 0.0f32 {
                                if s >= mid {
                                    cnt += 1u32;
                                    if has_ge == 0u32 || s < min_ge {
                                        min_ge = s;
                                        has_ge = 1u32;
                                    }
                                } else {
                                    if has_lt == 0u32 || s > max_lt {
                                        max_lt = s;
                                        has_lt = 1u32;
                                    }
                                }
                            }
                            m += block_dim;
                        }
                        s_idx[tid] = cnt;
                        s_aux[tid] = has_ge + has_lt * 2u32;
                        s_val[tid] = min_ge;
                        s_val2[tid] = max_lt;
                        sync_cube();

                        if tid == 0usize {
                            let mut total_ge = 0u32;
                            let mut g_min_ge = hi;
                            let mut g_max_lt = lo;
                            let mut g_has_ge = 0u32;
                            let mut g_has_lt = 0u32;
                            for t in 0..128usize {
                                total_ge += s_idx[t];
                                let flags = s_aux[t];
                                if (flags & 1u32) != 0u32 {
                                    let v = s_val[t];
                                    if g_has_ge == 0u32 || v < g_min_ge {
                                        g_min_ge = v;
                                        g_has_ge = 1u32;
                                    }
                                }
                                if (flags & 2u32) != 0u32 {
                                    let v = s_val2[t];
                                    if g_has_lt == 0u32 || v > g_max_lt {
                                        g_max_lt = v;
                                        g_has_lt = 1u32;
                                    }
                                }
                            }
                            let mut next_lo = lo;
                            let mut next_hi = hi;
                            if total_ge >= top_k {
                                next_lo = g_min_ge;
                            } else {
                                next_hi = g_max_lt;
                            }
                            s_val[1usize] = next_lo;
                            s_val2[1usize] = next_hi;
                            if next_lo >= next_hi || mid == lo || mid == hi {
                                s_err[1usize] = 1u32;
                            }
                        }
                        sync_cube();
                    }
                }
            }

            let threshold = s_val[1usize];
            let mut local_sum = 0.0f32;
            let mut p = tid;
            while p < vocab {
                let s = scores[p];
                let mut w = 0.0f32;
                if (s - s) == 0.0f32 {
                    if apply_thresh == 0u32 || s >= threshold {
                        w = f32::exp(s - global_max);
                    }
                }
                scores[p] = w;
                local_sum += w;
                p += block_dim;
            }
            s_val[tid] = local_sum;
            sync_cube();

            if tid == 0usize {
                let mut total_sum = 0.0f32;
                for t in 0..128usize {
                    total_sum += s_val[t];
                }
                if (total_sum - total_sum) != 0.0f32 || total_sum <= 0.0f32 {
                    pass_out[cube_idx * 2usize] = 0.0f32;
                    pass_out[cube_idx * 2usize + 1usize] = 1.0f32;
                } else {
                    let target = draws[cube_idx] * total_sum;
                    let mut cum = 0.0f32;
                    let mut chosen = 0u32;
                    let mut found = 0u32;
                    let mut last_pos = 0u32;
                    for idx in 0..vocab {
                        let w = scores[idx];
                        if w > 0.0f32 {
                            last_pos = idx as u32;
                        }
                        cum += w;
                        if found == 0u32 && target < cum {
                            chosen = idx as u32;
                            found = 1u32;
                        }
                    }
                    if found == 0u32 {
                        chosen = last_pos;
                    }
                    pass_out[cube_idx * 2usize] = f32::cast_from(chosen);
                    pass_out[cube_idx * 2usize + 1usize] = 0.0f32;
                }
            }
        }
    } else if tid == 0usize {
        pass_out[cube_idx * 2usize] = 0.0f32;
        pass_out[cube_idx * 2usize + 1usize] = 1.0f32;
    }
}

#[cube(launch_unchecked)]
fn scatter_pass_codes_kernel(
    prev_codes_state: &Tensor<f32>,
    pass_out: &Tensor<f32>,
    reveal_books: &Tensor<u32>,
    next_codes_state: &mut Tensor<f32>,
    #[comptime] num_codebooks: usize,
    #[comptime] take: usize,
) {
    if UNIT_POS == 0u32 {
        for b in 0..num_codebooks {
            next_codes_state[b] = prev_codes_state[b];
        }
        let mut err = prev_codes_state[num_codebooks];
        for c in 0..take {
            let book = reveal_books[c] as usize;
            next_codes_state[book] = pass_out[c * 2usize];
            if pass_out[c * 2usize + 1usize] > 0.5f32 {
                err = 1.0f32;
            }
        }
        next_codes_state[num_codebooks] = err;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_sample_pass(
    logits: &BurnTensor<2>,
    rep_counts: &BurnTensor<2>,
    prev_codes_state: &BurnTensor<1>,
    reveal_books: &[u32],
    draws: &[f32],
    rep_penalty: f32,
    temperature: Option<f32>,
    is_sampling: bool,
    top_k: usize,
) -> Option<BurnTensor<1>> {
    if omni_kernel::device(&logits.device()).is_none()
        || logits.dtype() != DType::F32
        || rep_counts.dtype() != DType::F32
        || prev_codes_state.dtype() != DType::F32
    {
        return None;
    }
    let [take, vocab] = logits.dims();
    let [num_codebooks, rep_vocab] = rep_counts.dims();
    if take == 0
        || vocab == 0
        || vocab > MAX_GPU_CODEBOOK_SIZE
        || rep_vocab != vocab
        || reveal_books.len() != take
        || draws.len() != take
        || prev_codes_state.dims() != [num_codebooks + 1]
    {
        return None;
    }
    let reveal_vec = reveal_books.to_vec();
    let draws_vec = draws.to_vec();
    let has_temp = u32::from(temperature.is_some());
    let temp_val = temperature.unwrap_or(1.0);
    let sampling_u32 = u32::from(is_sampling);
    let top_k_u32 = top_k.min(vocab) as u32;
    let out = omni_kernel::dispatch_dtype(
        "lfm3_speech_sample_pass",
        [
            logits.clone().into_dispatch(),
            rep_counts.clone().into_dispatch(),
            prev_codes_state.clone().into_dispatch(),
        ],
        Shape::new([num_codebooks + 1]),
        DType::F32,
        move |[logits, rep_counts, prev_codes_state]| {
            let logits = burn_cubecl::kernel::into_contiguous(logits);
            let rep_counts = burn_cubecl::kernel::into_contiguous(rep_counts);
            let prev_codes_state = burn_cubecl::kernel::into_contiguous(prev_codes_state);
            let reveal_t = u32_metadata(&logits, &reveal_vec);
            let draws_t = f32_metadata(&logits, &draws_vec);
            let pass_out = omni_kernel::empty_tensor(&logits, Shape::new([take, 2]), DType::F32);
            let next_codes_state =
                omni_kernel::empty_tensor(&logits, Shape::new([num_codebooks + 1]), DType::F32);
            // SAFETY: shapes, F32 dtypes, and vocab <= MAX_GPU_CODEBOOK_SIZE validated above.
            unsafe {
                sample_pass_kernel::launch_unchecked(
                    &logits.client,
                    CubeCount::Static(take as u32, 1, 1),
                    CubeDim::new_1d(128),
                    logits.clone().into_tensor_arg(),
                    rep_counts.into_tensor_arg(),
                    reveal_t.clone().into_tensor_arg(),
                    draws_t.into_tensor_arg(),
                    pass_out.clone().into_tensor_arg(),
                    rep_penalty,
                    temp_val,
                    has_temp,
                    sampling_u32,
                    top_k_u32,
                    vocab,
                );
                scatter_pass_codes_kernel::launch_unchecked(
                    &logits.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(32),
                    prev_codes_state.into_tensor_arg(),
                    pass_out.into_tensor_arg(),
                    reveal_t.into_tensor_arg(),
                    next_codes_state.clone().into_tensor_arg(),
                    num_codebooks,
                    take,
                );
            }
            next_codes_state
        },
    )?;
    Some(BurnTensor::<1>::from_dispatch(out))
}

// ---------------------------------------------------------------------------
// 3. Sticky EOS latch + O(1) GPU repetition ring update + Codebook embed sum
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn commit_codes_and_flags_kernel(
    codes_state: &Tensor<f32>,
    prev_flags: &Tensor<f32>,
    out_codes: &mut Tensor<f32>,
    next_flags: &mut Tensor<f32>,
    audio_eos_code: u32,
    max_valid_code: u32,
    rep_window: u32,
    #[comptime] num_codebooks: usize,
) {
    if UNIT_POS == 0u32 {
        let prev_eos = prev_flags[0usize];
        let prev_valid = prev_flags[1usize];
        let prev_err = prev_flags[2usize];
        let prev_head = prev_flags[3usize];
        let prev_len = prev_flags[4usize];

        let mut hit_eos = 0u32;
        for b in 0..num_codebooks {
            let c = u32::cast_from(codes_state[b] + 0.5f32);
            if c == audio_eos_code {
                hit_eos = 1u32;
            }
        }
        let mut now_eos = 0.0f32;
        if prev_eos > 0.5f32 || hit_eos != 0u32 {
            now_eos = 1.0f32;
        }
        let mut now_err = 0.0f32;
        if prev_err > 0.5f32 || codes_state[num_codebooks] > 0.5f32 {
            now_err = 1.0f32;
        }

        let eos_f = f32::cast_from(audio_eos_code);
        let max_v_f = f32::cast_from(max_valid_code);
        for b in 0..num_codebooks {
            if now_eos > 0.5f32 {
                out_codes[b] = eos_f;
            } else {
                let mut v = codes_state[b];
                if v < 0.0f32 {
                    v = 0.0f32;
                }
                if v > max_v_f {
                    v = max_v_f;
                }
                out_codes[b] = v;
            }
        }

        let mut next_valid = prev_valid;
        let mut next_head = prev_head;
        let mut next_len = prev_len;
        if now_eos < 0.5f32 && now_err < 0.5f32 {
            next_valid = prev_valid + 1.0f32;
            if rep_window > 0u32 {
                let h_u = u32::cast_from(prev_head + 0.5f32);
                let l_u = u32::cast_from(prev_len + 0.5f32);
                let nh = (h_u + 1u32) % rep_window;
                let mut nl = l_u + 1u32;
                if nl > rep_window {
                    nl = rep_window;
                }
                next_head = f32::cast_from(nh);
                next_len = f32::cast_from(nl);
            }
        }
        next_flags[0usize] = now_eos;
        next_flags[1usize] = next_valid;
        next_flags[2usize] = now_err;
        next_flags[3usize] = next_head;
        next_flags[4usize] = next_len;
    }
}

pub(crate) fn try_commit_codes_and_flags(
    codes_state: &BurnTensor<1>,
    prev_flags: &BurnTensor<1>,
    audio_eos_code: u32,
    max_valid_code: u32,
    rep_window: usize,
) -> Option<(BurnTensor<1>, BurnTensor<1>)> {
    if omni_kernel::device(&codes_state.device()).is_none()
        || codes_state.dtype() != DType::F32
        || prev_flags.dtype() != DType::F32
        || prev_flags.dims() != [STREAM_FLAGS_LEN]
    {
        return None;
    }
    let num_codebooks = codes_state.dims()[0].checked_sub(1)?;
    if num_codebooks == 0 {
        return None;
    }
    let [out_codes, next_flags] = omni_kernel::dispatch2(
        "lfm3_speech_commit_frame",
        [
            codes_state.clone().into_dispatch(),
            prev_flags.clone().into_dispatch(),
        ],
        [Shape::new([num_codebooks]), Shape::new([STREAM_FLAGS_LEN])],
        [DType::F32, DType::F32],
        move |[codes_state, prev_flags]| {
            let codes_state = burn_cubecl::kernel::into_contiguous(codes_state);
            let prev_flags = burn_cubecl::kernel::into_contiguous(prev_flags);
            let out_codes =
                omni_kernel::empty_tensor(&codes_state, Shape::new([num_codebooks]), DType::F32);
            let next_flags =
                omni_kernel::empty_tensor(&codes_state, Shape::new([STREAM_FLAGS_LEN]), DType::F32);
            // SAFETY: shapes validated above; single unit writes disjoint indices.
            unsafe {
                commit_codes_and_flags_kernel::launch_unchecked(
                    &codes_state.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(32),
                    codes_state.clone().into_tensor_arg(),
                    prev_flags.into_tensor_arg(),
                    out_codes.clone().into_tensor_arg(),
                    next_flags.clone().into_tensor_arg(),
                    audio_eos_code,
                    max_valid_code,
                    rep_window as u32,
                    num_codebooks,
                );
            }
            [out_codes, next_flags]
        },
    )?;
    Some((
        BurnTensor::<1>::from_dispatch(out_codes),
        BurnTensor::<1>::from_dispatch(next_flags),
    ))
}

#[cube(launch_unchecked)]
fn update_rep_window_kernel(
    out_codes: &Tensor<f32>,
    prev_flags: &Tensor<f32>,
    next_flags: &Tensor<f32>,
    rep_counts: &mut Tensor<f32>,
    rep_ring: &mut Tensor<f32>,
    #[comptime] num_codebooks: usize,
    #[comptime] vocab: usize,
    #[comptime] rep_window: usize,
) {
    let b = UNIT_POS as usize;
    if b < num_codebooks {
        let now_eos = next_flags[0usize];
        let now_err = next_flags[2usize];
        if now_eos < 0.5f32 && now_err < 0.5f32 {
            let head = u32::cast_from(prev_flags[3usize] + 0.5f32) as usize;
            let len = u32::cast_from(prev_flags[4usize] + 0.5f32) as usize;
            if len >= rep_window {
                let old_code = u32::cast_from(rep_ring[head * num_codebooks + b] + 0.5f32) as usize;
                let old_idx = b * vocab + old_code;
                let mut dec = rep_counts[old_idx] - 1.0f32;
                if dec < 0.0f32 {
                    dec = 0.0f32;
                }
                rep_counts[old_idx] = dec;
            }
            let new_code = u32::cast_from(out_codes[b] + 0.5f32) as usize;
            rep_ring[head * num_codebooks + b] = f32::cast_from(new_code);
            let new_idx = b * vocab + new_code;
            rep_counts[new_idx] = rep_counts[new_idx] + 1.0f32;
        }
    }
}

pub(crate) fn try_update_rep_window(
    out_codes: &BurnTensor<1>,
    prev_flags: &BurnTensor<1>,
    next_flags: &BurnTensor<1>,
    rep_counts: BurnTensor<2>,
    rep_ring: BurnTensor<2>,
) -> Option<(BurnTensor<2>, BurnTensor<2>)> {
    if omni_kernel::device(&out_codes.device()).is_none()
        || out_codes.dtype() != DType::F32
        || prev_flags.dtype() != DType::F32
        || next_flags.dtype() != DType::F32
        || rep_counts.dtype() != DType::F32
        || rep_ring.dtype() != DType::F32
    {
        return None;
    }
    let [num_codebooks, vocab] = rep_counts.dims();
    let [rep_window, ring_books] = rep_ring.dims();
    if num_codebooks == 0
        || num_codebooks > 32
        || ring_books != num_codebooks
        || rep_window == 0
        || out_codes.dims() != [num_codebooks]
    {
        return None;
    }
    let [next_counts, next_ring] = omni_kernel::dispatch2(
        "lfm3_speech_update_rep_window",
        [
            out_codes.clone().into_dispatch(),
            prev_flags.clone().into_dispatch(),
            next_flags.clone().into_dispatch(),
            rep_counts.into_dispatch(),
            rep_ring.into_dispatch(),
        ],
        [
            Shape::new([num_codebooks, vocab]),
            Shape::new([rep_window, num_codebooks]),
        ],
        [DType::F32, DType::F32],
        move |[out_codes, prev_flags, next_flags, rep_counts, rep_ring]| {
            let out_codes = burn_cubecl::kernel::into_contiguous(out_codes);
            let prev_flags = burn_cubecl::kernel::into_contiguous(prev_flags);
            let next_flags = burn_cubecl::kernel::into_contiguous(next_flags);
            let rep_counts = burn_cubecl::kernel::into_contiguous(rep_counts);
            let rep_ring = burn_cubecl::kernel::into_contiguous(rep_ring);
            // SAFETY: sole stream ownership of rep_counts/rep_ring chained through dispatch2;
            // each thread b in 0..num_codebooks updates disjoint row `b` of rep_counts & col `b` of rep_ring.
            unsafe {
                update_rep_window_kernel::launch_unchecked(
                    &out_codes.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(32),
                    out_codes.clone().into_tensor_arg(),
                    prev_flags.into_tensor_arg(),
                    next_flags.into_tensor_arg(),
                    rep_counts.clone().into_tensor_arg(),
                    rep_ring.clone().into_tensor_arg(),
                    num_codebooks,
                    vocab,
                    rep_window,
                );
            }
            [rep_counts, rep_ring]
        },
    )?;
    Some((
        BurnTensor::<2>::from_dispatch(next_counts),
        BurnTensor::<2>::from_dispatch(next_ring),
    ))
}

#[cube(launch_unchecked)]
fn codebook_embed_sum_4shard_kernel<F: Float>(
    out_codes: &Tensor<f32>,
    shard0: &Tensor<F>,
    shard1: &Tensor<F>,
    shard2: &Tensor<F>,
    shard3: &Tensor<F>,
    out_emb: &mut Tensor<F>,
    #[comptime] num_codebooks: usize,
    #[comptime] vocab: usize,
    #[comptime] hidden: usize,
    #[comptime] shard_rows: usize,
) {
    let col = ABSOLUTE_POS;
    if col < hidden {
        let mut acc = 0.0f32;
        for b in 0..num_codebooks {
            let code = u32::cast_from(out_codes[b] + 0.5f32) as usize;
            let row = b * vocab + code;
            let shard = row / shard_rows;
            let local_row = row % shard_rows;
            let off = local_row * hidden + col;
            if shard == 0usize {
                acc += f32::cast_from(shard0[off]);
            } else if shard == 1usize {
                acc += f32::cast_from(shard1[off]);
            } else if shard == 2usize {
                acc += f32::cast_from(shard2[off]);
            } else {
                acc += f32::cast_from(shard3[off]);
            }
        }
        out_emb[col] = F::cast_from(acc);
    }
}

pub(crate) fn try_codebook_embed_sum(
    out_codes: &BurnTensor<1>,
    embedding: &Embedding,
    vocab: usize,
    hidden: usize,
) -> Option<BurnTensor<3>> {
    if omni_kernel::device(&out_codes.device()).is_none() || out_codes.dtype() != DType::F32 {
        return None;
    }
    let shards = embedding.shards();
    if shards.is_empty() || shards.len() > 4 {
        return None;
    }
    let num_codebooks = out_codes.dims()[0];
    let dtype = shards[0].dtype();
    if !matches!(dtype, DType::F16 | DType::F32) || num_codebooks == 0 || hidden == 0 {
        return None;
    }
    let s0 = shards[0].clone().into_dispatch();
    let s1 = shards.get(1).unwrap_or(&shards[0]).clone().into_dispatch();
    let s2 = shards.get(2).unwrap_or(&shards[0]).clone().into_dispatch();
    let s3 = shards.get(3).unwrap_or(&shards[0]).clone().into_dispatch();
    let out = omni_kernel::dispatch_dtype(
        "lfm3_speech_codebook_embed_sum",
        [out_codes.clone().into_dispatch(), s0, s1, s2, s3],
        Shape::new([1, 1, hidden]),
        dtype,
        move |[out_codes, s0, s1, s2, s3]| {
            let out_codes = burn_cubecl::kernel::into_contiguous(out_codes);
            let s0 = burn_cubecl::kernel::into_contiguous(s0);
            let s1 = burn_cubecl::kernel::into_contiguous(s1);
            let s2 = burn_cubecl::kernel::into_contiguous(s2);
            let s3 = burn_cubecl::kernel::into_contiguous(s3);
            let out_emb = omni_kernel::empty_tensor(&s0, Shape::new([1, 1, hidden]), s0.dtype);
            // SAFETY: shard bounds validated (`shards.len() <= 4`, `Embedding::SHARD_ROWS`).
            unsafe {
                match s0.dtype {
                    DType::F16 => codebook_embed_sum_4shard_kernel::launch_unchecked::<f16>(
                        &s0.client,
                        CubeCount::Static(hidden.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        out_codes.into_tensor_arg(),
                        s0.clone().into_tensor_arg(),
                        s1.into_tensor_arg(),
                        s2.into_tensor_arg(),
                        s3.into_tensor_arg(),
                        out_emb.clone().into_tensor_arg(),
                        num_codebooks,
                        vocab,
                        hidden,
                        Embedding::SHARD_ROWS,
                    ),
                    DType::F32 => codebook_embed_sum_4shard_kernel::launch_unchecked::<f32>(
                        &s0.client,
                        CubeCount::Static(hidden.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        out_codes.into_tensor_arg(),
                        s0.clone().into_tensor_arg(),
                        s1.into_tensor_arg(),
                        s2.into_tensor_arg(),
                        s3.into_tensor_arg(),
                        out_emb.clone().into_tensor_arg(),
                        num_codebooks,
                        vocab,
                        hidden,
                        Embedding::SHARD_ROWS,
                    ),
                    _ => unreachable!("validated F16/F32"),
                }
            }
            out_emb
        },
    )?;
    Some(BurnTensor::<3>::from_dispatch(out))
}

#[cube(launch_unchecked)]
fn reset_pending_count_kernel(flags: &Tensor<f32>, out: &mut Tensor<f32>) {
    if UNIT_POS == 0u32 {
        out[0usize] = flags[0usize];
        out[1usize] = 0.0f32;
        out[2usize] = flags[2usize];
        out[3usize] = flags[3usize];
        out[4usize] = flags[4usize];
    }
}

pub(crate) fn try_reset_pending_count(flags: &BurnTensor<1>) -> Option<BurnTensor<1>> {
    if omni_kernel::device(&flags.device()).is_none()
        || flags.dtype() != DType::F32
        || flags.dims() != [STREAM_FLAGS_LEN]
    {
        return None;
    }
    let out = omni_kernel::dispatch_dtype(
        "lfm3_speech_reset_pending_count",
        [flags.clone().into_dispatch()],
        Shape::new([STREAM_FLAGS_LEN]),
        DType::F32,
        move |[flags]| {
            let flags = burn_cubecl::kernel::into_contiguous(flags);
            let out = omni_kernel::empty_tensor(&flags, Shape::new([STREAM_FLAGS_LEN]), DType::F32);
            // SAFETY: fixed length STREAM_FLAGS_LEN == 5.
            unsafe {
                reset_pending_count_kernel::launch_unchecked(
                    &flags.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(32),
                    flags.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                );
            }
            out
        },
    )?;
    Some(BurnTensor::<1>::from_dispatch(out))
}

// ---------------------------------------------------------------------------
// 4. GPU LiquidCodec FSQ dequantization + polar-to-rect + OLA auto-tail pack
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn fsq_dequant_kernel<F: Float>(
    batch_codes: &Tensor<f32>,
    levels: &Tensor<u32>,
    out: &mut Tensor<F>,
    #[comptime] n_q: usize,
    #[comptime] dims: usize,
    max_code: u32,
    total_pairs: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < total_pairs as usize {
        let mut code = u32::cast_from(batch_codes[idx] + 0.5f32);
        if code > max_code {
            code = max_code;
        }
        let mut basis = 1u32;
        let out_base = idx * dims;
        for d in 0..dims {
            let level = levels[d];
            let digit = (code / basis) % level;
            let half = level / 2u32;
            let val = (f32::cast_from(digit) - f32::cast_from(half)) / f32::cast_from(half);
            out[out_base + d] = F::cast_from(val);
            basis = basis * level;
        }
        let _ = n_q;
    }
}

pub(crate) fn try_fsq_dequant(
    batch_codes: &BurnTensor<2>,
    fsq_levels: &[usize],
    out_dtype: FloatDType,
) -> Option<BurnTensor<2>> {
    if omni_kernel::device(&batch_codes.device()).is_none() || batch_codes.dtype() != DType::F32 {
        return None;
    }
    let [frames, n_q] = batch_codes.dims();
    let dims = fsq_levels.len();
    if frames == 0 || n_q == 0 || dims == 0 {
        return None;
    }
    let target_dtype = match out_dtype {
        FloatDType::F16 => DType::F16,
        FloatDType::F32 => DType::F32,
        _ => return None,
    };
    let codebook_size: usize = fsq_levels.iter().product();
    let max_code = codebook_size.saturating_sub(1) as u32;
    let levels_u32: Vec<u32> = fsq_levels.iter().map(|&l| l as u32).collect();
    let effective = n_q * dims;
    let total_pairs = (frames * n_q) as u32;
    let out = omni_kernel::dispatch_dtype(
        "lfm3_speech_fsq_dequant",
        [batch_codes.clone().into_dispatch()],
        Shape::new([frames, effective]),
        target_dtype,
        move |[batch_codes]| {
            let batch_codes = burn_cubecl::kernel::into_contiguous(batch_codes);
            let levels_t = u32_metadata(&batch_codes, &levels_u32);
            let out = omni_kernel::empty_tensor(
                &batch_codes,
                Shape::new([frames, effective]),
                target_dtype,
            );
            // SAFETY: shapes and dtypes validated above.
            unsafe {
                match target_dtype {
                    DType::F16 => fsq_dequant_kernel::launch_unchecked::<f16>(
                        &batch_codes.client,
                        CubeCount::Static((total_pairs as usize).div_ceil(64) as u32, 1, 1),
                        CubeDim::new_1d(64),
                        batch_codes.clone().into_tensor_arg(),
                        levels_t.into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        n_q,
                        dims,
                        max_code,
                        total_pairs,
                    ),
                    DType::F32 => fsq_dequant_kernel::launch_unchecked::<f32>(
                        &batch_codes.client,
                        CubeCount::Static((total_pairs as usize).div_ceil(64) as u32, 1, 1),
                        CubeDim::new_1d(64),
                        batch_codes.clone().into_tensor_arg(),
                        levels_t.into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        n_q,
                        dims,
                        max_code,
                        total_pairs,
                    ),
                    _ => unreachable!("validated F16/F32"),
                }
            }
            out
        },
    )?;
    Some(BurnTensor::<2>::from_dispatch(out))
}

#[cube(launch_unchecked)]
fn polar_to_rect_kernel(
    spec: &Tensor<f32>,
    rect: &mut Tensor<f32>,
    spec_err: &mut Tensor<f32>,
    #[comptime] bins: usize,
) {
    let tid = UNIT_POS as usize;
    let frame = CUBE_POS_X as usize;
    let block_dim = 128usize;
    let mut s_err = Shared::<[u32]>::new_slice(128usize);

    let mut local_err = 0u32;
    let base = frame * 2usize * bins;
    let mut k = tid;
    while k < bins {
        let log_mag = spec[base + k];
        let angle = spec[base + bins + k];
        let mag = f32::exp(log_mag);
        let re = mag * f32::cos(angle);
        let im = mag * f32::sin(angle);
        if (log_mag - log_mag) != 0.0f32
            || (angle - angle) != 0.0f32
            || (re - re) != 0.0f32
            || (im - im) != 0.0f32
        {
            local_err = 1u32;
        }
        rect[base + k] = re;
        rect[base + bins + k] = im;
        k += block_dim;
    }
    s_err[tid] = local_err;
    sync_cube();

    if tid == 0usize {
        let mut any_err = 0u32;
        for t in 0..128usize {
            if s_err[t] != 0u32 {
                any_err = 1u32;
            }
        }
        spec_err[frame] = f32::cast_from(any_err);
    }
}

pub(crate) fn try_polar_to_rect(spec: &BurnTensor<2>) -> Option<(BurnTensor<2>, BurnTensor<1>)> {
    if omni_kernel::device(&spec.device()).is_none() || spec.dtype() != DType::F32 {
        return None;
    }
    let [count, two_bins] = spec.dims();
    if count == 0 || two_bins == 0 || !two_bins.is_multiple_of(2) || count > 65_535 {
        return None;
    }
    let bins = two_bins / 2;
    let [rect, spec_err] = omni_kernel::dispatch2(
        "lfm3_speech_polar_to_rect",
        [spec.clone().into_dispatch()],
        [Shape::new([count, two_bins]), Shape::new([count])],
        [DType::F32, DType::F32],
        move |[spec]| {
            let spec = burn_cubecl::kernel::into_contiguous(spec);
            let rect = omni_kernel::empty_tensor(&spec, Shape::new([count, two_bins]), DType::F32);
            let spec_err = omni_kernel::empty_tensor(&spec, Shape::new([count]), DType::F32);
            // SAFETY: shapes validated above.
            unsafe {
                polar_to_rect_kernel::launch_unchecked(
                    &spec.client,
                    CubeCount::Static(count as u32, 1, 1),
                    CubeDim::new_1d(128),
                    spec.clone().into_tensor_arg(),
                    rect.clone().into_tensor_arg(),
                    spec_err.clone().into_tensor_arg(),
                    bins,
                );
            }
            [rect, spec_err]
        },
    )?;
    Some((
        BurnTensor::<2>::from_dispatch(rect),
        BurnTensor::<1>::from_dispatch(spec_err),
    ))
}

#[cube(launch_unchecked)]
fn ola_pack_kernel(
    windowed_frames: &Tensor<f32>,
    window_sq: &Tensor<f32>,
    ola_state: &Tensor<f32>,
    stream_flags: &Tensor<f32>,
    batch_codes: &Tensor<f32>,
    spec_err: &Tensor<f32>,
    packed: &mut Tensor<f32>,
    next_ola_state: &mut Tensor<f32>,
    #[comptime] k_frames: usize,
    #[comptime] num_codebooks: usize,
    #[comptime] win: usize,
    #[comptime] hop: usize,
    #[comptime] frame_stack: usize,
    #[comptime] emit_codes: u32,
    was_started: u32,
    force_finalize: u32,
    max_pcm_len: u32,
) {
    let idx = ABSOLUTE_POS;
    let tail = comptime!(win - hop);
    let trim = comptime!(tail / 2usize);
    let codes_len = comptime!(if emit_codes == 1u32 {
        k_frames * num_codebooks
    } else {
        0usize
    });
    let pcm_offset = comptime!(PACKED_HEADER_LEN + codes_len);

    let eos_latched = stream_flags[0usize];
    let mut valid_frames = u32::cast_from(stream_flags[1usize] + 0.5f32) as usize;
    if valid_frames > k_frames {
        valid_frames = k_frames;
    }
    let valid_stft = valid_frames * frame_stack;
    let mut should_finalize = 0u32;
    if force_finalize != 0u32 || eos_latched > 0.5f32 {
        should_finalize = 1u32;
    }

    let mut out_pcm_len = 0usize;
    let mut start_r = 0usize;
    let mut end_r = 0usize;
    if valid_stft == 0usize {
        if should_finalize != 0u32 && was_started != 0u32 {
            out_pcm_len = tail - trim;
            end_r = out_pcm_len;
        }
    } else {
        let raw_len = (valid_stft - 1usize) * hop + win;
        if was_started == 0u32 {
            start_r = trim;
        }
        if should_finalize != 0u32 {
            end_r = raw_len - trim;
        } else {
            end_r = raw_len - tail;
        }
        out_pcm_len = end_r - start_r;
    }

    // 1. Header [0..8]
    if idx == 0usize {
        let mut any_spec_err = 0.0f32;
        for f in 0..valid_stft {
            if spec_err[f] > 0.5f32 {
                any_spec_err = 1.0f32;
            }
        }
        packed[0usize] = eos_latched;
        packed[1usize] = f32::cast_from(valid_frames as u32);
        packed[2usize] = f32::cast_from(out_pcm_len as u32);
        packed[3usize] = stream_flags[2usize];
        packed[4usize] = any_spec_err;
        packed[5usize] = 0.0f32;
        packed[6usize] = 0.0f32;
        packed[7usize] = 0.0f32;
    }

    // 2. Optional codes section
    if comptime!(emit_codes == 1u32) {
        if idx < codes_len {
            packed[PACKED_HEADER_LEN + idx] = batch_codes[idx];
        }
    }

    // 3. Output PCM section [0..max_pcm_len]
    if idx < max_pcm_len as usize {
        let mut sample_out = 0.0f32;
        if idx < out_pcm_len {
            let r = start_r + idx;
            let mut audio = 0.0f32;
            let mut env = 0.0f32;
            if was_started != 0u32 && r < tail {
                audio = ola_state[r];
                env = ola_state[tail + r];
            }
            if valid_stft > 0usize {
                let mut f_min = 0usize;
                if r >= win {
                    f_min = (r - win) / hop + 1usize;
                }
                let mut f_max = r / hop;
                if f_max >= valid_stft {
                    f_max = valid_stft - 1usize;
                }
                let mut f = f_min;
                while f <= f_max {
                    let local = r - f * hop;
                    audio += windowed_frames[f * win + local];
                    env += window_sq[local];
                    f += 1usize;
                }
            }
            sample_out = audio / env;
        }
        packed[pcm_offset + idx] = sample_out;
    }

    // 4. Next OLA tail/envelope [0..tail]
    if idx < tail {
        if should_finalize != 0u32 {
            next_ola_state[idx] = 0.0f32;
            next_ola_state[tail + idx] = 0.0f32;
        } else if valid_stft == 0usize {
            next_ola_state[idx] = ola_state[idx];
            next_ola_state[tail + idx] = ola_state[tail + idx];
        } else {
            let r = end_r + idx;
            let mut audio = 0.0f32;
            let mut env = 0.0f32;
            if was_started != 0u32 && r < tail {
                audio = ola_state[r];
                env = ola_state[tail + r];
            }
            let mut f_min = 0usize;
            if r >= win {
                f_min = (r - win) / hop + 1usize;
            }
            let mut f_max = r / hop;
            if f_max >= valid_stft {
                f_max = valid_stft - 1usize;
            }
            let mut f = f_min;
            while f <= f_max {
                let local = r - f * hop;
                audio += windowed_frames[f * win + local];
                env += window_sq[local];
                f += 1usize;
            }
            next_ola_state[idx] = audio;
            next_ola_state[tail + idx] = env;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_ola_pack(
    windowed_frames: &BurnTensor<2>,
    window_sq: &BurnTensor<1>,
    ola_state: &BurnTensor<2>,
    stream_flags: &BurnTensor<1>,
    batch_codes: &BurnTensor<2>,
    spec_err: &BurnTensor<1>,
    k_frames: usize,
    num_codebooks: usize,
    win: usize,
    hop: usize,
    frame_stack: usize,
    emit_codes: bool,
    was_started: bool,
    force_finalize: bool,
) -> Option<(BurnTensor<1>, BurnTensor<2>)> {
    if omni_kernel::device(&ola_state.device()).is_none()
        || windowed_frames.dtype() != DType::F32
        || window_sq.dtype() != DType::F32
        || ola_state.dtype() != DType::F32
        || stream_flags.dtype() != DType::F32
        || batch_codes.dtype() != DType::F32
        || spec_err.dtype() != DType::F32
    {
        return None;
    }
    let tail = win.checked_sub(hop)?;
    if tail == 0 || !tail.is_multiple_of(2) || ola_state.dims() != [2, tail] {
        return None;
    }
    let trim = tail / 2;
    let max_pcm_len = if k_frames > 0 {
        k_frames * frame_stack * hop + tail
    } else if force_finalize && was_started {
        tail - trim
    } else {
        0
    };
    let codes_len = if emit_codes {
        k_frames * num_codebooks
    } else {
        0
    };
    let packed_len = PACKED_HEADER_LEN + codes_len + max_pcm_len;
    let work_items = packed_len.max(tail).max(1);
    let emit_u32 = u32::from(emit_codes);
    let started_u32 = u32::from(was_started);
    let finalize_u32 = u32::from(force_finalize);
    let [packed, next_ola_state] = omni_kernel::dispatch2(
        "lfm3_speech_ola_pack",
        [
            windowed_frames.clone().into_dispatch(),
            window_sq.clone().into_dispatch(),
            ola_state.clone().into_dispatch(),
            stream_flags.clone().into_dispatch(),
            batch_codes.clone().into_dispatch(),
            spec_err.clone().into_dispatch(),
        ],
        [Shape::new([packed_len]), Shape::new([2, tail])],
        [DType::F32, DType::F32],
        move |[
            windowed_frames,
            window_sq,
            ola_state,
            stream_flags,
            batch_codes,
            spec_err,
        ]| {
            let windowed_frames = burn_cubecl::kernel::into_contiguous(windowed_frames);
            let window_sq = burn_cubecl::kernel::into_contiguous(window_sq);
            let ola_state = burn_cubecl::kernel::into_contiguous(ola_state);
            let stream_flags = burn_cubecl::kernel::into_contiguous(stream_flags);
            let batch_codes = burn_cubecl::kernel::into_contiguous(batch_codes);
            let spec_err = burn_cubecl::kernel::into_contiguous(spec_err);
            let packed =
                omni_kernel::empty_tensor(&ola_state, Shape::new([packed_len]), DType::F32);
            let next_ola_state =
                omni_kernel::empty_tensor(&ola_state, Shape::new([2, tail]), DType::F32);
            // SAFETY: shapes, F32 dtypes, and bounds validated above.
            unsafe {
                ola_pack_kernel::launch_unchecked(
                    &ola_state.client,
                    CubeCount::Static(work_items.div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    windowed_frames.into_tensor_arg(),
                    window_sq.into_tensor_arg(),
                    ola_state.clone().into_tensor_arg(),
                    stream_flags.into_tensor_arg(),
                    batch_codes.into_tensor_arg(),
                    spec_err.into_tensor_arg(),
                    packed.clone().into_tensor_arg(),
                    next_ola_state.clone().into_tensor_arg(),
                    k_frames,
                    num_codebooks,
                    win,
                    hop,
                    frame_stack,
                    emit_u32,
                    started_u32,
                    finalize_u32,
                    max_pcm_len as u32,
                );
            }
            [packed, next_ola_state]
        },
    )?;
    Some((
        BurnTensor::<1>::from_dispatch(packed),
        BurnTensor::<2>::from_dispatch(next_ola_state),
    ))
}

// ---------------------------------------------------------------------------
// 5. Deferred-mode compact header+codes packer (skipping LiquidCodec)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn pack_deferred_header_kernel(
    stream_flags: &Tensor<f32>,
    batch_codes: &Tensor<f32>,
    packed: &mut Tensor<f32>,
    #[comptime] k_frames: usize,
    #[comptime] num_codebooks: usize,
    #[comptime] emit_codes: u32,
) {
    let idx = ABSOLUTE_POS;
    let codes_len = comptime!(if emit_codes == 1u32 {
        k_frames * num_codebooks
    } else {
        0usize
    });
    if idx == 0usize {
        let mut valid_frames = u32::cast_from(stream_flags[1usize] + 0.5f32) as usize;
        if valid_frames > k_frames {
            valid_frames = k_frames;
        }
        packed[0usize] = stream_flags[0usize];
        packed[1usize] = f32::cast_from(valid_frames as u32);
        packed[2usize] = 0.0f32;
        packed[3usize] = stream_flags[2usize];
        packed[4usize] = 0.0f32;
        packed[5usize] = 0.0f32;
        packed[6usize] = 0.0f32;
        packed[7usize] = 0.0f32;
    }
    if comptime!(emit_codes == 1u32) {
        if idx < codes_len {
            packed[PACKED_HEADER_LEN + idx] = batch_codes[idx];
        }
    }
}

pub(crate) fn try_pack_deferred_header(
    stream_flags: &BurnTensor<1>,
    batch_codes: &BurnTensor<2>,
    k_frames: usize,
    num_codebooks: usize,
    emit_codes: bool,
) -> Option<BurnTensor<1>> {
    if omni_kernel::device(&stream_flags.device()).is_none()
        || stream_flags.dtype() != DType::F32
        || batch_codes.dtype() != DType::F32
    {
        return None;
    }
    let codes_len = if emit_codes {
        k_frames * num_codebooks
    } else {
        0
    };
    let packed_len = PACKED_HEADER_LEN + codes_len;
    let emit_u32 = u32::from(emit_codes);
    let out = omni_kernel::dispatch_dtype(
        "lfm3_speech_pack_deferred_header",
        [
            stream_flags.clone().into_dispatch(),
            batch_codes.clone().into_dispatch(),
        ],
        Shape::new([packed_len]),
        DType::F32,
        move |[stream_flags, batch_codes]| {
            let stream_flags = burn_cubecl::kernel::into_contiguous(stream_flags);
            let batch_codes = burn_cubecl::kernel::into_contiguous(batch_codes);
            let packed =
                omni_kernel::empty_tensor(&stream_flags, Shape::new([packed_len]), DType::F32);
            // SAFETY: shapes validated above.
            unsafe {
                pack_deferred_header_kernel::launch_unchecked(
                    &stream_flags.client,
                    CubeCount::Static(packed_len.div_ceil(64) as u32, 1, 1),
                    CubeDim::new_1d(64),
                    stream_flags.clone().into_tensor_arg(),
                    batch_codes.into_tensor_arg(),
                    packed.clone().into_tensor_arg(),
                    k_frames,
                    num_codebooks,
                    emit_u32,
                );
            }
            packed
        },
    )?;
    Some(BurnTensor::<1>::from_dispatch(out))
}
