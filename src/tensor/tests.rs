use super::*;
use crate::{Error, weights::Weights};
use safetensors::{Dtype, tensor::TensorView};

fn cpu_device() -> Device {
    Device::flex()
}
fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), &cpu_device())
}
fn values<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().try_to_vec::<f32>().unwrap()
}
fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= tolerance,
            "index={index}: {a} != {e}"
        );
    }
}
fn weights(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Weights {
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, values)| values.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let views: Vec<_> = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, shape, _), bytes)| {
            (
                *name,
                TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    Weights::from_bytes(vec![safetensors::serialize(views, None).unwrap()]).unwrap()
}

#[test]
fn gelu_variants_match_independent_references() {
    let input: Vec<f32> = (0..513).map(|i| (i as f32 - 256.0) / 32.0).collect();
    let x = tensor(input.clone(), [513]);
    let reference = values(burn::tensor::activation::gelu(x.clone()));
    close(
        &values(gelu(x.clone(), GeluApproximation::Erf, FloatDType::F32)),
        &reference,
        2e-6,
    );
    let reference: Vec<_> = input
        .iter()
        .map(|&x| {
            let x = x as f64;
            (0.5 * x
                * (1.0 + ((x + 0.044715 * x.powi(3)) * (2.0 / std::f64::consts::PI).sqrt()).tanh()))
                as f32
        })
        .collect();
    close(
        &values(gelu(x, GeluApproximation::Tanh, FloatDType::F32)),
        &reference,
        2e-6,
    );
}

#[test]
fn linear_loading_preserves_checkpoint_orientation_and_optional_bias() {
    let w = weights(&[
        ("proj.weight", vec![2, 3], vec![1., 2., 3., 4., 5., 6.]),
        ("proj.bias", vec![2], vec![0.5, -0.25]),
    ]);
    for bias in [false, true] {
        let linear = Linear::load(&w, "proj", 3, 2, bias, Precision::F32, &cpu_device()).unwrap();
        let expected = if bias {
            vec![14.5, 31.75, 5.5, 10.75]
        } else {
            vec![14., 32., 5., 11.]
        };
        close(
            &values(linear.forward(tensor(vec![1., 2., 3., 1., -1., 2.], [1, 2, 3]))),
            &expected,
            1e-6,
        );
    }
}

#[test]
fn normalization_policies_and_scaled_gemma_preserve_affine_results() {
    let w = weights(&[
        ("norm.weight", vec![3], vec![0.5, 1., 1.5]),
        ("norm.bias", vec![3], vec![0.1, -0.2, 0.3]),
    ]);
    let input = [1., 2., 4., -3., 1., 2.];
    for kind in [NormKind::Rms, NormKind::Gemma, NormKind::Layer] {
        let mut expected = Vec::new();
        for row in input.chunks(3) {
            let mean: f64 = if kind == NormKind::Layer {
                row.iter().sum::<f64>() / 3.0
            } else {
                0.0
            };
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.0;
            for (i, &x) in row.iter().enumerate() {
                let scale = [0.5, 1., 1.5][i] + if kind == NormKind::Gemma { 1.0 } else { 0.0 };
                let bias = if kind == NormKind::Layer {
                    [0.1, -0.2, 0.3][i]
                } else {
                    0.0
                };
                expected.push(((x - mean) / (variance + 1e-5).sqrt() * scale + bias) as f32);
            }
        }
        for reduction in [NormReduction::Divide, NormReduction::MultiplyReciprocal] {
            let norm = Norm::load(&w, "norm", 3, 1e-5, kind, reduction, &cpu_device()).unwrap();
            let x = tensor(input.iter().map(|&x| x as f32).collect(), [2, 3]);
            close(
                &values(norm.forward(x.clone(), FloatDType::F32)),
                &expected,
                5e-7,
            );
            if kind == NormKind::Gemma {
                let scaled =
                    norm.forward_scaled(x * (1.0 / 16.0), FloatDType::F32, 1.0 / 16.0, 0.25);
                close(
                    &values(scaled),
                    &expected.iter().map(|e| e * 0.25).collect::<Vec<_>>(),
                    2e-7,
                );
            }
        }
    }
}

#[test]
fn batched_gqa_offset_causal_and_windows_match_scalar_softmax() {
    let (batch, heads, kv_heads, k_len, width) = (2, 4, 2, 5, 2);
    let ks: Vec<f32> = (0..batch * kv_heads * k_len * width)
        .map(|i| (i as f32 * 0.19).cos())
        .collect();
    let vs: Vec<_> = ks.iter().map(|x| x * 0.7).collect();
    for (q_len, causal, offset, window) in [
        (3, false, 0, None),
        (3, true, 2, None),
        (1, true, 1, None),
        (3, true, 2, Some(2)),
        (3, false, 1, Some(3)),
    ] {
        let qs: Vec<f32> = (0..batch * heads * q_len * width)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let mut expected = Vec::new();
        for b in 0..batch {
            for head in 0..heads {
                for row in 0..q_len {
                    let pos = row + offset;
                    let visible: Vec<_> = (0..k_len)
                        .filter(|&col| {
                            if causal {
                                col <= pos && window.is_none_or(|w| pos - col < w)
                            } else {
                                window.is_none_or(|w: usize| {
                                    col + w.div_ceil(2) > pos && col <= pos + w / 2
                                })
                            }
                        })
                        .collect();
                    let scores: Vec<_> = visible
                        .iter()
                        .map(|&col| {
                            let dot: f64 = (0..width)
                                .map(|d| {
                                    qs[((b * heads + head) * q_len + row) * width + d] as f64
                                        * ks[((b * kv_heads + head / (heads / kv_heads)) * k_len
                                            + col)
                                            * width
                                            + d] as f64
                                })
                                .sum();
                            (dot / (width as f64).sqrt()).exp()
                        })
                        .collect();
                    let total: f64 = scores.iter().sum();
                    for d in 0..width {
                        expected.push(
                            visible
                                .iter()
                                .zip(&scores)
                                .map(|(&col, &s)| {
                                    s / total
                                        * vs[((b * kv_heads + head / (heads / kv_heads)) * k_len
                                            + col)
                                            * width
                                            + d] as f64
                                })
                                .sum::<f64>() as f32,
                        );
                    }
                }
            }
        }
        for kernel in [AttentionKernel::Automatic, AttentionKernel::ImageAligned] {
            let actual = attention(
                tensor(qs.clone(), [batch, heads, q_len, width]),
                tensor(ks.clone(), [batch, kv_heads, k_len, width]),
                tensor(vs.clone(), [batch, kv_heads, k_len, width]),
                AttentionOptions {
                    causal,
                    offset,
                    window,
                    kernel,
                },
            );
            close(&values(actual), &expected, 2e-6);
        }
    }
}

#[test]
fn rotary_layouts_share_math_without_reordering_positions() {
    let frequencies = [1.0, 0.01];
    let (cos, sin) = rope_tables(&frequencies, 2, 2, FloatDType::F32, &cpu_device());
    let input = vec![1., 2., 3., 4., 5., 6., 7., 8.];
    let expected: Vec<_> = input
        .chunks(4)
        .enumerate()
        .flat_map(|(pos, row)| {
            (0..4).map(move |i| {
                let angle = (pos + 2) as f64 * frequencies[i % 2];
                (row[i] as f64 * angle.cos()
                    + if i < 2 {
                        -(row[i + 2] as f64)
                    } else {
                        row[i - 2] as f64
                    } * angle.sin()) as f32
            })
        })
        .collect();
    close(
        &values(rope(
            tensor(input.clone(), [1, 1, 2, 4]),
            &cos,
            &sin,
            RotaryLayout::SplitHalf,
        )),
        &expected,
        1e-6,
    );
    let angles = [2.0_f64, 2., 0.02, 0.02, 3., 3., 0.03, 0.03];
    let cos = tensor(
        angles.iter().map(|x| x.cos() as f32).collect(),
        [1, 1, 2, 4],
    );
    let sin = tensor(
        angles.iter().map(|x| x.sin() as f32).collect(),
        [1, 1, 2, 4],
    );
    let expected: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let rotated = if i % 2 == 0 {
                -input[i + 1]
            } else {
                input[i - 1]
            };
            (x as f64 * angles[i].cos() + rotated as f64 * angles[i].sin()) as f32
        })
        .collect();
    close(
        &values(rope(
            tensor(input, [1, 1, 2, 4]),
            &cos,
            &sin,
            RotaryLayout::Interleaved,
        )),
        &expected,
        1e-6,
    );
}

#[test]
fn embedding_crosses_shards_preserves_order_and_shares_output_projection() {
    let size = Embedding::SHARD_ROWS + 3;
    let data: Vec<f32> = (0..size).flat_map(|i| [i as f32, 1.0]).collect();
    let w = weights(&[("tokens", vec![size, 2], data)]);
    let embedding = Embedding::load(&w, "tokens", size, 2, Precision::F32, &cpu_device()).unwrap();
    let ids = [8192, 8194, 1, 8191, 8193, 0];
    let expected: Vec<_> = ids.iter().flat_map(|&id| [id as f32, 1.0]).collect();
    close(&values(embedding.embed(&ids).unwrap()), &expected, 0.0);
    assert_eq!(embedding.forward(&ids).unwrap().dims(), [1, ids.len(), 2]);
    let logits = values(embedding.logits(tensor(vec![2., -1.], [1, 2])));
    close(
        &logits,
        &(0..size).map(|i| 2.0 * i as f32 - 1.0).collect::<Vec<_>>(),
        0.0,
    );
    let batched = values(embedding.logits(tensor(vec![2., -1., -3., 2.], [2, 2])));
    let expected: Vec<_> = (0..size)
        .map(|i| 2.0 * i as f32 - 1.0)
        .chain((0..size).map(|i| -3.0 * i as f32 + 2.0))
        .collect();
    close(&batched, &expected, 0.0);
    assert!(embedding.embed(&[]).is_err());
    assert!(embedding.embed(&[size as u32]).is_err());
    let mut uploads = 0;
    let result = Embedding::load_with(&w, "tokens", size, 2, Precision::F32, &cpu_device(), || {
        uploads += 1;
        if uploads == 2 {
            Err(Error::Interrupted)
        } else {
            Ok(())
        }
    });
    assert!(matches!(result, Err(Error::Interrupted)));
    assert_eq!(uploads, 2);
}

#[test]
fn kv_cache_truncates_reuses_suffix_and_preserves_static_prefix() {
    let mut cache = KvCache::default();
    let initial = tensor(vec![1., 2., 3., 4., 5., 6.], [2, 1, 3, 1]);
    cache.append(initial.clone(), initial.clone() * 10.0, 0);
    let next = tensor(vec![7., 8.], [2, 1, 1, 1]);
    let (k, v) = cache.append(next.clone(), next * 10.0, 1);
    close(&values(k), &[1., 7., 4., 8.], 0.0);
    close(&values(v), &[10., 70., 40., 80.], 0.0);
    assert_eq!(cache.len(), 2);
    cache.retain_last(1);
    let next = tensor(vec![9., 10.], [2, 1, 1, 1]);
    let (k, v) = cache.append(next.clone(), next * 10.0, 1);
    close(&values(k.clone()), &[7., 9., 8., 10.], 0.0);
    let prefix = KvCache::copy_prefix(&k, &v, 1);
    let next = tensor(vec![11., 12.], [2, 1, 1, 1]);
    let (k, _) = prefix.concat(next.clone(), next * 10.0, prefix.len());
    close(&values(k), &[7., 11., 8., 12.], 0.0);
    assert_eq!(prefix.len(), 1);
    cache.clear();
    assert!(cache.is_empty());
}

#[test]
fn fp16_ranges_name_the_existing_model_headroom() {
    let x = tensor(vec![-70000., 65000., 70000.], [3]);
    close(
        &values(clamp_f16(x.clone(), Fp16Range::AsrHeadroom)),
        &[-64504., 64504., 64504.],
        0.0,
    );
    close(
        &values(clamp_f16(x, Fp16Range::Finite)),
        &[-65504., 65000., 65504.],
        0.0,
    );
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) fn metal_device() -> Device {
    crate::metal_device()
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_fused_linear_gelu_matches_cpu() {
    fn linear(device: &Device) -> Tensor<2> {
        let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.13).sin()).collect();
        let w: Vec<f32> = (0..64 * 32)
            .map(|i| (i as f32 * 0.07).cos() * 0.1)
            .collect();
        let b: Vec<f32> = (0..64).map(|i| i as f32 / 640.0).collect();
        module::linear(
            Tensor::from_data(TensorData::new(x, [1, 32]), device),
            Tensor::<2>::from_data(TensorData::new(w, [64, 32]), device).transpose(),
            Some(Tensor::from_data(TensorData::new(b, [64]), device)),
        )
    }
    let expected = values(burn::tensor::activation::gelu(linear(&cpu_device())));
    let device = metal_device();
    // Keep the linear result lazy: fusion is the regression case.
    let actual = gelu(linear(&device), GeluApproximation::Erf, FloatDType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    close(&actual, &expected, 2e-6);
}

#[test]
fn kv_cache_snapshot_restores_a_checkpoint_copy() {
    let mut cache = KvCache::default();
    assert!(cache.snapshot().is_none());
    let k = tensor(vec![1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]);
    let v = tensor(vec![5.0, 6.0, 7.0, 8.0], [1, 1, 2, 2]);
    cache.append(k.clone(), v.clone(), 0);

    let (snapshot_k, snapshot_v) = cache.snapshot().unwrap();
    assert_eq!(snapshot_k.dims(), [1, 1, 2, 2]);
    assert_eq!(values(snapshot_k.clone()), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(values(snapshot_v.clone()), vec![5.0, 6.0, 7.0, 8.0]);

    let restored = KvCache::from_tensors(snapshot_k.clone(), snapshot_v.clone());
    assert_eq!(restored.len(), cache.len());
    let next_k = tensor(vec![9.0, 10.0], [1, 1, 1, 2]);
    let next_v = tensor(vec![11.0, 12.0], [1, 1, 1, 2]);
    let (joined_k, joined_v) = restored.concat(next_k, next_v, 2);
    assert_eq!(values(joined_k), vec![1.0, 2.0, 3.0, 4.0, 9.0, 10.0]);
    assert_eq!(values(joined_v), vec![5.0, 6.0, 7.0, 8.0, 11.0, 12.0]);
    assert_eq!(cache.len(), 2, "the snapshot must not alias new appends");
}

#[test]
fn metal_f16_safe_attention_plan_avoids_shmem_overflow() {
    // Exact F16 byte footprints for Metal 8x8 CMMA BlackboxAcceleratedRoutine.
    assert_eq!(metal_f16_flash_attention_smem_bytes(2, 128), 13_568);
    assert_eq!(metal_f16_flash_attention_smem_bytes(4, 128), 23_040);
    assert_eq!(metal_f16_flash_attention_smem_bytes(8, 128), 41_984);
    assert_eq!(metal_f16_flash_attention_smem_bytes(8, 64), 23_552);
    assert_eq!(metal_f16_flash_attention_smem_bytes(8, 96), 32_768);
    assert_eq!(metal_f16_flash_attention_smem_bytes(4, 256), 43_520);
    assert_eq!(metal_f16_flash_attention_smem_bytes(2, 256), 25_856);
    assert_eq!(metal_f16_flash_attention_smem_bytes(2, 336), 33_536);

    // Non-F16 dtypes and non-multiple-of-8 widths never compile BlackboxAcceleratedRoutine.
    for dtype in [DType::F32, DType::BF16] {
        for width in [64, 128, 256, 512] {
            for q_len in [16, 32, 64, 128, 256] {
                assert_eq!(
                    metal_f16_safe_attention_plan(q_len, width, dtype),
                    MetalF16AttentionPlan::Direct
                );
            }
        }
    }
    for width in [124, 126, 130, 252, 508] {
        for q_len in [16, 32, 64, 128] {
            assert_eq!(
                metal_f16_safe_attention_plan(q_len, width, DType::F16),
                MetalF16AttentionPlan::Direct
            );
        }
    }

    // head_dim = 64 and 96 fit all plane counts (2, 4, 8) within 32 KiB in F16.
    for width in [64, 96] {
        for q_len in [1, 16, 32, 64, 104, 128, 256] {
            assert_eq!(
                metal_f16_safe_attention_plan(q_len, width, DType::F16),
                MetalF16AttentionPlan::Direct
            );
        }
    }

    // head_dim = 128 overflows at num_planes = 8 (stage_q = 64) in F16.
    for q_len in [0, 1, 16, 32, 63, 65, 96, 127, 129, 191, 255] {
        assert_eq!(
            metal_f16_safe_attention_plan(q_len, 128, DType::F16),
            MetalF16AttentionPlan::Direct
        );
    }
    for q_len in [64, 128, 192, 256, 512] {
        let MetalF16AttentionPlan::SplitQuery { head_len } =
            metal_f16_safe_attention_plan(q_len, 128, DType::F16)
        else {
            panic!("expected SplitQuery for q_len={q_len}, width=128");
        };
        let tail_len = q_len - head_len;
        assert!(head_len > 0 && tail_len > 0);
        assert!(!head_len.is_multiple_of(64) && !tail_len.is_multiple_of(64));
        assert!(head_len.is_multiple_of(32) && tail_len.is_multiple_of(32));
    }

    // head_dim = 256 overflows at num_planes = 4 (stage_q = 32); splits to multiples of 16.
    for q_len in [32, 64, 128, 256] {
        let MetalF16AttentionPlan::SplitQuery { head_len } =
            metal_f16_safe_attention_plan(q_len, 256, DType::F16)
        else {
            panic!("expected SplitQuery for q_len={q_len}, width=256");
        };
        let tail_len = q_len - head_len;
        assert!(!head_len.is_multiple_of(32) && !tail_len.is_multiple_of(32));
        assert!(head_len.is_multiple_of(16) && tail_len.is_multiple_of(16));
    }
    assert_eq!(
        metal_f16_safe_attention_plan(16, 256, DType::F16),
        MetalF16AttentionPlan::Direct
    );

    // head_dim = 512 overflows even num_planes = 2 (stage_q = 16); uses fallback directly.
    for q_len in [16, 32, 64, 128] {
        assert_eq!(
            metal_f16_safe_attention_plan(q_len, 512, DType::F16),
            MetalF16AttentionPlan::Fallback
        );
    }
    assert_eq!(
        metal_f16_safe_attention_plan(15, 512, DType::F16),
        MetalF16AttentionPlan::Direct
    );
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_f16_attention_guard_prevents_shmem_overflow_across_production_wiring_and_branches() {
    let cpu = cpu_device();
    let metal = metal_device();

    // Assemble non-contiguous `[b, heads, seq, width]` views via `.swap_dims(1, 2)`,
    // matching how `Encoder` and `Decoder` reshape projections before attention.
    let build_qkv = |device: &Device,
                     dtype: FloatDType,
                     batch: usize,
                     heads: usize,
                     kv_heads: usize,
                     q_len: usize,
                     k_len: usize,
                     width: usize,
                     transposed: bool| {
        let q_data: Vec<f32> = (0..batch * q_len * heads * width)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.015)
            .collect();
        let k_data: Vec<f32> = (0..batch * k_len * kv_heads * width)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.015)
            .collect();
        let v_data: Vec<f32> = (0..batch * k_len * kv_heads * width)
            .map(|i| ((i % 83) as f32 - 41.0) * 0.015)
            .collect();
        let make = |data: Vec<f32>, h: usize, s: usize| {
            let t = if transposed {
                Tensor::<4>::from_data(TensorData::new(data, [batch, s, h, width]), device)
                    .swap_dims(1, 2)
            } else {
                Tensor::<4>::from_data(TensorData::new(data, [batch, h, s, width]), device)
            };
            t.cast(dtype)
        };
        (
            make(q_data, heads, q_len),
            make(k_data, kv_heads, k_len),
            make(v_data, kv_heads, k_len),
        )
    };

    let check_case = |batch: usize,
                      heads: usize,
                      kv_heads: usize,
                      q_len: usize,
                      k_len: usize,
                      width: usize,
                      transposed: bool,
                      opts: AttentionOptions,
                      dtype: FloatDType,
                      tol: f32| {
        let (qc, kc, vc) = build_qkv(
            &cpu,
            FloatDType::F32,
            batch,
            heads,
            kv_heads,
            q_len,
            k_len,
            width,
            transposed,
        );
        let expected = values(attention(qc, kc, vc, opts));
        let (qm, km, vm) = build_qkv(
            &metal, dtype, batch, heads, kv_heads, q_len, k_len, width, transposed,
        );
        let actual = attention(qm, km, vm, opts)
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        close(&actual, &expected, tol);
    };

    // 1. Deterministic clean-cache regression trigger for `BlackboxAcceleratedRoutine` 8-plane
    //    41,984 B > 32,768 B overflow:
    //    Prime anchored bucket `(B=16, seq_q=256, seq_kv=256, head_dim=128, mask=true)` with
    //    `q_len=160` (`160 % 32 == 0`, `160 % 64 != 0`). Because `seq_q (256) > head_dim (128)`,
    //    `burn-cubecl` skips `fallback` (`PRIORITY_MIN`), so `8_planes` is the only candidate that
    //    degrades via `InvalidConfig` to fast `attention_fallback` and wins autotune on a fresh
    //    cache. Immediately launching `q_len=192` and `q_len=256` in the same bucket would abort
    //    with `41984 > 32768` bytes if the Metal F16 guard were removed.
    let prime_and_trigger_opts = AttentionOptions {
        causal: true,
        offset: 9,
        ..Default::default()
    };
    check_case(
        1,
        16,
        8,
        160,
        169,
        128,
        true,
        prime_and_trigger_opts,
        FloatDType::F16,
        2e-2,
    );
    for (q_len, k_len) in [(192, 201), (256, 265)] {
        check_case(
            1,
            16,
            8,
            q_len,
            k_len,
            128,
            true,
            prime_and_trigger_opts,
            FloatDType::F16,
            2e-2,
        );
    }
    // Also prime bucket `(B=16, seq_q=128, seq_kv=256, head_dim=128, mask=true)` at `q_len=96`
    // before exercising the exact `p2_zh_05` streaming shape (`q_len=128, k_len=137`), plus
    // `q_len=64` and unmasked bidirectional `q_len=128` (and confirm F32 direct path stays exact).
    check_case(
        1,
        16,
        8,
        96,
        137,
        128,
        true,
        prime_and_trigger_opts,
        FloatDType::F16,
        2e-2,
    );
    for (q_len, k_len, offset, causal) in
        [(64, 73, 9, true), (128, 137, 9, true), (128, 128, 0, false)]
    {
        let opts = AttentionOptions {
            causal,
            offset,
            ..Default::default()
        };
        check_case(
            1,
            16,
            8,
            q_len,
            k_len,
            128,
            true,
            opts,
            FloatDType::F16,
            2e-2,
        );
        check_case(
            1,
            16,
            8,
            q_len,
            k_len,
            128,
            true,
            opts,
            FloatDType::F32,
            2e-4,
        );
    }

    // 2. Batched (`batch = 2`) transposed non-contiguous `SplitQuery` + sliding windows
    //    (both causal and bidirectional) on Metal F16.
    for (causal, offset, window) in [(true, 9, Some(32)), (false, 4, Some(32))] {
        check_case(
            2,
            4,
            2,
            64,
            73,
            128,
            true,
            AttentionOptions {
                causal,
                offset,
                window,
                ..Default::default()
            },
            FloatDType::F16,
            2e-2,
        );
    }

    // 3. `MetalF16AttentionPlan::Fallback` branch (`width = 512 >= 336`, where even `2_planes`
    //    would exceed 32 KiB) on Metal F16.
    check_case(
        2,
        2,
        1,
        32,
        36,
        512,
        true,
        AttentionOptions {
            causal: true,
            offset: 4,
            ..Default::default()
        },
        FloatDType::F16,
        2e-2,
    );
}
