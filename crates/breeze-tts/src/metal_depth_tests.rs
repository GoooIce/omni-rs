use super::*;
use burn::tensor::{Device, FloatDType, TensorData};

fn metal_device() -> Device {
    #[cfg(feature = "metal")]
    {
        Device::metal(Default::default())
    }
    #[cfg(not(feature = "metal"))]
    {
        Device::wgpu(Default::default())
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal; run separately from performance measurements"]
fn f64_dot_for_strided_inputs_partial_groups_and_weight_fallback() {
    let device = metal_device();
    for (rows, k, n) in [
        (4, 32, 7),
        (4, 96, 65),
        (8, 1024, 256),
        (64, 96, 65),
        (4, 8192, 1024),
    ] {
        for (strided, normalize, output_major) in [
            (false, true, true),
            (true, true, true),
            (true, false, true),
            (false, false, false),
        ] {
            let values: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 17 % 97) as f32 - 48.0) / 139.13)
                .collect();
            let x = if strided {
                BurnTensor::<3>::from_data(TensorData::new(values, [k, rows / 2, 2]), &device)
                    .cast(FloatDType::F16)
                    .permute([1, 2, 0])
            } else {
                BurnTensor::<3>::from_data(TensorData::new(values, [rows / 2, 2, k]), &device)
                    .cast(FloatDType::F16)
            };
            // Include the reduction/cast boundary missing from a plain GEMV
            // probe, and read the result before materializing either input.
            let x = if normalize {
                let x = x.cast(FloatDType::F32);
                (x.clone() * (x.square().mean_dim(2) + 1e-6).sqrt().recip()).cast(FloatDType::F16)
            } else {
                // Exercise a strided view at the custom operation itself,
                // independently of the reduction/fusion-boundary case.
                x
            };
            let weight: Vec<f32> = (0..k * n)
                .map(|i| ((i * 13 % 89) as f32 - 44.0) / 251.31)
                .collect();
            let w = if output_major {
                BurnTensor::<2>::from_data(TensorData::new(weight, [n, k]), &device)
                    .cast(FloatDType::F16)
                    .transpose()
            } else {
                // Contiguous [K,N] deliberately takes the stock fallback.
                BurnTensor::<2>::from_data(TensorData::new(weight, [k, n]), &device)
                    .cast(FloatDType::F16)
            };
            let actual = try_linear(&x, &w)
                .unwrap()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            let xv = x.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            let wv = w.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            for m in 0..rows {
                for j in 0..n {
                    let expected: f64 = (0..k)
                        .map(|i| xv[m * k + i] as f64 * wv[i * n + j] as f64)
                        .sum();
                    assert!(
                        (actual[m * n + j] as f64 - expected).abs()
                            < 0.002 + expected.abs() * 0.001,
                        "shape={k}/{n}, row={m}, col={j}, strided={strided}, normalize={normalize}, output_major={output_major}, expected={expected}, actual={}",
                        actual[m * n + j]
                    );
                }
            }
        }
    }
}

#[test]
fn cpu_backend_keeps_its_original_path() {
    let device = Device::flex();
    let x = BurnTensor::<2>::zeros([1, 32], &device);
    let w = BurnTensor::<2>::zeros([32, 7], &device);
    assert!(try_linear(&x, &w).is_none());
}

#[test]
#[ignore = "requires Apple Silicon Metal; run separately from performance measurements"]
fn rms_preserves_half_rounding_boundaries_and_rejects_fp32_residuals() {
    use burn::backend::ops::FloatTensorOps;
    let device = metal_device();
    let raw_device = burn_cubecl::CubeDevice::Wgpu(omni_kernel::device(&device).unwrap().clone());
    for (rows, k) in [(1, 32), (2, 96), (4, 1024), (8, 1024), (64, 96)] {
        let values: Vec<f16> = (0..rows * k)
            .map(|i| f16::from_f32(((i * 17 % 97) as f32 - 48.0) / 13.13))
            .collect();
        let weights: Vec<f32> = (0..k).map(|i| 0.6 + (i * 13 % 89) as f32 / 73.71).collect();
        let x = BurnTensor::<3>::from_data(TensorData::new(values.clone(), [rows, 1, k]), &device)
            .cast(FloatDType::F16);
        let w = BurnTensor::<1>::from_data(TensorData::new(weights.clone(), [k]), &device);
        assert!(try_rms(&x.clone().cast(FloatDType::F32), &w, 1e-6).is_none());
        let actual = try_rms(&x, &w, 1e-6)
            .unwrap()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        let raw_x = Raw::float_cast(
            Raw::float_from_data(TensorData::new(values.clone(), [rows, 1, k]), &raw_device),
            FloatDType::F16,
        );
        let raw_w = Raw::float_from_data(TensorData::new(weights.clone(), [k]), &raw_device);
        let fallback = raw_rms_fallback(raw_x, raw_w, 1e-6);
        let fallback = pollster::block_on(Raw::float_into_data(fallback))
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        for row in 0..rows {
            let mean: f64 = values[row * k..(row + 1) * k]
                .iter()
                .map(|v| (v.to_f32() as f64).powi(2))
                .sum::<f64>()
                / k as f64;
            let inv = 1.0 / (mean + 1e-6f32 as f64).sqrt();
            for i in 0..k {
                let normalized = f16::from_f32((values[row * k + i].to_f32() as f64 * inv) as f32);
                let weight = f16::from_f32(weights[i]);
                let expected = f16::from_f32(normalized.to_f32() * weight.to_f32()).to_f32();
                let value = actual[row * k + i];
                assert!(
                    (value - expected).abs() < 0.002 + expected.abs() * 0.001,
                    "rows={rows}, k={k}, row={row}, col={i}: {value} vs {expected}"
                );
                let value = fallback[row * k + i];
                assert!(
                    (value - expected).abs() < 0.002 + expected.abs() * 0.001,
                    "fallback rows={rows}, k={k}, row={row}, col={i}: {value} vs {expected}"
                );
            }
        }
    }
}
