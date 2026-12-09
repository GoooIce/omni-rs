//! One adapter for lazy custom GPU kernels, used by the TTS, ASR, and image models.
//!
//! Kernel owners validate their shapes and implement a raw kernel. This module
//! owns backend checks, device access, Fusion registration and the ANE handoff.
//! No tensor is copied to CPU or synchronously read to cross this seam.
#[cfg(feature = "wgpu")]
use burn::tensor::{DType, Device, DispatchTensor, ExecutionError, Shape};
#[cfg(feature = "wgpu")]
use burn_cubecl::{CubeBackend, CubeDevice, fusion::FusionCubeRuntime, tensor::CubeTensor};
#[cfg(feature = "wgpu")]
use burn_dispatch::{BackendTensor, DispatchAutodiffContext, DispatchDevice, DispatchTensorKind};
#[cfg(feature = "wgpu")]
use burn_fusion::{
    FusionRuntime, FusionTensor,
    stream::{Operation, StreamId},
};
#[cfg(feature = "wgpu")]
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
#[cfg(feature = "wgpu")]
use cubecl::wgpu::WgpuDevice;
#[cfg(feature = "wgpu")]
use std::fmt;

mod int8_host;
pub mod int8_matmul;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod int8_tensorops;
pub mod paged;

#[cfg(feature = "wgpu")]
pub type Raw = CubeBackend;
#[cfg(feature = "wgpu")]
pub type RawTensor = CubeTensor;

/// Return the actual GPU device only for supported backend and fallback policy.
/// Image kernels can apply their hardware guard equally to Metal, Wgpu and Ane<Cube>.
#[cfg(feature = "wgpu")]
pub fn device(device: &Device) -> Option<&WgpuDevice> {
    match device.as_dispatch() {
        DispatchDevice::Cube(CubeDevice::Wgpu(device)) => Some(device),
        #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
        DispatchDevice::Ane(device) => {
            if device.options().ane_first
                || device.options().fallback != burn_ane::FallbackPolicy::Allow
            {
                return None;
            }
            match device.fallback_device() {
                CubeDevice::Wgpu(device) => Some(device),
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(feature = "wgpu")]
struct Kernel<const N: usize, F> {
    desc: CustomOpIr,
    run: F,
}
#[cfg(feature = "wgpu")]
impl<const N: usize, F> fmt::Debug for Kernel<N, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.desc.fmt(f)
    }
}
#[cfg(feature = "wgpu")]
impl<const N: usize, F> Operation<FusionCubeRuntime> for Kernel<N, F>
where
    F: Fn([RawTensor; N]) -> RawTensor + Send + Sync,
{
    fn execute(
        &self,
        handles: &mut HandleContainer<<FusionCubeRuntime as FusionRuntime>::FusionHandle>,
    ) -> Result<(), ExecutionError> {
        let (inputs, [output]) = self.desc.as_fixed::<N, 1>();
        let inputs = std::array::from_fn(|i| handles.get_float_tensor::<Raw>(&inputs[i]));
        handles.register_float_tensor::<Raw>(&output.id, (self.run)(inputs));
        Ok(())
    }
}

#[cfg(feature = "wgpu")]
fn register_fused_dtype<const N: usize>(
    name: &'static str,
    inputs: [FusionTensor<FusionCubeRuntime>; N],
    shape: Shape,
    out_dtype: DType,
    run: impl Fn([RawTensor; N]) -> RawTensor + Send + Sync + 'static,
) -> FusionTensor<FusionCubeRuntime> {
    let first = &inputs[0];
    let client = first.client.clone();
    assert!(
        inputs
            .iter()
            .all(|input| input.client.device() == client.device()),
        "custom kernel inputs must share a GPU device"
    );
    let output = TensorIr::uninit(client.create_empty_handle(), shape, out_dtype);
    let desc = CustomOpIr::new(name, &inputs.map(FusionTensor::into_ir), &[output]);
    client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            Kernel { desc, run },
        )
        .pop()
        .expect("single-output custom op")
}

#[cfg(feature = "wgpu")]
struct Kernel2<const N: usize, F> {
    desc: CustomOpIr,
    run: F,
}
#[cfg(feature = "wgpu")]
impl<const N: usize, F> fmt::Debug for Kernel2<N, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.desc.fmt(f)
    }
}
#[cfg(feature = "wgpu")]
impl<const N: usize, F> Operation<FusionCubeRuntime> for Kernel2<N, F>
where
    F: Fn([RawTensor; N]) -> [RawTensor; 2] + Send + Sync,
{
    fn execute(
        &self,
        handles: &mut HandleContainer<<FusionCubeRuntime as FusionRuntime>::FusionHandle>,
    ) -> Result<(), ExecutionError> {
        let (inputs, [out0, out1]) = self.desc.as_fixed::<N, 2>();
        let inputs = std::array::from_fn(|i| handles.get_float_tensor::<Raw>(&inputs[i]));
        let [t0, t1] = (self.run)(inputs);
        handles.register_float_tensor::<Raw>(&out0.id, t0);
        handles.register_float_tensor::<Raw>(&out1.id, t1);
        Ok(())
    }
}

#[cfg(feature = "wgpu")]
fn register_fused_2<const N: usize>(
    name: &'static str,
    inputs: [FusionTensor<FusionCubeRuntime>; N],
    shapes: [Shape; 2],
    dtypes: [DType; 2],
    run: impl Fn([RawTensor; N]) -> [RawTensor; 2] + Send + Sync + 'static,
) -> [FusionTensor<FusionCubeRuntime>; 2] {
    let first = &inputs[0];
    let client = first.client.clone();
    assert!(
        inputs
            .iter()
            .all(|input| input.client.device() == client.device()),
        "custom kernel inputs must share a GPU device"
    );
    let [s0, s1] = shapes;
    let [d0, d1] = dtypes;
    let out0 = TensorIr::uninit(client.create_empty_handle(), s0, d0);
    let out1 = TensorIr::uninit(client.create_empty_handle(), s1, d1);
    let desc = CustomOpIr::new(name, &inputs.map(FusionTensor::into_ir), &[out0, out1]);
    let mut outputs = client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            Kernel2 { desc, run },
        )
        .into_iter();
    [
        outputs.next().expect("first custom op output"),
        outputs.next().expect("second custom op output"),
    ]
}

#[cfg(feature = "wgpu")]
fn all_cube_wgpu_float(inputs: &[DispatchTensor]) -> bool {
    inputs.iter().all(|t| {
        t.autodiff == DispatchAutodiffContext::Disabled
            && matches!(
                &t.kind,
                DispatchTensorKind::Cube(BackendTensor::Float(ft))
                    if matches!(ft.client.device(), CubeDevice::Wgpu(_))
            )
    })
}

#[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
fn all_ane_wgpu_float(inputs: &[DispatchTensor]) -> bool {
    use burn::backend::TensorMetadata;
    inputs.iter().all(|t| {
        t.autodiff == DispatchAutodiffContext::Disabled
            && matches!(
                &t.kind,
                DispatchTensorKind::Ane(BackendTensor::Float(rt))
                    if rt.client.prefers_fallback_kernels()
                        && matches!(rt.device().fallback_device(), CubeDevice::Wgpu(_))
            )
    })
}

/// Register a single-output operation whose output dtype matches `inputs[0]`.
/// Unsupported backends (Flex, Autodiff, strict ANE) decline cleanly.
#[cfg(feature = "wgpu")]
pub fn dispatch<const N: usize>(
    name: &'static str,
    inputs: [DispatchTensor; N],
    shape: Shape,
    run: impl Fn([RawTensor; N]) -> RawTensor + Send + Sync + 'static,
) -> Option<DispatchTensor> {
    if N == 0 {
        return None;
    }
    if all_cube_wgpu_float(&inputs) {
        let inputs = inputs.map(|t| match t.kind {
            DispatchTensorKind::Cube(BackendTensor::Float(ft)) => ft,
            _ => unreachable!("checked Cube float"),
        });
        let dtype = inputs[0].dtype;
        let out = register_fused_dtype(name, inputs, shape, dtype, run);
        return Some(DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(out)),
            autodiff: DispatchAutodiffContext::Disabled,
        });
    }
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    if all_ane_wgpu_float(&inputs) {
        let inputs = inputs.map(|t| match t.kind {
            DispatchTensorKind::Ane(BackendTensor::Float(rt)) => rt,
            _ => unreachable!("checked ANE float"),
        });
        let client = inputs[0].client.clone();
        let out = client
            .fallback_float(name, inputs, move |inputs| {
                let dtype = inputs[0].dtype;
                register_fused_dtype(name, inputs, shape, dtype, run)
            })
            .expect("custom GPU kernel handoff failed");
        return Some(DispatchTensor {
            kind: DispatchTensorKind::Ane(BackendTensor::Float(out)),
            autodiff: DispatchAutodiffContext::Disabled,
        });
    }
    None
}

/// Register a single-output operation with an explicit output `DType` (e.g., F16 input -> F32 output).
#[cfg(feature = "wgpu")]
pub fn dispatch_dtype<const N: usize>(
    name: &'static str,
    inputs: [DispatchTensor; N],
    shape: Shape,
    out_dtype: DType,
    run: impl Fn([RawTensor; N]) -> RawTensor + Send + Sync + 'static,
) -> Option<DispatchTensor> {
    if N == 0 {
        return None;
    }
    if all_cube_wgpu_float(&inputs) {
        let inputs = inputs.map(|t| match t.kind {
            DispatchTensorKind::Cube(BackendTensor::Float(ft)) => ft,
            _ => unreachable!("checked Cube float"),
        });
        let out = register_fused_dtype(name, inputs, shape, out_dtype, run);
        return Some(DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(out)),
            autodiff: DispatchAutodiffContext::Disabled,
        });
    }
    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    if all_ane_wgpu_float(&inputs) {
        let inputs = inputs.map(|t| match t.kind {
            DispatchTensorKind::Ane(BackendTensor::Float(rt)) => rt,
            _ => unreachable!("checked ANE float"),
        });
        let client = inputs[0].client.clone();
        let out = client
            .fallback_float(name, inputs, move |inputs| {
                register_fused_dtype(name, inputs, shape, out_dtype, run)
            })
            .expect("custom GPU kernel handoff failed");
        return Some(DispatchTensor {
            kind: DispatchTensorKind::Ane(BackendTensor::Float(out)),
            autodiff: DispatchAutodiffContext::Disabled,
        });
    }
    None
}

/// Register a two-output operation on `Cube(Wgpu)` fusion streams (e.g., fused stateful decode).
#[cfg(feature = "wgpu")]
pub fn dispatch2<const N: usize>(
    name: &'static str,
    inputs: [DispatchTensor; N],
    shapes: [Shape; 2],
    dtypes: [DType; 2],
    run: impl Fn([RawTensor; N]) -> [RawTensor; 2] + Send + Sync + 'static,
) -> Option<[DispatchTensor; 2]> {
    if N == 0 || !all_cube_wgpu_float(&inputs) {
        return None;
    }
    let inputs = inputs.map(|t| match t.kind {
        DispatchTensorKind::Cube(BackendTensor::Float(ft)) => ft,
        _ => unreachable!("checked Cube float"),
    });
    let [t0, t1] = register_fused_2(name, inputs, shapes, dtypes, run);
    Some([
        DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(t0)),
            autodiff: DispatchAutodiffContext::Disabled,
        },
        DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(t1)),
            autodiff: DispatchAutodiffContext::Disabled,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Device};

    #[test]
    fn paged_attention_declines_cpu_backend_across_all_feature_sets() {
        let cpu = Device::flex();
        assert!(!paged::supported(&cpu, DType::F32));
        assert!(!paged::supported(&cpu, DType::F16));
    }

    #[test]
    fn apple_tensorops_compilation_matches_metal_feature_boundary() {
        let expected = cfg!(all(
            feature = "metal",
            target_os = "macos",
            target_arch = "aarch64"
        ));
        assert_eq!(int8_matmul::apple_tensorops_compiled(), expected);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn unsupported_backend_declines_without_running_a_kernel() {
        use burn::tensor::Tensor;
        let cpu = Device::flex();
        assert!(device(&cpu).is_none());
        let input = Tensor::<1>::ones([3], &cpu).into_dispatch();
        let result = dispatch("unreachable", [input], Shape::new([3]), |_| {
            panic!("unsupported kernel was run")
        });
        assert!(result.is_none());
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn portable_wgpu_device_resolves_through_shared_seam() {
        let gpu = WgpuDevice::default();
        let dev = Device::new(CubeDevice::Wgpu(gpu.clone()));
        assert_eq!(device(&dev), Some(&gpu));
    }

    #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn ane_device_guard_respects_routing_and_strict_fallback_policy() {
        use burn_ane::{AneDevice, AneOptions, FallbackPolicy};
        for (ane_first, fallback, allowed) in [
            (false, FallbackPolicy::Allow, true),
            (true, FallbackPolicy::Allow, false),
            (false, FallbackPolicy::Error, false),
        ] {
            let gpu = WgpuDevice::default();
            let ane = AneDevice::<burn_cubecl::Cube>::new(
                CubeDevice::Wgpu(gpu.clone()),
                AneOptions {
                    ane_first,
                    fallback,
                    ..Default::default()
                },
            );
            let dev = Device::new(ane);
            assert_eq!(device(&dev), allowed.then_some(&gpu));
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires a GPU device"]
    fn fusion_registration_executes_the_same_lazy_inputs() {
        use burn::backend::ops::FloatTensorOps;
        use burn::tensor::{Tensor, TensorData};
        let gpu = WgpuDevice::default();
        let dev = Device::new(CubeDevice::Wgpu(gpu.clone()));
        // A caller may have initialized the default device before this adapter.
        let _existing_client = CubeDevice::Wgpu(gpu).client();
        let x = Tensor::<1>::from_data(TensorData::new(vec![1., 2., 3.], [3]), &dev) * 2.0;
        let result = dispatch(
            "adapter_double",
            [x.into_dispatch()],
            Shape::new([3]),
            |[x]| Raw::float_add(x.clone(), x),
        )
        .unwrap();
        let result = Tensor::<1>::from_dispatch(result);
        assert_eq!(
            result.into_data().try_to_vec::<f32>().unwrap(),
            [4., 8., 12.]
        );
    }
}
