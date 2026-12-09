//! One adapter for lazy custom GPU kernels, used by the TTS, ASR, and image models.
//!
//! Kernel owners validate their shapes and implement a raw kernel. This module
//! owns backend checks, device access, and Fusion registration.
//! No tensor is copied to CPU or synchronously read to cross this seam.
use burn::tensor::Device;
#[cfg(feature = "wgpu")]
use burn::tensor::{DType, DispatchTensor, ExecutionError, Shape};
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

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod apple;
mod int8_host;
pub mod int8_matmul;
pub mod paged;

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub use apple::{MslKernelSource, launch_msl};

#[cfg(feature = "wgpu")]
pub type Raw = CubeBackend;
#[cfg(feature = "wgpu")]
pub type RawTensor = CubeTensor;

/// Return the default Metal GPU device.
///
/// All workspace binaries, examples, and tests construct their default Metal
/// device through this single factory (or `omni_r2t2::metal_device`).
#[cfg(feature = "metal")]
pub fn metal_device() -> Device {
    Device::metal(Default::default())
}

/// Return the actual GPU device for supported Cube(Wgpu) backends (Metal / WGPU).
#[cfg(feature = "wgpu")]
pub fn device(device: &Device) -> Option<&WgpuDevice> {
    match device.as_dispatch() {
        DispatchDevice::Cube(CubeDevice::Wgpu(device)) => Some(device),
        _ => None,
    }
}

/// Whether `device` runs on wgpu's native MSL backend and supports Apple10 (M5+ TensorOps).
#[cfg(feature = "wgpu")]
pub fn apple10_wgpu(device: &WgpuDevice) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    {
        apple::apple10(device)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = device;
        false
    }
}

/// Whether `device` is an Apple10+ Metal GPU capable of running Metal 4 MPP TensorOps.
pub fn apple10_supported(device: &Device) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    {
        crate::device(device).is_some_and(apple::apple10)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = device;
        false
    }
}

/// Allocate an uninitialized contiguous GPU tensor on `like`'s client and device.
#[cfg(feature = "wgpu")]
pub fn empty_tensor(like: &RawTensor, shape: Shape, dtype: DType) -> RawTensor {
    let bytes = shape.iter().product::<usize>() * dtype.size();
    RawTensor::new_contiguous(
        like.client.clone(),
        like.device.clone(),
        shape,
        like.client.empty(bytes),
        dtype,
    )
}

/// Materialize a contiguous tensor only if `x` is not already contiguous.
#[cfg(feature = "wgpu")]
pub fn into_contiguous(x: RawTensor) -> RawTensor {
    burn_cubecl::kernel::into_contiguous(x)
}

/// Force a fresh contiguous F16 GPU buffer copy (even for dense slices with an unaligned byte offset).
#[cfg(feature = "wgpu")]
pub fn copy_contiguous_f16(x: RawTensor) -> RawTensor {
    let storage = cubecl::std::tensor::into_contiguous(
        &x.client,
        x.clone().binding(),
        cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16),
    );
    CubeTensor::new(
        x.client,
        storage.handle,
        *storage.metadata,
        x.device,
        x.dtype,
    )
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

/// Register a single-output operation whose output dtype matches `inputs[0]`.
/// Unsupported backends (Flex, Autodiff) decline cleanly.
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
