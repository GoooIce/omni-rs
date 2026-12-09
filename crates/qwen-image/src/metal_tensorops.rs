//! M5 FP16 GEMM on the existing CubeCL queue and buffers. No CPU copies or waits.
use burn::tensor::{DType, Shape, Tensor};
use burn_cubecl::{CubeDevice, tensor::CubeTensor};
use cubecl::{
    ir::{AddressType, ElemType, UIntKind, metadata::Info, settings::Dim3},
    prelude::*,
    server::KernelArguments,
};
use cubecl_common::{device::Device as _, device_handle::DeviceHandle};
use cubecl_runtime::kernel::{CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource};
use cubecl_wgpu::{AutoCompiler, WgpuDevice, WgpuServer};
use objc2_metal::{MTLDevice, MTLGPUFamily};
use omni_kernel::Raw;
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

pub(crate) fn supported(device: &WgpuDevice) -> bool {
    static DEVICES: OnceLock<Mutex<HashMap<WgpuDevice, bool>>> = OnceLock::new();
    let mut devices = DEVICES.get_or_init(Default::default).lock().unwrap();
    *devices.entry(device.clone()).or_insert_with(|| {
        let client = CubeDevice::Wgpu(device.clone()).client();
        if client.name() != "wgpu<msl>" {
            return false;
        }
        let server = DeviceHandle::<WgpuServer<AutoCompiler>>::new(device.to_id());
        let device = server
            .submit_blocking(|server| server.wgpu_device())
            .unwrap();
        // SAFETY: the HAL guard retains the device; no native state is modified.
        let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
            return false;
        };
        hal.raw_device().supportsFamily(MTLGPUFamily::Apple10)
    })
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct Gemm {
    m: usize,
    n: usize,
    k: usize,
}
impl KernelMetadata for Gemm {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info(*self)
            .cube_dim(Dim3::new_1d(128))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for Gemm {
    fn define(&self) -> KernelDefinition {
        let settings = KernelSettings::new(
            Dim3::new_1d(128),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: format!(
                "#define ROWS {}\n#define COLS {}\n#define INNER {}\n{}",
                self.m,
                self.n,
                self.k,
                include_str!("tensorops.metal")
            ),
            entrypoint_name: "qwen_tensorops".into(),
            lang: "msl",
        })
    }
}

fn raw_linear(x: CubeTensor, w: CubeTensor) -> CubeTensor {
    let rank = x.meta.shape().num_dims();
    let k = x.meta.shape()[rank - 1];
    if w.meta.strides()[0] != 1 || w.meta.strides()[1] != k {
        use burn::backend::ops::ModuleOps;
        return Raw::linear(x, w, None);
    }
    let x = burn_cubecl::kernel::into_contiguous(x);
    let m = x.meta.shape().iter().take(rank - 1).product::<usize>();
    let n = w.meta.shape()[1];
    let mut shape = x.meta.shape().to_vec();
    shape[rank - 1] = n;
    let out = CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        Shape::from(shape),
        x.client.empty(m * n * 2),
        DType::F16,
    );
    let bindings = KernelArguments::new().with_buffers(vec![
        x.handle.clone().binding(),
        w.handle.binding(),
        out.handle.clone().binding(),
    ]);
    // Validated FP16 dimensions/strides; MPP slices mask partial tiles;
    // all 128 threads participate. Handles retain allocations through execution.
    x.client.launch(
        Box::new(Gemm { m, n, k }),
        CubeCount::Static(n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
        bindings,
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
    if x.device() != w.device() || !supported(omni_kernel::device(&x.device())?) {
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
