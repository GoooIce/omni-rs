//! Apple Silicon (`MTLGPUFamilyApple10`) capability probe and precompiled MSL launch seam.
use crate::RawTensor;
use burn_cubecl::CubeDevice;
use cubecl::{
    CubeKernel, PrecompiledSource,
    ir::{AddressType, ElemType, UIntKind, metadata::Info, settings::Dim3},
    prelude::{
        CubeCount, ExecutionMode, KernelDefinition, KernelId, KernelMetadata, KernelSettings, Scope,
    },
    server::{KernelArguments, MetadataBindingInfo},
};
use cubecl_common::{device::Device as _, device_handle::DeviceHandle};
use cubecl_wgpu::{AutoCompiler, WgpuDevice, WgpuServer};
use objc2_metal::{MTLDevice, MTLGPUFamily};
use std::{
    collections::HashMap,
    fmt::Debug,
    hash::Hash,
    sync::{Mutex, OnceLock},
};

/// Whether `device` runs on wgpu's native MSL backend and supports Apple10 (M5+ TensorOps / MPP).
pub(crate) fn apple10(device: &WgpuDevice) -> bool {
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

pub(crate) fn int8_matmul2d_enabled(device: &WgpuDevice) -> bool {
    if std::env::var("OMNI_CONVROT_TENSOROPS").as_deref() == Ok("0") {
        return false;
    }
    apple10(device)
}

pub(crate) fn int8_tensorops_enabled(x: &RawTensor) -> bool {
    match &x.device {
        CubeDevice::Wgpu(device) => int8_matmul2d_enabled(device),
        _ => false,
    }
}

/// Specialization key and MSL source producer for a precompiled Metal compute kernel.
///
/// `msl_source()` is only called on pipeline cache misses; repeated launches
/// with the same key reuse the compiled Metal compute pipeline.
pub trait MslKernelSource: Debug + Clone + Hash + PartialEq + Eq + Send + Sync + 'static {
    const ENTRYPOINT: &'static str;
    const CUBE_DIM: [u32; 3];
    fn msl_source(&self) -> String;
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct MslKernel<K>(K);

impl<K: MslKernelSource> KernelMetadata for MslKernel<K> {
    fn id(&self) -> KernelId {
        let [x, y, z] = K::CUBE_DIM;
        KernelId::new::<Self>()
            .info(self.0.clone())
            .cube_dim(Dim3::new_3d(x, y, z))
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl<K: MslKernelSource> CubeKernel for MslKernel<K> {
    fn define(&self) -> KernelDefinition {
        let [x, y, z] = K::CUBE_DIM;
        let settings = KernelSettings::new(
            Dim3::new_3d(x, y, z),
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
            source: self.0.msl_source(),
            entrypoint_name: K::ENTRYPOINT.into(),
            lang: "msl",
        })
    }
}

/// Launch a precompiled MSL compute kernel on `reference`'s CubeCL stream.
///
/// `buffers` are bound sequentially at `[[buffer(0)]]..[[buffer(N - 1)]]`.
/// When `info` is non-empty, it is uploaded as a cached constant uniform buffer
/// at `[[buffer(N)]]`.
pub fn launch_msl<K: MslKernelSource>(
    reference: &RawTensor,
    kernel: K,
    grid: [u32; 3],
    buffers: &[&RawTensor],
    info: &[u64],
) {
    let mut bindings = KernelArguments::new()
        .with_buffers(buffers.iter().map(|t| t.handle.clone().binding()).collect());
    if !info.is_empty() {
        bindings = bindings.with_info(MetadataBindingInfo::new(info.to_vec(), info.len()));
    }
    reference.client.launch(
        Box::new(MslKernel(kernel)),
        CubeCount::Static(grid[0], grid[1], grid[2]),
        bindings,
    );
}
