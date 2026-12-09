//! Apple10 gate for the CubeCL 64×64 int8 `matmul2d` lowering.
use crate::RawTensor;
use burn_cubecl::CubeDevice;
use cubecl_common::{device::Device as _, device_handle::DeviceHandle};
use cubecl_wgpu::{AutoCompiler, WgpuDevice, WgpuServer};
use objc2_metal::{MTLDevice, MTLGPUFamily};
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

pub(crate) fn matmul2d_lowered(device: &WgpuDevice) -> bool {
    if std::env::var("OMNI_CONVROT_TENSOROPS").as_deref() == Ok("0") {
        return false;
    }
    apple10(device)
}

pub(crate) fn enabled(x: &RawTensor) -> bool {
    match &x.device {
        CubeDevice::Wgpu(device) => matmul2d_lowered(device),
        _ => false,
    }
}

fn apple10(device: &WgpuDevice) -> bool {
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
        let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
            return false;
        };
        hal.raw_device().supportsFamily(MTLGPUFamily::Apple10)
    })
}
