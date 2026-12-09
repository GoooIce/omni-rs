//! Single backend/device selection seam for all desktop inference workers.
//!
//! All desktop engines share one unified runtime device ([`device`] / [`gpu_device`]),
//! default precision, and display labels from one place:
//! - Metal (`omni_r2t2::metal_device`) on macOS `metal` builds;
//! - WGPU (`Device::wgpu`) on portable `wgpu` builds;
//! - Flex (`Device::flex`) on `cpu` builds, per ADR-0012.

#[cfg(not(any(feature = "wgpu", feature = "metal", feature = "cpu")))]
compile_error!("r2t2-makepad requires at least one compute backend feature: metal, wgpu, or cpu");

pub type Device = burn::tensor::Device;

#[cfg(any(feature = "wgpu", feature = "metal"))]
mod wgpu_common {
    use super::Device;

    pub const fn default_precision() -> omni_r2t2::Precision {
        omni_r2t2::Precision::F16
    }

    pub fn gpu_device() -> Device {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            omni_r2t2::metal_device()
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            Device::wgpu(Default::default())
        }
    }

    pub fn initialize() {
        static INITIALIZED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        INITIALIZED.get_or_init(|| {
            let device = gpu_device();
            eprintln!("[engine] {:?}", device.identity());
        });
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod imp {
    use super::{Device, wgpu_common};

    pub use wgpu_common::{default_precision, gpu_device, initialize};

    pub fn device() -> Device {
        gpu_device()
    }

    pub const fn backend_label() -> &'static str {
        "Metal · FP16"
    }

    pub const fn initial_backend_label() -> &'static str {
        "Metal · 本机推理"
    }
}

#[cfg(all(
    any(feature = "wgpu", feature = "metal"),
    not(all(feature = "metal", target_os = "macos"))
))]
mod imp {
    use super::{Device, wgpu_common};

    pub use wgpu_common::{default_precision, gpu_device, initialize};

    pub fn device() -> Device {
        gpu_device()
    }

    pub const fn backend_label() -> &'static str {
        "WGPU · FP16"
    }

    pub const fn initial_backend_label() -> &'static str {
        "WGPU · 本机推理"
    }
}

#[cfg(all(not(any(feature = "wgpu", feature = "metal")), feature = "cpu"))]
mod imp {
    use super::Device;

    pub fn device() -> Device {
        Device::flex()
    }

    pub fn gpu_device() -> Device {
        Device::flex()
    }

    pub const fn default_precision() -> omni_r2t2::Precision {
        omni_r2t2::Precision::F32
    }

    pub const fn backend_label() -> &'static str {
        "CPU · FP32"
    }

    pub const fn initial_backend_label() -> &'static str {
        "CPU · 本机推理"
    }

    pub fn initialize() {}
}

#[allow(unused_imports)]
pub use imp::{
    backend_label, default_precision, device, gpu_device, initial_backend_label, initialize,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_selection_labels_and_precision_match_compiled_features() {
        assert_eq!(device(), gpu_device());
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            assert_eq!(backend_label(), "Metal · FP16");
            assert_eq!(initial_backend_label(), "Metal · 本机推理");
            assert_eq!(default_precision(), omni_r2t2::Precision::F16);
        }
        #[cfg(all(
            any(feature = "wgpu", feature = "metal"),
            not(all(feature = "metal", target_os = "macos"))
        ))]
        {
            assert_eq!(backend_label(), "WGPU · FP16");
            assert_eq!(initial_backend_label(), "WGPU · 本机推理");
            assert_eq!(default_precision(), omni_r2t2::Precision::F16);
        }
        #[cfg(all(not(any(feature = "wgpu", feature = "metal")), feature = "cpu"))]
        {
            assert_eq!(backend_label(), "CPU · FP32");
            assert_eq!(initial_backend_label(), "CPU · 本机推理");
            assert_eq!(default_precision(), omni_r2t2::Precision::F32);
        }
    }
}
