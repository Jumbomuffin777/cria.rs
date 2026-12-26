//! The GPU that device tests run on, for every backend of the build.

#![allow(dead_code)]

use cubecl::prelude::Client;

#[cfg(feature = "cuda")]
pub fn cuda() -> Client {
    cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client()
}

#[cfg(feature = "vulkan")]
pub fn vulkan() -> Client {
    first(cubecl::device::WgpuBackend::Vulkan)
}

#[cfg(feature = "metal")]
pub fn metal() -> Client {
    first(cubecl::device::WgpuBackend::Metal)
}

/// `CUBECL_WGPU_DEFAULT_DEVICE` can choose another GPU, or `Cpu` for a software driver.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn first(api: cubecl::device::WgpuBackend) -> Client {
    let gpu = cubecl::device::WgpuDeviceKind::DefaultDevice;
    cubecl::Device::Wgpu(cubecl::device::WgpuDevice::new(gpu).on(api)).client()
}

/// One test per backend, such as `cuda::name`. Each calls its function with the backend's name and the device.
#[allow(unused_macros)]
macro_rules! gpu_tests {
    ($($(#[$note:meta])* $name:ident: $run:expr;)*) => {
        #[cfg(feature = "cuda")]
        mod cuda {
            $($(#[$note])* #[test] fn $name() { $run("cuda", crate::gpu::cuda()) })*
        }
        #[cfg(feature = "vulkan")]
        mod vulkan {
            $($(#[$note])* #[test] fn $name() { $run("vulkan", crate::gpu::vulkan()) })*
        }
        #[cfg(feature = "metal")]
        mod metal {
            $($(#[$note])* #[test] fn $name() { $run("metal", crate::gpu::metal()) })*
        }
    };
}
#[allow(unused_imports)]
pub(crate) use gpu_tests;
