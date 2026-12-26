//! Facts about the GPU of a Mac that wgpu does not pass on.

use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_foundation::NSString;
use objc2_io_kit::{
    IOObjectRelease, IORegistryEntryCreateCFProperty, IORegistryEntryIDMatching,
    IOServiceGetMatchingService, io_service_t,
};
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

pub(crate) struct MetalGpu {
    /// Memory that all programs together should use at most. On Apple silicon it is a part of the RAM.
    pub limit: u64,
    /// What they leave of it now.
    pub free: Option<u64>,
    pub cores: Option<u32>,
    /// Lanes of a subgroup, as Metal compiles a kernel for this GPU. wgpu only knows the bounds of Metal.
    pub lanes: Option<u32>,
}

pub(crate) fn read(adapter: &wgpu::Adapter) -> Option<MetalGpu> {
    // SAFETY: the device is only read, while the guard keeps it alive.
    let adapter = unsafe { adapter.as_hal::<wgpu::hal::api::Metal>() }?;
    let device = adapter.raw_device();
    let limit = device.recommendedMaxWorkingSetSize();
    let driver = Driver::of(device.registryID());
    // Metal itself only reports what this process has allocated.
    let used = driver.as_ref().and_then(Driver::memory_in_use);
    Some(MetalGpu {
        limit,
        free: used.map(|used| limit.saturating_sub(used)),
        cores: driver.and_then(|driver| driver.cores()),
        lanes: lanes(device),
    })
}

fn lanes(device: &objc2::runtime::ProtocolObject<dyn MTLDevice>) -> Option<u32> {
    let source = NSString::from_str("kernel void probe() {}");
    let library = device.newLibraryWithSource_options_error(&source, None);
    let function = library
        .ok()?
        .newFunctionWithName(&NSString::from_str("probe"))?;
    let kernel = device.newComputePipelineStateWithFunction_error(&function);
    u32::try_from(kernel.ok()?.threadExecutionWidth()).ok()
}

/// Entry of a GPU's driver in the I/O Registry, which every process may read.
struct Driver(io_service_t);

impl Driver {
    /// The driver of the GPU whose Metal device has this registry id.
    fn of(id: u64) -> Option<Self> {
        /// `kIOMainPortDefault`
        const MAIN_PORT: u32 = 0;
        // SAFETY: a matching dictionary is a `CFDictionary`, and the lookup takes it over.
        let entry = unsafe {
            let matching =
                CFRetained::cast_unchecked::<CFDictionary>(IORegistryEntryIDMatching(id)?);
            IOServiceGetMatchingService(MAIN_PORT, Some(matching))
        };
        (entry != 0).then_some(Self(entry))
    }

    fn property(&self, key: &'static str) -> Option<CFRetained<CFType>> {
        let key = CFString::from_static_str(key);
        // SAFETY: the entry lives as long as `self`.
        unsafe { IORegistryEntryCreateCFProperty(self.0, Some(&key), None, 0) }
    }

    /// Bytes that all programs hold on the GPU together.
    fn memory_in_use(&self) -> Option<u64> {
        let statistics = self.property("PerformanceStatistics")?;
        let statistics = statistics.downcast::<CFDictionary>().ok()?;
        // SAFETY: the keys of a property are strings.
        let statistics = unsafe { statistics.cast_unchecked::<CFString, CFType>() };
        let bytes = statistics.get(&CFString::from_static_str("Alloc system memory"))?;
        u64::try_from(bytes.downcast_ref::<CFNumber>()?.as_i64()?).ok()
    }

    fn cores(&self) -> Option<u32> {
        let cores = self.property("gpu-core-count")?;
        u32::try_from(cores.downcast_ref::<CFNumber>()?.as_i64()?).ok()
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        IOObjectRelease(self.0);
    }
}
