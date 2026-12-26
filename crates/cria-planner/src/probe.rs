//! Local compute, memory, CPU SIMD, and NVMe storage prober.

use cudarc::driver::sys::{
    CUdevice_attribute, cuDeviceComputeCapability, cuDeviceGet, cuDeviceGetAttribute,
    cuDeviceGetCount, cuDeviceGetName, cuDeviceGetPCIBusId, cuDeviceTotalMem_v2, cuInit,
};
use serde::{Deserialize, Serialize};
use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;
use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, RefreshKind, System};

/// Driver interface that kernels run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuApi {
    Cuda,
    Vulkan,
    Metal,
}

impl GpuApi {
    fn supports(self, gpu: &GpuDeviceInfo) -> bool {
        match self {
            Self::Cuda => gpu.supports_cuda,
            Self::Vulkan => gpu.supports_vulkan,
            Self::Metal => gpu.supports_metal,
        }
    }
}

impl std::str::FromStr for GpuApi {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "cuda" => Self::Cuda,
            "vulkan" => Self::Vulkan,
            "metal" => Self::Metal,
            other => return Err(format!("unknown GPU backend '{other}'")),
        })
    }
}

/// How Vulkan or Metal lists a GPU: its kind, and its place among those of the same kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterPlace {
    Discrete(usize),
    Integrated(usize),
    Virtual(usize),
    Other(usize),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    /// Number of the GPU in the probe, and also its number for CUDA if it supports that.
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub vendor_id: u32,
    /// PCI id of the model, where Vulkan reports it. Different cards can have the same name.
    #[serde(default)]
    pub device_id: Option<u32>,
    #[serde(default)]
    pub place: Option<AdapterPlace>,
    /// The fewest and the most lanes of a subgroup in Vulkan or Metal.
    #[serde(default)]
    pub subgroup_lanes: Option<(u32, u32)>,
    /// All of its memory. Of the RAM that an Apple GPU shares, it is what Metal lets it use.
    pub total_vram_bytes: u64,
    /// Memory that no program uses right now, where the driver reports it.
    #[serde(default)]
    pub free_vram_bytes: Option<u64>,
    #[serde(default)]
    pub driver_version: Option<String>,
    pub compute_capability: Option<(i32, i32)>,
    /// Multiprocessors of an NVIDIA GPU, or cores of an Apple GPU.
    pub sm_count: Option<i32>,
    pub warp_size: Option<i32>,
    pub pci_bus_id: Option<String>,
    pub supports_cuda: bool,
    pub supports_vulkan: bool,
    pub supports_metal: bool,
    pub is_integrated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerLink {
    pub src_gpu: usize,
    pub dst_gpu: usize,
    pub p2p_accessible: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub simd_features: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageInfo {
    pub name: String,
    pub mount_point: String,
    pub kind: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub seq_read_mb_s: Option<f64>,
    pub rand_4k_read_mb_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemProbe {
    pub gpus: Vec<GpuDeviceInfo>,
    pub peer_links: Vec<PeerLink>,
    pub cpu: CpuInfo,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    /// Memory that the system can still promise to programs, where it has a hard limit.
    #[serde(default)]
    pub available_commit_bytes: Option<u64>,
    pub storage: Vec<StorageInfo>,
}

impl SystemProbe {
    /// The first GPU for `api`. An integrated one only counts if there is no other.
    pub fn first_gpu(&self, api: GpuApi) -> Option<&GpuDeviceInfo> {
        self.gpus_for(api).min_by_key(|gpu| gpu.is_integrated)
    }

    /// GPU `index`, if it supports `api`.
    pub fn gpu(&self, api: GpuApi, index: usize) -> Option<&GpuDeviceInfo> {
        self.gpus_for(api).find(|gpu| gpu.index == index)
    }

    fn gpus_for(&self, api: GpuApi) -> impl Iterator<Item = &GpuDeviceInfo> {
        self.gpus.iter().filter(move |gpu| api.supports(gpu))
    }
}

/// Probe local GPUs (CUDA + Vulkan/Metal), CPU SIMD, RAM, and disks.
pub fn probe_system(bench_io: bool) -> SystemProbe {
    let mut gpus = probe_cuda_devices();
    let wgpu_gpus = probe_wgpu_devices();

    // Merge wgpu adapters onto matching CUDA devices by normalized name / vendor.
    for wg in wgpu_gpus {
        let wg_norm = wg.name.to_ascii_lowercase();
        if let Some(existing) = gpus.iter_mut().find(|g| {
            let g_norm = g.name.to_ascii_lowercase();
            !g.supports_vulkan
                && g.supports_cuda
                && g.vendor_id == wg.vendor_id
                && (g_norm == wg_norm || g_norm.contains(&wg_norm) || wg_norm.contains(&g_norm))
        }) {
            existing.supports_vulkan |= wg.supports_vulkan;
            existing.supports_metal |= wg.supports_metal;
            existing.device_id = wg.device_id;
            existing.place = wg.place;
            existing.subgroup_lanes = wg.subgroup_lanes;
        } else {
            let mut wg = wg;
            wg.index = gpus.len();
            gpus.push(wg);
        }
    }

    let peer_links = probe_cuda_peer_links(&gpus);

    // Listing all processes would take longer than everything else here.
    let wanted = RefreshKind::nothing()
        .with_cpu(CpuRefreshKind::nothing())
        .with_memory(MemoryRefreshKind::everything());
    let sys = System::new_with_specifics(wanted).expect("the system reports CPUs and memory");
    let available_ram_bytes = available_ram(&sys);
    for gpu in gpus.iter_mut().filter(|gpu| gpu.supports_metal) {
        let free = gpu.free_vram_bytes.unwrap_or(gpu.total_vram_bytes);
        gpu.free_vram_bytes = Some(match gpu.is_integrated {
            true => free.min(available_ram_bytes),
            false => free,
        });
    }
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let physical_cores = System::physical_core_count()
        .ok()
        .unwrap_or_else(|| sys.cpus().len());
    let logical_threads = sys.cpus().len();
    let simd_features = detect_cpu_simd();

    let (bench_path, seq_mb_s, rand_mb_s) = if bench_io {
        bench_temp_io()
    } else {
        (None, None, None)
    };

    let storage: Vec<StorageInfo> = match Disks::new_with_refreshed_list() {
        Ok(disks) => {
            let matched_idx = bench_path.as_deref().and_then(|bp| {
                let bp_norm = strip_verbatim_prefix(&bp.to_string_lossy()).to_ascii_lowercase();
                disks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, d)| {
                        let mp = d.mount_point().to_string_lossy().to_ascii_lowercase();
                        if !mp.is_empty() && bp_norm.starts_with(&mp) {
                            Some((i, mp.len()))
                        } else {
                            None
                        }
                    })
                    .max_by_key(|&(_, len)| len)
                    .map(|(i, _)| i)
            });

            disks
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let is_matched = matched_idx == Some(i);
                    StorageInfo {
                        name: d.name().to_string_lossy().into_owned(),
                        mount_point: d.mount_point().to_string_lossy().into_owned(),
                        kind: format!("{:?}", d.kind()),
                        total_bytes: d.total_space(),
                        available_bytes: d.available_space(),
                        seq_read_mb_s: if is_matched { seq_mb_s } else { None },
                        rand_4k_read_mb_s: if is_matched { rand_mb_s } else { None },
                    }
                })
                .collect()
        }
        Err(_) => Vec::new(),
    };

    SystemProbe {
        gpus,
        peer_links,
        cpu: CpuInfo {
            brand: cpu_brand,
            physical_cores,
            logical_threads,
            simd_features,
        },
        total_ram_bytes: sys.total_memory(),
        available_ram_bytes,
        available_commit_bytes: crate::commit::available_bytes(),
        storage,
    }
}

/// Memory that programs can still get before others lose theirs, as of now.
pub fn available_ram_bytes() -> u64 {
    let wanted = RefreshKind::nothing().with_memory(MemoryRefreshKind::everything());
    System::new_with_specifics(wanted).map_or(0, |sys| available_ram(&sys))
}

fn available_ram(sys: &System) -> u64 {
    // On a Mac, `available_memory` also counts what programs use, because the system could compress it.
    match cfg!(target_vendor = "apple") {
        true => sys.total_memory().saturating_sub(sys.used_memory()),
        false => sys.available_memory(),
    }
}

fn probe_cuda_devices() -> Vec<GpuDeviceInfo> {
    let mut out = Vec::new();
    // SAFETY: Dynamically calls CUDA driver API; gracefully returns empty vec if unavailable.
    unsafe {
        if !cudarc::driver::sys::is_culib_present()
            || cuInit(0) != cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
        {
            return out;
        }
        let mut count: i32 = 0;
        if cuDeviceGetCount(&mut count) != cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
            || count <= 0
        {
            return out;
        }
        let driver = crate::nvml::driver_version();
        for i in 0..count {
            let mut dev = 0;
            if cuDeviceGet(&mut dev, i) != cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
                continue;
            }
            let mut name_buf = [0i8; 256];
            let name = if cuDeviceGetName(name_buf.as_mut_ptr(), name_buf.len() as i32, dev)
                == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
            {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("CUDA Device {i}")
            };

            let mut total_mem: usize = 0;
            let _ = cuDeviceTotalMem_v2(&mut total_mem, dev);

            let mut major: i32 = 0;
            let mut minor: i32 = 0;
            let cc = if cuDeviceComputeCapability(&mut major, &mut minor, dev)
                == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
            {
                Some((major, minor))
            } else {
                None
            };

            let mut sm: i32 = 0;
            let sm_count = if cuDeviceGetAttribute(
                &mut sm,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                dev,
            ) == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
            {
                Some(sm)
            } else {
                None
            };

            let mut warp: i32 = 0;
            let warp_size = if cuDeviceGetAttribute(
                &mut warp,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                dev,
            ) == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
            {
                Some(warp)
            } else {
                None
            };

            let mut pci_buf = [0i8; 32];
            let pci_bus_id = if cuDeviceGetPCIBusId(pci_buf.as_mut_ptr(), pci_buf.len() as i32, dev)
                == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
            {
                Some(
                    CStr::from_ptr(pci_buf.as_ptr())
                        .to_string_lossy()
                        .into_owned(),
                )
            } else {
                None
            };

            out.push(GpuDeviceInfo {
                index: i as usize,
                name,
                vendor: "nvidia".into(),
                vendor_id: 0x10DE,
                device_id: None,
                place: None,
                subgroup_lanes: None,
                total_vram_bytes: total_mem as u64,
                free_vram_bytes: pci_bus_id.as_deref().and_then(crate::nvml::free_bytes),
                driver_version: driver.clone(),
                compute_capability: cc,
                sm_count,
                warp_size,
                pci_bus_id,
                supports_cuda: true,
                supports_vulkan: false,
                supports_metal: false,
                is_integrated: false,
            });
        }
    }
    out
}

fn probe_cuda_peer_links(gpus: &[GpuDeviceInfo]) -> Vec<PeerLink> {
    let mut links = Vec::new();
    let cuda_count = gpus.iter().filter(|g| g.supports_cuda).count();
    if cuda_count < 2 {
        return links;
    }
    for i in 0..cuda_count {
        for j in 0..cuda_count {
            if i == j {
                continue;
            }
            let p2p_accessible = unsafe {
                let mut dev_a = 0;
                let mut dev_b = 0;
                let mut can_access = 0;
                if cuDeviceGet(&mut dev_a, i as i32)
                    == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
                    && cuDeviceGet(&mut dev_b, j as i32)
                        == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
                    && cudarc::driver::sys::cuDeviceCanAccessPeer(&mut can_access, dev_a, dev_b)
                        == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
                {
                    can_access != 0
                } else {
                    false
                }
            };
            links.push(PeerLink {
                src_gpu: i,
                dst_gpu: j,
                p2p_accessible,
            });
        }
    }
    links
}

fn probe_wgpu_devices() -> Vec<GpuDeviceInfo> {
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    let mut out = Vec::new();
    // Every interface counts for itself.
    let mut listed = [[0; 4]; 2];
    for (i, adapter) in adapters.into_iter().enumerate() {
        let info = adapter.get_info();
        let (kind, place): (usize, fn(usize) -> AdapterPlace) = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => (0, AdapterPlace::Discrete),
            wgpu::DeviceType::IntegratedGpu => (1, AdapterPlace::Integrated),
            wgpu::DeviceType::VirtualGpu => (2, AdapterPlace::Virtual),
            wgpu::DeviceType::Other => (3, AdapterPlace::Other),
            wgpu::DeviceType::Cpu => continue,
        };
        let supports_vulkan = info.backend == wgpu::Backend::Vulkan;
        let number = &mut listed[usize::from(supports_vulkan)][kind];
        let place = Some(place(*number));
        *number += 1;
        let vendor_id = match info.vendor {
            // Metal names the maker only as a part of the name.
            0 if info.name.starts_with("Apple") => 0x106B,
            id => id,
        };
        let vendor = match vendor_id {
            0x10DE => "nvidia",
            0x1002 => "amd",
            0x8086 => "intel",
            0x106B => "apple",
            _ => "other",
        }
        .to_string();
        let facts = adapter_facts(&adapter);
        let supports_metal = info.backend == wgpu::Backend::Metal;
        // Metal and its compiler are a part of the system.
        let system = || supports_metal.then(System::long_os_version)?.ok();
        let driver = Some(info.driver_info).filter(|driver| !driver.is_empty());
        out.push(GpuDeviceInfo {
            index: i,
            name: info.name,
            vendor,
            vendor_id,
            device_id: (!supports_metal).then_some(info.device),
            place,
            subgroup_lanes: facts.lanes,
            total_vram_bytes: facts.total,
            free_vram_bytes: facts.free,
            driver_version: driver.or_else(system),
            compute_capability: None,
            sm_count: facts.cores.map(|cores| cores as i32),
            warp_size: None,
            pci_bus_id: None,
            supports_cuda: false,
            supports_vulkan,
            supports_metal,
            is_integrated: info.device_type == wgpu::DeviceType::IntegratedGpu,
        });
    }
    out
}

fn detect_cpu_simd() -> Vec<String> {
    let mut feats = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2".into());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma".into());
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            feats.push("f16c".into());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f".into());
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            feats.push("avx512vnni".into());
        }
        if std::arch::is_x86_feature_detected!("avxvnni") {
            feats.push("avxvnni".into());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            feats.push("neon".into());
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            feats.push("dotprod".into());
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            feats.push("fp16".into());
        }
    }
    feats
}

fn strip_verbatim_prefix(path: &str) -> &str {
    path.strip_prefix(r"\\?\").unwrap_or(path)
}

fn bench_temp_io() -> (Option<std::path::PathBuf>, Option<f64>, Option<f64>) {
    let dir = match tempfile::tempdir() {
        Ok(d) => d,
        Err(_) => return (None, None, None),
    };
    let canon_dir = std::fs::canonicalize(dir.path()).ok();
    let path = dir.path().join("cria_io_bench.tmp");
    let size_bytes = 32 * 1024 * 1024usize;
    let buf = vec![0x5Au8; 1024 * 1024];
    {
        let mut f = match File::create(&path) {
            Ok(f) => f,
            Err(_) => return (canon_dir, None, None),
        };
        for _ in 0..32 {
            if f.write_all(&buf).is_err() {
                return (canon_dir, None, None);
            }
        }
        let _ = f.sync_all();
    }

    let mut f = match OpenOptions::new().read(true).open(&path) {
        Ok(f) => f,
        Err(_) => return (canon_dir, None, None),
    };

    // Sequential read benchmark
    let mut read_buf = vec![0u8; 1024 * 1024];
    let t0 = Instant::now();
    let mut total = 0usize;
    while let Ok(n) = f.read(&mut read_buf) {
        if n == 0 {
            break;
        }
        total += n;
    }
    let seq_secs = t0.elapsed().as_secs_f64().max(1e-6);
    let seq_mb_s = (total as f64 / (1024.0 * 1024.0)) / seq_secs;

    // Random 4 KiB read benchmark (1024 reads = 4 MiB)
    let mut page = [0u8; 4096];
    let num_pages = (size_bytes / 4096) as u64;
    let t1 = Instant::now();
    let mut rand_bytes = 0usize;
    for i in 0..1024u64 {
        let idx = (i
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407))
            % num_pages;
        if f.seek(SeekFrom::Start(idx * 4096)).is_ok()
            && let Ok(n) = f.read(&mut page)
        {
            rand_bytes += n;
        }
    }
    let rand_secs = t1.elapsed().as_secs_f64().max(1e-6);
    let rand_mb_s = (rand_bytes as f64 / (1024.0 * 1024.0)) / rand_secs;

    (canon_dir, Some(seq_mb_s), Some(rand_mb_s))
}

#[cfg(test)]
#[test]
fn integrated_gpus_are_the_last_choice_but_can_be_chosen() {
    use GpuApi::{Cuda, Metal, Vulkan};
    let gpu = |index: usize, is_integrated: bool, apis: &[GpuApi]| GpuDeviceInfo {
        index,
        name: String::new(),
        vendor: String::new(),
        vendor_id: 0,
        device_id: None,
        place: None,
        subgroup_lanes: None,
        total_vram_bytes: 0,
        free_vram_bytes: None,
        driver_version: None,
        compute_capability: None,
        sm_count: None,
        warp_size: None,
        pci_bus_id: None,
        supports_cuda: apis.contains(&Cuda),
        supports_vulkan: apis.contains(&Vulkan),
        supports_metal: apis.contains(&Metal),
        is_integrated,
    };
    let probe = |gpus: &[GpuDeviceInfo]| SystemProbe {
        gpus: gpus.to_vec(),
        peer_links: Vec::new(),
        cpu: CpuInfo {
            brand: String::new(),
            physical_cores: 0,
            logical_threads: 0,
            simd_features: Vec::new(),
        },
        total_ram_bytes: 0,
        available_ram_bytes: 0,
        available_commit_bytes: None,
        storage: Vec::new(),
    };
    let first = |gpus: &[GpuDeviceInfo], api| probe(gpus).first_gpu(api).map(|gpu| gpu.index);
    let [shared, amd, nvidia] = [
        gpu(0, true, &[Vulkan]),
        gpu(1, false, &[Vulkan]),
        gpu(2, false, &[Vulkan, Cuda]),
    ];
    let all = [shared, amd, nvidia];
    assert_eq!(first(&all, Vulkan), Some(1));
    assert_eq!(first(&all, Cuda), Some(2));
    assert_eq!(first(&all, Metal), None);
    assert_eq!(first(&all[..1], Vulkan), Some(0));
    assert_eq!(first(&all[..1], Cuda), None);
    let chosen = |api, index| probe(&all).gpu(api, index).map(|gpu| gpu.index);
    assert_eq!(
        [0, 1, 2, 3].map(|i| chosen(Vulkan, i)),
        [Some(0), Some(1), Some(2), None]
    );
    assert_eq!(
        [0, 1, 2, 3].map(|i| chosen(Cuda, i)),
        [None, None, Some(2), None]
    );
    let apple = [gpu(0, true, &[Metal])];
    assert_eq!(first(&apple, Metal), Some(0));
    assert_eq!(first(&apple, Vulkan), None);
}

#[cfg(test)]
#[test]
#[ignore = "requires a Vulkan or Metal GPU"]
fn native_adapter_reports_memory_without_cuda() {
    let adapters = probe_wgpu_devices();
    assert!(!adapters.is_empty());
    for device in adapters {
        eprintln!(
            "{} reports {} bytes, {:?} free",
            device.name, device.total_vram_bytes, device.free_vram_bytes
        );
        assert!(device.total_vram_bytes > 0);
        assert!(
            device
                .free_vram_bytes
                .is_none_or(|free| free <= device.total_vram_bytes)
        );
    }
}

/// What the driver of a GPU reports beyond wgpu's own description.
#[derive(Default)]
struct AdapterFacts {
    /// Bytes of device memory.
    total: u64,
    /// What the system lets a new process use of it.
    free: Option<u64>,
    lanes: Option<(u32, u32)>,
    cores: Option<u32>,
}

fn adapter_facts(adapter: &wgpu::Adapter) -> AdapterFacts {
    // SAFETY: read-only query while the adapter guard keeps the instance/device alive.
    #[cfg(not(target_vendor = "apple"))]
    unsafe {
        if let Some(vk) = adapter.as_hal::<wgpu::hal::api::Vulkan>() {
            let instance = vk.shared_instance().raw_instance();
            let device = vk.raw_physical_device();
            let supported = instance
                .enumerate_device_extension_properties(device)
                .unwrap_or_default()
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
            let mut budget = ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut memory = ash::vk::PhysicalDeviceMemoryProperties2::default();
            if supported {
                memory = memory.push_next(&mut budget);
            }
            instance.get_physical_device_memory_properties2(device, &mut memory);
            let heaps = memory.memory_properties;
            let local: Vec<usize> = (0..heaps.memory_heap_count as usize)
                .filter(|&i| {
                    let flags = heaps.memory_heaps[i].flags;
                    flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .collect();
            let total = local.iter().map(|&i| heaps.memory_heaps[i].size).sum();
            let free = supported.then(|| {
                let left = |&i: &usize| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]);
                local.iter().map(left).sum()
            });
            let info = adapter.get_info();
            return AdapterFacts {
                total,
                free,
                lanes: Some((info.subgroup_min_size, info.subgroup_max_size)),
                cores: None,
            };
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(gpu) = crate::metal::read(adapter) {
        return AdapterFacts {
            total: gpu.limit,
            free: gpu.free,
            lanes: gpu.lanes.map(|lanes| (lanes, lanes)),
            cores: gpu.cores,
        };
    }
    AdapterFacts::default()
}
