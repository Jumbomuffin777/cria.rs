//! 3-Tier Adaptive Expert Cache (Tier-1 VRAM ↔ Tier-2 RAM CPU-SIMD ↔ Tier-3 Async NVMe).
//!
//! When `max_vram_experts_per_layer` is `None` or `>= num_experts`, layers use the zero-overhead
//! `AllVram` grouped MoE fast path (2 GPU dispatches/layer). When constrained, each layer uses a
//! bounded LFU+LRU Tier-1 VRAM cache, a bounded Tier-2 page-aligned host RAM pool executed via
//! native CPU SIMD (`cpu_moe_expert_ffn_mxfp4`), and a background Tier-3 NVMe prefetcher thread
//! overlapped with compute.

use crate::RuntimeError;
use crate::device_memory::upload_buffer;
use cria_kernels::{
    CpuExpert, NvMatrix, cpu_moe_expert_ffn_nvfp4, launch_grouped_moe_down_reduce_nvfp4,
    launch_grouped_moe_gate_up_swiglu_nvfp4,
};
use cria_recipes::QuantFormat;

pub fn validate_experts(bundle: &OcpBundle) -> Result<(), RuntimeError> {
    let model = &bundle.manifest.model_recipe;
    let Some(moe) = &model.moe else { return Ok(()) };
    let h = model.dimensions.hidden_size;
    let m = moe.moe_intermediate_size;
    for l in 0..model.dimensions.num_layers {
        if model.layer_pattern.kind_at(l) == cria_recipes::LayerKind::GqaDense {
            continue;
        }
        let mut format = None;
        for e in 0..moe.num_routed_experts {
            for (key, rows, cols) in [("gate", m, h), ("up", m, h), ("down", h, m)] {
                let name = format!("model.layers.{l}.mlp.experts.{e}.{key}_proj.weight");
                let v = bundle.tensor_view(&name)?;
                let f = v.entry.format;
                let valid = match f {
                    QuantFormat::Mxfp4E2m1 => v.entry.tensor_scale.is_none(),
                    QuantFormat::Nvfp4E2m1 => v
                        .entry
                        .tensor_scale
                        .is_some_and(|s| s.is_finite() && s > 0.0),
                    _ => false,
                };
                if !valid
                    || format.replace(f).is_some_and(|old| old != f)
                    || v.entry.logical_shape != [rows, cols]
                    || v.entry.padded_shape != [rows, cols]
                    || v.entry.block_size != f.block_size()
                    || v.entry.scale_dtype != f.scale_dtype()
                    || !cols.is_multiple_of(f.block_size())
                    || rows == 0
                    || cols == 0
                    || rows.checked_mul(cols) != v.data.len().checked_mul(2)
                    || v.scales.len() != rows * cols / f.block_size()
                    || !v.scales.len().is_multiple_of(4)
                {
                    return Err(RuntimeError::Model(format!(
                        "unsupported or inconsistent expert format/shape {f:?} for {name}"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn append_scales(out: &mut Vec<u8>, tensor: Option<f32>, scales: &[u8]) {
    if let Some(t) = tensor {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(scales);
}

use cria_kernels::{
    cpu_moe_expert_ffn_mxfp4, launch_grouped_moe_down_reduce_mxfp4,
    launch_grouped_moe_gate_up_swiglu_mxfp4,
};
use cria_ocp::OcpBundle;
use cubecl::prelude::*;
use cubecl::server::Handle;
use parking_lot::Mutex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

/// Configuration for the 3-tier routed MoE expert hierarchy.
#[derive(Debug, Clone)]
pub struct TieredExpertConfig {
    /// Max routed experts cached in Tier-1 VRAM per layer (`None` = all resident in VRAM).
    pub max_vram_experts_per_layer: Option<usize>,
    /// Max routed experts cached in Tier-2 RAM per layer (`None` = unlimited warm RAM cache).
    pub max_ram_experts_per_layer: Option<usize>,
    /// Access frequency threshold before promoting a Tier-2/Tier-3 expert into Tier-1 VRAM.
    pub promotion_threshold: u32,
    /// Number of layers ahead to prefetch from Tier-3 NVMe.
    pub prefetch_lookahead: usize,
    /// Experts per layer in VRAM for batched steps, one entry per layer. The others run on the CPU
    /// from mapped memory. Overrides the uniform caps above.
    pub layer_caps: Option<Vec<usize>>,
}

impl Default for TieredExpertConfig {
    fn default() -> Self {
        Self {
            max_vram_experts_per_layer: None,
            max_ram_experts_per_layer: None,
            promotion_threshold: 2,
            prefetch_lookahead: 1,
            layer_caps: None,
        }
    }
}

/// Live atomic telemetry counters for the 3-tier expert cache.
#[derive(Debug, Default)]
pub struct ExpertCacheTelemetry {
    pub tier1_hits: AtomicU64,
    pub tier2_cpu_hits: AtomicU64,
    pub tier3_nvme_misses: AtomicU64,
    pub prefetch_hits: AtomicU64,
    pub promotions: AtomicU64,
    pub evictions: AtomicU64,
    pub vram_resident_experts: AtomicU64,
    pub ram_resident_experts: AtomicU64,
}

/// Snapshot of [`ExpertCacheTelemetry`] for reporting and assertions.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertCacheSnapshot {
    pub tier1_hits: u64,
    pub tier2_cpu_hits: u64,
    pub tier3_nvme_misses: u64,
    pub prefetch_hits: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub vram_resident_experts: u64,
    pub ram_resident_experts: u64,
}

impl ExpertCacheSnapshot {
    pub fn total_lookups(&self) -> u64 {
        self.tier1_hits + self.tier2_cpu_hits + self.prefetch_hits + self.tier3_nvme_misses
    }

    pub fn hot_hit_rate(&self) -> f64 {
        let total = self.total_lookups();
        if total == 0 {
            1.0
        } else {
            (self.tier1_hits + self.tier2_cpu_hits + self.prefetch_hits) as f64 / total as f64
        }
    }
}

impl ExpertCacheTelemetry {
    pub fn snapshot(&self) -> ExpertCacheSnapshot {
        ExpertCacheSnapshot {
            tier1_hits: self.tier1_hits.load(Ordering::Relaxed),
            tier2_cpu_hits: self.tier2_cpu_hits.load(Ordering::Relaxed),
            tier3_nvme_misses: self.tier3_nvme_misses.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            vram_resident_experts: self.vram_resident_experts.load(Ordering::Relaxed),
            ram_resident_experts: self.ram_resident_experts.load(Ordering::Relaxed),
        }
    }
}

/// Contiguous host-RAM buffer holding one `(layer, expert)` MXFP4 slice (`gate`, `up`, `down`).
pub struct RamExpertPayload {
    tensor_scales: [Option<f32>; 3],
    buf: Vec<u8>,
    gate_data: Range<usize>,
    gate_scales: Range<usize>,
    up_data: Range<usize>,
    up_scales: Range<usize>,
    down_data: Range<usize>,
    down_scales: Range<usize>,
}

impl RamExpertPayload {
    pub fn gate_data(&self) -> &[u8] {
        &self.buf[self.gate_data.clone()]
    }
    pub fn gate_scales(&self) -> &[u8] {
        &self.buf[self.gate_scales.clone()]
    }
    pub fn up_data(&self) -> &[u8] {
        &self.buf[self.up_data.clone()]
    }
    pub fn up_scales(&self) -> &[u8] {
        &self.buf[self.up_scales.clone()]
    }
    pub fn down_data(&self) -> &[u8] {
        &self.buf[self.down_data.clone()]
    }
    pub fn down_scales(&self) -> &[u8] {
        &self.buf[self.down_scales.clone()]
    }

    pub fn load_from_bundle(
        bundle: &OcpBundle,
        shard_files: &mut HashMap<u32, File>,
        layer: usize,
        expert: usize,
    ) -> Result<Self, RuntimeError> {
        let g_name = format!("model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight");
        let u_name = format!("model.layers.{layer}.mlp.experts.{expert}.up_proj.weight");
        let d_name = format!("model.layers.{layer}.mlp.experts.{expert}.down_proj.weight");
        let slice_id = format!("L{layer}.E{expert}");

        // Fast path: single contiguous 4 KiB-aligned shard read via ExpertSliceEntry.
        if let Some((slice_entry, _)) = bundle.expert_slice(&slice_id)
            && let Some(shard_meta) = bundle.manifest.shards.get(slice_entry.shard as usize)
        {
            let gv = bundle.tensor_view(&g_name)?;
            let uv = bundle.tensor_view(&u_name)?;
            let dv = bundle.tensor_view(&d_name)?;
            if gv.entry.shard == slice_entry.shard
                && uv.entry.shard == slice_entry.shard
                && dv.entry.shard == slice_entry.shard
            {
                let base = slice_entry.offset;
                let file = match shard_files.get_mut(&slice_entry.shard) {
                    Some(f) => f,
                    None => {
                        let f = File::open(bundle.root.join(&shard_meta.path))
                            .map_err(|e| RuntimeError::Model(format!("open shard failed: {e}")))?;
                        shard_files.insert(slice_entry.shard, f);
                        shard_files.get_mut(&slice_entry.shard).unwrap()
                    }
                };
                let mut buf = vec![0u8; slice_entry.byte_len as usize];
                file.seek(SeekFrom::Start(base))
                    .and_then(|_| file.read_exact(&mut buf))
                    .map_err(|e| RuntimeError::Model(format!("NVMe expert read failed: {e}")))?;

                let rel = |off: u64, len: u64| -> Range<usize> {
                    let s = (off - base) as usize;
                    s..s + len as usize
                };
                return Ok(Self {
                    tensor_scales: [
                        gv.entry.tensor_scale,
                        uv.entry.tensor_scale,
                        dv.entry.tensor_scale,
                    ],
                    buf,
                    gate_data: rel(gv.entry.data_offset, gv.entry.data_len),
                    gate_scales: rel(gv.entry.scale_offset, gv.entry.scale_len),
                    up_data: rel(uv.entry.data_offset, uv.entry.data_len),
                    up_scales: rel(uv.entry.scale_offset, uv.entry.scale_len),
                    down_data: rel(dv.entry.data_offset, dv.entry.data_len),
                    down_scales: rel(dv.entry.scale_offset, dv.entry.scale_len),
                });
            }
        }

        // Fallback: pack from mmap tensor views into one contiguous payload.
        let gv = bundle.tensor_view(&g_name)?;
        let uv = bundle.tensor_view(&u_name)?;
        let dv = bundle.tensor_view(&d_name)?;
        let mut buf = Vec::with_capacity(
            gv.data.len()
                + gv.scales.len()
                + uv.data.len()
                + uv.scales.len()
                + dv.data.len()
                + dv.scales.len(),
        );
        let mut push = |bytes: &[u8]| -> Range<usize> {
            let s = buf.len();
            buf.extend_from_slice(bytes);
            s..buf.len()
        };
        let gate_data = push(gv.data);
        let gate_scales = push(gv.scales);
        let up_data = push(uv.data);
        let up_scales = push(uv.scales);
        let down_data = push(dv.data);
        let down_scales = push(dv.scales);
        Ok(Self {
            tensor_scales: [
                gv.entry.tensor_scale,
                uv.entry.tensor_scale,
                dv.entry.tensor_scale,
            ],
            buf,
            gate_data,
            gate_scales,
            up_data,
            up_scales,
            down_data,
            down_scales,
        })
    }
}

enum PrefetchMsg {
    Prefetch { layer: usize, expert: usize },
    Shutdown,
}

const MAX_PREFETCH_QUEUE_READY: usize = 64;

type PrefetchReadyMap = Arc<Mutex<HashMap<(usize, usize), Arc<RamExpertPayload>>>>;

/// Background Tier-3 NVMe expert prefetcher overlapped with GPU/CPU compute.
pub struct NvmeExpertPrefetcher {
    bundle: Arc<OcpBundle>,
    tx: Option<Sender<PrefetchMsg>>,
    ready: PrefetchReadyMap,
    worker: Option<JoinHandle<()>>,
}

impl NvmeExpertPrefetcher {
    pub fn new(bundle: Arc<OcpBundle>) -> Self {
        let (tx, rx) = mpsc::channel::<PrefetchMsg>();
        let ready: PrefetchReadyMap = Arc::new(Mutex::new(HashMap::new()));
        let worker_bundle = Arc::clone(&bundle);
        let worker_ready = Arc::clone(&ready);

        let worker = thread::Builder::new()
            .name("cria-nvme-prefetch".into())
            .spawn(move || {
                let mut shard_files: HashMap<u32, File> = HashMap::new();
                while let Ok(msg) = rx.recv() {
                    match msg {
                        PrefetchMsg::Shutdown => break,
                        PrefetchMsg::Prefetch { layer, expert } => {
                            {
                                let guard = worker_ready.lock();
                                if guard.contains_key(&(layer, expert))
                                    || guard.len() >= MAX_PREFETCH_QUEUE_READY
                                {
                                    continue;
                                }
                            }
                            if let Ok(payload) = RamExpertPayload::load_from_bundle(
                                &worker_bundle,
                                &mut shard_files,
                                layer,
                                expert,
                            ) {
                                let mut guard = worker_ready.lock();
                                if guard.len() < MAX_PREFETCH_QUEUE_READY {
                                    guard.insert((layer, expert), Arc::new(payload));
                                }
                            }
                        }
                    }
                }
            })
            .ok();

        Self {
            bundle,
            tx: Some(tx),
            ready,
            worker,
        }
    }

    pub fn prefetch_experts(&self, layer: usize, expert_ids: &[usize]) {
        if let Some(ref tx) = self.tx {
            for &expert in expert_ids {
                let _ = tx.send(PrefetchMsg::Prefetch { layer, expert });
            }
        }
    }

    /// Take an already-prefetched payload if ready, otherwise read synchronously from NVMe.
    /// Returns `(payload, was_prefetch_hit)`.
    pub fn take_or_load_sync(
        &self,
        layer: usize,
        expert: usize,
    ) -> Result<(Arc<RamExpertPayload>, bool), RuntimeError> {
        if let Some(hit) = self.ready.lock().remove(&(layer, expert)) {
            return Ok((hit, true));
        }
        let mut shard_files = HashMap::new();
        let payload =
            RamExpertPayload::load_from_bundle(&self.bundle, &mut shard_files, layer, expert)?;
        Ok((Arc::new(payload), false))
    }
}

impl Drop for NvmeExpertPrefetcher {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(PrefetchMsg::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Clone)]
struct GpuResidentExpert {
    nv: bool,
    gate_data: Handle,
    gate_scales: Handle,
    up_data: Handle,
    up_scales: Handle,
    down_data: Handle,
    down_scales: Handle,
}

impl GpuResidentExpert {
    fn upload(client: &Client, payload: &RamExpertPayload) -> Self {
        let scale_plane = |idx: usize, scales: &[u8]| {
            let mut out = Vec::new();
            append_scales(&mut out, payload.tensor_scales[idx], scales);
            upload_padded_u32(client, &out)
        };
        Self {
            nv: payload.tensor_scales[0].is_some(),
            gate_data: upload_padded_u32(client, payload.gate_data()),
            gate_scales: scale_plane(0, payload.gate_scales()),
            up_data: upload_padded_u32(client, payload.up_data()),
            up_scales: scale_plane(1, payload.up_scales()),
            down_data: upload_padded_u32(client, payload.down_data()),
            down_scales: scale_plane(2, payload.down_scales()),
        }
    }
}

/// Fast-path all-VRAM grouped MoE stack (2 GPU dispatches per layer).
pub struct GpuExpertStack {
    pub num_experts: usize,
    pub hidden: usize,
    pub moe_inter: usize,
    nv: bool,
    gate_data: Handle,
    gate_scales: Handle,
    up_data: Handle,
    up_scales: Handle,
    down_data: Handle,
    down_scales: Handle,
}

impl GpuExpertStack {
    pub fn upload_layer(
        client: &Client,
        bundle: &OcpBundle,
        layer: &str,
        experts: std::ops::Range<usize>,
        hidden: usize,
        moe_inter: usize,
    ) -> Result<Self, RuntimeError> {
        // Every plane becomes one buffer holding all experts. NVFP4 scales start with their
        // expert's tensor-wide factor.
        let mut nv = false;
        let mut planes = |key: &str| -> Result<[Handle; 2], RuntimeError> {
            let views = experts
                .clone()
                .map(|e| {
                    let name = format!("{layer}.mlp.experts.{e}.{key}_proj.weight");
                    bundle.tensor_view(&name)
                })
                .collect::<Result<Vec<_>, _>>()?;
            nv |= views.iter().any(|v| v.entry.tensor_scale.is_some());
            let factors: Vec<_> = views
                .iter()
                .map(|v| v.entry.tensor_scale.map(f32::to_le_bytes))
                .collect();
            let data: Vec<_> = views.iter().map(|v| v.data).collect();
            let scales: Vec<&[u8]> = views
                .iter()
                .zip(&factors)
                .flat_map(|(v, f)| f.as_ref().map(|f| &f[..]).into_iter().chain([v.scales]))
                .collect();
            Ok([upload_parts(client, &data), upload_parts(client, &scales)])
        };
        let [gate_data, gate_scales] = planes("gate")?;
        let [up_data, up_scales] = planes("up")?;
        let [down_data, down_scales] = planes("down")?;
        Ok(Self {
            nv,
            num_experts: experts.len(),
            hidden,
            moe_inter,
            gate_data,
            gate_scales,
            up_data,
            up_scales,
            down_data,
            down_scales,
        })
    }

    pub fn forward(
        &self,
        client: &Client,
        x: &[f32],
        expert_ids: &[u32],
        expert_weights: &[f32],
    ) -> Result<Vec<f32>, RuntimeError> {
        let top_k = expert_ids.len();
        let x_h = client.create_from_slice(bytemuck::cast_slice(x));
        let ids_h = client.create_from_slice(bytemuck::cast_slice(expert_ids));
        let wts_h = client.create_from_slice(bytemuck::cast_slice(expert_weights));
        read_f32_handle(
            client,
            self.forward_device(client, x_h, ids_h, wts_h, top_k),
        )
    }

    /// Device planes for batched steps.
    pub(crate) fn planes(&self) -> cria_kernels::batch::moe::ExpertPlanes {
        let pair = |data: &Handle, scales: &Handle| [data.clone(), scales.clone()];
        cria_kernels::batch::moe::ExpertPlanes {
            gate: pair(&self.gate_data, &self.gate_scales),
            up: pair(&self.up_data, &self.up_scales),
            down: pair(&self.down_data, &self.down_scales),
            count: self.num_experts,
            nv: self.nv,
            hidden: self.hidden,
            inner: self.moe_inter,
        }
    }

    pub(crate) fn forward_device(
        &self,
        client: &Client,
        x_h: Handle,
        ids_h: Handle,
        wts_h: Handle,
        top_k: usize,
    ) -> Handle {
        let act_h = client.empty(top_k * self.moe_inter * 4);
        let out_h = client.empty(self.hidden * 4);

        (if self.nv {
            launch_grouped_moe_gate_up_swiglu_nvfp4
        } else {
            launch_grouped_moe_gate_up_swiglu_mxfp4
        })(
            client,
            x_h,
            ids_h.clone(),
            self.gate_data.clone(),
            self.gate_scales.clone(),
            self.up_data.clone(),
            self.up_scales.clone(),
            act_h.clone(),
            self.num_experts,
            self.moe_inter,
            self.hidden,
            top_k,
        );
        (if self.nv {
            launch_grouped_moe_down_reduce_nvfp4
        } else {
            launch_grouped_moe_down_reduce_mxfp4
        })(
            client,
            act_h,
            ids_h,
            wts_h,
            self.down_data.clone(),
            self.down_scales.clone(),
            out_h.clone(),
            self.num_experts,
            self.hidden,
            self.moe_inter,
            top_k,
        );
        out_h
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ExpertAccessMeta {
    freq: u32,
    last_tick: u64,
}

impl ExpertAccessMeta {
    #[inline]
    fn score(self) -> u64 {
        (self.freq as u64) * 1024 + (self.last_tick & 0x3FF)
    }
}

pub(crate) struct TieredLayerState {
    layer: usize,
    hidden: usize,
    moe_inter: usize,
    max_vram: usize,
    max_ram: Option<usize>,
    promotion_threshold: u32,
    tick: u64,
    vram_slots: HashMap<usize, GpuResidentExpert>,
    ram_slots: HashMap<usize, Arc<RamExpertPayload>>,
    stats: Vec<ExpertAccessMeta>,
}

/// Per-layer MoE expert storage: either all-VRAM fast path or 3-tier adaptive cache.
pub(crate) enum TieredLayerExperts {
    AllVram(Box<GpuExpertStack>),
    Tiered(Mutex<TieredLayerState>),
    /// Room for some experts, managed by the batch engine. It starts with the first ones.
    Partial(Box<GpuExpertStack>),
}

/// View an expert in mapped memory. The system's file cache decides whether that is RAM or disk.
pub(crate) fn host_expert(
    bundle: &OcpBundle,
    layer: usize,
    expert: usize,
) -> Result<CpuExpert<'_>, RuntimeError> {
    let mut views = Vec::with_capacity(3);
    for key in ["gate", "up", "down"] {
        let name = format!("model.layers.{layer}.mlp.experts.{expert}.{key}_proj.weight");
        views.push(bundle.tensor_view(&name)?);
    }
    Ok(if views[0].entry.tensor_scale.is_some() {
        CpuExpert::Nvfp4(std::array::from_fn(|i| NvMatrix {
            data: views[i].data,
            scales: views[i].scales,
            tensor_scale: views[i].entry.tensor_scale.unwrap_or(1.0),
        }))
    } else {
        CpuExpert::Mxfp4(std::array::from_fn(|i| (views[i].data, views[i].scales)))
    })
}

impl TieredLayerExperts {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        client: &Client,
        bundle: &OcpBundle,
        layer: usize,
        num_experts: usize,
        hidden: usize,
        moe_inter: usize,
        cfg: &TieredExpertConfig,
        telemetry: &ExpertCacheTelemetry,
    ) -> Result<Self, RuntimeError> {
        // A partial stack needs room for at least one expert.
        let layer_cap = cfg.layer_caps.as_ref().map(|caps| caps[layer].max(1));
        let name = format!("model.layers.{layer}");
        let use_all_vram = layer_cap
            .or(cfg.max_vram_experts_per_layer)
            .is_none_or(|cap| cap >= num_experts);
        if use_all_vram {
            let stack = GpuExpertStack::upload_layer(
                client,
                bundle,
                &name,
                0..num_experts,
                hidden,
                moe_inter,
            )?;
            telemetry
                .vram_resident_experts
                .fetch_add(num_experts as u64, Ordering::Relaxed);
            return Ok(Self::AllVram(Box::new(stack)));
        }
        if let Some(cap) = layer_cap {
            let stack =
                GpuExpertStack::upload_layer(client, bundle, &name, 0..cap, hidden, moe_inter)?;
            telemetry
                .vram_resident_experts
                .fetch_add(cap as u64, Ordering::Relaxed);
            return Ok(Self::Partial(Box::new(stack)));
        }

        let max_vram = cfg.max_vram_experts_per_layer.unwrap_or(0);
        let state = TieredLayerState {
            layer,
            hidden,
            moe_inter,
            max_vram,
            max_ram: cfg.max_ram_experts_per_layer,
            promotion_threshold: cfg.promotion_threshold.max(1),
            tick: 0,
            vram_slots: HashMap::with_capacity(max_vram),
            ram_slots: HashMap::new(),
            stats: vec![ExpertAccessMeta::default(); num_experts],
        };
        Ok(Self::Tiered(Mutex::new(state)))
    }

    /// Return predicted cold experts worth prefetching from Tier-3 NVMe for this layer.
    pub fn predicted_prefetch_ids(&self, top_k: usize) -> Vec<usize> {
        let Self::Tiered(mu) = self else {
            return Vec::new();
        };
        let state = mu.lock();
        let mut candidates: Vec<(usize, u64)> = state
            .stats
            .iter()
            .enumerate()
            .filter(|(e, meta)| {
                meta.freq > 0
                    && !state.vram_slots.contains_key(e)
                    && !state.ram_slots.contains_key(e)
            })
            .map(|(e, meta)| (e, meta.score()))
            .collect();
        candidates.sort_by_key(|a| std::cmp::Reverse(a.1));
        candidates.truncate(top_k);
        candidates.into_iter().map(|(e, _)| e).collect()
    }

    pub fn vram_count(&self) -> usize {
        match self {
            Self::AllVram(s) | Self::Partial(s) => s.num_experts,
            Self::Tiered(mu) => mu.lock().vram_slots.len(),
        }
    }

    pub fn ram_count(&self) -> usize {
        match self {
            Self::AllVram(_) | Self::Partial(_) => 0,
            Self::Tiered(mu) => mu.lock().ram_slots.len(),
        }
    }

    pub fn forward(
        &self,
        client: &Client,
        x: &[f32],
        expert_ids: &[u32],
        expert_weights: &[f32],
        prefetcher: Option<&NvmeExpertPrefetcher>,
        telemetry: &ExpertCacheTelemetry,
    ) -> Result<Vec<f32>, RuntimeError> {
        match self {
            Self::AllVram(stack) => {
                telemetry
                    .tier1_hits
                    .fetch_add(expert_ids.len() as u64, Ordering::Relaxed);
                stack.forward(client, x, expert_ids, expert_weights)
            }
            Self::Partial(_) => Err(RuntimeError::Model(
                "this expert placement only supports batched steps".into(),
            )),
            Self::Tiered(mu) => {
                let mut state = mu.lock();
                let hidden = state.hidden;
                let moe_inter = state.moe_inter;
                let layer = state.layer;

                let mut vram_hits: Vec<(usize, f32, GpuResidentExpert)> = Vec::new();
                let mut cpu_work: Vec<(usize, f32, Arc<RamExpertPayload>)> = Vec::new();

                for (&eid_u32, &ew) in expert_ids.iter().zip(expert_weights.iter()) {
                    let e = eid_u32 as usize;
                    state.tick += 1;
                    let tick = state.tick;
                    // Periodic half-life decay so stale experts cool down cleanly.
                    if tick.is_multiple_of(256) {
                        for m in &mut state.stats {
                            m.freq >>= 1;
                        }
                    }
                    state.stats[e].freq = state.stats[e].freq.saturating_add(1);
                    state.stats[e].last_tick = tick;

                    if let Some(gpu_exp) = state.vram_slots.get(&e) {
                        telemetry.tier1_hits.fetch_add(1, Ordering::Relaxed);
                        vram_hits.push((e, ew, gpu_exp.clone()));
                    } else if let Some(ram_exp) = state.ram_slots.get(&e) {
                        telemetry.tier2_cpu_hits.fetch_add(1, Ordering::Relaxed);
                        cpu_work.push((e, ew, Arc::clone(ram_exp)));
                    } else {
                        let pf = prefetcher.ok_or_else(|| {
                            RuntimeError::Model("missing NVMe prefetcher for Tier-3 miss".into())
                        })?;
                        let (payload, was_prefetch_hit) = pf.take_or_load_sync(layer, e)?;
                        if was_prefetch_hit {
                            telemetry.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        } else {
                            telemetry.tier3_nvme_misses.fetch_add(1, Ordering::Relaxed);
                        }
                        if state.max_ram != Some(0) {
                            if let Some(cap) = state.max_ram
                                && state.ram_slots.len() >= cap
                                && let Some((&victim, _)) = state
                                    .ram_slots
                                    .iter()
                                    .min_by_key(|(id, _)| state.stats[**id].score())
                            {
                                state.ram_slots.remove(&victim);
                                telemetry.evictions.fetch_add(1, Ordering::Relaxed);
                                telemetry
                                    .ram_resident_experts
                                    .fetch_sub(1, Ordering::Relaxed);
                            }
                            if state.ram_slots.insert(e, Arc::clone(&payload)).is_none() {
                                telemetry
                                    .ram_resident_experts
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        cpu_work.push((e, ew, payload));
                    }
                }

                // 1. Launch Tier-1 VRAM experts asynchronously first (no sync yet!).
                let mut gpu_out_handles = Vec::with_capacity(vram_hits.len());
                if !vram_hits.is_empty() {
                    let x_h = client.create_from_slice(bytemuck::cast_slice(x));
                    let zero_id_h = client.create_from_slice(bytemuck::cast_slice(&[0u32]));
                    for (_, ew, gpu_exp) in &vram_hits {
                        let wt_h = client.create_from_slice(bytemuck::cast_slice(&[*ew]));
                        let act_h = client.empty(moe_inter * 4);
                        let out_h = client.empty(hidden * 4);
                        (if gpu_exp.nv {
                            launch_grouped_moe_gate_up_swiglu_nvfp4
                        } else {
                            launch_grouped_moe_gate_up_swiglu_mxfp4
                        })(
                            client,
                            x_h.clone(),
                            zero_id_h.clone(),
                            gpu_exp.gate_data.clone(),
                            gpu_exp.gate_scales.clone(),
                            gpu_exp.up_data.clone(),
                            gpu_exp.up_scales.clone(),
                            act_h.clone(),
                            1,
                            moe_inter,
                            hidden,
                            1,
                        );
                        (if gpu_exp.nv {
                            launch_grouped_moe_down_reduce_nvfp4
                        } else {
                            launch_grouped_moe_down_reduce_mxfp4
                        })(
                            client,
                            act_h,
                            zero_id_h.clone(),
                            wt_h,
                            gpu_exp.down_data.clone(),
                            gpu_exp.down_scales.clone(),
                            out_h.clone(),
                            1,
                            hidden,
                            moe_inter,
                            1,
                        );
                        gpu_out_handles.push(out_h);
                    }
                }

                // 2. Concurrently execute Tier-2/Tier-3 experts via native CPU SIMD overflow!
                let mut ffn_delta = vec![0.0f32; hidden];
                for (_, ew, payload) in &cpu_work {
                    if let [Some(g), Some(u), Some(d)] = payload.tensor_scales {
                        cpu_moe_expert_ffn_nvfp4(
                            x,
                            [
                                NvMatrix {
                                    data: payload.gate_data(),
                                    scales: payload.gate_scales(),
                                    tensor_scale: g,
                                },
                                NvMatrix {
                                    data: payload.up_data(),
                                    scales: payload.up_scales(),
                                    tensor_scale: u,
                                },
                                NvMatrix {
                                    data: payload.down_data(),
                                    scales: payload.down_scales(),
                                    tensor_scale: d,
                                },
                            ],
                            moe_inter,
                            *ew,
                            &mut ffn_delta,
                        );
                        continue;
                    }
                    cpu_moe_expert_ffn_mxfp4(
                        x,
                        payload.gate_data(),
                        payload.gate_scales(),
                        payload.up_data(),
                        payload.up_scales(),
                        payload.down_data(),
                        payload.down_scales(),
                        hidden,
                        moe_inter,
                        *ew,
                        &mut ffn_delta,
                    );
                }

                // 3. Collect async GPU outputs and accumulate into ffn_delta.
                for out_h in gpu_out_handles {
                    let partial = read_f32_handle(client, out_h)?;
                    for (dst, src) in ffn_delta.iter_mut().zip(partial.iter()) {
                        *dst += *src;
                    }
                }

                // 4. Adaptive promotion of hot Tier-2/Tier-3 experts into Tier-1 VRAM.
                if state.max_vram > 0 {
                    for (e, _, payload) in cpu_work {
                        let cand_meta = state.stats[e];
                        if cand_meta.freq < state.promotion_threshold
                            || state.vram_slots.contains_key(&e)
                        {
                            continue;
                        }
                        if state.vram_slots.len() < state.max_vram {
                            let gpu_exp = GpuResidentExpert::upload(client, &payload);
                            state.vram_slots.insert(e, gpu_exp);
                            telemetry.promotions.fetch_add(1, Ordering::Relaxed);
                            telemetry
                                .vram_resident_experts
                                .fetch_add(1, Ordering::Relaxed);
                        } else if let Some((&victim, _)) = state
                            .vram_slots
                            .iter()
                            .min_by_key(|(id, _)| state.stats[**id].score())
                            && cand_meta.score() > state.stats[victim].score()
                        {
                            state.vram_slots.remove(&victim);
                            let gpu_exp = GpuResidentExpert::upload(client, &payload);
                            state.vram_slots.insert(e, gpu_exp);
                            telemetry.promotions.fetch_add(1, Ordering::Relaxed);
                            telemetry.evictions.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }

                Ok(ffn_delta)
            }
        }
    }
}

pub(crate) fn upload_padded_u32(client: &Client, bytes: &[u8]) -> Handle {
    upload_parts(client, &[bytes])
}

/// Upload the concatenation of `parts`, padded to whole `u32` words. Mapped weights are read by
/// several threads at once and copied only once on the host.
pub(crate) fn upload_parts(client: &Client, parts: &[&[u8]]) -> Handle {
    const PIECE: usize = 1 << 20;
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = upload_buffer(len.next_multiple_of(4));
    let mut rest = &mut out[..];
    let mut pieces = Vec::new();
    for part in parts {
        let (head, tail) = rest.split_at_mut(part.len());
        pieces.extend(head.chunks_mut(PIECE).zip(part.chunks(PIECE)));
        rest = tail;
    }
    if len > PIECE {
        pieces
            .into_par_iter()
            .for_each(|(to, from)| to.copy_from_slice(from));
    } else {
        pieces
            .into_iter()
            .for_each(|(to, from)| to.copy_from_slice(from));
    }
    client.create(out)
}

pub(crate) fn read_f32_handle(client: &Client, handle: Handle) -> Result<Vec<f32>, RuntimeError> {
    crate::recording::ignore_other_recordings();
    let bytes = client
        .read_one(handle)
        .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
}
