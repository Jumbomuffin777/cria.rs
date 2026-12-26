//! Asymmetric multi-GPU & 3-tier memory execution planner.

use crate::batch::{
    BatchMemory, BatchShape, KvFormat, batch_memory, draft_outputs, layer_caps, slot_state_bytes,
};
use crate::{PlannerError, SystemProbe};
use cria_ocp::Manifest;
use cria_recipes::{
    Engine, HardwareRecipe, LayerKind, ModelRecipe, QuantFormat, QuantRecipe, TierHint,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct TopologyGpu {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub total_vram_bytes: u64,
    /// Memory that no program uses right now. Unknown for simulated devices.
    pub free_vram_bytes: Option<u64>,
    pub supports_cuda: bool,
    pub supports_vulkan: bool,
    /// Its memory is a part of the RAM.
    pub shares_ram: bool,
}

/// Commit that stays free for the engine's own host memory and for other programs. A single compiler
/// can ask for this much, and gets an error if nothing is left.
const COMMIT_RESERVE: u64 = 8 << 30;

#[derive(Debug, Clone)]
pub struct MemoryTopology {
    pub gpus: Vec<TopologyGpu>,
    pub total_ram_bytes: u64,
    /// Memory that the system can still promise. On Windows VRAM takes from it, too.
    pub available_commit_bytes: Option<u64>,
    pub interconnect_gbps: f64,
    pub has_p2p: bool,
}

impl MemoryTopology {
    pub fn from_probe(probe: &SystemProbe) -> Self {
        let has_p2p = probe.peer_links.iter().any(|l| l.p2p_accessible);
        let interconnect_gbps = if has_p2p { 64.0 } else { 16.0 };
        let gpus = probe
            .gpus
            .iter()
            .map(|g| TopologyGpu {
                index: g.index,
                name: g.name.clone(),
                vendor: g.vendor.clone(),
                total_vram_bytes: g.total_vram_bytes,
                free_vram_bytes: g.free_vram_bytes,
                supports_cuda: g.supports_cuda,
                supports_vulkan: g.supports_vulkan,
                shares_ram: g.is_integrated,
            })
            .collect();
        Self {
            gpus,
            total_ram_bytes: probe.total_ram_bytes,
            available_commit_bytes: probe.available_commit_bytes,
            interconnect_gbps,
            has_p2p,
        }
    }

    pub fn from_simulated_vram(vram_bytes: &[u64], ram_bytes: u64, interconnect_gbps: f64) -> Self {
        let gpus = vram_bytes
            .iter()
            .enumerate()
            .map(|(i, &bytes)| TopologyGpu {
                index: i,
                name: format!(
                    "Simulated GPU {i} ({:.1} GiB)",
                    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
                vendor: "simulated".into(),
                total_vram_bytes: bytes,
                free_vram_bytes: None,
                supports_cuda: true,
                supports_vulkan: true,
                shares_ram: false,
            })
            .collect();
        Self {
            gpus,
            total_ram_bytes: ram_bytes,
            available_commit_bytes: None,
            interconnect_gbps,
            has_p2p: interconnect_gbps >= 50.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlanRequest {
    pub context_len: usize,
    pub slots: usize,
    /// None is the runtime default, exact F32.
    pub kv_cache_dtype: Option<QuantFormat>,
    pub int8_kv: bool,
    pub checkpoint_budget_bytes: usize,
    /// Tokens per batched step. Qwen4 runs batched on one device unless this is zero.
    pub batch_rows: usize,
    /// Drafted tokens per slot and step.
    pub drafts: usize,
    /// Keep the checkpoint's draft layer on the device in batched mode.
    pub draft_layer: bool,
    /// Tokens that all slots share in batched mode. Every slot can fill its context by default.
    pub kv_tokens: Option<usize>,
    /// Most VRAM to use per device. It never takes more than what is free.
    pub vram_budget_override: Option<u64>,
    pub ram_budget_override: Option<u64>,
}

impl Default for PlanRequest {
    fn default() -> Self {
        Self {
            context_len: 32768,
            slots: 4,
            kv_cache_dtype: None,
            int8_kv: false,
            checkpoint_budget_bytes: cria_recipes::DEFAULT_CHECKPOINT_BYTES,
            batch_rows: 64,
            drafts: 0,
            draft_layer: false,
            kv_tokens: None,
            vram_budget_override: None,
            ram_budget_override: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParallelismStrategy {
    SingleGpu,
    PipelineParallel,
    ExpertParallel,
    PipelineAndExpertParallel,
    TensorParallel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAllocation {
    pub gpu_index: usize,
    pub name: String,
    pub total_vram_bytes: u64,
    /// Free memory when the plan was made, if known.
    #[serde(default)]
    pub free_vram_bytes: Option<u64>,
    pub usable_vram_bytes: u64,
    pub weight_share_ratio: f64,
    pub assigned_layers: Vec<usize>,
    pub core_weights_bytes: u64,
    /// Sequence state in this GPU's memory.
    pub kv_and_state_bytes: u64,
    pub hot_expert_cache_bytes: u64,
    pub hot_experts_resident: usize,
    pub total_routed_experts_assigned: usize,
    /// Experts per layer in VRAM for batched steps. Empty when every expert fits.
    #[serde(default)]
    pub layer_expert_caps: Vec<usize>,
    pub headroom_bytes: i64,
}

/// Capacities and memory of the batch engine.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BatchPlan {
    pub shape: BatchShape,
    pub memory: BatchMemory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierSummary {
    pub tier1_vram_bytes: u64,
    pub tier2_ram_bytes: u64,
    pub tier3_nvme_bytes: u64,
    pub ple_bytes: u64,
    pub ple_tier: TierHint,
    pub core_gpu_weights_bytes: u64,
    pub routed_experts_total_bytes: u64,
    pub kv_and_deltanet_state_bytes: u64,
    pub checkpoint_budget_bytes: u64,
    /// Sequence state held in VRAM: attention caches, recurrent state and its snapshots.
    pub device_kv_bytes: u64,
    pub auxiliary_bytes: u64,
    pub ram_expert_bytes: u64,
    pub total_model_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub model_id: String,
    pub context_len: usize,
    pub slots: usize,
    pub kv_format: String,
    pub checkpoint_limit: usize,
    pub quant_id: String,
    pub parallelism: ParallelismStrategy,
    pub collective_transport: String,
    pub gpus: Vec<GpuAllocation>,
    pub tiers: TierSummary,
    pub fits_core_in_vram: bool,
    /// Set when the model runs in batched steps.
    #[serde(default)]
    pub batch: Option<BatchPlan>,
    pub warnings: Vec<String>,
}

/// Build a static placement plan for symmetric or asymmetric multi-GPU + 3-tier memory rigs.
pub fn build_plan(
    model: &ModelRecipe,
    quant: &QuantRecipe,
    hw: &HardwareRecipe,
    topo: &MemoryTopology,
    req: &PlanRequest,
    manifest: Option<&Manifest>,
) -> Result<ExecutionPlan, PlannerError> {
    if topo.gpus.is_empty() {
        return Err(PlannerError::NoDevices);
    }

    if req.slots == 0
        || req.context_len == 0
        || req.context_len > model.dimensions.max_position_embeddings
    {
        return Err(PlannerError::InvalidRequest(
            "invalid slots or context length".into(),
        ));
    }
    if let Some(m) = manifest
        && (m.model_recipe.meta.id != model.meta.id || m.quant_recipe.meta.id != quant.meta.id)
    {
        return Err(PlannerError::InvalidRequest(
            "bundle and recipes disagree".into(),
        ));
    }
    let num_layers = model.dimensions.num_layers;
    let mut per_layer_core = vec![0u64; num_layers];
    let mut per_layer_experts = vec![0u64; num_layers];
    let mut shared_non_layer_bytes = 0u64;
    let mut ple_bytes = 0u64;
    let mut auxiliary_bytes = 0;
    let embed = model.tensor_name("embed", "model.embed_tokens.weight", None, None);
    let engine = model.engine();
    let batched = engine != Engine::Sequential && topo.gpus.len() == 1 && req.batch_rows > 0;
    if engine == Engine::Blocks && !batched {
        return Err(PlannerError::InvalidRequest(format!(
            "{} models run in batched steps on one device",
            model.meta.family
        )));
    }
    let draft_layer = batched && req.draft_layer;
    let mapped_only = |name: &str| {
        name.starts_with("model.visual.")
            || (name.starts_with("mtp.") && !draft_layer)
            || (!model.dimensions.tie_word_embeddings && name == embed)
    };
    let mut ple_tier_hint = TierHint::RamOrNvme;
    // The block engine keeps every expert on the device, so they count like all other weights.
    let tier = |hint: TierHint| match hint {
        TierHint::AdaptiveHot if engine == Engine::Blocks => TierHint::Vram,
        hint => hint,
    };

    if let Some(m) = manifest {
        let format = |name: &str| m.tensors.iter().find(|t| t.name == name).map(|t| t.format);
        for t in &m.tensors {
            let values = t.logical_shape.iter().product();
            let bytes = t.data_len + t.scale_len;
            let bytes = crate::blocks::weight_bytes(&t.name, values, bytes, format);
            if mapped_only(&t.name) {
                auxiliary_bytes += bytes;
                continue;
            }
            if t.name.starts_with("mtp.") {
                shared_non_layer_bytes += bytes;
                continue;
            }
            match tier(t.tier_hint) {
                TierHint::RamOrNvme | TierHint::Nvme => {
                    ple_bytes += bytes;
                    ple_tier_hint = t.tier_hint;
                }
                TierHint::AdaptiveHot => {
                    if let Some((l, _)) = cria_ocp::parse_layer_expert(&t.name) {
                        per_layer_experts[l.min(num_layers - 1)] += bytes;
                    } else {
                        shared_non_layer_bytes += bytes;
                    }
                }
                _ => {
                    if let Some(l) = parse_layer_only(&t.name) {
                        per_layer_core[l.min(num_layers - 1)] += bytes;
                    } else {
                        shared_non_layer_bytes += bytes;
                    }
                }
            }
        }
    } else {
        let matcher = quant.compile()?;
        let format = |name: &str| Some(matcher.resolve(name).format);
        for spec in model.expected_tensor_specs() {
            let rule = matcher.resolve(&spec.name);
            let packed = rule.format.packed_sizes(spec.rows(), spec.cols());
            let bytes = (packed.data_bytes + packed.scale_bytes) as u64;
            let values = spec.rows() * spec.cols();
            let bytes = crate::blocks::weight_bytes(&spec.name, values, bytes, format);
            if mapped_only(&spec.name) {
                auxiliary_bytes += bytes;
                continue;
            }
            match tier(rule.tier_hint) {
                TierHint::RamOrNvme | TierHint::Nvme => {
                    ple_bytes += bytes;
                    ple_tier_hint = rule.tier_hint;
                }
                TierHint::AdaptiveHot => {
                    let l = spec.layer.unwrap_or(0).min(num_layers - 1);
                    per_layer_experts[l] += bytes;
                }
                _ => {
                    if let Some(l) = spec.layer {
                        per_layer_core[l.min(num_layers - 1)] += bytes;
                    } else {
                        shared_non_layer_bytes += bytes;
                    }
                }
            }
        }
    }

    let core_non_expert_bytes: u64 = shared_non_layer_bytes + per_layer_core.iter().sum::<u64>();
    let routed_experts_total_bytes: u64 = per_layer_experts.iter().sum();
    let core_gpu_weights_bytes = core_non_expert_bytes + routed_experts_total_bytes;

    // KV cache (QSA/GQA) + Gated DeltaNet O(1) recurrent state per layer
    let element_bytes = match req.kv_cache_dtype {
        _ if req.int8_kv => 1,
        None => 4,
        Some(QuantFormat::Fp16) => 2,
        Some(QuantFormat::Fp8E4m3) => 1,
        _ => {
            return Err(PlannerError::InvalidRequest(
                "unsupported KV precision".into(),
            ));
        }
    };
    let batch = batched.then(|| {
        let slot = slot_state_bytes(model, req.drafts, draft_layer);
        let shape = BatchShape {
            slots: req.slots,
            // Every slot can decode in the same step.
            rows: req.batch_rows.max(req.slots * (1 + req.drafts)),
            outputs: draft_outputs(req.slots, req.drafts),
            context: req.context_len,
            kv_tokens: req.kv_tokens.unwrap_or(req.slots * req.context_len),
            kv_format: match req.kv_cache_dtype {
                _ if req.int8_kv => KvFormat::Int8,
                Some(QuantFormat::Fp16) => KvFormat::Fp16,
                Some(_) => KvFormat::Fp8,
                None => KvFormat::F32,
            },
            drafts: req.drafts,
            draft_layer,
            // Sequences without state beside their pages need no snapshots.
            snapshots: (req.checkpoint_budget_bytes as u64)
                .checked_div(slot)
                .unwrap_or(0) as usize,
        };
        BatchPlan {
            shape,
            memory: batch_memory(model, &shape),
        }
    });
    // Qwen4 keeps recurrent state on the device in every mode. Attention caches are there only for
    // a single exact sequence, because slots share pages in host memory.
    let device_recurrent = model.qwen4.is_some();
    let contiguous = req.slots == 1 && !req.int8_kv && req.kv_cache_dtype.is_none();
    let device_cache = contiguous && (model.uses_device_kv() || device_recurrent);
    let retained = if device_cache {
        let first = if device_recurrent { 64 } else { 16 };
        req.context_len.max(first).next_power_of_two()
    } else {
        req.context_len.next_multiple_of(16)
    };
    let mut per_layer_kv = vec![0u64; num_layers];
    let mut recurrent = 0u64;
    // The memory of the block engine is known from `batch` alone.
    let hybrid = engine != Engine::Blocks;
    for (l, bytes) in per_layer_kv.iter_mut().enumerate().filter(|_| hybrid) {
        if model.layer_pattern.kind_at(l) == LayerKind::DeltaNetMoe {
            let lin = model.linear_attention.as_ref().expect("validated");
            let conv =
                2 * lin.num_k_heads * lin.key_head_dim + lin.num_v_heads * lin.value_head_dim;
            *bytes = ((lin.num_v_heads * lin.key_head_dim * lin.value_head_dim
                + conv * lin.conv_kernel)
                * 4) as u64;
            recurrent += *bytes;
        } else {
            let attn = model.attention.as_ref().expect("validated");
            // Sparse selection limits computation, not the retained history.
            *bytes = if let Some(q) = model.qwen4.as_ref().filter(|_| device_cache) {
                let group = attn.indexer_block_size.expect("validated");
                (retained * 2 * attn.num_kv_heads * attn.head_dim
                    + retained.div_ceil(group) * q.indexer_dim)
                    * element_bytes
            } else {
                let heads = 2 * attn.num_kv_heads
                    + usize::from(attn.kind == cria_recipes::AttentionKind::Qsa);
                retained * heads * (attn.head_dim * element_bytes + usize::from(req.int8_kv) * 4)
            } as u64;
        }
        *bytes = bytes
            .checked_mul(req.slots as u64)
            .ok_or_else(|| PlannerError::InvalidRequest("state size overflow".into()))?;
    }
    if let Some(q) = &model.qwen4
        && model.ple.enabled
    {
        // The dilated convolution reads back nine tokens. Its ring also holds the current one.
        let history = (((q.ple_kernel - 1) * 3 + 1)
            * model.residual.branches
            * model.dimensions.hidden_size
            * 4) as u64;
        recurrent += history;
        per_layer_kv[model.ple.inject_layer] += history * req.slots as u64;
    }
    let kv_and_deltanet_state_bytes: u64 = match &batch {
        Some(b) => b.memory.state_bytes + b.memory.page_bytes,
        None => per_layer_kv.iter().sum(),
    };
    let checkpoint_budget_bytes = if let Some(b) = &batch {
        b.memory.snapshot_bytes
    } else if contiguous {
        0
    } else {
        (req.checkpoint_budget_bytes as u64).min(
            recurrent
                .saturating_mul((req.context_len / 16) as u64)
                .saturating_mul(req.slots as u64),
        )
    };

    // Snapshots copy recurrent state, so they live beside it, in proportion on every stage.
    let recurrent_layer =
        |l: usize| hybrid && model.layer_pattern.kind_at(l) == LayerKind::DeltaNetMoe;
    let recurrent_bytes: u64 = (0..num_layers)
        .filter(|&l| recurrent_layer(l))
        .map(|l| per_layer_kv[l])
        .sum();
    let device_state = |layers: &[usize]| -> u64 {
        if let Some(b) = &batch {
            return b.memory.total();
        }
        let on_device = |l: usize| device_cache || (device_recurrent && recurrent_layer(l));
        let sum = |keep: &dyn Fn(usize) -> bool| -> u64 {
            let kept = layers.iter().filter(|&&l| keep(l));
            kept.map(|&l| per_layer_kv[l]).sum()
        };
        let snapshots = if device_recurrent && recurrent_bytes > 0 {
            (checkpoint_budget_bytes as u128 * sum(&recurrent_layer) as u128
                / recurrent_bytes as u128) as u64
        } else {
            0
        };
        sum(&on_device) + snapshots
    };

    // Compute usable VRAM per GPU (respecting reserve & optional override)
    let reserve = hw.memory.vram_reserve_mb * 1024 * 1024;
    let mut warnings = Vec::new();
    let commit = topo.available_commit_bytes.unwrap_or(u64::MAX);
    let mut backed = commit.saturating_sub(COMMIT_RESERVE);
    let usable_per_gpu: Vec<u64> = topo
        .gpus
        .iter()
        .map(|g| {
            // Other programs keep what they use now.
            let free = g.free_vram_bytes.unwrap_or(g.total_vram_bytes);
            let available = free.min(g.total_vram_bytes);
            let wanted = req.vram_budget_override.unwrap_or(available);
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            if wanted > available {
                // More than that would push other programs' memory, or this one's, out of the card.
                warnings.push(format!(
                    "{:.1} GiB of VRAM are free on {}, so the budget of {:.1} GiB is lowered",
                    gib(available),
                    g.name,
                    gib(wanted)
                ));
            }
            let wanted = wanted.min(available);
            if wanted > backed {
                warnings.push(format!(
                    "Windows can only back {:.1} GiB more memory, which limits the use of VRAM. Close programs or enlarge the page file",
                    gib(commit)
                ));
            }
            let budget = wanted.min(backed);
            backed = backed.saturating_sub(budget);
            budget.saturating_sub(reserve)
        })
        .collect();
    let total_usable_vram: u64 = usable_per_gpu.iter().sum();
    let total_usable_f = total_usable_vram.max(1) as f64;

    let shares: Vec<f64> = usable_per_gpu
        .iter()
        .map(|&u| u as f64 / total_usable_f)
        .collect();

    // Determine parallelism strategy
    let parallelism = if topo.gpus.len() == 1 {
        ParallelismStrategy::SingleGpu
    } else if hw.multi_gpu.parallelism_policy == "tp" {
        ParallelismStrategy::TensorParallel
    } else {
        ParallelismStrategy::PipelineParallel
    };
    let collective_transport = if topo.gpus.len() == 1 {
        "none"
    } else {
        "pinned_host_ring"
    }
    .to_string();

    // Proportional layer assignment across asymmetric GPUs
    let n_gpus = topo.gpus.len();
    let mut assigned_layers: Vec<Vec<usize>> = vec![Vec::new(); n_gpus];
    let mut target_ends = Vec::with_capacity(n_gpus);
    let mut acc = 0.0f64;
    for (i, &s) in shares.iter().enumerate() {
        acc += s * num_layers as f64;
        if i == n_gpus - 1 {
            target_ends.push(num_layers);
        } else {
            target_ends.push(acc.round().clamp(0.0, num_layers as f64) as usize);
        }
    }
    let mut cur_layer = 0usize;
    for (i, &end) in target_ends.iter().enumerate() {
        let clamped_end = end.max(cur_layer).min(num_layers);
        for l in cur_layer..clamped_end {
            assigned_layers[i].push(l);
        }
        cur_layer = clamped_end;
    }
    while cur_layer < num_layers {
        assigned_layers[n_gpus - 1].push(cur_layer);
        cur_layer += 1;
    }

    let num_experts_per_layer = model
        .moe
        .as_ref()
        .map(|m| m.num_routed_experts)
        .unwrap_or(0);

    let mut gpu_allocs = Vec::with_capacity(n_gpus);
    let mut total_hot_expert_vram = 0u64;
    let mut device_kv_bytes = 0u64;

    for (i, g) in topo.gpus.iter().enumerate() {
        let layers = &assigned_layers[i];
        let mut core_bytes: u64 = layers.iter().map(|&l| per_layer_core[l]).sum();
        // Embedding rows come from mmap. The output matrix and final mixer live on the last stage.
        if layers.last() == Some(&(num_layers - 1)) {
            core_bytes += shared_non_layer_bytes;
        }
        let assigned_exp_bytes: u64 = layers.iter().map(|&l| per_layer_experts[l]).sum();
        let assigned_exp_count = layers.len() * num_experts_per_layer;

        let usable = usable_per_gpu[i];
        let device_state = device_state(layers);
        device_kv_bytes += device_state;
        let remaining_for_experts = usable.saturating_sub(core_bytes + device_state);
        // Runtime caps are whole experts per layer. Round down here so RAM and
        // disk account for everything that cannot be placed on this stage.
        let per_layer_cap = if assigned_exp_bytes == 0 {
            0
        } else {
            ((assigned_exp_bytes.min(remaining_for_experts) as u128
                * num_experts_per_layer as u128)
                / assigned_exp_bytes as u128) as usize
        };
        let mut hot_experts_resident = per_layer_cap * layers.len();
        let mut layer_expert_caps = Vec::new();
        if batch.is_some() && assigned_exp_bytes > remaining_for_experts {
            // Batched steps can treat every layer differently.
            let fit = (remaining_for_experts as u128 * assigned_exp_count as u128
                / assigned_exp_bytes as u128) as usize;
            let drop = assigned_exp_count - fit;
            layer_expert_caps = layer_caps(layers.len(), num_experts_per_layer, drop);
            hot_experts_resident = fit;
        }
        let hot_bytes = ((assigned_exp_bytes as u128 * hot_experts_resident as u128)
            / assigned_exp_count.max(1) as u128) as u64;
        total_hot_expert_vram += hot_bytes;
        let headroom = usable as i64 - (core_bytes + device_state + hot_bytes) as i64;
        if headroom < 0 {
            warnings.push(format!(
                "GPU {} ({}) is oversubscribed by {:.2} GiB for core weights",
                g.index,
                g.name,
                (-headroom) as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        gpu_allocs.push(GpuAllocation {
            gpu_index: g.index,
            name: g.name.clone(),
            total_vram_bytes: g.total_vram_bytes,
            free_vram_bytes: g.free_vram_bytes,
            usable_vram_bytes: usable,
            weight_share_ratio: shares[i],
            assigned_layers: layers.clone(),
            core_weights_bytes: core_bytes,
            kv_and_state_bytes: device_state,
            hot_expert_cache_bytes: hot_bytes,
            hot_experts_resident,
            total_routed_experts_assigned: assigned_exp_count,
            layer_expert_caps,
            headroom_bytes: headroom,
        });
    }

    let overflow_experts = routed_experts_total_bytes.saturating_sub(total_hot_expert_vram);
    let ram_budget = req.ram_budget_override.unwrap_or_else(|| {
        let all = (topo.total_ram_bytes as f64 * hw.host_tiers.ram_budget_fraction) as u64;
        // An integrated GPU takes its share from the same memory.
        let shared = gpu_allocs
            .iter()
            .zip(&topo.gpus)
            .filter(|(_, g)| g.shares_ram);
        let taken = shared
            .map(|(a, _)| a.core_weights_bytes + a.kv_and_state_bytes + a.hot_expert_cache_bytes);
        all.saturating_sub(taken.sum())
    });

    // Batched steps keep all sequence state in VRAM, next to their row buffers.
    let state =
        (kv_and_deltanet_state_bytes + checkpoint_budget_bytes).saturating_sub(device_kv_bytes);
    if state > ram_budget {
        warnings.push("Host KV, recurrent and snapshot memory exceed the RAM budget".into());
    }
    let ram_budget = ram_budget.saturating_sub(state);
    // Place PLE table first in RAM (zero-copy mmap offload) when budget allows; else NVMe.
    let (ple_tier, ple_in_ram, ple_in_nvme) = if ple_bytes == 0 {
        (ple_tier_hint, 0u64, 0u64)
    } else if ple_bytes <= ram_budget {
        (TierHint::Ram, ple_bytes, 0u64)
    } else {
        (TierHint::Nvme, 0u64, ple_bytes)
    };

    let ram_after_ple = ram_budget.saturating_sub(ple_in_ram);
    let experts_in_ram = overflow_experts.min(ram_after_ple);
    let experts_in_nvme = overflow_experts.saturating_sub(experts_in_ram);

    let tier1_vram_bytes = core_non_expert_bytes + total_hot_expert_vram + device_kv_bytes;
    let tier2_ram_bytes = state + ple_in_ram + experts_in_ram;
    let tier3_nvme_bytes = ple_in_nvme + experts_in_nvme + auxiliary_bytes;

    let fits_core_in_vram =
        overflow_experts == 0 && gpu_allocs.iter().all(|g| g.headroom_bytes >= 0);

    Ok(ExecutionPlan {
        model_id: model.meta.id.clone(),
        slots: req.slots,
        context_len: req.context_len,
        checkpoint_limit: req.checkpoint_budget_bytes,
        kv_format: match req.kv_cache_dtype {
            _ if req.int8_kv => "int8",
            Some(QuantFormat::Fp16) => "fp16",
            Some(_) => "fp8",
            None => "f32",
        }
        .into(),
        quant_id: quant.meta.id.clone(),
        parallelism,
        collective_transport,
        gpus: gpu_allocs,
        tiers: TierSummary {
            tier1_vram_bytes,
            tier2_ram_bytes,
            tier3_nvme_bytes,
            ple_bytes,
            ple_tier,
            core_gpu_weights_bytes,
            routed_experts_total_bytes,
            kv_and_deltanet_state_bytes,
            checkpoint_budget_bytes,
            total_model_bytes: core_gpu_weights_bytes + ple_bytes + auxiliary_bytes,
            device_kv_bytes,
            auxiliary_bytes,
            ram_expert_bytes: experts_in_ram,
        },
        fits_core_in_vram,
        batch,
        warnings,
    })
}

/// Plan with the most exact cache format that keeps every expert in VRAM. If none does, the most
/// exact one with small pages is used, or INT8 to leave the most room for experts.
pub fn build_auto_plan(
    model: &ModelRecipe,
    quant: &QuantRecipe,
    hw: &HardwareRecipe,
    topo: &MemoryTopology,
    req: &PlanRequest,
    manifest: Option<&Manifest>,
) -> Result<ExecutionPlan, PlannerError> {
    let mut last = None;
    for (int8_kv, kv_cache_dtype) in [
        (false, None),
        (false, Some(QuantFormat::Fp16)),
        (true, None),
    ] {
        let req = PlanRequest {
            int8_kv,
            kv_cache_dtype,
            ..req.clone()
        };
        let plan = build_plan(model, quant, hw, topo, &req, manifest)?;
        // Without batching, exact pages are in host memory or belong to a single sequence.
        let small = |b: &BatchPlan| b.memory.page_bytes <= 64 << 20;
        if plan.batch.as_ref().is_none_or(small) || plan.fits_core_in_vram {
            return Ok(plan);
        }
        last = Some(plan);
    }
    Ok(last.expect("three formats were tried"))
}

fn parse_layer_only(name: &str) -> Option<usize> {
    let mut parts = name.split('.');
    while let Some(part) = parts.next() {
        if part == "layers"
            && let Some(n) = parts.next()
        {
            return n.parse().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn state_uses_physical_storage_and_real_history() {
        let hw = HardwareRecipe::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../recipes/hardware/nvidia-sm89-ada.toml"
        ))
        .unwrap();
        let quant = QuantRecipe::from_toml_str(include_str!(
            "../../../recipes/quants/mxfp4-moe-mxfp8-attn.toml"
        ))
        .unwrap();
        let topo = MemoryTopology::from_simulated_vram(&[24 << 30], 64 << 30, 16.);
        let m = ModelRecipe::from_toml_str(include_str!(
            "../../../recipes/models/qwen4-tiny-fixture.toml"
        ))
        .unwrap();
        let mut req = PlanRequest {
            context_len: 65,
            slots: 2,
            checkpoint_budget_bytes: 1024,
            ..Default::default()
        };
        let calc = |req: &PlanRequest| build_plan(&m, &quant, &hw, &topo, req, None).unwrap().tiers;
        let recurrent = 2 * (4 * 32 * 32 + 256 * 4) * 4;
        assert_eq!(
            calc(&req).kv_and_deltanet_state_bytes,
            recurrent + 2 * 80 * 5 * 32 * 4
        );
        req.int8_kv = true;
        let t = calc(&req);
        assert_eq!(
            t.kv_and_deltanet_state_bytes,
            recurrent + 2 * 80 * 5 * (32 + 4)
        );
        assert_eq!(t.checkpoint_budget_bytes, 1024);
        assert_eq!(t.device_kv_bytes, 0);
        assert_eq!(
            t.tier2_ram_bytes,
            t.kv_and_deltanet_state_bytes + 1024 + t.ple_bytes
        );
    }

    #[test]
    fn every_model_can_be_planned_for_one_request_and_for_many() {
        let hw = HardwareRecipe::from_file("../../recipes/hardware/nvidia-sm89-ada.toml").unwrap();
        let topo = MemoryTopology::from_simulated_vram(&[4 << 40], 64 << 30, 16.);
        let mut planned = 0;
        for file in std::fs::read_dir("../../recipes/models").unwrap() {
            let model = ModelRecipe::from_file(file.unwrap().path()).unwrap();
            for slots in [1, 3] {
                let req = PlanRequest {
                    context_len: model.dimensions.max_position_embeddings.min(4096),
                    slots,
                    ..Default::default()
                };
                let quant = QuantRecipe::native();
                let plan = build_auto_plan(&model, &quant, &hw, &topo, &req, None).unwrap();
                assert!(plan.fits_core_in_vram, "{}", model.meta.id);
                planned += 1;
            }
        }
        assert!(planned >= 24);
    }

    #[test]
    fn qwen4_state_is_charged_to_vram() {
        let load = |path: &str| std::fs::read_to_string(format!("../../recipes/{path}")).unwrap();
        let model = ModelRecipe::from_toml_str(&load("models/qwen4-35b-a3b.toml")).unwrap();
        let quant = QuantRecipe::from_toml_str(&load("quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
        let hw = HardwareRecipe::from_file("../../recipes/hardware/nvidia-sm89-ada.toml").unwrap();
        let topo = MemoryTopology::from_simulated_vram(&[24 << 30], 64 << 30, 16.);
        let mut req = PlanRequest {
            context_len: 4096,
            slots: 1,
            batch_rows: 0,
            ..Default::default()
        };
        let plan = |req: &PlanRequest| build_plan(&model, &quant, &hw, &topo, req, None).unwrap();
        // 30 DeltaNet layers, and ten steps of lexical history for four streams.
        let recurrent = 30 * (32 * 128 * 128 + 8192 * 4) * 4 + 10 * 4 * 2048 * 4;
        // Keys and values of two heads per token, and one index key per four tokens.
        let device_kv = 10 * (4096 * 2 * 2 * 256 + 4096 / 4 * 128) * 4;

        let one = plan(&req);
        assert_eq!(one.tiers.device_kv_bytes, recurrent + device_kv);
        assert_eq!(one.tiers.kv_and_deltanet_state_bytes, recurrent + device_kv);
        assert_eq!(one.tiers.tier2_ram_bytes, one.tiers.ple_bytes);
        let gpu = &one.gpus[0];
        assert_eq!(gpu.kv_and_state_bytes, recurrent + device_kv);
        assert_eq!(
            gpu.headroom_bytes,
            gpu.usable_vram_bytes as i64
                - (gpu.core_weights_bytes + gpu.hot_expert_cache_bytes + recurrent + device_kv)
                    as i64
        );

        // Slots share attention pages in host memory. Recurrent state and snapshots stay in VRAM.
        req.slots = 2;
        let paged = plan(&req);
        let host_kv = 2 * 10 * 4096 * 5 * 256 * 4;
        let snapshots = req.checkpoint_budget_bytes as u64;
        assert_eq!(paged.tiers.device_kv_bytes, 2 * recurrent + snapshots);
        assert_eq!(paged.tiers.tier2_ram_bytes, host_kv + paged.tiers.ple_bytes);
        assert_eq!(paged.gpus[0].kv_and_state_bytes, 2 * recurrent + snapshots);
    }

    #[test]
    fn an_integrated_gpu_takes_its_share_from_the_ram() {
        let load = |path: &str| std::fs::read_to_string(format!("../../recipes/{path}")).unwrap();
        let model = ModelRecipe::from_toml_str(&load("models/qwen4-35b-a3b.toml")).unwrap();
        let quant = QuantRecipe::from_toml_str(&load("quants/nvfp4-moe-mxfp8-attn.toml")).unwrap();
        let hw = HardwareRecipe::builtin("apple");
        let plan = |ram: u64, shares_ram: bool| {
            let mut topo = MemoryTopology::from_simulated_vram(&[48 << 30], ram << 30, 16.);
            topo.gpus[0].shares_ram = shares_ram;
            build_plan(&model, &quant, &hw, &topo, &PlanRequest::default(), None).unwrap()
        };
        // Both fit into 64 GiB together, but 36 GiB cannot also hold the n-gram tables.
        let (roomy, tight) = (plan(64, true), plan(36, true));
        assert!(roomy.fits_core_in_vram && tight.fits_core_in_vram);
        assert_eq!(roomy.tiers.ple_tier, TierHint::Ram);
        assert_eq!(tight.tiers.ple_tier, TierHint::Nvme);
        assert_eq!(plan(36, false).tiers.ple_tier, TierHint::Ram);
    }

    #[test]
    fn batched_plans_respect_free_memory() {
        let load = |path: &str| std::fs::read_to_string(format!("../../recipes/{path}")).unwrap();
        let model = ModelRecipe::from_toml_str(&load("models/qwen4-35b-a3b.toml")).unwrap();
        let quant = QuantRecipe::from_toml_str(&load("quants/nvfp4-moe-mxfp8-attn.toml")).unwrap();
        let hw = HardwareRecipe::from_file("../../recipes/hardware/nvidia-sm89-ada.toml").unwrap();
        let mut topo = MemoryTopology::from_simulated_vram(&[32 << 30], 64 << 30, 16.);
        let req = PlanRequest {
            context_len: 36 << 10,
            slots: 8,
            kv_tokens: Some(64 << 10),
            int8_kv: true,
            ..Default::default()
        };
        let plan =
            |topo: &MemoryTopology| build_plan(&model, &quant, &hw, topo, &req, None).unwrap();

        // Everything fits, so nothing is spilled and all sequence state is in VRAM.
        let roomy = plan(&topo);
        let batch = roomy.batch.unwrap();
        assert!(roomy.fits_core_in_vram && roomy.gpus[0].layer_expert_caps.is_empty());
        assert_eq!(roomy.gpus[0].kv_and_state_bytes, batch.memory.total());
        assert_eq!(roomy.tiers.tier2_ram_bytes, roomy.tiers.ple_bytes);
        // INT8 pages take 260 words per token and layer for keys and values, and 32 for index keys.
        assert_eq!(batch.memory.page_bytes, (64 << 10) * 10 * (260 + 32) * 4);

        // Windows runs out of memory long before the card is full.
        topo.available_commit_bytes = Some(24 << 30);
        let backed = plan(&topo);
        let gpu = &backed.gpus[0];
        let used = gpu.core_weights_bytes + gpu.kv_and_state_bytes + gpu.hot_expert_cache_bytes;
        assert!(used + COMMIT_RESERVE <= 24 << 30 && used > 12 << 30);
        assert!(backed.warnings.iter().any(|w| w.contains("24.0 GiB")));
        topo.available_commit_bytes = None;

        // Programs on the desktop use a part of the card.
        topo.gpus[0].free_vram_bytes = Some(20 << 30);
        let tight = plan(&topo);
        let gpu = &tight.gpus[0];
        let used = gpu.core_weights_bytes + gpu.kv_and_state_bytes + gpu.hot_expert_cache_bytes;
        assert!(used + (hw.memory.vram_reserve_mb << 20) <= 20 << 30);
        assert!(gpu.headroom_bytes >= 0 && gpu.headroom_bytes < 4 << 20);
        let kept: usize = gpu.layer_expert_caps.iter().sum();
        assert_eq!(kept, gpu.hot_experts_resident);
        assert!(gpu.layer_expert_caps[..20].iter().all(|&cap| cap == 256));
        assert!(gpu.layer_expert_caps.iter().all(|&cap| cap >= 128));
        assert!(tight.tiers.ram_expert_bytes > 0);

        // A budget lowers the limit, but it cannot make more memory free.
        let budget = |gib: u64| {
            let req = PlanRequest {
                vram_budget_override: Some(gib << 30),
                ..req.clone()
            };
            build_plan(&model, &quant, &hw, &topo, &req, None).unwrap()
        };
        let (less, more) = (budget(14), budget(22));
        assert_eq!(more.gpus[0].usable_vram_bytes, gpu.usable_vram_bytes);
        assert!(
            more.warnings
                .iter()
                .any(|w| w.contains("20.0 GiB of VRAM are free"))
        );
        let reserve = hw.memory.vram_reserve_mb << 20;
        assert_eq!(less.gpus[0].usable_vram_bytes, (14 << 30) - reserve);
        assert!(!less.warnings.iter().any(|w| w.contains("are free")));

        // The exact format is chosen while it fits.
        let auto = |topo: &MemoryTopology, kv_tokens| {
            let req = PlanRequest {
                kv_tokens: Some(kv_tokens),
                int8_kv: false,
                ..req.clone()
            };
            let plan = build_auto_plan(&model, &quant, &hw, topo, &req, None).unwrap();
            (plan.kv_format, plan.fits_core_in_vram)
        };
        topo.gpus[0].free_vram_bytes = Some(24 << 30);
        assert_eq!(auto(&topo, 32 << 10), ("f32".into(), true));
        assert_eq!(auto(&topo, 80 << 10), ("fp16".into(), true));
        assert_eq!(auto(&topo, 160 << 10), ("int8".into(), true));
        assert_eq!(auto(&topo, 640 << 10), ("int8".into(), false));
    }
}
