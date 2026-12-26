//! GPU-resident Qwen4 / Qwen3 engine running fused MXFP4/MXFP8/BF16 CubeCL kernels,
//! 3-tier adaptive MoE expert cache (VRAM ↔ RAM CPU-SIMD ↔ Async NVMe),
//! paged QSA/GQA KV cache, zero-copy `mmap` embeddings, and zero-copy `mmap` PLE offload (`0 B` in VRAM).

use crate::RuntimeError;
use crate::device_memory::{fixed, held};
use crate::executor::DeviceMemory;
use crate::qwen4::{Indexer, Lexical, offset_norm};
use cria_kernels::recurrent::DeltaNetWeights;
use cria_kernels::resident;
use cria_kernels::sparse_attention::{QsaNorms, QsaShape};
mod batch;
mod draft;
mod hybrid;
mod tune;
use crate::expert_cache::{
    ExpertCacheSnapshot, ExpertCacheTelemetry, NvmeExpertPrefetcher, TieredExpertConfig,
    TieredLayerExperts, read_f32_handle, upload_padded_u32,
};
use crate::math::{
    gated_deltanet_step, gated_multi_branch_mix, gated_multi_branch_update, matvec_f32,
    qsa_attention_step, rmsnorm, sigmoid, silu, top_k_softmax,
};
use crate::paged_kv::{PageId, PagedKvPool, paged_qsa_attention_step};
use crate::state::{DeltaNetLayerState, LayerState, Qwen4State};
pub use batch::*;
use cria_kernels::{
    MmapPleTable, PinnedHostRingCollective, PleLookupOp, launch_gemv_bf16, launch_gemv_mxfp4,
    launch_gemv_mxfp8,
};
use cria_ocp::OcpBundle;
use cria_recipes::{AttentionKind, LayerKind, ModelRecipe, QuantFormat, ResidualKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
pub(crate) use draft::DRAFT_VOCAB;
pub use draft::{DraftSegment, Prediction, Wanted};
use half::bf16;
use hybrid::{HybridState, Hyper};
use std::ops::Range;
use std::sync::Arc;
pub use tune::TuneReport;

#[derive(Debug, Clone)]
pub(crate) struct GpuQuantMatrix {
    data: Handle,
    scales: Option<Handle>,
    m: usize,
    k_padded: usize,
    format: QuantFormat,
}

impl GpuQuantMatrix {
    pub(crate) fn upload(
        client: &Client,
        bundle: &OcpBundle,
        name: &str,
    ) -> Result<Self, RuntimeError> {
        let view = bundle.tensor_view(name)?;
        let rows = if view.entry.logical_shape.len() <= 1 {
            1
        } else {
            view.entry.logical_shape[..view.entry.logical_shape.len() - 1]
                .iter()
                .product()
        };
        let cols = view.entry.logical_shape.last().copied().unwrap_or(1);
        let k_padded = view.entry.padded_shape.last().copied().unwrap_or(cols);
        let data = upload_padded_u32(client, view.data);
        let scales = if !view.scales.is_empty() {
            Some(upload_padded_u32(client, view.scales))
        } else {
            None
        };
        Ok(Self {
            data,
            scales,
            m: rows,
            k_padded,
            format: view.entry.format,
        })
    }

    /// Upload matrices with the same input as one buffer, and return a view of each. Batched steps
    /// run the joined product in one launch. Matrices of different formats stay separate.
    pub(crate) fn upload_group<const N: usize>(
        client: &Client,
        bundle: &OcpBundle,
        names: [String; N],
    ) -> Result<(Option<Self>, [Self; N]), RuntimeError> {
        let views = names
            .iter()
            .map(|name| Ok(bundle.tensor_view(name)?))
            .collect::<Result<Vec<_>, RuntimeError>>()?;
        let columns = |v: &cria_ocp::TensorView<'_>| v.entry.padded_shape.last().copied();
        let (format, k) = (views[0].entry.format, columns(&views[0]).unwrap_or(1));
        if views
            .iter()
            .any(|v| v.entry.format != format || columns(v) != Some(k))
        {
            let parts = names
                .iter()
                .map(|name| Self::upload(client, bundle, name))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok((None, parts.try_into().expect("one matrix per name")));
        }
        let data: Vec<_> = views.iter().map(|v| v.data).collect();
        let scales: Vec<_> = views.iter().map(|v| v.scales).collect();
        let joined = Self {
            data: crate::expert_cache::upload_parts(client, &data),
            scales: (!scales[0].is_empty())
                .then(|| crate::expert_cache::upload_parts(client, &scales)),
            m: views.iter().map(|v| v.entry.logical_shape[0]).sum(),
            k_padded: k,
            format,
        };
        let part = |handle: &Handle, parts: &[&[u8]], i: usize| {
            let before: usize = parts[..i].iter().map(|p| p.len()).sum();
            // On Metal, wgpu binds a buffer only from multiples of 32 bytes. Parts of tiny matrices can start
            // elsewhere.
            if !before.is_multiple_of(32) {
                return upload_padded_u32(client, parts[i]);
            }
            let end = before + parts[i].len();
            // The allocation itself may be padded.
            let size = handle.size_in_used() as usize;
            handle
                .clone()
                .offset_start(before as u64)
                .offset_end((size - end) as u64)
        };
        let parts = std::array::from_fn(|i| Self {
            data: part(&joined.data, &data, i),
            scales: joined.scales.as_ref().map(|h| part(h, &scales, i)),
            m: views[i].entry.logical_shape[0],
            k_padded: k,
            format,
        });
        Ok((Some(joined), parts))
    }

    fn matvec(&self, client: &Client, x: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let x_h = if x.len() < self.k_padded {
            let mut padded = Vec::with_capacity(self.k_padded);
            padded.extend_from_slice(x);
            padded.resize(self.k_padded, 0.0);
            client.create_from_slice(bytemuck::cast_slice(&padded))
        } else {
            client.create_from_slice(bytemuck::cast_slice(&x[..self.k_padded]))
        };
        read_f32_handle(client, self.device(client, x_h)?)
    }

    pub(crate) fn device(&self, client: &Client, x_h: Handle) -> Result<Handle, RuntimeError> {
        let out_h = client.empty(self.m * 4);
        match self.format {
            QuantFormat::Mxfp4E2m1 => {
                let s = self
                    .scales
                    .as_ref()
                    .ok_or_else(|| RuntimeError::Model("missing MXFP4 scales".into()))?;
                launch_gemv_mxfp4(
                    client,
                    self.data.clone(),
                    s.clone(),
                    x_h,
                    out_h.clone(),
                    self.m,
                    self.k_padded,
                    1,
                );
            }
            QuantFormat::Mxfp8E4m3 => {
                let s = self
                    .scales
                    .as_ref()
                    .ok_or_else(|| RuntimeError::Model("missing MXFP8 scales".into()))?;
                launch_gemv_mxfp8(
                    client,
                    self.data.clone(),
                    s.clone(),
                    x_h,
                    out_h.clone(),
                    self.m,
                    self.k_padded,
                    1,
                );
            }
            QuantFormat::Bf16 => {
                launch_gemv_bf16(
                    client,
                    self.data.clone(),
                    x_h,
                    out_h.clone(),
                    self.m,
                    self.k_padded,
                    1,
                );
            }
            other => {
                return Err(RuntimeError::Model(format!(
                    "unsupported GPU linear format {other:?} for {}x{}",
                    self.m, self.k_padded
                )));
            }
        }
        Ok(out_h)
    }
}

struct GpuDeltaNetWeights {
    /// `[qkv, a, b, z]` as one matrix.
    joined: Option<GpuQuantMatrix>,
    /// Qwen4 runs the recurrence on the device and leaves the host tensors empty.
    device: Option<DeltaNetWeights>,
    in_qkv: GpuQuantMatrix,
    in_z: GpuQuantMatrix,
    in_a: GpuQuantMatrix,
    in_b: GpuQuantMatrix,
    conv1d_w: Vec<f32>,
    norm_w: Vec<f32>,
    out_proj: GpuQuantMatrix,
}

struct GpuQsaWeights {
    /// `[q, k, v, index]` as one matrix, for Qwen4 only.
    joined: Option<GpuQuantMatrix>,
    fused: Option<(GpuQuantMatrix, Indexer)>,
    norms: Option<QsaNorms>,
    q_proj: GpuQuantMatrix,
    k_proj: GpuQuantMatrix,
    v_proj: GpuQuantMatrix,
    o_proj: GpuQuantMatrix,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm_w: Option<Vec<f32>>,
    k_norm_w: Option<Vec<f32>>,
    indexer_q: Option<GpuQuantMatrix>,
    indexer_k: Option<GpuQuantMatrix>,
}

enum GpuMixerWeights {
    DeltaNet(Box<GpuDeltaNetWeights>),
    Qsa(Box<GpuQsaWeights>),
}

#[allow(clippy::large_enum_variant)]
enum GpuFfnWeights {
    Moe {
        router_w: Vec<f32>,
        experts: TieredLayerExperts,
        shared_gate: Option<GpuQuantMatrix>,
        shared_up: Option<GpuQuantMatrix>,
        shared_down: Option<GpuQuantMatrix>,
        shared_gate_vec: Option<Vec<f32>>,
    },
    Dense {
        gate_proj: GpuQuantMatrix,
        up_proj: GpuQuantMatrix,
        down_proj: GpuQuantMatrix,
    },
}

struct DeviceWeights {
    pre: Handle,
    post: Handle,
    qn: Handle,
    kn: Handle,
    router: Option<GpuQuantMatrix>,
}

struct GpuLayerWeights {
    device: Option<DeviceWeights>,
    hyper: Option<(Hyper, Hyper)>,
    routing: Option<(GpuQuantMatrix, GpuQuantMatrix)>,
    /// `[router, shared expert gate]` and `[shared gate, shared up]` as one matrix each.
    joined: Option<(GpuQuantMatrix, GpuQuantMatrix)>,
    in_norm_w: Vec<f32>,
    post_norm_w: Vec<f32>,
    res_down_w: Option<Vec<f32>>,
    res_up_w: Option<Vec<f32>>,
    res_branch_norm_w: Option<Vec<f32>>,
    mixer: GpuMixerWeights,
    ffn: GpuFfnWeights,
    ple_proj_w: Option<Vec<f32>>,
}

/// What the pools of all streams of a device hold.
pub(crate) fn device_memory(client: &Client) -> DeviceMemory {
    let usage = client.memory_report(cubecl::MemoryScope::Device).usage();
    DeviceMemory {
        used: usage.bytes_in_use,
        reserved: usage.bytes_reserved,
    }
}

/// One pipeline stage bound to a single CubeCL `Client` over `layer_range`.
pub struct GpuStage {
    pub client: Client,
    pub layer_range: Range<usize>,
    layers: Vec<GpuLayerWeights>,
}

/// Single-GPU or multi-GPU (pipeline-stage) Qwen4/Qwen3 engine with 3-tier MoE expert cache,
/// zero-copy `mmap` embeddings, and zero-copy `mmap` PLE offload (`0 B` in VRAM).
pub struct GpuEngine {
    pub model: ModelRecipe,
    bundle: Arc<OcpBundle>,
    stages: Vec<GpuStage>,
    embed_name: String,
    embed_cached: Option<Vec<f32>>,
    final_norm_w: Vec<f32>,
    device_norm: Option<Handle>,
    lm_head: GpuQuantMatrix,
    ple_table: Option<MmapPleTable>,
    lexical: Option<Arc<Lexical>>,
    qsa: Option<QsaShape>,
    final_hyper: Option<Hyper>,
    prefetcher: Option<NvmeExpertPrefetcher>,
    tiered_cfg: TieredExpertConfig,
    telemetry: Arc<ExpertCacheTelemetry>,
    collective: PinnedHostRingCollective,
    layer_deltanet_idx: Vec<Option<usize>>,
    layer_attn_idx: Vec<Option<usize>>,
    /// What the clients of all stages work on.
    stream: StreamId,
    /// Stays last, so that all buffers above are gone when it is dropped.
    _cleanup: Vec<Cleanup>,
}

/// Gives free device memory back when it is dropped. Otherwise it would stay in CubeCL's pools, where
/// other programs and the next plan cannot see it.
pub(crate) struct Cleanup(pub(crate) Client);

impl Drop for Cleanup {
    fn drop(&mut self) {
        if let Err(e) = self.0.memory_cleanup() {
            tracing::debug!("device memory stays reserved: {e}");
        }
    }
}

enum MixerCall<'a> {
    DeltaNet {
        lin: &'a cria_recipes::LinearAttentionConfig,
        qkv: &'a [f32],
        z: &'a [f32],
        a: &'a [f32],
        b: &'a [f32],
        conv_w: &'a [f32],
        norm_w: &'a [f32],
        eps: f32,
    },
    Qsa {
        attn: &'a cria_recipes::AttentionConfig,
        q: &'a [f32],
        k: &'a [f32],
        v: &'a [f32],
        q_norm_w: Option<&'a [f32]>,
        k_norm_w: Option<&'a [f32]>,
        indexer_q: Option<&'a [f32]>,
        indexer_k: Option<&'a [f32]>,
        eps: f32,
    },
}

type MixerFn<'a> = dyn FnMut(usize, MixerCall<'_>) -> Result<Vec<f32>, RuntimeError> + 'a;

/// Qwen4 decoder outputs reported by [`GpuEngine::forward_token_traced`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TracePoint {
    /// Lexical delta added to every residual stream.
    Ple,
    /// DeltaNet or attention output after its output projection.
    Mixer,
    /// Combined routed and shared expert output.
    Ffn,
    /// Residual streams leaving the layer.
    Layer,
}

/// Receives `(layer, point, values)`. Every call costs a device readback.
pub type TraceFn<'a> = dyn FnMut(usize, TracePoint, &[f32]) + 'a;

impl GpuEngine {
    /// Load `bundle` onto a single GPU `client` with all experts resident in VRAM (v0.2 fast path).
    pub fn load_single(bundle: Arc<OcpBundle>, client: Client) -> Result<Self, RuntimeError> {
        let num_layers = bundle.manifest.model_recipe.dimensions.num_layers;
        Self::load_stages_with_config(
            bundle,
            vec![(client, 0..num_layers)],
            TieredExpertConfig::default(),
        )
    }

    /// Load `bundle` onto a single GPU `client` with explicit 3-tier expert cache bounds.
    pub fn load_single_with_config(
        bundle: Arc<OcpBundle>,
        client: Client,
        tiered_cfg: TieredExpertConfig,
    ) -> Result<Self, RuntimeError> {
        let num_layers = bundle.manifest.model_recipe.dimensions.num_layers;
        Self::load_stages_with_config(bundle, vec![(client, 0..num_layers)], tiered_cfg)
    }

    /// Resolve each nonempty stage on its assigned device. Only pipeline placement is executable.
    pub fn from_plan(
        bundle: Arc<OcpBundle>,
        plan: &cria_planner::ExecutionPlan,
        mut client_for: impl FnMut(usize) -> Result<Client, RuntimeError>,
        mut config: TieredExpertConfig,
    ) -> Result<Self, RuntimeError> {
        use cria_planner::ParallelismStrategy;
        if !matches!(
            plan.parallelism,
            ParallelismStrategy::SingleGpu | ParallelismStrategy::PipelineParallel
        ) || plan.model_id != bundle.manifest.model_recipe.meta.id
            || plan.quant_id != bundle.manifest.quant_recipe.meta.id
        {
            return Err(RuntimeError::Model(
                "incompatible model, quant or parallelism in plan".into(),
            ));
        }
        let mut stages = Vec::new();
        let mut vram_limits = Vec::new();
        let mut next = 0;
        let mut ids = std::collections::HashSet::new();
        for g in &plan.gpus {
            let n = g.assigned_layers.len();
            if n == 0 {
                continue;
            }
            if !ids.insert(g.gpu_index)
                || g.headroom_bytes < 0
                || g.assigned_layers.iter().copied().ne(next..next + n)
            {
                return Err(RuntimeError::Model(
                    "invalid or oversubscribed pipeline stage".into(),
                ));
            }
            let cap = (g.hot_experts_resident < g.total_routed_experts_assigned)
                .then(|| g.hot_experts_resident / n);
            vram_limits.push(match (cap, config.max_vram_experts_per_layer) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            });
            stages.push((client_for(g.gpu_index)?, next..next + n));
            next += n;
        }
        if next != bundle.manifest.model_recipe.dimensions.num_layers {
            return Err(RuntimeError::Model("incomplete pipeline coverage".into()));
        }
        // A batched plan runs on one device and places experts per layer.
        if let Some(gpu) = plan.gpus.iter().find(|g| !g.layer_expert_caps.is_empty()) {
            config.layer_caps = Some(gpu.layer_expert_caps.clone());
        }
        if plan.batch.is_some() {
            vram_limits.fill(config.max_vram_experts_per_layer);
        }
        if plan.tiers.routed_experts_total_bytes > 0
            && let Some(moe) = &bundle.manifest.model_recipe.moe
        {
            let cap = (plan.tiers.ram_expert_bytes as u128 * moe.num_routed_experts as u128
                / plan.tiers.routed_experts_total_bytes as u128) as usize;
            config.max_ram_experts_per_layer =
                Some(config.max_ram_experts_per_layer.unwrap_or(cap).min(cap));
        }
        Self::load_pipeline(bundle, stages, config, vram_limits)
    }

    /// Load `bundle` across `N` asymmetric pipeline stages (`(client, layer_range)`).
    pub fn load_stages(
        bundle: Arc<OcpBundle>,
        stage_specs: Vec<(Client, Range<usize>)>,
    ) -> Result<Self, RuntimeError> {
        Self::load_stages_with_config(bundle, stage_specs, TieredExpertConfig::default())
    }

    /// Load `bundle` across `N` asymmetric pipeline stages with explicit 3-tier expert cache bounds.
    pub fn load_stages_with_config(
        bundle: Arc<OcpBundle>,
        stage_specs: Vec<(Client, Range<usize>)>,
        tiered_cfg: TieredExpertConfig,
    ) -> Result<Self, RuntimeError> {
        let limits = vec![tiered_cfg.max_vram_experts_per_layer; stage_specs.len()];
        Self::load_pipeline(bundle, stage_specs, tiered_cfg, limits)
    }

    /// Load with exact-fit device allocations. Weights live as long as the engine, so the pools
    /// for temporary buffers would only add rounding and slack.
    fn load_pipeline(
        bundle: Arc<OcpBundle>,
        mut stage_specs: Vec<(Client, Range<usize>)>,
        tiered_cfg: TieredExpertConfig,
        vram_limits: Vec<Option<usize>>,
    ) -> Result<Self, RuntimeError> {
        // An engine works on its own stream, whichever thread uses it. Buffers that cross streams
        // cost synchronization, and CubeCL waits for them on a thread that breaks CUDA recordings.
        let stream = StreamId::allocate();
        for (client, _) in &mut stage_specs {
            // SAFETY: all work of a device goes through one queue, so a stream keeps its order no
            // matter which thread submits.
            unsafe { client.set_stream(stream) };
        }
        let clients: Vec<_> = stage_specs.iter().map(|(c, _)| c.clone()).collect();
        fixed(&clients, stream, move || {
            Self::load_weights(bundle, stream, stage_specs, tiered_cfg, vram_limits)
        })
    }

    fn load_weights(
        bundle: Arc<OcpBundle>,
        stream: StreamId,
        stage_specs: Vec<(Client, Range<usize>)>,
        tiered_cfg: TieredExpertConfig,
        vram_limits: Vec<Option<usize>>,
    ) -> Result<Self, RuntimeError> {
        crate::recording::ignore_other_recordings();
        if stage_specs.is_empty()
            || stage_specs.iter().flat_map(|(_, r)| r.clone()).ne(0..bundle
                .manifest
                .model_recipe
                .dimensions
                .num_layers)
        {
            return Err(RuntimeError::Model(
                "pipeline must cover every layer exactly once in order".into(),
            ));
        }
        bundle
            .manifest
            .model_recipe
            .validate()
            .map_err(|e| RuntimeError::Model(e.to_string()))?;
        crate::validate_experts(&bundle)?;
        let model = bundle.manifest.model_recipe.clone();
        let h = model.dimensions.hidden_size;
        let branches = if model.residual.kind == ResidualKind::GatedMultiBranch {
            model.residual.branches
        } else {
            1
        };

        let embed_name = model.tensor_name("embed", "model.embed_tokens.weight", None, None);
        // Zero-copy mmap row lookup for BF16 embeddings (instant startup on 151K–248K vocab).
        let embed_cached = if bundle.tensor_view(&embed_name)?.entry.format == QuantFormat::Bf16 {
            None
        } else {
            Some(bundle.dequantize(&embed_name)?)
        };

        let official = model.qwen4.is_some();
        let final_hyper = official
            .then(|| {
                Hyper::load(
                    &stage_specs.last().unwrap().0,
                    &bundle,
                    "model.hyper_connection_mixer",
                    true,
                )
            })
            .transpose()?;
        let lexical = stage_specs
            .iter()
            .find(|(_, layers)| {
                official && model.ple.enabled && layers.contains(&model.ple.inject_layer)
            })
            .map(|(client, _)| Lexical::load(client, &bundle, &model).map(Arc::new))
            .transpose()?;
        let qsa = model.qwen4.as_ref().map(|q| {
            let attn = model.attention.as_ref().expect("validated");
            QsaShape {
                heads: attn.num_heads,
                kv_heads: attn.num_kv_heads,
                head_dim: attn.head_dim,
                rotary_dim: (attn.head_dim as f64 * attn.partial_rotary_factor) as usize,
                index_heads: q.indexer_heads,
                index_dim: q.indexer_dim,
                group_budget: attn.top_k_blocks.expect("validated"),
                theta: attn.rope_theta,
                eps: model.dimensions.rms_norm_eps as f32,
            }
        });
        let final_norm_w = if official {
            vec![]
        } else {
            bundle.dequantize(&model.tensor_name("final_norm", "model.norm.weight", None, None))?
        };

        let last_client = &stage_specs.last().expect("at least one stage").0;
        let lm_head_name = if model.dimensions.tie_word_embeddings {
            embed_name.clone()
        } else {
            model.tensor_name("lm_head", "lm_head.weight", None, None)
        };
        let lm_head = GpuQuantMatrix::upload(last_client, &bundle, &lm_head_name)?;

        let ple_table = if !official && model.ple.enabled {
            let name = model.tensor_name(
                "ple_table",
                "model.layers.{layer}.ple.ngram_table.weight",
                Some(model.ple.inject_layer),
                None,
            );
            Some(MmapPleTable::from_bundle(Arc::clone(&bundle), name)?)
        } else {
            None
        };

        let telemetry = Arc::new(ExpertCacheTelemetry::default());
        let needs_prefetcher = vram_limits.iter().any(Option::is_some);
        let prefetcher = needs_prefetcher.then(|| NvmeExpertPrefetcher::new(Arc::clone(&bundle)));

        let mut layer_deltanet_idx = Vec::with_capacity(model.dimensions.num_layers);
        let mut layer_attn_idx = Vec::with_capacity(model.dimensions.num_layers);
        let mut dn_count = 0usize;
        let mut attn_count = 0usize;
        for l in 0..model.dimensions.num_layers {
            if model.layer_pattern.kind_at(l) == LayerKind::DeltaNetMoe {
                layer_deltanet_idx.push(Some(dn_count));
                layer_attn_idx.push(None);
                dn_count += 1;
            } else {
                layer_deltanet_idx.push(None);
                layer_attn_idx.push(Some(attn_count));
                attn_count += 1;
            }
        }

        let clients: Vec<_> = stage_specs.iter().map(|(c, _)| c.clone()).collect();
        let world_size = stage_specs.len();
        let mut stages = Vec::with_capacity(world_size);
        let resident = model.uses_device_kv();
        let device_norm = resident.then(|| upload_norm(last_client, &final_norm_w));
        for ((client, range), limit) in stage_specs.into_iter().zip(vram_limits) {
            let stage_config = TieredExpertConfig {
                max_vram_experts_per_layer: limit,
                ..tiered_cfg.clone()
            };
            let mut layers = Vec::with_capacity(range.len());
            for layer in range.clone() {
                let hyper = if official {
                    Some((
                        Hyper::load(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.attn_hyper_connection"),
                            false,
                        )?,
                        Hyper::load(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.mlp_hyper_connection"),
                            false,
                        )?,
                    ))
                } else {
                    None
                };
                let (in_norm_w, post_norm_w) = if official {
                    (vec![], vec![])
                } else {
                    let in_norm_w = bundle.dequantize(&model.tensor_name(
                        "input_norm",
                        "model.layers.{layer}.input_layernorm.weight",
                        Some(layer),
                        None,
                    ))?;
                    let post_norm_w = bundle.dequantize(&model.tensor_name(
                        "post_attn_norm",
                        "model.layers.{layer}.post_attention_layernorm.weight",
                        Some(layer),
                        None,
                    ))?;
                    (in_norm_w, post_norm_w)
                };
                let (res_down_w, res_up_w, res_branch_norm_w) = if !official && branches > 1 {
                    (
                        Some(bundle.dequantize(&format!(
                            "model.layers.{layer}.gated_residual.proj_down.weight"
                        ))?),
                        Some(bundle.dequantize(&format!(
                            "model.layers.{layer}.gated_residual.proj_up.weight"
                        ))?),
                        Some(bundle.dequantize(&format!(
                            "model.layers.{layer}.gated_residual.branch_norm.weight"
                        ))?),
                    )
                } else {
                    (None, None, None)
                };

                let kind = model.layer_pattern.kind_at(layer);
                let mixer = match kind {
                    LayerKind::DeltaNetMoe => {
                        let names = ["qkv", "a", "b", "z"].map(|n| {
                            format!("model.layers.{layer}.linear_attn.in_proj_{n}.weight")
                        });
                        let (joined, [in_qkv, in_a, in_b, in_z]) =
                            GpuQuantMatrix::upload_group(&client, &bundle, names)?;
                        GpuMixerWeights::DeltaNet(Box::new(GpuDeltaNetWeights {
                            device: official
                                .then(|| hybrid::deltanet_weights(&client, &bundle, &model, layer))
                                .transpose()?,
                            joined,
                            in_qkv,
                            in_z,
                            in_a,
                            in_b,
                            conv1d_w: if official {
                                vec![]
                            } else {
                                bundle.dequantize(&format!(
                                    "model.layers.{layer}.linear_attn.conv1d.weight"
                                ))?
                            },
                            norm_w: if official {
                                vec![]
                            } else {
                                bundle.dequantize(&format!(
                                    "model.layers.{layer}.linear_attn.norm.weight"
                                ))?
                            },
                            out_proj: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.linear_attn.out_proj.weight"),
                            )?,
                        }))
                    }
                    LayerKind::QsaMoe | LayerKind::GqaMoe | LayerKind::GqaDense => {
                        let attn = model.attention.as_ref().expect("validated");
                        let (indexer_q, indexer_k) = if !official && attn.kind == AttentionKind::Qsa
                        {
                            (
                                Some(GpuQuantMatrix::upload(
                                    &client,
                                    &bundle,
                                    &format!("model.layers.{layer}.self_attn.indexer_q.weight"),
                                )?),
                                Some(GpuQuantMatrix::upload(
                                    &client,
                                    &bundle,
                                    &format!("model.layers.{layer}.self_attn.indexer_k.weight"),
                                )?),
                            )
                        } else {
                            (None, None)
                        };
                        let prefix = format!("model.layers.{layer}.self_attn");
                        let name = |n: &str| format!("{prefix}.{n}.weight");
                        let heads = ["q_proj", "k_proj", "v_proj"].map(name);
                        let (joined, q_proj, k_proj, v_proj, index_proj) = if official {
                            let [q, k, v] = heads;
                            let names = [q, k, v, name("indexer.index_qk_proj")];
                            let (joined, [q, k, v, index]) =
                                GpuQuantMatrix::upload_group(&client, &bundle, names)?;
                            (joined, q, k, v, Some(index))
                        } else {
                            let [q, k, v] =
                                heads.map(|name| GpuQuantMatrix::upload(&client, &bundle, &name));
                            (None, q?, k?, v?, None)
                        };
                        let fused = match index_proj {
                            Some(index) => {
                                let norm = |n: &str| {
                                    let name = name(&format!("indexer.{n}_layernorm"));
                                    Ok::<_, RuntimeError>(offset_norm(bundle.dequantize(&name)?))
                                };
                                let indexer = Indexer {
                                    q_norm: norm("q")?,
                                    k_norm: norm("k")?,
                                };
                                Some((index, indexer))
                            }
                            None => None,
                        };
                        GpuMixerWeights::Qsa(Box::new(GpuQsaWeights {
                            norms: official
                                .then(|| hybrid::qsa_norms(&client, &bundle, layer))
                                .transpose()?,
                            joined,
                            fused,
                            q_proj,
                            k_proj,
                            v_proj,
                            o_proj: GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.self_attn.o_proj.weight"),
                            )?,
                            q_bias: bundle
                                .dequantize(&format!("model.layers.{layer}.self_attn.q_proj.bias"))
                                .ok(),
                            k_bias: bundle
                                .dequantize(&format!("model.layers.{layer}.self_attn.k_proj.bias"))
                                .ok(),
                            v_bias: bundle
                                .dequantize(&format!("model.layers.{layer}.self_attn.v_proj.bias"))
                                .ok(),
                            q_norm_w: if attn.qk_norm {
                                let w = bundle.dequantize(&format!(
                                    "model.layers.{layer}.self_attn.q_norm.weight"
                                ))?;
                                Some(if official { offset_norm(w) } else { w })
                            } else {
                                None
                            },
                            k_norm_w: if attn.qk_norm {
                                let w = bundle.dequantize(&format!(
                                    "model.layers.{layer}.self_attn.k_norm.weight"
                                ))?;
                                Some(if official { offset_norm(w) } else { w })
                            } else {
                                None
                            },
                            indexer_q,
                            indexer_k,
                        }))
                    }
                };

                let mut shared_group = None;
                let ffn = if matches!(
                    kind,
                    LayerKind::DeltaNetMoe | LayerKind::QsaMoe | LayerKind::GqaMoe
                ) {
                    let moe = model.moe.as_ref().expect("validated");
                    let router_w =
                        bundle.dequantize(&format!("model.layers.{layer}.mlp.gate.weight"))?;
                    let experts = TieredLayerExperts::load(
                        &client,
                        &bundle,
                        layer,
                        moe.num_routed_experts,
                        h,
                        moe.moe_intermediate_size,
                        &stage_config,
                        &telemetry,
                    )?;
                    let (shared_gate, shared_up, shared_down, shared_gate_vec) = if moe
                        .num_shared_experts
                        > 0
                    {
                        let names = ["gate", "up"].map(|n| {
                            format!("model.layers.{layer}.mlp.shared_expert.{n}_proj.weight")
                        });
                        let (group, [gate, up]) =
                            GpuQuantMatrix::upload_group(&client, &bundle, names)?;
                        shared_group = group;
                        (
                            Some(gate),
                            Some(up),
                            Some(GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.mlp.shared_expert.down_proj.weight"),
                            )?),
                            Some(bundle.dequantize(&format!(
                                "model.layers.{layer}.mlp.shared_expert_gate.weight"
                            ))?),
                        )
                    } else {
                        (None, None, None, None)
                    };
                    GpuFfnWeights::Moe {
                        router_w,
                        experts,
                        shared_gate,
                        shared_up,
                        shared_down,
                        shared_gate_vec,
                    }
                } else {
                    GpuFfnWeights::Dense {
                        gate_proj: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
                        )?,
                        up_proj: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.mlp.up_proj.weight"),
                        )?,
                        down_proj: GpuQuantMatrix::upload(
                            &client,
                            &bundle,
                            &format!("model.layers.{layer}.mlp.down_proj.weight"),
                        )?,
                    }
                };

                let ple_proj_w =
                    if !official && model.ple.enabled && model.ple.inject_layer == layer {
                        Some(bundle.dequantize(&model.tensor_name(
                            "ple_proj",
                            "model.layers.{layer}.ple.proj.weight",
                            Some(layer),
                            None,
                        ))?)
                    } else {
                        None
                    };

                let device = if resident
                    && let GpuMixerWeights::Qsa(qsa) = &mixer
                    && qsa.q_bias.is_none()
                    && qsa.k_bias.is_none()
                    && qsa.v_bias.is_none()
                {
                    Some(DeviceWeights {
                        pre: upload_norm(&client, &in_norm_w),
                        post: upload_norm(&client, &post_norm_w),
                        qn: client.create_from_slice(bytemuck::cast_slice(
                            qsa.q_norm_w.as_ref().unwrap(),
                        )),
                        kn: client.create_from_slice(bytemuck::cast_slice(
                            qsa.k_norm_w.as_ref().unwrap(),
                        )),
                        router: if model.moe.is_some() {
                            Some(GpuQuantMatrix::upload(
                                &client,
                                &bundle,
                                &format!("model.layers.{layer}.mlp.gate.weight"),
                            )?)
                        } else {
                            None
                        },
                    })
                } else {
                    None
                };
                let (routing, router_group) = if official {
                    let names = ["gate", "shared_expert_gate"]
                        .map(|n| format!("model.layers.{layer}.mlp.{n}.weight"));
                    let (group, [router, gate]) =
                        GpuQuantMatrix::upload_group(&client, &bundle, names)?;
                    (Some((router, gate)), group)
                } else {
                    (None, None)
                };
                layers.push(GpuLayerWeights {
                    routing,
                    joined: router_group.zip(shared_group),
                    device,
                    hyper,
                    in_norm_w,
                    post_norm_w,
                    res_down_w,
                    res_up_w,
                    res_branch_norm_w,
                    mixer,
                    ffn,
                    ple_proj_w,
                });
                // The device has its copy, so do not collect all weights in host memory.
                if layer % 4 == 3 {
                    bundle.release_pages();
                }
            }
            stages.push(GpuStage {
                client,
                layer_range: range,
                layers,
            });
        }

        let device_norm = device_norm.filter(|_| {
            stages
                .iter()
                .flat_map(|s| &s.layers)
                .all(|l| l.device.is_some())
        });
        Ok(Self {
            device_norm,
            model,
            bundle,
            stages,
            embed_name,
            embed_cached,
            final_norm_w,
            lm_head,
            ple_table,
            lexical,
            qsa,
            final_hyper,
            prefetcher,
            tiered_cfg,
            telemetry,
            collective: PinnedHostRingCollective::new(world_size),
            layer_deltanet_idx,
            layer_attn_idx,
            stream,
            _cleanup: clients.into_iter().map(Cleanup).collect(),
        })
    }

    /// Bytes on the devices that stay where they are, weights included, and bytes in pools.
    pub fn fixed_and_pooled_bytes(&self) -> (u64, u64) {
        let all = self.stages.iter().map(|stage| held(&stage.client));
        all.fold((0, 0), |sum, own| (sum.0 + own.0, sum.1 + own.1))
    }

    /// GPU VRAM bytes consumed by the PLE/n-gram table (always `0` — served via zero-copy `mmap`).
    pub fn gpu_ple_bytes(&self) -> usize {
        self.ple_table
            .as_ref()
            .map(MmapPleTable::gpu_vram_bytes)
            .unwrap_or(0)
    }

    /// See [`OcpBundle::release_pages`].
    pub fn release_pages(&self) {
        self.bundle.release_pages();
    }

    /// Device memory of all stages.
    pub fn memory(&self) -> DeviceMemory {
        let stages = self.stages.iter().map(|s| device_memory(&s.client));
        stages.fold(DeviceMemory::default(), |a, b| DeviceMemory {
            used: a.used + b.used,
            reserved: a.reserved + b.reserved,
        })
    }

    /// Number of active pipeline stages.
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// Snapshot of live 3-tier MoE expert cache telemetry.
    pub fn expert_telemetry(&self) -> ExpertCacheSnapshot {
        self.telemetry.snapshot()
    }

    /// Current resident expert counts per layer (`(vram, ram)`).
    pub fn layer_expert_counts(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for stage in &self.stages {
            for lw in &stage.layers {
                if let GpuFfnWeights::Moe { ref experts, .. } = lw.ffn {
                    out.push((experts.vram_count(), experts.ram_count()));
                }
            }
        }
        out
    }

    fn embed_row(&self, token_id: u32) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        let v = self.model.dimensions.vocab_size;
        let tok_idx = (token_id as usize) % v;
        if let Some(ref cached) = self.embed_cached {
            return Ok(cached[tok_idx * h..(tok_idx + 1) * h].to_vec());
        }
        let view = self.bundle.tensor_view(&self.embed_name)?;
        let start = tok_idx * h * 2;
        let end = start + h * 2;
        let row_bytes = &view.data[start..end];
        let out: Vec<f32> = row_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect();
        Ok(out)
    }

    fn trigger_prefetch(&self, current_layer: usize) {
        let Some(ref pf) = self.prefetcher else {
            return;
        };
        let lookahead = self.tiered_cfg.prefetch_lookahead;
        if lookahead == 0 {
            return;
        }
        let top_k = self
            .model
            .moe
            .as_ref()
            .map(|m| m.num_experts_per_tok)
            .unwrap_or(0);
        if top_k == 0 {
            return;
        }
        for stage in &self.stages {
            for (local_i, lw) in stage.layers.iter().enumerate() {
                let l = stage.layer_range.start + local_i;
                if l > current_layer
                    && l <= current_layer + lookahead
                    && let GpuFfnWeights::Moe { ref experts, .. } = lw.ffn
                {
                    let ids = experts.predicted_prefetch_ids(top_k);
                    if !ids.is_empty() {
                        pf.prefetch_experts(l, &ids);
                    }
                }
            }
        }
    }

    /// Run a single token step across all stages, mutating contiguous `state`, returning logits `[vocab_size]`.
    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut Qwen4State,
    ) -> Result<Vec<f32>, RuntimeError> {
        self.forward_token_traced(token_id, state, None)
    }

    /// Like [`Self::forward_token`], and reports the layer outputs of Qwen4 models to `trace`.
    pub fn forward_token_traced(
        &self,
        token_id: u32,
        state: &mut Qwen4State,
        trace: Option<&mut TraceFn<'_>>,
    ) -> Result<Vec<f32>, RuntimeError> {
        if state.pos >= self.model.dimensions.max_position_embeddings
            || token_id as usize >= self.model.dimensions.vocab_size
        {
            return Err(RuntimeError::Model(
                "token or position outside model bounds".into(),
            ));
        }
        crate::state::remember(&mut state.recent_tokens, token_id, &self.model);
        if let Some(norm) = &self.device_norm {
            let logits =
                self.resident_token(token_id, state.pos, DecodeState::Device(state), norm)?;
            state.pos += 1;
            return Ok(logits);
        }
        if let Some(final_mix) = &self.final_hyper {
            let logits = self.hybrid_token(
                token_id,
                state.pos,
                &state.recent_tokens,
                HybridState::Contiguous(&mut state.layers),
                final_mix,
                trace,
            )?;
            state.pos += 1;
            return Ok(logits);
        }
        let logits =
            self.forward_inner(
                token_id,
                &state.recent_tokens,
                &mut |layer, call| match call {
                    MixerCall::DeltaNet {
                        lin,
                        qkv,
                        z,
                        a,
                        b,
                        conv_w,
                        norm_w,
                        eps,
                    } => {
                        let LayerState::DeltaNet(ref mut ls) = state.layers[layer] else {
                            return Err(RuntimeError::Model("layer state mismatch".into()));
                        };
                        Ok(gated_deltanet_step(
                            lin, qkv, z, a, b, conv_w, norm_w, eps, ls,
                        ))
                    }
                    MixerCall::Qsa {
                        attn,
                        q,
                        k,
                        v,
                        q_norm_w,
                        k_norm_w,
                        indexer_q,
                        indexer_k,
                        eps,
                    } => {
                        let LayerState::Qsa(ref mut ls) = state.layers[layer] else {
                            return Err(RuntimeError::Model("layer state mismatch".into()));
                        };
                        Ok(qsa_attention_step(
                            attn, q, k, v, q_norm_w, k_norm_w, indexer_q, indexer_k, eps, ls,
                        ))
                    }
                },
            )?;
        state.pos += 1;
        Ok(logits)
    }

    /// Run a single token step backed by a shared [`PagedKvPool`] and standalone DeltaNet state slice.
    pub fn forward_token_paged(
        &self,
        token_id: u32,
        pos: usize,
        recent_tokens: &mut Vec<u32>,
        deltanet_states: &mut [DeltaNetLayerState],
        paged_kv_layers: &mut [Vec<PageId>],
        kv_pool: &mut PagedKvPool,
    ) -> Result<Vec<f32>, RuntimeError> {
        if pos >= self.model.dimensions.max_position_embeddings
            || token_id as usize >= self.model.dimensions.vocab_size
        {
            return Err(RuntimeError::Model(
                "token or position outside model bounds".into(),
            ));
        }
        crate::state::remember(recent_tokens, token_id, &self.model);
        if let Some(norm) = &self.device_norm {
            return self.resident_token(
                token_id,
                pos,
                DecodeState::Paged(paged_kv_layers, kv_pool),
                norm,
            );
        }
        if let Some(final_mix) = &self.final_hyper {
            return self.hybrid_token(
                token_id,
                pos,
                recent_tokens,
                HybridState::Paged {
                    recurrent: deltanet_states,
                    pages: paged_kv_layers,
                    pool: kv_pool,
                },
                final_mix,
                None,
            );
        }
        self.forward_inner(token_id, recent_tokens, &mut |layer, call| match call {
            MixerCall::DeltaNet {
                lin,
                qkv,
                z,
                a,
                b,
                conv_w,
                norm_w,
                eps,
            } => {
                let dn_idx = self.layer_deltanet_idx[layer]
                    .ok_or_else(|| RuntimeError::Model("deltanet layer index mismatch".into()))?;
                Ok(gated_deltanet_step(
                    lin,
                    qkv,
                    z,
                    a,
                    b,
                    conv_w,
                    norm_w,
                    eps,
                    &mut deltanet_states[dn_idx],
                ))
            }
            MixerCall::Qsa {
                attn,
                q,
                k,
                v,
                q_norm_w,
                k_norm_w,
                indexer_q,
                indexer_k,
                eps,
            } => {
                let attn_idx = self.layer_attn_idx[layer]
                    .ok_or_else(|| RuntimeError::Model("attention layer index mismatch".into()))?;
                paged_qsa_attention_step(
                    attn,
                    q,
                    k,
                    v,
                    q_norm_w,
                    k_norm_w,
                    indexer_q,
                    indexer_k,
                    eps,
                    kv_pool,
                    &mut paged_kv_layers[attn_idx],
                    pos,
                )
            }
        })
    }

    fn forward_inner(
        &self,
        token_id: u32,
        recent_tokens: &[u32],
        mixer_fn: &mut MixerFn<'_>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        let eps = self.model.dimensions.rms_norm_eps as f32;
        let branches = if self.model.residual.kind == ResidualKind::GatedMultiBranch {
            self.model.residual.branches
        } else {
            1
        };

        let tok_emb = self.embed_row(token_id)?;
        let mut streams = vec![0.0f32; branches * h];
        for b in 0..branches {
            streams[b * h..(b + 1) * h].copy_from_slice(&tok_emb);
        }

        for (stage_idx, stage) in self.stages.iter().enumerate() {
            let client = &stage.client;
            for (local_i, lw) in stage.layers.iter().enumerate() {
                let layer = stage.layer_range.start + local_i;

                // Zero-copy mmap PLE/n-gram lookup at `ple.inject_layer` (0 B in VRAM!)
                if let (Some(ple), Some(proj_w)) = (&self.ple_table, &lw.ple_proj_w) {
                    let mut ple_vec = vec![0.0f32; ple.embed_dim()];
                    ple.lookup_averaged(recent_tokens, &self.model.ple.ngram_orders, &mut ple_vec)?;
                    let mut ple_delta = vec![0.0f32; h];
                    matvec_f32(proj_w, &ple_vec, h, ple.embed_dim(), &mut ple_delta);
                    for b in 0..branches {
                        for i in 0..h {
                            streams[b * h + i] += ple_delta[i];
                        }
                    }
                }

                // 4-branch gated residual mix
                let (attn_in_raw, res_mix) = if let (Some(dw), Some(uw), Some(bnw)) =
                    (&lw.res_down_w, &lw.res_up_w, &lw.res_branch_norm_w)
                {
                    let r = self.model.residual.bottleneck_rank;
                    let mut down_out = vec![0.0f32; r];
                    matvec_f32(dw, &streams, r, branches * h, &mut down_out);
                    let (mixed, mix) =
                        gated_multi_branch_mix(&streams, branches, h, &down_out, uw, bnw, eps);
                    (mixed, Some(mix))
                } else {
                    (streams[..h].to_vec(), None)
                };

                let mut x_norm = vec![0.0f32; h];
                rmsnorm(&attn_in_raw, &lw.in_norm_w, eps, &mut x_norm);
                let attn_delta = match &lw.mixer {
                    GpuMixerWeights::DeltaNet(dn) => {
                        let lin = self.model.linear_attention.as_ref().expect("validated");
                        let qkv = dn.in_qkv.matvec(client, &x_norm)?;
                        let z = dn.in_z.matvec(client, &x_norm)?;
                        let a = dn.in_a.matvec(client, &x_norm)?;
                        let b = dn.in_b.matvec(client, &x_norm)?;
                        let lin_out = mixer_fn(
                            layer,
                            MixerCall::DeltaNet {
                                lin,
                                qkv: &qkv,
                                z: &z,
                                a: &a,
                                b: &b,
                                conv_w: &dn.conv1d_w,
                                norm_w: &dn.norm_w,
                                eps,
                            },
                        )?;
                        dn.out_proj.matvec(client, &lin_out)?
                    }
                    GpuMixerWeights::Qsa(qsa) => {
                        let attn = self.model.attention.as_ref().expect("validated");
                        let mut q = qsa.q_proj.matvec(client, &x_norm)?;
                        let mut k = qsa.k_proj.matvec(client, &x_norm)?;
                        let mut vv = qsa.v_proj.matvec(client, &x_norm)?;
                        if let Some(ref b) = qsa.q_bias {
                            for (dst, &bv) in q.iter_mut().zip(b.iter()) {
                                *dst += bv;
                            }
                        }
                        if let Some(ref b) = qsa.k_bias {
                            for (dst, &bv) in k.iter_mut().zip(b.iter()) {
                                *dst += bv;
                            }
                        }
                        if let Some(ref b) = qsa.v_bias {
                            for (dst, &bv) in vv.iter_mut().zip(b.iter()) {
                                *dst += bv;
                            }
                        }
                        let iq = match qsa.indexer_q {
                            Some(ref m) => Some(m.matvec(client, &x_norm)?),
                            None => None,
                        };
                        let ik = match qsa.indexer_k {
                            Some(ref m) => Some(m.matvec(client, &x_norm)?),
                            None => None,
                        };
                        let attn_out = mixer_fn(
                            layer,
                            MixerCall::Qsa {
                                attn,
                                q: &q,
                                k: &k,
                                v: &vv,
                                q_norm_w: qsa.q_norm_w.as_deref(),
                                k_norm_w: qsa.k_norm_w.as_deref(),
                                indexer_q: iq.as_deref(),
                                indexer_k: ik.as_deref(),
                                eps,
                            },
                        )?;
                        qsa.o_proj.matvec(client, &attn_out)?
                    }
                };

                if let Some(ref mix) = res_mix {
                    gated_multi_branch_update(&mut streams, branches, h, mix, &attn_delta);
                } else {
                    for i in 0..h {
                        streams[i] += attn_delta[i];
                    }
                }

                // Trigger async Tier-3 NVMe prefetch for the next layer before MoE compute.
                self.trigger_prefetch(layer);

                // Post-attention norm + FFN (3-tier MoE or dense SwiGLU)
                let mut moe_in = vec![0.0f32; h];
                rmsnorm(&streams[..h], &lw.post_norm_w, eps, &mut moe_in);
                let ffn_delta = match &lw.ffn {
                    GpuFfnWeights::Moe {
                        router_w,
                        experts,
                        shared_gate,
                        shared_up,
                        shared_down,
                        shared_gate_vec,
                    } => {
                        let moe = self.model.moe.as_ref().expect("validated");
                        let mut router_logits = vec![0.0f32; moe.num_routed_experts];
                        matvec_f32(
                            router_w,
                            &moe_in,
                            moe.num_routed_experts,
                            h,
                            &mut router_logits,
                        );
                        let (exp_ids, exp_weights) = top_k_softmax(
                            &router_logits,
                            moe.num_experts_per_tok,
                            moe.norm_topk_prob,
                        );
                        let mut delta = experts.forward(
                            client,
                            &moe_in,
                            &exp_ids,
                            &exp_weights,
                            self.prefetcher.as_ref(),
                            &self.telemetry,
                        )?;

                        if let (Some(sg_m), Some(su_m), Some(sd_m), Some(sg_v)) =
                            (shared_gate, shared_up, shared_down, shared_gate_vec)
                        {
                            let g = sg_m.matvec(client, &moe_in)?;
                            let u = su_m.matvec(client, &moe_in)?;
                            let act: Vec<f32> =
                                g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
                            let sd = sd_m.matvec(client, &act)?;
                            let mut sgate = [0.0f32; 1];
                            matvec_f32(sg_v, &moe_in, 1, h, &mut sgate);
                            let sg = sigmoid(sgate[0]);
                            for i in 0..h {
                                delta[i] += sg * sd[i];
                            }
                        }
                        delta
                    }
                    GpuFfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => {
                        let g = gate_proj.matvec(client, &moe_in)?;
                        let u = up_proj.matvec(client, &moe_in)?;
                        let act: Vec<f32> =
                            g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
                        down_proj.matvec(client, &act)?
                    }
                };

                if let Some(ref mix) = res_mix {
                    gated_multi_branch_update(&mut streams, branches, h, mix, &ffn_delta);
                } else {
                    for i in 0..h {
                        streams[i] += ffn_delta[i];
                    }
                }
            }

            // Stage-to-stage activation handoff through PinnedHostRingCollective
            if stage_idx + 1 < self.stages.len() {
                let src_h = client.create_from_slice(bytemuck::cast_slice(&streams));
                let next_client = &self.stages[stage_idx + 1].client;
                let dst_h = self.collective.transfer_f32(client, src_h, next_client)?;
                streams = read_f32_handle(next_client, dst_h)?;
            }
        }

        // Collapse branches -> final RMSNorm -> GPU lm_head
        let mut final_in = vec![0.0f32; h];
        let inv_b = 1.0 / (branches as f32);
        for b in 0..branches {
            for i in 0..h {
                final_in[i] += streams[b * h + i] * inv_b;
            }
        }
        let mut normed = vec![0.0f32; h];
        rmsnorm(&final_in, &self.final_norm_w, eps, &mut normed);

        let last_client = &self.stages.last().expect("at least one stage").client;
        self.lm_head.matvec(last_client, &normed)
    }
}

enum DecodeState<'a> {
    Device(&'a mut Qwen4State),
    Paged(&'a mut [Vec<PageId>], &'a mut PagedKvPool),
}

fn upload_norm(client: &Client, weights: &[f32]) -> Handle {
    let w: Vec<_> = weights.iter().copied().map(bf16::from_f32).collect();
    client.create_from_slice(bytemuck::cast_slice(&w))
}

impl GpuEngine {
    pub fn uses_resident_decode(&self) -> bool {
        self.device_norm.is_some()
    }

    fn resident_token(
        &self,
        token: u32,
        pos: usize,
        mut state: DecodeState<'_>,
        final_norm: &Handle,
    ) -> Result<Vec<f32>, RuntimeError> {
        use cria_kernels::{launch_rmsnorm_bf16, launch_silu_mul};
        let h = self.model.dimensions.hidden_size;
        let eps = self.model.dimensions.rms_norm_eps as f32;
        let a = self.model.attention.as_ref().unwrap();
        let mut rotation = vec![0f32; a.head_dim];
        for i in 0..a.head_dim / 2 {
            let freq = 1.0 / a.rope_theta.powf((2 * i) as f64 / a.head_dim as f64);
            let (sin, cos) = ((pos as f64 * freq) as f32).sin_cos();
            rotation[i] = cos;
            rotation[i + a.head_dim / 2] = sin;
        }
        let mut x = self.stages[0]
            .client
            .create_from_slice(bytemuck::cast_slice(&self.embed_row(token)?));
        for (idx, stage) in self.stages.iter().enumerate() {
            let c = &stage.client;
            if idx > 0 {
                x = self
                    .collective
                    .transfer_f32(&self.stages[idx - 1].client, x, c)?;
            }
            let rope = c.create_from_slice(bytemuck::cast_slice(&rotation));
            let norm = |x: &Handle, w: &Handle| {
                let y = c.empty(h * 4);
                launch_rmsnorm_bf16(c, x.clone(), w.clone(), y.clone(), h, eps);
                y
            };
            for (l, w) in stage.layer_range.clone().zip(&stage.layers) {
                let dev = w.device.as_ref().unwrap();
                let GpuMixerWeights::Qsa(m) = &w.mixer else {
                    unreachable!()
                };
                let input = norm(&x, &dev.pre);
                let y = match &mut state {
                    DecodeState::Device(st) => {
                        let LayerState::Qsa(ls) = &mut st.layers[l] else {
                            return Err(RuntimeError::Model("incompatible sequence state".into()));
                        };
                        let q = m.q_proj.device(c, input.clone())?;
                        let k = m.k_proj.device(c, input.clone())?;
                        let v = m.v_proj.device(c, input)?;
                        resident::attention(
                            c,
                            &mut ls.device,
                            pos,
                            q,
                            k,
                            v,
                            dev.qn.clone(),
                            dev.kn.clone(),
                            rope.clone(),
                            a.num_heads,
                            a.num_kv_heads,
                            a.head_dim,
                            eps,
                        )
                    }
                    DecodeState::Paged(pages, pool) => {
                        let [q, k, v] =
                            hybrid::project(c, input, [&m.q_proj, &m.k_proj, &m.v_proj])?;
                        let y = paged_qsa_attention_step(
                            a,
                            &q,
                            &k,
                            &v,
                            m.q_norm_w.as_deref(),
                            m.k_norm_w.as_deref(),
                            None,
                            None,
                            eps,
                            pool,
                            &mut pages[l],
                            pos,
                        )?;
                        c.create_from_slice(bytemuck::cast_slice(&y))
                    }
                };
                x = resident::add(c, x, m.o_proj.device(c, y)?, h);
                self.trigger_prefetch(l);
                let input = norm(&x, &dev.post);
                let delta = match &w.ffn {
                    GpuFfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => {
                        let gate = gate_proj.device(c, input.clone())?;
                        let up = up_proj.device(c, input)?;
                        let act = c.empty(gate_proj.m * 4);
                        launch_silu_mul(c, gate, up, act.clone(), gate_proj.m);
                        down_proj.device(c, act)?
                    }
                    GpuFfnWeights::Moe {
                        experts: TieredLayerExperts::AllVram(stack),
                        ..
                    } => {
                        let logits = dev.router.as_ref().unwrap().device(c, input.clone())?;
                        let k = self.model.moe.as_ref().unwrap().num_experts_per_tok;
                        let (ids, weights) = resident::route(c, logits, stack.num_experts, k);
                        self.telemetry
                            .tier1_hits
                            .fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                        stack.forward_device(c, input, ids, weights, k)
                    }
                    GpuFfnWeights::Moe {
                        experts, router_w, ..
                    } => {
                        let input = read_f32_handle(c, input)?;
                        let logits = crate::qwen4::linear(router_w, &input);
                        let moe = self.model.moe.as_ref().unwrap();
                        let (ids, weights) =
                            top_k_softmax(&logits, moe.num_experts_per_tok, moe.norm_topk_prob);
                        let y = experts.forward(
                            c,
                            &input,
                            &ids,
                            &weights,
                            self.prefetcher.as_ref(),
                            &self.telemetry,
                        )?;
                        c.create_from_slice(bytemuck::cast_slice(&y))
                    }
                };
                x = resident::add(c, x, delta, h);
            }
            if idx + 1 == self.stages.len() {
                return read_f32_handle(c, self.lm_head.device(c, norm(&x, final_norm))?);
            }
        }
        Err(RuntimeError::Model("empty pipeline".into()))
    }
}
