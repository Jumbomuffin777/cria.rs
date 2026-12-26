//! Open a model for many requests: plan its memory, load it, and put a scheduler on top.

use crate::RuntimeError;
use crate::blocks::BlockEngine;
use crate::dflash::{DeviceDFlash2, dflash2_reserved_bytes, is_dflash2_dir};
use crate::executor::{Executor, Limits, PAGE_TOKENS, SequentialExecutor};
use crate::expert_cache::TieredExpertConfig;
use crate::gpu_engine::{BatchEngine, GpuEngine, TuneReport};
use crate::paged_kv::KvCacheFormat;
use crate::qwen4::Lexical;
use crate::slots::{SlotConfig, SlotManager};
use crate::speculative::{
    ExternalModelDrafter, MtpDrafter, NgramLookupDrafter, SpeculativeDrafter,
};
use crate::tuning::{TuneCache, TuneDevice, Tuning};
use cria_ocp::OcpBundle;
use cria_planner::{
    ExecutionPlan, GpuDeviceInfo, KvFormat, MemoryTopology, PlanRequest, SystemProbe,
    build_auto_plan, build_plan, draft_outputs,
};
use cria_recipes::{Engine, HardwareRecipe, QuantFormat};
use cubecl::prelude::Client;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Who guesses the next tokens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DrafterChoice {
    /// The checkpoint's draft layer, or n-grams if it has none.
    #[default]
    Auto,
    Off,
    Mtp,
    Ngram,
    /// A small model with the same vocabulary, in a bundle of its own.
    Model(PathBuf),
}

impl std::str::FromStr for DrafterChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "auto" => Self::Auto,
            "off" => Self::Off,
            "mtp" => Self::Mtp,
            "ngram" => Self::Ngram,
            other => {
                let path = Path::new(other);
                if path.exists() || other.contains('/') || other.contains('\\') {
                    Self::Model(path.to_path_buf())
                } else {
                    return Err(format!(
                        "unknown drafter '{other}' (expected auto, off, mtp, ngram, or a drafter path)"
                    ));
                }
            }
        })
    }
}

/// Capacities to open a model with.
#[derive(Debug, Clone)]
pub struct ServingOptions {
    pub slots: usize,
    /// Tokens one request can hold, prompt and answer together.
    pub context: usize,
    /// Tokens per step.
    pub rows: usize,
    /// Tokens that all requests and cached prefixes hold together.
    pub kv_tokens: usize,
    /// `None` takes the most exact format that keeps all experts in VRAM.
    pub kv_format: Option<KvFormat>,
    /// Most guesses per slot and step.
    pub drafts: usize,
    pub drafter: DrafterChoice,
    /// Memory for prefix snapshots.
    pub snapshot_bytes: usize,
    /// Most VRAM to use. It never takes more than what is free.
    pub vram_budget: Option<u64>,
    pub config: SlotConfig,
    pub tuning: Tuning,
}

impl ServingOptions {
    pub fn new(slots: usize, context: usize) -> Self {
        Self {
            slots,
            context,
            rows: 64,
            kv_tokens: slots * context,
            kv_format: None,
            drafts: 0,
            drafter: DrafterChoice::Auto,
            snapshot_bytes: cria_recipes::DEFAULT_CHECKPOINT_BYTES,
            vram_budget: None,
            config: SlotConfig::default(),
            tuning: Tuning::default(),
        }
    }
}

/// A loaded model with its scheduler.
pub struct Serving {
    /// Weights of the models that [`GpuEngine`] runs.
    pub engine: Option<Arc<GpuEngine>>,
    pub slots: SlotManager,
    /// Memory plan of batched models.
    pub plan: Option<ExecutionPlan>,
    /// Kernel choices of batched models, unless tuning is off or failed.
    pub tuning: Option<TuneReport>,
}

/// Decide between the drafters. Without room for guesses there is nothing to draft.
fn choose_drafter(bundle: &OcpBundle, o: &ServingOptions) -> Result<DrafterChoice, RuntimeError> {
    let model = &bundle.manifest.model_recipe;
    let layer = match &model.decoder {
        Some(decoder) => decoder.draft.is_some(),
        None => model.qwen4.is_some() && bundle.tensor_view("mtp.fc_hidden.weight").is_ok(),
    };
    let loops = model.decoder.as_ref().and_then(|d| d.loops.as_ref());
    // Then the tokens of a step see each other's keys of the same pass, and later steps those of the
    // last pass. So guesses would change answers.
    let shared = loops.is_some_and(|l| l.share_keys);
    match &o.drafter {
        _ if o.drafts == 0 => Ok(DrafterChoice::Off),
        DrafterChoice::Auto if shared => Ok(DrafterChoice::Off),
        DrafterChoice::Mtp | DrafterChoice::Ngram | DrafterChoice::Model(_) if shared => {
            Err(RuntimeError::Model(
                "guesses need keys of their own for every pass through the loop".into(),
            ))
        }
        DrafterChoice::Auto if layer => Ok(DrafterChoice::Mtp),
        DrafterChoice::Auto => Ok(DrafterChoice::Ngram),
        DrafterChoice::Mtp if !layer => Err(RuntimeError::Model(
            "the bundle has no draft layer that this version can run".into(),
        )),
        choice => Ok(choice.clone()),
    }
}

fn with_drafter(
    mut slots: SlotManager,
    choice: &DrafterChoice,
    client: &Client,
) -> Result<SlotManager, RuntimeError> {
    let drafter: Box<dyn SpeculativeDrafter> = match choice {
        DrafterChoice::Off | DrafterChoice::Auto => return Ok(slots),
        DrafterChoice::Mtp => Box::new(MtpDrafter::default()),
        DrafterChoice::Ngram => Box::new(NgramLookupDrafter::default()),
        DrafterChoice::Model(path) if is_dflash2_dir(path) => {
            let main = slots.limits();
            let drafter = match slots.executor().device_stream() {
                Some((exec_client, stream)) => DeviceDFlash2::open_on_stream(
                    path,
                    exec_client,
                    stream,
                    main.slots,
                    main.context,
                )?,
                None => DeviceDFlash2::open(path, client.clone(), main.slots, main.context)?,
            };
            let cfg = drafter.config();
            if cfg.vocab_size != main.vocab {
                return Err(RuntimeError::Model(format!(
                    "the DFlash-2 drafter knows {} tokens, but the model knows {}",
                    cfg.vocab_size, main.vocab
                )));
            }
            slots.executor_mut().watch(&cfg.target_layer_ids)?;
            Box::new(drafter)
        }
        DrafterChoice::Model(path) => {
            let main = slots.limits();
            let engine = GpuEngine::load_single(open_draft_model(path)?, client.clone())?;
            let vocab = engine.model.dimensions.vocab_size;
            if vocab != main.vocab {
                return Err(RuntimeError::Model(format!(
                    "the draft model knows {vocab} tokens, but the model knows {}",
                    main.vocab
                )));
            }
            let limits = Limits {
                outputs: main.slots,
                pages: main.slots * main.context.div_ceil(PAGE_TOKENS),
                drafts: 0,
                snapshots: main.slots,
                ..main
            };
            let format = KvCacheFormat::F32Exact;
            let executor = SequentialExecutor::new(Arc::new(engine), format, limits);
            Box::new(ExternalModelDrafter::new(Box::new(executor))?)
        }
    };
    Ok(slots.with_drafter(drafter))
}

fn open_draft_model(path: &Path) -> Result<Arc<OcpBundle>, RuntimeError> {
    let bundle = OcpBundle::open(path)
        .map_err(|e| RuntimeError::Model(format!("draft model {}: {e}", path.display())))?;
    Ok(Arc::new(bundle))
}

/// Plan `bundle` for device `gpu` of `topology`.
pub fn plan_serving(
    bundle: &OcpBundle,
    probe: &SystemProbe,
    gpu: usize,
    o: &ServingOptions,
) -> Result<ExecutionPlan, RuntimeError> {
    let fail = |e: &dyn std::fmt::Display| RuntimeError::Model(format!("planning failed: {e}"));
    let mut topology = MemoryTopology::from_probe(probe);
    topology.gpus.retain(|g| g.index == gpu);
    // A draft model takes its share before the model is placed.
    let reserved = match choose_drafter(bundle, o)? {
        DrafterChoice::Model(path) if is_dflash2_dir(&path) => {
            let rows = o.rows.max(o.slots * (1 + o.drafts));
            dflash2_reserved_bytes(&path, o.slots, o.context, rows)?
        }
        DrafterChoice::Model(path) => {
            let draft = open_draft_model(&path)?;
            let tensors = draft.manifest.tensors.iter();
            tensors
                .map(|t| t.data_len + t.scale_len + t.offset_len)
                .sum::<u64>()
        }
        _ => 0,
    };
    let device = probe.gpus.iter().find(|g| g.index == gpu);
    let free = device.map(|d| d.free_vram_bytes.unwrap_or(d.total_vram_bytes));
    let budget = match (o.vram_budget.or(free), reserved) {
        (_, 0) => o.vram_budget,
        (budget, reserved) => budget.map(|b| b.saturating_sub(reserved)),
    };
    let hardware = HardwareRecipe::from_toml_str(include_str!(
        "../../../recipes/hardware/nvidia-sm89-ada.toml"
    ))
    .map_err(|e| fail(&e))?;
    let request = PlanRequest {
        context_len: o.context,
        slots: o.slots,
        checkpoint_budget_bytes: o.snapshot_bytes,
        batch_rows: o.rows,
        drafts: o.drafts,
        draft_layer: choose_drafter(bundle, o)? == DrafterChoice::Mtp,
        kv_tokens: Some(o.kv_tokens),
        vram_budget_override: budget,
        int8_kv: o.kv_format == Some(KvFormat::Int8),
        kv_cache_dtype: match o.kv_format {
            Some(KvFormat::Fp16) => Some(QuantFormat::Fp16),
            Some(KvFormat::Fp8) => Some(QuantFormat::Fp8E4m3),
            _ => None,
        },
        ..PlanRequest::default()
    };
    let build = if o.kv_format.is_some() {
        build_plan
    } else {
        build_auto_plan
    };
    let m = &bundle.manifest;
    build(
        &m.model_recipe,
        &m.quant_recipe,
        &hardware,
        &topology,
        &request,
        Some(m),
    )
    .map_err(|e| fail(&e))
}

/// Load `bundle` on one device. `gpu` is its index in the probe.
pub fn open_serving(
    bundle: Arc<OcpBundle>,
    client: Client,
    probe: &SystemProbe,
    gpu: usize,
    o: &ServingOptions,
) -> Result<Serving, RuntimeError> {
    if bundle.manifest.model_recipe.engine() != Engine::Sequential {
        let plan = plan_serving(&bundle, probe, gpu, o)?;
        return open_planned(bundle, client, probe, gpu, plan, o);
    }
    let drafter = choose_drafter(&bundle, o)?;
    let engine = Arc::new(GpuEngine::load_single(bundle, client.clone())?);
    let format = match o.kv_format {
        None | Some(KvFormat::F32) => KvCacheFormat::F32Exact,
        Some(KvFormat::Fp16) => KvCacheFormat::Fp16,
        Some(KvFormat::Int8) => KvCacheFormat::Int8,
        Some(KvFormat::Fp8) => KvCacheFormat::Fp8E4m3,
    };
    let limits = Limits {
        slots: o.slots,
        rows: o.rows.max(o.slots * (1 + o.drafts)),
        outputs: draft_outputs(o.slots, o.drafts),
        context: o.context,
        pages: o.kv_tokens.div_ceil(PAGE_TOKENS),
        drafts: o.drafts,
        snapshots: 0,
        // Filled in from the model.
        vocab: 0,
        recurrent: false,
    };
    let mut executor = SequentialExecutor::new(Arc::clone(&engine), format, limits);
    if executor.limits().recurrent {
        let bytes = executor.snapshot_bytes().max(1);
        let limits = Limits {
            snapshots: o.snapshot_bytes / bytes,
            ..limits
        };
        executor = SequentialExecutor::new(Arc::clone(&engine), format, limits);
    }
    let slots = SlotManager::new(Box::new(executor), o.config);
    Ok(Serving {
        slots: with_drafter(slots, &drafter, &client)?,
        engine: Some(engine),
        plan: None,
        tuning: None,
    })
}

/// Load a model with a finished plan for batched steps. The plan replaces the capacities in `o`.
pub fn open_planned(
    bundle: Arc<OcpBundle>,
    client: Client,
    probe: &SystemProbe,
    gpu: usize,
    plan: ExecutionPlan,
    o: &ServingOptions,
) -> Result<Serving, RuntimeError> {
    let batch = plan
        .batch
        .ok_or_else(|| RuntimeError::Model("the plan has no batched steps".into()))?;
    let drafter = match choose_drafter(&bundle, o)? {
        // The plan decides whether there is memory for the draft layer.
        DrafterChoice::Mtp if !batch.shape.draft_layer => DrafterChoice::Ngram,
        choice => choice,
    };
    if bundle.manifest.model_recipe.engine() == Engine::Blocks {
        let short = plan.gpus.iter().map(|g| -g.headroom_bytes).max();
        if let Some(short) = short.filter(|&bytes| bytes > 0) {
            return Err(RuntimeError::Model(format!(
                "the model needs {:.1} GiB more VRAM. Try fewer slots, a shorter context or smaller keys and values",
                short as f64 / (1u64 << 30) as f64
            )));
        }
        let executor = BlockEngine::new(bundle, client.clone(), batch.shape.into())?;
        let slots = SlotManager::new(Box::new(executor), o.config);
        return Ok(Serving {
            engine: None,
            slots: with_drafter(slots, &drafter, &client)?,
            plan: Some(plan),
            tuning: None,
        });
    }
    warm_tables(&bundle);
    let tiers = TieredExpertConfig::default();
    let engine = GpuEngine::from_plan(bundle, &plan, |_| Ok(client.clone()), tiers)?;
    let mut executor = engine.batch(batch.shape.into())?;
    // The device has its copy now.
    engine.release_pages();
    let device = probe.gpus.iter().find(|g| g.index == gpu);
    let tuning = device.and_then(|d| tune(&mut executor, d, client.name(), &o.tuning));
    let slots = SlotManager::new(Box::new(executor), o.config);
    Ok(Serving {
        engine: Some(Arc::new(engine)),
        slots: with_drafter(slots, &drafter, &client)?,
        plan: Some(plan),
        tuning,
    })
}

/// Use the fastest kernels for this device. The first start measures them, which takes a while. If
/// anything goes wrong, the built-in choices give the same results at a lower speed.
fn tune(
    engine: &mut BatchEngine,
    gpu: &GpuDeviceInfo,
    backend: &str,
    tuning: &Tuning,
) -> Option<TuneReport> {
    let path = tuning.path()?;
    let mut measure = || {
        let mut cache = TuneCache::open(&path, TuneDevice::new(gpu, backend))?;
        let report = engine.tune(Some(&cache), false)?;
        cache.store(report.new_winners())?;
        Ok(report)
    };
    measure()
        .inspect_err(|e: &RuntimeError| tracing::warn!("kernels are not tuned: {e}"))
        .ok()
}

/// Read the n-gram tables into the system's file cache, in the background and only if most of the
/// free memory stays free. Every token needs rows from random places, and each one that is not in
/// memory waits for the disk. The system takes the cache back whenever a program needs memory.
fn warm_tables(bundle: &Arc<OcpBundle>) {
    let names = Lexical::table_names(&bundle.manifest.model_recipe);
    let len = |name: &String| Some(bundle.tensor_view(name).ok()?.data.len() as u64);
    let bytes: u64 = names.iter().filter_map(len).sum();
    let free = sysinfo::System::new().map_or(0, |mut system| {
        system.refresh_memory();
        system.available_memory()
    });
    if bytes == 0 || free < 2 * bytes {
        return;
    }
    let bundle = Arc::clone(bundle);
    let read = move || {
        for name in names {
            if let Err(e) = bundle.read_ahead(&name) {
                tracing::debug!("n-gram tables are not cached: {e}");
                return;
            }
        }
    };
    // Without the thread, lookups are only slower.
    let _ = std::thread::Builder::new()
        .name("cria-warm".into())
        .spawn(read);
}
