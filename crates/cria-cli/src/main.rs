//! `cria` CLI entrypoint (`probe`, `pack`, `inspect`, `plan`, `bench`, `run`, `serve`).

#[cfg(any(feature = "vulkan", feature = "cuda"))]
mod serve;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use cria_kernels::{
    BackendKind, detect_cpu_simd_isa, dot_mxfp4_row_scalar, dot_mxfp8_row_scalar, matvec_mxfp4_cpu,
    matvec_mxfp8_cpu, quant_scheme_for,
};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_kernels::{
    launch_gemv_mxfp4, launch_gemv_mxfp8, launch_grouped_moe_down_reduce_mxfp4,
    launch_grouped_moe_gate_up_swiglu_mxfp4,
};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_ocp::dequantize_tensor;
use cria_ocp::{
    OcpBundle, PackOptions, PackReport, open_source, open_source_of, pack_bundle, plan_bundle,
    quantize_tensor,
};
#[cfg(feature = "vulkan")]
use cria_planner::VulkanPlace;
use cria_planner::{
    ExecutionPlan, MemoryTopology, PlanRequest, build_auto_plan, build_plan, probe_system,
};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_planner::{GpuDeviceInfo, KvFormat, SystemProbe};
use cria_recipes::{HardwareRecipe, ModelRecipe, QuantFormat, QuantRecipe};
use cria_runtime::{
    ChatMessage, CriaTokenizer, HostBlocks, Limits, PAGE_TOKENS, Qwen4State, ReasoningEffort,
    ReferenceEngine, SlotConfig, SlotManager, Tuning, top1_argmax,
};
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use cria_runtime::{
    DrafterChoice, GpuEngine, Request, Sampling, Serving, ServingOptions, SlotMetrics, SlotStatus,
    StepTimes, TieredExpertConfig, kl_divergence, open_planned, open_serving,
};
use std::collections::HashSet;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Guesses per slot and step that suit most texts.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
const DRAFTS: usize = 5;

#[derive(Parser)]
#[command(
    name = "cria",
    version,
    about = "Universal OCP Microscaling intake, multi-GPU/3-tier planner, and cross-vendor LLM runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// How to run a model with looped layers.
#[derive(clap::Args, Clone, Copy)]
struct LoopArgs {
    /// Passes through the looped layers, for models that have them. More take longer and answer better.
    /// By default as many as the checkpoint says.
    #[arg(long)]
    passes: Option<usize>,
    /// Only keep the keys and values of the last pass. That saves memory, but answers can differ a
    /// little, and there are no guesses.
    #[arg(long)]
    share_loop_keys: bool,
}

fn open_bundle(path: &Path, loops: LoopArgs) -> Result<Arc<OcpBundle>> {
    let mut bundle = OcpBundle::open(path)?;
    let decoder = &mut bundle.manifest.model_recipe.decoder;
    match decoder {
        Some(decoder) => decoder.set_loop(loops.passes, loops.share_loop_keys)?,
        None if loops.passes.is_some() || loops.share_loop_keys => {
            bail!("this model has no loop")
        }
        None => {}
    }
    Ok(Arc::new(bundle))
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Probe local GPUs (CUDA, Vulkan/Metal), CPU SIMD, RAM, and storage throughput.
    Probe {
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
        /// Run a quick 32 MiB sequential + random 4 KiB read benchmark.
        #[arg(long)]
        bench_io: bool,
    },
    /// Stream-pack a Safetensors checkpoint or GGUF file into a canonical `.cria` OCP bundle.
    Pack {
        #[arg(long)]
        input: PathBuf,
        /// Model recipe. By default it follows from the configuration in `--input`.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Quantization recipe. By default all weights keep the format they were published in.
        #[arg(long)]
        quant: Option<PathBuf>,
        #[arg(long, required_unless_present = "dry_run")]
        output: Option<PathBuf>,
        /// Check every tensor and lay out the bundle, but read no weights and write nothing.
        #[arg(long)]
        dry_run: bool,
        /// Maximum shard size in GiB before rolling to a new `.ocp` file.
        #[arg(long, default_value_t = 4.0)]
        max_shard_gb: f64,
        /// Verify SHA-256 digests of every shard after packing.
        #[arg(long, default_value_t = true)]
        verify: bool,
        /// Skip copying `tokenizer.json` / `tokenizer_config.json` from the input directory.
        #[arg(long, default_value_t = false)]
        no_copy_tokenizer: bool,
    },
    /// Inspect a packed `.cria` bundle manifest and optionally verify SHA-256 digests.
    Inspect {
        bundle: PathBuf,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        json: bool,
    },
    /// Plan asymmetric multi-GPU + 3-tier VRAM/RAM/NVMe placement.
    Plan {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        quant: PathBuf,
        #[arg(long)]
        hardware: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        /// Simulated GPU VRAM sizes (comma-separated, e.g. `24G,12G` or `24G,16G,8G`).
        #[arg(long)]
        simulate_vram: Option<String>,
        /// Simulated host RAM size (e.g. `64G`).
        #[arg(long)]
        simulate_ram: Option<String>,
        #[arg(long, default_value_t = 32768)]
        context_len: usize,
        #[arg(long, default_value_t = 1)]
        slots: usize,
        #[arg(long, default_value_t = 256)]
        checkpoint_mib: usize,
        /// `auto`, `f32`, `fp16`, `int8` or `fp8`. `auto` keeps all experts in VRAM if it can.
        #[arg(long, default_value = "auto")]
        kv_format: String,
        /// Tokens per batched step. Zero plans the token-by-token path.
        #[arg(long, default_value_t = 64)]
        rows: usize,
        /// Tokens that all slots share. By default every slot can fill its context.
        #[arg(long)]
        kv_tokens: Option<usize>,
        /// Drafted tokens per slot and step.
        #[arg(long, default_value_t = 0)]
        drafts: usize,
        /// Most VRAM to use, for example `20G`. By default the engine may use all that is free.
        #[arg(long)]
        vram_budget: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Run a forward-pass decode loop on a packed `.cria` bundle.
    Run {
        #[arg(long)]
        bundle: PathBuf,
        /// Text prompt (requires `tokenizer.json` inside `--bundle` or via `--tokenizer`).
        #[arg(long)]
        prompt: Option<String>,
        /// Optional system prompt applied with the chat template when `--prompt` is set.
        #[arg(long)]
        system: Option<String>,
        /// Skip chat template formatting and tokenize `--prompt` verbatim.
        #[arg(long, default_value_t = false)]
        raw_prompt: bool,
        /// Qwen4 thinking level for `--prompt`: `off`, `low`, `high` or `xhigh`.
        #[arg(long, default_value_t = ReasoningEffort::Off)]
        reasoning_effort: ReasoningEffort,
        /// Path to `tokenizer.json` (or directory containing it).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Comma-separated prompt token IDs (used when `--prompt` is omitted).
        #[arg(long, default_value = "1,42,7,19")]
        prompt_tokens: String,
        #[arg(long, default_value_t = 8)]
        max_tokens: usize,
        /// Concurrent agent slots sharing a Radix-Tree Prefix Cache (`--slots N`).
        #[arg(long, default_value_t = 1)]
        slots: usize,
        #[arg(long, default_value_t = 256)]
        checkpoint_mib: usize,
        /// ExecutionPlan JSON emitted by plan --json, indices refer to the selected backend.
        #[arg(long)]
        plan: Option<PathBuf>,
        /// Additional independent raw token sequences (CSV). One sequence per flag.
        #[arg(long)]
        extra_tokens: Vec<String>,
        /// Cap Tier-1 VRAM routed experts per layer (enables 3-tier cache + CPU SIMD overflow).
        #[arg(long)]
        max_vram_experts: Option<usize>,
        /// Cap Tier-2 RAM routed experts per layer.
        #[arg(long)]
        max_ram_experts: Option<usize>,
        /// KV cache precision: `auto`, `f32`, `fp16`, `int8` or `fp8`.
        #[arg(long, default_value = "auto")]
        kv_format: String,
        /// Where the fastest kernels of this device are kept: `auto`, `off` or a file. The first start
        /// with a new device or driver measures them.
        #[arg(long, default_value = "auto")]
        tuning: Tuning,
        /// Who guesses the next tokens: `auto`, `mtp`, `ngram`, `off`, or a drafter checkpoint path (e.g. DFlash-2). Guesses never change an answer.
        #[arg(long, default_value = "auto")]
        drafter: String,
        /// Bundle or DFlash-2 checkpoint directory of a drafter model with the same vocabulary.
        #[arg(long)]
        draft: Option<PathBuf>,
        /// Most guesses per slot and step (defaults to min(block_size - 1, 7) for DFlash-2, or 5 otherwise).
        #[arg(long)]
        drafts: Option<usize>,
        /// Most VRAM to use, for example `20G`. By default the engine may use all that is free.
        #[arg(long)]
        vram_budget: Option<String>,
        /// Execution backend: `vulkan`, `cuda`, or `reference`.
        #[arg(long, default_value = "vulkan")]
        backend: String,
        /// GPU to use, by its number in `cria probe`. By default it is the first discrete one.
        #[arg(long)]
        gpu: Option<usize>,
        #[command(flatten)]
        loops: LoopArgs,
        /// Optional BF16 Safetensors checkpoint to verify KL-divergence & top-1 parity against.
        #[arg(long)]
        verify_parity: Option<PathBuf>,
    },
    /// Serve a bundle over HTTP with the chat APIs of OpenAI and Anthropic.
    #[cfg(any(feature = "vulkan", feature = "cuda"))]
    Serve(serve::ServeArgs),
    /// Measure how a long prompt slows down other slots that are decoding.
    BenchServing {
        #[arg(long)]
        bundle: PathBuf,
        /// Text to take prompts from. It must be longer than all prompts together.
        #[arg(long)]
        text: PathBuf,
        #[arg(long, default_value = "cuda")]
        backend: String,
        /// GPU to use, by its number in `cria probe`. By default it is the first discrete one.
        #[arg(long)]
        gpu: Option<usize>,
        /// Slots that decode during the whole measurement.
        #[arg(long, default_value_t = 7)]
        decoding: usize,
        /// Tokens of the long prompt.
        #[arg(long, default_value_t = 32768)]
        prefill: usize,
        /// Steps to measure before the long prompt arrives.
        #[arg(long, default_value_t = 400)]
        steps: usize,
        /// Largest share of a decode step that prompt tokens may add.
        #[arg(long, default_value_t = 0.08)]
        max_slowdown: f64,
        #[arg(long, default_value = "auto")]
        kv_format: String,
        /// Where the fastest kernels of this device are kept: `auto`, `off` or a file. The first start
        /// with a new device or driver measures them.
        #[arg(long, default_value = "auto")]
        tuning: Tuning,
        #[arg(long)]
        vram_budget: Option<String>,
    },
    /// Answer typical prompts with and without guesses, and compare speed and tokens.
    BenchDrafts {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long, default_value = "cuda")]
        backend: String,
        /// GPU to use, by its number in `cria probe`. By default it is the first discrete one.
        #[arg(long)]
        gpu: Option<usize>,
        /// Requests that decode side by side. More than one measures the total speed.
        #[arg(long, default_value_t = 1)]
        slots: usize,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Who guesses the next tokens: `auto`, `mtp`, `ngram`, `off`, or a drafter checkpoint path (e.g. DFlash-2). Guesses never change an answer.
        #[arg(long, default_value = "auto")]
        drafter: String,
        /// Bundle or DFlash-2 checkpoint directory of a drafter model with the same vocabulary.
        #[arg(long)]
        draft: Option<PathBuf>,
        /// Most guesses per slot and step (defaults to min(block_size - 1, 7) for DFlash-2, or 5 otherwise).
        #[arg(long)]
        drafts: Option<usize>,
        /// Zero is greedy.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 3)]
        rounds: usize,
        #[arg(long)]
        vram_budget: Option<String>,
    },
    /// Standalone bandwidth & throughput microbenchmarks.
    Bench {
        /// Operation: `gemv-mxfp4`, `gemv-mxfp8`, `grouped-moe`, or `pack`.
        #[arg(long, default_value = "gemv-mxfp4")]
        op: String,
        /// Backend: `vulkan` or `cuda`.
        #[arg(long, default_value = "vulkan")]
        backend: String,
        /// GPU to use, by its number in `cria probe`. By default it is the first discrete one.
        #[arg(long)]
        gpu: Option<usize>,
        #[arg(long, default_value_t = 32768)]
        m: usize,
        #[arg(long, default_value_t = 16384)]
        k: usize,
        /// Batch rows (`1` for decode, `16` for DFlash-2 verify, `64` for prefill).
        #[arg(long, default_value_t = 1)]
        rows: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = 5)]
        warmup: usize,
    },
}

fn main() -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env();
    let usual = "error,cria_runtime=warn,cria_server=info";
    tracing_subscriber::fmt()
        .with_env_filter(filter.unwrap_or_else(|_| usual.into()))
        .with_target(false)
        // Results go to the standard output, and some of them are read by programs.
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Probe { json, bench_io } => {
            let probe = probe_system(bench_io);
            if json {
                println!("{}", serde_json::to_string_pretty(&probe)?);
            } else {
                println!("=== cria.rs Hardware Probe ===");
                println!(
                    "CPU: {} ({}C / {}T) SIMD=[{}]",
                    probe.cpu.brand,
                    probe.cpu.physical_cores,
                    probe.cpu.logical_threads,
                    probe.cpu.simd_features.join(", ")
                );
                println!(
                    "RAM: {:.1} GiB total / {:.1} GiB available",
                    gb(probe.total_ram_bytes),
                    gb(probe.available_ram_bytes)
                );
                if let Some(commit) = probe.available_commit_bytes {
                    println!("Memory that Windows can still back: {:.1} GiB", gb(commit));
                }
                println!("GPUs ({}):", probe.gpus.len());
                for g in &probe.gpus {
                    let cc = g
                        .compute_capability
                        .map(|(mj, mn)| format!("sm_{mj}{mn}"))
                        .unwrap_or_else(|| "-".into());
                    let free = g
                        .free_vram_bytes
                        .map(|b| format!(" ({:.1} free)", gb(b)))
                        .unwrap_or_default();
                    let lanes = match g.subgroup_lanes {
                        Some((least, most)) if least < most => format!(" | {least}-{most} lanes"),
                        Some((lanes, _)) => format!(" | {lanes} lanes"),
                        None => String::new(),
                    };
                    println!(
                        "  [{}] {} | {} | {:.1} GiB VRAM{free} | {} | cuda={} vulkan={} metal={}{lanes}",
                        g.index,
                        g.name,
                        g.vendor,
                        gb(g.total_vram_bytes),
                        cc,
                        g.supports_cuda,
                        g.supports_vulkan,
                        g.supports_metal
                    );
                }
                println!(
                    "Compiled CubeCL runtimes: [{}]",
                    compiled_backends()
                        .iter()
                        .map(|b| format!("{b:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                if !probe.storage.is_empty() {
                    println!("Storage:");
                    // Servers mount a disk in many places, and containers bring empty mounts.
                    let mut listed = HashSet::new();
                    for s in &probe.storage {
                        if s.total_bytes == 0 || !listed.insert((&s.name, s.total_bytes)) {
                            continue;
                        }
                        let io = match (s.seq_read_mb_s, s.rand_4k_read_mb_s) {
                            (Some(seq), Some(rnd)) => {
                                format!(" | seq={seq:.0} MB/s rand4k={rnd:.0} MB/s")
                            }
                            _ => String::new(),
                        };
                        println!(
                            "  {} ({}) {} | {:.0} GiB free / {:.0} GiB{io}",
                            s.mount_point,
                            s.kind,
                            s.name,
                            gb(s.available_bytes),
                            gb(s.total_bytes)
                        );
                    }
                }
            }
        }
        Commands::Pack {
            input,
            model,
            quant,
            output,
            dry_run,
            max_shard_gb,
            verify,
            no_copy_tokenizer,
        } => {
            let model_recipe = match model {
                Some(path) => ModelRecipe::from_file(&path)
                    .with_context(|| format!("failed to load model recipe {}", path.display()))?,
                None => cria_recipes::arch::recipe_of(&input)
                    .context("without --model, the input needs a config.json or params.json")?,
            };
            let quant_recipe = match quant {
                Some(path) => QuantRecipe::from_file(&path)
                    .with_context(|| format!("failed to load quant recipe {}", path.display()))?,
                None => QuantRecipe::native(),
            };
            let source = open_source_of(&input, &model_recipe)
                .with_context(|| format!("failed to open source {}", input.display()))?;
            let opts = PackOptions {
                max_shard_bytes: (max_shard_gb * 1024.0 * 1024.0 * 1024.0) as u64,
                verify,
            };
            for (why, count) in source.skipped() {
                println!("Left out: {count} tensors ({why})");
            }
            let Some(output) = output.filter(|_| !dry_run) else {
                let (_, report) =
                    plan_bundle(source.as_ref(), &model_recipe, &quant_recipe, &opts)?;
                println!("{} fits {}. Nothing was written.", input.display(), {
                    model_recipe
                        .meta
                        .display_name
                        .unwrap_or(model_recipe.meta.id)
                });
                print_pack_report(&report);
                return Ok(());
            };
            let report = pack_bundle(source.as_ref(), &model_recipe, &quant_recipe, &output, opts)?;
            if !no_copy_tokenizer && input.is_dir() {
                // Qwen4 keeps the Hugging Face tokenizer files in a subdirectory.
                let compat = input.join("tokenizer-compat");
                let tokenizer_dir = if input.join("tokenizer.json").exists()
                    || input.join("tekken.json").exists()
                {
                    &input
                } else {
                    &compat
                };
                for (dir, fname) in [
                    (tokenizer_dir, "tokenizer.json"),
                    (tokenizer_dir, "tekken.json"),
                    (tokenizer_dir, "tokenizer_config.json"),
                    (tokenizer_dir, "chat_template.jinja"),
                    (&input, "generation_config.json"),
                ] {
                    let src_f = dir.join(fname);
                    if src_f.exists() {
                        std::fs::copy(&src_f, output.join(fname))?;
                    }
                }
            }
            println!("Packed {} -> {}", input.display(), output.display());
            print_pack_report(&report);
            println!(
                "  Time: {:.2}s ({:.1} MB/s)",
                report.elapsed_secs, report.throughput_mb_s
            );
        }
        Commands::Inspect {
            bundle,
            verify,
            json,
        } => {
            let b = OcpBundle::open(&bundle)?;
            if verify {
                b.verify_all_sha256()?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&b.manifest)?);
            } else {
                println!(
                    "Bundle: {} | model={} | quant={} | source={}",
                    bundle.display(),
                    b.manifest.model_recipe.meta.id,
                    b.manifest.quant_recipe.meta.id,
                    b.manifest.source.format
                );
                let native_cubek = b
                    .manifest
                    .tensors
                    .iter()
                    .filter(|t| quant_scheme_for(t.format).is_some())
                    .count();
                println!(
                    "  Shards: {} | Tensors: {} | Expert slices: {} | Native cubek QuantScheme: {}/{}{}",
                    b.manifest.shards.len(),
                    b.manifest.tensors.len(),
                    b.manifest.expert_slices.len(),
                    native_cubek,
                    b.manifest.tensors.len(),
                    if verify { " | SHA-256: OK" } else { "" }
                );
                for s in &b.manifest.shards {
                    println!(
                        "  [shard {}] {} ({}, {:.2} MiB) sha256={}",
                        s.index,
                        s.path,
                        s.tier_group,
                        mb(s.byte_len),
                        &s.payload_sha256[..16]
                    );
                }
            }
        }
        Commands::Plan {
            model,
            quant,
            hardware,
            bundle,
            simulate_vram,
            simulate_ram,
            context_len,
            slots,
            checkpoint_mib,
            kv_format,
            rows,
            kv_tokens,
            drafts,
            vram_budget,
            json,
        } => {
            let model_recipe = ModelRecipe::from_file(&model)?;
            let quant_recipe = QuantRecipe::from_file(&quant)?;
            let hw_recipe = match hardware {
                Some(path) => HardwareRecipe::from_file(path)?,
                None => HardwareRecipe::from_file("recipes/hardware/nvidia-sm89-ada.toml")?,
            };
            let manifest = match bundle {
                Some(path) => Some(OcpBundle::open(path)?.manifest),
                None => None,
            };

            let topo = if let Some(csv) = simulate_vram {
                let vrams: Vec<u64> = csv
                    .split(',')
                    .map(|s| parse_bytes(s.trim()))
                    .collect::<Result<Vec<_>>>()?;
                let ram = match simulate_ram {
                    Some(s) => parse_bytes(&s)?,
                    None => 64 * 1024 * 1024 * 1024,
                };
                MemoryTopology::from_simulated_vram(&vrams, ram, 16.0)
            } else {
                let probe = probe_system(false);
                MemoryTopology::from_probe(&probe)
            };

            let req = PlanRequest {
                context_len,
                slots,
                checkpoint_budget_bytes: checkpoint_mib
                    .checked_mul(1 << 20)
                    .context("checkpoint budget overflow")?,
                int8_kv: kv_format == "int8",
                kv_cache_dtype: match kv_format.as_str() {
                    "auto" | "f32" | "int8" => None,
                    "fp8" => Some(QuantFormat::Fp8E4m3),
                    "fp16" => Some(QuantFormat::Fp16),
                    _ => bail!("invalid KV format"),
                },
                batch_rows: rows,
                drafts,
                kv_tokens,
                vram_budget_override: vram_budget.as_deref().map(parse_bytes).transpose()?,
                ..PlanRequest::default()
            };
            let build = if kv_format == "auto" {
                build_auto_plan
            } else {
                build_plan
            };
            let plan = build(
                &model_recipe,
                &quant_recipe,
                &hw_recipe,
                &topo,
                &req,
                manifest.as_ref(),
            )?;

            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!("=== cria.rs Execution Plan ===");
                println!(
                    "Model: {} | Quant: {} | Parallelism: {:?} | Collective: {}",
                    plan.model_id, plan.quant_id, plan.parallelism, plan.collective_transport
                );
                println!(
                    "Fits core in VRAM: {} | Core GPU weights: {:.2} GiB | PLE ({:?}): {:.2} GiB",
                    plan.fits_core_in_vram,
                    gb(plan.tiers.core_gpu_weights_bytes),
                    plan.tiers.ple_tier,
                    gb(plan.tiers.ple_bytes)
                );
                println!(
                    "Tiers: T1 VRAM={:.2} GiB | T2 RAM={:.2} GiB | T3 NVMe={:.2} GiB | KV/State={:.2} GiB",
                    gb(plan.tiers.tier1_vram_bytes),
                    gb(plan.tiers.tier2_ram_bytes),
                    gb(plan.tiers.tier3_nvme_bytes),
                    gb(plan.tiers.kv_and_deltanet_state_bytes)
                );
                for g in &plan.gpus {
                    println!(
                        "  GPU {} ({}) | share={:.1}% | layers={:?} | core={:.2} GiB | kv/state={:.2} GiB | hot_exp={:.2} GiB ({}/{}) | headroom={:.2} GiB",
                        g.gpu_index,
                        g.name,
                        g.weight_share_ratio * 100.0,
                        (
                            g.assigned_layers.first().copied().unwrap_or(0),
                            g.assigned_layers.last().copied().unwrap_or(0)
                        ),
                        gb(g.core_weights_bytes),
                        gb(g.kv_and_state_bytes),
                        gb(g.hot_expert_cache_bytes),
                        g.hot_experts_resident,
                        g.total_routed_experts_assigned,
                        g.headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
                print_batch_plan(&plan);
                for w in &plan.warnings {
                    println!("  WARNING: {w}");
                }
            }
        }
        Commands::Run {
            bundle,
            prompt,
            system,
            raw_prompt,
            reasoning_effort,
            tokenizer,
            prompt_tokens,
            max_tokens,
            slots,
            checkpoint_mib,
            plan,
            extra_tokens,
            max_vram_experts,
            max_ram_experts,
            kv_format,
            tuning,
            drafter,
            draft,
            drafts,
            vram_budget,
            backend,
            gpu,
            loops,
            verify_parity,
        } => {
            let tok_opt = if let Some(ref tp) = tokenizer {
                if tp.is_dir() {
                    Some(CriaTokenizer::from_dir(tp)?)
                } else {
                    let cfg = tp.parent().map(|d| d.join("tokenizer_config.json"));
                    Some(CriaTokenizer::from_files(tp, cfg.as_deref())?)
                }
            } else if bundle.join("tokenizer.json").exists() || bundle.join("tekken.json").exists()
            {
                Some(CriaTokenizer::from_dir(&bundle)?)
            } else {
                None
            };

            let ocp = open_bundle(&bundle, loops)?;
            let model = ocp.manifest.model_recipe.clone();
            let prompt_ids: Vec<u32> = if let Some(ref text) = prompt {
                let tok = tok_opt.as_ref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--prompt requires tokenizer.json inside {} or passed via --tokenizer",
                        bundle.display()
                    )
                })?;
                let msgs: Vec<_> = [("system", system.as_ref()), ("user", Some(text))]
                    .into_iter()
                    .filter_map(|(role, content)| {
                        Some(ChatMessage {
                            role: role.into(),
                            content: content?.clone(),
                            ..Default::default()
                        })
                    })
                    .collect();
                if raw_prompt {
                    tok.encode(text)?
                } else {
                    tok.encode_chat(&model, &msgs, &[], reasoning_effort)?
                }
            } else {
                prompt_tokens
                    .split(',')
                    .map(|s| s.trim().parse::<u32>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .context("invalid --prompt-tokens CSV")?
            };
            let eos_ids = tok_opt
                .as_ref()
                .map(CriaTokenizer::eos_token_ids)
                .unwrap_or_default();

            if slots == 0 || extra_tokens.len() >= slots || prompt_ids.is_empty() {
                bail!("require one nonempty prompt and enough slots");
            }
            if backend == "reference" {
                if plan.is_some() || slots != 1 || !matches!(kv_format.as_str(), "auto" | "f32") {
                    bail!("reference backend supports only a single f32 slot without a GPU plan");
                }
                if model.engine() == cria_recipes::Engine::Blocks {
                    let generated = run_blocks_on_host(ocp, &prompt_ids, max_tokens, &eos_ids)?;
                    match &tok_opt {
                        Some(tok) => {
                            println!("Output (reference): {}", tok.decode(&generated, true)?)
                        }
                        None => println!("Generated tokens (reference): {generated:?}"),
                    }
                    return Ok(());
                }
                let mut state = Qwen4State::new(&model);
                let src = open_source(verify_parity.as_deref().unwrap_or(&bundle))?;
                let eng = ReferenceEngine::from_source(model, src.as_ref())?;
                let mut generated = Vec::new();
                let mut last_logits = Vec::new();
                for &tok in &prompt_ids {
                    last_logits = eng.forward_token(tok, &mut state)?;
                }
                for _ in 0..max_tokens {
                    let next = top1_argmax(&last_logits) as u32;
                    generated.push(next);
                    if eos_ids.contains(&next) {
                        break;
                    }
                    last_logits = eng.forward_token(next, &mut state)?;
                }
                if let Some(ref tok) = tok_opt {
                    println!("Output (reference): {}", tok.decode(&generated, true)?);
                } else {
                    println!("Generated tokens (reference): {generated:?}");
                }
                return Ok(());
            }

            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            {
                let snapshot_bytes = checkpoint_mib
                    .checked_mul(1 << 20)
                    .context("checkpoint budget overflow")?;
                let mut prompts = vec![prompt_ids.clone()];
                for csv in extra_tokens {
                    let ids = csv.split(',').map(|s| s.trim().parse::<u32>());
                    prompts.push(ids.collect::<Result<Vec<_>, _>>()?);
                }
                let longest = prompts.iter().map(Vec::len).max().unwrap_or(0) + max_tokens;
                let plan: Option<ExecutionPlan> = plan
                    .map(|path| anyhow::Ok(serde_json::from_slice(&std::fs::read(path)?)?))
                    .transpose()?;
                if let Some(spec) = &plan
                    && (spec.slots != slots
                        || (kv_format != "auto" && spec.kv_format != kv_format)
                        || spec.checkpoint_limit != snapshot_bytes
                        || longest > spec.context_len)
                {
                    bail!("run settings differ from the plan or exceed its context length");
                }
                let t_load = Instant::now();
                let tiered = max_vram_experts.is_some() || max_ram_experts.is_some();
                let batched = match &plan {
                    Some(plan) => plan.batch.is_some(),
                    None => match model.engine() {
                        cria_recipes::Engine::Sequential => false,
                        cria_recipes::Engine::Qwen4 => !tiered,
                        cria_recipes::Engine::Blocks => true,
                    },
                };
                let format = parse_kv_format(&kv_format)?;
                if batched || slots > 1 || !matches!(format, None | Some(KvFormat::F32)) {
                    let drafter = parse_drafter(&drafter, draft)?;
                    let drafts = resolve_drafts(drafts, &drafter)?;
                    let pages = |p: &Vec<u32>| (p.len() + max_tokens).div_ceil(PAGE_TOKENS);
                    let options = ServingOptions {
                        kv_tokens: prompts.iter().map(pages).sum::<usize>() * PAGE_TOKENS,
                        kv_format: format,
                        // One prompt has nothing to share.
                        snapshot_bytes: if slots == 1 { 0 } else { snapshot_bytes },
                        vram_budget: vram_budget.as_deref().map(parse_bytes).transpose()?,
                        tuning,
                        drafts,
                        drafter,
                        ..ServingOptions::new(slots, longest)
                    };
                    if tiered || (plan.is_some() && !batched) {
                        bail!("several slots need a plan with batched steps and no expert caps");
                    }
                    let (client, probe, gpu) = open_gpu(&backend, gpu)?;
                    let serving = match plan {
                        Some(plan) => open_planned(ocp, client, &probe, gpu, plan, &options)?,
                        None => open_serving(ocp, client, &probe, gpu, &options)?,
                    };
                    println!(
                        "Loaded {} on backend={backend} in {:.2}s | prompt_tokens={}",
                        model.meta.id,
                        t_load.elapsed().as_secs_f64(),
                        prompt_ids.len()
                    );
                    print_serving(&serving);
                    run_slots(
                        serving.slots,
                        prompts,
                        max_tokens,
                        &eos_ids,
                        tok_opt.as_ref(),
                    )?;
                    return Ok(());
                }
                let tiered_cfg = TieredExpertConfig {
                    max_vram_experts_per_layer: max_vram_experts,
                    max_ram_experts_per_layer: max_ram_experts,
                    ..TieredExpertConfig::default()
                };
                let eng = if let Some(spec) = plan {
                    let probe = probe_system(false);
                    GpuEngine::from_plan(
                        Arc::clone(&ocp),
                        &spec,
                        |i| {
                            find_gpu(&probe, &backend, Some(i))
                                .and_then(|gpu| open_device(&backend, gpu))
                                .map_err(|e| cria_runtime::RuntimeError::Model(e.to_string()))
                        },
                        tiered_cfg,
                    )?
                } else {
                    GpuEngine::load_single_with_config(
                        Arc::clone(&ocp),
                        open_gpu(&backend, gpu)?.0,
                        tiered_cfg,
                    )?
                };
                println!(
                    "Loaded {} on backend={backend} in {:.2}s | stages={} | gpu_ple_bytes={} | prompt_tokens={}",
                    model.meta.id,
                    t_load.elapsed().as_secs_f64(),
                    eng.stage_count(),
                    eng.gpu_ple_bytes(),
                    prompt_ids.len()
                );

                {
                    let mut state = Qwen4State::new(&model);
                    let t_prefill = Instant::now();
                    let mut last_logits = Vec::new();
                    for &tok in &prompt_ids {
                        last_logits = eng.forward_token(tok, &mut state)?;
                    }
                    let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

                    let t_dec = Instant::now();
                    let mut generated = Vec::new();
                    for _ in 0..max_tokens {
                        let next = top1_argmax(&last_logits) as u32;
                        generated.push(next);
                        if eos_ids.contains(&next) {
                            break;
                        }
                        last_logits = eng.forward_token(next, &mut state)?;
                    }
                    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);

                    if let Some(ref tok) = tok_opt {
                        println!("Output ({backend}): {}", tok.decode(&generated, true)?);
                    } else {
                        println!("Generated tokens ({backend}): {generated:?}");
                    }
                    println!(
                        "Timing: prefill={:.1} tok/s ({} tok in {:.2}s) | decode={:.2} tok/s ({} tok in {:.2}s)",
                        prompt_ids.len() as f64 / prefill_s,
                        prompt_ids.len(),
                        prefill_s,
                        generated.len() as f64 / dec_s,
                        generated.len(),
                        dec_s
                    );
                }

                if max_vram_experts.is_some() {
                    let tel = eng.expert_telemetry();
                    println!(
                        "Expert cache: T1_hits={} T2_cpu_hits={} prefetch_hits={} T3_misses={} promos={} evicts={} hot_hit_rate={:.1}%",
                        tel.tier1_hits,
                        tel.tier2_cpu_hits,
                        tel.prefetch_hits,
                        tel.tier3_nvme_misses,
                        tel.promotions,
                        tel.evictions,
                        tel.hot_hit_rate() * 100.0
                    );
                }

                if let Some(ref_path) = verify_parity {
                    let src = open_source(&ref_path)?;
                    let ref_eng = ReferenceEngine::from_source(model.clone(), src.as_ref())?;
                    let mut ref_state = Qwen4State::new(&model);
                    let mut gpu_state = Qwen4State::new(&model);
                    let mut max_kl = 0.0f32;
                    let mut agree = 0usize;
                    for &tok in &prompt_ids {
                        let ref_logits = ref_eng.forward_token(tok, &mut ref_state)?;
                        let gpu_logits = eng.forward_token(tok, &mut gpu_state)?;
                        max_kl = max_kl.max(kl_divergence(&ref_logits, &gpu_logits));
                        if top1_argmax(&ref_logits) == top1_argmax(&gpu_logits) {
                            agree += 1;
                        }
                    }
                    println!(
                        "Parity vs {}: max_KL={max_kl:.5} | top1_agree={agree}/{}",
                        ref_path.display(),
                        prompt_ids.len()
                    );
                }
            }
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            {
                let _ = (
                    plan,
                    tuning,
                    (drafter, draft, drafts),
                    (vram_budget, gpu),
                    checkpoint_mib,
                    ocp,
                    max_tokens,
                    slots,
                    max_vram_experts,
                    max_ram_experts,
                    kv_format,
                    verify_parity,
                    eos_ids,
                );
                bail!(
                    "rebuild cria-cli with `--features vulkan` or `--features cuda` to run on GPU"
                );
            }
        }
        #[cfg(any(feature = "vulkan", feature = "cuda"))]
        Commands::BenchServing {
            bundle,
            text,
            backend,
            gpu,
            decoding,
            prefill,
            steps,
            max_slowdown,
            kv_format,
            tuning,
            vram_budget,
        } => {
            let ids = CriaTokenizer::from_dir(&bundle)?.encode(&std::fs::read_to_string(&text)?)?;
            // Enough answer tokens for warming up, both baselines and the prompt, which advances by at
            // least one token in all but every 49th step.
            let answer = 2 * steps + 1200 + prefill + prefill / 40;
            let options = ServingOptions {
                kv_tokens: prefill + 64 + decoding * (BENCH_PROMPT + answer + PAGE_TOKENS),
                kv_format: parse_kv_format(&kv_format)?,
                vram_budget: vram_budget.as_deref().map(parse_bytes).transpose()?,
                config: SlotConfig {
                    max_slowdown,
                    ..SlotConfig::default()
                },
                tuning,
                ..ServingOptions::new(decoding + 1, (prefill + 64).max(BENCH_PROMPT + answer))
            };
            let (client, probe, gpu) = open_gpu(&backend, gpu)?;
            let ocp = Arc::new(OcpBundle::open(&bundle)?);
            let mut serving = open_serving(ocp, client, &probe, gpu, &options)?;
            print_serving(&serving);
            bench_serving(&mut serving.slots, &ids, decoding, prefill, steps, answer)?;
        }
        #[cfg(any(feature = "vulkan", feature = "cuda"))]
        Commands::BenchDrafts {
            bundle,
            backend,
            gpu,
            slots,
            max_tokens,
            drafter,
            draft,
            drafts,
            temperature,
            rounds,
            vram_budget,
        } => {
            let drafter = parse_drafter(&drafter, draft)?;
            let drafts = resolve_drafts(drafts, &drafter)?;
            let options = ServingOptions {
                drafts,
                drafter,
                vram_budget: vram_budget.as_deref().map(parse_bytes).transpose()?,
                snapshot_bytes: 0,
                ..ServingOptions::new(slots, 512 + max_tokens)
            };
            let device = open_gpu(&backend, gpu)?;
            bench_drafts(&bundle, device, &options, max_tokens, rounds, temperature)?;
        }
        #[cfg(any(feature = "vulkan", feature = "cuda"))]
        Commands::Serve(args) => serve::run(args)?,
        #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
        Commands::BenchDrafts { .. } => {
            bail!("rebuild cria-cli with `--features vulkan` or `--features cuda`");
        }
        #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
        Commands::BenchServing { .. } => {
            bail!("rebuild cria-cli with `--features vulkan` or `--features cuda`");
        }
        Commands::Bench {
            op,
            backend,
            gpu,
            m,
            k,
            rows,
            iters,
            warmup,
        } => {
            if op == "pack" {
                bench_pack(m, k, iters)?;
                return Ok(());
            }
            if op == "cpu-simd-mxfp4" || op == "cpu-simd-mxfp8" {
                bench_cpu_simd(&op, m, k, iters, warmup)?;
                return Ok(());
            }
            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            {
                let (client, probe, gpu) = open_gpu(&backend, gpu)?;
                let peak = probe
                    .gpus
                    .iter()
                    .find(|g| g.index == gpu)
                    .and_then(peak_bandwidth);
                if op == "grouped-moe" {
                    bench_grouped_moe(client, peak, &backend, iters, warmup)?;
                } else {
                    bench_gpu_gemv(client, peak, &op, &backend, m, k, rows, iters, warmup)?;
                }
            }
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            {
                let _ = (backend, gpu, m, k, rows, iters, warmup);
                bail!(
                    "rebuild cria-cli with `--features vulkan` or `--features cuda` to run GPU benchmarks"
                );
            }
        }
    }
    Ok(())
}

/// Continue a prompt on the CPU in full precision, with the most likely tokens.
fn run_blocks_on_host(
    bundle: Arc<OcpBundle>,
    prompt: &[u32],
    max_tokens: usize,
    stop: &[u32],
) -> Result<Vec<u32>> {
    let context = prompt.len() + max_tokens;
    let limits = Limits {
        slots: 1,
        rows: context,
        outputs: 1,
        context,
        pages: context.div_ceil(PAGE_TOKENS),
        drafts: 0,
        snapshots: 0,
        vocab: 0,
        recurrent: false,
    };
    let engine = HostBlocks::new(bundle, limits)?;
    let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default());
    slots.submit_prompt(prompt.to_vec(), max_tokens, stop.to_vec())?;
    let output = slots.run_to_completion()?.pop();
    Ok(output
        .context("the prompt gave no answer")?
        .generated_tokens)
}

fn print_pack_report(report: &PackReport) {
    println!(
        "  Tensors: {} | Shards: {} | Expert slices: {}",
        report.tensor_count, report.shard_count, report.expert_slice_count
    );
    println!(
        "  Input: {:.2} MiB -> Output: {:.2} MiB",
        mb(report.total_input_bytes),
        mb(report.total_output_bytes),
    );
    println!("  Formats: {:?}", report.format_counts);
    println!("  Tier bytes: {:?}", report.tier_bytes);
}

fn bench_cpu_simd(op: &str, m: usize, k: usize, iters: usize, warmup: usize) -> Result<()> {
    let fmt = match op {
        "cpu-simd-mxfp4" => QuantFormat::Mxfp4E2m1,
        "cpu-simd-mxfp8" => QuantFormat::Mxfp8E4m3,
        other => bail!("unknown cpu simd op '{other}'"),
    };
    let isa = detect_cpu_simd_isa();
    let w_f32: Vec<f32> = (0..m * k)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((h >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * 1.2
        })
        .collect();
    let qt = quantize_tensor(&w_f32, &[m, k], fmt)?;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.031).cos()).collect();
    let mut out = vec![0.0f32; m];

    let run_once = |dst: &mut [f32]| match fmt {
        QuantFormat::Mxfp4E2m1 => matvec_mxfp4_cpu(&qt.data, &qt.scales, &x, m, k, dst),
        QuantFormat::Mxfp8E4m3 => matvec_mxfp8_cpu(&qt.data, &qt.scales, &x, m, k, dst),
        _ => unreachable!(),
    };

    run_once(&mut out);
    let mut max_err = 0.0f32;
    for r in [0, 1, m / 3, m / 2, m - 1] {
        let ref_v = match fmt {
            QuantFormat::Mxfp4E2m1 => dot_mxfp4_row_scalar(
                &qt.data[r * (k / 2)..(r + 1) * (k / 2)],
                &qt.scales[r * (k / 32)..(r + 1) * (k / 32)],
                &x,
            ),
            QuantFormat::Mxfp8E4m3 => dot_mxfp8_row_scalar(
                &qt.data[r * k..(r + 1) * k],
                &qt.scales[r * (k / 32)..(r + 1) * (k / 32)],
                &x,
            ),
            _ => unreachable!(),
        };
        max_err = max_err.max((out[r] - ref_v).abs());
    }

    for _ in 0..warmup {
        run_once(&mut out);
    }
    let t0 = Instant::now();
    for _ in 0..iters.max(1) {
        run_once(&mut out);
    }
    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
    let total_bytes = (qt.data.len() + qt.scales.len() + k * 4 + m * 4) as f64;
    let gb_s = (total_bytes * (iters.max(1) as f64)) / (elapsed * 1e9);
    println!(
        "Bench {op} [{}] {m}x{k} ({:.1} MB tensor): {:.1} GB/s | max_err={max_err:.6} | {iters} iters in {:.4}s",
        isa.as_str(),
        total_bytes / 1e6,
        gb_s,
        elapsed
    );
    Ok(())
}

fn bench_pack(m: usize, k: usize, iters: usize) -> Result<()> {
    let cols = k.min(4096);
    let rows = m.min(16384);
    let numel = rows * cols;
    let src: Vec<f32> = (0..numel)
        .map(|i| ((i as f32) * 0.0137).sin() * 0.7)
        .collect();
    let input_bytes = (numel * 2) as u64; // BF16 equivalent input size

    // Warmup
    let _ = quantize_tensor(&src, &[rows, cols], QuantFormat::Mxfp4E2m1)?;

    let t0 = Instant::now();
    for _ in 0..iters.max(1) {
        let _ = quantize_tensor(&src, &[rows, cols], QuantFormat::Mxfp4E2m1)?;
    }
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let gb_s = ((input_bytes as f64) * (iters.max(1) as f64)) / (elapsed * 1e9);
    println!(
        "Bench pack (MXFP4, {rows}x{cols}, BF16-equiv input): {:.2} GB/s ({iters} iters in {:.3}s)",
        gb_s, elapsed
    );
    Ok(())
}

/// Print what [`open_serving`] decided.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn print_serving(serving: &Serving) {
    if let Some(plan) = &serving.plan {
        print_batch_plan(plan);
        for warning in &plan.warnings {
            println!("  WARNING: {warning}");
        }
    }
    if let Some(report) = &serving.tuning {
        println!(
            "  Kernels: {} tuned now in {:.1} s, {} known from earlier starts",
            report.measured, report.seconds, report.cached
        );
        if report.disturbed > 0 {
            println!(
                "  WARNING: other programs use the GPU, so {} kernels are not tuned yet. The next start measures them again",
                report.disturbed
            );
        }
    }
}

/// Print the capacities and memory of batched steps, if the plan has them.
fn print_batch_plan(plan: &ExecutionPlan) {
    let (Some(batch), Some(gpu)) = (&plan.batch, plan.gpus.first()) else {
        return;
    };
    let (shape, memory) = (&batch.shape, &batch.memory);
    println!(
        "Batch: {} slots | {} rows | {} tokens per slot | {} cached tokens ({}) | {} snapshots",
        shape.slots, shape.rows, shape.context, shape.kv_tokens, plan.kv_format, shape.snapshots
    );
    println!(
        "  VRAM: {:.0} MiB core + {:.0} MiB experts + {:.0} MiB state + {:.0} MiB pages + {:.0} MiB snapshots + {:.0} MiB buffers",
        mb(gpu.core_weights_bytes),
        mb(gpu.hot_expert_cache_bytes),
        mb(memory.state_bytes),
        mb(memory.page_bytes),
        mb(memory.snapshot_bytes),
        mb(memory.buffer_bytes),
    );
    if let Some(free) = gpu.free_vram_bytes {
        let planned = gpu.core_weights_bytes + gpu.hot_expert_cache_bytes + memory.total();
        println!(
            "  {:.0} of {:.0} MiB were free, and {:.0} MiB stay free",
            mb(free),
            mb(gpu.total_vram_bytes),
            mb(free.saturating_sub(planned)),
        );
    }
    if !gpu.layer_expert_caps.is_empty() {
        let full = plan_experts(gpu);
        let spilled = gpu.layer_expert_caps.iter().filter(|&&c| c < full).count();
        println!(
            "  {} of {} experts are in VRAM. The rest run on the CPU, from {spilled} layers",
            gpu.hot_experts_resident, gpu.total_routed_experts_assigned
        );
    }
}

fn plan_experts(gpu: &cria_planner::GpuAllocation) -> usize {
    gpu.total_routed_experts_assigned / gpu.assigned_layers.len().max(1)
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn parse_kv_format(name: &str) -> Result<Option<KvFormat>> {
    Ok(match name {
        "auto" => None,
        "f32" => Some(KvFormat::F32),
        "fp16" => Some(KvFormat::Fp16),
        "int8" => Some(KvFormat::Int8),
        "fp8" => Some(KvFormat::Fp8),
        other => bail!("unknown KV format '{other}'"),
    })
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn parse_drafter(name: &str, model: Option<PathBuf>) -> Result<DrafterChoice> {
    match model {
        Some(path) => Ok(DrafterChoice::Model(path)),
        None => name.parse().map_err(|e: String| anyhow::anyhow!(e)),
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn resolve_drafts(explicit: Option<usize>, drafter: &DrafterChoice) -> Result<usize> {
    if let Some(n) = explicit {
        return Ok(n);
    }
    if let DrafterChoice::Model(path) = drafter
        && cria_runtime::is_dflash2_dir(path)
    {
        return Ok(cria_runtime::DFlash2Config::from_dir(path)?
            .max_drafts()
            .min(7));
    }
    Ok(DRAFTS)
}

/// GPU `number` of the probe, or else the first one for `backend`.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn find_gpu<'a>(
    probe: &'a SystemProbe,
    backend: &str,
    number: Option<usize>,
) -> Result<&'a GpuDeviceInfo> {
    let cuda = backend == "cuda";
    match number {
        Some(n) => {
            let gpu = probe.gpu(cuda, n);
            gpu.with_context(|| format!("`cria probe` has no GPU {n} for {backend}"))
        }
        None => {
            let gpu = probe.first_gpu(cuda);
            gpu.with_context(|| format!("no {backend} device found"))
        }
    }
}

/// Open GPU `number` of the probe, or else the first one for `backend`. Plans need the probe, and the number
/// of the GPU in it.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn open_gpu(backend: &str, number: Option<usize>) -> Result<OpenedGpu> {
    let probe = probe_system(false);
    let gpu = find_gpu(&probe, backend, number)?;
    let (client, index) = (open_device(backend, gpu)?, gpu.index);
    Ok((client, probe, index))
}

/// Answer all prompts at once and print the outputs with timings.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn run_slots(
    mut slots: SlotManager,
    prompts: Vec<Vec<u32>>,
    max_tokens: usize,
    stop: &[u32],
    tokenizer: Option<&CriaTokenizer>,
) -> Result<()> {
    for prompt in prompts {
        slots.submit_prompt(prompt, max_tokens, stop.to_vec())?;
    }
    let start = Instant::now();
    while slots.is_prefilling() {
        slots.step_all()?;
    }
    let prefill_s = start.elapsed().as_secs_f64().max(1e-9);
    let early = slots.metrics().generated_tokens;
    let outs = slots.run_to_completion()?;
    let decode_s = (start.elapsed().as_secs_f64() - prefill_s).max(1e-9);
    let m = slots.metrics();
    println!(
        "Slots: {} | {} steps | reuse={:.1}% (warm={:.1}%) | prefill_reduction={:.2}x | pages={} of {} | peak_shared={}",
        m.max_slots,
        m.steps,
        m.kv_reuse_ratio * 100.0,
        m.warm_kv_reuse_ratio * 100.0,
        m.prefill_compute_reduction,
        m.pages_allocated,
        m.pages_total,
        m.peak_pages_shared
    );
    let (computed, decoded) = (m.prefix_tokens_computed, m.generated_tokens - early);
    println!(
        "Timing: prefill={:.1} tok/s ({computed} tok in {prefill_s:.2}s) | decode={:.2} tok/s ({decoded} tok in {decode_s:.2}s)",
        computed as f64 / prefill_s,
        decoded as f64 / decode_s,
    );
    for out in outs {
        match tokenizer {
            Some(t) => println!(
                "Slot {} output: {}",
                out.slot_id,
                t.decode(&out.generated_tokens, true)?
            ),
            None => println!("Slot {} tokens: {:?}", out.slot_id, out.generated_tokens),
        }
    }
    Ok(())
}

/// Prompts of the drafting benchmark: free text, new code, an edit that repeats its input, structured
/// output, and step-by-step reasoning.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
const DRAFT_PROMPTS: [(&str, &str); 5] = [
    (
        "essay",
        "Explain in a few paragraphs how the invention of the printing press changed Europe.",
    ),
    (
        "code",
        "Write a Python class for an LRU cache with get and put in O(1), with type hints and docstrings.",
    ),
    (
        "edit",
        "Rename the variable `d` to `distances` in this function and return only the full code:\n\n\
         def shortest_paths(graph, start):\n    d = {node: float('inf') for node in graph}\n    \
         d[start] = 0\n    queue = [(0, start)]\n    while queue:\n        cost, node = \
         heapq.heappop(queue)\n        if cost > d[node]:\n            continue\n        for \
         neighbor, weight in graph[node].items():\n            new_cost = cost + weight\n            \
         if new_cost < d[neighbor]:\n                d[neighbor] = new_cost\n                \
         heapq.heappush(queue, (new_cost, neighbor))\n    return d\n",
    ),
    (
        "json",
        "List the eight planets as a JSON array of objects with name, radius_km, moons and type.",
    ),
    (
        "math",
        "A train leaves at 9:40 and travels 210 km at 84 km/h, waits 25 minutes, and then travels \
         96 km at 72 km/h. When does it arrive? Show every step.",
    ),
];

/// Answer [`DRAFT_PROMPTS`] by turns without and with guesses, on the same engine. Other programs
/// then disturb both sides alike.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn bench_drafts(
    bundle: &PathBuf,
    (client, probe, gpu): OpenedGpu,
    options: &ServingOptions,
    max_tokens: usize,
    rounds: usize,
    temperature: f32,
) -> Result<()> {
    let tokenizer = CriaTokenizer::from_dir(bundle)?;
    let ocp = Arc::new(OcpBundle::open(bundle)?);
    let model = ocp.manifest.model_recipe.clone();
    let mut serving = open_serving(ocp, client, &probe, gpu, options)?;
    print_serving(&serving);
    let slots = &mut serving.slots;
    println!(
        "Drafter: {}",
        slots.drafter().context("nothing to compare")?
    );
    let side_by_side = options.slots;
    let prompts = DRAFT_PROMPTS.map(|(name, prompt)| {
        let message = ChatMessage {
            role: "user".into(),
            content: prompt.into(),
            ..Default::default()
        };
        let tokens = tokenizer.encode_chat(&model, &[message], &[], ReasoningEffort::Off);
        (name, tokens)
    });
    let mut groups = Vec::new();
    if side_by_side == 1 {
        for (name, tokens) in prompts {
            groups.push((name, vec![tokens?]));
        }
    } else {
        let all = prompts
            .into_iter()
            .map(|p| p.1)
            .collect::<Result<Vec<_>, _>>()?;
        let mixed = all.iter().cycle().take(side_by_side).cloned().collect();
        groups.push(("mixed", mixed));
    }
    let median = |mut times: Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    println!("Decoding {side_by_side} side by side, median of {rounds} rounds:");
    let (mut plain_s, mut drafted_s, mut tokens, mut wrong) = (0.0, 0.0, 0, 0);
    for (name, prompts) in groups {
        let mut times = [Vec::new(), Vec::new()];
        let mut answers = [Vec::new(), Vec::new()];
        let (mut counts, mut early) = (SlotMetrics::default(), 0);
        for round in 0..=rounds {
            // The first round moves the prompts' experts to the device. Then they stay, because
            // moving them changes how sums are rounded.
            slots.keep_experts_in_place(round > 0);
            for drafted in [true, false] {
                slots.set_drafting(drafted);
                for (seed, prompt) in prompts.iter().enumerate() {
                    slots.submit(Request {
                        prompt: prompt.clone(),
                        max_new_tokens: max_tokens,
                        stop: tokenizer.eos_token_ids(),
                        sampling: Sampling {
                            temperature,
                            top_k: 20,
                            top_p: 0.95,
                            seed: seed as u64,
                        },
                        ..Request::default()
                    })?;
                }
                // Finished prompts wait for the others, so all answers start together.
                let first = slots.metrics().generated_tokens;
                while slots.is_prefilling() {
                    slots.step_all()?;
                    for slot in slots.slots() {
                        let waits = slot.status == SlotStatus::Decoding && slots.is_prefilling();
                        slots.set_paused(slot.id, waits);
                    }
                }
                let (before, start) = (slots.metrics(), Instant::now());
                let outputs = slots.run_to_completion()?;
                if round > 0 {
                    times[usize::from(drafted)].push(start.elapsed().as_secs_f64());
                }
                early = before.generated_tokens - first;
                if drafted {
                    let now = slots.metrics();
                    counts = SlotMetrics {
                        steps: now.steps - before.steps,
                        drafted_tokens: now.drafted_tokens - before.drafted_tokens,
                        accepted_tokens: now.accepted_tokens - before.accepted_tokens,
                        ..now
                    };
                }
                let answer = outputs.into_iter().map(|o| o.generated_tokens);
                answers[usize::from(drafted)] = answer.collect::<Vec<_>>();
            }
        }
        let [plain, drafted] = times.map(median);
        let n = answers[0].iter().map(Vec::len).sum::<usize>() - early;
        let pairs = answers[0].iter().zip(&answers[1]);
        let different = pairs.filter(|(a, b)| a != b).count();
        println!(
            "  {name:<6} {n:4} tokens | {:6.1} -> {:6.1} tok/s | {:.2}x | {:.2} tokens per step | {} of {} guesses right{}",
            n as f64 / plain,
            n as f64 / drafted,
            plain / drafted,
            n as f64 / counts.steps as f64,
            counts.accepted_tokens,
            counts.drafted_tokens,
            match different {
                0 => String::new(),
                n => format!(" | {n} DIFFERENT ANSWERS"),
            }
        );
        wrong += different;
        plain_s += plain;
        drafted_s += drafted;
        tokens += n;
    }
    if side_by_side == 1 {
        println!(
            "  all    {tokens:4} tokens | {:6.1} -> {:6.1} tok/s | {:.2}x",
            tokens as f64 / plain_s,
            tokens as f64 / drafted_s,
            plain_s / drafted_s
        );
    }
    if wrong > 0 {
        bail!("guesses changed {wrong} answers");
    }
    Ok(())
}

/// Prompt tokens of every decoding slot in the serving benchmark.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
const BENCH_PROMPT: usize = 256;

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn print_host_times(from: StepTimes, to: StepTimes, steps: usize) {
    let ms = |a: f64, b: f64| (b - a) * 1e3 / steps.max(1) as f64;
    println!(
        "Host time per step in ms: inputs {:.2} | launch {:.2} | picks {:.2} | experts {:.2} | swaps {:.2} | logits {:.2} | drafts {:.2}",
        ms(from.inputs, to.inputs),
        ms(from.launch, to.launch),
        ms(from.picks, to.picks),
        ms(from.experts, to.experts),
        ms(from.swaps, to.swaps),
        ms(from.logits, to.logits),
        ms(from.drafts, to.drafts),
    );
}

/// Time between tokens of `decoding` slots, first alone and then beside a prompt of `prefill` tokens.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn bench_serving(
    slots: &mut SlotManager,
    text: &[u32],
    decoding: usize,
    prefill: usize,
    steps: usize,
    answer: usize,
) -> Result<()> {
    if text.len() < prefill + decoding * BENCH_PROMPT {
        bail!("the text has only {} tokens", text.len());
    }
    let (long, rest) = text.split_at(prefill);
    for prompt in rest.as_chunks::<BENCH_PROMPT>().0.iter().take(decoding) {
        slots.submit_prompt(prompt.to_vec(), answer, vec![])?;
    }
    // Finished prompts wait for the others, so all answers start together.
    while slots.is_prefilling() {
        slots.step_all()?;
        for slot in slots.slots() {
            slots.set_paused(slot.id, slot.status == SlotStatus::Decoding);
        }
    }
    for slot in slots.slots() {
        slots.set_paused(slot.id, false);
    }
    // Every decoding slot gets one token per step, so step times are the times between tokens.
    let measure_step = |slots: &mut SlotManager| {
        let start = Instant::now();
        slots.step_all()?;
        anyhow::Ok(start.elapsed().as_secs_f64() * 1e3)
    };
    let measure = |slots: &mut SlotManager, go: &mut dyn FnMut(&SlotManager) -> bool| {
        let mut times = Vec::new();
        let host = slots.executor().times();
        while go(slots) {
            times.push(measure_step(slots)?);
        }
        print_host_times(host, slots.executor().times(), times.len());
        anyhow::Ok(times)
    };
    let count = |n: usize| {
        let mut left = n + 1;
        move |_: &SlotManager| {
            left -= 1;
            left > 0
        }
    };
    // Often used experts move to the device first. Until then steps are slower than they will be, and
    // a baseline from that time would hide a part of the slowdown.
    let mut last = f64::INFINITY;
    for _ in 0..20 {
        let times = measure(slots, &mut count(100))?;
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        if mean > 0.98 * last {
            break;
        }
        last = mean;
    }
    let before = measure(slots, &mut count(steps))?;
    let id = slots.submit_prompt(long.to_vec(), 1, vec![])?;
    let position = |s: &SlotManager| {
        let prompt = s.slots().into_iter().find(|s| s.id == id);
        prompt.map_or(prefill, |s| s.processed_tokens)
    };
    // Now and then, the scheduler takes a step without prompt tokens to compare with. The other slots
    // have grown as much in it as in the steps around it, so these steps are the fair baseline.
    let (mut beside, mut between, mut done) = (Vec::new(), Vec::new(), 0);
    let start = Instant::now();
    while slots.active_count() > decoding && slots.is_prefilling() {
        let time = measure_step(slots)?;
        let now = position(slots);
        if now == done {
            between.push(time);
        }
        beside.push(time);
        done = now;
    }
    let seconds = start.elapsed().as_secs_f64();
    if done < prefill {
        println!("The answers ended after {done} of {prefill} prompt tokens.");
    }
    if slots.metrics().preempted > 0 {
        bail!("pages ran out, so the measurement is not valid");
    }
    let after = match done < prefill {
        true => Vec::new(),
        false => measure(slots, &mut count(steps))?,
    };

    let quantile = |times: &[f64], q: f64| {
        let mut sorted = times.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[((sorted.len() - 1) as f64 * q).round() as usize]
    };
    println!("Time between tokens of {decoding} decoding slots, in ms:");
    for (name, times) in [
        ("alone before", &before),
        ("beside the prompt", &beside),
        ("alone in between", &between),
        ("alone after", &after),
    ] {
        if times.is_empty() {
            println!("  {name:<18} not measured");
            continue;
        }
        println!(
            "  {name:<18} p50 {:6.2} | p95 {:6.2} | p99 {:6.2} | max {:7.2} | {} steps",
            quantile(times, 0.5),
            quantile(times, 0.95),
            quantile(times, 0.99),
            quantile(times, 1.0),
            times.len()
        );
    }
    // A short prompt has too few steps in between, but the other slots hardly grow meanwhile.
    let alone = match between.len() < 100 {
        true => [before, after].concat(),
        false => between,
    };
    let jitter = |q| quantile(&beside, q) / quantile(&alone, q) - 1.0;
    println!(
        "Slowdown: p50 {:+.1}% | p95 {:+.1}% | prompt: {done} tokens in {seconds:.1} s, {:.0} tok/s, {:.1} per step",
        jitter(0.5) * 100.0,
        jitter(0.95) * 100.0,
        done as f64 / seconds,
        done as f64 / beside.len() as f64
    );
    println!(
        "Decode throughput: {:.0} tok/s alone, {:.0} tok/s beside the prompt",
        decoding as f64 * 1e3 * alone.len() as f64 / alone.iter().sum::<f64>(),
        decoding as f64 * beside.len() as f64 / seconds
    );
    Ok(())
}

/// The client of a GPU, the probe it is from, and its number there.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
type OpenedGpu = (cubecl::client::Client, SystemProbe, usize);

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn open_device(backend: &str, gpu: &GpuDeviceInfo) -> Result<cubecl::client::Client> {
    let client = match backend {
        #[cfg(feature = "vulkan")]
        "vulkan" => {
            use cubecl::device::{WgpuBackend, WgpuDevice, WgpuDeviceKind};
            let kind = match gpu.vulkan_place.context("Vulkan does not list this GPU")? {
                VulkanPlace::Discrete(n) => WgpuDeviceKind::DiscreteGpu(n),
                VulkanPlace::Integrated(n) => WgpuDeviceKind::IntegratedGpu(n),
                VulkanPlace::Virtual(n) => WgpuDeviceKind::VirtualGpu(n),
                VulkanPlace::Other(n) => WgpuDeviceKind::Other(n),
            };
            cubecl::Device::Wgpu(WgpuDevice::new(kind).on(WgpuBackend::Vulkan)).client()
        }
        #[cfg(feature = "cuda")]
        "cuda" => cubecl::Device::Cuda(cubecl::device::CudaDevice::new(gpu.index)).client(),
        other => bail!(
            "backend '{other}' is not enabled in this build (compiled: {:?})",
            compiled_backends()
        ),
    };
    let hardware = &client.properties().hardware;
    let (least, most) = (hardware.plane_size_min, hardware.plane_size_max);
    if !cria_kernels::supports_lanes(least, most) {
        bail!(
            "{} has {least} to {most} lanes per subgroup, but the kernels need at least 8",
            gpu.name
        );
    }
    Ok(client)
}

/// Memory bandwidth in GB/s of the GPUs that were measured, as their makers publish it.
#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn peak_bandwidth(gpu: &GpuDeviceInfo) -> Option<f64> {
    match (gpu.vendor_id, gpu.device_id?) {
        // GeForce RTX 4090
        (0x10de, 0x2684) => Some(1008.0),
        // Arc Pro B70 and B65
        (0x8086, 0xe223 | 0xe222) => Some(608.0),
        // Arc Pro B60
        (0x8086, 0xe211) => Some(456.0),
        _ => None,
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn bandwidth(reached: f64, peak: Option<f64>) -> String {
    match peak {
        Some(peak) => {
            let share = reached / peak * 100.0;
            format!("{reached:.1} GB/s ({share:.1}% of {peak:.0} GB/s peak)")
        }
        None => format!("{reached:.1} GB/s"),
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn bench_gpu_gemv(
    client: cubecl::client::Client,
    peak: Option<f64>,
    op: &str,
    backend: &str,
    m: usize,
    k: usize,
    rows: usize,
    iters: usize,
    warmup: usize,
) -> Result<()> {
    let fmt = match op {
        "gemv-mxfp4" => QuantFormat::Mxfp4E2m1,
        "gemv-mxfp8" => QuantFormat::Mxfp8E4m3,
        "product-nvfp4" => QuantFormat::Nvfp4E2m1,
        "product-int4" => QuantFormat::FractionalQ4,
        other => bail!(
            "unknown bench op '{other}' (expected gemv-mxfp4, gemv-mxfp8, product-nvfp4, product-int4, or pack)"
        ),
    };
    let rows = rows.max(1);

    // Synthesize random-like weights and quantize using cria-ocp
    let mut w_f32 = vec![0.0f32; m * k];
    for (i, slot) in w_f32.iter_mut().enumerate() {
        let h = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *slot = (((h >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * 1.2;
    }
    let qt = quantize_tensor(&w_f32, &[m, k], fmt)?;
    let x: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.031).cos()).collect();

    // Spot-check correctness on row 0 and row m/2 against CPU dequantized dot
    let dq = dequantize_tensor(
        &qt.data,
        &qt.scales,
        qt.tensor_scale,
        &[m, k],
        &qt.padded_shape,
        fmt,
    )?;

    let w_data_h = upload_u32_padded(&client, &qt.data);
    let w_scales_h = upload_u32_padded(&client, &qt.scales);
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let out_h = client.empty(rows * m * 4);

    let step_h = client.create_from_slice(bytemuck::cast_slice(&[rows as u32, 1, rows as u32, 0]));
    let fp4_mat = cria_kernels::blocks::product::Fp4Matrix {
        data: w_data_h.clone(),
        scales: w_scales_h.clone(),
        m,
        k,
        factor: qt.tensor_scale,
    };
    let int4_mat = cria_kernels::blocks::product::Int4Matrix {
        data: w_data_h.clone(),
        scales: w_scales_h.clone(),
        m,
        k,
    };
    let row_count = cria_kernels::batch::gemm::RowCount {
        step: step_h,
        len: 4,
        at: 0,
        capacity: rows,
    };
    let launch_once = || match fmt {
        QuantFormat::Mxfp4E2m1 => launch_gemv_mxfp4(
            &client,
            w_data_h.clone(),
            w_scales_h.clone(),
            x_h.clone(),
            out_h.clone(),
            m,
            k,
            rows,
        ),
        QuantFormat::Mxfp8E4m3 => launch_gemv_mxfp8(
            &client,
            w_data_h.clone(),
            w_scales_h.clone(),
            x_h.clone(),
            out_h.clone(),
            m,
            k,
            rows,
        ),
        QuantFormat::Nvfp4E2m1 => {
            let g = cria_kernels::blocks::product::four_bit_geometry(&client, m, k, rows);
            cria_kernels::blocks::product::product_fp4(
                &client,
                &fp4_mat,
                &x_h,
                &out_h,
                cria_kernels::blocks::product::Columns {
                    stride: m,
                    offset: 0,
                },
                &row_count,
                g,
            );
        }
        QuantFormat::FractionalQ4 => {
            let g = cria_kernels::blocks::product::four_bit_geometry(&client, m, k, rows);
            cria_kernels::blocks::product::product_int4(
                &client,
                &int4_mat,
                &x_h,
                &out_h,
                cria_kernels::blocks::product::Columns {
                    stride: m,
                    offset: 0,
                },
                &row_count,
                g,
            );
        }
        _ => unreachable!(),
    };

    // Correctness check (first and last batch row)
    launch_once();
    let out_bytes = client
        .read_one(out_h.clone())
        .map_err(|e| anyhow::anyhow!("read_one failed: {e:?}"))?;
    let gpu_out = bytemuck::cast_slice::<u8, f32>(&out_bytes);
    let mut max_err = 0.0f32;
    for b in [0, rows - 1] {
        for r in [0, 1, m / 3, m / 2, m - 1] {
            let mut cpu_dot = 0.0f32;
            for j in 0..k {
                cpu_dot += dq[r * k + j] * x[b * k + j];
            }
            max_err = max_err.max((gpu_out[b * m + r] - cpu_dot).abs());
        }
    }
    if max_err > 1e-2 {
        bail!("{op} correctness check failed on {backend}: max_err={max_err}");
    }

    // Warmup + timed loop
    for _ in 0..warmup {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;

    let t0 = Instant::now();
    for _ in 0..iters {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);

    let total_bytes = (qt.data.len() + qt.scales.len() + rows * k * 4 + rows * m * 4) as f64;
    let gb_s = (total_bytes * (iters as f64)) / (elapsed * 1e9);
    let ms = elapsed * 1e3 / iters as f64;
    println!(
        "Bench {op} [{backend}] {m}x{k} r={rows} ({:.1} MB): {} | {ms:.3} ms/iter | max_err={max_err:.5} | {iters} iters in {elapsed:.4}s",
        total_bytes / 1e6,
        bandwidth(gb_s, peak),
    );
    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn bench_grouped_moe(
    client: cubecl::client::Client,
    peak: Option<f64>,
    backend: &str,
    iters: usize,
    warmup: usize,
) -> Result<()> {
    // Qwen4-35B-A3B MoE layer dimensions
    let num_experts = 256usize;
    let top_k = 8usize;
    let hidden = 2048usize;
    let moe_inter = 512usize;

    let synth = |seed: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let h = (i as u64)
                    .wrapping_add(seed as u64 * 1_000_003)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((h >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * 0.6
            })
            .collect()
    };

    let gate_qt = quantize_tensor(
        &synth(1, num_experts * moe_inter * hidden),
        &[num_experts * moe_inter, hidden],
        QuantFormat::Mxfp4E2m1,
    )?;
    let up_qt = quantize_tensor(
        &synth(2, num_experts * moe_inter * hidden),
        &[num_experts * moe_inter, hidden],
        QuantFormat::Mxfp4E2m1,
    )?;
    let down_qt = quantize_tensor(
        &synth(3, num_experts * hidden * moe_inter),
        &[num_experts * hidden, moe_inter],
        QuantFormat::Mxfp4E2m1,
    )?;

    let x = synth(4, hidden);
    let expert_ids: Vec<u32> = vec![3, 17, 42, 88, 127, 165, 201, 250];
    let expert_weights: Vec<f32> = vec![0.125; top_k];

    let x_h = client.create_from_slice(bytemuck::cast_slice(&x));
    let ids_h = client.create_from_slice(bytemuck::cast_slice(&expert_ids));
    let wts_h = client.create_from_slice(bytemuck::cast_slice(&expert_weights));
    let gd_h = upload_u32_padded(&client, &gate_qt.data);
    let gs_h = upload_u32_padded(&client, &gate_qt.scales);
    let ud_h = upload_u32_padded(&client, &up_qt.data);
    let us_h = upload_u32_padded(&client, &up_qt.scales);
    let dd_h = upload_u32_padded(&client, &down_qt.data);
    let ds_h = upload_u32_padded(&client, &down_qt.scales);
    let act_h = client.empty(top_k * moe_inter * 4);
    let out_h = client.empty(hidden * 4);

    let launch_once = || {
        launch_grouped_moe_gate_up_swiglu_mxfp4(
            &client,
            x_h.clone(),
            ids_h.clone(),
            gd_h.clone(),
            gs_h.clone(),
            ud_h.clone(),
            us_h.clone(),
            act_h.clone(),
            num_experts,
            moe_inter,
            hidden,
            top_k,
        );
        launch_grouped_moe_down_reduce_mxfp4(
            &client,
            act_h.clone(),
            ids_h.clone(),
            wts_h.clone(),
            dd_h.clone(),
            ds_h.clone(),
            out_h.clone(),
            num_experts,
            hidden,
            moe_inter,
            top_k,
        );
    };

    // Correctness check against CPU dequant reference
    launch_once();
    let out_bytes = client
        .read_one(out_h.clone())
        .map_err(|e| anyhow::anyhow!("read_one failed: {e:?}"))?;
    let gpu_out = bytemuck::cast_slice::<u8, f32>(&out_bytes);

    let gate_dq = dequantize_tensor(
        &gate_qt.data,
        &gate_qt.scales,
        gate_qt.tensor_scale,
        &[num_experts * moe_inter, hidden],
        &gate_qt.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )?;
    let up_dq = dequantize_tensor(
        &up_qt.data,
        &up_qt.scales,
        up_qt.tensor_scale,
        &[num_experts * moe_inter, hidden],
        &up_qt.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )?;
    let down_dq = dequantize_tensor(
        &down_qt.data,
        &down_qt.scales,
        down_qt.tensor_scale,
        &[num_experts * hidden, moe_inter],
        &down_qt.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )?;
    let mut cpu_out = vec![0.0f32; hidden];
    for (&eid, &ew) in expert_ids.iter().zip(expert_weights.iter()) {
        let e = eid as usize;
        let mut act = vec![0.0f32; moe_inter];
        for (r, act_slot) in act.iter_mut().enumerate().take(moe_inter) {
            let base = (e * moe_inter + r) * hidden;
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for j in 0..hidden {
                g += gate_dq[base + j] * x[j];
                u += up_dq[base + j] * x[j];
            }
            *act_slot = (g / (1.0 + (-g).exp())) * u;
        }
        for (r, out_slot) in cpu_out.iter_mut().enumerate().take(hidden) {
            let base = (e * hidden + r) * moe_inter;
            let mut d = 0.0f32;
            for j in 0..moe_inter {
                d += down_dq[base + j] * act[j];
            }
            *out_slot += ew * d;
        }
    }
    let max_err = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_err > 1e-3 {
        bail!("grouped-moe correctness check failed on {backend}: max_err={max_err}");
    }

    for _ in 0..warmup {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;

    let t0 = Instant::now();
    for _ in 0..iters {
        launch_once();
    }
    pollster::block_on(client.sync()).map_err(|e| anyhow::anyhow!("sync failed: {e:?}"))?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
    let us_per_layer = (elapsed / iters as f64) * 1e6;

    // Active weight bytes read per layer (top_k experts * 3 matrices * 4.25 bpp)
    let bytes_per_expert = (3 * moe_inter * hidden) as f64 * (4.25 / 8.0);
    let active_bytes = bytes_per_expert * (top_k as f64);
    let gb_s = (active_bytes * iters as f64) / (elapsed * 1e9);
    println!(
        "Bench grouped-moe [{backend}] E={num_experts} top_k={top_k} H={hidden} I={moe_inter} ({:.1} MB active): {us_per_layer:.1} us/layer | {} | max_err={max_err:.6}",
        active_bytes / 1e6,
        bandwidth(gb_s, peak)
    );
    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
fn upload_u32_padded(client: &cubecl::client::Client, bytes: &[u8]) -> cubecl::server::Handle {
    let rem = bytes.len() % 4;
    if rem == 0 {
        client.create_from_slice(bytes)
    } else {
        let mut padded = Vec::with_capacity(bytes.len() + (4 - rem));
        padded.extend_from_slice(bytes);
        padded.resize(bytes.len() + (4 - rem), 0);
        client.create_from_slice(&padded)
    }
}

fn compiled_backends() -> Vec<BackendKind> {
    let mut out = Vec::new();
    if cfg!(feature = "cuda") {
        out.push(BackendKind::CudaLlvm);
    }
    if cfg!(feature = "cuda-cpp") {
        out.push(BackendKind::CudaCpp);
    }
    if cfg!(feature = "vulkan") {
        out.push(BackendKind::VulkanSpirv);
    }
    if cfg!(feature = "hip") {
        out.push(BackendKind::Hip);
    }
    if cfg!(feature = "metal-native") {
        out.push(BackendKind::MetalNative);
    }
    if cfg!(feature = "cpu") {
        out.push(BackendKind::Cpu);
    }
    out
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn parse_bytes(s: &str) -> Result<u64> {
    let lower = s.to_ascii_lowercase();
    let (num_str, mult) = if let Some(n) = lower
        .strip_suffix("gib")
        .or_else(|| lower.strip_suffix('g'))
    {
        (n, 1024u64 * 1024 * 1024)
    } else if let Some(n) = lower
        .strip_suffix("mib")
        .or_else(|| lower.strip_suffix('m'))
    {
        (n, 1024u64 * 1024)
    } else if let Some(n) = lower
        .strip_suffix("kib")
        .or_else(|| lower.strip_suffix('k'))
    {
        (n, 1024u64)
    } else {
        (lower.as_str(), 1u64)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .with_context(|| format!("invalid byte size '{s}'"))?;
    if val < 0.0 {
        bail!("byte size must be non-negative: '{s}'");
    }
    Ok((val * mult as f64) as u64)
}
