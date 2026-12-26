//! `cria serve`: a bundle behind the chat APIs of OpenAI and Anthropic.

use anyhow::{Context, Result, bail};
use clap::Args;
use cria_runtime::{
    CriaTokenizer, RuntimeError, Sampling, ServingOptions, SlotConfig, Tuning, open_serving,
};
use cria_server::{Engine, Server, Settings};
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Instant;
use tokio::net::TcpListener;
use tokio::runtime::Runtime;

/// Room in the cache for every request beyond one that fills its context.
const USUAL_TOKENS: usize = 8192;

#[derive(Args)]
pub struct ServeArgs {
    /// Packed `.cria` bundle with its tokenizer.
    bundle: PathBuf,
    /// Address to listen on. Anything but this computer's own needs an API key.
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Key that every request has to show, as bearer token or as `x-api-key`.
    #[arg(long, env = "CRIA_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Name of the model in both APIs. By default it comes from the recipe.
    #[arg(long)]
    name: Option<String>,
    #[arg(long, default_value = "cuda")]
    backend: String,
    /// GPU to use, by its number in `cria probe`. By default it is the first discrete one.
    #[arg(long)]
    gpu: Option<usize>,
    /// Requests that run at once. Up to 64 more wait.
    #[arg(long, default_value_t = 4)]
    slots: usize,
    /// Tokens that one request can hold, prompt and answer together.
    #[arg(long, default_value_t = 65_536)]
    context: usize,
    /// Tokens that all requests and cached prompts hold together. By default there is room for one full
    /// context and 8192 tokens for each other slot.
    #[arg(long)]
    kv_tokens: Option<usize>,
    /// KV cache precision: `auto`, `f32`, `fp16`, `int8` or `fp8`.
    #[arg(long, default_value = "auto")]
    kv_format: String,
    /// Memory for states of cached prompts, which conversations resume from.
    #[arg(long, default_value_t = 512)]
    checkpoint_mib: usize,
    /// Who guesses the next tokens: `auto`, `mtp`, `ngram`, `off`, or a drafter checkpoint path (e.g. DFlash-2). Guesses never change an answer.
    #[arg(long, default_value = "auto")]
    drafter: String,
    /// Bundle or DFlash-2 checkpoint directory of a drafter model with the same vocabulary.
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Most guesses per slot and step (defaults to min(block_size - 1, 7) for DFlash-2, or 5 otherwise).
    #[arg(long)]
    drafts: Option<usize>,
    /// Largest share of a decode step that other requests' prompts may add.
    #[arg(long, default_value_t = SlotConfig::default().max_slowdown)]
    max_slowdown: f64,
    /// Where the fastest kernels of this device are kept: `auto`, `off` or a file. The first start with a
    /// new device or driver measures them.
    #[arg(long, default_value = "auto")]
    tuning: Tuning,
    /// Most VRAM to use, for example `20G`. By default the engine may use all that is free.
    #[arg(long)]
    vram_budget: Option<String>,
    #[command(flatten)]
    loops: crate::LoopArgs,
}

pub fn run(args: ServeArgs) -> Result<()> {
    let key = args.api_key.filter(|key| !key.is_empty());
    if key.is_none() && !args.host.is_loopback() {
        bail!(
            "other computers can reach {}, so set a key with --api-key or CRIA_API_KEY",
            args.host
        );
    }
    let others = args.slots.saturating_sub(1);
    let drafter = crate::parse_drafter(&args.drafter, args.draft)?;
    let drafts = crate::resolve_drafts(args.drafts, &drafter)?;
    let options = ServingOptions {
        kv_tokens: args
            .kv_tokens
            .unwrap_or(args.context + others * USUAL_TOKENS.min(args.context)),
        kv_format: crate::parse_kv_format(&args.kv_format)?,
        snapshot_bytes: args.checkpoint_mib << 20,
        drafts,
        drafter,
        config: SlotConfig {
            max_slowdown: args.max_slowdown,
            ..SlotConfig::default()
        },
        tuning: args.tuning,
        vram_budget: args
            .vram_budget
            .as_deref()
            .map(crate::parse_bytes)
            .transpose()?,
        ..ServingOptions::new(args.slots, args.context)
    };
    let bundle = crate::open_bundle(&args.bundle, args.loops)?;
    let model = bundle.manifest.model_recipe.clone();
    let settings = Settings {
        name: args.name.unwrap_or_else(|| model.meta.id.clone()),
        model,
        tokenizer: CriaTokenizer::from_dir(&args.bundle)?,
        sampling: Sampling::from_dir(&args.bundle)?,
        key,
    };
    let (backend, gpu) = (args.backend, args.gpu);
    Runtime::new()?.block_on(async {
        // Loading takes a while, so find out first whether the address is free.
        let listener = TcpListener::bind((args.host, args.port)).await;
        let listener =
            listener.with_context(|| format!("cannot listen on {}:{}", args.host, args.port))?;
        let started = Instant::now();
        let (engine, mut ended) = Engine::start(move || {
            let fail = |e: anyhow::Error| RuntimeError::Model(format!("{e:#}"));
            let (client, probe, gpu) = crate::open_gpu(&backend, gpu).map_err(fail)?;
            let serving = open_serving(bundle, client, &probe, gpu, &options)?;
            crate::print_serving(&serving);
            Ok(serving.slots)
        })
        .await?;
        println!(
            "Serving {} on http://{} after {:.1} s",
            settings.name,
            listener.local_addr()?,
            started.elapsed().as_secs_f64()
        );
        let stop = async {
            if let Err(e) = tokio::signal::ctrl_c().await {
                tracing::warn!("Ctrl+C does not work here: {e}");
                std::future::pending::<()>().await;
            }
        };
        let server = Server::new(engine, settings).serve(listener, stop);
        tokio::select! {
            result = server => result?,
            _ = &mut ended => bail!("the engine stopped"),
        }
        // The device gets its memory back before the program ends.
        let _ = ended.await;
        Ok(())
    })
}
