//! The block engine on GPUs, against the same blocks on the CPU and against the official code.

#![cfg(any(feature = "vulkan", feature = "cuda"))]

#[path = "common/blocks.rs"]
mod common;

use common::{
    FAMILIES, Family, Guesses, REFERENCES, answers, distance, draft_logits, guess, guessers,
    limits, logits, map, reference, segment, tokens, values,
};
use cria_kernels::batch::attention::PageFormat;
use cria_ocp::OcpBundle;
use cria_planner::{BatchShape, KvFormat, batch_memory};
use cria_recipes::ModelRecipe;
use cria_runtime::{
    BatchConfig, BlockEngine, DeviceDFlash2, Executor, HostBlocks, HostDFlash2, Output, Outputs,
    Request, Sampling, SlotConfig, SlotManager, top1_argmax,
};
use cubecl::prelude::Client;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

/// One test per model and device. So names choose what runs, such as `cuda::` or `glm_loop`, and a mistake
/// in one model hides none in another.
macro_rules! tests {
    ($device:ident: $($family:ident)*; $($reference:ident)*) => {
        mod $device {
            const ON: &str = stringify!($device);

            $(mod $family {
                use super::ON;

                #[test]
                fn steps_match_the_host() {
                    crate::steps_match_the_host(stringify!($family), ON, crate::$device());
                }

                #[test]
                fn answers_match_the_host() {
                    crate::answers_match_the_host(stringify!($family), ON, crate::$device());
                }
            })*

            #[test]
            fn shared_keys_match_the_host() {
                crate::shared_keys_match_the_host(ON, crate::$device());
            }

            #[test]
            fn draft_layers_match_the_host() {
                crate::draft_layers_match_the_host(ON, crate::$device());
            }

            #[test]
            fn muse_glimmer_int4_matches_the_host() {
                crate::muse_glimmer_int4_matches_the_host(ON, crate::$device());
            }

            #[test]
            fn dflash2_device_matches_the_host() {
                crate::dflash2_device_matches_the_host(ON, crate::$device());
            }

            mod official_code_agrees {
                $(#[test]
                #[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
                fn $reference() {
                    crate::official_code_agrees(stringify!($reference), super::ON, crate::$device());
                })*
            }

            #[test]
            fn every_model_has_tests() {
                let families = crate::FAMILIES.iter().map(|family| family.name);
                assert!(families.eq([$(stringify!($family)),*]));
                let references = crate::REFERENCES.iter().map(|(name, _)| *name);
                assert!(references.eq([$(stringify!($reference)),*]));
            }
        }
    };
    ($device:ident) => {
        tests! {
            $device:
            muse_glimmer nemotron_h dory2 nemochonk hy_v4_flash deepseek_v41 glm_loop;
            muse_glimmer nemotron_h dory2 nemochonk nemochonk_flash hy_v4_flash deepseek_v41 glm_loop
        }
    };
}

#[cfg(feature = "cuda")]
tests!(cuda);
#[cfg(feature = "vulkan")]
tests!(vulkan);

#[cfg(feature = "cuda")]
fn cuda() -> Client {
    cubecl::Device::Cuda(cubecl::device::CudaDevice::new(0)).client()
}

/// `CUBECL_WGPU_DEFAULT_DEVICE` can choose another GPU, or `Cpu` for a software driver.
#[cfg(feature = "vulkan")]
fn vulkan() -> Client {
    let gpu = cubecl::device::WgpuDeviceKind::DefaultDevice;
    let device = cubecl::device::WgpuDevice::new(gpu).on(cubecl::device::WgpuBackend::Vulkan);
    cubecl::Device::Wgpu(device).client()
}

fn family(name: &str) -> &'static Family {
    FAMILIES.iter().find(|family| family.name == name).unwrap()
}

/// Checks a family with each of its recipes. It fails at the end, so that all mistakes are listed.
fn with_every_recipe(family: &Family, check: impl Fn(Option<&'static str>, &str)) {
    let mut failed = Vec::new();
    for &quant in family.quants {
        let name = format!("{} as {}", family.name, quant.unwrap_or("published"));
        if catch_unwind(AssertUnwindSafe(|| check(quant, &name))).is_err() {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

fn config(model: &ModelRecipe, slots: usize, context: usize, capture: bool) -> BatchConfig {
    let l = limits(slots, context);
    BatchConfig {
        slots,
        rows: l.rows,
        outputs: l.outputs,
        context,
        pages: l.pages,
        format: PageFormat::F32,
        drafts: l.drafts,
        draft_layer: has_draft_layers(model),
        snapshots: l.snapshots,
        capture,
    }
}

fn has_draft_layers(model: &ModelRecipe) -> bool {
    model.decoder.as_ref().unwrap().draft.is_some()
}

/// Device memory that the planner expects for the engine of [`config`].
fn planned(model: &ModelRecipe, slots: usize, context: usize) -> u64 {
    let l = limits(slots, context);
    let shape = BatchShape {
        slots,
        rows: l.rows,
        outputs: l.outputs,
        context,
        kv_tokens: slots * context,
        kv_format: KvFormat::F32,
        drafts: l.drafts,
        draft_layer: has_draft_layers(model),
        snapshots: l.snapshots,
    };
    batch_memory(model, &shape).total()
}

/// Every step shape gives the same bits, recorded or not, and they are close to exact arithmetic.
fn steps_match_the_host(family: &str, device: &str, client: Client) {
    let family = crate::family(family);
    let temp = tempfile::tempdir().unwrap();
    with_every_recipe(family, |quant, name| {
        let name = format!("{name} on {device}");
        let bundle = common::open(temp.path(), family, quant);
        let tokens = tokens(41, family.vocab);
        let mut host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
        let exact = logits(&mut host, 0, &tokens, 16);
        let layers: Vec<usize> = (0..family.layers).collect();
        host.watch(&layers).unwrap();
        map(&mut host, 0);
        host.step(&[segment(0, &tokens, 0, 16)]).unwrap();
        let streams = host.watched().unwrap();
        let open = |capture| {
            let config = config(&bundle.manifest.model_recipe, 2, 64, capture);
            BlockEngine::new(bundle.clone(), client.clone(), config).unwrap()
        };
        // Layer by layer, so that a mistake shows where it is made
        let mut watched = open(true);
        watched.watch(&layers).unwrap();
        for round in 0..3 {
            map(&mut watched, 0);
            watched.step(&[segment(0, &tokens, 0, 16)]).unwrap();
            let own = watched.watched().unwrap();
            let layers = own.chunks(16).zip(streams.chunks(16));
            let worst: Vec<f32> = layers.map(|(own, exact)| distance(own, exact)).collect();
            let close = worst.iter().all(|worst| *worst < 2e-5);
            let worst: Vec<_> = worst.iter().map(|worst| format!("{worst:.0e}")).collect();
            assert!(
                close,
                "{name}, round {round}, by layer: {}",
                worst.join(" ")
            );
        }
        let mut engine = open(true);
        let planned = planned(engine.model(), 2, 64);
        assert_eq!(engine.device_bytes() as u64, planned, "{name}");
        // CubeCL moves pools before it records a step, and needs room for both copies then.
        let (fixed, pooled) = engine.fixed_and_pooled_bytes();
        assert!(
            fixed >= planned && pooled == 0,
            "{name}: {pooled} bytes in pools"
        );
        let single = logits(&mut engine, 0, &tokens, 1);
        let worst = distance(&single, &exact);
        println!("{name}: largest relative difference to the host {worst:.1e}");
        assert!(worst < 2e-5, "{name}: {worst}");
        for (slot, chunk) in [(0, 1), (1, 3), (0, 16)] {
            let again = logits(&mut engine, slot, &tokens, chunk);
            assert_same(&again, &single, &format!("{name}, chunks of {chunk}"));
        }
        let fresh = logits(&mut open(false), 1, &tokens, 5);
        assert_same(&fresh, &single, &format!("{name}, not recorded"));
        // Both slots in the same steps, with different tokens
        let other: Vec<u32> = tokens.iter().rev().copied().collect();
        (0..2).for_each(|slot| map(&mut engine, slot));
        for pos in (0..40).step_by(8) {
            let segments = [segment(0, &other, pos, 8), segment(1, &tokens, pos, 8)];
            let outputs = engine.step(&segments).unwrap().into_iter().skip(8);
            let second: Vec<_> = outputs.map(values).collect();
            let what = format!("{name}, second slot from {pos}");
            assert_same(&second, &single[pos..pos + 8], &what);
        }
        // Greedy rows only return their best token.
        map(&mut engine, 0);
        let mut greedy = segment(0, &tokens, 0, 16);
        (greedy.greedy, greedy.outputs) = (true, Outputs::Last);
        let best = top1_argmax(&single[15]) as u32;
        assert_eq!(engine.step(&[greedy]).unwrap(), [Output::Best(best)]);
    });
}

/// The same bits in every row, or where they part and how far.
fn assert_same(own: &[Vec<f32>], expected: &[Vec<f32>], what: &str) {
    if let Some(row) = own.iter().zip(expected).position(|(a, b)| a != b) {
        let worst = distance(own, expected);
        panic!(
            "{what}: row {row} is the first with other bits, largest relative difference {worst:.1e}"
        );
    }
    assert_eq!(own.len(), expected.len(), "{what}");
}

/// Passes of a loop that share their keys see what earlier tokens left in their last pass. So only
/// steps of one token compare.
fn shared_keys_match_the_host(device: &str, client: Client) {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let mut bundle =
            Arc::into_inner(common::open(temp.path(), family, family.quants[0])).unwrap();
        let decoder = bundle.manifest.model_recipe.decoder.as_mut().unwrap();
        if decoder.loops.is_none() {
            continue;
        }
        decoder.set_loop(Some(2), true).unwrap();
        let bundle = Arc::new(bundle);
        let tokens = tokens(41, family.vocab);
        let mut host = HostBlocks::new(bundle.clone(), limits(1, 64)).unwrap();
        let exact = logits(&mut host, 0, &tokens, 1);
        let config = config(&bundle.manifest.model_recipe, 1, 64, true);
        let mut engine = BlockEngine::new(bundle.clone(), client.clone(), config).unwrap();
        let planned = planned(engine.model(), 1, 64);
        assert_eq!(engine.device_bytes() as u64, planned, "{device}");
        let worst = distance(&logits(&mut engine, 0, &tokens, 1), &exact);
        assert!(worst < 2e-5, "{} on {device}: {worst}", family.name);
    }
}

/// The scheduler works the same on the device and on the host, with shared prefixes and guesses.
fn answers_match_the_host(family: &str, device: &str, client: Client) {
    let family = crate::family(family);
    let temp = tempfile::tempdir().unwrap();
    let bundle = common::open(temp.path(), family, family.quants[0]);
    let host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
    let (expected, _) = answers(Box::new(host), family.vocab, Guesses::Off);
    for &guesses in guessers(family) {
        let config = config(&bundle.manifest.model_recipe, 2, 64, true);
        let engine = BlockEngine::new(bundle.clone(), client.clone(), config).unwrap();
        let (own, reused) = answers(Box::new(engine), family.vocab, guesses);
        let what = format!("{} on {device}, guesses: {guesses:?}", family.name);
        assert_eq!(own, expected, "{what}");
        assert!(reused >= 32, "{what}: {reused}");
    }
}

/// Draft layers give the same guesses on the device and on the host, for any size of a pass.
fn draft_layers_match_the_host(device: &str, client: Client) {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES.iter().filter(|f| f.draft) {
        let name = format!("{} on {device}", family.name);
        let bundle = common::open(temp.path(), family, family.quants[0]);
        let tokens = tokens(41, family.vocab);
        let mut host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
        let exact = draft_logits(&mut host, &tokens, 2);
        let config = config(&bundle.manifest.model_recipe, 2, 64, true);
        let mut engine = BlockEngine::new(bundle.clone(), client.clone(), config).unwrap();
        let single = draft_logits(&mut engine, &tokens, 2);
        for (depth, (own, exact)) in single.iter().zip(&exact).enumerate() {
            let worst = distance(own, exact);
            println!(
                "{name}, draft {}: largest relative difference {worst:.1e}",
                depth + 1
            );
            assert!(worst < 2e-5, "{name}: {worst}");
        }
        map(&mut engine, 1);
        for pos in (0..32).step_by(16) {
            engine.step(&[segment(1, &tokens, pos, 16)]).unwrap();
            let next = guess(&mut engine, 1, &tokens, pos, 16);
            assert_same(
                &[next],
                &single[0][pos + 15..][..1],
                &format!("{name}, 16 rows from {pos}"),
            );
        }
    }
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
fn official_code_agrees(name: &str, device: &str, client: Client) {
    let root = std::env::var("CRIA_TINY").unwrap();
    let temp = tempfile::tempdir().unwrap();
    let compare = |name: String, own: &[Vec<f32>], expected: &[Vec<f32>]| {
        let worst = distance(own, expected);
        let mut pairs = own.iter().zip(expected);
        let same = pairs
            .by_ref()
            .filter(|(a, b)| top1_argmax(a) == top1_argmax(b));
        let (same, all) = (same.count(), own.len());
        println!("{name}: {same} of {all} top tokens, largest relative difference {worst:.1e}");
        assert!(same == all && worst < 3e-5, "{name}: {worst}");
    };
    let (_, quant) = REFERENCES.iter().find(|(known, _)| *known == name).unwrap();
    let folder = std::path::Path::new(&root).join(name);
    let official = reference(&folder);
    let tokens = official.tokens;
    for run in official.runs {
        let bundle = run.open(&folder, temp.path(), *quant);
        let name = format!("{name}{} on {device}", run.setting());
        let config = config(&bundle.manifest.model_recipe, 1, tokens.len(), true);
        let mut engine = BlockEngine::new(bundle, client.clone(), config).unwrap();
        let own = logits(&mut engine, 0, &tokens, run.chunk());
        compare(name.clone(), &own, &run.logits);
        let guesses = draft_logits(&mut engine, &tokens, official.drafts.len());
        for (i, (own, expected)) in guesses.iter().zip(&official.drafts).enumerate() {
            compare(format!("{name} with draft {}", i + 1), own, expected);
        }
    }
}

/// Affine 4-bit (`fractional_q4`, gs=256) Muse Glimmer matches the host both directly from
/// safetensors (separate scale/offset planes) and from a packed `.cria` bundle (interleaved).
fn muse_glimmer_int4_matches_the_host(device: &str, client: Client) {
    let temp = tempfile::tempdir().unwrap();
    let published = temp.path().join("muse_glimmer_int4");
    std::fs::create_dir_all(&published).unwrap();
    common::muse_glimmer::write_int4(&published);
    let tokens = tokens(33, 96);
    for quant in [None, Some("native")] {
        let name = format!(
            "muse_glimmer_int4 ({}) on {device}",
            quant.unwrap_or("published")
        );
        let bundle = Arc::new(common::load(&published, temp.path(), quant));
        let mut host = HostBlocks::new(bundle.clone(), limits(2, 64)).unwrap();
        let exact = logits(&mut host, 0, &tokens, 16);
        let cfg = config(&bundle.manifest.model_recipe, 2, 64, true);
        let mut engine = BlockEngine::new(bundle.clone(), client.clone(), cfg).unwrap();
        let planned = planned(engine.model(), 2, 64);
        assert_eq!(engine.device_bytes() as u64, planned, "{name}");
        let single = logits(&mut engine, 0, &tokens, 1);
        let worst = distance(&single, &exact);
        println!("{name}: largest relative difference to the host {worst:.1e}");
        assert!(worst < 2e-5, "{name}: {worst}");
        for chunk in [1, 3, 16] {
            let again = logits(&mut engine, 0, &tokens, chunk);
            assert_same(&again, &single, &format!("{name}, chunks of {chunk}"));
        }
    }
}

/// DFlash-2 BF16, NVFP4, and INT4 (`fractional_q4`) drafters on GPU match `HostDFlash2` to
/// float precision and produce bit-identical greedy & sampled answers to undrafted `BlockEngine`.
fn dflash2_device_matches_the_host(device: &str, client: Client) {
    let temp = tempfile::tempdir().unwrap();
    let target_dir = temp.path().join("target_int4");
    std::fs::create_dir_all(&target_dir).unwrap();
    common::muse_glimmer::write_int4(&target_dir);
    let bundle = Arc::new(OcpBundle::open(&target_dir).unwrap());

    let prompt_a: Vec<u32> = (0..18).map(|i| ((i * 7 + 5) % 94) as u32).collect();
    let prompt_b: Vec<u32> = [&prompt_a[..16], &[11, 22]].concat();

    // Baseline undrafted greedy & sampled answers on GPU.
    let run_plain = |prompts: &[Vec<u32>], sampling: Sampling| -> Vec<Vec<u32>> {
        let mut cfg = config(&bundle.manifest.model_recipe, 2, 64, true);
        cfg.drafts = 0;
        let engine = BlockEngine::new(bundle.clone(), client.clone(), cfg).unwrap();
        let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default());
        for p in prompts {
            slots
                .submit(Request {
                    prompt: p.clone(),
                    max_new_tokens: 14,
                    sampling,
                    ..Request::default()
                })
                .unwrap();
        }
        slots
            .run_to_completion()
            .unwrap()
            .into_iter()
            .map(|o| o.generated_tokens)
            .collect()
    };

    let greedy = Sampling::default();
    let sampled = Sampling {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        seed: 777,
    };
    let plain_greedy = run_plain(&[prompt_a.clone(), prompt_b.clone()], greedy);
    let plain_sampled = run_plain(std::slice::from_ref(&prompt_a), sampled);

    // Helper to write a tiny DFlash-2 drafter checkpoint in BF16, NVFP4, or INT4.
    let write_drafter = |dir: &std::path::Path, fmt: &str, aligned: Option<&[u32]>| {
        use common::checkpoint::Checkpoint;
        use half::bf16;
        use serde_json::json;

        let (hidden, inter, vocab, head_dim) = (256usize, 256usize, 96usize, 64usize);
        let (conv_k, conv_g, rank, block_size) = (2usize, 16usize, 32usize, 8usize);
        let top_k = if aligned.is_some() { vocab } else { 8 };
        let cfg = json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "vocab_size": vocab,
            "is_causal": false,
            "sliding_window": 10,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "dflash_config": {
                "block_size": block_size,
                "mask_token_id": 95,
                "target_layer_ids": [0, 1],
                "conv_kernel_size": conv_k,
                "conv_group_size": conv_g,
                "selector_rank": rank,
                "selector_top_k": top_k
            }
        });
        let mut c = Checkpoint::new(match fmt {
            "bf16" => 61,
            "nvfp4" => 62,
            _ => 63,
        });
        let mat = |c: &mut Checkpoint, name: &str, shape: [usize; 2]| match fmt {
            "bf16" => c.bf16(format!("{name}.weight"), &shape, 0.0, 0.08),
            "nvfp4" => c.nvfp4(name, shape, 0.015, &[]),
            _ => c.fractional_q4(name, shape, 0.012),
        };
        mat(&mut c, "fc", [hidden, 2 * hidden]);
        c.bf16("hidden_norm.weight", &[hidden], 1.0, 0.1);
        c.bf16("norm.weight", &[hidden], 1.0, 0.1);
        let groups = hidden / conv_g;
        for l in 0..2 {
            let p = format!("layers.{l}");
            c.bf16(format!("{p}.input_layernorm.weight"), &[hidden], 1.0, 0.1);
            c.bf16(
                format!("{p}.post_attention_layernorm.weight"),
                &[hidden],
                1.0,
                0.1,
            );
            c.bf16(
                format!("{p}.attention_conv.base_kernel"),
                &[2, conv_k, hidden],
                0.5,
                0.1,
            );
            c.bf16(
                format!("{p}.attention_conv.kernel_projection.weight"),
                &[2 * conv_k * groups, hidden],
                0.0,
                0.05,
            );
            c.bf16(
                format!("{p}.mlp_conv.base_kernel"),
                &[2, conv_k, hidden],
                0.5,
                0.1,
            );
            c.bf16(
                format!("{p}.mlp_conv.kernel_projection.weight"),
                &[2 * conv_k * groups, hidden],
                0.0,
                0.05,
            );
            mat(&mut c, &format!("{p}.self_attn.q_proj"), [256, hidden]);
            mat(&mut c, &format!("{p}.self_attn.k_proj"), [128, hidden]);
            mat(&mut c, &format!("{p}.self_attn.v_proj"), [128, hidden]);
            mat(&mut c, &format!("{p}.self_attn.o_proj"), [hidden, 256]);
            c.bf16(
                format!("{p}.self_attn.q_norm.weight"),
                &[head_dim],
                1.0,
                0.1,
            );
            c.bf16(
                format!("{p}.self_attn.k_norm.weight"),
                &[head_dim],
                1.0,
                0.1,
            );
            mat(&mut c, &format!("{p}.mlp.gate_proj"), [inter, hidden]);
            mat(&mut c, &format!("{p}.mlp.up_proj"), [inter, hidden]);
            mat(&mut c, &format!("{p}.mlp.down_proj"), [hidden, inter]);
        }
        if let Some(traj) = aligned {
            let mut hp = vec![0.0f32; rank * hidden];
            let mut pred = vec![0.0f32; vocab * rank];
            let mut succ = vec![0.0f32; vocab * rank];
            for (i, w) in traj.windows(2).enumerate() {
                let dim = i % rank;
                for h in 0..hidden {
                    hp[dim * hidden + h] = 0.25;
                }
                pred[w[0] as usize * rank + dim] = 2.0;
                succ[w[1] as usize * rank + dim] = 8.0;
            }
            let to_bf16 = |v: &[f32]| -> Vec<u8> {
                v.iter()
                    .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
                    .collect()
            };
            c.add(
                "candidate_selector.hidden_projection.weight",
                safetensors::Dtype::BF16,
                &[rank, hidden],
                to_bf16(&hp),
            );
            c.add(
                "candidate_selector.predecessor_codebook",
                safetensors::Dtype::BF16,
                &[vocab, rank],
                to_bf16(&pred),
            );
            c.add(
                "candidate_selector.successor_codebook",
                safetensors::Dtype::BF16,
                &[vocab, rank],
                to_bf16(&succ),
            );
        } else {
            c.bf16(
                "candidate_selector.hidden_projection.weight",
                &[rank, hidden],
                0.0,
                0.08,
            );
            c.bf16(
                "candidate_selector.predecessor_codebook",
                &[vocab, rank],
                0.0,
                0.2,
            );
            c.bf16(
                "candidate_selector.successor_codebook",
                &[vocab, rank],
                0.0,
                0.2,
            );
        }
        std::fs::create_dir_all(dir).unwrap();
        c.write(dir, &cfg);
    };

    // Synthetic context + noise vectors for direct GPU vs CPU forward_block precision check.
    let ctx_len = 12usize;
    let ctx_concat: Vec<f32> = (0..ctx_len * 2 * 256)
        .map(|i| ((i as f32) * 0.037).sin() * 0.4)
        .collect();
    let noise_emb: Vec<f32> = (0..8 * 256)
        .map(|i| ((i as f32) * 0.053).cos() * 0.3)
        .collect();

    for (label, fmt, aligned) in [
        ("bf16", "bf16", None),
        ("nvfp4", "nvfp4", None),
        ("int4", "int4", None),
        ("aligned", "bf16", Some(plain_greedy[0].as_slice())),
    ] {
        let dir = temp.path().join(format!("dflash2_{label}"));
        write_drafter(&dir, fmt, aligned);

        // 1. Direct DeviceDFlash2 vs HostDFlash2 forward_block numerical parity.
        let mut host_d = HostDFlash2::open(&dir, 2, 64).unwrap();
        let mut dev_d = DeviceDFlash2::open(&dir, client.clone(), 2, 64).unwrap();
        let h_out = host_d.forward_block(0, ctx_len, &ctx_concat, &noise_emb);
        let d_out = dev_d
            .forward_block_host_io(0, ctx_len, &ctx_concat, &noise_emb)
            .unwrap();
        let h_rows: Vec<Vec<f32>> = h_out.chunks(256).map(<[f32]>::to_vec).collect();
        let d_rows: Vec<Vec<f32>> = d_out.chunks(256).map(<[f32]>::to_vec).collect();
        let diff = distance(&d_rows, &h_rows);
        println!("dflash2 ({label}) on {device}: forward_block max rel diff {diff:.1e}");
        assert!(diff < 2e-5, "dflash2 ({label}) on {device}: {diff}");

        // 2. End-to-end SlotManager + BlockEngine + DeviceDFlash2 lossless greedy & sampled parity.
        let mut cfg = config(&bundle.manifest.model_recipe, 2, 64, true);
        cfg.drafts = 7;
        cfg.outputs = 16;
        let mut engine = BlockEngine::new(bundle.clone(), client.clone(), cfg).unwrap();
        let (exec_client, exec_stream) = engine.device_stream().unwrap();
        let dev_e2e = DeviceDFlash2::open_on_stream(&dir, exec_client, exec_stream, 2, 64).unwrap();
        engine.watch(&dev_e2e.config().target_layer_ids).unwrap();
        let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default())
            .with_drafter(Box::new(dev_e2e));

        for p in [&prompt_a, &prompt_b] {
            slots
                .submit(Request {
                    prompt: p.clone(),
                    max_new_tokens: 14,
                    sampling: greedy,
                    ..Request::default()
                })
                .unwrap();
        }
        let out_g: Vec<Vec<u32>> = slots
            .run_to_completion()
            .unwrap()
            .into_iter()
            .map(|o| o.generated_tokens)
            .collect();
        assert_eq!(
            out_g, plain_greedy,
            "dflash2 ({label}) on {device}: greedy mismatch"
        );
        let m = slots.metrics();
        assert!(m.drafted_tokens > 0);
        if aligned.is_some() {
            assert!(
                m.accepted_tokens >= 6,
                "dflash2 ({label}) on {device}: expected multi-token acceptance, got {} of {}",
                m.accepted_tokens,
                m.drafted_tokens
            );
        }

        slots
            .submit(Request {
                prompt: prompt_a.clone(),
                max_new_tokens: 14,
                sampling: sampled,
                ..Request::default()
            })
            .unwrap();
        let out_s: Vec<Vec<u32>> = slots
            .run_to_completion()
            .unwrap()
            .into_iter()
            .map(|o| o.generated_tokens)
            .collect();
        assert_eq!(
            out_s, plain_sampled,
            "dflash2 ({label}) on {device}: sampled mismatch"
        );
    }
}
