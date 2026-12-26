//! The block engine on GPUs, against the same blocks on the CPU and against the official code.

#![cfg(feature = "gpu")]

#[path = "common/blocks.rs"]
mod common;
#[path = "common/gpu.rs"]
mod gpu;

use common::{
    FAMILIES, Family, Guesses, REFERENCES, answers, distance, draft_logits, guess, guessers,
    limits, logits, map, reference, segment, tokens, values,
};
use cria_kernels::batch::attention::PageFormat;
use cria_planner::{BatchShape, KvFormat, batch_memory};
use cria_recipes::ModelRecipe;
use cria_runtime::{BatchConfig, BlockEngine, Executor, HostBlocks, Output, Outputs, top1_argmax};
use cubecl::prelude::Client;
use gpu::*;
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
#[cfg(feature = "metal")]
tests!(metal);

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
