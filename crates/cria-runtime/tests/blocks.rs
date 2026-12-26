//! The block engine on the CPU: its own consistency, and the logits of the official code.

#[path = "../../../tests/common/blocks.rs"]
mod common;

use common::{
    FAMILIES, Guesses, REFERENCES, answers, deepseek_v41, distance, draft_logits, guess, guessers,
    limits, logits, map, prompts, reference, segment, tokens, values,
};
use cria_ocp::OcpBundle;
use cria_runtime::{Executor, HostBlocks, top1_argmax};
use rayon::prelude::*;
use std::sync::Arc;

fn host(bundle: &Arc<OcpBundle>, slots: usize, context: usize) -> HostBlocks {
    HostBlocks::new(bundle.clone(), limits(slots, context)).unwrap()
}

/// Chunks and other slots do not change a sequence.
#[test]
fn steps_do_not_depend_on_their_shape() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let bundle = common::open(temp.path(), family, family.quants[0]);
        let mut engine = host(&bundle, 2, 64);
        let tokens = tokens(41, family.vocab);
        let single = logits(&mut engine, 0, &tokens, 1);
        assert!(single.iter().flatten().all(|x| x.is_finite()));
        assert_eq!(single, logits(&mut engine, 0, &tokens, 7));
        assert_eq!(single, logits(&mut engine, 1, &tokens, 16));
        // Watching layers shows the stream and changes nothing.
        engine.watch(&[0, family.layers - 1]).unwrap();
        map(&mut engine, 0);
        let watched = engine.step(&[segment(0, &tokens, 0, 8)]).unwrap();
        assert!(
            watched
                .into_iter()
                .map(values)
                .eq(single[..8].iter().cloned())
        );
        let streams = engine.watched().unwrap();
        assert_eq!(streams.len(), 2 * 8);
        assert_ne!(streams[0], streams[8]);
        assert!(engine.watch(&[family.layers]).is_err());
        engine.watch(&[]).unwrap();
        // Both slots in the same steps, with different tokens
        let other: Vec<u32> = tokens.iter().rev().copied().collect();
        (0..2).for_each(|slot| map(&mut engine, slot));
        for pos in (0..40).step_by(8) {
            let segments = [segment(0, &other, pos, 8), segment(1, &tokens, pos, 8)];
            let outputs = engine.step(&segments).unwrap();
            for (i, output) in outputs.into_iter().skip(8).enumerate() {
                assert_eq!(values(output), single[pos + i], "{}", family.name);
            }
        }
    }
}

/// Requests with a common start share its state, and guesses are checked in the same steps. Both
/// leave the answers as they would be alone.
#[test]
fn answers_survive_prefix_reuse_and_drafts() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let bundle = common::open(temp.path(), family, family.quants[0]);
        let alone: Vec<Vec<u32>> = prompts(family.vocab)
            .into_iter()
            .map(|prompt| {
                let mut engine = host(&bundle, 1, 64);
                let mut all = prompt.clone();
                for _ in 0..12 {
                    let last = logits(&mut engine, 0, &all, 16).pop().unwrap();
                    all.push(top1_argmax(&last) as u32);
                }
                all.split_off(prompt.len())
            })
            .collect();
        for &guesses in guessers(family) {
            let engine = Box::new(host(&bundle, 2, 64));
            let (shared, reused) = answers(engine, family.vocab, guesses);
            assert_eq!(shared, alone, "{}, guesses: {guesses:?}", family.name);
            assert!(reused >= 32, "{}: {reused}", family.name);
        }
    }
}

/// Draft layers take whole prompts at once, and leave the model's own state alone.
#[test]
fn draft_passes_do_not_depend_on_their_shape() {
    let temp = tempfile::tempdir().unwrap();
    for family in FAMILIES.iter().filter(|f| f.draft) {
        let bundle = common::open(temp.path(), family, family.quants[0]);
        let mut engine = host(&bundle, 2, 64);
        let tokens = tokens(41, family.vocab);
        let plain = logits(&mut engine, 0, &tokens, 1);
        let single = draft_logits(&mut engine, &tokens, 2);
        assert!(single.iter().flatten().flatten().all(|x| x.is_finite()));
        map(&mut engine, 1);
        for pos in (0..32).step_by(16) {
            let step = engine.step(&[segment(1, &tokens, pos, 16)]).unwrap();
            assert!(
                step.into_iter()
                    .map(values)
                    .eq(plain[pos..pos + 16].iter().cloned())
            );
            let next = guess(&mut engine, 1, &tokens, pos, 16);
            assert_eq!(next, single[0][pos + 15], "{}", family.name);
        }
    }
}

/// DeepSeek V4.1 rounds activations to a few bits. On the edge between two codes, round-off decides, and
/// two correct engines part. The weights of its small model keep clear of that, so engines can be compared.
#[test]
fn round_off_does_not_decide_results() {
    let family = FAMILIES.iter().find(|f| f.name == "deepseek_v41").unwrap();
    let run = |nudge: Option<(u64, f32)>| {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("nudged");
        let published = dir.join(family.name);
        std::fs::create_dir_all(&published).unwrap();
        deepseek_v41::write_nudged(&published, nudge);
        let bundle = Arc::new(common::load(&published, &dir, family.quants[0]));
        let rows = logits(&mut host(&bundle, 1, 64), 0, &tokens(41, family.vocab), 16);
        let engine = Box::new(host(&bundle, 2, 64));
        (rows, answers(engine, family.vocab, Guesses::Off).0)
    };
    let (exact, expected) = run(None);
    // GPUs differ from the CPU as much as with the smallest nudge. Processors differ as well, in the last bit
    // of `exp` or in the order of a sum. The largest nudge leaves room for both.
    let nudges = [1e-7, 3e-7, 5e-7].map(|by| (1..=8).map(move |seed| (seed, by)));
    let nudges: Vec<(u64, f32)> = nudges.into_iter().flatten().collect();
    nudges.into_par_iter().for_each(|(seed, by)| {
        let (rows, answers) = run(Some((seed, by)));
        let worst = distance(&rows, &exact);
        assert!(worst < 2e-5, "nudge {seed} by {by:e}: {worst}");
        assert_eq!(answers, expected, "nudge {seed} by {by:e}");
    });
}

/// Small checkpoints in the published layouts, against what the official code makes of them.
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_code_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    let temp = tempfile::tempdir().unwrap();
    let compare = |name: String, own: &[Vec<f32>], expected: &[Vec<f32>]| {
        let worst = distance(own, expected);
        let pairs = own.iter().zip(expected);
        let same = pairs.filter(|(a, b)| top1_argmax(a) == top1_argmax(b));
        let (same, all) = (same.count(), own.len());
        println!(
            "{name}: {same} of {all} top tokens agree, largest relative difference {worst:.1e}"
        );
        // Where a sequence leaves the expected one says a lot about the reason.
        let pairs = own.iter().zip(expected);
        let far = |(a, b)| distance(std::slice::from_ref(a), std::slice::from_ref(b)) > 2e-5;
        let far: Vec<usize> = (0..all)
            .zip(pairs.map(far))
            .filter(|x| x.1)
            .map(|x| x.0)
            .collect();
        if !far.is_empty() {
            println!("{name}: tokens that differ: {far:?}");
        }
        assert_eq!(same, all, "{name}");
        assert!(worst < 2e-5, "{name}: {worst}");
    };
    for &(name, quant) in REFERENCES {
        let folder = std::path::Path::new(&root).join(name);
        let official = reference(&folder);
        let tokens = official.tokens;
        for run in official.runs {
            let bundle = run.open(&folder, temp.path(), quant);
            let mut engine = host(&bundle, 1, tokens.len());
            let own = logits(&mut engine, 0, &tokens, run.chunk());
            compare(format!("{name}{}", run.setting()), &own, &run.logits);
            let depth = official.drafts.len();
            let guesses = draft_logits(&mut engine, &tokens, depth);
            for (i, (own, expected)) in guesses.iter().zip(&official.drafts).enumerate() {
                compare(format!("{name} with draft {}", i + 1), own, expected);
            }
        }
    }
}
