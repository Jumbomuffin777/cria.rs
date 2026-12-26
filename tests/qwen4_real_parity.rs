//! Full-weight Qwen4 parity against `tools/qwen4_reference.py`.
//!
//! - `CRIA_QWEN4_BUNDLE`: packed bundle.
//! - `CRIA_QWEN4_REF`: reference files separated by `;`. One made from the same bundle isolates
//!   runtime errors. One made from the original checkpoint also measures quantization loss.
//! - `CRIA_QWEN4_BACKEND`: `cuda` (default), `vulkan` or `metal`.
//! - `CRIA_QWEN4_BUDGET`: most VRAM for batched steps, in GiB. Experts that do not fit run on the CPU.
//! - `CRIA_QWEN4_GENERATE`: optional output path. Continues every `chat*` prompt greedily and
//!   writes the sequences as a prompt file for the reference script. Running this test on the
//!   resulting reference checks that every generated token is also the reference's choice.
//! - `CRIA_QWEN4_VERBOSE=1`: print every layer, and where each position first deviates.

#![cfg(feature = "gpu")]

#[path = "common/gpu.rs"]
mod gpu;

use cria_ocp::OcpBundle;
use cria_planner::{KvFormat, probe_system};
use cria_runtime::{
    DraftSegment, DrafterChoice, GpuEngine, Output, Outputs, PAGE_TOKENS, Prediction, Qwen4State,
    Segment, ServingOptions, TracePoint, Wanted, kl_divergence, plan_serving, top1_argmax,
};
use safetensors::SafeTensors;
use std::collections::BTreeMap;
use std::env::var;
use std::sync::Arc;
use std::time::Instant;

const EOS: [u32; 2] = [248046, 248044];

/// Expert choices closer than this can flip from rounding alone. Runtime activations differ from
/// the reference by about 1e-6, and router logits have a magnitude of a few units.
const ROUTER_TIE: f32 = 2e-5;

fn open_client(backend: &str) -> cubecl::client::Client {
    match backend {
        #[cfg(feature = "cuda")]
        "cuda" => gpu::cuda(),
        #[cfg(feature = "vulkan")]
        "vulkan" => gpu::vulkan(),
        #[cfg(feature = "metal")]
        "metal" => gpu::metal(),
        other => panic!("backend {other} is not compiled in"),
    }
}

/// One stored position of a `[positions, width]` tensor.
fn row(file: &SafeTensors<'_>, name: &str, index: usize) -> Option<Vec<f32>> {
    let view = file.tensor(name).ok()?;
    let width = view.shape()[1] * 4;
    let bytes = &view.data()[index * width..(index + 1) * width];
    let (values, _) = bytes.as_chunks::<4>();
    Some(values.iter().map(|&b| f32::from_le_bytes(b)).collect())
}

fn integers(file: &SafeTensors<'_>, name: &str) -> Vec<usize> {
    let (values, _) = file.tensor(name).unwrap().data().as_chunks::<8>();
    values
        .iter()
        .map(|&b| i64::from_le_bytes(b) as usize)
        .collect()
}

fn relative_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (&a, &e) in actual.iter().zip(expected) {
        diff += f64::from(a - e).powi(2);
        norm += f64::from(e).powi(2);
    }
    (diff / norm.max(1e-30)).sqrt() as f32
}

fn prompt_names(file: &SafeTensors<'_>) -> Vec<String> {
    let names = file.names().into_iter();
    let names = names.filter_map(|n| n.strip_suffix(".tokens").map(str::to_owned));
    let mut names: Vec<_> = names.collect();
    names.sort();
    names
}

/// The first position where some layer's choice of experts is within rounding error. Later tokens
/// attend to a flipped choice, so only the tokens before it must match to rounding error.
fn first_tie(file: &SafeTensors<'_>, name: &str, tokens: usize) -> usize {
    let margins = file.tensor(&format!("{name}.router_margin")).unwrap();
    let tie = |t: usize| {
        (0..margins.shape()[0]).any(|layer| {
            let at = (layer * tokens + t) * 4;
            let bytes = margins.data()[at..at + 4].try_into().unwrap();
            f32::from_le_bytes(bytes) < ROUTER_TIE
        })
    };
    (0..tokens).find(|&t| tie(t)).unwrap_or(tokens)
}

#[test]
#[ignore = "requires CRIA_QWEN4_BUNDLE, CRIA_QWEN4_REF and a GPU that holds the full model"]
fn full_weights_match_reference() {
    let backend = var("CRIA_QWEN4_BACKEND").unwrap_or_else(|_| "cuda".into());
    let start = Instant::now();
    let bundle = OcpBundle::open(var("CRIA_QWEN4_BUNDLE").expect("CRIA_QWEN4_BUNDLE")).unwrap();
    let engine = GpuEngine::load_single(Arc::new(bundle), open_client(&backend)).unwrap();
    eprintln!(
        "[{backend}] loaded in {:.1}s",
        start.elapsed().as_secs_f32()
    );
    let references = var("CRIA_QWEN4_REF").expect("CRIA_QWEN4_REF");
    let failures: Vec<_> = references
        .split(';')
        .enumerate()
        .flat_map(|(i, path)| compare(&engine, &backend, path, i == 0))
        .collect();
    assert!(failures.is_empty(), "parity failures: {failures:?}");
}

/// Names of prompts that miss the runtime parity gate. Only a same-weights reference can fail it.
fn compare(engine: &GpuEngine, backend: &str, path: &str, first: bool) -> Vec<String> {
    let bytes = std::fs::read(path).unwrap();
    let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
    let same_weights = header
        .metadata()
        .as_ref()
        .is_some_and(|m| m.get("weights").is_some_and(|w| w == "cria"));
    let file = SafeTensors::deserialize(&bytes).unwrap();
    eprintln!(
        "[{backend}] reference weights: {}",
        if same_weights {
            "packed bundle"
        } else {
            "original checkpoint"
        }
    );

    let prompts = prompt_names(&file);
    let mut failures = Vec::new();
    let mut continuations = Vec::new();

    for name in &prompts {
        let tokens = integers(&file, &format!("{name}.tokens"));
        let keep = integers(&file, &format!("{name}.keep"));
        let exact = first_tie(&file, name, tokens.len());
        let mut violation = None;
        let mut state = Qwen4State::new(&engine.model);
        let (mut max_kl, mut sum_kl, mut max_diff) = (0.0f32, 0.0f32, 0.0f32);
        let (mut agree, mut greedy, mut greedy_total) = (0usize, 0usize, 0usize);
        let mut misses = Vec::new();
        let mut layers: BTreeMap<(usize, &str), f32> = BTreeMap::new();
        let mut logits = Vec::new();
        let begin = Instant::now();

        for (pos, &token) in tokens.iter().enumerate() {
            let Some(index) = keep.iter().position(|&p| p == pos) else {
                logits = engine.forward_token(token as u32, &mut state).unwrap();
                continue;
            };
            let mut first = None;
            let mut trace = |layer: usize, point: TracePoint, actual: &[f32]| {
                let label = match point {
                    TracePoint::Ple => "ple",
                    TracePoint::Mixer => "attn",
                    TracePoint::Ffn => "mlp",
                    TracePoint::Layer => "out",
                };
                let key = format!("{name}.layer.{layer}.{label}");
                let expected = row(&file, &key, index).unwrap_or_else(|| panic!("missing {key}"));
                let error = relative_error(actual, &expected);
                let worst = layers.entry((layer, label)).or_default();
                *worst = worst.max(error);
                if error > 1e-4 && first.is_none() {
                    first = Some(format!("layer {layer} {label} ({error:.1e})"));
                }
            };
            logits = engine
                .forward_token_traced(token as u32, &mut state, Some(&mut trace))
                .unwrap();
            let expected = row(&file, &format!("{name}.logits"), index).unwrap();
            let kl = kl_divergence(&expected, &logits);
            max_kl = max_kl.max(kl);
            sum_kl += kl;
            if kl > if pos < exact { 1e-5 } else { 0.1 } && violation.is_none() {
                violation = Some(format!("KL {kl:.1e} at position {pos}"));
            }
            if var("CRIA_QWEN4_VERBOSE").is_ok() {
                let first = first.as_deref().unwrap_or("nowhere");
                eprintln!("    pos {pos:>5} KL {kl:.1e}, first deviates in {first}");
            }
            max_diff = expected
                .iter()
                .zip(&logits)
                .fold(max_diff, |m, (a, b)| m.max((a - b).abs()));
            let best = top1_argmax(&expected);
            if best == top1_argmax(&logits) {
                agree += 1;
            } else {
                let margin = expected[best] - expected[top1_argmax(&logits)];
                misses.push(format!("pos {pos} (reference margin {margin:.4})"));
                if (pos < exact || margin > 0.1) && violation.is_none() {
                    violation = Some(format!("different token at position {pos}"));
                }
            }
            if name.starts_with("gen_")
                && let Some(&next) = tokens.get(pos + 1)
            {
                greedy_total += 1;
                greedy += usize::from(next == best);
            }
        }

        let worst = |label: &str| {
            layers
                .iter()
                .filter(|((_, l), _)| *l == label)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or_else(|| "-".into(), |((l, _), e)| format!("{e:.1e}@L{l}"))
        };
        eprintln!(
            "[{backend}] {name:<14} {:>4} tok, {:>2} checked | KL max {max_kl:.2e} mean {:.2e} | top-1 {agree}/{} | max logit diff {max_diff:.3} | rel. error ple {} attn {} mlp {} out {} | {:.1}s",
            tokens.len(),
            keep.len(),
            sum_kl / keep.len() as f32,
            keep.len(),
            worst("ple"),
            worst("attn"),
            worst("mlp"),
            worst("out"),
            begin.elapsed().as_secs_f32(),
        );
        if exact < tokens.len() {
            eprintln!(
                "[{backend}] {name:<14} first expert choice within rounding error at {exact}"
            );
        }
        if greedy_total > 0 {
            eprintln!(
                "[{backend}] {name:<14} reference picks the same next token {greedy}/{greedy_total}"
            );
        }
        for miss in &misses {
            eprintln!("[{backend}] {name:<14} top-1 differs at {miss}");
        }
        if var("CRIA_QWEN4_VERBOSE").is_ok() {
            for ((layer, label), error) in &layers {
                eprintln!("    layer {layer:>2} {label:<4} {error:.2e}");
            }
        }
        if greedy != greedy_total && violation.is_none() {
            violation = Some("a generated token differs from the reference".into());
        }
        if same_weights && let Some(violation) = violation {
            failures.push(format!("{name}: {violation}"));
        }

        if first && var("CRIA_QWEN4_GENERATE").is_ok() && name.starts_with("chat") {
            let mut sequence: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
            let begin = Instant::now();
            for _ in 0..64 {
                let next = top1_argmax(&logits) as u32;
                sequence.push(next);
                if EOS.contains(&next) {
                    break;
                }
                logits = engine.forward_token(next, &mut state).unwrap();
            }
            let new = sequence.len() - tokens.len();
            eprintln!(
                "[{backend}] gen_{name}: {new} tokens, {:.2} tok/s, stopped at EOS: {}",
                new as f32 / begin.elapsed().as_secs_f32(),
                EOS.contains(sequence.last().unwrap()),
            );
            let keep: Vec<_> = (tokens.len() - 1..sequence.len()).collect();
            continuations.push(serde_json::json!({
                "name": format!("gen_{name}"), "tokens": sequence, "keep": keep
            }));
        }
    }

    if first && let Ok(path) = var("CRIA_QWEN4_GENERATE") {
        std::fs::write(path, serde_json::to_vec(&continuations).unwrap()).unwrap();
    }
    failures
}

/// One prompt in its own slot.
struct Lane {
    name: String,
    tokens: Vec<u32>,
    keep: Vec<usize>,
    pos: usize,
    /// First position that may differ by more than rounding.
    exact: usize,
    /// KL divergence and position of every check, for the model and for its draft layer.
    checks: [Vec<(f32, usize)>; 2],
    different: Vec<String>,
}

impl Lane {
    fn check(&mut self, layer: usize, pos: usize, expected: &[f32], actual: &[f32]) {
        self.checks[layer].push((kl_divergence(expected, actual), pos));
        let (best, ours) = (top1_argmax(expected), top1_argmax(actual));
        let margin = expected[best] - expected[ours];
        if best != ours && (pos < self.exact || margin > 0.1) {
            let what = ["token", "guess"][layer];
            self.different
                .push(format!("{what} at {pos} (margin {margin:.3})"));
        }
    }
}

/// All prompts share the same steps, in chunks whose sizes change all the time. The reference must be
/// made with `--mtp` to check the draft layer as well.
#[test]
#[ignore = "requires CRIA_QWEN4_BUNDLE, CRIA_QWEN4_REF and a GPU"]
fn batched_steps_match_reference() {
    let backend = var("CRIA_QWEN4_BACKEND").unwrap_or_else(|_| "cuda".into());
    let references = var("CRIA_QWEN4_REF").expect("CRIA_QWEN4_REF");
    let bytes = std::fs::read(references.split(';').next().unwrap()).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut lanes: Vec<_> = prompt_names(&file)
        .into_iter()
        .map(|name| {
            let tokens = integers(&file, &format!("{name}.tokens"));
            Lane {
                keep: integers(&file, &format!("{name}.keep")),
                pos: 0,
                exact: first_tie(&file, &name, tokens.len()),
                tokens: tokens.into_iter().map(|t| t as u32).collect(),
                checks: Default::default(),
                different: Vec::new(),
                name,
            }
        })
        .collect();
    let guesses = file.names().iter().any(|n| n.ends_with(".mtp_logits"));

    let bundle = Arc::new(OcpBundle::open(var("CRIA_QWEN4_BUNDLE").unwrap()).unwrap());
    let probe = probe_system(false);
    let gpu = probe.first_gpu(backend.parse().unwrap());
    let pages = |lane: &Lane| lane.tokens.len().div_ceil(PAGE_TOKENS);
    let options = ServingOptions {
        kv_tokens: lanes.iter().map(pages).sum::<usize>() * PAGE_TOKENS,
        kv_format: Some(KvFormat::F32),
        drafts: usize::from(guesses),
        drafter: if guesses {
            DrafterChoice::Mtp
        } else {
            DrafterChoice::Off
        },
        snapshot_bytes: 0,
        vram_budget: var("CRIA_QWEN4_BUDGET")
            .ok()
            .map(|gib| gib.parse::<u64>().unwrap() << 30),
        ..ServingOptions::new(
            lanes.len(),
            lanes.iter().map(pages).max().unwrap() * PAGE_TOKENS,
        )
    };
    let plan = plan_serving(&bundle, &probe, gpu.unwrap().index, &options).unwrap();
    let shape = plan.batch.as_ref().unwrap().shape;
    let client = open_client(&backend);
    let engine = GpuEngine::from_plan(bundle, &plan, |_| Ok(client.clone()), Default::default());
    let mut batch = engine.unwrap().batch(shape.into()).unwrap();
    eprintln!(
        "[{backend}] {} of {} experts on the device",
        plan.gpus[0].hot_experts_resident, plan.gpus[0].total_routed_experts_assigned
    );
    let mut page = 0;
    for (slot, lane) in lanes.iter().enumerate() {
        batch.clear_slot(slot);
        for index in 0..pages(lane) {
            batch.map_page(slot, index, page);
            page += 1;
        }
    }

    let begin = Instant::now();
    for step in 0.. {
        // Slot and positions of every chunk. A chunk ends where the reference has logits.
        let mut chunks = Vec::new();
        let mut free = shape.rows;
        for turn in 0..lanes.len() {
            let slot = (step + turn) % lanes.len();
            let lane = &lanes[slot];
            let most = free.min(1 + (7 * step + 5 * turn) % 41);
            let next = lane.keep.iter().find(|&&k| k >= lane.pos);
            if let Some(&next) = next.filter(|_| most > 0) {
                let end = (lane.pos + most).min(next + 1);
                chunks.push((slot, lane.pos, end, end == next + 1));
                free -= end - lane.pos;
            }
        }
        if chunks.is_empty() {
            break;
        }
        chunks.sort_unstable();
        let segments: Vec<_> = chunks
            .iter()
            .map(|&(slot, pos, end, checked)| Segment {
                slot,
                pos,
                tokens: &lanes[slot].tokens[pos..end],
                previous: &lanes[slot].tokens[..pos],
                replay: 0,
                certain: end - pos,
                outputs: if checked {
                    Outputs::Last
                } else {
                    Outputs::None
                },
                greedy: false,
            })
            .collect();
        let outputs = batch.step(&segments).unwrap();
        // The draft layer needs the token after each row, which the last one of a prompt does not have.
        let mut drafts = Vec::new();
        let mut source = 0;
        for &(slot, pos, end, checked) in &chunks {
            let tokens = &lanes[slot].tokens;
            let last = end.min(tokens.len() - 1);
            if guesses && last > pos {
                drafts.push(DraftSegment {
                    slot,
                    source,
                    pos,
                    tokens: &tokens[pos + 1..=last],
                    wanted: match checked && last == end {
                        true => Wanted::Logits,
                        false => Wanted::Nothing,
                    },
                });
            }
            source += end - pos;
        }
        let predictions = match drafts.is_empty() {
            true => Vec::new(),
            false => batch.draft_pass(&drafts).unwrap(),
        };
        let (mut outputs, mut predictions) = (outputs.into_iter(), predictions.into_iter());
        for (slot, _, end, checked) in chunks {
            let lane = &mut lanes[slot];
            lane.pos = end;
            if !checked {
                continue;
            }
            let index = lane.keep.iter().position(|&k| k == end - 1).unwrap();
            let expected = row(&file, &format!("{}.logits", lane.name), index).unwrap();
            let Some(Output::Logits(actual)) = outputs.next() else {
                panic!("no logits for {}", lane.name);
            };
            lane.check(0, end - 1, &expected, &actual);
            if guesses && end < lane.tokens.len() {
                let expected = row(&file, &format!("{}.mtp_logits", lane.name), index).unwrap();
                let Some(Prediction::Logits(actual)) = predictions.next() else {
                    panic!("no prediction for {}", lane.name);
                };
                lane.check(1, end - 1, &expected[..actual.len()], &actual);
            }
        }
    }

    let mut failures = Vec::new();
    for lane in &lanes {
        for (what, checks) in ["model", "draft layer"].iter().zip(&lane.checks) {
            let Some(worst) = checks.iter().copied().max_by(|a, b| a.0.total_cmp(&b.0)) else {
                continue;
            };
            let mean = checks.iter().map(|c| c.0).sum::<f32>() / checks.len() as f32;
            eprintln!(
                "[{backend}] {:<10} {what:<11} {:>3} checked | KL mean {mean:.1e}, max {:.1e} at {}",
                lane.name,
                checks.len(),
                worst.0,
                worst.1
            );
            let limit = |pos: usize| if pos < lane.exact { 2e-5 } else { 0.1 };
            if checks.iter().any(|&(kl, pos)| kl > limit(pos)) {
                failures.push(format!("{} ({what}): KL {:.1e}", lane.name, worst.0));
            }
        }
        failures.extend(lane.different.iter().map(|d| format!("{}: {d}", lane.name)));
    }
    let tokens: usize = lanes.iter().map(|l| l.pos).sum();
    let seconds = begin.elapsed().as_secs_f32();
    eprintln!("[{backend}] {tokens} tokens in {seconds:.1} s");
    assert!(failures.is_empty(), "parity failures: {failures:?}");
}
