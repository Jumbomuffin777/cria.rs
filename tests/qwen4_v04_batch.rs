//! Batched steps against the single-token path, and against themselves in other batch shapes.

#![cfg(feature = "gpu")]

mod common;
#[path = "common/gpu.rs"]
mod gpu;

use cria_kernels::batch::attention::{
    AttentionBuffers, AttentionStep, PAGE, PageFormat, PageLayout, TAIL, attention_columns,
    attention_step, query_columns,
};
use cria_kernels::batch::gemm::{Fuse, Geometry, Matrix, RowCount, gemm};
use cria_kernels::batch::{ROW_WORDS, SEGMENT_WORDS, Step};
use cria_kernels::sparse_attention::QsaShape;
use cria_ocp::OcpBundle;
use cria_runtime::{
    BatchConfig, BatchEngine, DraftSegment, GpuEngine, Output, Outputs, Prediction, Qwen4State,
    Segment, TieredExpertConfig, TuneCache, TuneDevice, Wanted, top1_argmax,
};
use cubecl::client::Client;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use tempfile::TempDir;

const SLOTS: usize = 4;
const CONTEXT: usize = 96;
/// Ends the n-gram history of the lexical memory.
const EOS: u32 = 255;

fn config(format: PageFormat) -> BatchConfig {
    BatchConfig {
        slots: SLOTS,
        rows: 32,
        outputs: 32,
        context: CONTEXT,
        pages: SLOTS * CONTEXT / PAGE,
        format,
        drafts: 4,
        draft_layer: false,
        snapshots: 2,
        capture: true,
    }
}

/// A batch engine whose slots own fixed pages. Pages run backwards, so page tables matter.
fn open(engine: &GpuEngine, config: BatchConfig) -> BatchEngine {
    let mut batch = engine.batch(config).unwrap();
    let per_slot = CONTEXT / PAGE;
    for slot in 0..SLOTS {
        for i in 0..per_slot {
            let page = (config.pages - 1 - slot * per_slot - i) as u32;
            batch.map_page(slot, i, page);
        }
    }
    batch
}

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut t: Vec<u32> = common::values(seed, n, 127.0)
        .into_iter()
        .map(|v| (v + 127.5) as u32)
        .collect();
    t[n / 3] = EOS;
    t
}

fn segment<'a>(slot: usize, all: &'a [u32], from: usize, to: usize) -> Segment<'a> {
    Segment {
        slot,
        pos: from,
        tokens: &all[from..to],
        previous: &all[..from],
        replay: 0,
        certain: to - from,
        outputs: Outputs::All,
        greedy: false,
    }
}

fn step(batch: &mut BatchEngine, segments: &[Segment<'_>]) -> Vec<Vec<f32>> {
    let logits = |output| match output {
        Output::Logits(logits) => logits,
        Output::Best(_) => panic!("asked for logits"),
    };
    let outputs = batch.step(segments).unwrap();
    outputs.into_iter().map(logits).collect()
}

fn relative_error(actual: &[f32], expected: &[f32]) -> f32 {
    let norm = expected.iter().map(|e| e * e).sum::<f32>().sqrt();
    let diff = actual.iter().zip(expected).map(|(a, e)| (a - e).powi(2));
    diff.sum::<f32>().sqrt() / norm
}

/// Process `prompt` with drafts of which some are wrong, and hand the logits of all valid rows to
/// `check`. `before` runs ahead of every step.
fn draft_rounds(
    batch: &mut BatchEngine,
    slot: usize,
    prompt: &[u32],
    before: impl Fn(&mut BatchEngine, usize),
    mut check: impl FnMut(usize, &[f32]),
) {
    batch.clear_slot(slot);
    step(batch, &[segment(slot, prompt, 0, 9)]);
    let (mut pos, mut replay) = (9, 0);
    for (round, accept) in [4, 0, 2, 1, 4, 4, 3, 0, 0, 1, 2, 4].into_iter().enumerate() {
        // The first token is certain, `accept` drafts are right, and the rest are not.
        let mut guess = prompt[pos..pos + 5].to_vec();
        for g in &mut guess[accept + 1..] {
            *g = (*g + 1 + round as u32) % 250;
        }
        let segment = Segment {
            slot,
            pos,
            tokens: &guess,
            previous: &prompt[..pos],
            replay,
            certain: 1,
            outputs: Outputs::All,
            greedy: false,
        };
        before(batch, round);
        let logits = step(batch, &[segment]);
        for (i, logits) in logits[..=accept].iter().enumerate() {
            check(pos + i, logits);
        }
        pos += accept + 1;
        replay = accept;
    }
}

/// Matrices are read as they were packed. Only the seven smallest FP8 numbers may become zero, where a
/// device has no subnormal numbers.
fn fp8_codes_are_read_right(c: &Client) {
    // Row `code` of the matrix has that code in one column and zeros in the others.
    const COLUMNS: usize = 32;
    let mut codes = vec![0u8; 256 * COLUMNS];
    for code in 0..256 {
        codes[code * COLUMNS + code % COLUMNS] = code as u8;
    }
    let up = |bytes: &[u8]| c.create_from_slice(bytes);
    let w = Matrix {
        data: up(&codes),
        // One block per row, with a scale of one.
        scales: Some(up(&[127; 256])),
        m: 256,
        k: COLUMNS,
    };
    let rows = RowCount {
        step: up(&1u32.to_ne_bytes()),
        len: 1,
        at: 0,
        capacity: 1,
    };
    for (run, split) in [(1, false), (4, false), (2, true)] {
        let x = up(bytemuck::cast_slice(&[1.0f32; COLUMNS]));
        let out = c.empty(256 * 4);
        let geometry = Geometry {
            tile: 1,
            run,
            split,
        };
        gemm(c, &w, x, out.clone(), &rows, geometry, Fuse::None);
        let read = c.read_one(out).unwrap();
        let values: &[f32] = bytemuck::cast_slice(&read);
        let mut zeros = 0;
        for (code, &value) in values.iter().enumerate() {
            let size = code & 0x7F;
            let exact = cria_ocp::e4m3_to_f32(code as u8);
            if size == 0x7F || value == exact {
                continue;
            }
            let small = (1..8).contains(&size) && value == 0.0;
            assert!(small, "FP8 code {code} is {exact}, not {value}");
            zeros += 1;
        }
        assert!([0, 14].contains(&zeros), "{zeros} codes are read as zero");
    }
}

/// Every stored key and value is the nearest value its format can hold, from tiny to huge inputs.
fn pages_round_to_nearest(c: &Client) {
    let s = QsaShape {
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        rotary_dim: 32,
        index_heads: 2,
        index_dim: 64,
        group_budget: 2,
        theta: 1e7,
        eps: 1e-6,
    };
    let up = |v: &[f32]| c.create_from_slice(bytemuck::cast_slice(v));
    let ints = |v: &[u32]| c.create_from_slice(bytemuck::cast_slice(v));
    // Slot 0 at position 21, which lies in its second page. That page is number 2 of the pool.
    let (pos, page) = (21usize, 2usize);
    let step = Step {
        header: ints(&[1, 1, 0, 0]),
        rows: ints(&[0, pos as u32, 0, 0]),
        segments: ints(&[0, 0, 1, pos as u32, 0, 1, 0, 0]),
        outputs: ints(&[0]),
        max_rows: 1,
        max_segments: 1,
        max_outputs: 1,
    };
    assert_eq!((ROW_WORDS, SEGMENT_WORDS), (4, 8));
    let mut proj = common::values(5, attention_columns(&s), 1.0);
    for (i, v) in proj.iter_mut().enumerate() {
        *v *= 10f32.powi(i as i32 % 7 - 4);
    }
    let buffers = AttentionBuffers {
        table: ints(&[1, page as u32]),
        table_len: 2,
        table_stride: 2,
        rope: up(&s.rope_table(pos)),
        query: c.empty(query_columns(&s) * 4),
        scores: c.empty(4),
        selected: c.empty(4),
    };
    let norms = up(&vec![1.0; 2 * (s.head_dim + s.index_dim)]);
    let state = up(&vec![0.0; TAIL * s.index_dim]);
    let (proj, out) = (up(&proj), c.empty(s.heads * s.head_dim * 4));
    let mut exact: Vec<f32> = Vec::new();
    for format in [
        PageFormat::F32,
        PageFormat::F16,
        PageFormat::Int8,
        PageFormat::Fp8,
    ] {
        let layout = PageLayout::new(&s, format);
        let pages = ints(&vec![0; 3 * layout.words]);
        let a = AttentionStep {
            capacity: 1,
            max_groups: 0,
            stride: TAIL * s.index_dim,
            tails: 0,
            state_len: TAIL * s.index_dim,
            pages_len: 3 * layout.words,
        };
        attention_step(
            c, &step, &s, &layout, &a, &buffers, &norms, &proj, &state, &pages, &out,
        );
        let bytes = c.read_one(pages).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let words = &words[page * layout.words..][..layout.words];
        let vectors = 2 * s.kv_heads;
        let line = pos % PAGE * vectors;
        for v in 0..vectors {
            let per = s.head_dim / format.packing();
            let raw: &[u8] = bytemuck::cast_slice(&words[(line + v) * per..(line + v + 1) * per]);
            let scale = f32::from_bits(words[(layout.body + line + v).min(layout.words - 1)]);
            let decoded: Vec<f32> = match format {
                PageFormat::F32 => bytemuck::cast_slice(raw).to_vec(),
                PageFormat::F16 => bytemuck::cast_slice::<u8, u16>(raw)
                    .iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect(),
                PageFormat::Int8 => raw.iter().map(|&b| b as i8 as f32 * scale).collect(),
                PageFormat::Fp8 => raw
                    .iter()
                    .map(|&b| cria_ocp::e4m3_to_f32(b) * scale)
                    .collect(),
            };
            if format == PageFormat::F32 {
                exact.extend(decoded);
                continue;
            }
            let expected = &exact[v * s.head_dim..(v + 1) * s.head_dim];
            for (&actual, &x) in decoded.iter().zip(expected) {
                let half_step = match format {
                    PageFormat::F16 => (x.abs() * 2f32.powi(-11)).max(2f32.powi(-25)),
                    PageFormat::Int8 => scale * 0.5,
                    _ => (x.abs() / 16.0).max(scale * 2f32.powi(-10)),
                };
                assert!(
                    (actual - x).abs() <= half_step * 1.0001,
                    "{format:?} stores {x} as {actual}"
                );
            }
        }
    }
    assert!(exact.iter().any(|x| x.abs() > 1.0) && exact.iter().any(|x| x.abs() < 1e-6));
}

/// Plans must know the engine's memory to the byte, or a full card would overflow.
fn plan_matches_allocations(engine: &GpuEngine) {
    use cria_planner::{BatchShape, KvFormat, batch_memory};
    for (kv_format, slots, rows, drafts, draft_layer) in [
        (KvFormat::F32, 1, 1, 0, false),
        (KvFormat::Fp16, 3, 20, 2, true),
        (KvFormat::Int8, 2, 32, 4, false),
        (KvFormat::Fp8, 4, 9, 1, true),
    ] {
        let shape = BatchShape {
            slots,
            rows,
            outputs: slots * (1 + drafts),
            context: CONTEXT,
            kv_tokens: 5 * CONTEXT / 2,
            kv_format,
            drafts,
            draft_layer,
            snapshots: 3,
        };
        let planned = batch_memory(&engine.model, &shape).total();
        let batch = engine.batch(shape.into()).unwrap();
        let actual = batch.device_bytes() as u64;
        let (fixed, _) = engine.fixed_and_pooled_bytes();
        assert!(fixed >= planned, "only {fixed} bytes stay where they are");
        // The planner leaves out a few single-word buffers.
        assert!(
            planned <= actual && actual - planned < 64,
            "{planned} vs {actual}"
        );
    }
}

/// The draft layer sees a sequence the same way however it was processed, and keeps no trace of
/// guesses that turned out wrong.
fn draft_layer_follows_the_sequence(engine: &GpuEngine, prompt: &[u32], expected: &[Vec<f32>]) {
    let config = BatchConfig {
        draft_layer: true,
        ..config(PageFormat::F32)
    };
    let mut batch = open(engine, config);
    let n = prompt.len() - 1;
    let pass = |batch: &mut BatchEngine, slot, source, from: usize, tokens: &[u32]| {
        let segment = DraftSegment {
            slot,
            source,
            pos: from,
            tokens,
            wanted: Wanted::Logits,
        };
        match batch.draft_pass(&[segment]).unwrap().remove(0) {
            Prediction::Logits(logits) => logits,
            other => panic!("{other:?}"),
        }
    };

    // Token by token, with a chain of wrong guesses after every one. With a draft layer, two kernels finish
    // the streams instead of one, and AMD's compiler rounds them differently.
    let (mut single, mut model) = (Vec::new(), Vec::new());
    for t in 0..n {
        let logits = step(&mut batch, &[segment(0, prompt, t, t + 1)]);
        let error = relative_error(&logits[0], &expected[t]);
        assert!(error < 2e-6, "the draft layer changes the model: {error}");
        model.extend(logits);
        single.push(pass(&mut batch, 0, 0, t, &prompt[t + 1..t + 2]));
        for guess in 1..4 {
            let wrong = [(prompt[t + 1] + 7 * guess as u32) % 250];
            pass(&mut batch, 0, 0, t + guess, &wrong);
        }
    }
    assert!(single.iter().flatten().all(|v| v.is_finite()));
    assert_ne!(single[0], single[1]);

    // In chunks, next to another slot, and without guesses.
    let mut from = 0;
    for size in [5, 1, 9, 2, 12, 3, 1, 14, 7, 1, 20] {
        let to = (from + size).min(n);
        if to == from {
            break;
        }
        let logits = step(
            &mut batch,
            &[segment(2, prompt, 0, 3), segment(1, prompt, from, to)],
        );
        assert_eq!(logits[3..], model[from..to], "guesses change the model");
        let logits = pass(&mut batch, 1, 3, from, &prompt[from + 1..to + 1]);
        assert_eq!(logits, single[to - 1], "draft after token {to}");
        batch.clear_slot(2);
        from = to;
    }
    assert_eq!(from, n);

    // The device's choice comes with the probability that the logits give it.
    step(&mut batch, &[segment(3, prompt, 0, 8)]);
    let wanted = DraftSegment {
        slot: 3,
        source: 0,
        pos: 0,
        tokens: &prompt[1..9],
        wanted: Wanted::Best,
    };
    let Prediction::Best(token, chance) = batch.draft_pass(&[wanted]).unwrap().remove(0) else {
        panic!("asked for the best token");
    };
    let logits = &single[7];
    assert_eq!(token as usize, top1_argmax(logits));
    let total: f32 = logits
        .iter()
        .map(|l| (l - logits[token as usize]).exp())
        .sum();
    assert!((chance * total - 1.0).abs() < 1e-4);
    assert!(batch.graph_counts().1 > 100);
}

/// A second engine on another thread must not disturb a recording, whatever it does meanwhile.
fn recording_beside_another_engine(
    bundle: &Arc<OcpBundle>,
    client: &Client,
    expected: &[Vec<f32>],
) {
    /// Ends the other thread, also when an assertion fails.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let done = AtomicBool::new(false);
    let ready = Barrier::new(2);
    let load = || GpuEngine::load_single(bundle.clone(), client.clone()).unwrap();
    let engine = load();
    let prompt = tokens(11, 60);
    std::thread::scope(|threads| {
        threads.spawn(|| {
            let other = load();
            ready.wait();
            let mut size = 1 << 20;
            while !done.load(Ordering::Relaxed) {
                // It launches and waits for results, waits for nothing in particular, and allocates.
                let mut state = Qwen4State::new(&other.model);
                other.forward_token(1, &mut state).unwrap();
                pollster::block_on(client.sync()).unwrap();
                // Growing sizes keep the allocator from using old memory again.
                drop(client.empty(size));
                size = size % (64 << 20) + (1 << 20);
            }
        });
        let _stop = Stop(&done);
        ready.wait();
        for _ in 0..3 {
            let mut batch = open(&engine, config(PageFormat::F32));
            for (from, to) in [
                (0, 1),
                (1, 3),
                (3, 7),
                (7, 15),
                (15, 31),
                (31, 32),
                (32, 33),
            ] {
                let logits = step(&mut batch, &[segment(0, &prompt, from, to)]);
                assert_eq!(logits, expected[from..to]);
            }
            let (recorded, replays) = batch.graph_counts();
            assert!(recorded >= 5 && replays >= 1, "{recorded} recordings");
        }
    });
}

/// Tuning measures once, is found by the next start, and does not change what a step computes.
fn tuned_kernels_keep_the_results(_: &str, client: Client) {
    let tmp = TempDir::new().unwrap();
    let model = common::tiny_qwen4(0);
    let bundle = common::pack(&tmp, &model, "nvfp4");
    let engine = GpuEngine::load_single(bundle, client).unwrap();
    let device = |driver: &str| TuneDevice {
        device: "test".into(),
        backend: "test".into(),
        driver: driver.into(),
        kernels: "test".into(),
    };
    let path = tmp.path().join("tuning.sqlite3");
    let prompt = tokens(5, 40);
    let answers = |batch: &mut BatchEngine| {
        let (mut chunks, mut rows) = (Vec::new(), Vec::new());
        for t in (0..32).step_by(8) {
            chunks.extend(step(batch, &[segment(0, &prompt, t, t + 8)]));
        }
        for t in 0..32 {
            rows.extend(step(batch, &[segment(1, &prompt, t, t + 1)]));
        }
        assert_eq!(chunks, rows, "the batch shape changes a result");
        chunks
    };
    // Fewer rows per step mean fewer variants to compile.
    let config = |format| BatchConfig {
        rows: 8,
        outputs: 8,
        ..config(format)
    };
    let plain = answers(&mut open(&engine, config(PageFormat::F32)));

    let mut cold = open(&engine, config(PageFormat::F32));
    let mut cache = TuneCache::open(&path, device("1")).unwrap();
    let report = cold.tune(Some(&cache), true).unwrap();
    assert_eq!(report.new_winners().len(), report.measured);
    cache.store(report.new_winners()).unwrap();
    eprintln!("{} operations in {:.1} s", report.measured, report.seconds);
    assert!(report.measured > 20 && report.cached == 0);
    // One row count alone may lose a little, because the order of additions is shared by all.
    let mut totals = std::collections::HashMap::new();
    for (op, w) in &report.winners {
        let total = totals.entry((op.name, op.shape, op.dtype)).or_insert(0.0);
        *total += w.microseconds / w.default_microseconds - 1.0;
    }
    assert!(totals.values().all(|&t| t < 1e-6), "{totals:?}");
    let tuned = answers(&mut cold);
    for (a, b) in tuned.iter().zip(&plain) {
        assert!(relative_error(a, b) < 2e-5);
    }

    // The next start measures nothing. A new driver measures everything again.
    drop(cache);
    let mut warm = open(&engine, config(PageFormat::F32));
    let cache = TuneCache::open(&path, device("1")).unwrap();
    let found = warm.tune(Some(&cache), true).unwrap();
    assert_eq!((found.measured, found.cached), (0, report.measured));
    assert_eq!(found.winners.len(), report.winners.len());
    assert!(report.winners.iter().all(|w| found.winners.contains(w)));
    assert_eq!(answers(&mut warm), tuned);
    let cache = TuneCache::open(&path, device("2")).unwrap();
    let again = open(&engine, config(PageFormat::F32))
        .tune(Some(&cache), true)
        .unwrap();
    assert_eq!((again.measured, again.cached), (report.measured, 0));
}

fn run(_: &str, client: Client) {
    for (inject, quant) in [(2, "nvfp4"), (0, "mxfp4")] {
        let tmp = TempDir::new().unwrap();
        let model = common::tiny_qwen4(inject);
        let bundle = common::pack(&tmp, &model, quant);
        let engine = GpuEngine::load_single(bundle.clone(), client.clone()).unwrap();
        plan_matches_allocations(&engine);
        let n = 60;
        let prompts: Vec<_> = (0..SLOTS as u64).map(|s| tokens(s + 11, n)).collect();

        // Single tokens on the engine that is checked against the published model.
        let expected: Vec<Vec<Vec<f32>>> = prompts
            .iter()
            .map(|p| {
                let mut state = Qwen4State::new(&model);
                let step = |&t: &u32| engine.forward_token(t, &mut state).unwrap();
                p.iter().map(step).collect()
            })
            .collect();

        // One row per step.
        let mut batch = open(&engine, config(PageFormat::F32));
        let mut single = Vec::new();
        for (t, expected) in expected[0].iter().enumerate() {
            let logits = step(&mut batch, &[segment(0, &prompts[0], t, t + 1)]);
            let error = relative_error(&logits[0], expected);
            assert!(error < 2e-5, "{quant} token {t}: relative error {error}");
            single.push(logits.into_iter().next().unwrap());
        }

        // Prompt chunks of any size, next to other slots at other positions.
        batch.clear_slot(0);
        let mut at = [0usize; SLOTS];
        let sizes = [
            [7, 1, 0, 9],
            [1, 16, 1, 2],
            [13, 0, 3, 1],
            [1, 1, 20, 5],
            [3, 8, 1, 1],
        ];
        for round in 0.. {
            if at.iter().all(|&a| a == n) {
                break;
            }
            let from = at;
            let mut segments = Vec::new();
            for slot in 0..SLOTS {
                at[slot] = (from[slot] + sizes[round % sizes.len()][slot]).min(n);
                if at[slot] > from[slot] {
                    segments.push(segment(slot, &prompts[slot], from[slot], at[slot]));
                }
            }
            let mut logits = step(&mut batch, &segments).into_iter();
            for slot in 0..SLOTS {
                for t in from[slot]..at[slot] {
                    let actual = logits.next().unwrap();
                    let error = relative_error(&actual, &expected[slot][t]);
                    assert!(
                        error < 2e-5,
                        "slot {slot} token {t}: relative error {error}"
                    );
                    if slot == 0 {
                        assert_eq!(actual, single[t], "token {t} depends on its batch");
                    }
                }
            }
        }

        // A snapshot continues exactly, in another slot that shares the prompt pages.
        batch.clear_slot(0);
        step(&mut batch, &[segment(0, &prompts[0], 0, 32)]);
        batch.save_snapshot(0, 1);
        step(&mut batch, &[segment(0, &prompts[0], 32, 40)]);
        batch.load_snapshot(1, 2);
        let per_slot = CONTEXT / PAGE;
        for i in 0..32 / PAGE {
            batch.map_page(2, i, (config(PageFormat::F32).pages - 1 - i) as u32);
        }
        assert!(per_slot > 2);
        let resumed = step(&mut batch, &[segment(2, &prompts[0], 32, n)]);
        assert_eq!(resumed, single[32..], "snapshot");

        // Wrong drafts leave no trace, and accepted ones do not run twice.
        draft_rounds(
            &mut batch,
            0,
            &prompts[0],
            |_, _| {},
            |t, logits| {
                assert_eq!(logits, single[t], "token {t} after drafts");
            },
        );

        // Recorded steps do the same as launched ones.
        let (recorded, replays) = batch.graph_counts();
        eprintln!("{quant}: {recorded} recordings, {replays} replays");
        assert!(recorded > 0 && replays > recorded);
        let mut plain = open(
            &engine,
            BatchConfig {
                capture: false,
                ..config(PageFormat::F32)
            },
        );
        for (t, expected) in single.iter().enumerate() {
            let logits = step(&mut plain, &[segment(0, &prompts[0], t, t + 1)]);
            assert_eq!(&logits[0], expected, "token {t} depends on capture");
        }
        assert_eq!(plain.graph_counts(), (0, 0));
        recording_beside_another_engine(&bundle, &client, &single);
        draft_layer_follows_the_sequence(&engine, &prompts[0], &single);

        // The device picks the same tokens as the host, also next to a slot that wants logits.
        plain.clear_slot(0);
        let greedy = Segment {
            greedy: true,
            ..segment(0, &prompts[0], 0, 20)
        };
        let picks = plain
            .step(&[greedy, segment(1, &prompts[0], 0, 5)])
            .unwrap();
        for (t, output) in picks[..20].iter().enumerate() {
            assert_eq!(output, &Output::Best(top1_argmax(&single[t]) as u32));
        }
        for (t, output) in picks[20..].iter().enumerate() {
            assert_eq!(output, &Output::Logits(single[t].clone()));
        }

        // Layers with few experts on the device run the others on the CPU. Rounding differs there,
        // but not the choice of experts.
        let tiers = TieredExpertConfig {
            layer_caps: Some(vec![8, 3, 1, 2]),
            ..Default::default()
        };
        let small =
            GpuEngine::load_single_with_config(bundle.clone(), client.clone(), tiers).unwrap();
        let mut spilled = open(&small, config(PageFormat::F32));
        assert_eq!(spilled.resident_experts(), (14, 32));
        for (slot, size) in [(0, 1), (1, 3), (2, 20)] {
            for from in (0..n).step_by(size) {
                let to = (from + size).min(n);
                let logits = step(&mut spilled, &[segment(slot, &prompts[0], from, to)]);
                for (t, actual) in (from..to).zip(&logits) {
                    let error = relative_error(actual, &single[t]);
                    assert!(error < 2e-5, "spilled token {t}: relative error {error}");
                }
            }
        }
        // Drafts beside experts that move between the CPU and the device.
        for (round, slot) in [0, 1, 2, 3, 0, 2].into_iter().enumerate() {
            let prompt = &prompts[(round * 3) % SLOTS];
            let expected = &expected[(round * 3) % SLOTS];
            let before = spilled.swapped_experts();
            let move_some = |batch: &mut BatchEngine, step: usize| {
                for i in 0..6 {
                    batch.fetch_expert((step + i) % 4, (step * 5 + i * 3 + round) % 8);
                }
            };
            draft_rounds(&mut spilled, slot, prompt, move_some, |t, logits| {
                let error = relative_error(logits, &expected[t]);
                assert!(
                    error < 2e-5,
                    "round {round}, token {t}: relative error {error}"
                );
            });
            eprintln!("{} experts moved", spilled.swapped_experts() - before);
        }
        assert!(
            spilled.swapped_experts() > 0,
            "the device never got a popular expert"
        );

        // Compressed caches stay close. A small error can still flip an expert or a group and change
        // one token a lot, so the typical token counts.
        for (format, limit) in [
            (PageFormat::F16, 1e-3),
            (PageFormat::Int8, 2e-2),
            (PageFormat::Fp8, 8e-2),
        ] {
            let mut batch = open(&engine, config(format));
            let mut logits = step(&mut batch, &[segment(1, &prompts[0], 0, 30)]);
            logits.extend(step(&mut batch, &[segment(1, &prompts[0], 30, n)]));
            let pairs = logits.iter().zip(&single);
            let mut errors: Vec<_> = pairs.map(|(a, e)| relative_error(a, e)).collect();
            errors.sort_by(f32::total_cmp);
            let typical = errors[n / 2];
            eprintln!("{quant} {format:?} cache: typical relative error {typical:.1e}");
            assert!(typical < limit && typical > 0.0);
        }
    }
    pages_round_to_nearest(&client);
    fp8_codes_are_read_right(&client);
}

gpu::gpu_tests! {
    batch_matches_single_tokens: crate::run;
    tuned_kernels_keep_the_results: crate::tuned_kernels_keep_the_results;
}
