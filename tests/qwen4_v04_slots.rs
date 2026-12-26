//! Requests that share the device get the same tokens as requests that run alone.

#![cfg(feature = "gpu")]

mod common;
#[path = "common/gpu.rs"]
mod gpu;

use cria_kernels::batch::attention::PageFormat;
use cria_runtime::{
    BatchConfig, Draft, DraftSlot, Executor, ExternalModelDrafter, FinishReason, GpuEngine,
    KvCacheFormat, Limits, MtpDrafter, NgramLookupDrafter, Price, Qwen4State, Request,
    RuntimeError, Sampling, SequentialExecutor, SlotConfig, SlotManager, SlotStatus,
    SpeculativeDrafter, top1_argmax,
};
use cubecl::client::Client;
use std::sync::Arc;
use tempfile::TempDir;

const ANSWER: usize = 32;

/// Knows the right answers, but makes a mistake every few tokens.
struct Forgetful {
    texts: Vec<Vec<u32>>,
    made: usize,
}

const FREE: Price = Price {
    row: 0.0,
    second: 0.0,
};

/// Lets every guess be checked. Models with random weights are never sure of one.
struct Eager<D>(D);

impl<D: SpeculativeDrafter> SpeculativeDrafter for Eager<D> {
    fn name(&self) -> &'static str {
        "eager"
    }

    fn draft(
        &mut self,
        executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        _price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        self.0.draft(executor, slots, FREE)
    }

    fn reset(&mut self, slot: usize) {
        self.0.reset(slot);
    }
}

impl SpeculativeDrafter for Forgetful {
    fn name(&self) -> &'static str {
        "test"
    }

    fn draft(
        &mut self,
        _executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        _price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let mut guess = |s: &DraftSlot<'_>| {
            let mut draft = Draft::default();
            let known = s.tokens.len();
            let text = self.texts.iter().find(|t| t.starts_with(s.tokens));
            for &token in text.iter().flat_map(|t| &t[known..]).take(s.limit) {
                self.made += 1;
                let wrong = self.made.is_multiple_of(5);
                draft.push((token + u32::from(wrong)) % 256, 0.9, s, FREE);
            }
            draft
        };
        Ok(slots.iter().map(&mut guess).collect())
    }
}

fn batched(engine: &GpuEngine, pages: usize, drafts: usize) -> Box<dyn Executor> {
    with_layer(engine, pages, drafts, false)
}

fn with_layer(
    engine: &GpuEngine,
    pages: usize,
    drafts: usize,
    draft_layer: bool,
) -> Box<dyn Executor> {
    let config = BatchConfig {
        slots: 3,
        rows: 20,
        outputs: 16,
        context: 128,
        pages,
        format: PageFormat::F32,
        drafts,
        draft_layer,
        snapshots: 3,
        capture: true,
    };
    Box::new(engine.batch(config).unwrap())
}

fn sequential(engine: &Arc<GpuEngine>, drafts: usize) -> Box<dyn Executor> {
    let limits = Limits {
        slots: 3,
        rows: 20,
        outputs: 16,
        context: 128,
        pages: 24,
        drafts,
        snapshots: 3,
        vocab: 0,
        recurrent: false,
    };
    let engine = Arc::clone(engine);
    Box::new(SequentialExecutor::new(
        engine,
        KvCacheFormat::F32Exact,
        limits,
    ))
}

fn run(_: &str, client: Client) {
    let (tmp, other) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let model = common::tiny_qwen4(0);
    let bundle = common::pack(&tmp, &model, "nvfp4");
    let engine = Arc::new(GpuEngine::load_single(bundle, client.clone()).unwrap());
    // The same weights, rounded differently, mostly guess right.
    let bundle = common::pack(&other, &model, "mxfp4");
    let small = Arc::new(GpuEngine::load_single(bundle, client).unwrap());

    // The first three prompts share 40 tokens, which is two and a half pages.
    let text: Vec<u32> = common::values(3, 200, 120.0)
        .iter()
        .map(|v| (v + 121.0) as u32)
        .collect();
    let prompts: Vec<Vec<u32>> = vec![
        text[..70].to_vec(),
        [&text[..40], &text[100..121]].concat(),
        text[..41].to_vec(),
        text[120..180].to_vec(),
        text[60..63].to_vec(),
    ];
    let alone: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| {
            let mut state = Qwen4State::new(&model);
            let mut tokens = prompt.clone();
            let mut logits = Vec::new();
            for i in 0.. {
                if i == tokens.len() {
                    tokens.push(top1_argmax(&logits) as u32);
                }
                if tokens.len() == prompt.len() + ANSWER {
                    break;
                }
                logits = engine.forward_token(tokens[i], &mut state).unwrap();
            }
            tokens.split_off(prompt.len())
        })
        .collect();

    let texts = prompts.iter().zip(&alone);
    let texts: Vec<_> = texts.map(|(p, a)| [&p[..], a].concat()).collect();
    let forgetful = || -> Box<dyn SpeculativeDrafter> {
        Box::new(Forgetful {
            texts: texts.clone(),
            made: 0,
        })
    };
    let ngram = || -> Box<dyn SpeculativeDrafter> { Box::new(NgramLookupDrafter::default()) };
    for (name, executor, drafter) in [
        ("batched", batched(&engine, 24, 0), None),
        // Two prompts fit, but not both of their answers, so one request has to start over.
        ("batched, few pages", batched(&engine, 9, 0), None),
        (
            "batched, drafts",
            batched(&engine, 24, 4),
            Some(forgetful()),
        ),
        (
            "batched, drafts, few pages",
            batched(&engine, 9, 1),
            Some(forgetful()),
        ),
        ("batched, n-grams", batched(&engine, 24, 4), Some(ngram())),
        (
            "batched, draft layer",
            with_layer(&engine, 24, 3, true),
            Some(Box::new(Eager(MtpDrafter::default()))),
        ),
        (
            "batched, draft layer, few pages",
            with_layer(&engine, 9, 2, true),
            Some(Box::new(Eager(MtpDrafter::default()))),
        ),
        (
            "batched, draft model",
            batched(&engine, 24, 4),
            Some(Box::new(Eager(
                ExternalModelDrafter::new(sequential(&small, 0)).unwrap(),
            ))),
        ),
        ("sequential", sequential(&engine, 0), None),
        (
            "sequential, drafts",
            sequential(&engine, 2),
            Some(forgetful()),
        ),
    ] {
        let drafts = drafter.is_some();
        let mut slots = SlotManager::new(executor, SlotConfig::default());
        if let Some(drafter) = drafter {
            slots = slots.with_drafter(drafter);
        }
        for prompt in &prompts {
            slots.submit_prompt(prompt.clone(), ANSWER, vec![]).unwrap();
        }
        let extra = slots
            .submit_prompt(text[..90].to_vec(), 30, vec![])
            .unwrap();
        for _ in 0..12 {
            slots.step_all().unwrap();
        }
        slots.cancel_slot(extra);
        let outs = slots.run_to_completion().unwrap();
        assert_eq!(outs.len(), prompts.len() + 1);
        for (out, expected) in outs.iter().zip(&alone) {
            assert_eq!(&out.generated_tokens, expected, "{name}: {}", out.slot_id);
            assert_eq!(out.reason, FinishReason::Length);
        }
        assert_eq!(outs[extra].status, SlotStatus::Cancelled);
        let m = slots.metrics();
        eprintln!(
            "{name}: {} steps, {} tokens reused, {} preempted, {} of {} guesses right",
            m.steps, m.prefix_tokens_reused, m.preempted, m.accepted_tokens, m.drafted_tokens
        );
        if name.contains("draft layer") {
            assert!(m.drafted_tokens > 100);
        }
        if name.contains("drafts") || name.contains("draft model") {
            assert!(m.accepted_tokens > 20 && m.accepted_tokens < m.drafted_tokens);
        }
        assert!(drafts || m.drafted_tokens == 0);
        assert!(m.prefix_tokens_reused >= 32);
        assert_eq!(m.preempted > 0, name.contains("few pages"));
        assert_eq!(m.pages_allocated, m.pages_cached);
        slots.drain_and_clear();
        assert_eq!(slots.metrics().pages_allocated, 0);
    }

    // Random draws depend on the seed only, not on the company.
    let request = |seed| Request {
        prompt: prompts[3].clone(),
        max_new_tokens: ANSWER,
        stop: vec![],
        sampling: Sampling {
            temperature: 1.5,
            top_k: 20,
            top_p: 0.95,
            seed,
        },
        ..Default::default()
    };
    let mut slots = SlotManager::new(batched(&engine, 24, 0), SlotConfig::default());
    slots.submit(request(5)).unwrap();
    let alone = slots.run_to_completion().unwrap().remove(0);
    for prompt in &prompts[..2] {
        slots.submit_prompt(prompt.clone(), ANSWER, vec![]).unwrap();
    }
    let same = slots.submit(request(5)).unwrap();
    let other = slots.submit(request(6)).unwrap();
    let outs = slots.run_to_completion().unwrap();
    let answer = |id| {
        &outs
            .iter()
            .find(|o| o.slot_id == id)
            .unwrap()
            .generated_tokens
    };
    assert_eq!(answer(same), &alone.generated_tokens);
    assert_ne!(answer(other), &alone.generated_tokens);

    // Nor do they depend on guesses.
    let known = [&prompts[3][..], &alone.generated_tokens].concat();
    let drafter = Box::new(Forgetful {
        texts: vec![known],
        made: 0,
    });
    let slots = SlotManager::new(batched(&engine, 24, 4), SlotConfig::default());
    let mut slots = slots.with_drafter(drafter);
    slots.submit(request(5)).unwrap();
    let drafted = slots.run_to_completion().unwrap().remove(0);
    assert_eq!(drafted.generated_tokens, alone.generated_tokens);
    assert!(slots.metrics().steps < ANSWER);
}

gpu::gpu_tests! {
    sharing_the_device_changes_no_token: crate::run;
}
