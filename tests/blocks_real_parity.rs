//! The block engine with published weights, against the official code.
//!
//! `CRIA_MODEL` is a download of the model, or a bundle. `CRIA_MODEL_REF` is a folder that
//! tools/real_reference.py wrote for it.

#![cfg(feature = "gpu")]

#[path = "common/blocks.rs"]
mod common;
#[path = "common/gpu.rs"]
mod gpu;

use common::{limits, map, reference, segment, values};
use cria_kernels::batch::attention::PageFormat;
use cria_runtime::{BatchConfig, BlockEngine, Executor, Outputs, kl_divergence, top1_argmax};
use cubecl::prelude::Client;
use std::path::PathBuf;

/// Tokens per step.
const CHUNK: usize = 16;

fn published_weights_agree(device: &str, client: Client) {
    let folder = |name: &str| PathBuf::from(std::env::var(name).expect(name));
    let (published, official) = (folder("CRIA_MODEL"), reference(&folder("CRIA_MODEL_REF")));
    let temp = tempfile::tempdir().unwrap();
    let tokens = official.tokens;
    for run in official.runs {
        let bundle = run.open(&published, temp.path(), None);
        let name = format!(
            "{}{} on {device}",
            bundle.manifest.model_recipe.meta.id,
            run.setting()
        );
        let l = limits(1, tokens.len());
        let config = BatchConfig {
            slots: 1,
            rows: l.rows,
            outputs: l.outputs,
            context: tokens.len(),
            pages: l.pages,
            format: PageFormat::F32,
            drafts: l.drafts,
            draft_layer: false,
            snapshots: l.snapshots,
            capture: true,
        };
        let mut engine = BlockEngine::new(bundle, client.clone(), config).unwrap();
        map(&mut engine, 0);
        // A long text only has logits for its end.
        let first = tokens.len() - run.logits.len();
        let (mut same, mut worst, mut kl) = (0, 0.0f32, Vec::new());
        for pos in (0..tokens.len()).step_by(CHUNK) {
            let n = CHUNK.min(tokens.len() - pos);
            let mut step = segment(0, &tokens, pos, n);
            if pos + n <= first {
                step.outputs = Outputs::None;
            }
            let rows = engine.step(&[step]).unwrap().into_iter().map(values);
            for (row, own) in (pos..).zip(rows).filter(|(row, _)| *row >= first) {
                let expected = &run.logits[row - first];
                let largest = expected.iter().fold(1.0f32, |high, v| high.max(v.abs()));
                let pairs = own.iter().zip(expected);
                let distance = pairs.fold(0.0f32, |high, (a, b)| high.max((a - b).abs()));
                let (best, picked) = (top1_argmax(expected), top1_argmax(&own));
                // The official code may see two tokens as equally likely.
                same += usize::from(expected[picked] >= expected[best] - 2.0 * distance);
                worst = worst.max(distance / largest);
                kl.push(kl_divergence(expected, &own));
            }
        }
        let mean = kl.iter().sum::<f32>() / kl.len() as f32;
        println!(
            "{name}: {same} of {} top tokens, largest relative difference {worst:.1e}, mean KL {mean:.1e}, largest KL {:.1e}",
            kl.len(),
            kl.iter().copied().fold(0.0, f32::max)
        );
        assert!(same == run.logits.len() && kl.len() == same && mean < 1e-5);
        drop(engine);
        client.memory_cleanup().unwrap();
    }
}

gpu::gpu_tests! {
    #[ignore = "needs published weights in CRIA_MODEL, and logits of the official code in CRIA_MODEL_REF"]
    published_weights_agree: crate::published_weights_agree;
}
