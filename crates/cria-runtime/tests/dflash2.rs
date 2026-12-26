//! CPU tests for DFlash-2 speculative decoding (BF16, NVFP4, INT4 `fractional_q4`) and parity
//! against the pinned official `z-lab/dflash` reference implementation.

#[path = "../../../tests/common/blocks.rs"]
mod common;

use common::{checkpoint::Checkpoint, distance, limits, map, segment};
use cria_ocp::OcpBundle;
use cria_runtime::{
    Dice, Executor, HostBlocks, HostDFlash2, Request, Sampling, SlotConfig, SlotManager,
    top1_argmax,
};
use half::bf16;
use safetensors::SafeTensors;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;

const LAYERS: usize = 2;
const HIDDEN: usize = 256;
const INTER: usize = 256;
const VOCAB: usize = 96;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const BLOCK_SIZE: usize = 8;
const MASK_TOKEN_ID: u32 = 95;
const TARGET_LAYER_IDS: &[usize] = &[0, 1];

fn write_tiny_target(dir: &Path) {
    let config = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "intermediate_size": INTER,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 2.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": 12,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "hidden_activation": "silu",
            "attention_bias": false
        }
    });
    let mut c = Checkpoint::new(41);
    let text = "model.language_model";
    c.nvfp4(&format!("{text}.embed_tokens"), [VOCAB, HIDDEN], 0.02, &[1]);
    c.nvfp4("lm_head", [VOCAB, HIDDEN], 0.02, &[1]);
    for l in 0..LAYERS {
        for (name, rows) in [("q", 256), ("k", 128), ("v", 128), ("gate", 256)] {
            c.nvfp4(
                &format!("{text}.layers.{l}.self_attn.{name}_proj"),
                [rows, HIDDEN],
                0.015,
                &[1],
            );
        }
        c.nvfp4(
            &format!("{text}.layers.{l}.self_attn.o_proj"),
            [HIDDEN, 256],
            0.015,
            &[1],
        );
        for (name, shape) in [
            ("gate", [INTER, HIDDEN]),
            ("up", [INTER, HIDDEN]),
            ("down", [HIDDEN, INTER]),
        ] {
            c.nvfp4(
                &format!("{text}.layers.{l}.mlp.{name}_proj"),
                shape,
                0.015,
                &[],
            );
        }
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            c.bf16(
                format!("{text}.layers.{l}.{name}.weight"),
                &[HIDDEN],
                0.0,
                0.1,
            );
        }
    }
    c.bf16(format!("{text}.norm.weight"), &[HIDDEN], 1.0, 0.1);
    std::fs::create_dir_all(dir).unwrap();
    c.write(dir, &config);
}

fn write_tiny_drafter(dir: &Path, fmt: &str, aligned_trajectory: Option<&[u32]>) {
    let top_k = if aligned_trajectory.is_some() {
        VOCAB
    } else {
        8
    };
    let rank = 32usize;
    let conv_k = 2usize;
    let conv_g = 16usize;
    let groups = HIDDEN / conv_g;
    let draft_layers = 2usize;

    let config = json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": draft_layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
        "vocab_size": VOCAB,
        "is_causal": false,
        "sliding_window": 10,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "mask_token_id": MASK_TOKEN_ID,
            "target_layer_ids": TARGET_LAYER_IDS,
            "conv_kernel_size": conv_k,
            "conv_group_size": conv_g,
            "selector_rank": rank,
            "selector_top_k": top_k
        }
    });
    let mut c = Checkpoint::new(match fmt {
        "bf16" => 51,
        "nvfp4" => 52,
        _ => 53,
    });
    let mat = |c: &mut Checkpoint, name: &str, shape: [usize; 2]| match fmt {
        "bf16" => c.bf16(format!("{name}.weight"), &shape, 0.0, 0.08),
        "nvfp4" => c.nvfp4(name, shape, 0.015, &[]),
        "int4" => c.fractional_q4(name, shape, 0.012),
        other => panic!("unknown format {other}"),
    };
    mat(&mut c, "fc", [HIDDEN, TARGET_LAYER_IDS.len() * HIDDEN]);
    c.bf16("hidden_norm.weight", &[HIDDEN], 1.0, 0.1);
    c.bf16("norm.weight", &[HIDDEN], 1.0, 0.1);
    for l in 0..draft_layers {
        let p = format!("layers.{l}");
        c.bf16(format!("{p}.input_layernorm.weight"), &[HIDDEN], 1.0, 0.1);
        c.bf16(
            format!("{p}.post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
            0.1,
        );
        c.bf16(
            format!("{p}.attention_conv.base_kernel"),
            &[2, conv_k, HIDDEN],
            0.5,
            0.1,
        );
        c.bf16(
            format!("{p}.attention_conv.kernel_projection.weight"),
            &[2 * conv_k * groups, HIDDEN],
            0.0,
            0.05,
        );
        c.bf16(
            format!("{p}.mlp_conv.base_kernel"),
            &[2, conv_k, HIDDEN],
            0.5,
            0.1,
        );
        c.bf16(
            format!("{p}.mlp_conv.kernel_projection.weight"),
            &[2 * conv_k * groups, HIDDEN],
            0.0,
            0.05,
        );
        mat(&mut c, &format!("{p}.self_attn.q_proj"), [256, HIDDEN]);
        mat(&mut c, &format!("{p}.self_attn.k_proj"), [128, HIDDEN]);
        mat(&mut c, &format!("{p}.self_attn.v_proj"), [128, HIDDEN]);
        mat(&mut c, &format!("{p}.self_attn.o_proj"), [HIDDEN, 256]);
        c.bf16(
            format!("{p}.self_attn.q_norm.weight"),
            &[HEAD_DIM],
            1.0,
            0.1,
        );
        c.bf16(
            format!("{p}.self_attn.k_norm.weight"),
            &[HEAD_DIM],
            1.0,
            0.1,
        );
        mat(&mut c, &format!("{p}.mlp.gate_proj"), [INTER, HIDDEN]);
        mat(&mut c, &format!("{p}.mlp.up_proj"), [INTER, HIDDEN]);
        mat(&mut c, &format!("{p}.mlp.down_proj"), [HIDDEN, INTER]);
    }
    if let Some(traj) = aligned_trajectory {
        let mut hp = vec![0.0f32; rank * HIDDEN];
        let mut pred = vec![0.0f32; VOCAB * rank];
        let mut succ = vec![0.0f32; VOCAB * rank];
        for (i, w) in traj.windows(2).enumerate() {
            let dim = i % rank;
            for h in 0..HIDDEN {
                hp[dim * HIDDEN + h] = 0.25;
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
            &[rank, HIDDEN],
            to_bf16(&hp),
        );
        c.add(
            "candidate_selector.predecessor_codebook",
            safetensors::Dtype::BF16,
            &[VOCAB, rank],
            to_bf16(&pred),
        );
        c.add(
            "candidate_selector.successor_codebook",
            safetensors::Dtype::BF16,
            &[VOCAB, rank],
            to_bf16(&succ),
        );
    } else {
        c.bf16(
            "candidate_selector.hidden_projection.weight",
            &[rank, HIDDEN],
            0.0,
            0.08,
        );
        c.bf16(
            "candidate_selector.predecessor_codebook",
            &[VOCAB, rank],
            0.0,
            0.2,
        );
        c.bf16(
            "candidate_selector.successor_codebook",
            &[VOCAB, rank],
            0.0,
            0.2,
        );
    }
    std::fs::create_dir_all(dir).unwrap();
    c.write(dir, &config);
}

#[test]
fn dflash2_cpu_lossless_parity_and_acceptance_all_formats() {
    let temp = tempfile::tempdir().unwrap();
    let target_dir = temp.path().join("target");
    write_tiny_target(&target_dir);
    let bundle = Arc::new(OcpBundle::open(&target_dir).unwrap());

    let prompt_a: Vec<u32> = (0..18)
        .map(|i| ((i * 7 + 5) % (VOCAB - 2)) as u32)
        .collect();
    let prompt_b: Vec<u32> = [&prompt_a[..16], &[11, 22]].concat();

    // Baseline undrafted greedy & sampled answers from HostBlocks.
    let run_plain = |prompts: &[Vec<u32>], sampling: Sampling| -> Vec<Vec<u32>> {
        let mut lim = limits(2, 64);
        lim.drafts = 0;
        let engine = HostBlocks::new(bundle.clone(), lim).unwrap();
        let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default());
        for p in prompts {
            slots
                .submit(Request {
                    prompt: p.clone(),
                    max_new_tokens: 16,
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
        seed: 1234,
    };
    let plain_greedy = run_plain(&[prompt_a.clone(), prompt_b.clone()], greedy);
    let plain_sampled = run_plain(std::slice::from_ref(&prompt_a), sampled);

    // Test BF16, NVFP4, INT4, and aligned multi-token acceptance BF16 drafters.
    for (label, fmt, aligned) in [
        ("bf16", "bf16", None),
        ("nvfp4", "nvfp4", None),
        ("int4", "int4", None),
        ("aligned", "bf16", Some(plain_greedy[0].as_slice())),
    ] {
        let draft_dir = temp.path().join(format!("draft_{label}"));
        write_tiny_drafter(&draft_dir, fmt, aligned);

        let mut lim = limits(2, 64);
        lim.drafts = BLOCK_SIZE - 1;
        lim.outputs = 2 * BLOCK_SIZE;
        let mut engine = HostBlocks::new(bundle.clone(), lim).unwrap();
        let drafter = HostDFlash2::open(&draft_dir, 2, 64).unwrap();
        engine.watch(&drafter.config().target_layer_ids).unwrap();
        let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default())
            .with_drafter(Box::new(drafter));
        assert_eq!(slots.drafter(), Some("dflash2"));

        // Two requests sharing a 16-token prefix (tests Radix prefix reuse + multi-slot).
        for p in [&prompt_a, &prompt_b] {
            slots
                .submit(Request {
                    prompt: p.clone(),
                    max_new_tokens: 16,
                    sampling: greedy,
                    ..Request::default()
                })
                .unwrap();
        }
        let out_greedy: Vec<Vec<u32>> = slots
            .run_to_completion()
            .unwrap()
            .into_iter()
            .map(|o| o.generated_tokens)
            .collect();
        assert_eq!(out_greedy, plain_greedy, "{label}: greedy mismatch");
        let metrics = slots.metrics();
        assert!(metrics.drafted_tokens > 0, "{label}: no tokens drafted");
        if aligned.is_some() {
            assert!(
                metrics.accepted_tokens >= 8,
                "{label}: expected multi-token acceptance, got {} accepted of {} drafted",
                metrics.accepted_tokens,
                metrics.drafted_tokens
            );
        }

        // Sampled generation with the same seed must match undrafted target bit-for-bit.
        slots
            .submit(Request {
                prompt: prompt_a.clone(),
                max_new_tokens: 16,
                sampling: sampled,
                ..Request::default()
            })
            .unwrap();
        let out_sampled: Vec<Vec<u32>> = slots
            .run_to_completion()
            .unwrap()
            .into_iter()
            .map(|o| o.generated_tokens)
            .collect();
        assert_eq!(out_sampled, plain_sampled, "{label}: sampled mismatch");
    }
}

fn read_st_i32(st: &SafeTensors<'_>, name: &str) -> Vec<u32> {
    let data = st.tensor(name).unwrap().data();
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b) as u32)
        .collect()
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let data = st.tensor(name).unwrap().data();
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Official `z-lab/dflash` parity + acceptance-length verification (run in CI `reference` job).
#[test]
#[ignore = "needs the folder that tools/tiny_reference.py writes, in CRIA_TINY"]
fn official_zlab_dflash2_agrees() {
    let root = std::env::var("CRIA_TINY").unwrap();
    let base = Path::new(&root).join("dflash2");

    // 1. Verify INT4 fractional_q4 Muse Glimmer target against official Transformers logits.
    {
        let int4_dir = base.join("target_int4");
        let ref_bytes = std::fs::read(int4_dir.join("reference.st")).unwrap();
        let st = SafeTensors::deserialize(&ref_bytes).unwrap();
        let prompt = read_st_i32(&st, "tokens");
        let ref_flat = read_st_f32(&st, "logits");
        let vocab = st.tensor("logits").unwrap().shape()[1];
        let ref_logits: Vec<Vec<f32>> = ref_flat.chunks(vocab).map(<[f32]>::to_vec).collect();

        let bundle = Arc::new(OcpBundle::open(&int4_dir).unwrap());
        let mut engine = HostBlocks::new(bundle, limits(1, 64)).unwrap();
        let own = common::logits(&mut engine, 0, &prompt, 16);
        let worst = distance(&own, &ref_logits);
        let same = own
            .iter()
            .zip(&ref_logits)
            .filter(|(a, b)| top1_argmax(a) == top1_argmax(b))
            .count();
        println!(
            "target_int4: {same}/{} top-1 match, max rel diff {worst:.1e}",
            own.len()
        );
        assert_eq!(same, own.len());
        assert!(worst < 2e-5, "target_int4 rel diff too high: {worst}");
    }

    // 2. Verify all 4 DFlash-2 drafters (BF16, NVFP4, INT4, aligned) against pinned z-lab/dflash.
    let target_bundle = Arc::new(OcpBundle::open(base.join("target_nvfp4")).unwrap());
    for name in [
        "drafter_bf16",
        "drafter_nvfp4",
        "drafter_int4",
        "drafter_aligned",
    ] {
        let dir = base.join(name);
        let ref_bytes = std::fs::read(dir.join("reference.st")).unwrap();
        let st = SafeTensors::deserialize(&ref_bytes).unwrap();

        let prompt = read_st_i32(&st, "prompt");
        let anchor_id = read_st_i32(&st, "anchor_id")[0];
        let ref_hidden = read_st_f32(&st, "draft_hidden");
        let ref_logits = read_st_f32(&st, "draft_logits");
        let ref_proposed = read_st_i32(&st, "proposed_tokens");
        let ref_output = read_st_i32(&st, "output_ids");
        let ref_acc_lens = read_st_i32(&st, "acceptance_lengths");

        let mut drafter = HostDFlash2::open(&dir, 1, 64).unwrap();
        let cfg = drafter.config().clone();
        let mut target = HostBlocks::new(target_bundle.clone(), limits(1, 64)).unwrap();
        target.watch(&cfg.target_layer_ids).unwrap();
        map(&mut target, 0);
        let prefill_out = target
            .step(&[segment(0, &prompt, 0, prompt.len())])
            .unwrap();
        let own_anchor = top1_argmax(&common::values(prefill_out.last().unwrap().clone())) as u32;
        assert_eq!(own_anchor, anchor_id, "{name}: anchor token mismatch");

        // Gather watched hidden states in [prompt_len, n_watched * H] layout.
        let watched = target.watched().unwrap();
        let active = prompt.len();
        let n_w = cfg.target_layer_ids.len();
        let mut concat = Vec::with_capacity(active * n_w * cfg.hidden_size);
        for r in 0..active {
            for l in 0..n_w {
                concat.extend_from_slice(&watched[l * active + r]);
            }
        }
        let mut noise = Vec::with_capacity(cfg.block_size * cfg.hidden_size);
        noise.extend_from_slice(&target.raw_embedding(anchor_id).unwrap());
        let mask_emb = target.raw_embedding(cfg.mask_token_id).unwrap();
        for _ in 1..cfg.block_size {
            noise.extend_from_slice(&mask_emb);
        }

        let own_hidden = drafter.forward_block(0, prompt.len(), &concat, &noise);
        let h_rows: Vec<Vec<f32>> = own_hidden
            .chunks(cfg.hidden_size)
            .map(<[f32]>::to_vec)
            .collect();
        let ref_h_rows: Vec<Vec<f32>> = ref_hidden
            .chunks(cfg.hidden_size)
            .map(<[f32]>::to_vec)
            .collect();
        let h_diff = distance(&h_rows, &ref_h_rows);
        assert!(h_diff < 2e-5, "{name}: draft_hidden rel diff {h_diff:.2e}");

        let own_logits = target.project_lm_head_host(&own_hidden).unwrap();
        let l_rows: Vec<Vec<f32>> = own_logits
            .chunks(cfg.vocab_size)
            .map(<[f32]>::to_vec)
            .collect();
        let ref_l_rows: Vec<Vec<f32>> = ref_logits
            .chunks(cfg.vocab_size)
            .map(<[f32]>::to_vec)
            .collect();
        let l_diff = distance(&l_rows, &ref_l_rows);
        assert!(l_diff < 2e-5, "{name}: draft_logits rel diff {l_diff:.2e}");

        let mut dice = Dice::new(0);
        let proposed = drafter.propose_from_hidden(
            &own_hidden,
            &own_logits,
            anchor_id,
            Sampling::default(),
            &mut dice,
        );
        assert_eq!(
            proposed.tokens, ref_proposed,
            "{name}: proposed tokens differ from official z-lab/dflash"
        );

        // Full end-to-end speculative generation via SlotManager: verify exact output_ids AND
        // exact acceptance-length equivalence with official dflash_generate!
        let max_new = ref_output.len() - prompt.len();
        let mut lim = limits(1, 64);
        lim.drafts = cfg.max_drafts();
        lim.outputs = cfg.block_size;
        let mut engine = HostBlocks::new(target_bundle.clone(), lim).unwrap();
        let drafter_e2e = HostDFlash2::open(&dir, 1, 64).unwrap();
        engine.watch(&cfg.target_layer_ids).unwrap();
        let mut slots = SlotManager::new(Box::new(engine), SlotConfig::default())
            .with_drafter(Box::new(drafter_e2e));
        slots
            .submit(Request {
                prompt: prompt.clone(),
                max_new_tokens: max_new,
                sampling: Sampling::default(),
                ..Request::default()
            })
            .unwrap();
        let out = slots.run_to_completion().unwrap().pop().unwrap();
        let full_seq: Vec<u32> = [&prompt[..], &out.generated_tokens[..]].concat();
        assert_eq!(
            full_seq, ref_output,
            "{name}: generated output_ids differ from official dflash_generate"
        );
        let metrics = slots.metrics();
        // First step is prefill (produces token 0); remaining (max_new - 1) tokens are produced
        // in decode steps whose count matches official acceptance_lengths.len()!
        let decode_steps = metrics.steps - 1;
        let mean_acc = (max_new - 1) as f64 / decode_steps.max(1) as f64;
        let ref_mean = ref_acc_lens.iter().sum::<u32>() as f64 / ref_acc_lens.len().max(1) as f64;
        println!(
            "{name}: hidden_diff={h_diff:.1e}, logits_diff={l_diff:.1e}, steps={decode_steps} (ref={}), mean_acc={mean_acc:.2} (ref={ref_mean:.2})",
            ref_acc_lens.len()
        );
        assert_eq!(
            decode_steps,
            ref_acc_lens.len(),
            "{name}: decode step count differs from official z-lab/dflash"
        );
        if name == "drafter_aligned" {
            assert!(
                mean_acc >= 2.0,
                "{name}: expected multi-token acceptance >= 2.0, got {mean_acc:.2}"
            );
        }
    }
}
