//! A small DeepSeek V4.1 checkpoint in the published layout, with synthetic weights and a tokenizer.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use safetensors::tensor::Dtype;
use serde_json::{Value, json};
use std::path::Path;

/// Tokens per group of every layer. Zero stands for attention to the last tokens alone.
pub const RATIOS: [usize; 5] = [0, 2, 2, 1, 1];
/// Layers that make groups, and those that pick some
const SOURCES: [usize; 2] = [1, 3];
const INDEXES: [usize; 3] = [1, 3, 4];
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
const STREAMS: usize = 4;
const HEADS: usize = 4;
const DIM: usize = 64;
const QUERY: usize = 32;
const OUT: usize = 32;
const GROUPS: usize = 2;
const SCORERS: usize = 8;
const KEY: usize = 32;
const EXPERTS: usize = 8;
const INNER: usize = 64;
/// Layers with a lookup, and the rows for its hashes: the first primes from 40 on
const LOOKUPS: [(usize, [usize; 4]); 2] = [(1, [41, 43, 47, 53]), (4, [59, 61, 67, 71])];
const EMBEDDING: usize = 32;

pub fn config() -> Value {
    let rows = LOOKUPS.map(|(_, rows)| rows.iter().sum::<usize>());
    let mut text = json!({
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INNER,
        "num_hidden_layers": RATIOS.len(),
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": DIM,
        "qk_rope_head_dim": 16,
        "q_lora_rank": QUERY,
        "o_lora_rank": OUT,
        "o_groups": GROUPS,
        "hidden_act": "silu",
        "swiglu_limit": 0.75,
        "rms_norm_eps": 1e-20,
        "attention_bias": false,
        "tie_word_embeddings": false,
        "max_position_embeddings": 4096,
        "rope_theta": 10000,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4,
            "beta_fast": 4,
            "beta_slow": 1,
            "original_max_position_embeddings": 64
        },
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.5,
        "sliding_window": 6
    });
    let more = json!({
        "compress_ratios": RATIOS,
        "compress_rope_theta": 100,
        "kv_source_layer_ids": SOURCES,
        "index_source_layer_ids": INDEXES,
        "index_n_heads": SCORERS,
        "index_head_dim": KEY,
        "index_topk": 4,
        "candidate_source_layer_id": 3,
        "candidate_topk_blocks": 3,
        "candidate_block_size": 2,
        "hc_mult": STREAMS,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": LOOKUPS.map(|(layer, _)| layer),
        "engram_num_embeddings": rows,
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 40,
        "engram_n_heads": 2,
        "engram_head_dim": EMBEDDING,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": VOCAB / 4
    });
    let all = text.as_object_mut().unwrap();
    all.extend(more.as_object().unwrap().clone());
    json!({"model_type": "deepseek_v41", "text_config": text})
}

/// Every word has four spellings, which count as the same in the lookups.
fn tokenizer() -> Value {
    let word = |i: usize| match (i / 4, i % 4) {
        (n, 0) => format!("w{n}"),
        (n, 1) => format!(" W{n}"),
        (n, 2) => format!("W{n} "),
        (n, _) => format!("ẃ{n}"),
    };
    let vocab: serde_json::Map<String, Value> = (0..VOCAB).map(|i| (word(i), i.into())).collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}
    })
}

fn fp8(c: &mut Checkpoint, name: &str, shape: [usize; 2], lines: usize) {
    c.fp8(name, "scale", Dtype::F8_E8M0, shape, lines);
}

fn norm(c: &mut Checkpoint, name: String, n: usize) {
    c.bf16(name + ".weight", &[n], 1.0, 0.1);
}

fn attention(c: &mut Checkpoint, attn: &str, layer: usize) {
    c.f32(format!("{attn}.attn_sink"), &[HEADS], 0.0, 2.0);
    let heads = HEADS * DIM;
    for (part, shape) in [
        ("wq_a", [QUERY, HIDDEN]),
        ("wq_b", [heads, QUERY]),
        ("wkv", [DIM, HIDDEN]),
        ("wo_a", [GROUPS * OUT, heads / GROUPS]),
        ("wo_b", [HIDDEN, GROUPS * OUT]),
    ] {
        fp8(c, &format!("{attn}.{part}"), shape, 32);
    }
    norm(c, format!("{attn}.q_norm"), QUERY);
    norm(c, format!("{attn}.kv_norm"), DIM);
    if SOURCES.contains(&layer) {
        let name = |part: &str| format!("{attn}.{part}.weight");
        c.bf16(name("compressor.wkv"), &[DIM, HIDDEN], 0.0, 0.2);
        if RATIOS[layer] > 1 {
            c.bf16(name("compressor.wgate"), &[DIM, HIDDEN], 0.0, 0.3);
        }
        c.bf16(name("indexer.wk"), &[KEY, DIM], 0.0, 0.2);
        norm(c, format!("{attn}.compressor.norm"), DIM);
        norm(c, format!("{attn}.indexer.k_norm"), KEY);
    }
    if INDEXES.contains(&layer) {
        let indexer = format!("{attn}.indexer");
        fp8(c, &format!("{indexer}.wq_b"), [SCORERS * KEY, QUERY], 32);
        let weights = format!("{indexer}.weights_proj.weight");
        c.bf16(weights, &[SCORERS, HIDDEN], 0.0, 0.2);
    }
}

/// Write `config.json`, `tokenizer.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    write_nudged(dir, None);
}

/// The same, but every plain weight changes by up to a given share of itself, for noise with a given seed.
/// That stands for the round-off of another device.
pub fn write_nudged(dir: &Path, nudge: Option<(u64, f32)>) {
    // With these weights, no activation of the tests lies near the edge between two codes, on any processor.
    let mut c = Checkpoint::new(110);
    c.bf16("embed.weight", &[VOCAB, HIDDEN], 0.0, 1.0);
    c.bf16("head.weight", &[VOCAB, HIDDEN], 0.0, 0.2);
    norm(&mut c, "norm".into(), HIDDEN);
    let matrices = [
        ("w1", [INNER, HIDDEN]),
        ("w2", [HIDDEN, INNER]),
        ("w3", [INNER, HIDDEN]),
    ];
    for l in 0..RATIOS.len() {
        let layer = format!("layers.{l}");
        for part in ["attn", "ffn"] {
            norm(&mut c, format!("{layer}.{part}_norm"), HIDDEN);
            let weights = (2 + STREAMS) * STREAMS;
            let name = |kind: &str| format!("{layer}.hc_{part}_{kind}");
            c.f32(name("fn"), &[weights, STREAMS * HIDDEN], 0.0, 0.1);
            c.f32(name("base"), &[weights], 0.0, 1.0);
            c.f32(name("scale"), &[3], 1.0, 0.2);
        }
        if let Some((_, rows)) = LOOKUPS.iter().find(|(layer, _)| *layer == l) {
            let name = |part: &str| format!("{layer}.engram.{part}");
            let table = [rows.iter().sum(), EMBEDDING];
            fp8(&mut c, &name("embed"), table, 1);
            let shape = [(STREAMS + 1) * HIDDEN, rows.len() * EMBEDDING];
            fp8(&mut c, &name("wkv"), shape, 32);
            for kind in ["q_weight", "k_weight"] {
                c.bf16(name(kind), &[STREAMS, HIDDEN], 1.0, 0.1);
            }
        }
        attention(&mut c, &format!("{layer}.attn"), l);
        let name = |part: &str| format!("{layer}.ffn.{part}");
        // The choice of experts needs clear margins, or rounding would decide it.
        c.bf16(name("gate.weight"), &[EXPERTS, HIDDEN], 0.0, 0.6);
        c.f32(name("gate.bias"), &[EXPERTS], 0.0, 0.05);
        c.f32(name("gate.bias_vl"), &[EXPERTS], 0.0, 0.05);
        for (part, shape) in matrices {
            fp8(&mut c, &name(&format!("shared_experts.{part}")), shape, 32);
            for e in 0..EXPERTS {
                let [rows, columns] = shape;
                let expert = name(&format!("experts.{e}.{part}"));
                let codes = (0..rows * columns / 2).map(|_| c.pick(256) as u8).collect();
                let shape = [rows, columns / 2];
                c.add(format!("{expert}.weight"), Dtype::I8, &shape, codes);
                let scales = (0..rows * columns / 32).map(|_| 122 + c.pick(3) as u8);
                let scales = scales.collect();
                let shape = [rows, columns / 32];
                c.add(format!("{expert}.scale"), Dtype::F8_E8M0, &shape, scales);
            }
        }
    }
    // Not needed for text, or not used yet
    for other in [
        "vision.norm.weight",
        "image_start",
        "mtp.0.attn_norm.weight",
    ] {
        c.add(other, Dtype::BF16, &[8], vec![0; 16]);
    }
    if let Some((seed, by)) = nudge {
        c.nudge(seed, by);
    }
    c.write(dir, &config());
    std::fs::write(dir.join("tokenizer.json"), tokenizer().to_string()).unwrap();
}
