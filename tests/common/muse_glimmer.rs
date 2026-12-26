//! A small Muse Glimmer checkpoint in the published layout, with synthetic codes.

#![allow(dead_code)]

use super::checkpoint::Checkpoint;
use serde_json::{Value, json};
use std::path::Path;

pub const LAYERS: usize = 4;
pub const HIDDEN: usize = 64;
pub const VOCAB: usize = 96;
pub const WINDOW: usize = 6;

/// Three layers with a window and positions, then one without either.
pub fn config() -> Value {
    json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "intermediate_size": 96,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 4.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": WINDOW,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
            ],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "hidden_activation": "silu",
            "attention_bias": false
        }
    })
}

/// Write `config.json` and `model.safetensors` into `dir`.
pub fn write(dir: &Path) {
    let mut c = Checkpoint::new(1);
    let text = "model.language_model";
    c.nvfp4(&format!("{text}.embed_tokens"), [VOCAB, HIDDEN], 0.02, &[1]);
    c.nvfp4("lm_head", [VOCAB, HIDDEN], 0.025, &[1]);
    for l in 0..LAYERS {
        // Projections that are served as one share their factor.
        for (name, rows) in [("q", 128), ("k", 64), ("v", 64), ("gate", 128)] {
            let name = format!("{text}.layers.{l}.self_attn.{name}_proj");
            c.nvfp4(&name, [rows, HIDDEN], 0.02 + 0.001 * l as f32, &[1]);
        }
        let name = format!("{text}.layers.{l}.self_attn.o_proj");
        c.nvfp4(&name, [HIDDEN, 128], 0.024, &[1]);
        for (name, shape) in [
            ("gate", [96, HIDDEN]),
            ("up", [96, HIDDEN]),
            ("down", [HIDDEN, 96]),
        ] {
            let name = format!("{text}.layers.{l}.mlp.{name}_proj");
            c.nvfp4(&name, shape, 0.022, &[]);
            c.f32(format!("{name}.input_scale"), &[], 0.0, 0.01);
        }
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            // Distances from one
            let name = format!("{text}.layers.{l}.{name}.weight");
            c.bf16(name, &[HIDDEN], 0.0, 0.1);
        }
    }
    c.bf16(format!("{text}.norm.weight"), &[HIDDEN], 1.0, 0.1);
    c.bf16(
        "model.vision_tower.layers.0.norm1.weight",
        &[HIDDEN],
        1.0,
        0.1,
    );
    c.write(dir, &config());
}

/// Write a tiny `fractional_q4` (gs=256) Muse Glimmer checkpoint into `dir`.
pub fn write_int4(dir: &Path) {
    let (layers, hidden, inter, vocab) = (2, 256, 256, 96);
    let config = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "intermediate_size": inter,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 4.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "hidden_activation": "silu",
            "attention_bias": false
        }
    });
    let mut c = Checkpoint::new(2);
    let text = "model.language_model";
    c.fractional_q4(&format!("{text}.embed_tokens"), [vocab, hidden], 0.015);
    c.fractional_q4("lm_head", [vocab, hidden], 0.012);
    for l in 0..layers {
        for (name, rows) in [("q", 256), ("k", 128), ("v", 128), ("gate", 256)] {
            let name = format!("{text}.layers.{l}.self_attn.{name}_proj");
            c.fractional_q4(&name, [rows, hidden], 0.012);
        }
        let name = format!("{text}.layers.{l}.self_attn.o_proj");
        c.fractional_q4(&name, [hidden, 256], 0.012);
        for (name, shape) in [
            ("gate", [inter, hidden]),
            ("up", [inter, hidden]),
            ("down", [hidden, inter]),
        ] {
            let name = format!("{text}.layers.{l}.mlp.{name}_proj");
            c.fractional_q4(&name, shape, 0.012);
        }
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            let name = format!("{text}.layers.{l}.{name}.weight");
            c.bf16(name, &[hidden], 0.0, 0.1);
        }
    }
    c.bf16(format!("{text}.norm.weight"), &[hidden], 1.0, 0.1);
    c.write(dir, &config);
}
