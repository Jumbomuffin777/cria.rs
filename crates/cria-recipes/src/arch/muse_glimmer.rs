//! Muse Glimmer: a dense decoder with gated attention. Three layers with a sliding window alternate
//! with one that sees everything and knows no positions.

use super::{ModelArchitecture, ScalePart, Source, invalid, layer_of, read, require};
use crate::{
    Activation, Attention, Block, Decoder, Mlp, ModelDimensions, ModelMeta, ModelRecipe, Norm, Op,
    Output, RecipeError,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

pub struct MuseGlimmer;

#[derive(Deserialize)]
struct Config {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    rms_norm_eps: f64,
    post_norm_eps: f64,
    qk_scale_factor: f64,
    output_multiplier: f64,
    final_logit_softcapping: f64,
    sliding_window: usize,
    layer_types: Vec<String>,
    /// Zero for layers without positions.
    layer_rope_theta: Vec<f64>,
    rope_parameters: Rope,
    hidden_activation: String,
    attention_bias: bool,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

impl ModelArchitecture for MuseGlimmer {
    fn families(&self) -> &'static [&'static str] {
        &["muse_glimmer"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["muse_glimmer", "muse_glimmer_text"]
    }

    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError> {
        let c: Config = read(config.get("text_config").unwrap_or(config))?;
        let layers = c.num_hidden_layers;
        require(!c.attention_bias, "attention with biases")?;
        require(c.hidden_activation == "silu", &c.hidden_activation)?;
        require(
            c.rope_parameters.rope_type == "default",
            "scaled rotary positions",
        )?;
        require(
            c.layer_types.len() == layers && c.layer_rope_theta.len() == layers,
            "per-layer settings of a different length than the model",
        )?;

        // The published weights of these norms are distances from one.
        let centered = |eps| Norm {
            eps,
            weight: true,
            offset: 1.0,
        };
        let plain = Norm {
            eps: c.rms_norm_eps,
            weight: false,
            offset: 0.0,
        };
        let block = |op| Block {
            norm: centered(c.rms_norm_eps),
            output_norm: Some(centered(c.post_norm_eps)),
            op,
        };
        let mut blocks = BTreeMap::new();
        let mlp = Mlp {
            hidden: c.intermediate_size,
            activation: Activation::Swiglu,
            limit: None,
        };
        blocks.insert("mlp".to_string(), block(Op::Mlp(mlp)));
        let mut names = Vec::new();
        for (kind, theta) in c.layer_types.iter().zip(&c.layer_rope_theta) {
            let local = match kind.as_str() {
                "sliding_attention" => true,
                "full_attention" => false,
                other => return invalid(format!("unknown layer type {other}")),
            };
            // The model has one table of rotations, which a layer uses or not.
            require(
                *theta == 0.0 || *theta == c.rope_parameters.rope_theta,
                "layers with different rotary positions",
            )?;
            let name = if local { "local" } else { "global" };
            let attention = Attention {
                heads: c.num_attention_heads,
                kv_heads: c.num_key_value_heads,
                head_dim: c.head_dim,
                rope_theta: Some(*theta).filter(|t| *t != 0.0),
                window: local.then_some(c.sliding_window),
                head_norm: Some(plain),
                query_scale: c.qk_scale_factor,
                gate: true,
                index: None,
            };
            let new = block(Op::Attention(attention));
            let known = blocks.insert(name.to_string(), new.clone());
            require(
                known.is_none_or(|known| known == new),
                "layers of the same kind with different settings",
            )?;
            names.push(vec![name.to_string(), "mlp".to_string()]);
        }
        let decoder = Decoder {
            layers: names,
            blocks,
            input_norm: Some(plain),
            streams: None,
            cycles: None,
            loops: None,
            output: Output {
                norm: Norm {
                    weight: true,
                    ..plain
                },
                scale: c.output_multiplier,
                cap: Some(c.final_logit_softcapping),
            },
            draft: None,
        };
        let meta = ModelMeta {
            id: format!("muse-glimmer-{layers}x{}", c.hidden_size),
            family: "muse_glimmer".into(),
            display_name: Some("Muse Glimmer".into()),
        };
        let dimensions = ModelDimensions {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            num_layers: layers,
            intermediate_size: Some(c.intermediate_size),
            rms_norm_eps: c.rms_norm_eps,
            tie_word_embeddings: c.tie_word_embeddings,
            max_position_embeddings: c.max_position_embeddings,
        };
        Ok(ModelRecipe::from_blocks(meta, dimensions, decoder))
    }

    fn source(&self, _model: &ModelRecipe, name: &str) -> Option<Source> {
        if name.starts_with("model.vision_") {
            return Some(Source::Skip("vision encoder"));
        }
        // Text-only checkpoints leave out the prefix of the language model.
        let name = name.strip_prefix("model.").unwrap_or(name);
        let name = name.strip_prefix("language_model.").unwrap_or(name);
        let (tensor, kind) = name.rsplit_once('.')?;
        let weight = match tensor {
            "embed_tokens" => "model.embed_tokens".to_string(),
            "norm" => "model.norm".to_string(),
            "lm_head" => "lm_head".to_string(),
            _ => {
                let (layer, rest) = layer_of(tensor)?;
                let rest = match rest {
                    "input_layernorm" => "self_attn.input_norm",
                    "post_attention_layernorm" => "self_attn.output_norm",
                    "pre_feedforward_layernorm" => "mlp.input_norm",
                    "post_feedforward_layernorm" => "mlp.output_norm",
                    _ => rest,
                };
                format!("model.layers.{layer}.{rest}")
            }
        } + ".weight";
        Some(match kind {
            "weight" | "weight_packed" => Source::Weight(weight),
            "weight_scale" => Source::Scale(weight, ScalePart::Block),
            "weight_offset" => Source::Scale(weight, ScalePart::Offset),
            "weight_scale_2" => Source::Scale(weight, ScalePart::Tensor),
            "input_scale" => Source::Scale(weight, ScalePart::Input),
            _ => return None,
        })
    }
}
