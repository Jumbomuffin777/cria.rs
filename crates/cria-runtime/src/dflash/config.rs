//! Configuration parsing and VRAM estimation for DFlash-2 checkpoints.

use crate::RuntimeError;
use serde::Deserialize;
use std::path::Path;

/// Attention mask and sliding-window rule for one DFlash-2 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerAttention {
    pub is_causal: bool,
    pub sliding_window: Option<usize>,
}

/// Parsed configuration of a `DFlash2DraftModel` (or `DFlashDraftModel`) checkpoint.
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: Option<usize>,
    pub conv_group_size: Option<usize>,
    pub selector_rank: Option<usize>,
    pub selector_top_k: Option<usize>,
    pub input_embedding_scale: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: Option<f32>,
    pub layers: Vec<LayerAttention>,
    pub is_dflash2: bool,
}

impl DFlash2Config {
    /// Parse `config.json` in a DFlash-2 checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, RuntimeError> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| RuntimeError::Model(format!("{}: {e}", path.display())))?;
        Self::from_json_str(&text)
            .map_err(|e| RuntimeError::Model(format!("{}: {e}", path.display())))
    }

    pub fn from_json_str(text: &str) -> Result<Self, RuntimeError> {
        let raw: RawConfig =
            serde_json::from_str(text).map_err(|e| RuntimeError::Model(e.to_string()))?;
        let is_dflash2 = raw.architectures.iter().any(|a| a == "DFlash2DraftModel");
        let is_dflash = is_dflash2 || raw.architectures.iter().any(|a| a == "DFlashDraftModel");
        if !is_dflash {
            return Err(RuntimeError::Model(format!(
                "not a DFlash draft model (architectures: {:?})",
                raw.architectures
            )));
        }
        let dc = raw.dflash_config.unwrap_or_default();
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads.max(1));
        let rope_theta = raw
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(raw.rope_theta)
            .unwrap_or(10_000.0);
        let mask_token_id = dc
            .mask_token_id
            .or(raw.mask_token_id)
            .ok_or_else(|| RuntimeError::Model("missing mask_token_id in DFlash config".into()))?;
        let target_layer_ids = match dc.target_layer_ids.or(raw.target_layer_ids) {
            Some(ids) if !ids.is_empty() => ids,
            _ => {
                let n_target = raw.num_target_layers.ok_or_else(|| {
                    RuntimeError::Model(
                        "missing target_layer_ids and num_target_layers in DFlash config".into(),
                    )
                })?;
                build_target_layer_ids(n_target, raw.num_hidden_layers)
            }
        };
        let block_size = dc.block_size.or(raw.block_size).unwrap_or(16);
        if block_size < 2 {
            return Err(RuntimeError::Model(format!(
                "invalid DFlash block_size {block_size} (must be >= 2)"
            )));
        }
        let conv_kernel_size = dc.conv_kernel_size.or(raw.conv_kernel_size);
        let conv_group_size = dc.conv_group_size.or(raw.conv_group_size);
        let selector_rank = dc.selector_rank.or(raw.selector_rank);
        let selector_top_k = dc.selector_top_k.or(raw.selector_top_k);
        if is_dflash2 {
            if conv_kernel_size.unwrap_or(0) == 0 || conv_group_size.unwrap_or(0) == 0 {
                return Err(RuntimeError::Model(
                    "DFlash2DraftModel requires positive conv_kernel_size and conv_group_size"
                        .into(),
                ));
            }
            if !raw.hidden_size.is_multiple_of(conv_group_size.unwrap_or(1)) {
                return Err(RuntimeError::Model(format!(
                    "hidden_size {} is not divisible by conv_group_size {}",
                    raw.hidden_size,
                    conv_group_size.unwrap()
                )));
            }
            if selector_rank.unwrap_or(0) == 0 || selector_top_k.unwrap_or(0) == 0 {
                return Err(RuntimeError::Model(
                    "DFlash2DraftModel requires positive selector_rank and selector_top_k".into(),
                ));
            }
        }
        let mut layers = Vec::with_capacity(raw.num_hidden_layers);
        for l in 0..raw.num_hidden_layers {
            let layer_type = raw
                .layer_types
                .as_ref()
                .and_then(|types| types.get(l))
                .map(String::as_str)
                .unwrap_or("full_attention");
            let is_causal = raw.is_causal.unwrap_or(layer_type == "sliding_attention");
            let sliding_window = if layer_type == "sliding_attention" {
                raw.sliding_window
            } else {
                None
            };
            layers.push(LayerAttention {
                is_causal,
                sliding_window,
            });
        }
        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim,
            rms_norm_eps: raw.rms_norm_eps.unwrap_or(1e-6),
            rope_theta,
            vocab_size: raw.vocab_size,
            block_size,
            mask_token_id,
            target_layer_ids,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            input_embedding_scale: dc
                .input_embedding_scale
                .or(raw.input_embedding_scale)
                .unwrap_or(1.0),
            output_multiplier: dc
                .output_multiplier
                .or(raw.output_multiplier)
                .unwrap_or(1.0),
            final_logit_softcapping: dc
                .final_logit_softcapping
                .or(raw.final_logit_softcapping)
                .filter(|&c| c > 0.0),
            layers,
            is_dflash2,
        })
    }

    /// Per-slot KV ring capacity: bounded by `sliding_window + block_size` when every layer uses
    /// a sliding window, or `context + block_size` otherwise.
    pub fn ring_capacity(&self, context: usize) -> usize {
        let max_win = if self.layers.iter().all(|l| l.sliding_window.is_some()) {
            self.layers
                .iter()
                .filter_map(|l| l.sliding_window)
                .max()
                .unwrap_or(context)
                .min(context)
        } else {
            context
        };
        max_win + self.block_size
    }

    /// Maximum number of draft tokens produced in one DFlash-2 block (`block_size - 1`).
    pub fn max_drafts(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
}

/// Match `z-lab/dflash/dflash/model.py::build_target_layer_ids`.
fn build_target_layer_ids(num_target_layers: usize, num_draft_layers: usize) -> Vec<usize> {
    if num_draft_layers == 1 {
        return vec![num_target_layers / 2];
    }
    let start = 1usize;
    let end = num_target_layers.saturating_sub(3);
    let span = end.saturating_sub(start) as f64;
    (0..num_draft_layers)
        .map(|i| {
            (start as f64 + (i as f64 * span) / (num_draft_layers - 1) as f64).round() as usize
        })
        .collect()
}

/// Precomputed inverse RoPE frequencies matching `Qwen3RotaryEmbedding`.
#[derive(Debug, Clone)]
pub(crate) struct RopeTable {
    inv_freq: Vec<f64>,
}

impl RopeTable {
    pub(crate) fn new(head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
            .collect();
        Self { inv_freq }
    }

    /// Return `[count, head_dim]` floats where each row is `[cos(0..half), sin(0..half)]`.
    pub(crate) fn angles(&self, start: usize, count: usize) -> Vec<f32> {
        let half = self.inv_freq.len();
        let mut out = Vec::with_capacity(count * 2 * half);
        for t in 0..count {
            let pos = (start + t) as f64;
            for &freq in &self.inv_freq {
                out.push((pos * freq).cos() as f32);
            }
            for &freq in &self.inv_freq {
                out.push((pos * freq).sin() as f32);
            }
        }
        out
    }
}

/// Fast check for whether `path` is a directory containing a DFlash/DFlash-2 `config.json`.
pub fn is_dflash2_dir(path: &Path) -> bool {
    let cfg_path = path.join("config.json");
    let Ok(text) = std::fs::read_to_string(cfg_path) else {
        return false;
    };
    #[derive(Deserialize)]
    struct ArchOnly {
        #[serde(default)]
        architectures: Vec<String>,
    }
    serde_json::from_str::<ArchOnly>(&text).is_ok_and(|a| {
        a.architectures
            .iter()
            .any(|s| s == "DFlash2DraftModel" || s == "DFlashDraftModel")
    })
}

/// Estimate total device VRAM required by [`crate::dflash::DeviceDFlash2`] plus the target
/// engine's `watched` buffer, without loading any tensors onto a device.
pub fn dflash2_reserved_bytes(
    path: &Path,
    slots: usize,
    context: usize,
    max_rows: usize,
) -> Result<u64, RuntimeError> {
    let ckpt = super::weights::DFlash2Checkpoint::open(path)?;
    let cfg = ckpt.config();
    let weights = ckpt.gpu_weight_bytes();
    let ring_cap = cfg.ring_capacity(context);
    // K + V in f32 per layer and slot.
    let kv_bytes = (slots * cfg.num_hidden_layers * 2 * ring_cap * cfg.kv_dim() * 4) as u64;
    // Target BlockEngine::watch(&target_layer_ids) buffer.
    let watched_bytes = (cfg.target_layer_ids.len() * max_rows * cfg.hidden_size * 4) as u64;
    // Fixed scratch buffers: ctx_concat (64 rows), noise/mlp/qkv, draft logits (block_cap * vocab).
    let ctx_chunk = 64usize;
    let block_cap = cfg.block_size.next_multiple_of(16);
    let draft_cap = cfg.max_drafts().max(1).next_multiple_of(16);
    let ctx_scratch = ctx_chunk * (cfg.target_layer_ids.len() + 1) * cfg.hidden_size * 4;
    let mlp_scratch = block_cap * (3 * cfg.intermediate_size + 4 * cfg.hidden_size) * 4;
    let logits_scratch = draft_cap * cfg.vocab_size * 4;
    let scratch_bytes = (ctx_scratch + mlp_scratch + logits_scratch) as u64 + (16 << 20);
    Ok(weights + kv_bytes + watched_bytes + scratch_bytes)
}

#[derive(Debug, Deserialize)]
struct RawRope {
    rope_theta: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDFlashConfig {
    block_size: Option<usize>,
    mask_token_id: Option<u32>,
    target_layer_ids: Option<Vec<usize>>,
    conv_kernel_size: Option<usize>,
    conv_group_size: Option<usize>,
    selector_rank: Option<usize>,
    selector_top_k: Option<usize>,
    input_embedding_scale: Option<f32>,
    output_multiplier: Option<f32>,
    final_logit_softcapping: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    rms_norm_eps: Option<f32>,
    rope_theta: Option<f64>,
    rope_parameters: Option<RawRope>,
    vocab_size: usize,
    sliding_window: Option<usize>,
    layer_types: Option<Vec<String>>,
    is_causal: Option<bool>,
    num_target_layers: Option<usize>,
    block_size: Option<usize>,
    mask_token_id: Option<u32>,
    target_layer_ids: Option<Vec<usize>>,
    conv_kernel_size: Option<usize>,
    conv_group_size: Option<usize>,
    selector_rank: Option<usize>,
    selector_top_k: Option<usize>,
    input_embedding_scale: Option<f32>,
    output_multiplier: Option<f32>,
    final_logit_softcapping: Option<f32>,
    dflash_config: Option<RawDFlashConfig>,
}
