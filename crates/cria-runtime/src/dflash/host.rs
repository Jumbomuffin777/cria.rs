//! Exact `f32` CPU reference implementation of DFlash-2 (`HostDFlash2`).
//!
//! Used both as a [`SpeculativeDrafter`] with [`crate::HostBlocks`] and as the reference oracle
//! for GPU parity tests against [`crate::dflash::DeviceDFlash2`] and `z-lab/dflash`.

use super::config::{DFlash2Config, LayerAttention, RopeTable};
use super::selector::{CandidateSelector, ProposedBlock, host_topk};
use super::weights::DFlash2Checkpoint;
use crate::RuntimeError;
use crate::executor::{Executor, PAGE_TOKENS};
use crate::math::silu;
use crate::qwen4::linear;
use crate::sampling::{Dice, Sampling};
use crate::speculative::{Draft, DraftSlot, Price, SpeculativeDrafter};
use half::f16;
use std::collections::VecDeque;
use std::path::Path;

struct HostConv {
    base_kernel: Vec<f32>, // [2, K, H]
    kernel_proj: Vec<f32>, // [2 * K * G, H]
    kernel_size: usize,
    group_size: usize,
}

impl HostConv {
    fn load(
        ckpt: &DFlash2Checkpoint,
        prefix: &str,
        k: usize,
        g: usize,
    ) -> Result<Self, RuntimeError> {
        let (base_kernel, _) = ckpt.dequantize_plain(&format!("{prefix}.base_kernel"))?;
        let (kernel_proj, _, _) = ckpt.dequantize_matrix(&format!("{prefix}.kernel_projection"))?;
        Ok(Self {
            base_kernel,
            kernel_proj,
            kernel_size: k,
            group_size: g,
        })
    }

    fn prepare(&self, hidden: &[f32], len: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
        let groups = h / self.group_size;
        let dyn_dim = 2 * self.kernel_size * groups;
        let mut dyn_all = Vec::with_capacity(len * dyn_dim);
        for t in 0..len {
            let row = &hidden[t * h..(t + 1) * h];
            dyn_all.extend_from_slice(&linear(&self.kernel_proj, row));
        }
        let out = self.convolve(hidden, &dyn_all, len, h, 0);
        (out, dyn_all)
    }

    fn finish(&self, hidden: &[f32], dyn_all: &[f32], len: usize, h: usize) -> Vec<f32> {
        self.convolve(hidden, dyn_all, len, h, 1)
    }

    fn convolve(
        &self,
        hidden: &[f32],
        dyn_all: &[f32],
        len: usize,
        h: usize,
        part: usize,
    ) -> Vec<f32> {
        let groups = h / self.group_size;
        let ks = self.kernel_size;
        let mut out = vec![0.0f32; len * h];
        for t in 0..len {
            let max_off = ks.min(t + 1);
            for off in 0..max_off {
                let x = &hidden[(t - off) * h..(t - off + 1) * h];
                let base = &self.base_kernel[(part * ks + off) * h..(part * ks + off + 1) * h];
                let dyn_base = ((t * 2 + part) * ks + off) * groups;
                let dst = &mut out[t * h..(t + 1) * h];
                for c in 0..h {
                    let g = c / self.group_size;
                    let v = x[c];
                    dst[c] += base[c] * v;
                    dst[c] += dyn_all[dyn_base + g] * v;
                }
            }
        }
        out
    }
}

struct HostLayer {
    attn_cfg: LayerAttention,
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    attn_conv: Option<HostConv>,
    mlp_conv: Option<HostConv>,
}

struct SlotKv {
    /// `[num_layers][ring_cap * kv_dim]`
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    valid_start: usize,
    cached_end: Option<usize>,
    prefix_saved: bool,
}

impl SlotKv {
    fn new(layers: usize, ring_cap: usize, kv_dim: usize) -> Self {
        Self {
            k: vec![vec![0.0f32; ring_cap * kv_dim]; layers],
            v: vec![vec![0.0f32; ring_cap * kv_dim]; layers],
            valid_start: 0,
            cached_end: None,
            prefix_saved: false,
        }
    }

    fn reset(&mut self) {
        self.valid_start = 0;
        self.cached_end = None;
        self.prefix_saved = false;
    }
}

struct CachedPrefix {
    tokens: Vec<u32>,
    start_pos: usize,
    /// `[num_layers, 2 (K,V), len, kv_dim]` stored as FP16.
    kv_f16: Vec<u16>,
}

const MAX_PREFIX_CACHE: usize = 4;

/// Exact `f32` CPU DFlash-2 drafter.
pub struct HostDFlash2 {
    config: DFlash2Config,
    rope: RopeTable,
    fc: Vec<f32>,
    hidden_norm: Vec<f32>,
    layers: Vec<HostLayer>,
    final_norm: Vec<f32>,
    selector: Option<(Vec<f32>, CandidateSelector)>,
    ring_cap: usize,
    slots: Vec<SlotKv>,
    mask_embedding: Option<Vec<f32>>,
    prefixes: VecDeque<CachedPrefix>,
}

impl HostDFlash2 {
    pub fn open(dir: &Path, slots: usize, context: usize) -> Result<Self, RuntimeError> {
        let ckpt = DFlash2Checkpoint::open(dir)?;
        Self::from_checkpoint(&ckpt, slots, context)
    }

    pub fn from_checkpoint(
        ckpt: &DFlash2Checkpoint,
        slots: usize,
        context: usize,
    ) -> Result<Self, RuntimeError> {
        let cfg = ckpt.config().clone();
        let (fc, _, _) = ckpt.dequantize_matrix("fc")?;
        let (hidden_norm, _) = ckpt.dequantize_plain("hidden_norm.weight")?;
        let (final_norm, _) = ckpt.dequantize_plain("norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let (input_norm, _) = ckpt.dequantize_plain(&format!("{p}.input_layernorm.weight"))?;
            let (post_attn_norm, _) =
                ckpt.dequantize_plain(&format!("{p}.post_attention_layernorm.weight"))?;
            let (q_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.self_attn.q_proj"))?;
            let (k_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.self_attn.k_proj"))?;
            let (v_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.self_attn.v_proj"))?;
            let (o_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.self_attn.o_proj"))?;
            let (q_norm, _) = ckpt.dequantize_plain(&format!("{p}.self_attn.q_norm.weight"))?;
            let (k_norm, _) = ckpt.dequantize_plain(&format!("{p}.self_attn.k_norm.weight"))?;
            let (gate_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.mlp.gate_proj"))?;
            let (up_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.mlp.up_proj"))?;
            let (down_proj, _, _) = ckpt.dequantize_matrix(&format!("{p}.mlp.down_proj"))?;
            let (attn_conv, mlp_conv) =
                if let (Some(k), Some(g)) = (cfg.conv_kernel_size, cfg.conv_group_size) {
                    (
                        Some(HostConv::load(ckpt, &format!("{p}.attention_conv"), k, g)?),
                        Some(HostConv::load(ckpt, &format!("{p}.mlp_conv"), k, g)?),
                    )
                } else {
                    (None, None)
                };
            layers.push(HostLayer {
                attn_cfg: cfg.layers[l],
                input_norm,
                post_attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                gate_proj,
                up_proj,
                down_proj,
                attn_conv,
                mlp_conv,
            });
        }

        let selector = if let (Some(_rank), Some(top_k)) = (cfg.selector_rank, cfg.selector_top_k) {
            let (h_proj, _, _) = ckpt.dequantize_matrix("candidate_selector.hidden_projection")?;
            let pred = ckpt.codebook("candidate_selector.predecessor_codebook")?;
            let succ = ckpt.codebook("candidate_selector.successor_codebook")?;
            Some((h_proj, CandidateSelector::new(pred, succ, top_k)))
        } else {
            None
        };

        let ring_cap = cfg.ring_capacity(context);
        let kv_dim = cfg.kv_dim();
        let slot_kvs = (0..slots.max(1))
            .map(|_| SlotKv::new(cfg.num_hidden_layers, ring_cap, kv_dim))
            .collect();
        let rope = RopeTable::new(cfg.head_dim, cfg.rope_theta);

        Ok(Self {
            config: cfg,
            rope,
            fc,
            hidden_norm,
            layers,
            final_norm,
            selector,
            ring_cap,
            slots: slot_kvs,
            mask_embedding: None,
            prefixes: VecDeque::new(),
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    /// Ingest `ctx_len` target hidden vectors (each of width `target_layer_ids.len() * H`) at
    /// positions `[pos_start .. pos_start + ctx_len)` into `slot`'s draft KV cache.
    pub fn ingest_context(&mut self, slot: usize, pos_start: usize, target_hidden_concat: &[f32]) {
        let h = self.config.hidden_size;
        let concat_w = self.config.target_layer_ids.len() * h;
        let ctx_len = target_hidden_concat.len() / concat_w;
        if ctx_len == 0 {
            return;
        }
        let mut target_h = Vec::with_capacity(ctx_len * h);
        for t in 0..ctx_len {
            let row = &target_hidden_concat[t * concat_w..(t + 1) * concat_w];
            let mut proj = linear(&self.fc, row);
            rms_norm_inplace(&mut proj, &self.hidden_norm, self.config.rms_norm_eps);
            target_h.extend_from_slice(&proj);
        }

        let angles = self.rope.angles(pos_start, ctx_len);
        let kv_heads = self.config.num_key_value_heads;
        let d = self.config.head_dim;
        let kv_dim = kv_heads * d;
        let eps = self.config.rms_norm_eps;
        let ring_cap = self.ring_cap;

        let skv = &mut self.slots[slot];
        if skv.cached_end.is_none() || skv.cached_end != Some(pos_start) {
            skv.valid_start = pos_start;
            skv.cached_end = Some(pos_start);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            for t in 0..ctx_len {
                let x = &target_h[t * h..(t + 1) * h];
                let mut k = linear(&layer.k_proj, x);
                let v = linear(&layer.v_proj, x);
                let ang = &angles[t * d..(t + 1) * d];
                for head in 0..kv_heads {
                    let hk = &mut k[head * d..(head + 1) * d];
                    rms_norm_inplace(hk, &layer.k_norm, eps);
                    apply_rope(hk, ang);
                }
                let ring_pos = (pos_start + t) % ring_cap;
                let dst = ring_pos * kv_dim;
                skv.k[l][dst..dst + kv_dim].copy_from_slice(&k);
                skv.v[l][dst..dst + kv_dim].copy_from_slice(&v);
            }
        }
        skv.cached_end = Some(pos_start + ctx_len);
    }

    /// Run the 5-layer DFlash-2 forward pass for `noise_embeddings` (`[verify_size, hidden]`) at
    /// positions `[start .. start + verify_size)`, returning the final normalized hidden states for
    /// all `verify_size` positions (callers slice `[1..verify_size]` for draft predictions).
    pub fn run_noise_block(
        &mut self,
        slot: usize,
        start: usize,
        noise_embeddings: &[f32],
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let verify_size = noise_embeddings.len() / h;
        let heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let groups_per_kv = heads / kv_heads;
        let d = self.config.head_dim;
        let kv_dim = kv_heads * d;
        let eps = self.config.rms_norm_eps;
        let ring_cap = self.ring_cap;
        let inv_root = 1.0f32 / (d as f32).sqrt();
        let angles = self.rope.angles(start, verify_size);

        let valid_start = self.slots[slot].valid_start;
        let mut hidden = noise_embeddings.to_vec();

        for (l, layer) in self.layers.iter().enumerate() {
            let residual = hidden.clone();
            let mut normed = hidden.clone();
            for row in normed.chunks_exact_mut(h) {
                rms_norm_inplace(row, &layer.input_norm, eps);
            }
            let (attn_in, attn_dyn) = match &layer.attn_conv {
                Some(conv) => {
                    let (y, d_all) = conv.prepare(&normed, verify_size, h);
                    (y, Some(d_all))
                }
                None => (normed, None),
            };

            // Compute Q, K_noise, V_noise and write K_noise, V_noise temporarily to ring[start..].
            let mut q_all = Vec::with_capacity(verify_size * heads * d);
            for t in 0..verify_size {
                let x = &attn_in[t * h..(t + 1) * h];
                let ang = &angles[t * d..(t + 1) * d];
                let mut q = linear(&layer.q_proj, x);
                for head in 0..heads {
                    let hq = &mut q[head * d..(head + 1) * d];
                    rms_norm_inplace(hq, &layer.q_norm, eps);
                    apply_rope(hq, ang);
                }
                q_all.extend_from_slice(&q);

                let mut k = linear(&layer.k_proj, x);
                let v = linear(&layer.v_proj, x);
                for head in 0..kv_heads {
                    let hk = &mut k[head * d..(head + 1) * d];
                    rms_norm_inplace(hk, &layer.k_norm, eps);
                    apply_rope(hk, ang);
                }
                let ring_pos = (start + t) % ring_cap;
                let dst = ring_pos * kv_dim;
                self.slots[slot].k[l][dst..dst + kv_dim].copy_from_slice(&k);
                self.slots[slot].v[l][dst..dst + kv_dim].copy_from_slice(&v);
            }

            // GQA attention over [valid_start .. start + verify_size) with sliding window & causality.
            let mut attn_out = vec![0.0f32; verify_size * h];
            let k_layer = &self.slots[slot].k[l];
            let v_layer = &self.slots[slot].v[l];
            for qt in 0..verify_size {
                let q_pos = start + qt;
                let mut first = valid_start;
                if let Some(w) = layer.attn_cfg.sliding_window {
                    first = first.max((q_pos + 1).saturating_sub(w));
                }
                let mut last_excl = if layer.attn_cfg.is_causal {
                    q_pos + 1
                } else {
                    start + verify_size
                };
                if !layer.attn_cfg.is_causal
                    && let Some(w) = layer.attn_cfg.sliding_window
                {
                    last_excl = last_excl.min(q_pos + w);
                }
                let mut head_concat = vec![0.0f32; heads * d];
                for head in 0..heads {
                    let kv = head / groups_per_kv;
                    let q = &q_all[(qt * heads + head) * d..][..d];
                    let mut scores = Vec::with_capacity(last_excl.saturating_sub(first));
                    let mut max_s = f32::NEG_INFINITY;
                    for kp in first..last_excl {
                        let rp = kp % ring_cap;
                        let k = &k_layer[rp * kv_dim + kv * d..][..d];
                        let s: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * inv_root;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    let dst = &mut head_concat[head * d..(head + 1) * d];
                    if sum > 0.0 {
                        for (idx, &w) in scores.iter().enumerate() {
                            let rp = (first + idx) % ring_cap;
                            let v = &v_layer[rp * kv_dim + kv * d..][..d];
                            let p = w / sum;
                            for (o, &vv) in dst.iter_mut().zip(v) {
                                *o += p * vv;
                            }
                        }
                    }
                }
                let o = linear(&layer.o_proj, &head_concat);
                attn_out[qt * h..(qt + 1) * h].copy_from_slice(&o);
            }

            let attn_out = match (&layer.attn_conv, &attn_dyn) {
                (Some(conv), Some(d_all)) => conv.finish(&attn_out, d_all, verify_size, h),
                _ => attn_out,
            };
            for (dst, (r, a)) in hidden.iter_mut().zip(residual.iter().zip(&attn_out)) {
                *dst = r + a;
            }

            // MLP block
            let residual = hidden.clone();
            let mut normed = hidden.clone();
            for row in normed.chunks_exact_mut(h) {
                rms_norm_inplace(row, &layer.post_attn_norm, eps);
            }
            let (mlp_in, mlp_dyn) = match &layer.mlp_conv {
                Some(conv) => {
                    let (y, d_all) = conv.prepare(&normed, verify_size, h);
                    (y, Some(d_all))
                }
                None => (normed, None),
            };
            let mut mlp_out = vec![0.0f32; verify_size * h];
            for t in 0..verify_size {
                let x = &mlp_in[t * h..(t + 1) * h];
                let gate = linear(&layer.gate_proj, x);
                let up = linear(&layer.up_proj, x);
                let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                let down = linear(&layer.down_proj, &act);
                mlp_out[t * h..(t + 1) * h].copy_from_slice(&down);
            }
            let mlp_out = match (&layer.mlp_conv, &mlp_dyn) {
                (Some(conv), Some(d_all)) => conv.finish(&mlp_out, d_all, verify_size, h),
                _ => mlp_out,
            };
            for (dst, (r, m)) in hidden.iter_mut().zip(residual.iter().zip(&mlp_out)) {
                *dst = r + m;
            }
        }

        for row in hidden.chunks_exact_mut(h) {
            rms_norm_inplace(row, &self.final_norm, eps);
        }
        hidden
    }

    /// Direct single-block forward helper matching `DFlash2DraftModel.forward` + `_crop_to(start)`.
    /// Ingests `target_hidden_concat` at `[start - ctx_len .. start)`, runs the noise block at
    /// `[start .. start + verify_size)`, and returns normalized hidden states for positions
    /// `[1 .. verify_size)` (`(verify_size - 1) * hidden`).
    pub fn forward_block(
        &mut self,
        slot: usize,
        start: usize,
        target_hidden_concat: &[f32],
        noise_embeddings: &[f32],
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let concat_w = self.config.target_layer_ids.len() * h;
        let ctx_len = target_hidden_concat.len() / concat_w;
        if ctx_len > 0 {
            self.ingest_context(slot, start - ctx_len, target_hidden_concat);
        }
        let all = self.run_noise_block(slot, start, noise_embeddings);
        all[h..].to_vec()
    }

    /// Run `CandidateSelector` (or direct top-1/sampled fallback for DFlash-1) given draft hidden
    /// states (`[positions, hidden]`) and raw `lm_head` logits (`[positions, vocab]`).
    pub fn propose_from_hidden(
        &self,
        draft_hidden: &[f32],
        raw_logits: &[f32],
        anchor_id: u32,
        sampling: Sampling,
        dice: &mut Dice,
    ) -> ProposedBlock {
        let h = self.config.hidden_size;
        let positions = draft_hidden.len() / h;
        let vocab = self.config.vocab_size;
        let mult = self.config.output_multiplier;
        let cap = self.config.final_logit_softcapping;

        if let Some((h_proj_w, selector)) = &self.selector {
            let (topk_vals, topk_ids) =
                host_topk(raw_logits, positions, vocab, selector.top_k(), mult, cap);
            let mut h_proj = Vec::with_capacity(positions * selector.rank());
            for row in draft_hidden.chunks_exact(h) {
                h_proj.extend_from_slice(&linear(h_proj_w, row));
            }
            selector.select_from_topk(&topk_vals, &topk_ids, &h_proj, anchor_id, sampling, dice)
        } else {
            let mut tokens = Vec::with_capacity(positions);
            let mut chances = Vec::with_capacity(positions);
            for p in 0..positions {
                let mut row: Vec<f32> = raw_logits[p * vocab..(p + 1) * vocab]
                    .iter()
                    .map(|&v| {
                        let v = v * mult;
                        cap.map_or(v, |c| (v / c).tanh() * c)
                    })
                    .collect();
                let (tok, ch) = sampling.draw(&row, dice);
                row.clear();
                tokens.push(tok);
                chances.push(ch);
            }
            ProposedBlock {
                tokens,
                chances,
                candidates: Vec::new(),
                scores: Vec::new(),
            }
        }
    }

    fn save_prefix(&mut self, slot: usize, tokens: &[u32]) {
        let pos = tokens.len();
        if pos < PAGE_TOKENS {
            return;
        }
        if self.prefixes.iter().any(|p| p.tokens == tokens) {
            return;
        }
        let max_keep = self
            .config
            .layers
            .iter()
            .filter_map(|l| l.sliding_window)
            .max()
            .unwrap_or(pos)
            .min(pos);
        let start_pos = pos - max_keep;
        let kv_dim = self.config.kv_dim();
        let n_layers = self.config.num_hidden_layers;
        let mut kv_f16 = Vec::with_capacity(n_layers * 2 * max_keep * kv_dim);
        let skv = &self.slots[slot];
        for l in 0..n_layers {
            for p in start_pos..pos {
                let rp = p % self.ring_cap;
                for &v in &skv.k[l][rp * kv_dim..(rp + 1) * kv_dim] {
                    kv_f16.push(f16::from_f32(v).to_bits());
                }
            }
            for p in start_pos..pos {
                let rp = p % self.ring_cap;
                for &v in &skv.v[l][rp * kv_dim..(rp + 1) * kv_dim] {
                    kv_f16.push(f16::from_f32(v).to_bits());
                }
            }
        }
        if self.prefixes.len() >= MAX_PREFIX_CACHE {
            self.prefixes.pop_front();
        }
        self.prefixes.push_back(CachedPrefix {
            tokens: tokens.to_vec(),
            start_pos,
            kv_f16,
        });
    }

    fn try_restore_prefix(&mut self, slot: usize, prefix_tokens: &[u32]) -> bool {
        let target_len = prefix_tokens.len();
        let Some(cached) = self.prefixes.iter().rev().find(|p| {
            p.tokens.len() >= target_len
                && p.start_pos <= target_len
                && p.tokens[..target_len] == *prefix_tokens
        }) else {
            return false;
        };
        let start_pos = cached.start_pos;
        let stored_len = cached.tokens.len() - start_pos;
        let copy_len = target_len - start_pos;
        let kv_dim = self.config.kv_dim();
        let n_layers = self.config.num_hidden_layers;
        let ring_cap = self.ring_cap;
        let skv = &mut self.slots[slot];
        for l in 0..n_layers {
            let layer_base = l * 2 * stored_len * kv_dim;
            let k_base = layer_base;
            let v_base = layer_base + stored_len * kv_dim;
            for i in 0..copy_len {
                let rp = (start_pos + i) % ring_cap;
                let dst_k = &mut skv.k[l][rp * kv_dim..(rp + 1) * kv_dim];
                for (d, &bits) in dst_k
                    .iter_mut()
                    .zip(&cached.kv_f16[k_base + i * kv_dim..][..kv_dim])
                {
                    *d = f16::from_bits(bits).to_f32();
                }
                let dst_v = &mut skv.v[l][rp * kv_dim..(rp + 1) * kv_dim];
                for (d, &bits) in dst_v
                    .iter_mut()
                    .zip(&cached.kv_f16[v_base + i * kv_dim..][..kv_dim])
                {
                    *d = f16::from_bits(bits).to_f32();
                }
            }
        }
        skv.valid_start = start_pos;
        skv.cached_end = Some(target_len);
        skv.prefix_saved = true;
        true
    }
}

impl SpeculativeDrafter for HostDFlash2 {
    fn name(&self) -> &'static str {
        "dflash2"
    }

    fn reset(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.reset();
        }
    }

    fn draft(
        &mut self,
        executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        _price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let watched = executor.watched()?;
        let n_watched = self.config.target_layer_ids.len();
        if watched.is_empty() || !watched.len().is_multiple_of(n_watched) {
            return Err(RuntimeError::Model(format!(
                "DFlash-2 expected watched hidden states for {n_watched} layers, got {} rows (call executor.watch first)",
                watched.len()
            )));
        }
        let active_rows = watched.len() / n_watched;
        let h = self.config.hidden_size;
        let scale = self.config.input_embedding_scale;

        let mut drafts = Vec::with_capacity(slots.len());
        for s in slots {
            // Restore prefix KV on Radix prefix cache hit if available.
            if self.slots[s.slot].cached_end.is_none() && s.pos > 0 {
                self.try_restore_prefix(s.slot, &s.tokens[..s.pos]);
            }

            // Gather watched hidden states for this slot's valid rows [s.rows].
            let ctx_len = s.rows.len();
            if ctx_len > 0 {
                let mut concat = Vec::with_capacity(ctx_len * n_watched * h);
                for r in s.rows.clone() {
                    for l in 0..n_watched {
                        concat.extend_from_slice(&watched[l * active_rows + r]);
                    }
                }
                self.ingest_context(s.slot, s.pos, &concat);
            }

            if s.limit == 0 {
                drafts.push(Draft::default());
                continue;
            }

            // Cache prompt prefix KV once when transitioning from fresh prefill to decode.
            let start = s.tokens.len() - 1;
            if !self.slots[s.slot].prefix_saved
                && self.slots[s.slot].valid_start == 0
                && self.slots[s.slot].cached_end == Some(start)
                && start >= PAGE_TOKENS
            {
                self.save_prefix(s.slot, &s.tokens[..start]);
                self.slots[s.slot].prefix_saved = true;
            }

            let verify_size = (s.limit + 1).min(self.config.block_size);
            if verify_size <= 1 {
                drafts.push(Draft::default());
                continue;
            }

            // Raw unnormalized embeddings for [anchor_id, mask_token_id, ...].
            if self.mask_embedding.is_none() {
                let mut m = executor.raw_embedding(self.config.mask_token_id)?;
                if scale != 1.0 {
                    m.iter_mut().for_each(|v| *v *= scale);
                }
                self.mask_embedding = Some(m);
            }
            let mask_emb = self.mask_embedding.as_ref().unwrap();
            let anchor_id = s.tokens[start];
            let mut anchor_emb = executor.raw_embedding(anchor_id)?;
            if scale != 1.0 {
                anchor_emb.iter_mut().for_each(|v| *v *= scale);
            }
            let mut noise = Vec::with_capacity(verify_size * h);
            noise.extend_from_slice(&anchor_emb);
            for _ in 1..verify_size {
                noise.extend_from_slice(mask_emb);
            }

            let all_hidden = self.run_noise_block(s.slot, start, &noise);
            let draft_hidden = &all_hidden[h..];
            let raw_logits = executor.project_lm_head_host(draft_hidden)?;
            let mut dice = s.dice.clone();
            let proposed = self.propose_from_hidden(
                draft_hidden,
                &raw_logits,
                anchor_id,
                s.sampling,
                &mut dice,
            );
            drafts.push(Draft::from_block(proposed.tokens, proposed.chances));
        }

        Ok(drafts)
    }
}

fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let gain = 1.0 / (mean + eps).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v *= gain * w;
    }
}

fn apply_rope(head: &mut [f32], angles: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let a = head[i];
        let b = head[i + half];
        let cos = angles[i];
        let sin = angles[i + half];
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}
