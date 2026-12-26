//! GPU-accelerated DFlash-2 speculative drafter (`DeviceDFlash2`).
//!
//! Runs BF16, NVFP4, or INT4 (`fractional_q4`) DFlash-2 checkpoints directly on GPU alongside
//! [`crate::BlockEngine`]:
//! - Reads target hidden states directly from `BlockEngine`'s GPU `watched` buffer (`concat_watched`).
//! - Reuses target `BlockEngine`'s GPU `lm_head` with zero duplicate VRAM.
//! - Extracts exact top-K draft logits on GPU (`topk_logits`) and reads back only the tiny top-K
//!   candidates + projected hidden states in a single async readback for host `CandidateSelector`,
//!   keeping the large BF16 codebooks (`~206 MB`) zero-copy memory-mapped on the host.

use super::config::{DFlash2Config, LayerAttention, RopeTable};
use super::selector::{CandidateSelector, ProposedBlock, merge_chunk_topk};
use super::weights::DFlash2Checkpoint;
use crate::RuntimeError;
use crate::blocks::linear::Linear;
use crate::device_memory::fixed;
use crate::executor::{Executor, PAGE_TOKENS};
use crate::sampling::{Dice, Sampling};
use crate::speculative::{Draft, DraftSlot, Price, SpeculativeDrafter};
use cria_kernels::batch::{HEADER_WORDS, ROWS, Step, copy_range};
use cria_kernels::blocks::activate::{Activation, activate};
use cria_kernels::blocks::dflash::{
    TOPK_CHUNK, concat_watched, dflash_attend, grouped_dynamic_conv, norm_rope_q, store_kv_ring,
    topk_logits,
};
use cria_kernels::blocks::loops::add;
use cria_kernels::blocks::norm::rms_norm;
use cubecl::prelude::Client;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use half::f16;
use std::collections::VecDeque;
use std::path::Path;

const CTX_CHUNK: usize = 64;
const MAX_PREFIX_CACHE: usize = 4;

struct DeviceConv {
    base_kernel: Handle, // [2, K, H] f32
    kernel_proj: Linear, // [2 * K * G, H]
    kernel_size: usize,
    group_size: usize,
}

impl DeviceConv {
    fn load(
        client: &Client,
        ckpt: &DFlash2Checkpoint,
        prefix: &str,
        k: usize,
        g: usize,
    ) -> Result<Self, RuntimeError> {
        let (base, _) = ckpt.dequantize_plain(&format!("{prefix}.base_kernel"))?;
        let base_kernel = client.create_from_slice(bytemuck::cast_slice(&base));
        let kernel_proj = ckpt.load_linear(client, &[&format!("{prefix}.kernel_projection")])?;
        Ok(Self {
            base_kernel,
            kernel_proj,
            kernel_size: k,
            group_size: g,
        })
    }
}

struct DeviceLayer {
    attn_cfg: LayerAttention,
    input_norm: Handle,
    post_attn_norm: Handle,
    q_proj: Linear,
    kv_proj: Linear, // fused [k_proj, v_proj]
    o_proj: Linear,
    q_norm: Handle,
    k_norm: Handle,
    gate_up: Linear, // fused [gate_proj, up_proj]
    down_proj: Linear,
    attn_conv: Option<DeviceConv>,
    mlp_conv: Option<DeviceConv>,
}

#[derive(Debug, Clone, Copy, Default)]
struct SlotState {
    valid_start: usize,
    cached_end: Option<usize>,
    prefix_saved: bool,
}

struct CachedPrefix {
    tokens: Vec<u32>,
    start_pos: usize,
    /// `[num_layers, 2 (K,V), len, kv_dim]` stored as FP16 on host RAM.
    kv_f16: Vec<u16>,
}

/// Fixed device scratch buffers allocated once at startup.
struct Scratch {
    /// Dummy 4-byte handle for unused `Step` fields (`rows`, `segments`, `outputs`).
    dummy: Handle,
    ctx_concat: Handle,   // [CTX_CHUNK, n_watched * H]
    ctx_hidden: Handle,   // [CTX_CHUNK, H]
    ctx_kv: Handle,       // [CTX_CHUNK, 2 * kv_dim]
    noise_hidden: Handle, // [block_cap, H]
    normed: Handle,       // [block_cap, H]
    conv_out: Handle,     // [block_cap, H]
    dyn_buf: Handle,      // [block_cap, 2 * K * G]
    q_raw: Handle,        // [block_cap, q_dim]
    q_ready: Handle,      // [block_cap, q_dim]
    noise_kv: Handle,     // [block_cap, 2 * kv_dim]
    attn_out: Handle,     // [block_cap, q_dim]
    o_out: Handle,        // [block_cap, H]
    mlp_gate_up: Handle,  // [block_cap, 2 * inter]
    mlp_act: Handle,      // [block_cap, inter]
    draft_hidden: Handle, // [draft_cap, H]
    draft_h_proj: Handle, // [draft_cap, rank]
    draft_logits: Handle, // [draft_cap, vocab]
    topk_vals: Handle,    // [draft_cap * chunks * top_k]
    topk_ids: Handle,     // [draft_cap * chunks * top_k]
    block_cap: usize,
    draft_cap: usize,
    topk_chunks: usize,
    top_k: usize,
}

/// GPU-accelerated DFlash-2 drafter.
pub struct DeviceDFlash2 {
    config: DFlash2Config,
    client: Client,
    rope: RopeTable,
    fc: Linear,
    hidden_norm: Handle,
    layers: Vec<DeviceLayer>,
    final_norm: Handle,
    selector_proj: Option<Linear>,
    selector: Option<CandidateSelector>,
    /// Flat `[slots, num_layers, ring_cap, kv_dim]` f32 key & value caches on device.
    k_cache: Handle,
    v_cache: Handle,
    kv_cache_elems: usize,
    ring_cap: usize,
    slots: Vec<SlotState>,
    scratch: Scratch,
    mask_embedding: Option<Vec<f32>>,
    prefixes: VecDeque<CachedPrefix>,
}

impl DeviceDFlash2 {
    pub fn open(
        dir: &Path,
        client: Client,
        slots: usize,
        context: usize,
    ) -> Result<Self, RuntimeError> {
        let ckpt = DFlash2Checkpoint::open(dir)?;
        Self::from_checkpoint(&ckpt, client, slots, context)
    }

    /// Open and allocate all fixed weights and buffers on `stream` with persistent allocations
    /// so sharing `BlockEngine`'s stream stays strictly ordered and graph-capture safe.
    pub fn open_on_stream(
        dir: &Path,
        client: Client,
        stream: StreamId,
        slots: usize,
        context: usize,
    ) -> Result<Self, RuntimeError> {
        let dir = dir.to_path_buf();
        let c = client.clone();
        fixed(&[client], stream, move || {
            Self::open(&dir, c, slots, context)
        })
    }

    pub fn from_checkpoint(
        ckpt: &DFlash2Checkpoint,
        client: Client,
        slots: usize,
        context: usize,
    ) -> Result<Self, RuntimeError> {
        let cfg = ckpt.config().clone();
        let upload_f32 = |name: &str| -> Result<Handle, RuntimeError> {
            let (v, _) = ckpt.dequantize_plain(name)?;
            Ok(client.create_from_slice(bytemuck::cast_slice(&v)))
        };

        let fc = ckpt.load_linear(&client, &["fc"])?;
        let hidden_norm = upload_f32("hidden_norm.weight")?;
        let final_norm = upload_f32("norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let input_norm = upload_f32(&format!("{p}.input_layernorm.weight"))?;
            let post_attn_norm = upload_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let q_proj = ckpt.load_linear(&client, &[&format!("{p}.self_attn.q_proj")])?;
            let k_name = format!("{p}.self_attn.k_proj");
            let v_name = format!("{p}.self_attn.v_proj");
            let kv_proj = ckpt.load_linear(&client, &[&k_name, &v_name])?;
            let o_proj = ckpt.load_linear(&client, &[&format!("{p}.self_attn.o_proj")])?;
            let q_norm = upload_f32(&format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = upload_f32(&format!("{p}.self_attn.k_norm.weight"))?;
            let gate_name = format!("{p}.mlp.gate_proj");
            let up_name = format!("{p}.mlp.up_proj");
            let gate_up = ckpt.load_linear(&client, &[&gate_name, &up_name])?;
            let down_proj = ckpt.load_linear(&client, &[&format!("{p}.mlp.down_proj")])?;
            let (attn_conv, mlp_conv) =
                if let (Some(k), Some(g)) = (cfg.conv_kernel_size, cfg.conv_group_size) {
                    (
                        Some(DeviceConv::load(
                            &client,
                            ckpt,
                            &format!("{p}.attention_conv"),
                            k,
                            g,
                        )?),
                        Some(DeviceConv::load(
                            &client,
                            ckpt,
                            &format!("{p}.mlp_conv"),
                            k,
                            g,
                        )?),
                    )
                } else {
                    (None, None)
                };
            layers.push(DeviceLayer {
                attn_cfg: cfg.layers[l],
                input_norm,
                post_attn_norm,
                q_proj,
                kv_proj,
                o_proj,
                q_norm,
                k_norm,
                gate_up,
                down_proj,
                attn_conv,
                mlp_conv,
            });
        }

        let (selector_proj, selector) =
            if let (Some(_rank), Some(top_k)) = (cfg.selector_rank, cfg.selector_top_k) {
                let proj = ckpt.load_linear(&client, &["candidate_selector.hidden_projection"])?;
                let pred = ckpt.codebook("candidate_selector.predecessor_codebook")?;
                let succ = ckpt.codebook("candidate_selector.successor_codebook")?;
                (Some(proj), Some(CandidateSelector::new(pred, succ, top_k)))
            } else {
                (None, None)
            };

        let slots = slots.max(1);
        let ring_cap = cfg.ring_capacity(context);
        let kv_dim = cfg.kv_dim();
        let kv_cache_elems = slots * cfg.num_hidden_layers * ring_cap * kv_dim;
        let k_cache = client.empty(kv_cache_elems * 4);
        let v_cache = client.empty(kv_cache_elems * 4);

        let h = cfg.hidden_size;
        let n_watched = cfg.target_layer_ids.len();
        let block_cap = cfg.block_size.next_multiple_of(16);
        let draft_cap = cfg.max_drafts().max(1).next_multiple_of(16);
        let dyn_dim = match (cfg.conv_kernel_size, cfg.conv_group_size) {
            (Some(k), Some(g)) => 2 * k * (h / g),
            _ => 1,
        };
        let rank = cfg.selector_rank.unwrap_or(1);
        let top_k = cfg.selector_top_k.unwrap_or(1);
        let topk_chunks = cfg.vocab_size.div_ceil(TOPK_CHUNK);

        let scratch = Scratch {
            dummy: client.empty(4),
            ctx_concat: client.empty(CTX_CHUNK * n_watched * h * 4),
            ctx_hidden: client.empty(CTX_CHUNK * h * 4),
            ctx_kv: client.empty(CTX_CHUNK * 2 * kv_dim * 4),
            noise_hidden: client.empty(block_cap * h * 4),
            normed: client.empty(block_cap * h * 4),
            conv_out: client.empty(block_cap * h * 4),
            dyn_buf: client.empty(block_cap * dyn_dim * 4),
            q_raw: client.empty(block_cap * cfg.q_dim() * 4),
            q_ready: client.empty(block_cap * cfg.q_dim() * 4),
            noise_kv: client.empty(block_cap * 2 * kv_dim * 4),
            attn_out: client.empty(block_cap * cfg.q_dim() * 4),
            o_out: client.empty(block_cap * h * 4),
            mlp_gate_up: client.empty(block_cap * 2 * cfg.intermediate_size * 4),
            mlp_act: client.empty(block_cap * cfg.intermediate_size * 4),
            draft_hidden: client.empty(draft_cap * h * 4),
            draft_h_proj: client.empty(draft_cap * rank * 4),
            draft_logits: client.empty(draft_cap * cfg.vocab_size * 4),
            topk_vals: client.empty(draft_cap * topk_chunks * top_k * 4),
            topk_ids: client.empty(draft_cap * topk_chunks * top_k * 4),
            block_cap,
            draft_cap,
            topk_chunks,
            top_k,
        };

        let rope = RopeTable::new(cfg.head_dim, cfg.rope_theta);
        Ok(Self {
            config: cfg,
            client,
            rope,
            fc,
            hidden_norm,
            layers,
            final_norm,
            selector_proj,
            selector,
            k_cache,
            v_cache,
            kv_cache_elems,
            ring_cap,
            slots: vec![SlotState::default(); slots],
            scratch,
            mask_embedding: None,
            prefixes: VecDeque::new(),
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    fn make_step(&self, count: usize, capacity: usize) -> Step {
        let words = [count as u32, 1u32, count as u32, count as u32];
        let header = self.client.create_from_slice(bytemuck::cast_slice(&words));
        debug_assert_eq!(words.len(), HEADER_WORDS);
        Step {
            header,
            rows: self.scratch.dummy.clone(),
            segments: self.scratch.dummy.clone(),
            outputs: self.scratch.dummy.clone(),
            max_rows: capacity,
            max_segments: 1,
            max_outputs: capacity,
        }
    }

    fn layer_offset(&self, slot: usize, layer: usize) -> usize {
        (slot * self.config.num_hidden_layers + layer) * self.ring_cap * self.config.kv_dim()
    }

    /// Ingest `count` rows `[row_start .. row_start + count)` directly from `BlockEngine`'s GPU
    /// `watched` buffer into `slot`'s draft KV cache at `[pos_start .. pos_start + count)`.
    #[allow(clippy::too_many_arguments)]
    fn ingest_watched_device(
        &mut self,
        slot: usize,
        pos_start: usize,
        watched: &Handle,
        num_layers: usize,
        max_rows: usize,
        row_start: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let st = &mut self.slots[slot];
        if st.cached_end.is_none() || st.cached_end != Some(pos_start) {
            st.valid_start = pos_start;
            st.cached_end = Some(pos_start);
        }

        let h = self.config.hidden_size;
        let kv_heads = self.config.num_key_value_heads;
        let d = self.config.head_dim;
        let eps = self.config.rms_norm_eps;

        let mut done = 0usize;
        while done < count {
            let chunk = (count - done).min(CTX_CHUNK);
            let cap = chunk.next_power_of_two();
            concat_watched(
                &self.client,
                watched,
                &self.scratch.ctx_concat,
                num_layers,
                max_rows,
                h,
                row_start + done,
                chunk,
            );
            let step = self.make_step(chunk, cap);
            let rc = step.count(ROWS, cap);
            self.fc.run(
                &self.client,
                &self.scratch.ctx_concat,
                &self.scratch.ctx_hidden,
                &rc,
            );
            rms_norm(
                &self.client,
                &step,
                cap,
                &self.hidden_norm,
                eps,
                &self.scratch.ctx_hidden,
                h,
            );

            let angles = self.rope.angles(pos_start + done, chunk);
            let rope_h = self.client.create_from_slice(bytemuck::cast_slice(&angles));
            for (l, layer) in self.layers.iter().enumerate() {
                layer.kv_proj.run(
                    &self.client,
                    &self.scratch.ctx_hidden,
                    &self.scratch.ctx_kv,
                    &rc,
                );
                store_kv_ring(
                    &self.client,
                    &self.scratch.ctx_kv,
                    &layer.k_norm,
                    &rope_h,
                    &self.k_cache,
                    &self.v_cache,
                    self.kv_cache_elems,
                    chunk,
                    kv_heads,
                    d,
                    eps,
                    pos_start + done,
                    self.ring_cap,
                    self.layer_offset(slot, l),
                );
            }
            done += chunk;
        }
        self.slots[slot].cached_end = Some(pos_start + count);
    }

    /// Host-provided context ingestion (for direct GPU-vs-CPU parity tests without `BlockEngine`).
    pub fn ingest_context_host(
        &mut self,
        slot: usize,
        pos_start: usize,
        target_hidden_concat: &[f32],
    ) {
        let h = self.config.hidden_size;
        let concat_w = self.config.target_layer_ids.len() * h;
        let count = target_hidden_concat.len() / concat_w;
        if count == 0 {
            return;
        }
        let st = &mut self.slots[slot];
        if st.cached_end.is_none() || st.cached_end != Some(pos_start) {
            st.valid_start = pos_start;
            st.cached_end = Some(pos_start);
        }

        let kv_heads = self.config.num_key_value_heads;
        let d = self.config.head_dim;
        let eps = self.config.rms_norm_eps;

        let mut done = 0usize;
        while done < count {
            let chunk = (count - done).min(CTX_CHUNK);
            let cap = chunk.next_power_of_two();
            let src = &target_hidden_concat[done * concat_w..(done + chunk) * concat_w];
            let src_h = self.client.create_from_slice(bytemuck::cast_slice(src));
            copy_range(
                &self.client,
                (&src_h, chunk * concat_w, 0),
                (&self.scratch.ctx_concat, CTX_CHUNK * concat_w, 0),
                chunk * concat_w,
            );
            let step = self.make_step(chunk, cap);
            let rc = step.count(ROWS, cap);
            self.fc.run(
                &self.client,
                &self.scratch.ctx_concat,
                &self.scratch.ctx_hidden,
                &rc,
            );
            rms_norm(
                &self.client,
                &step,
                cap,
                &self.hidden_norm,
                eps,
                &self.scratch.ctx_hidden,
                h,
            );

            let angles = self.rope.angles(pos_start + done, chunk);
            let rope_h = self.client.create_from_slice(bytemuck::cast_slice(&angles));
            for (l, layer) in self.layers.iter().enumerate() {
                layer.kv_proj.run(
                    &self.client,
                    &self.scratch.ctx_hidden,
                    &self.scratch.ctx_kv,
                    &rc,
                );
                store_kv_ring(
                    &self.client,
                    &self.scratch.ctx_kv,
                    &layer.k_norm,
                    &rope_h,
                    &self.k_cache,
                    &self.v_cache,
                    self.kv_cache_elems,
                    chunk,
                    kv_heads,
                    d,
                    eps,
                    pos_start + done,
                    self.ring_cap,
                    self.layer_offset(slot, l),
                );
            }
            done += chunk;
        }
        self.slots[slot].cached_end = Some(pos_start + count);
    }

    /// Run the 5-layer DFlash-2 forward pass on GPU for `noise_embeddings` (`[verify_size, H]`)
    /// and copy normalized draft hidden states `[1..verify_size)` into `self.scratch.draft_hidden`.
    fn run_noise_block_device(
        &mut self,
        slot: usize,
        start: usize,
        noise_embeddings: &[f32],
    ) -> usize {
        let h = self.config.hidden_size;
        let verify_size = noise_embeddings.len() / h;
        let cap = verify_size.next_power_of_two();
        let heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let d = self.config.head_dim;
        let eps = self.config.rms_norm_eps;
        let valid_start = self.slots[slot].valid_start;

        let src_h = self
            .client
            .create_from_slice(bytemuck::cast_slice(noise_embeddings));
        copy_range(
            &self.client,
            (&src_h, verify_size * h, 0),
            (&self.scratch.noise_hidden, cap * h, 0),
            verify_size * h,
        );

        let angles = self.rope.angles(start, verify_size);
        let rope_h = self.client.create_from_slice(bytemuck::cast_slice(&angles));
        let step = self.make_step(verify_size, cap);
        let rc = step.count(ROWS, cap);

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Attention block
            copy_range(
                &self.client,
                (&self.scratch.noise_hidden, cap * h, 0),
                (&self.scratch.normed, cap * h, 0),
                verify_size * h,
            );
            rms_norm(
                &self.client,
                &step,
                cap,
                &layer.input_norm,
                eps,
                &self.scratch.normed,
                h,
            );
            let attn_in = if let Some(conv) = &layer.attn_conv {
                conv.kernel_proj.run(
                    &self.client,
                    &self.scratch.normed,
                    &self.scratch.dyn_buf,
                    &rc,
                );
                grouped_dynamic_conv(
                    &self.client,
                    &self.scratch.normed,
                    &self.scratch.dyn_buf,
                    &conv.base_kernel,
                    &self.scratch.conv_out,
                    verify_size,
                    h,
                    conv.kernel_size,
                    conv.group_size,
                    0,
                );
                &self.scratch.conv_out
            } else {
                &self.scratch.normed
            };

            layer
                .q_proj
                .run(&self.client, attn_in, &self.scratch.q_raw, &rc);
            norm_rope_q(
                &self.client,
                &self.scratch.q_raw,
                &layer.q_norm,
                &rope_h,
                &self.scratch.q_ready,
                verify_size,
                heads,
                d,
                eps,
            );
            layer
                .kv_proj
                .run(&self.client, attn_in, &self.scratch.noise_kv, &rc);
            store_kv_ring(
                &self.client,
                &self.scratch.noise_kv,
                &layer.k_norm,
                &rope_h,
                &self.k_cache,
                &self.v_cache,
                self.kv_cache_elems,
                verify_size,
                kv_heads,
                d,
                eps,
                start,
                self.ring_cap,
                self.layer_offset(slot, l),
            );
            dflash_attend(
                &self.client,
                &self.scratch.q_ready,
                &self.k_cache,
                &self.v_cache,
                self.kv_cache_elems,
                &self.scratch.attn_out,
                verify_size,
                heads,
                kv_heads,
                d,
                start,
                valid_start,
                self.ring_cap,
                self.layer_offset(slot, l),
                layer.attn_cfg.sliding_window,
                layer.attn_cfg.is_causal,
            );
            layer.o_proj.run(
                &self.client,
                &self.scratch.attn_out,
                &self.scratch.o_out,
                &rc,
            );
            let attn_delta = if let Some(conv) = &layer.attn_conv {
                grouped_dynamic_conv(
                    &self.client,
                    &self.scratch.o_out,
                    &self.scratch.dyn_buf,
                    &conv.base_kernel,
                    &self.scratch.conv_out,
                    verify_size,
                    h,
                    conv.kernel_size,
                    conv.group_size,
                    1,
                );
                &self.scratch.conv_out
            } else {
                &self.scratch.o_out
            };
            add(
                &self.client,
                &step,
                cap,
                attn_delta,
                &self.scratch.noise_hidden,
                h,
            );

            // 2. MLP block
            copy_range(
                &self.client,
                (&self.scratch.noise_hidden, cap * h, 0),
                (&self.scratch.normed, cap * h, 0),
                verify_size * h,
            );
            rms_norm(
                &self.client,
                &step,
                cap,
                &layer.post_attn_norm,
                eps,
                &self.scratch.normed,
                h,
            );
            let mlp_in = if let Some(conv) = &layer.mlp_conv {
                conv.kernel_proj.run(
                    &self.client,
                    &self.scratch.normed,
                    &self.scratch.dyn_buf,
                    &rc,
                );
                grouped_dynamic_conv(
                    &self.client,
                    &self.scratch.normed,
                    &self.scratch.dyn_buf,
                    &conv.base_kernel,
                    &self.scratch.conv_out,
                    verify_size,
                    h,
                    conv.kernel_size,
                    conv.group_size,
                    0,
                );
                &self.scratch.conv_out
            } else {
                &self.scratch.normed
            };
            layer
                .gate_up
                .run(&self.client, mlp_in, &self.scratch.mlp_gate_up, &rc);
            activate(
                &self.client,
                &step,
                cap,
                Activation::Swiglu,
                &self.scratch.mlp_gate_up,
                &self.scratch.mlp_act,
                self.config.intermediate_size,
            );
            layer.down_proj.run(
                &self.client,
                &self.scratch.mlp_act,
                &self.scratch.o_out,
                &rc,
            );
            let mlp_delta = if let Some(conv) = &layer.mlp_conv {
                grouped_dynamic_conv(
                    &self.client,
                    &self.scratch.o_out,
                    &self.scratch.dyn_buf,
                    &conv.base_kernel,
                    &self.scratch.conv_out,
                    verify_size,
                    h,
                    conv.kernel_size,
                    conv.group_size,
                    1,
                );
                &self.scratch.conv_out
            } else {
                &self.scratch.o_out
            };
            add(
                &self.client,
                &step,
                cap,
                mlp_delta,
                &self.scratch.noise_hidden,
                h,
            );
        }

        // Final RMSNorm over all `verify_size` rows.
        rms_norm(
            &self.client,
            &step,
            cap,
            &self.final_norm,
            eps,
            &self.scratch.noise_hidden,
            h,
        );

        // Copy rows [1..verify_size) to offset-0 `draft_hidden` for Vulkan-safe alignment.
        let draft_rows = verify_size - 1;
        copy_range(
            &self.client,
            (&self.scratch.noise_hidden, self.scratch.block_cap * h, h),
            (&self.scratch.draft_hidden, self.scratch.draft_cap * h, 0),
            draft_rows * h,
        );
        draft_rows
    }

    /// Direct single-block forward helper for GPU-vs-CPU parity tests.
    pub fn forward_block_host_io(
        &mut self,
        slot: usize,
        start: usize,
        target_hidden_concat: &[f32],
        noise_embeddings: &[f32],
    ) -> Result<Vec<f32>, RuntimeError> {
        let h = self.config.hidden_size;
        let concat_w = self.config.target_layer_ids.len() * h;
        let ctx_len = target_hidden_concat.len() / concat_w;
        if ctx_len > 0 {
            self.ingest_context_host(slot, start - ctx_len, target_hidden_concat);
        }
        let draft_rows = self.run_noise_block_device(slot, start, noise_embeddings);
        let out_slice = slice_handle(&self.scratch.draft_hidden, 0, draft_rows * h);
        let bytes = self
            .client
            .read_one(out_slice)
            .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
        Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
    }

    fn save_prefix(&mut self, slot: usize, tokens: &[u32]) -> Result<(), RuntimeError> {
        let pos = tokens.len();
        if pos < PAGE_TOKENS || self.prefixes.iter().any(|p| p.tokens == tokens) {
            return Ok(());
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
        let ring_cap = self.ring_cap;

        // Read back the live ring segments for all layers in one batched read_async call.
        let first_rp = start_pos % ring_cap;
        let seg1 = (ring_cap - first_rp).min(max_keep);
        let seg2 = max_keep - seg1;
        let mut reqs = Vec::with_capacity(n_layers * 2 * if seg2 > 0 { 2 } else { 1 });
        for l in 0..n_layers {
            let base = self.layer_offset(slot, l);
            reqs.push(slice_handle(
                &self.k_cache,
                base + first_rp * kv_dim,
                seg1 * kv_dim,
            ));
            if seg2 > 0 {
                reqs.push(slice_handle(&self.k_cache, base, seg2 * kv_dim));
            }
            reqs.push(slice_handle(
                &self.v_cache,
                base + first_rp * kv_dim,
                seg1 * kv_dim,
            ));
            if seg2 > 0 {
                reqs.push(slice_handle(&self.v_cache, base, seg2 * kv_dim));
            }
        }
        let bufs = pollster::block_on(self.client.read_async(reqs))
            .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
        let mut it = bufs.iter();
        let mut kv_f16 = Vec::with_capacity(n_layers * 2 * max_keep * kv_dim);
        for _ in 0..n_layers {
            for _ in 0..2 {
                let b1 = it.next().unwrap();
                for &v in bytemuck::cast_slice::<u8, f32>(b1) {
                    kv_f16.push(f16::from_f32(v).to_bits());
                }
                if seg2 > 0 {
                    let b2 = it.next().unwrap();
                    for &v in bytemuck::cast_slice::<u8, f32>(b2) {
                        kv_f16.push(f16::from_f32(v).to_bits());
                    }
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
        Ok(())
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

        let first_rp = start_pos % ring_cap;
        let seg1 = (ring_cap - first_rp).min(copy_len);
        let seg2 = copy_len - seg1;
        let mut tmp = vec![0.0f32; copy_len * kv_dim];
        for l in 0..n_layers {
            let layer_base = l * 2 * stored_len * kv_dim;
            let dst_base = self.layer_offset(slot, l);
            for (kind, cache) in [(0usize, &self.k_cache), (1usize, &self.v_cache)] {
                let src_base = layer_base + kind * stored_len * kv_dim;
                for (dst, &bits) in tmp
                    .iter_mut()
                    .zip(&cached.kv_f16[src_base..src_base + copy_len * kv_dim])
                {
                    *dst = f16::from_bits(bits).to_f32();
                }
                let h1 = self
                    .client
                    .create_from_slice(bytemuck::cast_slice(&tmp[..seg1 * kv_dim]));
                copy_range(
                    &self.client,
                    (&h1, seg1 * kv_dim, 0),
                    (cache, self.kv_cache_elems, dst_base + first_rp * kv_dim),
                    seg1 * kv_dim,
                );
                if seg2 > 0 {
                    let h2 = self
                        .client
                        .create_from_slice(bytemuck::cast_slice(&tmp[seg1 * kv_dim..]));
                    copy_range(
                        &self.client,
                        (&h2, seg2 * kv_dim, 0),
                        (cache, self.kv_cache_elems, dst_base),
                        seg2 * kv_dim,
                    );
                }
            }
        }
        self.slots[slot] = SlotState {
            valid_start: start_pos,
            cached_end: Some(target_len),
            prefix_saved: true,
        };
        true
    }

    /// Run `lm_head` + `topk_logits` + `hidden_projection` on GPU, then single async readback
    /// into host `CandidateSelector`.
    fn propose_on_device(
        &self,
        executor: &dyn Executor,
        draft_rows: usize,
        anchor_id: u32,
        sampling: Sampling,
        dice: &mut Dice,
    ) -> Result<ProposedBlock, RuntimeError> {
        let cap = draft_rows.next_power_of_two();
        let step = self.make_step(draft_rows, cap);
        let rc = step.count(ROWS, cap);
        let ran = executor.project_lm_head_device(
            &self.scratch.draft_hidden,
            &self.scratch.draft_logits,
            &rc,
        )?;
        if !ran {
            return Err(RuntimeError::Model(
                "DeviceDFlash2 requires a device Executor implementing project_lm_head_device"
                    .into(),
            ));
        }

        let vocab = self.config.vocab_size;
        let mult = self.config.output_multiplier;
        let cap_f = self.config.final_logit_softcapping.unwrap_or(0.0);

        if let (Some(sel_proj), Some(selector)) = (&self.selector_proj, &self.selector) {
            sel_proj.run(
                &self.client,
                &self.scratch.draft_hidden,
                &self.scratch.draft_h_proj,
                &rc,
            );
            topk_logits(
                &self.client,
                &self.scratch.draft_logits,
                &self.scratch.topk_vals,
                &self.scratch.topk_ids,
                draft_rows,
                vocab,
                self.scratch.top_k,
                mult,
                cap_f,
            );

            let topk_elems = draft_rows * self.scratch.topk_chunks * self.scratch.top_k;
            let h_proj_elems = draft_rows * selector.rank();
            let reqs = vec![
                slice_handle(&self.scratch.draft_h_proj, 0, h_proj_elems),
                slice_handle(&self.scratch.topk_vals, 0, topk_elems),
                slice_handle(&self.scratch.topk_ids, 0, topk_elems),
            ];
            let bufs = pollster::block_on(self.client.read_async(reqs))
                .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
            let h_proj: &[f32] = bytemuck::cast_slice(&bufs[0]);
            let c_vals: &[f32] = bytemuck::cast_slice(&bufs[1]);
            let c_ids: &[u32] = bytemuck::cast_slice(&bufs[2]);
            let (topk_vals, topk_ids) = merge_chunk_topk(
                c_vals,
                c_ids,
                draft_rows,
                self.scratch.topk_chunks,
                self.scratch.top_k,
            );
            Ok(selector.select_from_topk(&topk_vals, &topk_ids, h_proj, anchor_id, sampling, dice))
        } else {
            // DFlash-1 fallback (no CandidateSelector).
            let logits_slice = slice_handle(&self.scratch.draft_logits, 0, draft_rows * vocab);
            let bytes = self
                .client
                .read_one(logits_slice)
                .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
            let raw: &[f32] = bytemuck::cast_slice(&bytes);
            let mut tokens = Vec::with_capacity(draft_rows);
            let mut chances = Vec::with_capacity(draft_rows);
            for p in 0..draft_rows {
                let row: Vec<f32> = raw[p * vocab..(p + 1) * vocab]
                    .iter()
                    .map(|&v| {
                        let v = v * mult;
                        if cap_f > 0.0 {
                            (v / cap_f).tanh() * cap_f
                        } else {
                            v
                        }
                    })
                    .collect();
                let (tok, ch) = sampling.draw(&row, dice);
                tokens.push(tok);
                chances.push(ch);
            }
            Ok(ProposedBlock {
                tokens,
                chances,
                candidates: Vec::new(),
                scores: Vec::new(),
            })
        }
    }
}

impl SpeculativeDrafter for DeviceDFlash2 {
    fn name(&self) -> &'static str {
        "dflash2"
    }

    fn reset(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            *s = SlotState::default();
        }
    }

    fn draft(
        &mut self,
        executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        _price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let Some((watched_h, num_layers, max_rows, watched_w)) = executor.watched_device() else {
            return Err(RuntimeError::Model(
                "DeviceDFlash2 requires BlockEngine with watch(target_layer_ids) enabled".into(),
            ));
        };
        let watched_h = watched_h.clone();
        if num_layers != self.config.target_layer_ids.len() || watched_w != self.config.hidden_size
        {
            return Err(RuntimeError::Model(format!(
                "DFlash-2 expected {} watched layers of width {}, got {} layers of width {}",
                self.config.target_layer_ids.len(),
                self.config.hidden_size,
                num_layers,
                watched_w
            )));
        }

        let h = self.config.hidden_size;
        let scale = self.config.input_embedding_scale;
        let mut drafts = Vec::with_capacity(slots.len());

        for s in slots {
            // Restore prompt KV on Radix prefix cache hit if previously cached.
            if self.slots[s.slot].cached_end.is_none() && s.pos > 0 {
                self.try_restore_prefix(s.slot, &s.tokens[..s.pos]);
            }

            // Ingest new context hidden states directly on GPU.
            if !s.rows.is_empty() {
                self.ingest_watched_device(
                    s.slot,
                    s.pos,
                    &watched_h,
                    num_layers,
                    max_rows,
                    s.rows.start,
                    s.rows.len(),
                );
            }

            if s.limit == 0 {
                drafts.push(Draft::default());
                continue;
            }

            let start = s.tokens.len() - 1;
            if !self.slots[s.slot].prefix_saved
                && self.slots[s.slot].valid_start == 0
                && self.slots[s.slot].cached_end == Some(start)
                && start >= PAGE_TOKENS
            {
                self.save_prefix(s.slot, &s.tokens[..start])?;
                self.slots[s.slot].prefix_saved = true;
            }

            let verify_size = (s.limit + 1).min(self.config.block_size);
            if verify_size <= 1 {
                drafts.push(Draft::default());
                continue;
            }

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

            let draft_rows = self.run_noise_block_device(s.slot, start, &noise);
            let mut dice = s.dice.clone();
            let proposed =
                self.propose_on_device(executor, draft_rows, anchor_id, s.sampling, &mut dice)?;
            drafts.push(Draft::from_block(proposed.tokens, proposed.chances));
        }

        Ok(drafts)
    }
}

/// Sub-slice of a 32-bit-word device buffer: `[from_words .. from_words + len_words)`.
fn slice_handle(h: &Handle, from_words: usize, len_words: usize) -> Handle {
    let total_bytes = h.size_in_used();
    let start_bytes = (from_words * 4) as u64;
    let end_bytes = ((from_words + len_words) * 4) as u64;
    let rest_bytes = total_bytes.saturating_sub(end_bytes);
    h.clone().offset_start(start_bytes).offset_end(rest_bytes)
}
