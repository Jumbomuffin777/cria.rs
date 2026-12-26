//! What the scheduler needs from an engine: slots that advance by segments of tokens.
//!
//! [`BatchEngine`] runs all segments of a step at once. [`SequentialExecutor`] runs any other model
//! token by token, so scheduling, prefix reuse and speculation work the same for all of them.

use crate::RuntimeError;
use crate::gpu_engine::{BatchEngine, DraftSegment, GpuEngine, Outputs, Prediction, Segment};
use crate::math::top1_argmax;
use crate::paged_kv::{KvCacheFormat, PageId, PagedKvPool};
use crate::state::DeltaNetLayerState;
use cria_recipes::{AttentionKind, LayerKind};
use std::sync::Arc;

/// Tokens per page of keys and values.
pub const PAGE_TOKENS: usize = 16;

/// Fixed capacities of an executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub slots: usize,
    /// Tokens per step, over all slots.
    pub rows: usize,
    /// Tokens per step that can return logits.
    pub outputs: usize,
    /// Tokens one slot can hold.
    pub context: usize,
    /// Pages of [`PAGE_TOKENS`] tokens shared by all slots.
    pub pages: usize,
    pub drafts: usize,
    pub snapshots: usize,
    pub vocab: usize,
    /// Whether a sequence has state beside its pages. Such a sequence can only resume where a
    /// snapshot was taken.
    pub recurrent: bool,
}

impl Limits {
    /// Whether a step can run these segments.
    pub fn check(&self, segments: &[Segment<'_>]) -> Result<(), RuntimeError> {
        let fail = |why: &str| Err(RuntimeError::Model(why.into()));
        let mut used = vec![false; self.slots];
        if segments.is_empty() || segments.len() > self.slots {
            return fail("a step needs one segment per active slot");
        }
        for s in segments {
            if s.slot >= used.len() || std::mem::replace(&mut used[s.slot], true) {
                return fail("a slot can only have one segment per step");
            }
            if s.tokens.is_empty() || s.pos + s.tokens.len() > self.context {
                return fail("segment outside the context");
            }
            if s.certain == 0
                || s.certain > s.tokens.len()
                || s.tokens.len() - s.certain > self.drafts
                || s.replay > self.drafts
            {
                return fail("invalid draft counts");
            }
            if s.tokens.iter().any(|&t| t as usize >= self.vocab) {
                return fail("token outside vocabulary");
            }
        }
        if segments.iter().map(|s| s.tokens.len()).sum::<usize>() > self.rows {
            return fail("too many tokens for one step");
        }
        Ok(())
    }
}

/// Result of a row that was asked for one.
#[derive(Debug, Clone, PartialEq)]
pub enum Output {
    /// The most likely token, for greedy segments.
    Best(u32),
    Logits(Vec<f32>),
}

/// Where the host spent its time, in seconds since the start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepTimes {
    /// Collecting and uploading embeddings, n-gram rows and tables.
    pub inputs: f64,
    /// Handing kernels to the device.
    pub launch: f64,
    /// Waiting for the picks of layers with absent experts.
    pub picks: f64,
    /// Running absent experts.
    pub experts: f64,
    /// Moving experts to the device.
    pub swaps: f64,
    /// Waiting for logits.
    pub logits: f64,
    /// Passes of the draft layer.
    pub drafts: f64,
}

/// Device memory of an engine, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceMemory {
    pub used: u64,
    /// What the engine took from the device, which includes free room in its pools.
    pub reserved: u64,
}

/// Runs the tokens that a scheduler puts together.
///
/// Slots, pages and snapshots are plain numbers below the [`Limits`]. The scheduler decides which
/// are in use, and an executor never allocates on its own.
pub trait Executor {
    fn limits(&self) -> Limits;

    /// Bytes of one snapshot.
    fn snapshot_bytes(&self) -> usize;

    /// Forget the sequence state of a slot.
    fn clear_slot(&mut self, slot: usize);

    /// Copy the state of a slot. Its last step must not have had drafts.
    fn save_snapshot(&mut self, slot: usize, id: usize);

    fn load_snapshot(&mut self, id: usize, slot: usize);

    /// Let page `index` of a slot refer to pool page `page`.
    fn map_page(&mut self, slot: usize, index: usize, page: PageId);

    /// Page `page` is not used by any slot or cached prefix anymore.
    fn free_page(&mut self, page: PageId);

    /// Advance one segment per slot and return the requested outputs in segment order.
    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError>;

    /// Run the model's own draft layer on rows of the last step or draft pass. See
    /// [`BatchEngine::draft_pass`].
    fn draft_pass(
        &mut self,
        _segments: &[DraftSegment<'_>],
    ) -> Result<Vec<Prediction>, RuntimeError> {
        Err(RuntimeError::Model("the model has no draft layer".into()))
    }

    /// Keep the residual stream behind these layers in every step from now on. Drafters that continue
    /// from hidden states, such as DFlash, need it, and so do comparisons layer by layer.
    fn watch(&mut self, _layers: &[usize]) -> Result<(), RuntimeError> {
        Err(RuntimeError::Model(
            "this engine does not show hidden states".into(),
        ))
    }

    /// The watched streams of the last step: every row of the first layer, then of the next.
    fn watched(&self) -> Result<Vec<Vec<f32>>, RuntimeError> {
        Ok(Vec::new())
    }

    /// Raw unnormalized token embedding vector from `embed_tokens.weight`, as read by DFlash-2.
    fn raw_embedding(&self, _token: u32) -> Result<Vec<f32>, RuntimeError> {
        Err(RuntimeError::Model(
            "this engine does not expose raw embeddings".into(),
        ))
    }

    /// Apply the target model's raw `lm_head` (without output multiplier or logit softcapping)
    /// on the host to one or more flattened hidden vectors.
    fn project_lm_head_host(&self, _hidden: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        Err(RuntimeError::Model(
            "this engine does not expose host lm_head projection".into(),
        ))
    }

    /// Device handle holding watched streams of the last step:
    /// `(handle, num_watched_layers, max_rows, hidden_width)` with layout `[layer, row, hidden]`.
    fn watched_device(&self) -> Option<(&cubecl::server::Handle, usize, usize, usize)> {
        None
    }

    /// Device compute client and stream owned by this executor, when running on GPU.
    /// Companion GPU drafters (such as DFlash-2) must run on this client and stream so
    /// shared handles (`watched_device`, `project_lm_head_device`) stay strictly ordered.
    fn device_stream(
        &self,
    ) -> Option<(
        cubecl::prelude::Client,
        cubecl_environment::stream::StreamId,
    )> {
        None
    }

    /// Apply the target model's raw `lm_head` on device (`x: [capacity, hidden]` ->
    /// `out: [capacity, vocab]`), returning `Ok(true)` if executed on device.
    fn project_lm_head_device(
        &self,
        _x: &cubecl::server::Handle,
        _out: &cubecl::server::Handle,
        _rows: &cria_kernels::batch::gemm::RowCount,
    ) -> Result<bool, RuntimeError> {
        Ok(false)
    }

    /// Stop or resume moving often used experts to the device. The CPU rounds sums differently, so
    /// answers only repeat bit for bit while every expert stays where it is.
    fn keep_experts_in_place(&mut self, _fixed: bool) {}

    /// Time spent so far, if the executor measures it.
    fn times(&self) -> StepTimes {
        StepTimes::default()
    }

    /// Device memory in use, if the executor knows it.
    fn memory(&self) -> Option<DeviceMemory> {
        None
    }
}

impl Executor for BatchEngine {
    fn limits(&self) -> Limits {
        let c = self.config();
        Limits {
            slots: c.slots,
            rows: c.rows,
            outputs: c.outputs,
            context: c.context,
            pages: c.pages,
            drafts: c.drafts,
            snapshots: c.snapshots,
            vocab: self.vocab(),
            recurrent: true,
        }
    }

    fn snapshot_bytes(&self) -> usize {
        self.slot_bytes()
    }

    fn clear_slot(&mut self, slot: usize) {
        BatchEngine::clear_slot(self, slot);
    }

    fn save_snapshot(&mut self, slot: usize, id: usize) {
        BatchEngine::save_snapshot(self, slot, id);
    }

    fn load_snapshot(&mut self, id: usize, slot: usize) {
        BatchEngine::load_snapshot(self, id, slot);
    }

    fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        BatchEngine::map_page(self, slot, index, page);
    }

    /// The pool is one device buffer, so there is nothing to give back.
    fn free_page(&mut self, _page: PageId) {}

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        BatchEngine::step(self, segments)
    }

    fn draft_pass(
        &mut self,
        segments: &[DraftSegment<'_>],
    ) -> Result<Vec<Prediction>, RuntimeError> {
        BatchEngine::draft_pass(self, segments)
    }

    fn keep_experts_in_place(&mut self, fixed: bool) {
        BatchEngine::keep_experts_in_place(self, fixed);
    }

    fn times(&self) -> StepTimes {
        BatchEngine::times(self)
    }

    fn memory(&self) -> Option<DeviceMemory> {
        Some(BatchEngine::memory(self))
    }
}

/// One slot of a [`SequentialExecutor`].
#[derive(Default)]
struct Sequence {
    recurrent: Vec<DeltaNetLayerState>,
    /// State after the certain tokens of the last step, then after each of its drafts.
    drafted: Vec<Vec<DeltaNetLayerState>>,
    /// Page ids per attention layer.
    pages: Vec<Vec<PageId>>,
}

/// Runs segments one token at a time with keys and values in host memory.
pub struct SequentialExecutor {
    engine: Arc<GpuEngine>,
    limits: Limits,
    pool: PagedKvPool,
    layers: usize,
    slots: Vec<Sequence>,
    snapshots: Vec<Vec<DeltaNetLayerState>>,
}

impl SequentialExecutor {
    /// `limits.vocab` and `limits.recurrent` are taken from the model.
    pub fn new(engine: Arc<GpuEngine>, format: KvCacheFormat, limits: Limits) -> Self {
        let model = &engine.model;
        let attention = model.attention.as_ref().expect("model requires attention");
        let layers = (0..model.dimensions.num_layers)
            .filter(|&l| model.layer_pattern.kind_at(l) != LayerKind::DeltaNetMoe)
            .count();
        let limits = Limits {
            vocab: model.dimensions.vocab_size,
            recurrent: layers < model.dimensions.num_layers,
            ..limits
        };
        let pool = PagedKvPool::new(
            PAGE_TOKENS,
            attention.num_kv_heads,
            attention.head_dim,
            attention.kind == AttentionKind::Qsa,
            format,
            limits.pages * layers,
        );
        let mut executor = Self {
            slots: (0..limits.slots).map(|_| Sequence::default()).collect(),
            snapshots: vec![Vec::new(); limits.snapshots],
            engine,
            limits,
            pool,
            layers,
        };
        for slot in 0..limits.slots {
            executor.slots[slot].pages = vec![Vec::new(); layers];
            executor.clear_slot(slot);
        }
        executor
    }
}

impl Executor for SequentialExecutor {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn memory(&self) -> Option<DeviceMemory> {
        Some(self.engine.memory())
    }

    fn snapshot_bytes(&self) -> usize {
        self.engine.model.linear_attention.as_ref().map_or(0, |l| {
            let recurrent = self.engine.model.dimensions.num_layers - self.layers;
            let conv = 2 * l.num_k_heads * l.key_head_dim + l.num_v_heads * l.value_head_dim;
            let matrices = l.num_v_heads * l.key_head_dim * l.value_head_dim;
            recurrent * (matrices + conv * l.conv_kernel) * 4
        })
    }

    fn clear_slot(&mut self, slot: usize) {
        let model = &self.engine.model;
        let sequence = &mut self.slots[slot];
        sequence.drafted.clear();
        sequence.recurrent = match &model.linear_attention {
            Some(l) if self.limits.recurrent => {
                let on_device = model.qwen4.is_some();
                let layers = model.dimensions.num_layers - self.layers;
                (0..layers)
                    .map(|_| DeltaNetLayerState::new(l, on_device))
                    .collect()
            }
            _ => Vec::new(),
        };
    }

    fn save_snapshot(&mut self, slot: usize, id: usize) {
        self.snapshots[id] = self.slots[slot].recurrent.clone();
    }

    fn load_snapshot(&mut self, id: usize, slot: usize) {
        self.slots[slot].drafted.clear();
        self.slots[slot].recurrent = self.snapshots[id].clone();
    }

    fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        for (layer, pages) in self.slots[slot].pages.iter_mut().enumerate() {
            let id = page * self.layers as PageId + layer as PageId;
            self.pool.ensure(id);
            pages.truncate(index);
            assert_eq!(pages.len(), index, "pages are mapped in order");
            pages.push(id);
        }
    }

    fn free_page(&mut self, page: PageId) {
        for layer in 0..self.layers {
            self.pool
                .dec_ref(page * self.layers as PageId + layer as PageId);
        }
    }

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        let mut outputs = Vec::new();
        for s in segments {
            let sequence = &mut self.slots[s.slot];
            if !sequence.drafted.is_empty() {
                sequence.recurrent = sequence.drafted.swap_remove(s.replay);
                sequence.drafted.clear();
            }
            let mut recent = s.previous.to_vec();
            for (i, &token) in s.tokens.iter().enumerate() {
                let out = self.engine.forward_token_paged(
                    token,
                    s.pos + i,
                    &mut recent,
                    &mut sequence.recurrent,
                    &mut sequence.pages,
                    &mut self.pool,
                )?;
                if i + 1 >= s.certain && s.certain < s.tokens.len() {
                    sequence.drafted.push(sequence.recurrent.clone());
                }
                let last = i + 1 == s.tokens.len();
                if s.outputs == Outputs::All || (s.outputs == Outputs::Last && last) {
                    outputs.push(if s.greedy {
                        Output::Best(top1_argmax(&out) as u32)
                    } else {
                        Output::Logits(out)
                    });
                }
            }
        }
        Ok(outputs)
    }
}
