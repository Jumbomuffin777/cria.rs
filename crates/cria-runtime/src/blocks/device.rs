//! Batched steps over the blocks of a model.
//!
//! Every buffer is allocated once, so a step can be recorded and replayed. Slots share one pool of
//! pages for the keys and values of all attention blocks.

use super::linear::{Linear, load_groups, load_heads, load_stack};
use super::lookup::LookupTable;
use super::{
    HyperMix, Mix, Passes, decoder, delta_convolution, embedding, ends, finish_logits,
    norm_factors, normalize, read_weights, speeds, turns,
};
use crate::RuntimeError;
use crate::device_memory::{fixed, held};
use crate::executor::{DeviceMemory, Executor, Limits, Output, StepTimes};
use crate::gpu_engine::{
    BatchConfig, Cleanup, DRAFT_VOCAB, DraftSegment, Outputs, Prediction, Segment, Wanted,
    device_memory,
};
use crate::paged_kv::PageId;
use crate::recording::Recorder;
use cria_kernels::batch::attention::PAGE;
use cria_kernels::batch::moe::{ExpertBuffers, ExpertGeometry, tile_words};
use cria_kernels::batch::pick::{PICK_WORDS, merge, pick};
use cria_kernels::batch::recurrent::{Place, StateBuffer};
use cria_kernels::batch::{
    HEADER_WORDS, OUTPUTS, ROW_WORDS, ROWS, SEGMENT_WORDS, Step, clear_range, copy_range,
};
use cria_kernels::blocks::activate::{Activation, activate};
use cria_kernels::blocks::attention::{AttentionBuffers, Heads, PageShape, PageTable, attention};
use cria_kernels::blocks::delta::{DeltaShape, DeltaWeights, delta_product};
use cria_kernels::blocks::draft::join;
use cria_kernels::blocks::experts::{Choice, ExpertStacks, choose, collect, run_experts};
use cria_kernels::blocks::gate::{Gates, GroupNorm, gate};
use cria_kernels::blocks::hyper::{OwnWeights, Waiting, Weighting};
use cria_kernels::blocks::index::{
    AreaBuffers, AreaShape, IndexBuffers, IndexPages, IndexShape, Pool, keep_keys, pick_keys,
};
use cria_kernels::blocks::latent::{
    FirstRun, HeadMatrices, LatentBuffers, LatentShape, LatentWeights, Picked, Turning, attend,
    head_products, keep, turn,
};
use cria_kernels::blocks::lookup::{TakeWeights, take_up};
use cria_kernels::blocks::loops::{LoopBuffers, add, approach, enter, scale, settle};
use cria_kernels::blocks::mamba::{MambaShape, MambaWeights, mamba};
use cria_kernels::blocks::norm::{layer_norm, rms_norm};
use cria_kernels::blocks::round::{Rounding, round};
use cria_kernels::blocks::stream::{Added, NormWeights, Reading, Stream};
use cria_kernels::blocks::vector::{self, Distant, GroupShape, VectorBuffers, VectorShape};
use cria_ocp::OcpBundle;
use cria_recipes::{Decoder, LookupForm, Mixing, ModelRecipe, Op, Positions, Score, StepOrder};
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

/// Dispatched capacities. Each one is a power of two, so few different step shapes occur. Entries
/// that a step does not use end at once on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    rows: usize,
    /// Zero, or room for all logits a step can return.
    outputs: usize,
    /// Length up to which sequences are searched for tokens to attend to. Zero if every row still sees
    /// all of its sequence.
    reach: usize,
    /// Whether this is a pass of the draft layers.
    draft: bool,
}

/// Rows to work on: those of a step, or of a pass of the draft layers.
#[derive(Clone, Copy)]
struct Track<'a> {
    step: &'a Step,
    stream: &'a Stream,
}

/// Picks the tokens that a block attends to.
struct DeviceIndex {
    shape: IndexShape,
    /// Factors and offsets of the norm of the queries' input, if they have one of their own.
    input_norm: Option<Handle>,
    /// Those of the keys' norm.
    key_norm: Handle,
    /// What makes keys of groups.
    pool: Option<Pool>,
    /// Index of the rotation table for the keys of tokens or groups, if they turn.
    rope: Option<usize>,
    queries: Linear,
    /// Keys and the weights of the heads as one projection.
    keys: Linear,
    /// Where the picks go if later blocks need them. Otherwise they share a buffer with those of other
    /// indexes.
    selected: Option<Handle>,
}

struct DeviceAttention {
    heads: Heads,
    pages: PageShape,
    /// Queries, keys, values and gates as one projection.
    proj: Linear,
    factors: Handle,
    /// Index of the rotation table, for blocks with positions.
    rope: Option<usize>,
    /// Keys and values for each pass of a loop, or one set for all of them.
    caches: Vec<Handle>,
    /// Left out if no sequence can become long enough to need it.
    index: Option<DeviceIndex>,
    out: Linear,
}

/// Tokens that an index picks for a long row, see [`Picked`].
#[derive(Clone)]
struct DevicePicks {
    /// Left out if they are in the common buffer.
    selected: Option<Handle>,
    count: usize,
    size: usize,
    beside: bool,
}

struct DeviceLatent {
    shape: LatentShape,
    /// Layout of the pages of the first run, and of later ones, which need no keys for an index.
    pages: [PageShape; 2],
    /// What the queries are made from, the vector to keep, and gates as one projection.
    proj: Linear,
    queries: Linear,
    weights: LatentWeights,
    /// Index of the rotation table.
    rope: usize,
    /// One for each run.
    caches: Vec<Handle>,
    /// Left out if no sequence can become long enough to need it.
    index: Option<DeviceIndex>,
    /// Picks of its own index, or of the last one.
    picks: Option<DevicePicks>,
    /// Tokens of their own run that rows see in later runs.
    window: usize,
    out: Linear,
}

struct DeviceLookup {
    table: LookupTable,
    /// Embeddings of all rows, and whether a row has any. The host writes both.
    found: Handle,
    present: Handle,
    /// Projections of the embeddings: the value, and a key for each stream.
    inputs: Linear,
    weights: TakeWeights,
}

/// Makes vectors and keys for groups of tokens.
struct DeviceMaker {
    /// What a token adds to its group, and its weights if the group has more tokens.
    parts: Linear,
    norm: Handle,
    keys: Linear,
    /// A one for every channel of a vector, and then the factors of the keys' norm.
    factors: Handle,
    /// Index of the rotation table for the groups' first tokens.
    rope: usize,
}

/// Picks groups, for its block and those behind it.
struct DevicePicker {
    shape: IndexShape,
    queries: Linear,
    heads: Linear,
    /// Areas, and whether this index chooses them.
    areas: Option<(AreaShape, bool)>,
}

/// Groups that a block reads. The last block that makes some keeps them in its own pages.
#[derive(Clone)]
struct DeviceGroups {
    shape: GroupShape,
    cache: Handle,
    /// How many the last index has picked for a long row.
    picks: usize,
}

struct DeviceVector {
    shape: VectorShape,
    pages: PageShape,
    /// What the queries are made from, and the vector to keep, as one projection. Then the factors of both
    /// norms.
    proj: Linear,
    factors: Handle,
    queries: Linear,
    /// Index of the rotation table.
    rope: usize,
    cache: Handle,
    maker: Option<DeviceMaker>,
    picker: Option<DevicePicker>,
    groups: Option<DeviceGroups>,
    sinks: Handle,
    out_down: HeadMatrices,
    out_up: Linear,
}

struct DeviceDelta {
    shape: DeltaShape,
    weights: DeltaWeights,
    /// Gates, queries, keys, values, decays and update strengths as one projection.
    inputs: Linear,
    norm: GroupNorm,
    out: Linear,
    /// Where the state is, for each pass of a loop.
    places: Vec<Place>,
}

struct DeviceMamba {
    shape: MambaShape,
    weights: MambaWeights,
    inputs: Linear,
    norm: GroupNorm,
    out: Linear,
    places: Vec<Place>,
}

struct DeviceMlp {
    activation: Activation,
    hidden: usize,
    inputs: Linear,
    down: Linear,
}

struct DeviceMoe {
    router: Linear,
    choice: Choice,
    stacks: ExpertStacks,
    shared: Option<DeviceMlp>,
    /// Matrices to and from the channels of the experts, and the norm of their sum if there is one.
    latent: Option<([Linear; 2], Option<NormWeights>)>,
}

#[allow(clippy::large_enum_variant)]
enum DeviceOp {
    Attention(DeviceAttention),
    Delta(DeviceDelta),
    Latent(DeviceLatent),
    Lookup(DeviceLookup),
    Mamba(DeviceMamba),
    Mlp(DeviceMlp),
    Moe(DeviceMoe),
    Vector(DeviceVector),
}

impl DeviceOp {
    /// Whether later steps depend on this block, so it runs even if nothing reads its output.
    fn has_state(&self) -> bool {
        matches!(
            self,
            Self::Attention(_)
                | Self::Delta(_)
                | Self::Latent(_)
                | Self::Mamba(_)
                | Self::Vector(_)
        )
    }
}

/// Changes the input of a block a little, depending on the pass.
struct Adapter {
    down: Linear,
    gates: Vec<Handle>,
    up: Linear,
}

struct DeviceBlock {
    /// One per pass, if the block knows which one it is in. A lookup reads and writes the streams itself,
    /// so it has none.
    norms: Vec<NormWeights>,
    output_norm: Option<NormWeights>,
    /// Factors of the output, for each pass that the block knows.
    gains: Vec<Handle>,
    adapter: Option<Adapter>,
    /// How the block writes to several streams, if its weights are fixed.
    mix: Option<Handle>,
    /// Norm of what the router and the experts read before the block in front of this one writes.
    early: Option<NormWeights>,
    op: DeviceOp,
}

impl DeviceBlock {
    fn norm(&self, pass: usize) -> Option<&NormWeights> {
        self.norms.get(pass).or(self.norms.first())
    }
}

/// Layers that run several times.
struct DeviceLoop {
    /// Blocks inside the loop.
    blocks: Range<usize>,
    /// How each pass begins and ends, see [`enter`] and [`settle`].
    entries: Vec<Handle>,
    steps: Vec<Handle>,
    eps: f32,
    update: Linear,
    buffers: LoopBuffers,
}

/// Layers that run several times without being told.
struct DeviceCycles {
    /// Blocks inside the cycles.
    blocks: Range<usize>,
    /// How far the state moves in each run, see [`approach`].
    gates: Vec<Handle>,
    eps: f32,
    /// What the current run started from.
    input: Handle,
}

/// Layers that guess tokens. Their blocks follow those of the model.
struct DeviceDraft {
    blocks: Range<usize>,
    step: Step,
    stream: Stream,
    /// The row of the last step or pass that each row continues.
    sources: Handle,
    /// Factors and epsilon of the norm of embeddings, which the host applies.
    embed_norm: (Vec<f32>, f32),
    tokens: Handle,
    state_norm: NormWeights,
    joined: Handle,
    inputs: Linear,
    norm: NormWeights,
    /// Hidden states of all rows of the last step or pass.
    states: Handle,
    /// The first rows of the output matrix, if it has more than guesses are chosen from.
    head: Option<Linear>,
}

/// Row buffers. Blocks run one after another, so they share them.
struct Buffers {
    proj: Handle,
    /// Prepared queries, or what a recurrence puts out before its gates. Latent attention leaves its
    /// values here.
    query: Handle,
    mixed: Handle,
    delta: Handle,
    /// Output of the expert that every token uses.
    shared: Handle,
    /// Inside of an adapter, the input and then the sum of experts with fewer channels, or what the
    /// queries of latent attention are made from.
    latent: Handle,
    /// What a block reads before the one in front of it writes.
    early: Handle,
    experts: Option<ExpertBuffers>,
    index: Option<IndexBuffers>,
    areas: Option<AreaBuffers>,
    logits: Handle,
    picks: Handle,
}

/// Rotations of all rows for the same positions and head size.
struct Rope {
    /// Angle per token of each pair of channels.
    speeds: Vec<f64>,
    /// Size of the groups whose first token gives the position, or one.
    group: usize,
    table: Handle,
}

impl Rope {
    fn angles(&self, pos: usize) -> impl Iterator<Item = f32> {
        turns(&self.speeds, pos / self.group * self.group)
    }
}

/// Runs batched steps over a fixed number of slots on one device.
pub struct BlockEngine {
    /// Dropped before the buffers that the recordings refer to.
    recorder: Recorder<Shape>,
    client: Client,
    stream_id: StreamId,
    model: ModelRecipe,
    config: BatchConfig,
    bundle: Arc<OcpBundle>,
    /// Blocks of the model, and then those of the draft layers.
    blocks: Vec<DeviceBlock>,
    main: usize,
    repeated: Option<DeviceLoop>,
    cycles: Option<DeviceCycles>,
    draft: Option<DeviceDraft>,
    /// Fewest tokens that an index picks.
    fewest_picks: usize,
    /// Most tokens that a lookup reads, the current one included.
    looks_back: usize,
    final_norm: NormWeights,
    head: Linear,
    step: Step,
    stream: Stream,
    buffers: Buffers,
    ropes: Vec<Rope>,
    /// State of the recurrent blocks of all slots, and `stride` values of it per slot.
    state: StateBuffer,
    stride: usize,
    snapshots: Handle,
    table: PageTable,
    ids: Vec<u32>,
    ids_changed: bool,
    /// Blocks behind which the streams are kept, with room for all rows: `[blocks, rows, streams]`.
    watched: Option<(Vec<usize>, Handle)>,
    /// Rows of the last step.
    active: usize,
    /// Device memory of all buffers, without weights.
    bytes: usize,
    times: StepTimes,
    /// Stays last, so that all buffers above are gone when it is dropped.
    _cleanup: Cleanup,
}

fn floats(c: &Client, values: &[f32]) -> Handle {
    c.create_from_slice(bytemuck::cast_slice(values))
}

fn activation(a: cria_recipes::Activation, limit: Option<f64>) -> Activation {
    use cria_recipes::Activation as Recipe;
    match (a, limit) {
        (Recipe::Swiglu, None) => Activation::Swiglu,
        (Recipe::SquaredRelu, None) => Activation::SquaredRelu,
        (Recipe::Swiglu, Some(limit)) => Activation::CutSwiglu {
            limit: limit as f32,
        },
        (Recipe::SquaredRelu, Some(limit)) => Activation::BentRelu {
            limit: limit as f32,
        },
    }
}

/// The weights of streams that weight themselves. `first` tells that there is no block in front.
fn own_weights(c: &Client, mix: &HyperMix, first: bool) -> OwnWeights {
    let most = [1.0, mix.magnitude, 1.0];
    let terms = mix.bias.iter().enumerate();
    let terms = terms.flat_map(|(i, bias)| {
        let kind = (i / mix.count).min(mix.scale.len() - 1);
        [mix.scale[kind], *bias, most[kind]]
    });
    let matrix: Vec<f32> = mix.matrix.iter().copied().chain(terms).collect();
    OwnWeights {
        matrix: floats(c, &matrix),
        kind: match mix.rounds {
            Some(rounds) => Weighting::Balanced { rounds, first },
            None if mix.scale.len() > 1 => Weighting::Both,
            None => Weighting::Read,
        },
        least: mix.least,
        eps: mix.eps,
    }
}

fn load_mlp(
    c: &Client,
    bundle: &OcpBundle,
    prefix: &str,
    activation: Activation,
    hidden: usize,
) -> Result<DeviceMlp, RuntimeError> {
    let name = |part: &str| format!("{prefix}.{part}_proj.weight");
    let inputs = match activation.inputs() {
        2 => vec![name("gate"), name("up")],
        _ => vec![name("up")],
    };
    Ok(DeviceMlp {
        activation,
        hidden,
        inputs: Linear::load(c, bundle, &inputs)?,
        down: Linear::load(c, bundle, &[name("down")])?,
    })
}

/// A few rows share too little to pay for the grouping.
fn expert_geometry(rows: usize) -> ExpertGeometry {
    ExpertGeometry {
        grouped: rows >= 8,
        run: 2,
    }
}

impl BlockEngine {
    /// Load `bundle` and allocate the buffers for steps of `config`.
    pub fn new(
        bundle: Arc<OcpBundle>,
        mut client: Client,
        config: BatchConfig,
    ) -> Result<Self, RuntimeError> {
        let model = &bundle.manifest.model_recipe;
        let d = decoder(model)?;
        if config.slots == 0
            || config.rows == 0
            || config.outputs == 0
            || config.context == 0
            || config.context > model.dimensions.max_position_embeddings
            || (config.draft_layer && (d.draft.is_none() || config.outputs < config.slots))
        {
            return Err(RuntimeError::Model("invalid batch configuration".into()));
        }
        crate::recording::ignore_other_recordings();
        // SAFETY: all work of a device goes through one queue, so a stream keeps its order no matter
        // which thread submits.
        let stream = StreamId::allocate();
        unsafe { client.set_stream(stream) };
        let c = client.clone();
        fixed(&[client], stream, move || {
            Self::load(bundle, c, stream, config)
        })
    }

    fn load(
        bundle: Arc<OcpBundle>,
        c: Client,
        stream_id: StreamId,
        config: BatchConfig,
    ) -> Result<Self, RuntimeError> {
        let model = bundle.manifest.model_recipe.clone();
        let d = decoder(&model)?;
        let h = model.dimensions.hidden_size;
        let outputs = config.outputs.next_power_of_two();
        let rows = config.rows.next_power_of_two().max(outputs);
        let allocated = Cell::new(0);
        let room = |n: usize| {
            allocated.set(allocated.get() + n * 4);
            c.empty(n * 4)
        };
        let norm = |name: String, norm: &cria_recipes::Norm, n: usize| {
            Ok::<_, RuntimeError>(NormWeights {
                mix: None,
                factors: floats(&c, &norm_factors(&bundle, &name, norm, n)?),
                shift: None,
                eps: norm.eps as f32,
            })
        };
        // How a block or the end of the model reads several streams
        let reading = |mix: &Mix, first: bool| match mix {
            Mix::Fixed(mix) => Reading::Fixed(floats(&c, &mix.read)),
            Mix::Hyper(mix) => Reading::Own(own_weights(&c, mix, first)),
        };
        let passes = d.loops.as_ref().map(|l| Passes::load(&bundle, l));
        let passes = passes.transpose()?;

        let mut ropes: Vec<Rope> = Vec::new();
        let plain = |theta: f64| Positions { theta, yarn: None };
        let mut rope = |positions: Positions, dim: usize, group: usize| {
            let speeds = speeds(&positions, dim);
            let same = |r: &Rope| r.speeds == speeds && r.group == group;
            ropes.iter().position(same).unwrap_or_else(|| {
                let table = room(rows * dim);
                ropes.push(Rope {
                    speeds,
                    group,
                    table,
                });
                ropes.len() - 1
            })
        };
        let mut blocks = Vec::new();
        let (mut proj, mut query, mut mixed) = (1, 1, 1);
        // Picks per row, and hidden channels and outputs of all picks of a row.
        let (mut picks, mut hidden, mut picked) = (0, 0, 0);
        let mut latent = d.loops.as_ref().map_or(0, |l| l.adapter);
        let mut early_reads = false;
        // Largest sizes of the indexes: channels of the queries, columns of keys and weights, picks.
        let mut indexed: Option<(usize, usize, usize)> = None;
        let mut fewest_picks = usize::MAX;
        // Most areas of a row, and most that are kept.
        let mut areas: Option<(usize, usize)> = None;
        let mut groups: Option<DeviceGroups> = None;
        let mut last_picks: Option<DevicePicks> = None;
        let mut looks_back = 0;
        let mut stride = 0;
        let main = d.sequence(model.dimensions.num_layers);
        let main = main.map(|(l, block)| (Some(l), Decoder::prefix(l, block), block));
        // Without a draft layer in the plan, its weights stay on the disk.
        let draft = config.draft_layer.then(|| d.draft_sequence());
        let draft = draft.into_iter().flatten();
        let draft = draft.map(|(l, block)| (None, Decoder::draft_prefix(l, block), block));
        for (layer, prefix, block) in main.chain(draft) {
            let runs = layer.map_or(1, |layer| d.passes(layer));
            // The state of every pass follows that of the last one. `stride` is not known yet.
            let mut places = |matrices: usize, windows: usize| -> Vec<Place> {
                let place = |_| {
                    let place = Place {
                        stride: 0,
                        matrices: stride,
                        windows: stride + matrices,
                    };
                    stride += matrices + windows;
                    place
                };
                (0..runs).map(place).collect()
            };
            let linear = |names: &[&str]| {
                let names: Vec<_> = names
                    .iter()
                    .map(|n| format!("{prefix}.{n}_proj.weight"))
                    .collect();
                Linear::load(&c, &bundle, &names)
            };
            let op = match &block.op {
                Op::Attention(a) => {
                    let dim = a.head_dim;
                    let heads = Heads {
                        heads: a.heads,
                        kv_heads: a.kv_heads,
                        dim,
                        window: a.window,
                        rotary: a.rope_theta.is_some(),
                        norm: a.head_norm.map(|n| n.eps as f32),
                        query_scale: a.query_scale as f32,
                        gate: a.gate,
                    };
                    if !heads.supports(config.format) {
                        return Err(RuntimeError::Model(format!(
                            "heads of {dim} channels cannot be cached as {:?}",
                            config.format
                        )));
                    }
                    let names: &[&str] = if a.gate {
                        &["q", "k", "v", "gate"]
                    } else {
                        &["q", "k", "v"]
                    };
                    let mut factors = Vec::new();
                    for name in ["q_norm", "k_norm"] {
                        let name = format!("{prefix}.{name}.weight");
                        match &a.head_norm {
                            Some(norm) => factors.extend(norm_factors(&bundle, &name, norm, dim)?),
                            None => factors.resize(factors.len() + dim, 1.0),
                        }
                    }
                    let rope = a.rope_theta.map(|theta| rope(plain(theta), dim, 1));
                    // Shorter sequences are never searched.
                    let index = a.index.filter(|i| config.context > i.picks);
                    let index = index.map(|i| {
                        let shape = IndexShape {
                            heads: i.heads,
                            dim: i.dim,
                            picks: i.picks,
                            group: 1,
                            complete: true,
                            eps: i.eps as f32,
                            centered: true,
                            rounded: i.rounded,
                            rotary: 0,
                        };
                        if !shape.is_supported() {
                            return Err(RuntimeError::Model(format!(
                                "{prefix}.index has sizes that the kernels cannot divide"
                            )));
                        }
                        let (q, k, n) = indexed.unwrap_or_default();
                        let q = q.max(shape.queries());
                        indexed = Some((q, k.max(shape.columns()), n.max(shape.picks)));
                        fewest_picks = fewest_picks.min(shape.picks);
                        let norm = |name: &str| {
                            let read = |part: &str| {
                                bundle.dequantize(&format!("{prefix}.index.{name}.{part}"))
                            };
                            let values = [read("weight")?, read("bias")?].concat();
                            Ok::<_, RuntimeError>(floats(&c, &values))
                        };
                        Ok(DeviceIndex {
                            shape,
                            input_norm: Some(norm("q_norm")?),
                            key_norm: norm("k_norm")?,
                            pool: None,
                            rope: None,
                            queries: linear(&["index.q"])?,
                            keys: linear(&["index.k", "index.head"])?,
                            selected: None,
                        })
                    });
                    let index = index.transpose()?;
                    let pages =
                        PageShape::new(&heads, config.format, index.as_ref().map(|i| &i.shape));
                    proj = proj.max(heads.columns());
                    query = query.max(heads.queries());
                    mixed = mixed.max(heads.queries());
                    let shared = d.loops.as_ref().is_some_and(|l| l.share_keys);
                    let caches = if shared { 1 } else { runs };
                    DeviceOp::Attention(DeviceAttention {
                        heads,
                        pages,
                        proj: linear(names)?,
                        factors: floats(&c, &factors),
                        rope,
                        caches: (0..caches)
                            .map(|_| room(config.pages * pages.words))
                            .collect(),
                        index,
                        out: linear(&["o"])?,
                    })
                }
                Op::DeltaProduct(p) => {
                    let shape = DeltaShape {
                        key_heads: p.key_heads,
                        value_heads: p.value_heads,
                        key_dim: p.key_dim,
                        value_dim: p.value_dim,
                        steps: p.steps,
                        taps: p.kernel,
                        heads_first: p.order == StepOrder::HeadsFirst,
                        most_fading: p.floor.map(|floor| -floor as f32),
                    };
                    if !shape.is_supported() {
                        return Err(RuntimeError::Model(format!(
                            "{prefix} has sizes that the kernels cannot divide"
                        )));
                    }
                    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
                    let (rates, offsets) = (read("A_log")?, read("dt_bias")?);
                    let heads = rates.iter().zip(&offsets);
                    let heads: Vec<f32> = heads.flat_map(|(r, o)| [r.exp(), *o]).collect();
                    proj = proj.max(shape.columns());
                    query = query.max(shape.values());
                    mixed = mixed.max(shape.values());
                    DeviceOp::Delta(DeviceDelta {
                        shape,
                        weights: DeltaWeights {
                            conv: floats(&c, &delta_convolution(&bundle, &prefix, p)?),
                            heads: floats(&c, &heads),
                        },
                        inputs: linear(&["z", "q", "k", "v", "a", "b"])?,
                        norm: GroupNorm {
                            factors: floats(&c, &read("norm.weight")?),
                            eps: p.eps as f32,
                            n: shape.values(),
                            size: shape.values() / shape.key_heads,
                        },
                        out: linear(&["out"])?,
                        places: places(shape.matrices(), shape.windows(config.drafts)),
                    })
                }
                Op::LatentAttention(a) => {
                    let shape = LatentShape {
                        heads: a.heads,
                        plain: a.plain,
                        rotary: a.rotary,
                        value: a.value,
                        latent: a.latent,
                        source: a.query_latent,
                        eps: a.eps as f32,
                        window: a.window,
                        sink: a.sink,
                        gate: a.gate,
                    };
                    if !shape.supports(config.format) {
                        return Err(RuntimeError::Model(format!(
                            "{prefix} cannot keep its vectors as {:?}",
                            config.format
                        )));
                    }
                    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
                    // Shorter sequences are never searched.
                    let index = a.index.filter(|i| config.context > i.picks);
                    let index = index.map(|i| {
                        let tokens = i.group == 1;
                        let shape = IndexShape {
                            heads: i.heads,
                            dim: i.dim,
                            // The row's own group is always in sight.
                            picks: i.picks / i.group - usize::from(!tokens),
                            group: i.group,
                            complete: tokens,
                            eps: i.eps as f32,
                            centered: tokens,
                            rounded: false,
                            rotary: if tokens { a.rotary } else { 0 },
                        };
                        if !shape.is_supported() {
                            return Err(RuntimeError::Model(format!(
                                "{prefix}.index has sizes that the kernels cannot divide"
                            )));
                        }
                        // Blocks behind this one may see the picked tokens as well.
                        let selected = tokens.then(|| room(rows * shape.picks));
                        let common = if tokens { 1 } else { shape.picks };
                        let (q, k, n) = indexed.unwrap_or_default();
                        let q = q.max(shape.queries());
                        indexed = Some((q, k.max(shape.columns()), n.max(common)));
                        fewest_picks = fewest_picks.min(i.picks);
                        let mut key_norm = read("index.k_norm.weight")?;
                        let pool = if tokens {
                            key_norm.extend(read("index.k_norm.bias")?);
                            None
                        } else {
                            key_norm.resize(2 * i.dim, 0.0);
                            let parts = [
                                "value_proj.weight",
                                "gate_proj.weight",
                                "places",
                                "norm.weight",
                            ];
                            let parts = parts.map(|part| read(&format!("index.pool.{part}")));
                            let parts = parts.into_iter().collect::<Result<Vec<_>, _>>()?;
                            Some(Pool {
                                weights: floats(&c, &parts.concat()),
                                rotary: a.rotary,
                                eps: i.eps as f32,
                            })
                        };
                        Ok(DeviceIndex {
                            shape,
                            input_norm: None,
                            key_norm: floats(&c, &key_norm),
                            pool,
                            rope: Some(rope(plain(a.rope_theta), a.rotary, i.group)),
                            queries: linear(&["index.q"])?,
                            keys: linear(&["index.k", "index.head"])?,
                            selected,
                        })
                    });
                    let index = index.transpose()?;
                    let own = index.as_ref().map(|i| DevicePicks {
                        selected: i.selected.clone(),
                        count: i.shape.picks,
                        size: i.shape.group,
                        beside: !i.shape.complete,
                    });
                    if a.index.is_some_and(|i| i.group == 1) {
                        last_picks = own.clone();
                    }
                    let picks = if a.follows { last_picks.clone() } else { own };
                    let pages = [index.as_ref().map(|i| &i.shape), None];
                    let pages = pages.map(|index| shape.pages(config.format, index));
                    let cache = |run: usize| room(config.pages * pages[run.min(1)].words);
                    proj = proj.max(shape.columns());
                    // Values take the place of the queries.
                    query = query.max(shape.queries()).max(shape.values());
                    mixed = mixed.max(shape.latents());
                    latent = latent.max(shape.source);
                    let gate: &[&str] = if a.gate { &["gate"] } else { &[] };
                    let name = format!("{prefix}.kv_up_proj.weight");
                    let [queries, values] = load_heads(&c, &bundle, &name, a.plain, a.value)?;
                    let sinks = if a.sink { read("sink")? } else { vec![0.0] };
                    DeviceOp::Latent(DeviceLatent {
                        shape,
                        pages,
                        proj: linear(&[&["q_down", "kv_down"], gate].concat())?,
                        queries: linear(&["q_up"])?,
                        weights: LatentWeights {
                            factors: floats(
                                &c,
                                &[read("q_norm.weight")?, read("kv_norm.weight")?].concat(),
                            ),
                            queries,
                            values,
                            sinks: floats(&c, &sinks),
                        },
                        rope: rope(plain(a.rope_theta), a.rotary, 1),
                        caches: (0..runs).map(cache).collect(),
                        index,
                        picks,
                        window: d.cycles.map_or(0, |c| c.window),
                        out: linear(&["o"])?,
                    })
                }
                Op::VectorAttention(a) => {
                    let shape = VectorShape {
                        heads: a.heads,
                        dim: a.dim,
                        rotary: a.rotary,
                        source: a.query_latent,
                        eps: a.eps as f32,
                        window: a.window,
                    };
                    let unknown = || {
                        RuntimeError::Model(format!(
                            "{prefix} has sizes that the kernels cannot divide"
                        ))
                    };
                    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
                    let made = a.groups.filter(|g| g.source).map(|g| {
                        let key = g.index.map_or(0, |i| i.dim);
                        GroupShape::new(&shape, g.size, key)
                    });
                    if !shape.is_supported() || made.is_some_and(|g| !g.is_supported()) {
                        return Err(unknown());
                    }
                    let pages = vector::pages(&shape, made.as_ref());
                    let cache = room(config.pages * pages.words);
                    let maker = made.map(|g| {
                        let parts: &[&str] = if g.size > 1 {
                            &["groups.kv", "groups.gate"]
                        } else {
                            &["groups.kv"]
                        };
                        let mut factors = vec![1.0; a.dim];
                        factors.extend(read("groups.k_norm.weight")?);
                        groups = Some(DeviceGroups {
                            shape: g,
                            cache: cache.clone(),
                            picks: 0,
                        });
                        let maker = DeviceMaker {
                            parts: linear(parts)?,
                            norm: floats(&c, &read("groups.norm.weight")?),
                            keys: linear(&["groups.k"])?,
                            factors: floats(&c, &factors),
                            rope: rope(a.positions, a.rotary, g.size),
                        };
                        mixed = mixed.max(maker.parts.m);
                        Ok::<_, RuntimeError>(maker)
                    });
                    let maker = maker.transpose()?;
                    let picker = a.groups.and_then(|g| g.index.map(|i| (g.size, i)));
                    let picker = picker.map(|(size, i)| {
                        let shape = IndexShape {
                            heads: i.heads,
                            dim: i.dim,
                            picks: i.picks,
                            group: size,
                            complete: true,
                            eps: a.eps as f32,
                            centered: false,
                            rounded: false,
                            rotary: 0,
                        };
                        if !shape.is_supported() {
                            return Err(unknown());
                        }
                        let (q, k, n) = indexed.unwrap_or_default();
                        let q = q.max(shape.queries());
                        indexed = Some((q, k.max(shape.columns()), n.max(shape.picks)));
                        // Up to here, all complete groups are in sight.
                        fewest_picks = fewest_picks.min((i.picks + 1) * size - 1);
                        if let Some(groups) = &mut groups {
                            groups.picks = i.picks;
                        }
                        let own = i.areas.map(|own| {
                            let most = config.context.div_ceil(size).div_ceil(own.size);
                            let (stride, picks) = areas.unwrap_or_default();
                            areas = Some((stride.max(most), picks.max(own.picks)));
                            let shape = AreaShape {
                                size: own.size,
                                picks: own.picks,
                            };
                            (shape, own.source)
                        });
                        Ok(DevicePicker {
                            shape,
                            queries: linear(&["index.q"])?,
                            heads: linear(&["index.head"])?,
                            areas: own,
                        })
                    });
                    let picker = picker.transpose()?;
                    proj = proj.max(shape.columns());
                    query = query.max(shape.queries()).max(a.out_groups * a.out_latent);
                    mixed = mixed.max(shape.queries());
                    latent = latent.max(shape.source);
                    let factors = [read("q_norm.weight")?, read("kv_norm.weight")?].concat();
                    let name = format!("{prefix}.o_down_proj.weight");
                    DeviceOp::Vector(DeviceVector {
                        shape,
                        pages,
                        proj: linear(&["q_down", "kv"])?,
                        factors: floats(&c, &factors),
                        queries: linear(&["q_up"])?,
                        rope: rope(a.positions, a.rotary, 1),
                        cache,
                        maker,
                        picker,
                        groups: a.groups.and_then(|_| groups.clone()),
                        sinks: floats(&c, &read("sink")?),
                        out_down: load_groups(&c, &bundle, &name, a.out_groups)?,
                        out_up: linear(&["o_up"])?,
                    })
                }
                Op::Lookup(l) => {
                    let read = |name: String| bundle.dequantize(&format!("{prefix}.{name}"));
                    let count = d.streams.map_or(1, |s| s.count);
                    let table = LookupTable::load(&bundle, &prefix, l)?;
                    let normed = l.form == LookupForm::Normed;
                    let mut inputs = Vec::new();
                    let (mut bias, mut factors) = (Vec::new(), Vec::new());
                    if normed {
                        inputs.push(format!("{prefix}.value_proj.weight"));
                        bias.extend(read("value_proj.bias".into())?);
                        factors.extend(read("value_factors".into())?);
                        for s in 0..count {
                            inputs.push(format!("{prefix}.key_proj.{s}.weight"));
                            bias.extend(read(format!("key_proj.{s}.bias"))?);
                            factors.extend(read(format!("key_norm.{s}.weight"))?);
                            factors.extend(read(format!("stream_norm.{s}.weight"))?);
                            factors.extend(read(format!("stream_factors.{s}"))?);
                        }
                    } else {
                        inputs.push(format!("{prefix}.kv_proj.weight"));
                        bias.resize((1 + count) * h, 0.0);
                        let keys = read("key_norm.weight".into())?;
                        let streams = read("stream_norm.weight".into())?;
                        factors.resize(h, 1.0);
                        for (key, stream) in keys.chunks_exact(h).zip(streams.chunks_exact(h)) {
                            factors.extend(key);
                            factors.extend(stream);
                            // Nothing is taken up in any case.
                            factors.resize(factors.len() + h, 0.0);
                        }
                    }
                    proj = proj.max((1 + count) * h);
                    looks_back = looks_back.max(table.longest());
                    DeviceOp::Lookup(DeviceLookup {
                        found: room(rows * table.width()),
                        present: room(rows),
                        table,
                        inputs: Linear::load(&c, &bundle, &inputs)?,
                        weights: TakeWeights {
                            bias: floats(&c, &bias),
                            factors: floats(&c, &factors),
                            eps: l.eps as f32,
                            normed,
                        },
                    })
                }
                Op::Mamba2(m) => {
                    let shape = MambaShape {
                        heads: m.heads,
                        dim: m.head_dim,
                        state: m.state,
                        groups: m.groups,
                        taps: m.kernel,
                    };
                    if !shape.is_supported() {
                        return Err(RuntimeError::Model(format!(
                            "{prefix} has sizes that the kernels cannot divide"
                        )));
                    }
                    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
                    let (rates, offsets) = (read("A_log")?, read("dt_bias")?);
                    let skips = read("D")?;
                    let heads = rates.iter().zip(&offsets).zip(&skips);
                    let heads: Vec<f32> = heads.flat_map(|((r, o), s)| [r.exp(), *o, *s]).collect();
                    proj = proj.max(shape.columns());
                    query = query.max(shape.inner());
                    mixed = mixed.max(shape.inner());
                    DeviceOp::Mamba(DeviceMamba {
                        shape,
                        weights: MambaWeights {
                            conv: floats(&c, &read("conv1d.weight")?),
                            bias: floats(&c, &read("conv1d.bias")?),
                            heads: floats(&c, &heads),
                        },
                        inputs: linear(&["in"])?,
                        norm: GroupNorm {
                            factors: floats(&c, &read("norm.weight")?),
                            eps: m.eps as f32,
                            n: shape.inner(),
                            size: shape.inner() / shape.groups,
                        },
                        out: linear(&["out"])?,
                        places: places(shape.vectors(), shape.windows(config.drafts)),
                    })
                }
                Op::Mlp(m) => {
                    let activation = activation(m.activation, m.limit);
                    let mlp = load_mlp(&c, &bundle, &prefix, activation, m.hidden)?;
                    proj = proj.max(mlp.activation.inputs() * m.hidden);
                    mixed = mixed.max(m.hidden);
                    DeviceOp::Mlp(mlp)
                }
                Op::Moe(m) => {
                    let router = format!("{prefix}.gate.weight");
                    let bias = || bundle.dequantize(&format!("{prefix}.gate.bias"));
                    let bias = m.router.bias.then(bias).transpose()?;
                    let activation = activation(m.activation, m.limit);
                    let shared = format!("{prefix}.shared_expert");
                    let load = |n: usize| {
                        let activation = self::activation(m.activation, m.shared_limit);
                        load_mlp(&c, &bundle, &shared, activation, n)
                    };
                    let shared = m.shared.map(load).transpose()?;
                    if let Some(mlp) = &shared {
                        proj = proj.max(mlp.activation.inputs() * mlp.hidden);
                        mixed = mixed.max(mlp.hidden);
                    }
                    proj = proj.max(m.experts);
                    picks = picks.max(m.picks);
                    hidden = hidden.max(m.picks * m.hidden);
                    let channels = m.channels(h);
                    picked = picked.max(m.picks * channels);
                    early_reads |= m.early;
                    let inner = m.latent.map(|l| {
                        latent = latent.max(l.channels);
                        let matrix = |part: &str| {
                            Linear::load(&c, &bundle, &[format!("{prefix}.latent_{part}.weight")])
                        };
                        let norm = |eps: f64| {
                            let name = format!("{prefix}.latent_norm.weight");
                            Ok::<_, RuntimeError>(NormWeights {
                                mix: None,
                                factors: floats(&c, &bundle.dequantize(&name)?),
                                shift: None,
                                eps: eps as f32,
                            })
                        };
                        let matrices = [matrix("down")?, matrix("up")?];
                        Ok::<_, RuntimeError>((matrices, l.eps.map(norm).transpose()?))
                    });
                    let stack = |part: &str| {
                        let name = |e| format!("{prefix}.experts.{e}.{part}_proj.weight");
                        load_stack(&c, &bundle, (0..m.experts).map(name).collect())
                    };
                    let (format, up) = stack("up")?;
                    let (other, down) = stack("down")?;
                    let gated = activation.inputs() == 2;
                    let gate = gated.then(|| stack("gate")).transpose()?;
                    if other != format || gate.as_ref().is_some_and(|g| g.0 != format) {
                        return Err(RuntimeError::Model(format!(
                            "the matrices of {prefix}.experts need the same format"
                        )));
                    }
                    DeviceOp::Moe(DeviceMoe {
                        router: Linear::load(&c, &bundle, &[router])?,
                        choice: Choice {
                            experts: m.experts,
                            picks: m.picks,
                            bias: bias.map(|bias| floats(&c, &bias)),
                            bias_logits: m.router.bias_logits,
                            root_softplus: m.router.score == Score::RootSoftplus,
                            normalize: m.router.normalize,
                            scale: m.router.scale as f32,
                        },
                        stacks: ExpertStacks {
                            format,
                            activation,
                            gate: gate.map(|g| g.1),
                            up,
                            down,
                            count: m.experts,
                            hidden: channels,
                            inner: m.hidden,
                        },
                        shared,
                        latent: inner.transpose()?,
                    })
                }
            };
            let output_norm = block.output_norm.as_ref();
            let conditions = match (&passes, &d.loops, layer) {
                (Some(passes), Some(l), Some(layer)) => passes.conditions(&bundle, l, layer)?,
                _ => Vec::new(),
            };
            // The draft layers have a single stream, and a lookup writes to each one on its own.
            let lookup = matches!(op, DeviceOp::Lookup(_));
            let streams = d.streams.filter(|_| layer.is_some() && !lookup);
            let mix = streams
                .map(|s| Mix::load(&bundle, &prefix, &s))
                .transpose()?;
            let early = match &block.op {
                Op::Moe(m) if m.early => {
                    let mix = streams.map(|_| {
                        let mix = read_weights(&bundle, &format!("{prefix}.early_read_mix"))?;
                        Ok::<_, RuntimeError>(Reading::Fixed(floats(&c, &mix)))
                    });
                    Some(NormWeights {
                        mix: mix.transpose()?,
                        ..norm(format!("{prefix}.early_norm.weight"), &block.norm, h)?
                    })
                }
                _ => None,
            };
            let name = format!("{prefix}.input_norm.weight");
            let mut norms = Vec::new();
            for condition in &conditions {
                let mut factors = norm_factors(&bundle, &name, &block.norm, h)?;
                let scales = factors.iter_mut().zip(&condition.scale);
                scales.for_each(|(factor, scale)| *factor *= scale);
                norms.push(NormWeights {
                    mix: None,
                    factors: floats(&c, &factors),
                    shift: Some(floats(&c, &condition.shift)),
                    eps: block.norm.eps as f32,
                });
            }
            if norms.is_empty() && !lookup {
                // Whatever ran before, it did not leave weights for this block.
                let first = !blocks.iter().any(|b: &DeviceBlock| !b.norms.is_empty());
                norms.push(NormWeights {
                    mix: mix.as_ref().map(|mix| reading(mix, first)),
                    ..norm(name, &block.norm, h)?
                });
            }
            let adapter = |name: &str| {
                let layer = layer.unwrap_or_default();
                let name = format!("model.layers.{layer}.condition.{name}.weight");
                Linear::load(&c, &bundle, &[name])
            };
            blocks.push(DeviceBlock {
                norms,
                output_norm: output_norm
                    .map(|n| norm(format!("{prefix}.output_norm.weight"), n, h))
                    .transpose()?,
                gains: conditions.iter().map(|k| floats(&c, &k.gate)).collect(),
                adapter: if conditions.is_empty() {
                    None
                } else {
                    Some(Adapter {
                        down: adapter("down")?,
                        gates: conditions.iter().map(|k| floats(&c, &k.adapter)).collect(),
                        up: adapter("up")?,
                    })
                },
                mix: match mix {
                    Some(Mix::Fixed(m)) => Some(floats(&c, &[m.keep, m.write].concat())),
                    _ => None,
                },
                early,
                op,
            });
            // The device has its copy, so do not collect all weights in host memory.
            if blocks.len().is_multiple_of(8) {
                bundle.release_pages();
            }
        }
        let head = if model.dimensions.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let head = Linear::load(&c, &bundle, &[head.to_string()])?;
        let end = d.streams.map(|s| Mix::load_end(&bundle, &s)).transpose()?;
        let final_norm = NormWeights {
            // The last block of balanced streams has already found the weights.
            mix: end.map(|mix| mix.map_or(Reading::Waiting, |mix| reading(&mix, false))),
            ..norm("model.norm.weight".into(), &d.output.norm, h)?
        };
        let describe = |rows: usize, outputs: usize| Step {
            header: room(HEADER_WORDS),
            rows: room(rows * ROW_WORDS),
            segments: room(config.slots * SEGMENT_WORDS),
            outputs: room(outputs),
            max_rows: rows,
            max_segments: config.slots,
            max_outputs: outputs,
        };
        let count = d.streams.map_or(1, |s| s.count);
        let stream = Stream {
            x: room(rows * count * h),
            count,
            waiting: d.streams.and_then(|s| {
                let balanced = match s.mixing {
                    Mixing::Fixed { .. } => return None,
                    Mixing::Hyper { .. } => false,
                    Mixing::Balanced { .. } => true,
                };
                Some(Waiting {
                    weights: room(rows * Waiting::size(s.count, balanced)),
                    balanced,
                })
            }),
            normed: room(rows * h),
            unused: room(4),
            hidden: h,
        };
        let main = d.sequence(model.dimensions.num_layers).count();
        let draft = d
            .draft
            .as_ref()
            .filter(|_| config.draft_layer)
            .map(|draft| {
                let name = |part: &str| format!("{}.{part}.weight", Decoder::DRAFT);
                let factors = norm_factors(&bundle, &name("embed_norm"), &draft.norm, h)?;
                Ok::<_, RuntimeError>(DeviceDraft {
                    blocks: main..blocks.len(),
                    step: describe(rows, config.slots.next_power_of_two()),
                    // A pass starts when nobody needs the streams of the last step anymore.
                    stream: Stream {
                        count: 1,
                        waiting: None,
                        ..stream.clone()
                    },
                    sources: room(rows),
                    embed_norm: (factors, draft.norm.eps as f32),
                    tokens: room(rows * h),
                    state_norm: norm(name("state_norm"), &draft.norm, h)?,
                    joined: room(rows * 2 * h),
                    inputs: Linear::load(&c, &bundle, &[name("in_proj")])?,
                    norm: norm(name("norm"), &draft.norm, h)?,
                    states: room(rows * h),
                    head: head.first_rows(DRAFT_VOCAB),
                })
            });
        let draft = draft.transpose()?;
        for block in &mut blocks {
            let places = match &mut block.op {
                DeviceOp::Delta(d) => &mut d.places,
                DeviceOp::Mamba(m) => &mut m.places,
                _ => continue,
            };
            places.iter_mut().for_each(|place| place.stride = stride);
        }
        let count =
            |layers: Range<usize>| -> usize { layers.map(|layer| d.layer(layer).count()).sum() };
        let cycles = d.cycles.map(|own| {
            let gate = |run: usize| {
                let read = |kind: &str| bundle.dequantize(&format!("model.cycles.{run}.{kind}"));
                Ok::<_, RuntimeError>(floats(&c, &[read("weight")?, read("bias")?].concat()))
            };
            let first = count(0..own.first);
            Ok::<_, RuntimeError>(DeviceCycles {
                blocks: first..first + count(own.first..own.first + own.layers),
                gates: (0..own.count).map(gate).collect::<Result<_, _>>()?,
                eps: own.eps as f32,
                input: room(rows * h),
            })
        });
        let cycles = cycles.transpose()?;
        let repeated = passes.zip(d.loops.as_ref()).map(|(passes, l)| {
            // Layers from the loop on have one block each.
            let first = count(0..l.first);
            let (mut entries, mut steps) = (Vec::new(), Vec::new());
            for seam in &passes.seams {
                let entry = [&seam.scale[..], &seam.shift, &seam.mix].concat();
                entries.push(floats(&c, &entry));
                let bias = bundle.dequantize("model.loops.update.bias")?;
                steps.push(floats(&c, &[&bias[..], &seam.step].concat()));
            }
            Ok::<_, RuntimeError>(DeviceLoop {
                blocks: first..first + l.layers,
                entries,
                steps,
                eps: l.eps as f32,
                update: Linear::load(&c, &bundle, &["model.loops.update.weight".into()])?,
                buffers: LoopBuffers {
                    state: room(rows * h),
                    input: room(rows * h),
                    sum: room(rows * h),
                },
            })
        });
        let repeated = repeated.transpose()?;
        let state_len = config.slots * stride;
        if state_len.max(config.snapshots * stride) > u32::MAX as usize {
            return Err(RuntimeError::Model("too many slots or snapshots".into()));
        }
        let experts = (picks > 0).then(|| ExpertBuffers {
            // Every expert is on the device, so nobody asks which ones were picked.
            ids: room(1),
            slots: room(rows * picks),
            weights: room(rows * picks),
            tiles: room(tile_words(rows * picks)),
            act: room(rows * hidden),
            picked: room(rows * picked),
        });
        let pages = config.context.div_ceil(PAGE);
        let engine = Self {
            recorder: Recorder::new(config.capture),
            step: describe(rows, outputs),
            stream,
            buffers: Buffers {
                proj: room(rows * proj),
                query: room(rows * query),
                mixed: room(rows * mixed),
                delta: room(rows * h),
                shared: room(if picks > 0 { rows * h } else { 1 }),
                latent: room((rows * latent).max(1)),
                early: room(if early_reads { rows * h } else { 1 }),
                experts,
                index: indexed.map(|(queries, columns, picks)| {
                    let stride = IndexBuffers::stride(config.context);
                    IndexBuffers {
                        input: room(rows * h),
                        queries: room(rows * queries),
                        keys: room(rows * columns),
                        scores: room(rows * stride),
                        stride,
                        selected: room(rows * picks),
                    }
                }),
                areas: areas.map(|(stride, picks)| AreaBuffers {
                    scores: room(rows * stride),
                    selected: room(rows * picks),
                    kept: room(rows * stride),
                    stride,
                }),
                logits: room(outputs * head.m),
                picks: room(outputs * PICK_WORDS),
            },
            state: StateBuffer {
                data: room(state_len.max(1)),
                len: state_len.max(1),
                drafts: config.drafts,
            },
            stride,
            snapshots: room((config.snapshots * stride).max(1)),
            table: PageTable {
                ids: room(config.slots * pages),
                len: config.slots * pages,
                stride: pages,
            },
            ids: vec![0; config.slots * pages],
            ids_changed: true,
            watched: None,
            active: 0,
            bytes: allocated.get(),
            times: StepTimes::default(),
            _cleanup: Cleanup(c.clone()),
            blocks,
            main,
            repeated,
            cycles,
            draft,
            fewest_picks,
            looks_back,
            final_norm,
            head,
            ropes,
            model,
            config,
            client: c,
            stream_id,
            bundle: bundle.clone(),
        };
        bundle.release_pages();
        (0..config.slots).for_each(|slot| engine.clear(slot));
        Ok(engine)
    }

    fn slot_state(&self, slot: usize) -> (&Handle, usize, usize) {
        assert!(slot < self.config.slots);
        (&self.state.data, self.state.len, slot * self.stride)
    }

    fn snapshot(&self, id: usize) -> (&Handle, usize, usize) {
        assert!(id < self.config.snapshots);
        let len = self.config.snapshots * self.stride;
        (&self.snapshots, len, id * self.stride)
    }

    fn clear(&self, slot: usize) {
        if self.stride > 0 {
            clear_range(&self.client, self.slot_state(slot), self.stride);
        }
    }

    pub fn model(&self) -> &ModelRecipe {
        &self.model
    }

    pub fn config(&self) -> &BatchConfig {
        &self.config
    }

    /// Device memory of the engine's buffers, without weights.
    pub fn device_bytes(&self) -> usize {
        self.bytes
    }

    /// Bytes on the device that stay where they are, weights included, and bytes in pools.
    pub fn fixed_and_pooled_bytes(&self) -> (u64, u64) {
        held(&self.client)
    }

    /// Recorded step shapes, and how often one was replayed.
    pub fn graph_counts(&self) -> (usize, usize) {
        self.recorder.counts()
    }

    /// Overwrite the start of a fixed buffer.
    fn refresh<T: bytemuck::NoUninit>(&self, buffer: &Handle, values: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let rest = buffer.size_in_used() - bytes.len() as u64;
        let target = buffer.clone().offset_end(rest);
        self.client
            .write(&target, Bytes::from_bytes_vec(bytes.to_vec()));
    }

    /// Write the step description and all host inputs. Returns the capacities to dispatch, and for
    /// every output whether its best token is enough.
    fn prepare(&mut self, segments: &[Segment<'_>]) -> Result<(Shape, Vec<bool>), RuntimeError> {
        let mut rows = Vec::new();
        let mut described = Vec::new();
        let mut outputs = Vec::new();
        let mut greedy = Vec::new();
        let mut stream: Vec<f32> = Vec::new();
        let mut turns: Vec<Vec<f32>> = vec![Vec::new(); self.ropes.len()];
        let d = decoder(&self.model)?;
        let mut longest = 0;
        // The last tokens of every row, for lookups
        let mut runs: Vec<Vec<u32>> = Vec::new();
        for (index, s) in segments.iter().enumerate() {
            let first = (rows.len() / ROW_WORDS) as u32;
            let n = s.tokens.len();
            longest = longest.max(s.pos + n);
            for (i, &token) in s.tokens.iter().enumerate() {
                let pos = s.pos + i;
                rows.extend([s.slot as u32, pos as u32, index as u32, 0]);
                let embedding = embedding(&self.bundle, d, token)?;
                // All streams start the same.
                (0..self.stream.count).for_each(|_| stream.extend(&embedding));
                for (table, rope) in turns.iter_mut().zip(&self.ropes) {
                    table.extend(rope.angles(pos));
                }
                if self.looks_back > 0 {
                    let known = s.previous.iter().chain(&s.tokens[..=i]).copied();
                    let skipped = (s.previous.len() + i + 1).saturating_sub(self.looks_back);
                    runs.push(known.skip(skipped).collect());
                }
            }
            described.extend([
                s.slot as u32,
                first,
                n as u32,
                s.pos as u32,
                s.replay as u32,
                s.certain as u32,
                0,
                0,
            ]);
            match s.outputs {
                Outputs::None => {}
                Outputs::Last => outputs.push(first + n as u32 - 1),
                Outputs::All => outputs.extend(first..first + n as u32),
            }
            greedy.resize(outputs.len(), s.greedy);
        }
        let n = rows.len() / ROW_WORDS;
        let count = outputs.len();
        if count > self.config.outputs {
            return Err(RuntimeError::Model("too many logits for one step".into()));
        }
        self.refresh(
            &self.step.header,
            &[n as u32, segments.len() as u32, count as u32, 0],
        );
        self.refresh(&self.step.rows, &rows);
        self.refresh(&self.step.segments, &described);
        if count > 0 {
            self.refresh(&self.step.outputs, &outputs);
        }
        self.refresh(&self.stream.x, &stream);
        for (table, rope) in turns.iter().zip(&self.ropes) {
            self.refresh(&rope.table, table);
        }
        for block in &self.blocks {
            if let DeviceOp::Lookup(l) = &block.op {
                self.refresh(&l.found, &l.table.embeddings(&self.bundle, &runs)?);
                let present = runs.iter().map(|run| u32::from(l.table.knows(run)));
                self.refresh(&l.present, &present.collect::<Vec<_>>());
            }
        }
        if std::mem::take(&mut self.ids_changed) {
            self.refresh(&self.table.ids, &self.ids);
        }
        self.active = n;
        let shape = Shape {
            rows: n.next_power_of_two(),
            outputs: if count > 0 {
                count.next_power_of_two()
            } else {
                0
            },
            reach: self.reach(longest),
            draft: false,
        };
        Ok((shape, greedy))
    }

    /// How far sequences have to be searched if the longest one has this many tokens.
    fn reach(&self, longest: usize) -> usize {
        match &self.buffers.index {
            Some(index) if longest > self.fewest_picks => {
                longest.next_power_of_two().min(index.stride)
            }
            _ => 0,
        }
    }

    /// Run one block on `normed` and leave its output in `delta`.
    fn run(&self, t: Track<'_>, block: &DeviceBlock, pass: usize, shape: Shape) {
        let (c, s, b, rows) = (&self.client, t.step, &self.buffers, shape.rows);
        let count = s.count(ROWS, rows);
        let input = &t.stream.normed;
        let h = t.stream.hidden;
        if let Some(a) = &block.adapter {
            a.down.run(c, input, &b.latent, &count);
            scale(c, s, rows, &a.gates[pass], &b.latent, a.down.m);
            a.up.run(c, &b.latent, &b.delta, &count);
            add(c, s, rows, &b.delta, input, a.up.m);
        }
        let out = match &block.op {
            DeviceOp::Attention(a) => {
                a.proj.run(c, input, &b.proj, &count);
                let rope = a.rope.map_or(&t.stream.unused, |i| &self.ropes[i].table);
                let cache = a.caches.get(pass).unwrap_or(&a.caches[0]);
                let len = self.config.pages * a.pages.words;
                let mut picks = None;
                if let Some(i) = &a.index {
                    let x = b.index.as_ref().expect("allocated for this block");
                    if let Some(norm) = i.input_norm.as_ref().filter(|_| shape.reach > 0) {
                        layer_norm(c, s, rows, norm, i.shape.eps, input, &x.input, h);
                        i.queries.run(c, &x.input, &x.queries, &count);
                        picks = Some((&x.selected, i.shape.picks));
                    }
                    self.search(t, i, (cache, &a.pages), shape);
                }
                let buffers = AttentionBuffers {
                    factors: &a.factors,
                    rope,
                    proj: &b.proj,
                    query: &b.query,
                    pages: (cache, len),
                    picks,
                    out: &b.mixed,
                };
                attention(c, s, rows, &a.heads, &a.pages, &self.table, buffers);
                &a.out
            }
            DeviceOp::Latent(a) => {
                a.proj.run(c, input, &b.proj, &count);
                let (cache, later) = (&a.caches[pass], pass > 0);
                let own = &a.pages[usize::from(later)];
                let len = |pages: &PageShape| self.config.pages * pages.words;
                let long = shape.reach > 0;
                let picks = a.picks.as_ref().filter(|_| long).map(|p| {
                    let common = b.index.as_ref().map(|x| &x.selected);
                    let groups = p.selected.as_ref().or(common);
                    Picked {
                        groups: groups.expect("allocated for this block"),
                        count: p.count,
                        size: p.size,
                        beside: p.beside,
                    }
                });
                let buffers = LatentBuffers {
                    rope: &self.ropes[a.rope].table,
                    proj: &b.proj,
                    query: &b.query,
                    found: &b.mixed,
                    pages: (cache, len(own)),
                    picks,
                    first_run: later.then(|| FirstRun {
                        pages: (&a.caches[0], len(&a.pages[0]), a.pages[0].words),
                        window: a.window,
                    }),
                };
                let (l, w, table) = (&a.shape, &a.weights, &self.table);
                keep(c, s, rows, l, w, own, table, buffers, &b.latent);
                a.queries.run(c, &b.latent, &b.query, &count);
                let turning = Turning {
                    heads: l.heads,
                    dim: l.dim(),
                    from: l.plain,
                    rotary: l.rotary,
                    back: false,
                };
                turn(c, s, rows, buffers.rope, &b.query, turning);
                // Later runs use what the first one has picked.
                if let Some(i) = a.index.as_ref().filter(|_| !later) {
                    if long {
                        let x = b.index.as_ref().expect("allocated for this block");
                        i.queries.run(c, &b.latent, &x.queries, &count);
                        let IndexShape { heads, dim, .. } = i.shape;
                        let last = dim - l.rotary;
                        let turning = Turning {
                            heads,
                            dim,
                            from: if i.shape.rotary > 0 { 0 } else { last },
                            ..turning
                        };
                        turn(c, s, rows, buffers.rope, &x.queries, turning);
                    }
                    self.search(t, i, (cache, own), shape);
                }
                attend(c, s, rows, l, w, own, table, buffers);
                a.out.run(c, &b.query, &b.delta, &count);
                return;
            }
            DeviceOp::Vector(a) => {
                self.run_vectors(t, a, shape);
                return;
            }
            DeviceOp::Lookup(l) => {
                l.inputs.run(c, &l.found, &b.proj, &count);
                let (x, streams) = (&t.stream.x, t.stream.count);
                take_up(c, s, rows, &l.weights, &b.proj, &l.present, x, streams, h);
                return;
            }
            DeviceOp::Delta(d) => {
                d.inputs.run(c, input, &b.proj, &count);
                let (slots, shape, place) = (self.config.slots, &d.shape, d.places[pass]);
                let (state, y) = (&self.state, &b.query);
                delta_product(
                    c, s, rows, slots, shape, &d.weights, &b.proj, state, place, y,
                );
                // They are the first columns of the joint projection.
                let gates = Gates {
                    rows: &b.proj,
                    width: shape.columns(),
                    offset: 0,
                };
                gate(c, s, rows, &d.norm, y, gates, &b.mixed);
                &d.out
            }
            DeviceOp::Mamba(m) => {
                m.inputs.run(c, input, &b.proj, &count);
                let (slots, shape, place) = (self.config.slots, &m.shape, m.places[pass]);
                let (state, y) = (&self.state, &b.query);
                mamba(
                    c, s, rows, slots, shape, &m.weights, &b.proj, state, place, y,
                );
                // They are the first columns of the input projection.
                let gates = Gates {
                    rows: &b.proj,
                    width: shape.columns(),
                    offset: 0,
                };
                gate(c, s, rows, &m.norm, y, gates, &b.mixed);
                &m.out
            }
            DeviceOp::Mlp(m) => {
                m.inputs.run(c, input, &b.proj, &count);
                activate(c, s, rows, m.activation, &b.proj, &b.mixed, m.hidden);
                &m.down
            }
            DeviceOp::Moe(m) => {
                let e = b.experts.as_ref().expect("allocated for this block");
                let routed = block.early.as_ref().map_or(input, |_| &b.early);
                m.router.run(c, routed, &b.proj, &count);
                choose(c, s, rows, &m.choice, &b.proj, e);
                let x = match &m.latent {
                    Some(([down, _], _)) => {
                        down.run(c, routed, &b.latent, &count);
                        &b.latent
                    }
                    None => routed,
                };
                let k = m.choice.picks;
                run_experts(c, s, rows, &m.stacks, k, x, e, expert_geometry(rows));
                if let Some(m) = &m.shared {
                    m.inputs.run(c, input, &b.proj, &count);
                    activate(c, s, rows, m.activation, &b.proj, &b.mixed, m.hidden);
                    m.down.run(c, &b.mixed, &b.shared, &count);
                }
                let shared = m.shared.as_ref().map(|_| &b.shared);
                let Some(([_, up], norm)) = &m.latent else {
                    collect(c, s, rows, k, &e.picked, shared, &b.delta, h);
                    return;
                };
                let n = m.stacks.hidden;
                collect(c, s, rows, k, &e.picked, None, &b.latent, n);
                if let Some(norm) = norm {
                    rms_norm(c, s, rows, &norm.factors, norm.eps, &b.latent, n);
                }
                up.run(c, &b.latent, &b.delta, &count);
                if let Some(shared) = shared {
                    add(c, s, rows, shared, &b.delta, h);
                }
                return;
            }
        };
        out.run(c, &b.mixed, &b.delta, &count);
    }

    /// Store what an index keeps of all rows. Long rows also pick tokens or groups, for which their queries
    /// have to be ready.
    fn search(&self, t: Track<'_>, i: &DeviceIndex, cache: (&Handle, &PageShape), shape: Shape) {
        let (c, s, rows) = (&self.client, t.step, shape.rows);
        let x = self.buffers.index.as_ref();
        let x = x.expect("allocated for this block");
        let own = i.selected.as_ref().map(|selected| IndexBuffers {
            selected: selected.clone(),
            ..x.clone()
        });
        let x = own.as_ref().unwrap_or(x);
        i.keys
            .run(c, &t.stream.normed, &x.keys, &s.count(ROWS, rows));
        let table = (&self.table.ids, self.table.len, self.table.stride);
        let (data, layout) = cache;
        let mut pages = IndexPages {
            data,
            len: self.config.pages * layout.words,
            words: layout.words,
            first: layout.index,
        };
        let (pool, rope) = (i.pool.as_ref(), i.rope.map(|rope| &self.ropes[rope].table));
        let (norm, reach) = (&i.key_norm, shape.reach);
        keep_keys(
            c,
            s,
            rows,
            &i.shape,
            norm,
            pool,
            rope,
            table,
            pages,
            x,
            reach > 0,
        );
        if reach > 0 {
            pages.first += i.shape.compared_at();
            // The weights of the heads follow the key of the row.
            let weights = (&x.keys, i.shape.columns(), i.shape.dim);
            pick_keys(c, s, rows, &i.shape, weights, table, pages, x, None, reach);
        }
    }

    /// Attention with one vector per token. Leaves its output in `delta`.
    fn run_vectors(&self, t: Track<'_>, a: &DeviceVector, shape: Shape) {
        let (c, s, b, rows) = (&self.client, t.step, &self.buffers, shape.rows);
        let count = s.count(ROWS, rows);
        let (input, table) = (&t.stream.normed, &self.table);
        let (l, sources) = (&a.shape, &b.latent);
        let rope = &self.ropes[a.rope].table;
        let own = (&a.cache, self.config.pages * a.pages.words);
        a.proj.run(c, input, &b.proj, &count);
        let buffers = VectorBuffers {
            proj: &b.proj,
            sources,
            rope,
            pages: own,
        };
        vector::keep(c, s, rows, l, &a.factors, &a.pages, table, buffers);

        // Groups come from this block or from one in front of it.
        let groups = a.groups.as_ref().map(|g| {
            let x = b.index.as_ref().expect("allocated for groups");
            (g, &g.shape, x)
        });
        if let (Some(m), Some((_, g, x))) = (&a.maker, groups) {
            m.parts.run(c, input, &b.mixed, &count);
            let vectors = &b.query;
            vector::pool(c, s, rows, l, g, &m.norm, table, own, &b.mixed, vectors);
            m.keys.run(c, vectors, &x.keys, &count);
            let first = &self.ropes[m.rope].table;
            let factors = &m.factors;
            vector::keep_groups(
                c, s, rows, l, g, factors, table, own, first, vectors, &x.keys,
            );
        }
        if let (Some(p), Some((g, own, x)), true) = (&a.picker, groups, shape.reach > 0) {
            let IndexShape { heads, dim, .. } = p.shape;
            p.queries.run(c, sources, &x.queries, &count);
            let turning = Turning {
                heads,
                dim,
                from: dim - l.rotary,
                rotary: l.rotary,
                back: false,
            };
            turn(c, s, rows, rope, &x.queries, turning);
            round(c, s, rows, Rounding::E2m1, &x.queries, heads * dim);
            p.heads.run(c, input, &x.keys, &count);
            let pages = IndexPages {
                data: &g.cache,
                len: self.config.pages * own.words,
                words: own.words,
                first: own.keys,
            };
            let areas = p.areas.as_ref().map(|(shape, source)| {
                let buffers = b.areas.as_ref().expect("allocated for this block");
                (shape, buffers, *source)
            });
            let ids = (&table.ids, table.len, table.stride);
            let weights = (&x.keys, heads, 0);
            pick_keys(
                c,
                s,
                rows,
                &p.shape,
                weights,
                ids,
                pages,
                x,
                areas,
                shape.reach,
            );
        }

        a.queries.run(c, sources, &b.query, &count);
        let mut turning = Turning {
            heads: l.heads,
            dim: l.dim,
            from: l.dim - l.rotary,
            rotary: l.rotary,
            back: false,
        };
        turn(c, s, rows, rope, &b.query, turning);
        let far = groups.map(|(g, shape, x)| Distant {
            shape,
            pages: (&g.cache, self.config.pages * shape.words),
            picks: (&x.selected, g.picks),
        });
        let (queries, found) = (&b.query, &b.mixed);
        vector::attend(
            c, s, rows, l, &a.pages, table, own, far, &a.sinks, queries, found,
        );
        turning.back = true;
        turn(c, s, rows, rope, found, turning);
        round(c, s, rows, Rounding::E4m3, found, l.queries());
        let down = &a.out_down;
        head_products(c, s, rows, down, found, down.k, None, &b.query);
        a.out_up.run(c, &b.query, &b.delta, &count);
    }

    /// Run neighboring blocks on the streams. With `last`, the end of the model follows, which reads the
    /// output rows from `normed`.
    fn chain(&self, t: Track<'_>, blocks: Range<usize>, pass: usize, shape: Shape, last: bool) {
        let (c, b, rows) = (&self.client, &self.buffers, shape.rows);
        let Track { step: s, stream } = t;
        let end = (last && shape.outputs > 0).then_some(&self.final_norm);
        // A part of a block can read the streams as the block in front of it does.
        let read_early = |i: usize| {
            let block = blocks.contains(&i).then(|| &self.blocks[i]);
            if let Some(norm) = block.and_then(|block| block.early.as_ref()) {
                stream.read(c, s, rows, norm, &b.early);
            }
        };
        if let Some(first) = self.blocks[blocks.clone()].first() {
            if let Some(norm) = first.norm(pass) {
                stream.advance(c, s, rows, None, Some(norm), false);
            }
            read_early(blocks.start + 1);
        } else if end.is_some() {
            stream.advance(c, s, shape.outputs, None, end, true);
        }
        for i in blocks.clone() {
            let block = &self.blocks[i];
            let next = blocks.contains(&(i + 1)).then(|| &self.blocks[i + 1]);
            let places = self.watched.iter().flat_map(|(ends, _)| ends);
            let places = places.enumerate().filter(|(_, end)| **end == i);
            let place = places.map(|(place, _)| place).next();
            // Without logits, nothing reads the output of the last block.
            let unread = last && next.is_none() && shape.outputs == 0 && place.is_none();
            if unread && !block.op.has_state() {
                return;
            }
            self.run(t, block, pass, shape);
            let added = (!matches!(block.op, DeviceOp::Lookup(_))).then(|| Added {
                delta: &b.delta,
                norm: block.output_norm.as_ref(),
                gain: block.gains.get(pass),
                mix: block.mix.as_ref(),
            });
            match (next, end) {
                (Some(next), _) => {
                    stream.advance(c, s, rows, added, next.norm(pass), false);
                    read_early(i + 2);
                }
                // Watchers want all rows, also those without logits.
                (None, Some(_)) if place.is_some() => {
                    stream.advance(c, s, rows, added, None, false);
                    stream.advance(c, s, shape.outputs, None, end, true);
                }
                (None, Some(_)) => stream.advance(c, s, shape.outputs, added, end, true),
                (None, None) if unread => {}
                (None, None) => stream.advance(c, s, rows, added, None, false),
            }
            if let (Some(place), Some((ends, room))) = (place, &self.watched) {
                let width = stream.count * stream.hidden;
                let n = s.max_rows * width;
                let to = (room, ends.len() * n, place * n);
                copy_range(c, (&stream.x, n, 0), to, rows * width);
            }
        }
    }

    /// Launch every kernel of a step. Nothing here waits for the device or depends on more than
    /// `shape`.
    fn launch(&self, shape: Shape) {
        if shape.draft {
            return self.launch_draft(shape);
        }
        let (c, s, b) = (&self.client, &self.step, &self.buffers);
        let (rows, stream, all) = (shape.rows, &self.stream, self.main);
        let t = Track { step: s, stream };
        // The draft layers continue from the end of every row.
        let last = self.draft.is_none();
        let h = stream.hidden;
        let n = s.max_rows * h;
        let copy = |from: &Handle, to: &Handle| {
            copy_range(c, (from, n, 0), (to, n, 0), rows * h);
        };
        if let Some(l) = &self.repeated {
            self.chain(t, 0..l.blocks.start, 0, shape, false);
            copy(&stream.x, &l.buffers.input);
            copy(&stream.x, &l.buffers.state);
            for (pass, step) in l.steps.iter().enumerate() {
                let entry = (pass > 0).then(|| &l.entries[pass]);
                enter(c, s, rows, &l.buffers, entry, &stream.x, h, l.eps);
                self.chain(t, l.blocks.clone(), pass, shape, false);
                let count = s.count(ROWS, rows);
                l.update.run(c, &l.buffers.sum, &b.delta, &count);
                settle(c, s, rows, &l.buffers, &b.delta, step, &stream.x, h);
            }
            copy(&l.buffers.state, &stream.x);
            self.chain(t, l.blocks.end..all, 0, shape, last);
        } else if let Some(r) = &self.cycles {
            self.chain(t, 0..r.blocks.start, 0, shape, false);
            for (run, gate) in r.gates.iter().enumerate() {
                copy(&stream.x, &r.input);
                self.chain(t, r.blocks.clone(), run, shape, false);
                approach(c, s, rows, &r.input, gate, r.eps, &stream.x, h);
            }
            self.chain(t, r.blocks.end..all, 0, shape, last);
        } else {
            self.chain(t, 0..all, 0, shape, last);
        }
        if let Some(d) = &self.draft {
            stream.read(c, s, rows, &self.final_norm, &d.states);
        }
        self.finish(t, &self.final_norm, &self.head, shape, last);
    }

    /// Continue hidden states with the tokens that follow them.
    fn launch_draft(&self, shape: Shape) {
        let d = self.draft.as_ref().expect("checked before");
        let (c, s, stream) = (&self.client, &d.step, &d.stream);
        let (rows, h) = (shape.rows, stream.hidden);
        let t = Track { step: s, stream };
        let norm = (&d.state_norm.factors, d.state_norm.eps);
        join(
            c, s, rows, &d.sources, &d.tokens, &d.states, norm, &d.joined, h,
        );
        let count = s.count(ROWS, rows);
        d.inputs.run(c, &d.joined, &stream.x, &count);
        self.chain(t, d.blocks.clone(), 0, shape, false);
        // The next pass may continue any of these rows.
        stream.read(c, s, rows, &d.norm, &d.states);
        let head = d.head.as_ref().unwrap_or(&self.head);
        self.finish(t, &d.norm, head, shape, false);
    }

    /// Turn the output rows into logits. `ready` tells whether `normed` already holds them.
    fn finish(&self, t: Track<'_>, norm: &NormWeights, head: &Linear, shape: Shape, ready: bool) {
        let (c, s, b, outputs) = (&self.client, t.step, &self.buffers, shape.outputs);
        if outputs == 0 {
            return;
        }
        if !ready {
            t.stream.advance(c, s, outputs, None, Some(norm), true);
        }
        let count = s.count(OUTPUTS, outputs);
        head.run(c, &t.stream.normed, &b.logits, &count);
        pick(c, s, outputs, &b.logits, head.m, &b.picks);
    }

    /// Read the best token of every output row with its probability, and the logits of rows that are not
    /// greedy.
    #[allow(clippy::type_complexity)]
    fn read(
        &self,
        vocab: usize,
        greedy: &[bool],
    ) -> Result<Vec<(u32, f32, Option<Vec<f32>>)>, RuntimeError> {
        crate::recording::ignore_other_recordings();
        let part = |buffer: &Handle, from: usize, words: usize| {
            let rest = buffer.size_in_used() as usize - (from + words) * 4;
            let start = buffer.clone().offset_start((from * 4) as u64);
            start.offset_end(rest as u64)
        };
        let mut wanted = vec![part(&self.buffers.picks, 0, greedy.len() * PICK_WORDS)];
        let full = greedy.iter().enumerate().filter(|(_, best)| !**best);
        wanted.extend(full.map(|(row, _)| part(&self.buffers.logits, row * vocab, vocab)));
        let read = pollster::block_on(self.client.read_async(wanted))
            .map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
        let mut read = read.iter().map(|bytes| &bytes[..]);
        let picks: &[u32] = bytemuck::cast_slice(read.next().expect("requested first"));
        let output = &decoder(&self.model)?.output;
        let rows = greedy.iter().zip(picks.as_chunks::<PICK_WORDS>().0);
        Ok(rows
            .map(|(&best, words)| {
                let (token, chance) = merge(words);
                let logits = (!best).then(|| {
                    let logits = read.next().expect("one buffer per row");
                    let mut logits: Vec<f32> = bytemuck::cast_slice(logits).to_vec();
                    finish_logits(output, &mut logits);
                    logits
                });
                (token, chance, logits)
            })
            .collect())
    }

    /// Run what a prepared step or pass needs, or replay it.
    fn submit(&mut self, shape: Shape) {
        let mut recorder = std::mem::take(&mut self.recorder);
        recorder.run(&self.client, shape, &|| self.launch(shape));
        self.recorder = recorder;
    }

    /// Write the description of a pass of the draft layers, and the embeddings of its tokens.
    fn prepare_draft(
        &mut self,
        segments: &[DraftSegment<'_>],
    ) -> Result<(Shape, Vec<bool>), RuntimeError> {
        let fail = |why: &str| Err(RuntimeError::Model(why.into()));
        let Some(d) = &self.draft else {
            return fail("the engine was opened without draft layers");
        };
        let count: usize = segments.iter().map(|s| s.tokens.len()).sum();
        if segments.is_empty() || count > d.step.max_rows || segments.len() > d.step.max_segments {
            return fail("a draft pass needs one to all rows of a step");
        }
        let (mut rows, mut described, mut tokens) = (Vec::new(), Vec::new(), Vec::new());
        let (mut sources, mut outputs, mut greedy) = (Vec::new(), Vec::new(), Vec::new());
        let mut turns = vec![Vec::new(); self.ropes.len()];
        let mut longest = 0;
        for (index, s) in segments.iter().enumerate() {
            let (first, n) = (sources.len() as u32, s.tokens.len());
            if n == 0
                || s.slot >= self.config.slots
                || s.source + n > self.active
                || s.pos + n > self.config.context
            {
                return fail("invalid draft segment");
            }
            longest = longest.max(s.pos + n);
            for (i, &token) in s.tokens.iter().enumerate() {
                let pos = s.pos + i;
                rows.extend([s.slot as u32, pos as u32, index as u32, 0]);
                sources.push((s.source + i) as u32);
                let mut row = embedding(&self.bundle, decoder(&self.model)?, token)?;
                normalize(&mut row, Some(&d.embed_norm.0), d.embed_norm.1);
                tokens.extend(row);
                for (table, rope) in turns.iter_mut().zip(&self.ropes) {
                    table.extend(rope.angles(pos));
                }
            }
            let n = n as u32;
            described.extend([s.slot as u32, first, n, s.pos as u32, 0, n, 0, 0]);
            if s.wanted != Wanted::Nothing {
                outputs.push(first + n - 1);
                greedy.push(s.wanted == Wanted::Best);
            }
        }
        let header = [count, segments.len(), outputs.len(), 0].map(|n| n as u32);
        self.refresh(&d.step.header, &header);
        self.refresh(&d.step.rows, &rows);
        self.refresh(&d.step.segments, &described);
        self.refresh(&d.sources, &sources);
        self.refresh(&d.tokens, &tokens);
        if !outputs.is_empty() {
            self.refresh(&d.step.outputs, &outputs);
        }
        for (table, rope) in turns.iter().zip(&self.ropes) {
            self.refresh(&rope.table, table);
        }
        let shape = Shape {
            rows: count.next_power_of_two(),
            outputs: if outputs.is_empty() {
                0
            } else {
                d.step.max_outputs
            },
            reach: self.reach(longest),
            draft: true,
        };
        if std::mem::take(&mut self.ids_changed) {
            self.refresh(&self.table.ids, &self.ids);
        }
        self.active = count;
        Ok((shape, greedy))
    }
}

impl Executor for BlockEngine {
    fn limits(&self) -> Limits {
        let c = &self.config;
        Limits {
            slots: c.slots,
            rows: c.rows,
            outputs: c.outputs,
            context: c.context,
            pages: c.pages,
            drafts: c.drafts,
            snapshots: c.snapshots,
            vocab: self.model.dimensions.vocab_size,
            recurrent: self.stride > 0,
        }
    }

    fn snapshot_bytes(&self) -> usize {
        self.stride * 4
    }

    fn clear_slot(&mut self, slot: usize) {
        self.clear(slot);
    }

    fn save_snapshot(&mut self, slot: usize, id: usize) {
        if self.stride > 0 {
            let (from, to) = (self.slot_state(slot), self.snapshot(id));
            copy_range(&self.client, from, to, self.stride);
        }
    }

    fn load_snapshot(&mut self, id: usize, slot: usize) {
        if self.stride > 0 {
            let (from, to) = (self.snapshot(id), self.slot_state(slot));
            copy_range(&self.client, from, to, self.stride);
        }
    }

    fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        assert!((page as usize) < self.config.pages && index < self.table.stride);
        let entry = &mut self.ids[slot * self.table.stride + index];
        self.ids_changed |= *entry != page;
        *entry = page;
    }

    /// The pool is one device buffer, so there is nothing to give back.
    fn free_page(&mut self, _page: PageId) {}

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        self.limits().check(segments)?;
        let start = Instant::now();
        let (shape, greedy) = self.prepare(segments)?;
        self.times.inputs += start.elapsed().as_secs_f64();
        let start = Instant::now();
        self.submit(shape);
        self.times.launch += start.elapsed().as_secs_f64();
        if greedy.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let outputs = self.read(self.head.m, &greedy)?;
        self.times.logits += start.elapsed().as_secs_f64();
        // Scaling and bending logits keeps their order.
        let output = |(token, _, logits): (u32, f32, Option<Vec<f32>>)| match logits {
            Some(logits) => Output::Logits(logits),
            None => Output::Best(token),
        };
        Ok(outputs.into_iter().map(output).collect())
    }

    fn draft_pass(
        &mut self,
        segments: &[DraftSegment<'_>],
    ) -> Result<Vec<Prediction>, RuntimeError> {
        let start = Instant::now();
        let (shape, greedy) = self.prepare_draft(segments)?;
        self.submit(shape);
        let mut predictions: Vec<Prediction> = Vec::new();
        if !greedy.is_empty() {
            let own = self.draft.as_ref().and_then(|d| d.head.as_ref());
            let vocab = own.unwrap_or(&self.head).m;
            let read = self.read(vocab, &greedy)?;
            predictions.extend(
                read.into_iter()
                    .map(|(token, chance, logits)| match logits {
                        Some(logits) => Prediction::Logits(logits),
                        None => Prediction::Best(token, chance),
                    }),
            );
        }
        self.times.drafts += start.elapsed().as_secs_f64();
        Ok(predictions)
    }

    fn watch(&mut self, layers: &[usize]) -> Result<(), RuntimeError> {
        let ends = ends(&self.model, layers)?;
        if (1..ends.len()).any(|i| ends[..i].contains(&ends[i])) {
            return Err(RuntimeError::Model("a layer can be watched once".into()));
        }
        // Recorded steps do not copy anything yet.
        self.recorder = Recorder::new(self.config.capture);
        let width = self.stream.count * self.stream.hidden;
        let n = ends.len() * self.step.max_rows * width;
        self.watched = (n > 0).then(|| {
            let c = self.client.clone();
            let buf = fixed(
                std::slice::from_ref(&self.client),
                self.stream_id,
                move || c.empty(n * 4),
            );
            (ends, buf)
        });
        Ok(())
    }

    fn watched(&self) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let Some((ends, room)) = &self.watched else {
            return Ok(Vec::new());
        };
        let h = self.stream.count * self.stream.hidden;
        let all = crate::expert_cache::read_f32_handle(&self.client, room.clone())?;
        let layers = all.chunks(self.step.max_rows * h).take(ends.len());
        let rows = layers.flat_map(|layer| layer.chunks(h).take(self.active));
        Ok(rows.map(<[f32]>::to_vec).collect())
    }

    fn raw_embedding(&self, token: u32) -> Result<Vec<f32>, RuntimeError> {
        Ok(self
            .bundle
            .row("model.embed_tokens.weight", token as usize)?)
    }

    fn watched_device(&self) -> Option<(&Handle, usize, usize, usize)> {
        let (ends, room) = self.watched.as_ref()?;
        Some((
            room,
            ends.len(),
            self.step.max_rows,
            self.stream.count * self.stream.hidden,
        ))
    }

    fn device_stream(&self) -> Option<(Client, StreamId)> {
        Some((self.client.clone(), self.stream_id))
    }

    fn project_lm_head_device(
        &self,
        x: &Handle,
        out: &Handle,
        rows: &cria_kernels::batch::gemm::RowCount,
    ) -> Result<bool, RuntimeError> {
        self.head.run(&self.client, x, out, rows);
        Ok(true)
    }

    fn times(&self) -> StepTimes {
        self.times
    }

    fn memory(&self) -> Option<DeviceMemory> {
        Some(device_memory(&self.client))
    }
}
