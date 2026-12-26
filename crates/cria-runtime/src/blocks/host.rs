//! The blocks in plain `f32` arithmetic, one token after another.

mod latent;
mod lookup;
mod vector;

use super::{
    Condition, HyperMix, Mix, Passes, decoder, delta_convolution, embedding, ends, finish_logits,
    norm_factors, normalize, read_weights, rotation,
};
use crate::RuntimeError;
use crate::executor::{Executor, Limits, Output, PAGE_TOKENS};
use crate::gpu_engine::{DRAFT_VOCAB, DraftSegment, Outputs, Prediction, Segment, Wanted};
use crate::math::{sigmoid, silu, softmax_inplace, softplus, top1_argmax};
use crate::paged_kv::PageId;
use crate::qwen4::linear;
use cria_ocp::{OcpBundle, e4m3_to_f32, f32_to_e4m3_rne};
use cria_recipes::{
    Activation, Attention, Decoder, DeltaProduct, Index, Mamba2, ModelRecipe, Moe, Norm, Op, Score,
    StepOrder,
};
use latent::{FirstRun, HostLatent, Picks};
use lookup::HostLookup;
use std::collections::HashMap;
use std::sync::Arc;
use vector::{GroupPlace, HostVector, Shared};

struct HostNorm {
    factors: Vec<f32>,
    eps: f32,
}

impl HostNorm {
    fn load(bundle: &OcpBundle, name: &str, norm: &Norm, n: usize) -> Result<Self, RuntimeError> {
        Ok(Self {
            factors: norm_factors(bundle, name, norm, n)?,
            eps: norm.eps as f32,
        })
    }

    fn apply(&self, x: &mut [f32]) {
        normalize(x, Some(&self.factors), self.eps);
    }

    /// Multiply `x` with `silu(gates)`, and normalize every `size` channels on their own.
    fn gate_groups(&self, x: &mut [f32], gates: &[f32], size: usize) {
        x.iter_mut().zip(gates).for_each(|(x, g)| *x *= silu(*g));
        for (x, factors) in x.chunks_exact_mut(size).zip(self.factors.chunks(size)) {
            let mean = x.iter().map(|v| v * v).sum::<f32>() / size as f32;
            let gain = 1.0 / (mean + self.eps).sqrt();
            x.iter_mut().zip(factors).for_each(|(x, f)| *x *= gain * f);
        }
    }
}

/// A norm that also takes away the mean.
struct HostLayerNorm {
    factors: Vec<f32>,
    offsets: Vec<f32>,
    eps: f32,
}

impl HostLayerNorm {
    fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
        let gain = 1.0 / (variance + self.eps).sqrt();
        for ((v, factor), offset) in x.iter_mut().zip(&self.factors).zip(&self.offsets) {
            *v = (*v - mean) * gain * factor + offset;
        }
    }
}

/// Turn pairs of neighboring channels.
fn turn_pairs(x: &mut [f32], turns: &[f32]) {
    let half = x.len() / 2;
    for (i, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (cos, sin) = (turns[i], turns[i + half]);
        *pair = [pair[0] * cos - pair[1] * sin, pair[1] * cos + pair[0] * sin];
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Places of the `count` best scores, in order. The first of equal ones wins.
fn best(scores: &[f32], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    // The sort is stable.
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(count);
    order.sort_unstable();
    order
}

/// Round to E4M3, with the least power of two as scale that lets the largest value fit.
fn round_scaled(x: &mut [f32]) {
    let high = x.iter().fold(0.0f32, |high, v| high.max(v.abs()));
    let scale = f32::from_bits(((high / 448.0).to_bits() + 0x007F_FFFF) & 0x7F80_0000);
    if scale > 0.0 {
        x.iter_mut()
            .for_each(|v| *v = e4m3_to_f32(f32_to_e4m3_rne(*v / scale)) * scale);
    }
}

struct HostIndex {
    settings: Index,
    queries: Vec<f32>,
    keys: Vec<f32>,
    heads: Vec<f32>,
    query_norm: HostLayerNorm,
    key_norm: HostLayerNorm,
}

impl HostIndex {
    fn load(bundle: &OcpBundle, prefix: &str, i: &Index) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.index.{name}"));
        let norm = |name: &str| {
            Ok::<_, RuntimeError>(HostLayerNorm {
                factors: read(&format!("{name}.weight"))?,
                offsets: read(&format!("{name}.bias"))?,
                eps: i.eps as f32,
            })
        };
        Ok(Self {
            settings: *i,
            queries: read("q_proj.weight")?,
            keys: read("k_proj.weight")?,
            heads: read("head_proj.weight")?,
            query_norm: norm("q_norm")?,
            key_norm: norm("k_norm")?,
        })
    }

    /// Key of a token for later ones.
    fn key(&self, x: &[f32]) -> Vec<f32> {
        let mut key = linear(&self.keys, x);
        self.key_norm.apply(&mut key);
        if self.settings.rounded {
            round_scaled(&mut key);
        }
        key
    }

    /// The best tokens among those with these keys, in order. The first of equal ones wins.
    fn pick(&self, x: &[f32], keys: &[&[f32]]) -> Vec<usize> {
        let i = &self.settings;
        let mut input = x.to_vec();
        self.query_norm.apply(&mut input);
        let mut queries = linear(&self.queries, &input);
        if i.rounded {
            queries.chunks_exact_mut(i.dim).for_each(round_scaled);
        }
        let weights = linear(&self.heads, x);
        let score = |key: &&[f32]| -> f32 {
            let heads = queries.chunks_exact(i.dim).zip(&weights);
            // Sums of nothing but zeros can have either sign.
            heads.map(|(q, w)| dot(q, key).max(0.0) * w).sum::<f32>() + 0.0
        };
        let scores: Vec<f32> = keys.iter().map(score).collect();
        best(&scores, i.picks)
    }
}

struct HostAttention {
    settings: Attention,
    index: Option<HostIndex>,
    /// Norms of the query and key heads.
    norms: Option<[HostNorm; 2]>,
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    gates: Option<Vec<f32>>,
    out: Vec<f32>,
    /// Where the keys of this block start inside a page.
    place: usize,
}

/// The next token of a slot.
#[derive(Clone, Copy)]
struct Next<'a> {
    slot: usize,
    pos: usize,
    /// Ends with the token itself. A lookup also reads a few before it.
    tokens: &'a [u32],
}

/// What the tokens of a sequence have left for later ones in one block.
struct Cache<'a> {
    pages: &'a mut HashMap<PageId, Vec<f32>>,
    table: &'a [PageId],
    /// Where the block's tokens start inside a page, and how many values each one has.
    place: usize,
    len: usize,
}

impl Cache<'_> {
    /// The same sequence in another block.
    fn at(&mut self, place: usize, len: usize) -> Cache<'_> {
        Cache {
            pages: self.pages,
            table: self.table,
            place,
            len,
        }
    }

    fn token(&mut self, token: usize) -> &mut [f32] {
        let page = self.table[token / PAGE_TOKENS];
        let page = self.pages.get_mut(&page).expect("mapped pages exist");
        &mut page[self.place + token % PAGE_TOKENS * self.len..][..self.len]
    }
}

struct HostMlp {
    activation: Activation,
    limit: Option<f32>,
    gate: Option<Vec<f32>>,
    up: Vec<f32>,
    down: Vec<f32>,
}

impl HostMlp {
    /// `prefix` includes the dot before the names of the matrices.
    fn load(
        bundle: &OcpBundle,
        prefix: &str,
        activation: Activation,
        limit: Option<f64>,
    ) -> Result<Self, RuntimeError> {
        let matrix = |name: &str| bundle.dequantize(&format!("{prefix}{name}_proj.weight"));
        let gated = activation == Activation::Swiglu;
        Ok(Self {
            activation,
            limit: limit.map(|limit| limit as f32),
            gate: gated.then(|| matrix("gate")).transpose()?,
            up: matrix("up")?,
            down: matrix("down")?,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let up = linear(&self.up, x);
        let hidden: Vec<f32> = match (self.activation, &self.gate) {
            (Activation::Swiglu, Some(gate)) => {
                let limit = self.limit.unwrap_or(f32::INFINITY);
                let gated = |(g, u): (f32, f32)| silu(g.min(limit)) * u.clamp(-limit, limit);
                linear(gate, x).into_iter().zip(up).map(gated).collect()
            }
            _ => {
                let bent = |u: f32| self.limit.map_or(u, |limit| limit * (u / limit).tanh());
                up.iter().map(|u| bent(*u).max(0.0).powi(2)).collect()
            }
        };
        linear(&self.down, &hidden)
    }
}

struct HostMoe {
    settings: Moe,
    router: Vec<f32>,
    bias: Option<Vec<f32>>,
    experts: Vec<HostMlp>,
    shared: Option<HostMlp>,
    /// Matrices to and from the channels of the experts, and the norm of their sum if there is one.
    latent: Option<([Vec<f32>; 2], Option<HostNorm>)>,
    /// Norm of what the block reads before the one in front of it writes.
    early_norm: Option<HostNorm>,
}

impl HostMoe {
    fn load(
        bundle: &OcpBundle,
        prefix: &str,
        m: &Moe,
        norm: &Norm,
        h: usize,
    ) -> Result<Self, RuntimeError> {
        let mlp = |name: String, limit| {
            HostMlp::load(bundle, &format!("{prefix}.{name}."), m.activation, limit)
        };
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}.weight"));
        let bias = || bundle.dequantize(&format!("{prefix}.gate.bias"));
        let latent = m.latent.map(|l| {
            let norm = |eps: f64| {
                Ok::<_, RuntimeError>(HostNorm {
                    factors: read("latent_norm")?,
                    eps: eps as f32,
                })
            };
            let matrices = [read("latent_down")?, read("latent_up")?];
            Ok::<_, RuntimeError>((matrices, l.eps.map(norm).transpose()?))
        });
        let early = || HostNorm::load(bundle, &format!("{prefix}.early_norm.weight"), norm, h);
        Ok(Self {
            settings: m.clone(),
            router: bundle.dequantize(&format!("{prefix}.gate.weight"))?,
            bias: m.router.bias.then(bias).transpose()?,
            experts: (0..m.experts)
                .map(|e| mlp(format!("experts.{e}"), m.limit))
                .collect::<Result<_, _>>()?,
            shared: m
                .shared
                .map(|_| mlp("shared_expert".into(), m.shared_limit))
                .transpose()?,
            latent: latent.transpose()?,
            early_norm: m.early.then(early).transpose()?,
        })
    }

    /// `early` is the input of the router and the picked experts, if it is not `x`.
    fn apply(&self, x: &[f32], early: Option<&[f32]>) -> Vec<f32> {
        let routed = early.unwrap_or(x);
        let router = &self.settings.router;
        let logits = linear(&self.router, routed);
        let score = |x: &f32| match router.score {
            Score::Sigmoid => sigmoid(*x),
            Score::RootSoftplus => (if *x > 20.0 { *x } else { x.exp().ln_1p() }).sqrt(),
        };
        let scores: Vec<f32> = logits.iter().map(score).collect();
        let bias = |e: usize| self.bias.as_ref().map_or(0.0, |bias| bias[e]);
        let compared = if router.bias_logits { &logits } else { &scores };
        let compared: Vec<f32> = (0..scores.len()).map(|e| compared[e] + bias(e)).collect();
        let picked = best(&compared, self.settings.picks);
        let sum = if router.normalize {
            picked.iter().map(|&e| scores[e]).sum()
        } else {
            1.0
        };
        let input = match &self.latent {
            Some(([down, _], _)) => linear(down, routed),
            None => routed.to_vec(),
        };
        let mut y = vec![0.0; input.len()];
        for e in picked {
            let weight = scores[e] / sum * router.scale as f32;
            for (y, v) in y.iter_mut().zip(self.experts[e].apply(&input)) {
                *y += weight * v;
            }
        }
        if let Some(([_, up], norm)) = &self.latent {
            if let Some(norm) = norm {
                norm.apply(&mut y);
            }
            y = linear(up, &y);
        }
        if let Some(shared) = &self.shared {
            y.iter_mut().zip(shared.apply(x)).for_each(|(y, v)| *y += v);
        }
        y
    }
}

/// A causal convolution of every channel with itself, and then SiLU. `window` holds the channels'
/// last inputs, oldest first, and takes up the new ones.
fn convolve(window: &mut [f32], x: &mut [f32], weights: &[f32], bias: &[f32]) {
    let taps = weights.len() / x.len();
    for (c, x) in x.iter_mut().enumerate() {
        let past = &mut window[c * (taps - 1)..][..taps - 1];
        let weights = &weights[c * taps..][..taps];
        let old: f32 = past.iter().zip(weights).map(|(a, b)| a * b).sum();
        let y = old + *x * weights[taps - 1] + bias.get(c).unwrap_or(&0.0);
        past.rotate_left(1);
        past[taps - 2] = std::mem::replace(x, silu(y));
    }
}

struct HostDelta {
    settings: DeltaProduct,
    /// Gates, queries, keys, values, decays and update strengths, in this order.
    inputs: [Vec<f32>; 6],
    conv: Vec<f32>,
    /// Decay per token and its offset, for each value head.
    rates: Vec<f32>,
    offsets: Vec<f32>,
    norm: HostNorm,
    out: Vec<f32>,
}

impl HostDelta {
    fn load(bundle: &OcpBundle, prefix: &str, p: &DeltaProduct) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        let input = |name: &str| read(&format!("{name}_proj.weight"));
        Ok(Self {
            settings: p.clone(),
            inputs: [
                input("z")?,
                input("q")?,
                input("k")?,
                input("v")?,
                input("a")?,
                input("b")?,
            ],
            conv: delta_convolution(bundle, prefix, p)?,
            rates: read("A_log")?.into_iter().map(f32::exp).collect(),
            offsets: read("dt_bias")?,
            norm: HostNorm {
                factors: read("norm.weight")?,
                eps: p.eps as f32,
            },
            out: read("out_proj.weight")?,
        })
    }

    /// Length of a sequence's state: the convolution's window, then the matrices.
    fn state_len(p: &DeltaProduct) -> usize {
        p.mixed() * (p.kernel - 1) + p.values() * p.key_dim
    }

    fn apply(&self, state: &mut [f32], x: &[f32]) -> Vec<f32> {
        let p = &self.settings;
        let (dk, dv) = (p.key_dim, p.value_dim);
        let [gates, queries, keys, values, fades, strengths] = &self.inputs;
        let mut mixed = [queries, keys, values].map(|w| linear(w, x)).concat();
        let (fades, strengths) = (linear(fades, x), linear(strengths, x));
        let (window, matrices) = state.split_at_mut(p.mixed() * (p.kernel - 1));
        convolve(window, &mut mixed, &self.conv, &[]);
        let (queries, rest) = mixed.split_at(p.keys());
        let (keys, values) = rest.split_at(p.steps * p.keys());
        // Place of a head's pair among all pairs
        let place = |head: usize, step: usize, heads: usize| match p.order {
            StepOrder::StepsFirst => step * heads + head,
            StepOrder::HeadsFirst => head * p.steps + step,
        };
        let unit = |v: &[f32]| -> Vec<f32> {
            let gain = 1.0 / (v.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            v.iter().map(|v| v * gain).collect()
        };
        let mut y = vec![0.0; p.values()];
        for (h, matrix) in matrices.chunks_exact_mut(dv * dk).enumerate() {
            let group = h / (p.value_heads / p.key_heads);
            let fade = -self.rates[h] * softplus(fades[h] + self.offsets[h]);
            let decay = p.floor.map_or(fade, |floor| fade.max(floor as f32)).exp();
            matrix.iter_mut().for_each(|m| *m *= decay);
            for s in 0..p.steps {
                let key = unit(&keys[place(group, s, p.key_heads) * dk..][..dk]);
                let value = &values[place(h, s, p.value_heads) * dv..][..dv];
                let share = sigmoid(strengths[place(h, s, p.value_heads)]);
                for (row, want) in matrix.chunks_exact_mut(dk).zip(value) {
                    let have: f32 = row.iter().zip(&key).map(|(m, k)| m * k).sum();
                    let delta = share * (want - have);
                    row.iter_mut().zip(&key).for_each(|(m, k)| *m += delta * k);
                }
            }
            let query = unit(&queries[group * dk..][..dk]);
            for (row, y) in matrix.chunks_exact(dk).zip(&mut y[h * dv..]) {
                let read: f32 = row.iter().zip(&query).map(|(m, q)| m * q).sum();
                *y = read / (dk as f32).sqrt();
            }
        }
        let size = p.values() / p.key_heads;
        self.norm.gate_groups(&mut y, &linear(gates, x), size);
        linear(&self.out, &y)
    }
}

struct HostMamba {
    settings: Mamba2,
    inputs: Vec<f32>,
    conv: Vec<f32>,
    bias: Vec<f32>,
    /// Decay per time step, offset of the time step, and factor of the direct path, for each head.
    rates: Vec<f32>,
    offsets: Vec<f32>,
    skips: Vec<f32>,
    norm: HostNorm,
    out: Vec<f32>,
}

impl HostMamba {
    fn load(bundle: &OcpBundle, prefix: &str, m: &Mamba2) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        let rates = read("A_log")?.into_iter().map(f32::exp).collect();
        Ok(Self {
            settings: m.clone(),
            inputs: read("in_proj.weight")?,
            conv: read("conv1d.weight")?,
            bias: read("conv1d.bias")?,
            rates,
            offsets: read("dt_bias")?,
            skips: read("D")?,
            norm: HostNorm {
                factors: read("norm.weight")?,
                eps: m.eps as f32,
            },
            out: read("out_proj.weight")?,
        })
    }

    /// Length of a sequence's state: the convolution's window, then the state vectors.
    fn state_len(m: &Mamba2) -> usize {
        m.mixed() * (m.kernel - 1) + m.inner() * m.state
    }

    fn apply(&self, state: &mut [f32], x: &[f32]) -> Vec<f32> {
        let m = &self.settings;
        let (inner, n) = (m.inner(), m.state);
        let mut projected = linear(&self.inputs, x);
        let (gates, rest) = projected.split_at_mut(inner);
        let (mixed, steps) = rest.split_at_mut(m.mixed());
        let (window, vectors) = state.split_at_mut(m.mixed() * (m.kernel - 1));
        convolve(window, mixed, &self.conv, &self.bias);
        let (x, weights) = mixed.split_at(inner);
        let (input, output) = weights.split_at(m.groups * n);
        let mut y = vec![0.0; inner];
        for (c, vector) in vectors.chunks_exact_mut(n).enumerate() {
            let head = c / m.head_dim;
            let group = head / (m.heads / m.groups) * n;
            let step = softplus(steps[head] + self.offsets[head]);
            let decay = (-step * self.rates[head]).exp();
            for (i, v) in vector.iter_mut().enumerate() {
                *v = *v * decay + step * input[group + i] * x[c];
                y[c] += *v * output[group + i];
            }
            y[c] += self.skips[head] * x[c];
        }
        self.norm.gate_groups(&mut y, gates, inner / m.groups);
        linear(&self.out, &y)
    }
}

#[allow(clippy::large_enum_variant)]
enum HostOp {
    Attention(HostAttention),
    Delta(HostDelta),
    Latent(HostLatent),
    Lookup(HostLookup),
    Mamba2(HostMamba),
    Mlp(HostMlp),
    Moe(HostMoe),
    Vector(HostVector),
}

/// State of every block of a sequence, for one pass of a loop after the other. Most blocks have none
/// beside their pages.
type Sequence = Vec<Vec<f32>>;

/// What a slot remembers beside its pages.
#[derive(Default)]
struct Slot {
    state: Sequence,
    /// State after the certain tokens of the last step, then after each of its drafts.
    drafted: Vec<Sequence>,
}

struct HostBlock {
    norm: HostNorm,
    output_norm: Option<HostNorm>,
    op: HostOp,
    mix: Option<Mix>,
    /// Weights of the streams that the block reads before the one in front of it writes.
    early_read: Option<Vec<f32>>,
    /// Values of the state per pass.
    state: usize,
    /// What the block learns about each pass, and the matrices of its adapter.
    conditions: Vec<Condition>,
    adapter: Option<[Vec<f32>; 2]>,
}

impl HostBlock {
    /// Input for the part that does not wait for the block in front of this one.
    fn early_input(&self, x: &[f32]) -> Option<Vec<f32>> {
        let HostOp::Moe(m) = &self.op else {
            return None;
        };
        let norm = m.early_norm.as_ref()?;
        let mut input = read_streams(x, self.early_read.as_deref());
        norm.apply(&mut input);
        Some(input)
    }
}

/// Weights of a block for the streams of one token.
struct Weights {
    read: Vec<f32>,
    write: Vec<f32>,
    /// What passes over when the block writes: `[from, to]`.
    pass: Vec<f32>,
}

/// A square matrix with these values from corner to corner, and zeros otherwise.
fn diagonal(values: &[f32]) -> Vec<f32> {
    let n = values.len();
    let value = |i: usize| {
        if i.is_multiple_of(n + 1) {
            values[i / n]
        } else {
            0.0
        }
    };
    (0..n * n).map(value).collect()
}

/// Bring the rows and then the columns of a square matrix to a sum of one, again and again. At first, its
/// rows are logits.
fn balance(m: &mut [f32], n: usize, least: f32, rounds: usize) {
    for round in 0..rounds {
        for row in m.chunks_exact_mut(n) {
            if round == 0 {
                softmax_inplace(row);
                row.iter_mut().for_each(|v| *v += least);
            } else {
                let sum = row.iter().sum::<f32>() + least;
                row.iter_mut().for_each(|v| *v /= sum);
            }
        }
        for c in 0..n {
            let sum = (0..n).map(|r| m[r * n + c]).sum::<f32>() + least;
            (0..n).for_each(|r| m[r * n + c] /= sum);
        }
    }
}

impl HyperMix {
    fn weights(&self, x: &[f32]) -> Weights {
        let mut x = x.to_vec();
        normalize(&mut x, None, self.eps);
        let products = linear(&self.matrix, &x);
        let n = self.count;
        let score = |i: usize| {
            let kind = (i / n).min(self.scale.len() - 1);
            products[i] * self.scale[kind] + self.bias[i]
        };
        let read = (0..n).map(|i| sigmoid(score(i)) + self.least).collect();
        let write = (n..products.len().min(2 * n)).map(|i| self.magnitude * sigmoid(score(i)));
        let (write, pass) = match self.rounds {
            None => (
                write.map(|w| w + self.least).collect(),
                diagonal(&vec![1.0; n]),
            ),
            Some(rounds) => {
                let mut pass: Vec<f32> = (2 * n..products.len()).map(score).collect();
                balance(&mut pass, n, self.least, rounds);
                (write.collect(), pass)
            }
        };
        Weights { read, write, pass }
    }
}

impl Mix {
    /// Weights for the streams `x` of a token.
    fn weights(&self, x: &[f32]) -> Weights {
        match self {
            Self::Fixed(m) => Weights {
                read: m.read.clone(),
                write: m.write.clone(),
                pass: diagonal(&m.keep),
            },
            Self::Hyper(m) => m.weights(x),
        }
    }

    /// Whether the weights for reading are meant for the next block.
    fn is_ahead(&self) -> bool {
        matches!(self, Self::Hyper(m) if m.rounds.is_some())
    }
}

/// The sum of all streams in `x` with these weights, or the only one.
fn read_streams(x: &[f32], weights: Option<&[f32]>) -> Vec<f32> {
    let Some(weights) = weights else {
        return x.to_vec();
    };
    let h = x.len() / weights.len();
    let sum = |i: usize| {
        weights
            .iter()
            .enumerate()
            .map(|(s, w)| w * x[s * h + i])
            .sum()
    };
    (0..h).map(sum).collect()
}

/// Layers that guess tokens. Their blocks follow those of the model.
struct HostDraft {
    embed_norm: HostNorm,
    state_norm: HostNorm,
    inputs: Vec<f32>,
    norm: HostNorm,
}

/// Layers that run several times.
struct HostLoop {
    /// Blocks inside the loop.
    blocks: std::ops::Range<usize>,
    passes: Passes,
    eps: f32,
    /// Matrix and bias that decide how far the state moves.
    update: [Vec<f32>; 2],
}

/// Layers that run several times without being told.
struct HostCycles {
    /// Blocks inside the cycles.
    blocks: std::ops::Range<usize>,
    /// Weights and bias for every run, which tell how far the state moves.
    gates: Vec<(Vec<f32>, f32)>,
    eps: f32,
    window: usize,
}

/// Runs a model in full precision on the CPU. All weights are unpacked, so this is for small models.
pub struct HostBlocks {
    model: ModelRecipe,
    bundle: Arc<OcpBundle>,
    limits: Limits,
    blocks: Vec<HostBlock>,
    /// Blocks of the model itself, before those of the draft layers.
    main: usize,
    repeated: Option<HostLoop>,
    cycles: Option<HostCycles>,
    draft: Option<HostDraft>,
    /// Hidden state of every row of the last step or draft pass, for the draft layers.
    states: Vec<Vec<f32>>,
    /// How the end of the model reads the streams, if the last block has not found that out.
    final_mix: Option<Mix>,
    /// Weights with which the next block reads the streams, if the one in front of it has made them.
    reads: Vec<f32>,
    /// What blocks with vector attention leave for later ones.
    shared: Shared,
    /// What the last index of latent attention has picked, and what every block has seen in the first run of
    /// a cycle.
    picks: Picks,
    first_picks: HashMap<usize, Picks>,
    final_norm: HostNorm,
    head: Vec<f32>,
    /// Keys and values of [`PAGE_TOKENS`] tokens in all blocks.
    pages: HashMap<PageId, Vec<f32>>,
    page_len: usize,
    tables: Vec<Vec<PageId>>,
    /// Empty state of a sequence.
    start: Sequence,
    slots: Vec<Slot>,
    snapshots: Vec<Sequence>,
    /// Blocks behind which the stream is kept, and its rows in the last step.
    watched: Vec<(usize, Vec<Vec<f32>>)>,
}

fn turn(head: &mut [f32], rotation: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let (a, b) = (head[i], head[i + half]);
        let (cos, sin) = (rotation[i], rotation[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

impl HostBlocks {
    /// `limits.vocab` and `limits.recurrent` are taken from the model.
    pub fn new(bundle: Arc<OcpBundle>, limits: Limits) -> Result<Self, RuntimeError> {
        let model = bundle.manifest.model_recipe.clone();
        let d = decoder(&model)?;
        let h = model.dimensions.hidden_size;
        let passes = d.loops.as_ref().map(|l| Passes::load(&bundle, l));
        let passes = passes.transpose()?;
        let mut page_len = 0;
        let mut start = Vec::new();
        let mut blocks = Vec::new();
        let main = d.sequence(model.dimensions.num_layers);
        let main = main.map(|(l, block)| (Some(l), Decoder::prefix(l, block), block));
        let mut groups = GroupPlace::default();
        let draft = d.draft_sequence();
        let draft = draft.map(|(l, block)| (None, Decoder::draft_prefix(l, block), block));
        for (layer, prefix, block) in main.chain(draft) {
            let runs = layer.map_or(1, |layer| d.passes(layer));
            let matrix = |name: &str| bundle.dequantize(&format!("{prefix}.{name}.weight"));
            let norm = |name: &str, norm: &Norm, n: usize| {
                HostNorm::load(&bundle, &format!("{prefix}.{name}.weight"), norm, n)
            };
            let state = match &block.op {
                Op::DeltaProduct(p) => HostDelta::state_len(p),
                Op::Mamba2(m) => HostMamba::state_len(m),
                _ => 0,
            };
            start.push(vec![0.0; state * runs]);
            let op = match &block.op {
                Op::Attention(a) => {
                    let place = page_len;
                    let caches = match &d.loops {
                        Some(l) if l.share_keys => 1,
                        _ => runs,
                    };
                    let own = 2 * a.kv_heads * a.head_dim + a.index.map_or(0, |i| i.dim);
                    page_len += caches * PAGE_TOKENS * own;
                    let norms = a.head_norm.as_ref().map(|n| {
                        let q = norm("q_norm", n, a.head_dim)?;
                        Ok::<_, RuntimeError>([q, norm("k_norm", n, a.head_dim)?])
                    });
                    HostOp::Attention(HostAttention {
                        settings: a.clone(),
                        index: a
                            .index
                            .map(|i| HostIndex::load(&bundle, &prefix, &i))
                            .transpose()?,
                        norms: norms.transpose()?,
                        queries: matrix("q_proj")?,
                        keys: matrix("k_proj")?,
                        values: matrix("v_proj")?,
                        gates: a.gate.then(|| matrix("gate_proj")).transpose()?,
                        out: matrix("o_proj")?,
                        place,
                    })
                }
                Op::DeltaProduct(p) => HostOp::Delta(HostDelta::load(&bundle, &prefix, p)?),
                Op::LatentAttention(a) => {
                    let place = page_len;
                    page_len += runs * PAGE_TOKENS * latent::token_len(a);
                    HostOp::Latent(HostLatent::load(&bundle, &prefix, a, place)?)
                }
                Op::Lookup(l) => {
                    let streams = d.streams.map_or(1, |s| s.count);
                    HostOp::Lookup(HostLookup::load(&bundle, &prefix, l, streams)?)
                }
                Op::Mamba2(m) => HostOp::Mamba2(HostMamba::load(&bundle, &prefix, m)?),
                Op::Mlp(m) => {
                    let prefix = format!("{prefix}.");
                    HostOp::Mlp(HostMlp::load(&bundle, &prefix, m.activation, m.limit)?)
                }
                Op::Moe(m) => HostOp::Moe(HostMoe::load(&bundle, &prefix, m, &block.norm, h)?),
                Op::VectorAttention(a) => {
                    let place = page_len;
                    page_len += runs * PAGE_TOKENS * vector::token_len(a);
                    groups = GroupPlace::of(a, place).unwrap_or(groups);
                    HostOp::Vector(HostVector::load(&bundle, &prefix, a, place, groups)?)
                }
            };
            let output_norm = block.output_norm.as_ref();
            // The draft layers have a single stream, and a lookup writes to each one on its own.
            let mixed = layer.is_some() && !matches!(block.op, Op::Lookup(_));
            let streams = d.streams.filter(|_| mixed);
            blocks.push(HostBlock {
                norm: norm("input_norm", &block.norm, h)?,
                output_norm: output_norm.map(|n| norm("output_norm", n, h)).transpose()?,
                op,
                mix: streams
                    .map(|s| Mix::load(&bundle, &prefix, &s))
                    .transpose()?,
                early_read: match (&block.op, streams) {
                    (Op::Moe(m), Some(_)) if m.early => {
                        Some(read_weights(&bundle, &format!("{prefix}.early_read_mix"))?)
                    }
                    _ => None,
                },
                state,
                conditions: match (&passes, &d.loops, layer) {
                    (Some(passes), Some(l), Some(layer)) => passes.conditions(&bundle, l, layer)?,
                    _ => Vec::new(),
                },
                adapter: None,
            });
            let last = blocks.last_mut().expect("just added");
            if let Some(layer) = layer.filter(|_| !last.conditions.is_empty()) {
                let matrix = |name: &str| {
                    let name = format!("model.layers.{layer}.condition.{name}.weight");
                    bundle.dequantize(&name)
                };
                last.adapter = Some([matrix("down")?, matrix("up")?]);
            }
        }
        let repeated = passes.zip(d.loops.as_ref()).map(|(passes, l)| {
            let read = |kind: &str| bundle.dequantize(&format!("model.loops.update.{kind}"));
            Ok::<_, RuntimeError>(HostLoop {
                // Layers from the loop on have one block each.
                blocks: {
                    let first = (0..l.first).map(|layer| d.layer(layer).count()).sum();
                    first..first + l.layers
                },
                passes,
                eps: l.eps as f32,
                update: [read("weight")?, read("bias")?],
            })
        });
        let repeated = repeated.transpose()?;
        let count = |layers: std::ops::Range<usize>| -> usize {
            layers.map(|layer| d.layer(layer).count()).sum()
        };
        let cycles = d.cycles.map(|c| {
            let gate = |run: usize| {
                let read = |kind: &str| bundle.dequantize(&format!("model.cycles.{run}.{kind}"));
                Ok::<_, RuntimeError>((read("weight")?, read("bias")?[0]))
            };
            let first = count(0..c.first);
            Ok::<_, RuntimeError>(HostCycles {
                blocks: first..first + count(c.first..c.first + c.layers),
                gates: (0..c.count).map(gate).collect::<Result<_, _>>()?,
                eps: c.eps as f32,
                window: c.window,
            })
        });
        let cycles = cycles.transpose()?;
        let final_norm = HostNorm::load(&bundle, "model.norm.weight", &d.output.norm, h)?;
        let final_mix = d.streams.map(|s| Mix::load_end(&bundle, &s));
        let draft = d.draft.as_ref().map(|draft| {
            let name = |name: &str| format!("{}.{name}.weight", Decoder::DRAFT);
            let norm = |part: &str| HostNorm::load(&bundle, &name(part), &draft.norm, h);
            Ok::<_, RuntimeError>(HostDraft {
                embed_norm: norm("embed_norm")?,
                state_norm: norm("state_norm")?,
                inputs: bundle.dequantize(&name("in_proj"))?,
                norm: norm("norm")?,
            })
        });
        let head = if model.dimensions.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        Ok(Self {
            head: bundle.dequantize(head)?,
            limits: Limits {
                vocab: model.dimensions.vocab_size,
                recurrent: start.iter().any(|state| !state.is_empty()),
                ..limits
            },
            tables: vec![Vec::new(); limits.slots],
            slots: (0..limits.slots)
                .map(|_| Slot {
                    state: start.clone(),
                    drafted: Vec::new(),
                })
                .collect(),
            snapshots: vec![Vec::new(); limits.snapshots],
            start,
            pages: HashMap::new(),
            watched: Vec::new(),
            page_len,
            main: d.sequence(model.dimensions.num_layers).count(),
            blocks,
            repeated,
            cycles,
            draft: draft.transpose()?,
            states: Vec::new(),
            final_mix: final_mix.transpose()?.flatten(),
            reads: Vec::new(),
            shared: Shared::default(),
            picks: None,
            first_picks: HashMap::new(),
            final_norm,
            model,
            bundle,
        })
    }

    pub fn model(&self) -> &ModelRecipe {
        &self.model
    }

    fn attend(&mut self, at: usize, pass: usize, next: Next<'_>, x: &[f32]) -> Vec<f32> {
        let HostOp::Attention(w) = &self.blocks[at].op else {
            unreachable!("the caller matched the block");
        };
        let pos = next.pos;
        let a = &w.settings;
        let d = a.head_dim;
        let shared =
            decoder(&self.model).is_ok_and(|d| d.loops.as_ref().is_some_and(|l| l.share_keys));
        let pass = if shared { 0 } else { pass };
        // What a token leaves for later ones: keys, values, and its key in the index.
        let key = w.index.as_ref().map_or(Vec::new(), |index| index.key(x));
        let n = 2 * a.kv_heads * d;
        let len = n + key.len();
        let mut cache = Cache {
            pages: &mut self.pages,
            table: &self.tables[next.slot],
            place: w.place + pass * PAGE_TOKENS * len,
            len,
        };
        let mut q = linear(&w.queries, x);
        let mut k = linear(&w.keys, x);
        let v = linear(&w.values, x);
        let gates = w.gates.as_ref().map(|gates| linear(gates, x));
        let turns: Option<Vec<f32>> = a.rope_theta.map(|t| rotation(t, d, pos));
        for (part, heads) in [&mut q, &mut k].into_iter().enumerate() {
            for head in heads.chunks_exact_mut(d) {
                if let Some(norms) = &w.norms {
                    norms[part].apply(head);
                }
                if part == 0 {
                    head.iter_mut().for_each(|v| *v *= a.query_scale as f32);
                }
                if let Some(turns) = &turns {
                    turn(head, turns);
                }
            }
        }
        let own = cache.token(pos);
        own[..n / 2].copy_from_slice(&k);
        own[n / 2..n].copy_from_slice(&v);
        own[n..].copy_from_slice(&key);

        let first = a.window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let mut seen: Vec<Vec<f32>> = (first..=pos).map(|t| cache.token(t).to_vec()).collect();
        if let Some(index) = w.index.as_ref().filter(|i| seen.len() > i.settings.picks) {
            let keys: Vec<&[f32]> = seen.iter().map(|t| &t[n..]).collect();
            let picks = index.pick(x, &keys);
            seen = picks
                .into_iter()
                .map(|t| std::mem::take(&mut seen[t]))
                .collect();
        }
        let root = (d as f32).sqrt();
        let mut y = vec![0.0; q.len()];
        for (h, (q, y)) in q.chunks_exact(d).zip(y.chunks_exact_mut(d)).enumerate() {
            let kv = h / (a.heads / a.kv_heads) * d;
            let score = |t: &Vec<f32>| {
                let dot: f32 = q.iter().zip(&t[kv..]).map(|(a, b)| a * b).sum();
                dot / root
            };
            let mut weights: Vec<f32> = seen.iter().map(score).collect();
            softmax_inplace(&mut weights);
            for (weight, t) in weights.iter().zip(&seen) {
                for (y, v) in y.iter_mut().zip(&t[n / 2 + kv..]) {
                    *y += weight * v;
                }
            }
        }
        if let Some(gates) = gates {
            y.iter_mut().zip(gates).for_each(|(y, g)| *y *= sigmoid(g));
        }
        linear(&w.out, &y)
    }

    /// Run some blocks on the streams `x`. `pass` counts the passes of a loop that they are in.
    fn run(
        &mut self,
        blocks: std::ops::Range<usize>,
        pass: usize,
        next: Next<'_>,
        x: &mut [f32],
    ) -> Result<(), RuntimeError> {
        let mut early = None;
        for at in blocks.clone() {
            let block = &self.blocks[at];
            // Without a block in front, there is nothing that could have been written.
            let own_early = early.take().or_else(|| block.early_input(x));
            let behind = Some(at + 1).filter(|behind| blocks.contains(behind));
            early = behind.and_then(|behind| self.blocks[behind].early_input(x));
            let mut mix = block.mix.as_ref().map(|mix| mix.weights(x));
            if let Some(w) = mix
                .as_mut()
                .filter(|_| block.mix.as_ref().is_some_and(Mix::is_ahead))
            {
                std::mem::swap(&mut w.read, &mut self.reads);
            }
            let mut input = read_streams(x, mix.as_ref().map(|w| &w.read[..]));
            block.norm.apply(&mut input);
            if let (Some(c), Some([down, up])) = (block.conditions.get(pass), &block.adapter) {
                let changes = c.scale.iter().zip(&c.shift);
                input
                    .iter_mut()
                    .zip(changes)
                    .for_each(|(v, (scale, shift))| *v = *v * scale + shift);
                let mut hidden = linear(down, &input);
                hidden.iter_mut().zip(&c.adapter).for_each(|(v, f)| *v *= f);
                input
                    .iter_mut()
                    .zip(linear(up, &hidden))
                    .for_each(|(v, y)| *v += y);
            }
            let n = block.state;
            let state = &mut self.slots[next.slot].state[at][pass * n..][..n];
            let mut y = match &block.op {
                HostOp::Attention(_) => self.attend(at, pass, next, &input),
                HostOp::Delta(d) => d.apply(state, &input),
                HostOp::Latent(a) => {
                    let len = a.token_len();
                    let mut cache = Cache {
                        pages: &mut self.pages,
                        table: &self.tables[next.slot],
                        place: a.place + pass * PAGE_TOKENS * len,
                        len,
                    };
                    let inside = |c: &&HostCycles| c.blocks.contains(&at);
                    let cycles = self.cycles.as_ref().filter(inside);
                    let first = cycles.filter(|_| pass > 0).map(|c| FirstRun {
                        place: a.place,
                        picks: &self.first_picks[&at],
                        window: c.window,
                    });
                    let y = a.apply(&input, next.pos, &mut cache, &mut self.picks, first);
                    if cycles.is_some() && pass == 0 {
                        self.first_picks.insert(at, self.picks.clone());
                    }
                    y
                }
                HostOp::Lookup(l) => {
                    // It reads and writes every stream on its own.
                    l.apply(&self.bundle, next.tokens, x)?;
                    continue;
                }
                HostOp::Mamba2(m) => m.apply(state, &input),
                HostOp::Mlp(m) => m.apply(&input),
                HostOp::Moe(m) => m.apply(&input, own_early.as_deref()),
                HostOp::Vector(a) => {
                    let len = a.token_len();
                    let mut cache = Cache {
                        pages: &mut self.pages,
                        table: &self.tables[next.slot],
                        place: a.place,
                        len,
                    };
                    a.apply(&input, next.pos, &mut cache, &mut self.shared)
                }
            };
            let block = &self.blocks[at];
            if let Some(norm) = &block.output_norm {
                norm.apply(&mut y);
            }
            if let Some(c) = block.conditions.get(pass) {
                y.iter_mut().zip(&c.gate).for_each(|(y, gate)| *y *= gate);
            }
            match &mix {
                Some(w) => {
                    let (h, n) = (y.len(), w.write.len());
                    let old = x.to_vec();
                    for (i, x) in x.iter_mut().enumerate() {
                        let (to, channel) = (i / h, i % h);
                        let parts =
                            (0..n).map(|from| w.pass[from * n + to] * old[from * h + channel]);
                        *x = parts.sum::<f32>() + w.write[to] * y[channel];
                    }
                }
                None => x.iter_mut().zip(y).for_each(|(x, y)| *x += y),
            }
            // Of a loop, the last pass is shown.
            for (_, row) in self.watched.iter_mut().filter(|(block, _)| *block == at) {
                if pass == 0 {
                    row.push(Vec::new());
                }
                *row.last_mut().expect("just added") = x.to_vec();
            }
        }
        Ok(())
    }

    /// Advance a slot by one token and return its logits.
    fn forward(&mut self, next: Next<'_>) -> Result<Vec<f32>, RuntimeError> {
        let d = decoder(&self.model)?;
        let token = *next.tokens.last().expect("ends with the token");
        // All streams start the same, so the first block can just as well read only one of them.
        let count = d.streams.map_or(1, |s| s.count);
        let mut x = embedding(&self.bundle, d, token)?.repeat(count);
        self.reads = (0..count).map(|s| if s == 0 { 1.0 } else { 0.0 }).collect();
        let all = self.main;
        if let Some(repeated) = self.repeated.take() {
            let inner = repeated.blocks.clone();
            self.run(0..inner.start, 0, next, &mut x)?;
            let input = x.clone();
            let mut state = x.clone();
            for (pass, seam) in repeated.passes.seams.iter().enumerate() {
                let sum: Vec<f32> = state.iter().zip(&input).map(|(s, i)| s + i).collect();
                x.copy_from_slice(&sum);
                if pass > 0 {
                    let mean = sum.iter().map(|v| v * v).sum::<f32>() / sum.len() as f32;
                    let gain = 1.0 / (mean + repeated.eps).sqrt();
                    for (i, x) in x.iter_mut().enumerate() {
                        *x = *x * gain * seam.scale[i] + seam.shift[i] + seam.mix[i] * input[i];
                    }
                }
                self.run(inner.clone(), pass, next, &mut x)?;
                let [matrix, bias] = &repeated.update;
                let moves = linear(matrix, &sum);
                for (i, state) in state.iter_mut().enumerate() {
                    *state += seam.step[i] * sigmoid(moves[i] + bias[i]) * (x[i] - *state);
                }
            }
            x = state;
            self.repeated = Some(repeated);
            self.run(inner.end..all, 0, next, &mut x)?;
        } else if let Some(cycles) = &self.cycles {
            let (inner, eps) = (cycles.blocks.clone(), cycles.eps);
            let gates = cycles.gates.clone();
            self.run(0..inner.start, 0, next, &mut x)?;
            for (pass, (weights, bias)) in gates.iter().enumerate() {
                let input = x.clone();
                let mut normed = input.clone();
                normalize(&mut normed, None, eps);
                let share = sigmoid(dot(weights, &normed) + bias);
                self.run(inner.clone(), pass, next, &mut x)?;
                for (x, input) in x.iter_mut().zip(input) {
                    *x = input + share * (*x - input);
                }
            }
            self.run(inner.end..all, 0, next, &mut x)?;
        } else {
            self.run(0..all, 0, next, &mut x)?;
        }
        let mut x = match &self.final_mix {
            Some(mix) => read_streams(&x, Some(&mix.weights(&x).read)),
            None => read_streams(&x, Some(&self.reads)),
        };
        self.final_norm.apply(&mut x);
        let logits = self.logits(&x)?;
        if self.draft.is_some() {
            self.states.push(x);
        }
        Ok(logits)
    }

    fn logits(&self, x: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let mut logits = linear(&self.head, x);
        finish_logits(&decoder(&self.model)?.output, &mut logits);
        Ok(logits)
    }

    /// Continue `state` with the token that follows, at the position of the state.
    fn guess(
        &mut self,
        slot: usize,
        pos: usize,
        token: u32,
        state: &[f32],
    ) -> Result<Vec<f32>, RuntimeError> {
        let draft = self.draft.take().expect("the caller checked for it");
        let mut input = embedding(&self.bundle, decoder(&self.model)?, token)?;
        draft.embed_norm.apply(&mut input);
        let mut state = state.to_vec();
        draft.state_norm.apply(&mut state);
        input.extend(state);
        let mut x = linear(&draft.inputs, &input);
        let next = Next {
            slot,
            pos,
            tokens: &[token],
        };
        self.run(self.main..self.blocks.len(), 0, next, &mut x)?;
        draft.norm.apply(&mut x);
        self.draft = Some(draft);
        Ok(x)
    }
}

impl Executor for HostBlocks {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn snapshot_bytes(&self) -> usize {
        self.start.iter().map(|state| state.len() * 4).sum()
    }

    fn clear_slot(&mut self, slot: usize) {
        self.slots[slot].state = self.start.clone();
        self.slots[slot].drafted.clear();
    }

    fn save_snapshot(&mut self, slot: usize, id: usize) {
        self.snapshots[id] = self.slots[slot].state.clone();
    }

    fn load_snapshot(&mut self, id: usize, slot: usize) {
        self.slots[slot].state = self.snapshots[id].clone();
        self.slots[slot].drafted.clear();
    }

    fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
        let table = &mut self.tables[slot];
        table.resize(table.len().max(index + 1), PageId::MAX);
        table[index] = page;
        let len = self.page_len;
        self.pages.entry(page).or_insert_with(|| vec![0.0; len]);
    }

    fn free_page(&mut self, page: PageId) {
        self.pages.remove(&page);
    }

    fn watch(&mut self, layers: &[usize]) -> Result<(), RuntimeError> {
        let ends = ends(&self.model, layers)?;
        self.watched = ends.into_iter().map(|end| (end, Vec::new())).collect();
        Ok(())
    }

    fn watched(&self) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let rows = self.watched.iter().flat_map(|(_, rows)| rows);
        Ok(rows.cloned().collect())
    }

    fn raw_embedding(&self, token: u32) -> Result<Vec<f32>, RuntimeError> {
        Ok(self
            .bundle
            .row("model.embed_tokens.weight", token as usize)?)
    }

    fn project_lm_head_host(&self, hidden: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let h = self.model.dimensions.hidden_size;
        if h == 0 || !hidden.len().is_multiple_of(h) {
            return Err(RuntimeError::Model(format!(
                "lm_head input length {} is not a multiple of hidden_size {h}",
                hidden.len()
            )));
        }
        let rows = hidden.len() / h;
        let vocab = self.model.dimensions.vocab_size;
        let mut out = Vec::with_capacity(rows * vocab);
        for row in hidden.chunks_exact(h) {
            out.extend_from_slice(&linear(&self.head, row));
        }
        Ok(out)
    }

    fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
        self.limits.check(segments)?;
        self.states.clear();
        self.watched.iter_mut().for_each(|(_, rows)| rows.clear());
        let mut outputs = Vec::new();
        for s in segments {
            let slot = &mut self.slots[s.slot];
            if !slot.drafted.is_empty() {
                slot.state = slot.drafted.swap_remove(s.replay);
                slot.drafted.clear();
            }
            let mut tokens = s.previous.to_vec();
            for (i, &token) in s.tokens.iter().enumerate() {
                tokens.push(token);
                let logits = self.forward(Next {
                    slot: s.slot,
                    pos: s.pos + i,
                    tokens: &tokens,
                })?;
                let last = i + 1 == s.tokens.len();
                if i + 1 >= s.certain && s.certain < s.tokens.len() {
                    let slot = &mut self.slots[s.slot];
                    slot.drafted.push(slot.state.clone());
                }
                if s.outputs == Outputs::All || (s.outputs == Outputs::Last && last) {
                    outputs.push(if s.greedy {
                        Output::Best(top1_argmax(&logits) as u32)
                    } else {
                        Output::Logits(logits)
                    });
                }
            }
        }
        Ok(outputs)
    }
    fn draft_pass(
        &mut self,
        segments: &[DraftSegment<'_>],
    ) -> Result<Vec<Prediction>, RuntimeError> {
        let fail = |why: &str| Err(RuntimeError::Model(why.into()));
        if self.draft.is_none() {
            return fail("the model has no draft layers");
        }
        let states = std::mem::take(&mut self.states);
        let mut predictions = Vec::new();
        for s in segments {
            for (i, &token) in s.tokens.iter().enumerate() {
                let Some(state) = states.get(s.source + i) else {
                    return fail("a draft pass continues rows that do not exist");
                };
                let state = self.guess(s.slot, s.pos + i, token, state)?;
                if i + 1 == s.tokens.len() && s.wanted != Wanted::Nothing {
                    let mut logits = self.logits(&state)?;
                    logits.truncate(DRAFT_VOCAB);
                    predictions.push(if s.wanted == Wanted::Best {
                        let best = top1_argmax(&logits);
                        softmax_inplace(&mut logits);
                        Prediction::Best(best as u32, logits[best])
                    } else {
                        Prediction::Logits(logits)
                    });
                }
                self.states.push(state);
            }
        }
        Ok(predictions)
    }
}
