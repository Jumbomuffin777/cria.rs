//! Engines for models that are described as a list of blocks.
//!
//! [`HostBlocks`] computes everything in full precision on the CPU and is the measure for
//! [`BlockEngine`], which runs batched steps on the device. Both are [`Executor`](crate::Executor)s,
//! so the scheduler, the server and the drafters work with either.

mod device;
mod host;
pub(crate) mod linear;
mod lookup;
mod numpy;

pub use device::BlockEngine;
pub use host::HostBlocks;

use crate::RuntimeError;
use crate::math::{sigmoid, silu, softplus};
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::{
    Decoder, DeltaProduct, Loops, Mixing, ModelRecipe, Norm, Output, Positions, StepOrder, Streams,
};

fn decoder(model: &ModelRecipe) -> Result<&Decoder, RuntimeError> {
    let decoder = model.decoder.as_ref();
    decoder.ok_or_else(|| RuntimeError::Model("the model is not described by blocks".into()))
}

/// Index of the last block of each of these layers.
fn ends(model: &ModelRecipe, layers: &[usize]) -> Result<Vec<usize>, RuntimeError> {
    let d = decoder(model)?;
    let blocks: Vec<usize> = d
        .sequence(model.dimensions.num_layers)
        .map(|(layer, _)| layer)
        .collect();
    let end = |layer: &usize| blocks.iter().rposition(|l| l == layer);
    let ends: Option<Vec<_>> = layers.iter().map(end).collect();
    ends.ok_or_else(|| RuntimeError::Model(format!("the model has no layers {layers:?}")))
}

/// Factors of a norm over `n` channels with their offset applied. Norms without weights get ones.
fn norm_factors(
    bundle: &OcpBundle,
    name: &str,
    norm: &Norm,
    n: usize,
) -> Result<Vec<f32>, RuntimeError> {
    if !norm.weight {
        return Ok(vec![1.0; n]);
    }
    let mut factors = bundle.dequantize(name)?;
    factors.iter_mut().for_each(|f| *f += norm.offset);
    Ok(factors)
}

/// Bring `x` to length one per channel, and weight its channels.
fn normalize(x: &mut [f32], factors: Option<&[f32]>, eps: f32) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let gain = 1.0 / (mean + eps).sqrt();
    match factors {
        Some(factors) => x.iter_mut().zip(factors).for_each(|(v, f)| *v *= gain * f),
        None => x.iter_mut().for_each(|v| *v *= gain),
    }
}

/// The embedding of a token, as the first block or a draft layer reads it.
fn embedding(bundle: &OcpBundle, d: &Decoder, token: u32) -> Result<Vec<f32>, RuntimeError> {
    let mut x = bundle.row("model.embed_tokens.weight", token as usize)?;
    if let Some(norm) = &d.input_norm {
        normalize(&mut x, None, norm.eps as f32);
    }
    Ok(x)
}

/// How a block mixes several residual streams.
enum Mix {
    Fixed(FixedMix),
    Hyper(HyperMix),
}

impl Mix {
    /// Read the weights of the block with this prefix.
    fn load(bundle: &OcpBundle, prefix: &str, s: &Streams) -> Result<Self, RuntimeError> {
        let logits = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        Ok(match s.mixing {
            Mixing::Fixed { max_forget } => {
                let keep = |x: f32| 1.0 - max_forget as f32 * sigmoid(-x);
                let write = logits("write_mix")?;
                Self::Fixed(FixedMix {
                    read: read_weights(bundle, &format!("{prefix}.read_mix"))?,
                    write: write.into_iter().map(|x| 2.0 * sigmoid(x)).collect(),
                    keep: logits("keep_mix")?.into_iter().map(keep).collect(),
                })
            }
            Mixing::Hyper { .. } | Mixing::Balanced { .. } => {
                Self::Hyper(HyperMix::load(bundle, prefix, s)?)
            }
        })
    }

    /// Read how the end of the model weights the streams. The last block has already found that out if
    /// they are balanced.
    fn load_end(bundle: &OcpBundle, s: &Streams) -> Result<Option<Self>, RuntimeError> {
        Ok(match s.mixing {
            Mixing::Fixed { .. } => Some(Self::Fixed(FixedMix {
                read: read_weights(bundle, "model.read_mix")?,
                write: Vec::new(),
                keep: Vec::new(),
            })),
            Mixing::Hyper { .. } => Some(Self::Hyper(HyperMix::load(bundle, "model", s)?)),
            Mixing::Balanced { .. } => None,
        })
    }
}

/// Weights of a sum of streams that are the same for every token.
fn read_weights(bundle: &OcpBundle, name: &str) -> Result<Vec<f32>, RuntimeError> {
    Ok(bundle.dequantize(name)?.into_iter().map(sigmoid).collect())
}

/// A factor for each stream, whatever the token.
struct FixedMix {
    /// Weights of the sum that the block reads.
    read: Vec<f32>,
    /// Weights with which its output is added.
    write: Vec<f32>,
    /// What stays of a stream when the block writes to it.
    keep: Vec<f32>,
}

/// Weights that a matrix makes from the streams of a token. The end of the model has none for writing.
struct HyperMix {
    /// Number of streams.
    count: usize,
    /// One row for every stream to read, and then one for every stream to write. Streams that are balanced
    /// have more rows, for what passes over from each stream to each.
    matrix: Vec<f32>,
    /// Factors of the products for reading, writing and passing over, and what is added to each product
    /// then.
    scale: Vec<f32>,
    bias: Vec<f32>,
    /// Largest weight for writing.
    magnitude: f32,
    /// Added to the weights for reading, and also to those for writing or for passing over.
    least: f32,
    eps: f32,
    /// How often the weights for passing over are balanced, if there are any.
    rounds: Option<usize>,
}

impl HyperMix {
    fn load(bundle: &OcpBundle, prefix: &str, s: &Streams) -> Result<Self, RuntimeError> {
        let (magnitude, least, eps, rounds) = match s.mixing {
            Mixing::Hyper {
                magnitude,
                least,
                eps,
            } => (magnitude, least, eps, None),
            Mixing::Balanced {
                magnitude,
                least,
                rounds,
                eps,
            } => (magnitude, least, eps, Some(rounds)),
            Mixing::Fixed { .. } => unreachable!("the caller matched the kind"),
        };
        let read = |part: &str| bundle.dequantize(&format!("{prefix}.hyper_connection.{part}"));
        Ok(Self {
            matrix: read("weight")?,
            scale: read("scale")?,
            bias: read("bias")?,
            count: s.count,
            magnitude: magnitude as f32,
            least: least as f32,
            eps: eps as f32,
            rounds,
        })
    }
}

/// Vectors by which a block learns which pass of a loop it is in.
struct Condition {
    /// Factors and offsets of the block's normalized input.
    scale: Vec<f32>,
    shift: Vec<f32>,
    /// Factors inside the block's adapter.
    adapter: Vec<f32>,
    /// Factors of the block's output.
    gate: Vec<f32>,
}

/// How a pass begins and ends.
struct Seam {
    /// Factors, including those of the norm, and offsets of what the pass reads.
    scale: Vec<f32>,
    shift: Vec<f32>,
    /// Weights of the loop's input, which is added again.
    mix: Vec<f32>,
    /// Largest part of the way that the state moves to the result.
    step: Vec<f32>,
}

/// The settings of a loop, worked out for every pass.
struct Passes {
    /// A vector for every pass, and then one for the blocks behind the loop.
    codes: Vec<Vec<f32>>,
    seams: Vec<Seam>,
}

impl Passes {
    fn load(bundle: &OcpBundle, l: &Loops) -> Result<Self, RuntimeError> {
        let apply = |name: &str, x: &[f32]| head(bundle, &format!("model.loops.{name}"), x);
        let half = l.condition / 2;
        let wave = |value: f32| {
            let angle = move |i: usize| {
                let speed = (-(100f32.ln()) * i as f32 / half as f32).exp();
                value * speed * 100.0
            };
            let cosines = (0..half).map(move |i| angle(i).cos());
            cosines.chain((0..half).map(move |i| angle(i).sin()))
        };
        let budget = l.passes.min(l.most) as f32 / l.most as f32;
        let code = |t: usize| {
            let progress = ((t + 1).min(l.passes)) as f32 / l.passes as f32;
            let input: Vec<f32> = wave(progress).chain(wave(budget)).collect();
            let mut hidden = apply("conditioner.0", &input)?;
            hidden.iter_mut().for_each(|v| *v = silu(*v));
            apply("conditioner.2", &hidden)
        };
        let codes: Vec<Vec<f32>> = (0..=l.passes).map(code).collect::<Result<_, _>>()?;

        let norm = bundle.dequantize("model.loops.entry_norm.weight")?;
        let rates = bundle.dequantize("model.loops.update_rate")?;
        let seam = |t: usize| {
            let scale = apply("entry_scale", &codes[t])?;
            // Without training, the first pass counts fully and later ones not at all.
            let prior = if t == 0 { 1.0 } else { 0.0 };
            let exit = apply("exit_gate", &codes[t])?;
            let step = exit.iter().zip(&rates);
            Ok::<_, RuntimeError>(Seam {
                scale: scale
                    .iter()
                    .zip(&norm)
                    .map(|(s, n)| (1.0 + s) * n)
                    .collect(),
                shift: apply("entry_shift", &codes[t])?,
                mix: apply("input_mix", &codes[t])?,
                step: step.map(|(e, r)| (prior + e) * softplus(*r)).collect(),
            })
        };
        let seams = (0..l.passes).map(seam).collect::<Result<_, _>>()?;
        Ok(Self { codes, seams })
    }

    /// What the block of `layer` learns, for each of the codes that concern it.
    fn conditions(
        &self,
        bundle: &OcpBundle,
        l: &Loops,
        layer: usize,
    ) -> Result<Vec<Condition>, RuntimeError> {
        let codes = if layer < l.first {
            &[]
        } else if layer < l.first + l.layers {
            &self.codes[..l.passes]
        } else {
            &self.codes[l.passes..]
        };
        let condition = |code: &Vec<f32>| {
            let apply = |name: &str| {
                let prefix = format!("model.layers.{layer}.condition.{name}");
                head(bundle, &prefix, code)
            };
            let around_one = |v: Vec<f32>| v.into_iter().map(|v| 1.0 + v).collect();
            Ok(Condition {
                scale: around_one(apply("scale")?),
                shift: apply("shift")?,
                adapter: apply("adapter")?,
                gate: around_one(apply("gate")?),
            })
        };
        codes.iter().map(condition).collect()
    }
}

/// A small matrix with a bias, applied on the CPU.
fn head(bundle: &OcpBundle, prefix: &str, x: &[f32]) -> Result<Vec<f32>, RuntimeError> {
    let mut y = linear(&bundle.dequantize(&format!("{prefix}.weight"))?, x);
    let bias = bundle.dequantize(&format!("{prefix}.bias"))?;
    y.iter_mut().zip(bias).for_each(|(y, b)| *y += b);
    Ok(y)
}

/// Convolution weights of a DeltaProduct block: those of the queries, then keys, then values.
fn delta_convolution(
    bundle: &OcpBundle,
    prefix: &str,
    p: &DeltaProduct,
) -> Result<Vec<f32>, RuntimeError> {
    let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}.weight"));
    Ok(match p.order {
        StepOrder::StepsFirst => {
            let all = read("conv1d")?;
            let (values, rest) = all.split_at(p.steps * p.values() * p.kernel);
            let (keys, queries) = rest.split_at(p.steps * p.keys() * p.kernel);
            [queries, keys, values].concat()
        }
        StepOrder::HeadsFirst => [read("q_conv1d")?, read("k_conv1d")?, read("v_conv1d")?].concat(),
    })
}

/// Angle per token of each pair of channels.
fn speeds(p: &Positions, dim: usize) -> Vec<f64> {
    let plain = |i: usize| p.theta.powf(-((2 * i) as f64) / dim as f64);
    let all = (0..dim / 2).map(plain);
    let Some(yarn) = p.yarn else {
        return all.collect();
    };
    // The pair that makes this many turns within the original context
    let pair = |rotations: f64| {
        let longest = yarn.original as f64 / (rotations * std::f64::consts::TAU);
        dim as f64 * longest.ln() / (2.0 * p.theta.ln())
    };
    let low = pair(yarn.fast).floor().max(0.0);
    let high = pair(yarn.slow).ceil().min((dim - 1) as f64);
    let width = (high - low).max(1e-3);
    let slowed = |(i, speed): (usize, f64)| {
        let share = ((i as f64 - low) / width).clamp(0.0, 1.0);
        speed * (share / yarn.factor + 1.0 - share)
    };
    all.enumerate().map(slowed).collect()
}

/// Cosines, then sines, of all angles at position `pos`.
fn turns(speeds: &[f64], pos: usize) -> impl Iterator<Item = f32> {
    let angle = move |speed: &f64| (pos as f64 * speed) as f32;
    let cosines = speeds.iter().map(move |speed| angle(speed).cos());
    cosines.chain(speeds.iter().map(move |speed| angle(speed).sin()))
}

/// The same for heads of `dim` channels with plain rotary positions.
fn rotation(theta: f64, dim: usize, pos: usize) -> Vec<f32> {
    let positions = Positions { theta, yarn: None };
    turns(&speeds(&positions, dim), pos).collect()
}

/// Turn the products of the output matrix into logits.
fn finish_logits(output: &Output, logits: &mut [f32]) {
    let scale = output.scale as f32;
    match output.cap.map(|cap| cap as f32) {
        Some(cap) => logits
            .iter_mut()
            .for_each(|x| *x = cap * (*x * scale / cap).tanh()),
        None if scale != 1.0 => logits.iter_mut().for_each(|x| *x *= scale),
        None => {}
    }
}
