//! Weight matrices on the device.

use crate::RuntimeError;
use crate::expert_cache::upload_parts;
use cria_kernels::batch::gemm::{Fuse, Geometry, Matrix, RowCount, gemm};
use cria_kernels::blocks::experts::{Stack, StackFormat};
use cria_kernels::blocks::latent::HeadMatrices;
use cria_kernels::blocks::product::{Columns, Fp4Matrix, Int4Matrix, product_fp4, product_int4};
use cria_ocp::{OcpBundle, TensorView};
use cria_recipes::QuantFormat;
use cubecl::prelude::*;
use cubecl::server::Handle;

enum Weights {
    /// BF16 and MXFP8
    Wide(Matrix),
    /// NVFP4 and MXFP4
    Fp4(Fp4Matrix),
    /// Affine unsigned 4-bit (`fractional_q4`, gs=256)
    Int4(Int4Matrix),
}

/// Matrices that read the same input and write their outputs side by side. Those with the same format
/// and factor are one product.
pub(crate) struct Linear {
    parts: Vec<(Weights, usize)>,
    /// Columns of all outputs together.
    pub(crate) m: usize,
}

/// A value of a BF16 or MXFP8 matrix as BF16, which holds all of them exactly.
fn bf16_bits(value: &f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Rows and columns of a matrix that the kernels can read.
fn shape(v: &TensorView<'_>) -> Result<(usize, usize), RuntimeError> {
    let e = v.entry;
    match (&e.logical_shape[..], e.padded_shape.last()) {
        (&[m, k], Some(&padded)) if k == padded => Ok((m, k)),
        _ => Err(RuntimeError::Model(format!(
            "{} needs a multiple of 32 columns",
            e.name
        ))),
    }
}

fn upload(client: &Client, group: &[TensorView<'_>]) -> Result<Weights, RuntimeError> {
    let first = group[0].entry;
    let k = shape(&group[0])?.1;
    let m = group.iter().map(|v| v.entry.logical_shape[0]).sum();
    let data: Vec<_> = group.iter().map(|v| v.data).collect();
    let scales: Vec<_> = group.iter().map(|v| v.scales).collect();
    let data = upload_parts(client, &data);
    let four_bit = |factor| {
        Weights::Fp4(Fp4Matrix {
            data: data.clone(),
            scales: upload_parts(client, &scales),
            m,
            k,
            factor,
        })
    };
    let wide = |scales| {
        Weights::Wide(Matrix {
            data: data.clone(),
            scales,
            m,
            k,
        })
    };
    let int4 = || {
        let interleaved = if group.iter().all(|v| v.offsets.is_empty()) {
            upload_parts(client, &scales)
        } else {
            let total: usize = group.iter().map(|v| v.scales.len() + v.offsets.len()).sum();
            let mut buf = Vec::with_capacity(total);
            for v in group {
                if v.offsets.is_empty() {
                    buf.extend_from_slice(v.scales);
                } else {
                    for (s, o) in v
                        .scales
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(v.offsets.as_chunks::<2>().0)
                    {
                        buf.extend_from_slice(s);
                        buf.extend_from_slice(o);
                    }
                }
            }
            upload_parts(client, &[&buf])
        };
        Weights::Int4(Int4Matrix {
            data: data.clone(),
            scales: interleaved,
            m,
            k,
        })
    };
    Ok(match first.format {
        QuantFormat::Bf16 => wide(None),
        QuantFormat::Mxfp8E4m3 => wide(Some(upload_parts(client, &scales))),
        QuantFormat::Mxfp4E2m1 => four_bit(None),
        QuantFormat::Nvfp4E2m1 => four_bit(Some(first.tensor_scale.unwrap_or(1.0))),
        QuantFormat::FractionalQ4 => int4(),
        other => {
            return Err(RuntimeError::Model(format!(
                "{} is {}, which no product can read",
                first.name,
                other.as_str()
            )));
        }
    })
}

/// Put matrices of the same shape and format behind each other, one per expert.
pub(super) fn load_stack(
    client: &Client,
    bundle: &OcpBundle,
    names: Vec<String>,
) -> Result<(StackFormat, Stack), RuntimeError> {
    let views = names
        .iter()
        .map(|name| Ok(bundle.tensor_view(name)?))
        .collect::<Result<Vec<_>, RuntimeError>>()?;
    let first = &views[0];
    let format = match first.entry.format {
        QuantFormat::Mxfp4E2m1 => StackFormat::Mxfp4,
        QuantFormat::Nvfp4E2m1 => StackFormat::Nvfp4,
        QuantFormat::Bf16 => StackFormat::Bf16,
        QuantFormat::Mxfp8E4m3 => StackFormat::Mxfp8,
        other => {
            return Err(RuntimeError::Model(format!(
                "experts cannot be {}",
                other.as_str()
            )));
        }
    };
    for v in &views {
        if v.entry.format != first.entry.format || shape(v)? != shape(first)? {
            return Err(RuntimeError::Model(format!(
                "{} differs from {}",
                v.entry.name, first.entry.name
            )));
        }
    }
    let data: Vec<_> = views.iter().map(|v| v.data).collect();
    // The scales of an NVFP4 expert start with its factor.
    let factor = |v: &TensorView<'_>| v.entry.tensor_scale.unwrap_or(1.0).to_le_bytes();
    let factors: Vec<_> = views.iter().map(factor).collect();
    let mut scales = Vec::new();
    for (v, factor) in views.iter().zip(&factors) {
        if format == StackFormat::Nvfp4 {
            scales.push(&factor[..]);
        }
        scales.push(v.scales);
    }
    if format == StackFormat::Bf16 {
        scales = vec![&[0; 4]];
    }
    let stack = Stack {
        data: upload_parts(client, &data),
        scales: upload_parts(client, &scales),
    };
    Ok((format, stack))
}

/// The matrices with which heads make keys and values from a kept vector, `[heads * (plain + value),
/// latent]`, for [`attend`](cria_kernels::blocks::latent::attend): first those of the keys, transposed, and
/// then those of the values, as BF16.
pub(super) fn load_heads(
    client: &Client,
    bundle: &OcpBundle,
    name: &str,
    plain: usize,
    value: usize,
) -> Result<[HeadMatrices; 2], RuntimeError> {
    let view = bundle.tensor_view(name)?;
    let (rows, latent) = shape(&view)?;
    if !matches!(
        view.entry.format,
        QuantFormat::Bf16 | QuantFormat::Mxfp8E4m3
    ) {
        return Err(RuntimeError::Model(format!(
            "{name} has to be BF16 or MXFP8"
        )));
    }
    let (mut keys, mut values) = (Vec::new(), Vec::new());
    for head in bundle
        .dequantize(name)?
        .chunks_exact((plain + value) * latent)
    {
        let (own, rest) = head.split_at(plain * latent);
        for channel in 0..latent {
            let column = own.iter().skip(channel).step_by(latent);
            keys.extend(column.map(bf16_bits));
        }
        values.extend(rest.iter().map(bf16_bits));
    }
    let matrices = |all: Vec<u16>, m, k| HeadMatrices {
        data: client.create_from_slice(bytemuck::cast_slice(&all)),
        scales: None,
        heads: rows / (plain + value),
        m,
        k,
    };
    Ok([
        matrices(keys, latent, plain),
        matrices(values, value, latent),
    ])
}

/// A matrix whose rows belong to `groups` groups. Each of them reads its own part of the input.
pub(super) fn load_groups(
    client: &Client,
    bundle: &OcpBundle,
    name: &str,
    groups: usize,
) -> Result<HeadMatrices, RuntimeError> {
    let view = bundle.tensor_view(name)?;
    let (rows, k) = shape(&view)?;
    let coded = match view.entry.format {
        QuantFormat::Bf16 => false,
        QuantFormat::Mxfp8E4m3 => true,
        _ => {
            return Err(RuntimeError::Model(format!(
                "{name} has to be BF16 or MXFP8"
            )));
        }
    };
    Ok(HeadMatrices {
        data: upload_parts(client, &[view.data]),
        scales: coded.then(|| upload_parts(client, &[view.scales])),
        heads: groups,
        m: rows / groups,
        k,
    })
}

impl Linear {
    /// Load one or more matrices with identical input width `k` from pre-opened tensor views.
    pub(crate) fn from_views(
        client: &Client,
        views: &[TensorView<'_>],
    ) -> Result<Self, RuntimeError> {
        let k = shape(&views[0])?.1;
        for view in views {
            if shape(view)?.1 != k {
                return Err(RuntimeError::Model(format!(
                    "{} does not fit the input of {}",
                    view.entry.name, views[0].entry.name
                )));
            }
        }
        let format = |v: &TensorView<'_>| v.entry.format;
        let wide = |v| matches!(format(v), QuantFormat::Bf16 | QuantFormat::Mxfp8E4m3);
        if views.iter().any(|v| format(v) != format(&views[0])) && views.iter().all(wide) {
            // No product reads both formats.
            let mut values = Vec::new();
            for view in views {
                let dq = cria_ocp::dequantize_tensor_planes(
                    view.data,
                    view.scales,
                    view.offsets,
                    view.entry.tensor_scale,
                    &view.entry.logical_shape,
                    &view.entry.padded_shape,
                    view.entry.format,
                )?;
                values.extend(dq.iter().map(bf16_bits));
            }
            let m = values.len() / k;
            let matrix = Matrix {
                data: client.create_from_slice(bytemuck::cast_slice(&values)),
                scales: None,
                m,
                k,
            };
            return Ok(Self {
                parts: vec![(Weights::Wide(matrix), 0)],
                m,
            });
        }
        let mut parts = Vec::new();
        let mut m = 0;
        let same = |a: &TensorView<'_>, b: &TensorView<'_>| {
            let kind =
                |v: &TensorView<'_>| (v.entry.format, v.entry.tensor_scale.map(f32::to_bits));
            kind(a) == kind(b)
        };
        for group in views.chunk_by(same) {
            parts.push((upload(client, group)?, m));
            m += group
                .iter()
                .map(|v| v.entry.logical_shape[0])
                .sum::<usize>();
        }
        if parts.len() > 1 && parts.iter().any(|(w, _)| matches!(w, Weights::Wide(_))) {
            return Err(RuntimeError::Model(format!(
                "{} and its neighbors need the same format",
                views[0].entry.name
            )));
        }
        Ok(Self { parts, m })
    }

    pub(super) fn load(
        client: &Client,
        bundle: &OcpBundle,
        names: &[String],
    ) -> Result<Self, RuntimeError> {
        let views = names
            .iter()
            .map(|name| Ok(bundle.tensor_view(name)?))
            .collect::<Result<Vec<_>, RuntimeError>>()?;
        Self::from_views(client, &views)
    }

    /// Only the first `rows` rows of a matrix with more of them, sharing its memory. Four-bit matrices
    /// are always used whole.
    pub(super) fn first_rows(&self, rows: usize) -> Option<Self> {
        let [(Weights::Wide(w), _)] = &self.parts[..] else {
            return None;
        };
        let first = |data: &Handle, per_row: usize| {
            let rest = data.size_in_used() - (rows * per_row) as u64;
            data.clone().offset_end(rest)
        };
        (w.m > rows).then(|| Self {
            parts: vec![(
                Weights::Wide(Matrix {
                    data: first(&w.data, if w.scales.is_some() { w.k } else { 2 * w.k }),
                    scales: w.scales.as_ref().map(|s| first(s, w.k / 32)),
                    m: rows,
                    k: w.k,
                }),
                0,
            )],
            m: rows,
        })
    }

    /// Write `[rows, m]` outputs.
    pub(crate) fn run(&self, client: &Client, x: &Handle, out: &Handle, rows: &RowCount) {
        for (weights, offset) in &self.parts {
            match weights {
                Weights::Wide(w) => {
                    let g = wide_geometry(w, rows.capacity);
                    gemm(client, w, x.clone(), out.clone(), rows, g, Fuse::None);
                }
                Weights::Fp4(w) => {
                    let to = Columns {
                        stride: self.m,
                        offset: *offset,
                    };
                    let g = four_bit_geometry(w.m, rows.capacity);
                    product_fp4(client, w, x, out, to, rows, g);
                }
                Weights::Int4(w) => {
                    let to = Columns {
                        stride: self.m,
                        offset: *offset,
                    };
                    let g = four_bit_geometry(w.m, rows.capacity);
                    product_int4(client, w, x, out, to, rows, g);
                }
            }
        }
    }
}

/// Few, wide rows are split so that enough planes take part.
fn wide_geometry(w: &Matrix, rows: usize) -> Geometry {
    let huge = w.m > 1 << 16;
    Geometry {
        tile: rows.min(if huge { 16 } else { 8 }),
        run: if w.m <= 512 || huge { 4 } else { 2 },
        split: w.m <= 512,
    }
}

/// Reading a huge matrix takes longer than using it, so more rows share each read.
/// Up to 16 batch rows (e.g. DFlash-2 block verification) share one read of the 4-bit weights.
/// Few, wide rows are split across the whole cube so enough blocks run in parallel.
fn four_bit_geometry(m: usize, rows: usize) -> Geometry {
    let huge = m > 1 << 16;
    let split = m <= 512;
    let tile = rows.min(if split { 8 } else { 16 });
    let run = if split {
        2
    } else if tile == 1 || (huge && tile <= 8) {
        4
    } else {
        2
    };
    Geometry { tile, run, split }
}
