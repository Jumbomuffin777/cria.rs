//! Products with four-bit weights: `[m, k]` codes times `[rows, k]` activations.

use crate::batch::gemm::{Geometry, ROW_GROUP, RowCount};
use crate::batch::moe::add_four;
use crate::batch::{UNITS, arg};
use crate::ops::dequant::{
    dot_mxfp4_word, dot_u4_word, e2m1_nibble_to_f32_cube, e4m3_byte_to_f32_cube,
    f16_u16_to_f32_cube, load_ue8m0_scale, sum_vec4,
};
use crate::rows::{self, row_lanes, row_sum, rows_of};
use cubecl::{prelude::*, server::Handle};
use std::cmp::min;

/// Scale of a block of 16 codes (NVFP4) or 32 codes (MXFP4).
#[cube]
fn scale_of(scales: &[u32], block: u32, #[comptime] nv: bool) -> f32 {
    if nv {
        let word = scales[(block / 4u32) as usize];
        e4m3_byte_to_f32_cube(word >> ((block & 3u32) * 8u32))
    } else {
        load_ue8m0_scale(scales, block as usize)
    }
}

/// A row (or a full cube when `split`) computes `run` weight rows for `tile` batch rows.
/// Each lane takes 16 neighboring columns (two `u32` words = 1 NVFP4 block, or half an MXFP4 block),
/// decoding weights in registers without shared-memory table lookups.
///
/// The per-block summation order (`dot_mxfp4_word(w0) + dot_mxfp4_word(w1)`, then `* scale`) is
/// identical for `tile == 1` and `tile > 1`, so decode and chunked prefill produce bit-identical logits.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn four_bit_blocks(
    w: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    step: &[u32],
    m: u32,
    k: u32,
    stride: u32,
    offset: u32,
    factor: f32,
    #[comptime] rows_at: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] split: bool,
    #[comptime] nv: bool,
) {
    let lanes = row_lanes().comptime();
    let planes = rows_of(UNITS).comptime();
    let group = if split {
        CUBE_POS_X
    } else {
        CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y
    };
    let first = group * run as u32;
    let batch = CUBE_POS_Y * tile as u32;
    if first >= m || batch >= step[rows_at] {
        terminate!();
    }
    let mut partial = Shared::<[f32]>::new_slice(if split { planes * run * tile } else { 1 });
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let blocks = k / 16u32;
    let columns = k / 4u32;
    let next = comptime!(if split { UNITS as u32 } else { lanes as u32 });
    let mut j = if split { UNIT_POS } else { UNIT_POS_X };
    if comptime!(tile == 1) {
        while j < blocks {
            let from = batch * columns + 4u32 * j;
            let x0 = x[from as usize];
            let x1 = x[(from + 1u32) as usize];
            let x2 = x[(from + 2u32) as usize];
            let x3 = x[(from + 3u32) as usize];
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let at = row * blocks + j;
                let codes = w[at as usize];
                let scale = scale_of(scales, if nv { at } else { at / 2u32 }, nv);
                let sum = dot_mxfp4_word(codes.extract(0usize), x0, x1)
                    + dot_mxfp4_word(codes.extract(1usize), x2, x3);
                acc[i] += sum * scale;
            }
            j += next;
        }
    } else {
        let mut weights = Array::<f32>::new(16usize);
        while j < blocks {
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let at = row * blocks + j;
                let codes = w[at as usize];
                let scale = scale_of(scales, if nv { at } else { at / 2u32 }, nv);
                let w0 = codes.extract(0usize);
                let w1 = codes.extract(1usize);
                #[unroll]
                for n in 0..8usize {
                    weights[n] = e2m1_nibble_to_f32_cube(w0 >> (4 * n) as u32);
                }
                #[unroll]
                for n in 0..8usize {
                    weights[8 + n] = e2m1_nibble_to_f32_cube(w1 >> (4 * n) as u32);
                }
                #[unroll]
                for g in 0..tile.div_ceil(ROW_GROUP) {
                    if active > (g * ROW_GROUP) as u32 {
                        #[unroll]
                        for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                            let from = (batch + t as u32) * columns + 4u32 * j;
                            let s0 = add_four(
                                add_four(0.0f32, &weights, 0usize, x[from as usize]),
                                &weights,
                                4usize,
                                x[(from + 1u32) as usize],
                            );
                            let s1 = add_four(
                                add_four(0.0f32, &weights, 8usize, x[(from + 2u32) as usize]),
                                &weights,
                                12usize,
                                x[(from + 3u32) as usize],
                            );
                            acc[i * tile + t] += (s0 + s1) * scale;
                        }
                    }
                }
            }
            j += next;
        }
    }
    #[unroll]
    for i in 0..run * tile {
        let total = row_sum(acc[i]);
        if UNIT_POS_X == 0u32 {
            if split {
                partial[UNIT_POS_Y as usize * run * tile + i] = total;
            } else {
                let row = first + (i / tile) as u32;
                if row < m {
                    let line = (batch + (i % tile) as u32) * stride + offset;
                    out[(line + row) as usize] = total * factor;
                }
            }
        }
    }
    if split {
        sync_cube();
        let i = UNIT_POS as usize;
        if i < run * tile {
            let row = first + (i / tile) as u32;
            if row < m {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let line = (batch + (i % tile) as u32) * stride + offset;
                out[(line + row) as usize] = total * factor;
            }
        }
    }
}

/// Four-bit weights on the device, two codes per byte.
#[derive(Debug, Clone)]
pub struct Fp4Matrix {
    pub data: Handle,
    pub scales: Handle,
    pub m: usize,
    pub k: usize,
    /// The factor of an NVFP4 tensor, which has an E4M3 scale per 16 codes. MXFP4 has none, and a
    /// power of two per 32 codes.
    pub factor: Option<f32>,
}

/// Columns of the output rows that a product fills.
#[derive(Debug, Clone, Copy)]
pub struct Columns {
    /// Values per output row.
    pub stride: usize,
    pub offset: usize,
}

/// Write `x * w^T` for every active row. `x` holds `[capacity, k]` and `out` `[capacity, stride]`
/// values, with the capacity rounded up to whole tiles.
pub fn product_fp4(
    c: &Client,
    w: &Fp4Matrix,
    x: &Handle,
    out: &Handle,
    to: Columns,
    rows: &RowCount,
    g: Geometry,
) {
    let block = if w.factor.is_some() { 16 } else { 32 };
    assert!(w.k.is_multiple_of(block) && (!g.split || g.run * g.tile <= UNITS));
    let batches = rows.capacity.div_ceil(g.tile);
    let cubes = if g.split {
        w.m.div_ceil(g.run)
    } else {
        w.m.div_ceil(g.run * rows::rows(c, UNITS))
    };
    let values = batches * g.tile;
    let count = CubeCount::Static(cubes as u32, batches as u32, 1);
    unsafe {
        four_bit_blocks::launch_unchecked(
            c,
            count,
            rows::cube(c, UNITS),
            arg(&w.data, w.m * w.k / 16),
            arg(&w.scales, (w.m * w.k / block).div_ceil(4)),
            arg(x, values * w.k / 4),
            arg(out, values * to.stride),
            arg(&rows.step, rows.len),
            w.m as u32,
            w.k as u32,
            to.stride as u32,
            to.offset as u32,
            w.factor.unwrap_or(1.0),
            rows.at,
            g.tile,
            g.run,
            g.split,
            w.factor.is_some(),
        );
    }
}

/// Affine unsigned 4-bit weights (`fractional_q4`, group size 256):
/// `w = (q + offset) * scale`, where `scales` stores `[scale_f16 (low 16), offset_f16 (high 16)]`
/// per 256-weight group.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn int4_blocks(
    w: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    step: &[u32],
    m: u32,
    k: u32,
    stride: u32,
    offset_col: u32,
    #[comptime] rows_at: usize,
    #[comptime] tile: usize,
    #[comptime] run: usize,
    #[comptime] split: bool,
) {
    let lanes = row_lanes().comptime();
    let planes = rows_of(UNITS).comptime();
    let group = if split {
        CUBE_POS_X
    } else {
        CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y
    };
    let first = group * run as u32;
    let batch = CUBE_POS_Y * tile as u32;
    if first >= m || batch >= step[rows_at] {
        terminate!();
    }
    let mut partial = Shared::<[f32]>::new_slice(if split { planes * run * tile } else { 1 });
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let blocks = k / 16u32;
    let groups = k / 256u32;
    let columns = k / 4u32;
    let next = comptime!(if split { UNITS as u32 } else { lanes as u32 });
    let mut j = if split { UNIT_POS } else { UNIT_POS_X };
    if comptime!(tile == 1) {
        while j < blocks {
            let grp = j >> 4u32;
            let from = batch * columns + 4u32 * j;
            let x0 = x[from as usize];
            let x1 = x[(from + 1u32) as usize];
            let x2 = x[(from + 2u32) as usize];
            let x3 = x[(from + 3u32) as usize];
            let sum_x = sum_vec4(x0) + sum_vec4(x1) + sum_vec4(x2) + sum_vec4(x3);
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let codes = w[(row * blocks + j) as usize];
                let pair = scales[(row * groups + grp) as usize];
                let scale = f16_u16_to_f32_cube(pair);
                let offset = f16_u16_to_f32_cube(pair >> 16u32);
                let s0 = dot_u4_word(codes.extract(0usize), x0, x1);
                let s1 = dot_u4_word(codes.extract(1usize), x2, x3);
                acc[i] += (s0 + s1 + offset * sum_x) * scale;
            }
            j += next;
        }
    } else {
        let mut weights = Array::<f32>::new(16usize);
        while j < blocks {
            let grp = j >> 4u32;
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let codes = w[(row * blocks + j) as usize];
                let pair = scales[(row * groups + grp) as usize];
                let scale = f16_u16_to_f32_cube(pair);
                let offset = f16_u16_to_f32_cube(pair >> 16u32);
                let w0 = codes.extract(0usize);
                let w1 = codes.extract(1usize);
                #[unroll]
                for n in 0..8usize {
                    weights[n] = f32::cast_from((w0 >> (4 * n) as u32) & 0x0Fu32);
                }
                #[unroll]
                for n in 0..8usize {
                    weights[8 + n] = f32::cast_from((w1 >> (4 * n) as u32) & 0x0Fu32);
                }
                #[unroll]
                for g in 0..tile.div_ceil(ROW_GROUP) {
                    if active > (g * ROW_GROUP) as u32 {
                        #[unroll]
                        for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                            let from = (batch + t as u32) * columns + 4u32 * j;
                            let x0 = x[from as usize];
                            let x1 = x[(from + 1u32) as usize];
                            let x2 = x[(from + 2u32) as usize];
                            let x3 = x[(from + 3u32) as usize];
                            let sum_x = sum_vec4(x0) + sum_vec4(x1) + sum_vec4(x2) + sum_vec4(x3);
                            let s0 = add_four(
                                add_four(0.0f32, &weights, 0usize, x0),
                                &weights,
                                4usize,
                                x1,
                            );
                            let s1 = add_four(
                                add_four(0.0f32, &weights, 8usize, x2),
                                &weights,
                                12usize,
                                x3,
                            );
                            acc[i * tile + t] += (s0 + s1 + offset * sum_x) * scale;
                        }
                    }
                }
            }
            j += next;
        }
    }
    #[unroll]
    for i in 0..run * tile {
        let total = row_sum(acc[i]);
        if UNIT_POS_X == 0u32 {
            if split {
                partial[UNIT_POS_Y as usize * run * tile + i] = total;
            } else {
                let row = first + (i / tile) as u32;
                if row < m {
                    let line = (batch + (i % tile) as u32) * stride + offset_col;
                    out[(line + row) as usize] = total;
                }
            }
        }
    }
    if split {
        sync_cube();
        let i = UNIT_POS as usize;
        if i < run * tile {
            let row = first + (i / tile) as u32;
            if row < m {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let line = (batch + (i % tile) as u32) * stride + offset_col;
                out[(line + row) as usize] = total;
            }
        }
    }
}

/// Affine unsigned 4-bit weights (`fractional_q4`, group size 256) on the device.
/// `scales` holds one little-endian `u32` `[scale_f16, offset_f16]` per 256-weight group.
#[derive(Debug, Clone)]
pub struct Int4Matrix {
    pub data: Handle,
    pub scales: Handle,
    pub m: usize,
    pub k: usize,
}

/// Write `x * w^T` for every active row using `fractional_q4` affine 4-bit weights.
pub fn product_int4(
    c: &Client,
    w: &Int4Matrix,
    x: &Handle,
    out: &Handle,
    to: Columns,
    rows: &RowCount,
    g: Geometry,
) {
    assert!(w.k.is_multiple_of(256) && (!g.split || g.run * g.tile <= UNITS));
    let batches = rows.capacity.div_ceil(g.tile);
    let cubes = if g.split {
        w.m.div_ceil(g.run)
    } else {
        w.m.div_ceil(g.run * rows::rows(c, UNITS))
    };
    let values = batches * g.tile;
    let count = CubeCount::Static(cubes as u32, batches as u32, 1);
    unsafe {
        int4_blocks::launch_unchecked(
            c,
            count,
            rows::cube(c, UNITS),
            arg(&w.data, w.m * w.k / 16),
            arg(&w.scales, w.m * w.k / 256),
            arg(x, values * w.k / 4),
            arg(out, values * to.stride),
            arg(&rows.step, rows.len),
            w.m as u32,
            w.k as u32,
            to.stride as u32,
            to.offset as u32,
            rows.at,
            g.tile,
            g.run,
            g.split,
        );
    }
}
