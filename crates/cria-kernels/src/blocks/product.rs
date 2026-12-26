//! Products with four-bit weights: `[m, k]` codes times `[rows, k]` activations.
//!
//! - On 32-lane devices (NVIDIA CUDA, AMD RADV), [`four_bit_product`] and [`int4_product`] assign
//!   4 contiguous columns (`1` `float4`) per lane with branchless in-register decoding and
//!   pre-multiplied scales. Activations `x` are read with 100% unit-stride coalescing and reused
//!   across `run` output rows in registers, while weights are read once across up to 16 batch rows.
//! - On narrow-subgroup devices (`lanes < 32`: Intel Arc 16-lane, Mesa lavapipe 8-lane),
//!   [`four_bit_blocks`] and [`int4_blocks`] assign 16 columns (two words and one scale) per lane
//!   with a 16-entry shared-memory E2M1 table (matching PR #6 for Xe2) plus cooperative shared-memory
//!   activation tiling for multi-row launches (`tile > 1`).
//!
//! Within each device class, every `tile` size uses the identical lane mapping and summation order,
//! so single-token decode and chunked prefill/verification produce bit-identical logits.

use crate::batch::gemm::{Geometry, ROW_GROUP, RowCount};
use crate::batch::moe::{add_four, code_table};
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

/// Fast branchless E4M3FN byte -> `f32` (4 ALU ops + 1 multiply by `2^120`, matching
/// [`crate::ops::dequant::e4m3_lane_to_f32_cube`]).
#[cube]
fn e4m3_fast(byte: u32) -> f32 {
    let top = byte << 24u32;
    let bits = (top & 0x8000_0000u32) | ((top >> 4u32) & 0x07F0_0000u32);
    f32::reinterpret(bits) * 1.329_228e36f32
}

/// Fast scale of a block of 16 codes (NVFP4) or 32 codes (MXFP4) for 32-lane devices.
#[cube]
fn scale_fast(scales: &[u32], block: u32, #[comptime] nv: bool) -> f32 {
    if nv {
        let word = scales[(block >> 2u32) as usize];
        e4m3_fast(word >> ((block & 3u32) * 8u32))
    } else {
        load_ue8m0_scale(scales, block as usize)
    }
}

/// Choose launch geometry for 4-bit matrix products.
pub fn four_bit_geometry(c: &Client, m: usize, k: usize, rows: usize) -> Geometry {
    let hw = &c.properties().hardware;
    let lanes = rows::lanes(c);
    let split = m <= 512;
    // On high-bandwidth 32-lane fixed-warp GPUs (NVIDIA CUDA), `tile = 8, run = 4` cuts L2
    // activation traffic in half and runs ~1.56x faster on 16-row verification and 64-row prefill
    // than `tile = 16, run = 2`. On lower-bandwidth 32/64-lane GPUs (AMD RADV) and 16-lane Arc,
    // `tile = 16` avoids reading weights twice for 16-row verification.
    let prefer_tile8 = lanes == 32 && hw.plane_size_max == 32;
    let max_tile = if split || prefer_tile8 { 8 } else { 16 };
    let tile = rows.min(max_tile);
    let run = if split {
        if tile >= 8 { 1 } else { 2 }
    } else if lanes < 32 {
        // 16-lane Intel Arc (16 rows per 256-unit cube): `run = 2` for normal layers, `4` for huge
        // `lm_head` on decode; `run = 1` for 16-row tiles so `run * tile <= 16`.
        if tile == 1 {
            if m > 1 << 16 { 4 } else { 2 }
        } else if tile >= 16 {
            1
        } else {
            2
        }
    } else if tile == 1 {
        if m <= 8192 {
            if k >= 16384 { 1 } else { 2 }
        } else {
            2
        }
    } else if tile >= 16 {
        2
    } else {
        4
    };
    Geometry { tile, run, split }
}

/// Number of output-row planes in a cube for narrow-subgroup (`lanes < 32`) 4-bit block kernels.
fn narrow_planes(c: &Client, g: Geometry) -> usize {
    let lanes = rows::lanes(c);
    if !g.split && g.tile > 1 {
        let max_planes = (c.properties().hardware.max_units_per_cube as usize / lanes).max(1);
        16usize.min(max_planes)
    } else {
        rows::rows(c, UNITS)
    }
}

/// 32-lane FP4 product (`NVFP4` / `MXFP4`): each lane takes 8 neighboring columns (one full
/// 32-bit `u32` word = 128-byte coalesced load across 32 lanes, half an NVFP4 block).
/// - `tile == 1`: zero weight array, direct `dot_mxfp4_word` + fast branchless E4M3 scale.
/// - `tile > 1`: pre-decodes `run * 8` weights once per block and reuses each `x` pair across
///   all `run` output rows in registers.
///
/// Both paths use the identical lane mapping and summation order, so decode and chunked prefill
/// produce bit-identical logits.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn four_bit_product(
    w: &[u32],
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
    let words = k / 8u32;
    let columns = k / 4u32;
    let next = comptime!(if split { UNITS as u32 } else { lanes as u32 });
    let mut j = if split { UNIT_POS } else { UNIT_POS_X };
    if comptime!(tile == 1) {
        while j < words {
            let from = batch * columns + 2u32 * j;
            let x0 = x[from as usize];
            let x1 = x[(from + 1u32) as usize];
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let at = row * words + j;
                let word = w[at as usize];
                let block = if nv { at >> 1u32 } else { at >> 2u32 };
                let scale = scale_fast(scales, block, nv);
                acc[i] += dot_mxfp4_word(word, x0, x1) * scale;
            }
            j += next;
        }
    } else {
        let mut weights = Array::<f32>::new(run * 8);
        let mut sc = Array::<f32>::new(run);
        while j < words {
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let at = row * words + j;
                let word = w[at as usize];
                let block = if nv { at >> 1u32 } else { at >> 2u32 };
                sc[i] = scale_fast(scales, block, nv);
                #[unroll]
                for n in 0..8usize {
                    weights[i * 8 + n] = e2m1_nibble_to_f32_cube(word >> (4 * n) as u32);
                }
            }
            #[unroll]
            for g in 0..tile.div_ceil(ROW_GROUP) {
                if active > (g * ROW_GROUP) as u32 {
                    #[unroll]
                    for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                        let from = (batch + t as u32) * columns + 2u32 * j;
                        let x0 = x[from as usize];
                        let x1 = x[(from + 1u32) as usize];
                        #[unroll]
                        for i in 0..run {
                            let d = add_four(
                                add_four(0.0f32, &weights, i * 8, x0),
                                &weights,
                                i * 8 + 4,
                                x1,
                            );
                            acc[i * tile + t] += d * sc[i];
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
                let t = (i % tile) as u32;
                if row < m && t < active {
                    let line = (batch + t) * stride + offset;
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
            let t = (i % tile) as u32;
            if row < m && t < active {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let line = (batch + t) * stride + offset;
                out[(line + row) as usize] = total * factor;
            }
        }
    }
}

/// Narrow-subgroup (`lanes < 32`) FP4 product: each lane takes 16 neighboring columns (two words
/// and one scale) using a shared-memory E2M1 table, with cooperative shared-memory activation
/// tiling on multi-row non-split launches.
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
    #[comptime] cube_planes: usize,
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
    let cube_first = if split {
        CUBE_POS_X * run as u32
    } else {
        CUBE_POS_X * (cube_planes * run) as u32
    };
    if cube_first >= m || batch >= step[rows_at] {
        terminate!();
    }
    // `code_table()` calls `sync_cube()`, so every thread in the cube reaches it before any
    // per-plane early exit.
    let table = code_table();
    let mut partial = Shared::<[f32]>::new_slice(if split { planes * run * tile } else { 1 });
    let mut acc = Array::<f32>::new(run * tile);
    #[unroll]
    for i in 0..run * tile {
        acc[i] = 0.0f32;
    }
    let active = step[rows_at] - batch;
    let blocks = k / 16u32;
    let columns = k / 4u32;
    if comptime!(tile == 1) {
        if first >= m {
            terminate!();
        }
        let next = comptime!(if split { UNITS as u32 } else { lanes as u32 });
        let mut j = if split { UNIT_POS } else { UNIT_POS_X };
        let mut weights = Array::<f32>::new(16usize);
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
                let w0 = codes.extract(0usize);
                let w1 = codes.extract(1usize);
                #[unroll]
                for n in 0..8usize {
                    weights[n] = table[((w0 >> (4 * n) as u32) & 15u32) as usize];
                }
                #[unroll]
                for n in 0..8usize {
                    weights[8 + n] = table[((w1 >> (4 * n) as u32) & 15u32) as usize];
                }
                let d0 = add_four(add_four(0.0f32, &weights, 0usize, x0), &weights, 4usize, x1);
                let d1 = add_four(
                    add_four(0.0f32, &weights, 8usize, x2),
                    &weights,
                    12usize,
                    x3,
                );
                acc[i] += (d0 + d1) * scale;
            }
            j += next;
        }
    } else if comptime!(!split) {
        let sub = comptime!(min(tile, 8));
        let tile_cols = comptime!(4 * lanes);
        let mut xs = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(sub * tile_cols));
        let mut weights = Array::<f32>::new(16usize);
        let mut j_base = 0u32;
        while j_base < blocks {
            let j = j_base + UNIT_POS_X;
            let valid_j = j < blocks;
            let safe_j = select(valid_j, j, 0u32);
            let max_cols = columns - 4u32 * j_base;

            if comptime!(run == 1) {
                let row = select(first < m, first, 0u32);
                let at = row * blocks + safe_j;
                let codes = w[at as usize];
                let scale = scale_of(scales, if nv { at } else { at / 2u32 }, nv);
                let w0 = codes.extract(0usize);
                let w1 = codes.extract(1usize);
                #[unroll]
                for n in 0..8usize {
                    weights[n] = table[((w0 >> (4 * n) as u32) & 15u32) as usize];
                }
                #[unroll]
                for n in 0..8usize {
                    weights[8 + n] = table[((w1 >> (4 * n) as u32) & 15u32) as usize];
                }
                #[unroll]
                for sb in 0..comptime!(tile.div_ceil(sub)) {
                    let sub_start = (sb * sub) as u32;
                    if active > sub_start {
                        #[unroll]
                        for pass in 0..comptime!((sub * 4).div_ceil(cube_planes)) {
                            let pair = UNIT_POS_Y + (pass * cube_planes) as u32;
                            if pair < (sub * 4) as u32 {
                                let lt = pair / 4u32;
                                let lc = pair & 3u32;
                                let col_in_tile = lc * lanes as u32 + UNIT_POS_X;
                                let safe_col = select(
                                    col_in_tile < max_cols,
                                    4u32 * j_base + col_in_tile,
                                    0u32,
                                );
                                let row_t =
                                    select(sub_start + lt < active, batch + sub_start + lt, batch);
                                xs[(lt * tile_cols as u32 + col_in_tile) as usize] =
                                    x[(row_t * columns + safe_col) as usize];
                            }
                        }
                        sync_cube();
                        if valid_j {
                            #[unroll]
                            for lt in 0..comptime!(min(sub, tile - sb * sub)) {
                                let t = sb * sub + lt;
                                if active > t as u32 {
                                    let s_base = (lt * tile_cols) as u32 + 4u32 * UNIT_POS_X;
                                    let d0 = add_four(
                                        add_four(0.0f32, &weights, 0usize, xs[s_base as usize]),
                                        &weights,
                                        4usize,
                                        xs[(s_base + 1u32) as usize],
                                    );
                                    let d1 = add_four(
                                        add_four(
                                            0.0f32,
                                            &weights,
                                            8usize,
                                            xs[(s_base + 2u32) as usize],
                                        ),
                                        &weights,
                                        12usize,
                                        xs[(s_base + 3u32) as usize],
                                    );
                                    acc[t] += (d0 + d1) * scale;
                                }
                            }
                        }
                        sync_cube();
                    }
                }
            } else {
                #[unroll]
                for pass in 0..comptime!((sub * 4).div_ceil(cube_planes)) {
                    let pair = UNIT_POS_Y + (pass * cube_planes) as u32;
                    if pair < (sub * 4) as u32 {
                        let lt = pair / 4u32;
                        let lc = pair & 3u32;
                        let col_in_tile = lc * lanes as u32 + UNIT_POS_X;
                        let safe_col =
                            select(col_in_tile < max_cols, 4u32 * j_base + col_in_tile, 0u32);
                        let row_t = select(lt < active, batch + lt, batch);
                        xs[(lt * tile_cols as u32 + col_in_tile) as usize] =
                            x[(row_t * columns + safe_col) as usize];
                    }
                }
                sync_cube();
                if valid_j {
                    #[unroll]
                    for i in 0..run {
                        let row = first + i as u32;
                        let row = select(row < m, row, 0u32);
                        let at = row * blocks + safe_j;
                        let codes = w[at as usize];
                        let scale = scale_of(scales, if nv { at } else { at / 2u32 }, nv);
                        let w0 = codes.extract(0usize);
                        let w1 = codes.extract(1usize);
                        #[unroll]
                        for n in 0..8usize {
                            weights[n] = table[((w0 >> (4 * n) as u32) & 15u32) as usize];
                        }
                        #[unroll]
                        for n in 0..8usize {
                            weights[8 + n] = table[((w1 >> (4 * n) as u32) & 15u32) as usize];
                        }
                        #[unroll]
                        for t in 0..tile {
                            if active > t as u32 {
                                let s_base = (t * tile_cols) as u32 + 4u32 * UNIT_POS_X;
                                let d0 = add_four(
                                    add_four(0.0f32, &weights, 0usize, xs[s_base as usize]),
                                    &weights,
                                    4usize,
                                    xs[(s_base + 1u32) as usize],
                                );
                                let d1 = add_four(
                                    add_four(
                                        0.0f32,
                                        &weights,
                                        8usize,
                                        xs[(s_base + 2u32) as usize],
                                    ),
                                    &weights,
                                    12usize,
                                    xs[(s_base + 3u32) as usize],
                                );
                                acc[i * tile + t] += (d0 + d1) * scale;
                            }
                        }
                    }
                }
                sync_cube();
            }
            j_base += lanes as u32;
        }
    } else {
        let mut weights = Array::<f32>::new(16usize);
        let mut j = UNIT_POS;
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
                    weights[n] = table[((w0 >> (4 * n) as u32) & 15u32) as usize];
                }
                #[unroll]
                for n in 0..8usize {
                    weights[8 + n] = table[((w1 >> (4 * n) as u32) & 15u32) as usize];
                }
                #[unroll]
                for t in 0..tile {
                    if active > t as u32 {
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
            j += UNITS as u32;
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
                let t = (i % tile) as u32;
                if row < m && t < active {
                    let line = (batch + t) * stride + offset;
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
            let t = (i % tile) as u32;
            if row < m && t < active {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let line = (batch + t) * stride + offset;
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
    let lanes = rows::lanes(c);
    let batches = rows.capacity.div_ceil(g.tile);
    let values = batches * g.tile;
    if lanes < 32 {
        let cube_planes = narrow_planes(c, g);
        let cubes = if g.split {
            w.m.div_ceil(g.run)
        } else {
            w.m.div_ceil(g.run * cube_planes)
        };
        let count = CubeCount::Static(cubes as u32, batches as u32, 1);
        let dim = CubeDim::new_2d(lanes as u32, cube_planes as u32);
        unsafe {
            four_bit_blocks::launch_unchecked(
                c,
                count,
                dim,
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
                cube_planes,
            );
        }
    } else {
        let cubes = if g.split {
            w.m.div_ceil(g.run)
        } else {
            w.m.div_ceil(g.run * rows::rows(c, UNITS))
        };
        let count = CubeCount::Static(cubes as u32, batches as u32, 1);
        unsafe {
            four_bit_product::launch_unchecked(
                c,
                count,
                rows::cube(c, UNITS),
                arg(&w.data, w.m * w.k / 8),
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
}

/// 32-lane affine unsigned 4-bit product (`fractional_q4`, group size 256):
/// `w = (q + offset) * scale`, 8 contiguous columns (one full 32-bit `u32`) per lane.
/// - `tile == 1`: zero weight array, direct `dot_u4_word` + `sum_vec4`.
/// - `tile > 1`: pre-decodes `run * 8` weights once per block and reuses each `x` pair across
///   all `run` output rows in registers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn int4_product(
    w: &[u32],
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
    let words = k / 8u32;
    let columns = k / 4u32;
    let groups = k / 256u32;
    let next = comptime!(if split { UNITS as u32 } else { lanes as u32 });
    let mut j = if split { UNIT_POS } else { UNIT_POS_X };
    if comptime!(tile == 1) {
        while j < words {
            let grp = j >> 5u32;
            let from = batch * columns + 2u32 * j;
            let x0 = x[from as usize];
            let x1 = x[(from + 1u32) as usize];
            let sum_x = sum_vec4(x0) + sum_vec4(x1);
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let word = w[(row * words + j) as usize];
                let pair = scales[(row * groups + grp) as usize];
                let scale = f16_u16_to_f32_cube(pair);
                let offset = f16_u16_to_f32_cube(pair >> 16u32);
                acc[i] += (dot_u4_word(word, x0, x1) + offset * sum_x) * scale;
            }
            j += next;
        }
    } else {
        let mut weights = Array::<f32>::new(run * 8);
        let mut sc = Array::<f32>::new(run);
        let mut off = Array::<f32>::new(run);
        while j < words {
            let grp = j >> 5u32;
            #[unroll]
            for i in 0..run {
                let row = first + i as u32;
                let row = select(row < m, row, first);
                let word = w[(row * words + j) as usize];
                let pair = scales[(row * groups + grp) as usize];
                sc[i] = f16_u16_to_f32_cube(pair);
                off[i] = f16_u16_to_f32_cube(pair >> 16u32);
                #[unroll]
                for n in 0..8usize {
                    weights[i * 8 + n] = f32::cast_from((word >> (4 * n) as u32) & 0x0Fu32);
                }
            }
            #[unroll]
            for g in 0..tile.div_ceil(ROW_GROUP) {
                if active > (g * ROW_GROUP) as u32 {
                    #[unroll]
                    for t in g * ROW_GROUP..comptime!(min(tile, (g + 1) * ROW_GROUP)) {
                        let from = (batch + t as u32) * columns + 2u32 * j;
                        let x0 = x[from as usize];
                        let x1 = x[(from + 1u32) as usize];
                        let sum_x = sum_vec4(x0) + sum_vec4(x1);
                        #[unroll]
                        for i in 0..run {
                            let d = add_four(
                                add_four(0.0f32, &weights, i * 8, x0),
                                &weights,
                                i * 8 + 4,
                                x1,
                            );
                            acc[i * tile + t] += (d + off[i] * sum_x) * sc[i];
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
                let t = (i % tile) as u32;
                if row < m && t < active {
                    let line = (batch + t) * stride + offset_col;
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
            let t = (i % tile) as u32;
            if row < m && t < active {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let line = (batch + t) * stride + offset_col;
                out[(line + row) as usize] = total;
            }
        }
    }
}

/// Narrow-subgroup (`lanes < 32`) affine unsigned 4-bit product (`fractional_q4`, group size 256):
/// `w = (q + offset) * scale`, where `scales` stores `[scale_f16 (low 16), offset_f16 (high 16)]`
/// per 256-weight group. Uses cooperative shared-memory activation tiling for multi-row launches.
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
    #[comptime] cube_planes: usize,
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
    let cube_first = if split {
        CUBE_POS_X * run as u32
    } else {
        CUBE_POS_X * (cube_planes * run) as u32
    };
    if cube_first >= m || batch >= step[rows_at] {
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
    if comptime!(tile == 1) {
        if first >= m {
            terminate!();
        }
        let next = comptime!(if split { UNITS as u32 } else { lanes as u32 });
        let mut j = if split { UNIT_POS } else { UNIT_POS_X };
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
    } else if comptime!(!split) {
        let sub = comptime!(min(tile, 8));
        let tile_cols = comptime!(4 * lanes);
        let mut xs = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(sub * tile_cols));
        let mut weights = Array::<f32>::new(16usize);
        let mut j_base = 0u32;
        while j_base < blocks {
            let j = j_base + UNIT_POS_X;
            let valid_j = j < blocks;
            let safe_j = select(valid_j, j, 0u32);
            let grp = safe_j >> 4u32;
            let max_cols = columns - 4u32 * j_base;

            if comptime!(run == 1) {
                let row = select(first < m, first, 0u32);
                let codes = w[(row * blocks + safe_j) as usize];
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
                for sb in 0..comptime!(tile.div_ceil(sub)) {
                    let sub_start = (sb * sub) as u32;
                    if active > sub_start {
                        #[unroll]
                        for pass in 0..comptime!((sub * 4).div_ceil(cube_planes)) {
                            let pair_i = UNIT_POS_Y + (pass * cube_planes) as u32;
                            if pair_i < (sub * 4) as u32 {
                                let lt = pair_i / 4u32;
                                let lc = pair_i & 3u32;
                                let col_in_tile = lc * lanes as u32 + UNIT_POS_X;
                                let safe_col = select(
                                    col_in_tile < max_cols,
                                    4u32 * j_base + col_in_tile,
                                    0u32,
                                );
                                let row_t =
                                    select(sub_start + lt < active, batch + sub_start + lt, batch);
                                xs[(lt * tile_cols as u32 + col_in_tile) as usize] =
                                    x[(row_t * columns + safe_col) as usize];
                            }
                        }
                        sync_cube();
                        if valid_j {
                            #[unroll]
                            for lt in 0..comptime!(min(sub, tile - sb * sub)) {
                                let t = sb * sub + lt;
                                if active > t as u32 {
                                    let s_base = (lt * tile_cols) as u32 + 4u32 * UNIT_POS_X;
                                    let x0 = xs[s_base as usize];
                                    let x1 = xs[(s_base + 1u32) as usize];
                                    let x2 = xs[(s_base + 2u32) as usize];
                                    let x3 = xs[(s_base + 3u32) as usize];
                                    let sum_x =
                                        sum_vec4(x0) + sum_vec4(x1) + sum_vec4(x2) + sum_vec4(x3);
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
                                    acc[t] += (s0 + s1 + offset * sum_x) * scale;
                                }
                            }
                        }
                        sync_cube();
                    }
                }
            } else {
                #[unroll]
                for pass in 0..comptime!((sub * 4).div_ceil(cube_planes)) {
                    let pair_i = UNIT_POS_Y + (pass * cube_planes) as u32;
                    if pair_i < (sub * 4) as u32 {
                        let lt = pair_i / 4u32;
                        let lc = pair_i & 3u32;
                        let col_in_tile = lc * lanes as u32 + UNIT_POS_X;
                        let safe_col =
                            select(col_in_tile < max_cols, 4u32 * j_base + col_in_tile, 0u32);
                        let row_t = select(lt < active, batch + lt, batch);
                        xs[(lt * tile_cols as u32 + col_in_tile) as usize] =
                            x[(row_t * columns + safe_col) as usize];
                    }
                }
                sync_cube();
                if valid_j {
                    #[unroll]
                    for i in 0..run {
                        let row = first + i as u32;
                        let row = select(row < m, row, 0u32);
                        let codes = w[(row * blocks + safe_j) as usize];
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
                        for t in 0..tile {
                            if active > t as u32 {
                                let s_base = (t * tile_cols) as u32 + 4u32 * UNIT_POS_X;
                                let x0 = xs[s_base as usize];
                                let x1 = xs[(s_base + 1u32) as usize];
                                let x2 = xs[(s_base + 2u32) as usize];
                                let x3 = xs[(s_base + 3u32) as usize];
                                let sum_x =
                                    sum_vec4(x0) + sum_vec4(x1) + sum_vec4(x2) + sum_vec4(x3);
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
                sync_cube();
            }
            j_base += lanes as u32;
        }
    } else {
        let mut weights = Array::<f32>::new(16usize);
        let mut j = UNIT_POS;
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
                for t in 0..tile {
                    if active > t as u32 {
                        let from = (batch + t as u32) * columns + 4u32 * j;
                        let x0 = x[from as usize];
                        let x1 = x[(from + 1u32) as usize];
                        let x2 = x[(from + 2u32) as usize];
                        let x3 = x[(from + 3u32) as usize];
                        let sum_x = sum_vec4(x0) + sum_vec4(x1) + sum_vec4(x2) + sum_vec4(x3);
                        let s0 =
                            add_four(add_four(0.0f32, &weights, 0usize, x0), &weights, 4usize, x1);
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
            j += UNITS as u32;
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
                let t = (i % tile) as u32;
                if row < m && t < active {
                    let line = (batch + t) * stride + offset_col;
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
            let t = (i % tile) as u32;
            if row < m && t < active {
                let mut total = 0.0f32;
                for plane in 0..CUBE_DIM_Y as usize {
                    total += partial[plane * run * tile + i];
                }
                let line = (batch + t) * stride + offset_col;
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
    let lanes = rows::lanes(c);
    let batches = rows.capacity.div_ceil(g.tile);
    let values = batches * g.tile;
    if lanes < 32 {
        let cube_planes = narrow_planes(c, g);
        let cubes = if g.split {
            w.m.div_ceil(g.run)
        } else {
            w.m.div_ceil(g.run * cube_planes)
        };
        let count = CubeCount::Static(cubes as u32, batches as u32, 1);
        let dim = CubeDim::new_2d(lanes as u32, cube_planes as u32);
        unsafe {
            int4_blocks::launch_unchecked(
                c,
                count,
                dim,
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
                cube_planes,
            );
        }
    } else {
        let cubes = if g.split {
            w.m.div_ceil(g.run)
        } else {
            w.m.div_ceil(g.run * rows::rows(c, UNITS))
        };
        let count = CubeCount::Static(cubes as u32, batches as u32, 1);
        unsafe {
            int4_product::launch_unchecked(
                c,
                count,
                rows::cube(c, UNITS),
                arg(&w.data, w.m * w.k / 8),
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
}
