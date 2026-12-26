//! Kernels for DFlash-2 parallel block-diffusion speculative drafters.
//!
//! All kernels are parameterized by [`crate::rows`] (or use pure 1D/2D workgroups without subgroup
//! assumptions) so they execute identically across 32-lane (CUDA/RADV), 16-lane (Intel Arc), and
//! 8-lane (software Vulkan) devices.

use crate::batch::{UNITS, arg};
use crate::ops::dequant::exp_neg_cube;
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};

/// Chunk size of [`topk_logits`] in elements. Fits comfortably in 8 KiB of shared memory on every
/// GPU while doing a single coalesced global read of `logits`.
pub const TOPK_CHUNK: usize = 2048;

/// Gather `count` consecutive rows `[row_start .. row_start + count)` from `watched`
/// (`[num_layers, max_rows, hidden]`) into `[count, num_layers * hidden]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn concat_watched_kernel(
    watched: &[f32],
    out: &mut [f32],
    num_layers: u32,
    max_rows: u32,
    hidden: u32,
    row_start: u32,
    count: u32,
) {
    let row = CUBE_POS_Y;
    let total_cols = num_layers * hidden;
    let col = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if row >= count || col >= total_cols {
        terminate!();
    }
    let layer = col / hidden;
    let c = col % hidden;
    let src = ((layer * max_rows + row_start + row) * hidden + c) as usize;
    out[(row * total_cols + col) as usize] = watched[src];
}

/// Concatenate `[row_start .. row_start + count)` across all `num_layers` watched layers into
/// contiguous `[count, num_layers * hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn concat_watched(
    c: &Client,
    watched: &Handle,
    out: &Handle,
    num_layers: usize,
    max_rows: usize,
    hidden: usize,
    row_start: usize,
    count: usize,
) {
    if count == 0 {
        return;
    }
    let total_cols = num_layers * hidden;
    unsafe {
        concat_watched_kernel::launch_unchecked(
            c,
            CubeCount::Static(total_cols.div_ceil(UNITS) as u32, count as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            arg(watched, num_layers * max_rows * hidden),
            arg(out, count * total_cols),
            num_layers as u32,
            max_rows as u32,
            hidden as u32,
            row_start as u32,
            count as u32,
        );
    }
}

/// Grouped dynamic causal convolution along the block axis (`[length, hidden]`).
///
/// Matches `z-lab/dflash`'s `_grouped_dynamic_convolve`:
/// `y[t, c] = sum_{off=0..min(K, t+1)} (base[part, off, c] * x[t - off, c] + dyn[t, part, off, c/G] * x[t - off, c])`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn grouped_dynamic_conv_kernel(
    x: &[f32],
    dyn_all: &[f32],
    base: &[f32],
    out: &mut [f32],
    length: u32,
    hidden: u32,
    kernel_size: u32,
    group_size: u32,
    part: u32,
) {
    let t = CUBE_POS_Y;
    let c = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if t >= length || c >= hidden {
        terminate!();
    }
    let groups = hidden / group_size;
    let g = c / group_size;
    let max_off = select(kernel_size <= t + 1u32, kernel_size, t + 1u32);
    let mut sum = 0.0f32;
    for off in 0u32..max_off {
        let val = x[((t - off) * hidden + c) as usize];
        let b = base[((part * kernel_size + off) * hidden + c) as usize];
        let d = dyn_all[(((t * 2u32 + part) * kernel_size + off) * groups + g) as usize];
        sum += b * val;
        sum += d * val;
    }
    out[(t * hidden + c) as usize] = sum;
}

/// Apply DFlash-2 `GroupedDynamicCausalConv` (`part = 0` for `prepare`, `part = 1` for `finish`).
#[allow(clippy::too_many_arguments)]
pub fn grouped_dynamic_conv(
    c: &Client,
    x: &Handle,
    dyn_all: &Handle,
    base: &Handle,
    out: &Handle,
    length: usize,
    hidden: usize,
    kernel_size: usize,
    group_size: usize,
    part: usize,
) {
    if length == 0 {
        return;
    }
    let groups = hidden / group_size;
    unsafe {
        grouped_dynamic_conv_kernel::launch_unchecked(
            c,
            CubeCount::Static(hidden.div_ceil(UNITS) as u32, length as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            arg(x, length * hidden),
            arg(dyn_all, length * 2 * kernel_size * groups),
            arg(base, 2 * kernel_size * hidden),
            arg(out, length * hidden),
            length as u32,
            hidden as u32,
            kernel_size as u32,
            group_size as u32,
            part as u32,
        );
    }
}

/// Channel `i` of a head after RMSNorm (`gain * factors[i]`) and half-split RoPE.
#[cube]
#[allow(clippy::too_many_arguments)]
fn norm_and_turn(
    src: &[f32],
    base: u32,
    factors: &[f32],
    rope: &[f32],
    angles: u32,
    i: u32,
    d: u32,
    gain: f32,
) -> f32 {
    let half = d / 2u32;
    let low = i < half;
    let o = select(low, i + half, i - half);
    let own = src[(base + i) as usize] * gain * factors[i as usize];
    let other = src[(base + o) as usize] * gain * factors[o as usize];
    let angle = select(low, i, i - half);
    let cos = rope[(angles + angle) as usize];
    let sin = rope[(angles + angle + half) as usize];
    own * cos + select(low, -1.0f32, 1.0f32) * other * sin
}

/// Apply per-head RMSNorm and half-split RoPE to queries `[count, heads, d]` into `out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn norm_rope_q_kernel(
    q_in: &[f32],
    norm: &[f32],
    rope: &[f32],
    q_out: &mut [f32],
    heads: u32,
    d: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    let head = CUBE_POS_X;
    let base = (row * heads + head) * d;
    let angles = row * d;
    let mut sq = 0.0f32;
    let mut j = UNIT_POS_X;
    while j < d {
        let v = q_in[(base + j) as usize];
        sq += v * v;
        j += step;
    }
    let gain = 1.0f32 / f32::sqrt(row_sum(sq) / (d as f32) + eps);
    let mut i = UNIT_POS_X;
    while i < d {
        q_out[(base + i) as usize] = norm_and_turn(q_in, base, norm, rope, angles, i, d, gain);
        i += step;
    }
}

/// Apply Qwen3 `q_norm` and RoPE to `[count, heads * d]` queries (`q_in` and `q_out` must not alias).
#[allow(clippy::too_many_arguments)]
pub fn norm_rope_q(
    c: &Client,
    q_in: &Handle,
    norm: &Handle,
    rope: &Handle,
    q_out: &Handle,
    count: usize,
    heads: usize,
    d: usize,
    eps: f32,
) {
    if count == 0 {
        return;
    }
    unsafe {
        norm_rope_q_kernel::launch_unchecked(
            c,
            CubeCount::Static(heads as u32, count as u32, 1),
            rows::single(c),
            arg(q_in, count * heads * d),
            arg(norm, d),
            arg(rope, count * d),
            arg(q_out, count * heads * d),
            heads as u32,
            d as u32,
            eps,
        );
    }
}

/// Apply `k_norm` + RoPE to fused `[count, 2 * kv_heads * d]` KV projection and scatter into the
/// slot/layer's circular sliding-window ring buffers at positions `pos_start .. pos_start + count`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn store_kv_ring_kernel(
    kv: &[f32],
    k_norm: &[f32],
    rope: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    kv_heads: u32,
    d: u32,
    eps: f32,
    pos_start: u32,
    ring_cap: u32,
    layer_offset: u32,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let row = CUBE_POS_Y;
    let head = CUBE_POS_X;
    let kv_dim = kv_heads * d;
    let k_src = row * 2u32 * kv_dim + head * d;
    let v_src = k_src + kv_dim;
    let angles = row * d;
    let mut sq = 0.0f32;
    let mut j = UNIT_POS_X;
    while j < d {
        let v = kv[(k_src + j) as usize];
        sq += v * v;
        j += step;
    }
    let gain = 1.0f32 / f32::sqrt(row_sum(sq) / (d as f32) + eps);
    let ring_pos = (pos_start + row) % ring_cap;
    let dst = layer_offset + ring_pos * kv_dim + head * d;
    let mut i = UNIT_POS_X;
    while i < d {
        k_cache[(dst + i) as usize] = norm_and_turn(kv, k_src, k_norm, rope, angles, i, d, gain);
        v_cache[(dst + i) as usize] = kv[(v_src + i) as usize];
        i += step;
    }
}

/// Scatter `[count, 2 * kv_heads * d]` (fused `[k | v]`) into the circular KV cache.
#[allow(clippy::too_many_arguments)]
pub fn store_kv_ring(
    c: &Client,
    kv: &Handle,
    k_norm: &Handle,
    rope: &Handle,
    k_cache: &Handle,
    v_cache: &Handle,
    kv_cache_elems: usize,
    count: usize,
    kv_heads: usize,
    d: usize,
    eps: f32,
    pos_start: usize,
    ring_cap: usize,
    layer_offset: usize,
) {
    if count == 0 {
        return;
    }
    let kv_dim = kv_heads * d;
    unsafe {
        store_kv_ring_kernel::launch_unchecked(
            c,
            CubeCount::Static(kv_heads as u32, count as u32, 1),
            rows::single(c),
            arg(kv, count * 2 * kv_dim),
            arg(k_norm, d),
            arg(rope, count * d),
            arg(k_cache, kv_cache_elems),
            arg(v_cache, kv_cache_elems),
            kv_heads as u32,
            d as u32,
            eps,
            pos_start as u32,
            ring_cap as u32,
            layer_offset as u32,
        );
    }
}

/// Online-softmax GQA attention over DFlash-2's circular sliding-window KV cache.
///
/// One cube per `(head, query_row)`. Each plane accumulates a strided subset of visible positions
/// and merges via shared memory. Supports both non-causal (`is_causal = false`) and causal
/// (`is_causal = true`), with optional sliding window (`window == 0` means full attention).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dflash_attend_kernel(
    q_buf: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    heads: u32,
    kv_heads: u32,
    d: u32,
    start: u32,
    verify_size: u32,
    valid_start: u32,
    ring_cap: u32,
    layer_offset: u32,
    window: u32,
    #[comptime] is_causal: bool,
    #[comptime] loads: usize,
    #[comptime] planes: usize,
) {
    let lanes = row_lanes().comptime();
    let step = comptime!(lanes as u32);
    let head = CUBE_POS_X;
    let qt = CUBE_POS_Y;
    let kv = head / (heads / kv_heads);
    let kv_dim = kv_heads * d;
    let q_base = (qt * heads + head) * d;

    let mut q = Array::<f32>::new(loads);
    let mut acc = Array::<f32>::new(loads);
    #[unroll]
    for n in 0..loads {
        let i = UNIT_POS_X + step * n as u32;
        q[n] = q_buf[(q_base + i) as usize];
        acc[n] = 0.0f32;
    }

    let q_pos = start + qt;
    let mut first = valid_start;
    if window > 0u32 && q_pos + 1u32 > window {
        let w_first = q_pos + 1u32 - window;
        first = select(w_first > first, w_first, first);
    }
    let mut last_excl = if is_causal {
        q_pos + 1u32
    } else {
        start + verify_size
    };
    if !is_causal && window > 0u32 {
        let w_last = q_pos + window;
        last_excl = select(w_last < last_excl, w_last, last_excl);
    }
    let count = select(last_excl > first, last_excl - first, 0u32);

    let inv_root = 1.0f32 / f32::sqrt(d as f32);
    let mut high = inv_root * 0.0f32 - 1e30f32;
    let mut sum = inv_root * 0.0f32;

    let mut place = UNIT_POS_Y;
    while place < count {
        let t = first + place;
        let ring_pos = t % ring_cap;
        let kv_base = layer_offset + ring_pos * kv_dim + kv * d;
        let mut dot = 0.0f32;
        #[unroll]
        for n in 0..loads {
            let i = UNIT_POS_X + step * n as u32;
            dot += q[n] * k_cache[(kv_base + i) as usize];
        }
        let score = row_sum(dot) * inv_root;
        if score > high {
            let shrink = exp_neg_cube(score - high);
            sum *= shrink;
            #[unroll]
            for n in 0..loads {
                acc[n] *= shrink;
            }
            high = score;
        }
        let w = exp_neg_cube(high - score);
        sum += w;
        #[unroll]
        for n in 0..loads {
            let i = UNIT_POS_X + step * n as u32;
            acc[n] += w * v_cache[(kv_base + i) as usize];
        }
        place += planes as u32;
    }

    // Merge across planes using shared memory.
    let plane = UNIT_POS_Y as usize;
    let mut highs = Shared::<[f32]>::new_slice(planes);
    let mut sums = Shared::<[f32]>::new_slice(planes);
    let block = loads * lanes;
    let mut parts = Shared::<[f32]>::new_slice(planes * block);
    if UNIT_POS_X == 0u32 {
        highs[plane] = high;
    }
    sync_cube();

    let mut top = highs[0];
    for p in 1..planes {
        let other = highs[p];
        top = select(other > top, other, top);
    }
    let shrink = select(sum > 0.0f32, exp_neg_cube(top - high), 0.0f32);
    if UNIT_POS_X == 0u32 {
        sums[plane] = sum * shrink;
    }
    #[unroll]
    for n in 0..loads {
        let i = UNIT_POS_X as usize + lanes * n;
        parts[plane * block + i] = acc[n] * shrink;
    }
    sync_cube();

    let mut o = UNIT_POS;
    while o < d {
        let mut value = 0.0f32;
        let mut total = 0.0f32;
        for p in 0..planes {
            value += parts[p * block + o as usize];
            total += sums[p];
        }
        out[(q_base + o) as usize] = select(total > 0.0f32, value / total, 0.0f32);
        o += step * planes as u32;
    }
}

/// Run DFlash-2 GQA attention for `verify_size` query rows at `[start .. start + verify_size)`.
#[allow(clippy::too_many_arguments)]
pub fn dflash_attend(
    c: &Client,
    q: &Handle,
    k_cache: &Handle,
    v_cache: &Handle,
    kv_cache_elems: usize,
    out: &Handle,
    verify_size: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    start: usize,
    valid_start: usize,
    ring_cap: usize,
    layer_offset: usize,
    window: Option<usize>,
    is_causal: bool,
) {
    if verify_size == 0 {
        return;
    }
    let lanes = rows::lanes(c);
    assert!(
        d.is_multiple_of(lanes),
        "DFlash-2 head_dim {d} must be a multiple of device row lanes {lanes}"
    );
    let loads = d / lanes;
    let planes = rows::fitting(c, UNITS, d + 2).max(1);
    let dim = CubeDim::new_2d(lanes as u32, planes as u32);
    unsafe {
        dflash_attend_kernel::launch_unchecked(
            c,
            CubeCount::Static(heads as u32, verify_size as u32, 1),
            dim,
            arg(q, verify_size * heads * d),
            arg(k_cache, kv_cache_elems),
            arg(v_cache, kv_cache_elems),
            arg(out, verify_size * heads * d),
            heads as u32,
            kv_heads as u32,
            d as u32,
            start as u32,
            verify_size as u32,
            valid_start as u32,
            ring_cap as u32,
            layer_offset as u32,
            window.unwrap_or(0) as u32,
            is_causal,
            loads,
            planes,
        );
    }
}

/// Pure-arithmetic `tanh(x)` for any sign, matching `activate.rs::tanh_positive`.
#[cube]
fn tanh_signed(x: f32) -> f32 {
    let neg = x < 0.0f32;
    let ax = select(neg, -x, x);
    let s = ax * ax;
    let series = 1.0f32
        + s * (-0.33333334f32 + s * (0.13333334f32 + s * (-0.053968254f32 + s * 0.021869488f32)));
    let rest = exp_neg_cube(2.0f32 * ax);
    let mag = select(ax < 0.25f32, ax * series, (1.0f32 - rest) / (1.0f32 + rest));
    select(neg, -mag, mag)
}

/// Exact per-chunk top-K extraction from `[rows, vocab]` logits with optional scaling & softcapping.
///
/// Each cube reads `TOPK_CHUNK = 2048` logits into shared memory once and extracts the exact top
/// `top_k` values and global token IDs via a deterministic shared-memory tree reduction (ties broken
/// by smaller token ID). Subgroup-size independent.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn topk_chunk_kernel(
    logits: &[f32],
    out_vals: &mut [f32],
    out_ids: &mut [u32],
    vocab: u32,
    chunks: u32,
    top_k: u32,
    multiplier: f32,
    softcap: f32,
) {
    let row = CUBE_POS_Y;
    let chunk = CUBE_POS_X;
    let chunk_start = chunk * TOPK_CHUNK as u32;
    let row_base = row * vocab;

    let mut buf = Shared::<[f32]>::new_slice(TOPK_CHUNK);
    let mut red_val = Shared::<[f32]>::new_slice(UNITS);
    let mut red_idx = Shared::<[u32]>::new_slice(UNITS);

    // Single coalesced load of this chunk into shared memory.
    let neg_inf = 0.0f32 * multiplier - 3.4e38f32;
    let mut i = UNIT_POS;
    while i < TOPK_CHUNK as u32 {
        let tok = chunk_start + i;
        let mut val = neg_inf;
        if tok < vocab {
            val = logits[(row_base + tok) as usize] * multiplier;
            if softcap > 0.0f32 {
                val = tanh_signed(val / softcap) * softcap;
            }
        }
        buf[i as usize] = val;
        i += UNITS as u32;
    }
    sync_cube();

    let out_base = (row * chunks + chunk) * top_k;
    for r in 0u32..top_k {
        let mut best_v = neg_inf;
        let mut best_i = vocab | 0xFFFF_FFFFu32;
        let mut j = UNIT_POS;
        while j < TOPK_CHUNK as u32 {
            let v = buf[j as usize];
            let better = v > best_v || (v == best_v && j < best_i);
            best_v = select(better, v, best_v);
            best_i = select(better, j, best_i);
            j += UNITS as u32;
        }
        let u = UNIT_POS as usize;
        red_val[u] = best_v;
        red_idx[u] = best_i;
        sync_cube();

        #[unroll]
        for shift in 0..8usize {
            let stride = comptime!(UNITS >> (shift + 1));
            if u < stride {
                let ov = red_val[u + stride];
                let oi = red_idx[u + stride];
                let cv = red_val[u];
                let ci = red_idx[u];
                let better = ov > cv || (ov == cv && oi < ci);
                red_val[u] = select(better, ov, cv);
                red_idx[u] = select(better, oi, ci);
            }
            sync_cube();
        }

        if u == 0 {
            let win_i = red_idx[0];
            let win_v = red_val[0];
            let tok = select(win_i < TOPK_CHUNK as u32, chunk_start + win_i, 0u32);
            out_vals[(out_base + r) as usize] = win_v;
            out_ids[(out_base + r) as usize] = tok;
            if win_i < TOPK_CHUNK as u32 {
                buf[win_i as usize] = neg_inf;
            }
        }
        sync_cube();
    }
}

/// Extract per-chunk top-`top_k` `(value, token_id)` pairs from `[rows, vocab]` logits.
///
/// Output buffers have length `rows * vocab.div_ceil(TOPK_CHUNK) * top_k`.
#[allow(clippy::too_many_arguments)]
pub fn topk_logits(
    c: &Client,
    logits: &Handle,
    out_vals: &Handle,
    out_ids: &Handle,
    rows: usize,
    vocab: usize,
    top_k: usize,
    multiplier: f32,
    softcap: f32,
) {
    if rows == 0 {
        return;
    }
    let chunks = vocab.div_ceil(TOPK_CHUNK);
    let out_len = rows * chunks * top_k;
    unsafe {
        topk_chunk_kernel::launch_unchecked(
            c,
            CubeCount::Static(chunks as u32, rows as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            arg(logits, rows * vocab),
            arg(out_vals, out_len),
            arg(out_ids, out_len),
            vocab as u32,
            chunks as u32,
            top_k as u32,
            multiplier,
            softcap,
        );
    }
}
