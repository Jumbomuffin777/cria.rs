//! Pure-Rust OCP Microscaling (`MXFP4`, `MXFP6`, `MXFP8`), `NVFP4`, `BF16`, `FP16`, and `FP8` codecs.

use crate::OcpError;
use cria_recipes::QuantFormat;
use half::{bf16, f16};
use rayon::prelude::*;

const PAR_ELEM_THRESHOLD: usize = 65_536;

/// Decode an OCP `UE8M0` unsigned power-of-two scale byte to `f32`.
///
/// - `0xFF` represents `NaN`.
/// - `0x00` represents $2^{-127}$ (encoded as subnormal `0x0040_0000` in IEEE-754 f32).
/// - `e in 1..=254` represents $2^{e - 127}$.
#[inline]
pub fn ue8m0_to_f32(bits: u8) -> f32 {
    match bits {
        0xFF => f32::NAN,
        0x00 => f32::from_bits(0x0040_0000),
        e => f32::from_bits((e as u32) << 23),
    }
}

/// Encode a positive finite scale into OCP `UE8M0` using ceiling rounding so the
/// block's maximum element does not overflow the narrow element format.
#[inline]
pub fn f32_to_ue8m0_ceil(scale: f32) -> u8 {
    if !scale.is_finite() {
        return 0xFF;
    }
    if scale <= 0.0 {
        return 0;
    }
    let bits = scale.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    // Subnormal f32 values clamp to 2^-127 (code 0).
    if exp == 0 {
        return 0;
    }
    let ceiled = if mant != 0 { exp + 1 } else { exp };
    ceiled.clamp(0, 254) as u8
}

/// 16-entry LUT for FP4 `E2M1` (sign bit 3, 2 exponent bits, 1 mantissa bit).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Encode `val` to FP4 `E2M1` nibble using exact round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_e2m1_rne(val: f32) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let sign = if val.is_sign_negative() { 0x8u8 } else { 0x0u8 };
    let a = val.abs();
    // Exact ties-to-even midpoints:
    // 0.0 (even, 0), 0.5 (odd, 1), 1.0 (even, 2), 1.5 (odd, 3),
    // 2.0 (even, 4), 3.0 (odd, 5), 4.0 (even, 6), 6.0 (odd, 7)
    let mag = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Decode FP8 `E4M3FN` (bias 7, max 448.0, `0x7F`/`0xFF` = NaN).
#[inline]
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * (1.0 / 512.0) // mant * 2^-9
    } else {
        (1.0 + (mant as f32) / 8.0) * f32::from_bits(((exp as i32 - 7 + 127) as u32) << 23)
    };
    if sign != 0 { -mag } else { mag }
}

/// Encode `f32` to FP8 `E4M3FN` using exact round-to-nearest-even (clamped to ±448.0).
/// Uses branchless IEEE-754 bit extraction instead of `f32::log2()`.
#[inline]
pub fn f32_to_e4m3_rne(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return 0x7F; // NaN
    }
    if abs_bits == 0 {
        return sign;
    }
    // 448.0f32 = 0x43E0_0000
    if abs_bits >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    // 2^-6 = 0x3C80_0000 (min normal E4M3FN)
    if abs_bits < 0x3C80_0000 {
        let a = f32::from_bits(abs_bits);
        let k = (a * 512.0).round_ties_even() as u8;
        return sign | k.min(8);
    }
    let exp_unbiased = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let mant = abs_bits & 0x007F_FFFF;
    // Shift 23-bit mantissa down to 3 bits with round-to-nearest-even.
    let shifted = mant >> 20;
    let rem = mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (shifted & 1) != 0);
    let mant_rounded = shifted + round_up as u32;
    let (e, m) = if mant_rounded == 8 {
        (exp_unbiased + 8, 0u32)
    } else {
        (exp_unbiased + 7, mant_rounded)
    };
    if e > 15 || (e == 15 && m >= 7) {
        return sign | 0x7E;
    }
    sign | ((e as u8) << 3) | (m as u8)
}

/// Decode FP8 `E5M2` (bias 15, IEEE-like inf/NaN).
#[inline]
pub fn e5m2_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 2) & 0x1F;
    let mant = bits & 0x03;
    if exp == 0x1F {
        return if mant == 0 {
            if sign != 0 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else {
            f32::NAN
        };
    }
    let mag = if exp == 0 {
        (mant as f32) * f32::from_bits(((127 - 16) as u32) << 23) // mant * 2^-16
    } else {
        (1.0 + (mant as f32) / 4.0) * f32::from_bits(((exp as i32 - 15 + 127) as u32) << 23)
    };
    if sign != 0 { -mag } else { mag }
}

/// Encode `f32` to FP8 `E5M2` using round-to-nearest-even (clamped to ±57344.0).
/// Uses branchless IEEE-754 bit extraction instead of `f32::log2()`.
#[inline]
pub fn f32_to_e5m2_rne(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return 0x7F; // NaN
    }
    if abs_bits == 0 {
        return sign;
    }
    // 57344.0f32 = 0x4760_0000
    if abs_bits >= 0x4760_0000 {
        return sign | 0x7B;
    }
    // 2^-14 = 0x3880_0000 (min normal E5M2)
    if abs_bits < 0x3880_0000 {
        let a = f32::from_bits(abs_bits);
        let k = (a * 65536.0).round_ties_even() as u8;
        return sign | k.min(4);
    }
    let exp_unbiased = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let mant = abs_bits & 0x007F_FFFF;
    let shifted = mant >> 21;
    let rem = mant & 0x001F_FFFF;
    let round_up = rem > 0x0010_0000 || (rem == 0x0010_0000 && (shifted & 1) != 0);
    let mant_rounded = shifted + round_up as u32;
    let (e, m) = if mant_rounded == 4 {
        (exp_unbiased + 16, 0u32)
    } else {
        (exp_unbiased + 15, mant_rounded)
    };
    if e >= 31 {
        return sign | 0x7B;
    }
    sign | ((e as u8) << 2) | (m as u8)
}

/// Decode FP6 `E3M2` (bias 3, max 28.0, 6-bit code in low bits).
#[inline]
pub fn e3m2_to_f32(code: u8) -> f32 {
    let c = code & 0x3F;
    let sign = (c >> 5) & 1;
    let exp = (c >> 2) & 0x07;
    let mant = c & 0x03;
    let mag = if exp == 0 {
        (mant as f32) * 0.0625 // mant * 2^-4
    } else {
        (1.0 + (mant as f32) / 4.0) * f32::from_bits(((exp as i32 - 3 + 127) as u32) << 23)
    };
    if sign != 0 { -mag } else { mag }
}

/// Encode `f32` to FP6 `E3M2` (6-bit code) by nearest-even lookup over the 32 magnitudes.
#[inline]
pub fn f32_to_e3m2_rne(val: f32) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let sign = if val.is_sign_negative() {
        0x20u8
    } else {
        0x00u8
    };
    let a = val.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for m in 0..32u8 {
        let repr = e3m2_to_f32(m);
        let err = (a - repr).abs();
        if err < best_err || (err == best_err && (m & 1) == 0) {
            best_err = err;
            best = m;
        }
    }
    sign | best
}

/// Decode FP6 `E2M3` (bias 1, max 7.5, 6-bit code in low bits).
#[inline]
pub fn e2m3_to_f32(code: u8) -> f32 {
    let c = code & 0x3F;
    let sign = (c >> 5) & 1;
    let exp = (c >> 3) & 0x03;
    let mant = c & 0x07;
    let mag = if exp == 0 {
        (mant as f32) * 0.125 // mant * 2^-3
    } else {
        (1.0 + (mant as f32) / 8.0) * f32::from_bits(((exp as i32 - 1 + 127) as u32) << 23)
    };
    if sign != 0 { -mag } else { mag }
}

/// Encode `f32` to FP6 `E2M3` (6-bit code) by nearest-even lookup over the 32 magnitudes.
#[inline]
pub fn f32_to_e2m3_rne(val: f32) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let sign = if val.is_sign_negative() {
        0x20u8
    } else {
        0x00u8
    };
    let a = val.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for m in 0..32u8 {
        let repr = e2m3_to_f32(m);
        let err = (a - repr).abs();
        if err < best_err || (err == best_err && (m & 1) == 0) {
            best_err = err;
            best = m;
        }
    }
    sign | best
}

/// Bit-pack 32 6-bit codes into 24 bytes (4 values per 3 bytes, LSB-first).
pub fn pack_fp6_block32(codes: &[u8; 32], out: &mut [u8; 24]) {
    for g in 0..8 {
        let c0 = (codes[g * 4] & 0x3F) as u32;
        let c1 = (codes[g * 4 + 1] & 0x3F) as u32;
        let c2 = (codes[g * 4 + 2] & 0x3F) as u32;
        let c3 = (codes[g * 4 + 3] & 0x3F) as u32;
        let packed = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
        out[g * 3] = (packed & 0xFF) as u8;
        out[g * 3 + 1] = ((packed >> 8) & 0xFF) as u8;
        out[g * 3 + 2] = ((packed >> 16) & 0xFF) as u8;
    }
}

/// Unpack 24 bytes into 32 6-bit codes (LSB-first).
pub fn unpack_fp6_block32(bytes: &[u8; 24], out: &mut [u8; 32]) {
    for g in 0..8 {
        let packed = (bytes[g * 3] as u32)
            | ((bytes[g * 3 + 1] as u32) << 8)
            | ((bytes[g * 3 + 2] as u32) << 16);
        out[g * 4] = (packed & 0x3F) as u8;
        out[g * 4 + 1] = ((packed >> 6) & 0x3F) as u8;
        out[g * 4 + 2] = ((packed >> 12) & 0x3F) as u8;
        out[g * 4 + 3] = ((packed >> 18) & 0x3F) as u8;
    }
}

/// Pack a block as E2M1 nibbles with the candidate `(code, scale)` of least squared error, and
/// return its code. Clipping the largest value often costs less than the coarser step that a
/// covering scale forces on all other values. Ties keep the earlier candidate.
fn encode_e2m1_block(
    block: &[f32],
    candidates: impl Iterator<Item = (u8, f32)>,
    out: &mut [u8],
) -> u8 {
    let inverse = |scale: f32| if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let mut best = (f32::INFINITY, 0u8, 0.0f32);
    for (code, scale) in candidates {
        let inv = inverse(scale);
        let error: f32 = block
            .iter()
            .map(|&v| (v - e2m1_to_f32(f32_to_e2m1_rne(v * inv)) * scale).powi(2))
            .sum();
        if error < best.0 {
            best = (error, code, inv);
        }
    }
    for (byte, &[low, high]) in out.iter_mut().zip(block.as_chunks::<2>().0) {
        let nibble = |v: f32| f32_to_e2m1_rne(v * best.2) & 0x0F;
        *byte = nibble(low) | (nibble(high) << 4);
    }
    best.1
}

/// Packed quantized tensor payload (split Data and Scale planes).
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
    pub tensor_scale: Option<f32>,
    pub logical_shape: Vec<usize>,
    pub padded_shape: Vec<usize>,
    pub format: QuantFormat,
}

/// Quantize a contiguous row-major `f32` tensor into a split SoA OCP representation.
pub fn quantize_tensor(
    values: &[f32],
    shape: &[usize],
    format: QuantFormat,
) -> Result<QuantizedTensor, OcpError> {
    quantize_chunk(values, shape, format, None)
}

pub(crate) fn quantize_chunk(
    values: &[f32],
    shape: &[usize],
    format: QuantFormat,
    global_amax: Option<f32>,
) -> Result<QuantizedTensor, OcpError> {
    let expected: usize = shape.iter().product();
    if values.len() != expected {
        return Err(OcpError::InvalidShape(format!(
            "expected {expected} elements for shape {shape:?}, got {}",
            values.len()
        )));
    }
    let (rows, cols) = if shape.len() <= 1 {
        (1usize, shape.first().copied().unwrap_or(0))
    } else {
        (
            shape[..shape.len() - 1].iter().product(),
            *shape.last().unwrap(),
        )
    };
    let sizes = format.packed_sizes(rows, cols);
    let mut padded_shape = shape.to_vec();
    if let Some(last) = padded_shape.last_mut() {
        *last = sizes.padded_cols;
    }

    let mut data = vec![0u8; sizes.data_bytes];
    let mut scales = vec![0u8; sizes.scale_bytes];
    let mut tensor_scale = None;
    let use_par = values.len() >= PAR_ELEM_THRESHOLD;

    match format {
        QuantFormat::Bf16 => {
            if use_par {
                data.par_chunks_exact_mut(2)
                    .zip(values.par_iter())
                    .for_each(|(dst, &v)| dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes()));
            } else {
                for (i, &v) in values.iter().enumerate() {
                    let b = bf16::from_f32(v).to_le_bytes();
                    data[i * 2] = b[0];
                    data[i * 2 + 1] = b[1];
                }
            }
        }
        QuantFormat::Fp16 => {
            if use_par {
                data.par_chunks_exact_mut(2)
                    .zip(values.par_iter())
                    .for_each(|(dst, &v)| dst.copy_from_slice(&f16::from_f32(v).to_le_bytes()));
            } else {
                for (i, &v) in values.iter().enumerate() {
                    let b = f16::from_f32(v).to_le_bytes();
                    data[i * 2] = b[0];
                    data[i * 2 + 1] = b[1];
                }
            }
        }
        QuantFormat::Fp32 => data.copy_from_slice(bytemuck::cast_slice(values)),
        QuantFormat::Fp8E4m3 => {
            let amax = if let Some(max) = global_amax {
                max
            } else if use_par {
                values
                    .par_iter()
                    .fold(|| 0.0f32, |m, &v| m.max(v.abs()))
                    .reduce(|| 0.0f32, f32::max)
            } else {
                values.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
            };
            let t_scale = if amax == 0.0 { 1.0 } else { amax / 448.0 };
            let inv = 1.0 / t_scale;
            if use_par {
                data.par_iter_mut()
                    .zip(values.par_iter())
                    .for_each(|(dst, &v)| *dst = f32_to_e4m3_rne(v * inv));
            } else {
                for (i, &v) in values.iter().enumerate() {
                    data[i] = f32_to_e4m3_rne(v * inv);
                }
            }
            tensor_scale = Some(t_scale);
        }
        QuantFormat::Fp8E5m2 => {
            let amax = if let Some(max) = global_amax {
                max
            } else if use_par {
                values
                    .par_iter()
                    .fold(|| 0.0f32, |m, &v| m.max(v.abs()))
                    .reduce(|| 0.0f32, f32::max)
            } else {
                values.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
            };
            let t_scale = if amax == 0.0 { 1.0 } else { amax / 57344.0 };
            let inv = 1.0 / t_scale;
            if use_par {
                data.par_iter_mut()
                    .zip(values.par_iter())
                    .for_each(|(dst, &v)| *dst = f32_to_e5m2_rne(v * inv));
            } else {
                for (i, &v) in values.iter().enumerate() {
                    data[i] = f32_to_e5m2_rne(v * inv);
                }
            }
            tensor_scale = Some(t_scale);
        }
        QuantFormat::Mxfp4E2m1 => {
            let blocks_per_row = sizes.padded_cols / 32;
            let row_data_bytes = sizes.padded_cols / 2;
            let quant_row = |row_in: &[f32], row_data: &mut [u8], row_scales: &mut [u8]| {
                for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks_per_row) {
                    let start = b * 32;
                    let mut amax = 0.0f32;
                    let mut buf = [0.0f32; 32];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        let v = row_in.get(start + i).copied().unwrap_or(0.0);
                        *slot = v;
                        amax = amax.max(v.abs());
                    }
                    let covering = if amax == 0.0 {
                        0u8
                    } else {
                        f32_to_ue8m0_ceil(amax / 6.0)
                    };
                    let candidates = (covering.saturating_sub(2)..=covering)
                        .rev()
                        .map(|bits| (bits, ue8m0_to_f32(bits)));
                    *scale_slot =
                        encode_e2m1_block(&buf, candidates, &mut row_data[b * 16..(b + 1) * 16]);
                }
            };
            if use_par && cols > 0 && row_data_bytes > 0 && blocks_per_row > 0 {
                data.par_chunks_exact_mut(row_data_bytes)
                    .zip(scales.par_chunks_exact_mut(blocks_per_row))
                    .zip(values.par_chunks_exact(cols))
                    .for_each(|((rd, rs), ri)| quant_row(ri, rd, rs));
            } else {
                for r in 0..rows {
                    let ri = &values[r * cols..(r + 1) * cols];
                    let rd = &mut data[r * row_data_bytes..(r + 1) * row_data_bytes];
                    let rs = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
                    quant_row(ri, rd, rs);
                }
            }
        }
        QuantFormat::Nvfp4E2m1 => {
            // Two-level scale: global f32 tensor_scale normalizes block scales into E4M3FN range.
            let amax = if let Some(max) = global_amax {
                max
            } else if use_par {
                values
                    .par_iter()
                    .fold(|| 0.0f32, |m, &v| m.max(v.abs()))
                    .reduce(|| 0.0f32, f32::max)
            } else {
                values.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
            };
            let t_scale = if amax == 0.0 {
                1.0
            } else {
                amax / (6.0 * 448.0)
            };
            tensor_scale = Some(t_scale);
            let blocks_per_row = sizes.padded_cols / 16;
            let row_data_bytes = sizes.padded_cols / 2;
            let quant_row = |row_in: &[f32], row_data: &mut [u8], row_scales: &mut [u8]| {
                for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks_per_row) {
                    let start = b * 16;
                    let mut b_amax = 0.0f32;
                    let mut buf = [0.0f32; 16];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        let v = row_in.get(start + i).copied().unwrap_or(0.0);
                        *slot = v;
                        b_amax = b_amax.max(v.abs());
                    }
                    let raw_bs = if b_amax == 0.0 {
                        0.0
                    } else {
                        (b_amax / 6.0) / t_scale
                    };
                    // Positive E4M3 codes grow with their value, eight per octave.
                    let covering = f32_to_e4m3_rne(raw_bs);
                    let candidates = (covering.saturating_sub(6)..=covering)
                        .rev()
                        .map(|bits| (bits, e4m3_to_f32(bits) * t_scale));
                    *scale_slot =
                        encode_e2m1_block(&buf, candidates, &mut row_data[b * 8..(b + 1) * 8]);
                }
            };
            if use_par && cols > 0 && row_data_bytes > 0 && blocks_per_row > 0 {
                data.par_chunks_exact_mut(row_data_bytes)
                    .zip(scales.par_chunks_exact_mut(blocks_per_row))
                    .zip(values.par_chunks_exact(cols))
                    .for_each(|((rd, rs), ri)| quant_row(ri, rd, rs));
            } else {
                for r in 0..rows {
                    let ri = &values[r * cols..(r + 1) * cols];
                    let rd = &mut data[r * row_data_bytes..(r + 1) * row_data_bytes];
                    let rs = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
                    quant_row(ri, rd, rs);
                }
            }
        }
        QuantFormat::FractionalQ4 => {
            // Exact formula from Meta's qat_quantization_spec.json:
            // span = where(high - low > 0, high - low, abs(high))
            // scale = fp16(max(span / 15.0, 2^-24))
            // offset = fp16(low / scale)
            // q = rtne(w / scale - offset).clamp(0, 15)
            // dequant = (q + offset) * scale
            const MIN_SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
            let blocks_per_row = sizes.padded_cols / 256;
            let row_data_bytes = sizes.padded_cols / 2;
            let row_scale_bytes = blocks_per_row * 4;
            let quant_row = |row_in: &[f32], row_data: &mut [u8], row_scales: &mut [u8]| {
                for b in 0..blocks_per_row {
                    let start = b * 256;
                    let mut low = f32::INFINITY;
                    let mut high = f32::NEG_INFINITY;
                    let mut buf = [0.0f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        let v = row_in.get(start + i).copied().unwrap_or(0.0);
                        *slot = v;
                        low = low.min(v);
                        high = high.max(v);
                    }
                    let span = if high - low > 0.0 {
                        high - low
                    } else {
                        high.abs()
                    };
                    let scale_h = f16::from_f32((span / 15.0).max(MIN_SCALE));
                    let scale = scale_h.to_f32();
                    let offset_h = f16::from_f32(low / scale);
                    let offset = offset_h.to_f32();
                    let s_out = &mut row_scales[b * 4..(b + 1) * 4];
                    s_out[0..2].copy_from_slice(&scale_h.to_le_bytes());
                    s_out[2..4].copy_from_slice(&offset_h.to_le_bytes());
                    let d_out = &mut row_data[b * 128..(b + 1) * 128];
                    for (pair, byte) in d_out.iter_mut().enumerate() {
                        let q0 = (buf[pair * 2] / scale - offset)
                            .round_ties_even()
                            .clamp(0.0, 15.0) as u8;
                        let q1 = (buf[pair * 2 + 1] / scale - offset)
                            .round_ties_even()
                            .clamp(0.0, 15.0) as u8;
                        *byte = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    }
                }
            };
            if use_par && cols > 0 && row_data_bytes > 0 && row_scale_bytes > 0 {
                data.par_chunks_exact_mut(row_data_bytes)
                    .zip(scales.par_chunks_exact_mut(row_scale_bytes))
                    .zip(values.par_chunks_exact(cols))
                    .for_each(|((rd, rs), ri)| quant_row(ri, rd, rs));
            } else {
                for r in 0..rows {
                    let ri = &values[r * cols..(r + 1) * cols];
                    let rd = &mut data[r * row_data_bytes..(r + 1) * row_data_bytes];
                    let rs = &mut scales[r * row_scale_bytes..(r + 1) * row_scale_bytes];
                    quant_row(ri, rd, rs);
                }
            }
        }
        QuantFormat::Mxfp6E3m2 | QuantFormat::Mxfp6E2m3 => {
            let is_e3m2 = format == QuantFormat::Mxfp6E3m2;
            let elem_max = if is_e3m2 { 28.0f32 } else { 7.5f32 };
            let blocks_per_row = sizes.padded_cols / 32;
            let row_data_bytes = blocks_per_row * 24;
            let quant_row = |row_in: &[f32], row_data: &mut [u8], row_scales: &mut [u8]| {
                for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks_per_row) {
                    let start = b * 32;
                    let mut amax = 0.0f32;
                    let mut buf = [0.0f32; 32];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        let v = row_in.get(start + i).copied().unwrap_or(0.0);
                        *slot = v;
                        amax = amax.max(v.abs());
                    }
                    let scale_bits = if amax == 0.0 {
                        0u8
                    } else {
                        f32_to_ue8m0_ceil(amax / elem_max)
                    };
                    let inv = if amax == 0.0 {
                        0.0
                    } else {
                        1.0 / ue8m0_to_f32(scale_bits)
                    };
                    *scale_slot = scale_bits;
                    let mut codes = [0u8; 32];
                    for (i, slot) in codes.iter_mut().enumerate() {
                        *slot = if is_e3m2 {
                            f32_to_e3m2_rne(buf[i] * inv)
                        } else {
                            f32_to_e2m3_rne(buf[i] * inv)
                        };
                    }
                    let out_base = b * 24;
                    let out_arr: &mut [u8; 24] =
                        (&mut row_data[out_base..out_base + 24]).try_into().unwrap();
                    pack_fp6_block32(&codes, out_arr);
                }
            };
            if use_par && cols > 0 && row_data_bytes > 0 && blocks_per_row > 0 {
                data.par_chunks_exact_mut(row_data_bytes)
                    .zip(scales.par_chunks_exact_mut(blocks_per_row))
                    .zip(values.par_chunks_exact(cols))
                    .for_each(|((rd, rs), ri)| quant_row(ri, rd, rs));
            } else {
                for r in 0..rows {
                    let ri = &values[r * cols..(r + 1) * cols];
                    let rd = &mut data[r * row_data_bytes..(r + 1) * row_data_bytes];
                    let rs = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
                    quant_row(ri, rd, rs);
                }
            }
        }
        QuantFormat::Mxfp8E4m3 | QuantFormat::Mxfp8E5m2 => {
            let is_e4m3 = format == QuantFormat::Mxfp8E4m3;
            let elem_max = if is_e4m3 { 448.0f32 } else { 57344.0f32 };
            let blocks_per_row = sizes.padded_cols / 32;
            let row_data_bytes = sizes.padded_cols;
            let quant_row = |row_in: &[f32], row_data: &mut [u8], row_scales: &mut [u8]| {
                for (b, scale_slot) in row_scales.iter_mut().enumerate().take(blocks_per_row) {
                    let start = b * 32;
                    let mut amax = 0.0f32;
                    let mut buf = [0.0f32; 32];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        let v = row_in.get(start + i).copied().unwrap_or(0.0);
                        *slot = v;
                        amax = amax.max(v.abs());
                    }
                    let scale_bits = if amax == 0.0 {
                        0u8
                    } else {
                        f32_to_ue8m0_ceil(amax / elem_max)
                    };
                    let inv = if amax == 0.0 {
                        0.0
                    } else {
                        1.0 / ue8m0_to_f32(scale_bits)
                    };
                    *scale_slot = scale_bits;
                    let out_base = b * 32;
                    for (i, slot) in row_data[out_base..out_base + 32].iter_mut().enumerate() {
                        *slot = if is_e4m3 {
                            f32_to_e4m3_rne(buf[i] * inv)
                        } else {
                            f32_to_e5m2_rne(buf[i] * inv)
                        };
                    }
                }
            };
            if use_par && cols > 0 && row_data_bytes > 0 && blocks_per_row > 0 {
                data.par_chunks_exact_mut(row_data_bytes)
                    .zip(scales.par_chunks_exact_mut(blocks_per_row))
                    .zip(values.par_chunks_exact(cols))
                    .for_each(|((rd, rs), ri)| quant_row(ri, rd, rs));
            } else {
                for r in 0..rows {
                    let ri = &values[r * cols..(r + 1) * cols];
                    let rd = &mut data[r * row_data_bytes..(r + 1) * row_data_bytes];
                    let rs = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
                    quant_row(ri, rd, rs);
                }
            }
        }
    }

    Ok(QuantizedTensor {
        data,
        scales,
        tensor_scale,
        logical_shape: shape.to_vec(),
        padded_shape,
        format,
    })
}

/// Dequantize a split SoA OCP tensor back into contiguous logical-shape `f32` values.
pub fn dequantize_tensor(
    data: &[u8],
    scales: &[u8],
    tensor_scale: Option<f32>,
    logical_shape: &[usize],
    padded_shape: &[usize],
    format: QuantFormat,
) -> Result<Vec<f32>, OcpError> {
    dequantize_tensor_planes(
        data,
        scales,
        &[],
        tensor_scale,
        logical_shape,
        padded_shape,
        format,
    )
}

/// Like [`dequantize_tensor`], also accepting a separate per-block `offsets` plane for unpacked
/// affine formats (`QuantFormat::FractionalQ4`). When `offsets` is empty, `scales` holds
/// interleaved `(scale_f16, offset_f16)` pairs.
pub fn dequantize_tensor_planes(
    data: &[u8],
    scales: &[u8],
    offsets: &[u8],
    tensor_scale: Option<f32>,
    logical_shape: &[usize],
    padded_shape: &[usize],
    format: QuantFormat,
) -> Result<Vec<f32>, OcpError> {
    let (rows, cols) = if logical_shape.len() <= 1 {
        (1usize, logical_shape.first().copied().unwrap_or(0))
    } else {
        (
            logical_shape[..logical_shape.len() - 1].iter().product(),
            *logical_shape.last().unwrap(),
        )
    };
    let padded_cols = padded_shape.last().copied().unwrap_or(cols);
    let mut out = vec![0.0f32; rows * cols];

    match format {
        QuantFormat::Bf16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = bf16::from_le_bytes([data[i * 2], data[i * 2 + 1]]).to_f32();
            }
        }
        QuantFormat::Fp16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f16::from_le_bytes([data[i * 2], data[i * 2 + 1]]).to_f32();
            }
        }
        QuantFormat::Fp32 => {
            for (bytes, dst) in data.as_chunks::<4>().0.iter().zip(&mut out) {
                *dst = f32::from_le_bytes(*bytes);
            }
        }
        QuantFormat::Fp8E4m3 => {
            let s = tensor_scale.unwrap_or(1.0);
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = e4m3_to_f32(data[i]) * s;
            }
        }
        QuantFormat::Fp8E5m2 => {
            let s = tensor_scale.unwrap_or(1.0);
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = e5m2_to_f32(data[i]) * s;
            }
        }
        QuantFormat::Mxfp4E2m1 => {
            let blocks_per_row = padded_cols / 32;
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let s = ue8m0_to_f32(scales[r * blocks_per_row + b]);
                    let base = r * (padded_cols / 2) + b * 16;
                    for pair in 0..16 {
                        let byte = data[base + pair];
                        let c0 = b * 32 + pair * 2;
                        let c1 = c0 + 1;
                        if c0 < cols {
                            out[r * cols + c0] = e2m1_to_f32(byte & 0x0F) * s;
                        }
                        if c1 < cols {
                            out[r * cols + c1] = e2m1_to_f32(byte >> 4) * s;
                        }
                    }
                }
            }
        }
        QuantFormat::Nvfp4E2m1 => {
            let t_scale = tensor_scale.unwrap_or(1.0);
            let blocks_per_row = padded_cols / 16;
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let s = e4m3_to_f32(scales[r * blocks_per_row + b]) * t_scale;
                    let base = r * (padded_cols / 2) + b * 8;
                    for pair in 0..8 {
                        let byte = data[base + pair];
                        let c0 = b * 16 + pair * 2;
                        let c1 = c0 + 1;
                        if c0 < cols {
                            out[r * cols + c0] = e2m1_to_f32(byte & 0x0F) * s;
                        }
                        if c1 < cols {
                            out[r * cols + c1] = e2m1_to_f32(byte >> 4) * s;
                        }
                    }
                }
            }
        }
        QuantFormat::FractionalQ4 => {
            let blocks_per_row = padded_cols / 256;
            let separate = !offsets.is_empty();
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let idx = r * blocks_per_row + b;
                    let (s, o) = if separate {
                        let sb = idx * 2;
                        (
                            f16::from_le_bytes([scales[sb], scales[sb + 1]]).to_f32(),
                            f16::from_le_bytes([offsets[sb], offsets[sb + 1]]).to_f32(),
                        )
                    } else {
                        let sb = idx * 4;
                        (
                            f16::from_le_bytes([scales[sb], scales[sb + 1]]).to_f32(),
                            f16::from_le_bytes([scales[sb + 2], scales[sb + 3]]).to_f32(),
                        )
                    };
                    let base = r * (padded_cols / 2) + b * 128;
                    for pair in 0..128 {
                        let byte = data[base + pair];
                        let c0 = b * 256 + pair * 2;
                        let c1 = c0 + 1;
                        if c0 < cols {
                            out[r * cols + c0] = ((byte & 0x0F) as f32 + o) * s;
                        }
                        if c1 < cols {
                            out[r * cols + c1] = ((byte >> 4) as f32 + o) * s;
                        }
                    }
                }
            }
        }
        QuantFormat::Mxfp6E3m2 | QuantFormat::Mxfp6E2m3 => {
            let is_e3m2 = format == QuantFormat::Mxfp6E3m2;
            let blocks_per_row = padded_cols / 32;
            let mut codes = [0u8; 32];
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let s = ue8m0_to_f32(scales[r * blocks_per_row + b]);
                    let base = (r * blocks_per_row + b) * 24;
                    let in_arr: &[u8; 24] = data[base..base + 24].try_into().unwrap();
                    unpack_fp6_block32(in_arr, &mut codes);
                    for (i, &code) in codes.iter().enumerate() {
                        let c = b * 32 + i;
                        if c < cols {
                            let v = if is_e3m2 {
                                e3m2_to_f32(code)
                            } else {
                                e2m3_to_f32(code)
                            };
                            out[r * cols + c] = v * s;
                        }
                    }
                }
            }
        }
        QuantFormat::Mxfp8E4m3 | QuantFormat::Mxfp8E5m2 => {
            let is_e4m3 = format == QuantFormat::Mxfp8E4m3;
            let blocks_per_row = padded_cols / 32;
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let s = ue8m0_to_f32(scales[r * blocks_per_row + b]);
                    let base = r * padded_cols + b * 32;
                    for i in 0..32 {
                        let c = b * 32 + i;
                        if c < cols {
                            let v = if is_e4m3 {
                                e4m3_to_f32(data[base + i])
                            } else {
                                e5m2_to_f32(data[base + i])
                            };
                            out[r * cols + c] = v * s;
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rmse(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let sum: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x - y) as f64;
                d * d
            })
            .sum();
        (sum / a.len() as f64).sqrt() as f32
    }

    #[test]
    fn ue8m0_codec_edge_cases() {
        assert!(ue8m0_to_f32(0xFF).is_nan());
        assert_eq!(ue8m0_to_f32(0), 2.0f32.powi(-127));
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(f32_to_ue8m0_ceil(1.0), 127);
        assert_eq!(f32_to_ue8m0_ceil(1.01), 128);
        assert_eq!(f32_to_ue8m0_ceil(0.0), 0);
    }

    #[test]
    fn e2m1_round_trip_all_values() {
        for nibble in 0..16u8 {
            let v = e2m1_to_f32(nibble);
            let back = f32_to_e2m1_rne(v);
            assert_eq!(e2m1_to_f32(back), v, "nibble {nibble}");
        }
    }

    #[test]
    fn e4m3_and_e5m2_round_trip() {
        for b in 0..=254u8 {
            if b == 0x7F {
                continue;
            }
            let v4 = e4m3_to_f32(b);
            if v4.is_finite() {
                assert_eq!(e4m3_to_f32(f32_to_e4m3_rne(v4)), v4, "e4m3 byte {b:#x}");
            }
            let v5 = e5m2_to_f32(b);
            if v5.is_finite() {
                assert_eq!(e5m2_to_f32(f32_to_e5m2_rne(v5)), v5, "e5m2 byte {b:#x}");
            }
        }
    }

    #[test]
    fn fp6_pack_unpack_round_trip() {
        let mut codes = [0u8; 32];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = ((i * 7 + 3) & 0x3F) as u8;
        }
        let mut packed = [0u8; 24];
        pack_fp6_block32(&codes, &mut packed);
        let mut unpacked = [0u8; 32];
        unpack_fp6_block32(&packed, &mut unpacked);
        assert_eq!(codes, unpacked);
    }

    /// A scale that covers the largest value wastes resolution on the rest of the block.
    #[test]
    fn four_bit_scales_minimize_block_error() {
        // 3.1 needs scale 1.0 to stay in range, but clipping it to 3.0 at 0.5 is far cheaper.
        let mut block = [0.26f32; 32];
        block[5] = -3.1;
        let packed = quantize_tensor(&block, &[1, 32], QuantFormat::Mxfp4E2m1).unwrap();
        assert_eq!(ue8m0_to_f32(packed.scales[0]), 0.5);

        // Bell-shaped values, as in trained weights.
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let values: Vec<f32> = (0..64 * 256)
            .map(|_| {
                (0..6)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                    })
                    .sum()
            })
            .collect();
        for (format, block, limit) in [
            (QuantFormat::Mxfp4E2m1, 32, 0.95),
            (QuantFormat::Nvfp4E2m1, 16, 0.92),
        ] {
            let q = quantize_tensor(&values, &[64, 256], format).unwrap();
            let out = dequantize_tensor(
                &q.data,
                &q.scales,
                q.tensor_scale,
                &q.logical_shape,
                &q.padded_shape,
                format,
            )
            .unwrap();
            let covering: Vec<f32> = values
                .chunks(block)
                .flat_map(|b| {
                    let need = b.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 6.0;
                    let scale = if format == QuantFormat::Mxfp4E2m1 {
                        need.log2().ceil().exp2()
                    } else {
                        need
                    };
                    b.iter()
                        .map(move |v| e2m1_to_f32(f32_to_e2m1_rne(v / scale)) * scale)
                })
                .collect();
            let ratio = (rmse(&values, &out) / rmse(&values, &covering)).powi(2);
            assert!(ratio < limit, "{format:?}: squared error ratio {ratio}");
        }
    }

    #[test]
    fn block_quant_formats_accuracy_and_nvfp4_beats_mxfp4() {
        let rows = 8;
        let cols = 64;
        let mut src = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let x = ((i as f32) * 0.1731).sin() * 1.3 + ((i as f32) * 0.041).cos() * 0.4;
            src.push(x);
        }

        let mx4 = quantize_tensor(&src, &[rows, cols], QuantFormat::Mxfp4E2m1).unwrap();
        let mx4_dq = dequantize_tensor(
            &mx4.data,
            &mx4.scales,
            mx4.tensor_scale,
            &mx4.logical_shape,
            &mx4.padded_shape,
            mx4.format,
        )
        .unwrap();
        let err_mx4 = rmse(&src, &mx4_dq);

        let nv4 = quantize_tensor(&src, &[rows, cols], QuantFormat::Nvfp4E2m1).unwrap();
        let nv4_dq = dequantize_tensor(
            &nv4.data,
            &nv4.scales,
            nv4.tensor_scale,
            &nv4.logical_shape,
            &nv4.padded_shape,
            nv4.format,
        )
        .unwrap();
        let err_nv4 = rmse(&src, &nv4_dq);

        assert!(err_mx4 < 0.18, "MXFP4 RMSE too high: {err_mx4}");
        assert!(
            err_nv4 < err_mx4,
            "expected NVFP4 ({err_nv4}) < MXFP4 ({err_mx4})"
        );

        for fmt in [
            QuantFormat::Mxfp6E3m2,
            QuantFormat::Mxfp6E2m3,
            QuantFormat::Mxfp8E4m3,
            QuantFormat::Mxfp8E5m2,
            QuantFormat::Fp8E4m3,
            QuantFormat::Fp8E5m2,
            QuantFormat::Bf16,
            QuantFormat::Fp16,
            QuantFormat::Fp32,
        ] {
            let q = quantize_tensor(&src, &[rows, cols], fmt).unwrap();
            let dq = dequantize_tensor(
                &q.data,
                &q.scales,
                q.tensor_scale,
                &q.logical_shape,
                &q.padded_shape,
                fmt,
            )
            .unwrap();
            let err = rmse(&src, &dq);
            assert!(err < 0.08, "format {fmt:?} RMSE too high: {err}");
        }
    }

    #[test]
    fn fractional_q4_roundtrip_interleaved_and_separate() {
        let (rows, cols) = (4, 512);
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.137).sin() * 1.4 - 0.35 + ((i as f32) * 0.019).cos() * 0.5)
            .collect();
        let q = quantize_tensor(&src, &[rows, cols], QuantFormat::FractionalQ4).unwrap();
        assert_eq!(q.data.len(), rows * cols / 2);
        assert_eq!(q.scales.len(), (rows * cols / 256) * 4);
        assert!(q.tensor_scale.is_none());

        let dq_interleaved = dequantize_tensor(
            &q.data,
            &q.scales,
            None,
            &q.logical_shape,
            &q.padded_shape,
            QuantFormat::FractionalQ4,
        )
        .unwrap();
        let err = rmse(&src, &dq_interleaved);
        assert!(err < 0.09, "FractionalQ4 RMSE too high: {err}");

        // Split interleaved [scale_f16, offset_f16] into separate planes (like safetensors).
        let mut s_only = Vec::new();
        let mut o_only = Vec::new();
        for chunk in q.scales.as_chunks::<4>().0 {
            s_only.extend_from_slice(&chunk[0..2]);
            o_only.extend_from_slice(&chunk[2..4]);
        }
        let dq_separate = dequantize_tensor_planes(
            &q.data,
            &s_only,
            &o_only,
            None,
            &q.logical_shape,
            &q.padded_shape,
            QuantFormat::FractionalQ4,
        )
        .unwrap();
        assert_eq!(dq_interleaved, dq_separate);
    }
}
