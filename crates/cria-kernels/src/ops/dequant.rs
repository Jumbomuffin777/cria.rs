//! Branchless in-register OCP Microscaling (`UE8M0`, `E2M1`, `E4M3`, `BF16`) decoders.
//!
//! All helpers operate strictly on `u32` words and `f32` scalars so they compile identically
//! on Vulkan SPIR-V, CUDA LLVM->NVPTX, HIP, Metal, and WebGPU without requiring native 8/4-bit types.

use cubecl::prelude::*;

/// Decode an OCP `UE8M0` unsigned power-of-two scale byte in the low 8 bits of `bits`.
#[cube]
pub fn ue8m0_to_f32_cube(bits: u32) -> f32 {
    let e = bits & 0xFFu32;
    let f_bits = select(e == 0u32, 0x0040_0000u32, e << 23u32);
    f32::reinterpret(f_bits)
}

/// Extract a `UE8M0` scale byte from a packed `u32` word array at `block_idx`.
#[cube]
pub fn load_ue8m0_scale(scales: &[u32], block_idx: usize) -> f32 {
    let word = scales[block_idx >> 2usize];
    let shift = ((block_idx & 3usize) as u32) << 3u32;
    ue8m0_to_f32_cube(word >> shift)
}

/// Branchless FP4 `E2M1` nibble -> `f32` bit-assembly (low 4 bits of `nibble`).
/// Matches `cubecl_core::post_processing::fp4::e2m1_bits_to_float` bit-for-bit.
#[cube]
pub fn e2m1_nibble_to_f32_cube(nibble: u32) -> f32 {
    let n = nibble & 0x0Fu32;
    let sign = (n & 0x08u32) << 28u32;
    let mag = n & 0x07u32;
    let mag_bits = select(
        mag <= 1u32,
        mag * 0x3F00_0000u32,
        (mag << 22u32) + 0x3F00_0000u32,
    );
    f32::reinterpret(sign | mag_bits)
}

/// Branchless FP8 `E4M3FN` byte -> `f32` bit-assembly (low 8 bits of `byte`).
/// Bias 7, max finite 448.0; handles exact subnormals `m * 2^-9`.
#[cube]
pub fn e4m3_byte_to_f32_cube(byte: u32) -> f32 {
    let b = byte & 0xFFu32;
    let sign = (b & 0x80u32) << 24u32;
    let exp = (b >> 3u32) & 0x0Fu32;
    let mant = b & 0x07u32;
    let normal = sign | ((exp + 120u32) << 23u32) | (mant << 20u32);
    let subnormal_mag = f32::cast_from(mant) * 0.001953125f32; // 1.0 / 512.0
    let subnormal = sign | u32::reinterpret(subnormal_mag);
    let val_bits = select(exp == 0u32, subnormal, normal);
    f32::reinterpret(val_bits)
}

/// Decode byte `n` of a word of four `E4M3FN` values with four integer operations.
///
/// The code's exponent and mantissa are moved to their place in an `f32`, and the product corrects
/// the exponent bias. It also normalizes codes without an implicit leading bit. A device that
/// flushes subnormals reads those as zero, which is below 1/28,000 of the largest value.
#[cube]
pub fn e4m3_lane_to_f32_cube(word: u32, #[comptime] n: u32) -> f32 {
    let top = if comptime!(n == 3) {
        word
    } else {
        word << (24 - 8 * n)
    };
    let bits = (top & 0x8000_0000u32) | ((top >> 4u32) & 0x07F0_0000u32);
    // 2^120
    f32::reinterpret(bits) * 1.329_228e36f32
}

/// Decode a `BF16` value stored in the low 16 bits of `bits` to `f32`.
#[cube]
pub fn bf16_u16_to_f32_cube(bits: u32) -> f32 {
    f32::reinterpret((bits & 0xFFFFu32) << 16u32)
}

/// Branchless IEEE-754 `FP16` (stored in the low 16 bits of `bits`) -> `f32` bit-assembly.
/// Matches `half::f16::from_bits(h).to_f32()` bit-for-bit for all finite, subnormal, and infinite values.
#[cube]
pub fn f16_u16_to_f32_cube(bits: u32) -> f32 {
    let h = bits & 0xFFFFu32;
    let sign = (h & 0x8000u32) << 16u32;
    let exp = (h >> 10u32) & 0x1Fu32;
    let mant = h & 0x03FFu32;
    let normal = sign | ((exp + 112u32) << 23u32) | (mant << 13u32);
    // 2^-24 = 0x3380_0000 in IEEE-754 f32 (exact)
    let subnormal_mag = f32::cast_from(mant) * 5.960_464_5e-8f32;
    let subnormal = sign | u32::reinterpret(subnormal_mag);
    let special = sign | 0x7F80_0000u32 | (mant << 13u32);
    let val_bits = select(
        exp == 0u32,
        subnormal,
        select(exp == 31u32, special, normal),
    );
    f32::reinterpret(val_bits)
}

/// Sum the four lanes of an `f32` vector.
#[cube]
pub fn sum_vec4(v: Vector<f32, Const<4>>) -> f32 {
    v.extract(0usize) + v.extract(1usize) + v.extract(2usize) + v.extract(3usize)
}

/// Fused dot product of 8 unsigned 4-bit integers (`0..=15`) packed in `w_word` against 8 activations (`x0`, `x1`).
#[cube]
pub fn dot_u4_word(w_word: u32, x0: Vector<f32, Const<4>>, x1: Vector<f32, Const<4>>) -> f32 {
    let mut acc = 0.0f32;
    acc += f32::cast_from(w_word & 0x0Fu32) * x0.extract(0usize);
    acc += f32::cast_from((w_word >> 4u32) & 0x0Fu32) * x0.extract(1usize);
    acc += f32::cast_from((w_word >> 8u32) & 0x0Fu32) * x0.extract(2usize);
    acc += f32::cast_from((w_word >> 12u32) & 0x0Fu32) * x0.extract(3usize);
    acc += f32::cast_from((w_word >> 16u32) & 0x0Fu32) * x1.extract(0usize);
    acc += f32::cast_from((w_word >> 20u32) & 0x0Fu32) * x1.extract(1usize);
    acc += f32::cast_from((w_word >> 24u32) & 0x0Fu32) * x1.extract(2usize);
    acc += f32::cast_from((w_word >> 28u32) & 0x0Fu32) * x1.extract(3usize);
    acc
}

/// Pure-arithmetic `silu(x) = x / (1 + exp(-x))` requiring zero `libdevice` / CUDA Toolkit math calls.
#[cube]
pub fn silu_f32_cube(x: f32) -> f32 {
    x / (1.0f32 + exp_neg_cube(x))
}

/// `exp(-x) = 2^(k + f)` with IEEE-754 exponent construction, accurate to about one unit in the
/// last place for small `x`. Recurrent decay factors compound, so the error must not be one-sided.
#[cube]
pub fn exp_neg_cube(x: f32) -> f32 {
    // Clamp input so exponent never overflows/underflows f32.
    let xc = select(x < -80.0f32, -80.0f32, select(x > 80.0f32, 80.0f32, x));
    let t = -xc * core::f32::consts::LOG2_E;
    // Rounding to the nearest integer keeps |f| <= 1/2, where the series below is exact in f32.
    let k = f32::floor(t + 0.5f32);
    let f = t - k;
    let exp_bits = ((k as i32) + 127i32) << 23i32;
    let p2 = f32::reinterpret(exp_bits as u32);
    // Degree-7 Taylor approximation of 2^f
    let poly = 1.0f32
        + f * (core::f32::consts::LN_2
            + f * (0.2402265f32
                + f * (0.0555041f32
                    + f * (0.009618129f32
                        + f * (0.0013333558f32 + f * (0.0001540353f32 + f * 0.00001525273f32))))));
    p2 * poly
}

/// Fused dot product of 8 `E2M1` nibbles packed in `w_word` against 8 activations (`x0`, `x1`).
#[cube]
pub fn dot_mxfp4_word(w_word: u32, x0: Vector<f32, Const<4>>, x1: Vector<f32, Const<4>>) -> f32 {
    let mut acc = 0.0f32;
    acc += e2m1_nibble_to_f32_cube(w_word) * x0.extract(0usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 4u32) * x0.extract(1usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 8u32) * x0.extract(2usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 12u32) * x0.extract(3usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 16u32) * x1.extract(0usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 20u32) * x1.extract(1usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 24u32) * x1.extract(2usize);
    acc += e2m1_nibble_to_f32_cube(w_word >> 28u32) * x1.extract(3usize);
    acc
}

/// Fused dot product of 4 `E4M3FN` bytes packed in `w_word` against 4 activations (`xv`).
#[cube]
pub fn dot_mxfp8_word(w_word: u32, xv: Vector<f32, Const<4>>) -> f32 {
    let mut acc = 0.0f32;
    acc += e4m3_byte_to_f32_cube(w_word) * xv.extract(0usize);
    acc += e4m3_byte_to_f32_cube(w_word >> 8u32) * xv.extract(1usize);
    acc += e4m3_byte_to_f32_cube(w_word >> 16u32) * xv.extract(2usize);
    acc += e4m3_byte_to_f32_cube(w_word >> 24u32) * xv.extract(3usize);
    acc
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_bit_assembly_matches_half_exhaustively() {
        for h in 0u32..=0xFFFFu32 {
            let sign = (h & 0x8000) << 16;
            let exp = (h >> 10) & 0x1F;
            let mant = h & 0x03FF;
            let normal = sign | ((exp + 112) << 23) | (mant << 13);
            let subnormal_mag = (mant as f32) * 5.960_464_5e-8f32;
            let subnormal = sign | subnormal_mag.to_bits();
            let special = sign | 0x7F80_0000 | (mant << 13);
            let got = f32::from_bits(if exp == 0 {
                subnormal
            } else if exp == 31 {
                special
            } else {
                normal
            });
            let expected = half::f16::from_bits(h as u16).to_f32();
            if expected.is_nan() {
                assert!(got.is_nan(), "expected NaN for 0x{h:04x}, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "mismatch for f16 0x{h:04x}: got {got} (0x{:08x}) vs expected {expected} (0x{:08x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}
