//! Small checkpoints with synthetic weights, written in the layout of published ones.

#![allow(dead_code)]

use half::{bf16, f16};
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use serde_json::Value;
use std::path::Path;

pub struct Checkpoint {
    random: u64,
    tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
}

impl Checkpoint {
    pub fn new(seed: u64) -> Self {
        Self {
            random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            tensors: Vec::new(),
        }
    }

    /// A whole number below `n`.
    pub fn pick(&mut self, n: u64) -> u64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 24) % n
    }

    /// A number in `[-1, 1]`.
    fn noise(&mut self) -> f32 {
        self.pick(1 << 20) as f32 / (1 << 19) as f32 - 1.0
    }

    pub fn add(&mut self, name: impl Into<String>, dtype: Dtype, shape: &[usize], bytes: Vec<u8>) {
        self.tensors
            .push((name.into(), dtype, shape.to_vec(), bytes));
    }

    /// BF16 values around `center`.
    pub fn bf16(&mut self, name: impl Into<String>, shape: &[usize], center: f32, spread: f32) {
        let n: usize = shape.iter().product();
        let bytes = (0..n)
            .flat_map(|_| bf16::from_f32(center + spread * self.noise()).to_le_bytes())
            .collect();
        self.add(name, Dtype::BF16, shape, bytes);
    }

    /// F32 values around `center`.
    pub fn f32(&mut self, name: impl Into<String>, shape: &[usize], center: f32, spread: f32) {
        let n: usize = shape.iter().product();
        let bytes = (0..n)
            .flat_map(|_| (center + spread * self.noise()).to_le_bytes())
            .collect();
        self.add(name, Dtype::F32, shape, bytes);
    }

    /// NVFP4 codes with their block scales, between 0.5 and 2, and the factor of the tensor.
    pub fn nvfp4(&mut self, name: &str, [rows, columns]: [usize; 2], factor: f32, one: &[usize]) {
        let codes = (0..rows * columns / 2)
            .map(|_| self.pick(256) as u8)
            .collect();
        self.add(
            format!("{name}.weight"),
            Dtype::U8,
            &[rows, columns / 2],
            codes,
        );
        let scales = (0..rows * columns / 16)
            .map(|_| 0x30 + self.pick(17) as u8)
            .collect();
        self.add(
            format!("{name}.weight_scale"),
            Dtype::F8_E4M3,
            &[rows, columns / 16],
            scales,
        );
        let factor = factor.to_le_bytes().to_vec();
        self.add(format!("{name}.weight_scale_2"), Dtype::F32, one, factor);
    }

    /// Affine unsigned 4-bit codes (`fractional_q4`, gs=256) with FP16 scales and offsets.
    pub fn fractional_q4(&mut self, name: &str, [rows, columns]: [usize; 2], scale_spread: f32) {
        assert!(columns.is_multiple_of(256));
        let codes = (0..rows * columns / 2)
            .map(|_| self.pick(256) as u8)
            .collect();
        self.add(
            format!("{name}.weight_packed"),
            Dtype::U8,
            &[rows, columns / 2],
            codes,
        );
        let groups = rows * (columns / 256);
        let scales = (0..groups)
            .flat_map(|_| {
                let s = scale_spread * (0.5 + 0.5 * (self.noise() + 1.0));
                f16::from_f32(s).to_le_bytes()
            })
            .collect();
        self.add(
            format!("{name}.weight_scale"),
            Dtype::F16,
            &[rows, columns / 256],
            scales,
        );
        let offsets = (0..groups)
            .flat_map(|_| {
                let o = -7.5 + 1.5 * self.noise();
                f16::from_f32(o).to_le_bytes()
            })
            .collect();
        self.add(
            format!("{name}.weight_offset"),
            Dtype::F16,
            &[rows, columns / 256],
            offsets,
        );
    }

    /// MXFP4 codes with the exponents of their scales, between 1/32 and 1/8.
    pub fn mxfp4(&mut self, name: &str, [rows, columns]: [usize; 2]) {
        let codes = (0..rows * columns / 2)
            .map(|_| self.pick(256) as u8)
            .collect();
        let shape = [rows, columns / 2];
        self.add(format!("{name}.weight"), Dtype::U8, &shape, codes);
        let scales = (0..rows * columns / 32)
            .map(|_| 122 + self.pick(3) as u8)
            .collect();
        let shape = [rows, columns / 32];
        self.add(format!("{name}.weight_scale"), Dtype::U8, &shape, scales);
    }

    /// E4M3 codes, and the exponent of a scale for every 32 columns of `lines` rows. Values go up to 0.1 or
    /// 0.4.
    pub fn fp8(
        &mut self,
        name: &str,
        scale: &str,
        dtype: Dtype,
        [rows, columns]: [usize; 2],
        lines: usize,
    ) {
        // All codes but NaN and the smallest ones. They are rare in real weights, and Vulkan reads them as zero.
        let code = |c: &mut Self| {
            let size = c.pick(120) as u8;
            let sign = (c.pick(2) as u8) << 7;
            sign | if size == 0 { 0 } else { size + 7 }
        };
        let codes = (0..rows * columns).map(|_| code(self)).collect();
        let shape = [rows, columns];
        self.add(format!("{name}.weight"), Dtype::F8_E4M3, &shape, codes);
        let shape = [rows.div_ceil(lines), columns / 32];
        let scales = (0..shape[0] * shape[1]).map(|_| 115 + self.pick(3) as u8);
        let scales = scales.collect();
        self.add(format!("{name}.{scale}"), dtype, &shape, scales);
    }

    /// BF16 values of a model that was trained to run in MXFP8, and the scales for rounding them.
    pub fn mxfp8(&mut self, name: &str, [rows, columns]: [usize; 2], spread: f32) {
        self.bf16(format!("{name}.weight"), &[rows, columns], 0.0, spread);
        let (_, _, _, bytes) = self.tensors.last().unwrap();
        let values = bytes.as_chunks::<2>().0.iter();
        let values: Vec<f32> = values.map(|&b| bf16::from_le_bytes(b).to_f32()).collect();
        let scale = |block: &[f32]| {
            let high = block.iter().fold(0.0f32, |high, v| high.max(v.abs()));
            (high / 448.0).log2().ceil().exp2().to_le_bytes()
        };
        let scales = values.chunks(32).flat_map(scale).collect();
        let shape = [rows, columns / 32];
        self.add(format!("{name}.qscale_weight"), Dtype::F32, &shape, scales);
    }

    /// Change every plain value by up to `by` of itself. BF16 is too coarse for that and becomes F32.
    pub fn nudge(&mut self, seed: u64, by: f32) {
        let mut noise = Self::new(seed);
        for (_, dtype, _, bytes) in &mut self.tensors {
            let values: Vec<f32> = match *dtype {
                Dtype::F32 => {
                    let words = bytes.as_chunks::<4>().0.iter();
                    words.map(|&b| f32::from_le_bytes(b)).collect()
                }
                Dtype::BF16 => {
                    let words = bytes.as_chunks::<2>().0.iter();
                    words.map(|&b| bf16::from_le_bytes(b).to_f32()).collect()
                }
                _ => continue,
            };
            let nudged = values.iter().map(|v| v * (1.0 + by * noise.noise()));
            (*dtype, *bytes) = (Dtype::F32, nudged.flat_map(f32::to_le_bytes).collect());
        }
    }

    /// Write `config.json` and `model.safetensors` into `dir`.
    pub fn write(&self, dir: &Path, config: &Value) {
        self.write_as("config.json", dir, config);
    }

    /// Write the configuration under another name.
    pub fn write_as(&self, name: &str, dir: &Path, config: &Value) {
        let text = serde_json::to_string_pretty(config).unwrap();
        std::fs::write(dir.join(name), text).unwrap();
        let views = self.tensors.iter().map(|(name, dtype, shape, bytes)| {
            let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
            (name.as_str(), view)
        });
        serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    }
}
