//! Zero-copy Safetensors checkpoint loader for DFlash-2 (BF16, NVFP4, and INT4 `fractional_q4`).

use super::config::DFlash2Config;
use crate::RuntimeError;
use crate::blocks::linear::Linear;
use cria_ocp::{TensorEntry, TensorView, dequantize_tensor_planes};
use cria_recipes::{PackLayout, QuantFormat, TierHint};
use cubecl::prelude::Client;
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
struct RawTensor {
    shard: usize,
    offset: usize,
    len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

/// Zero-copy memory-mapped codebook (`[vocab, rank]`, BF16/F16/F32) kept on host CPU to save VRAM.
#[derive(Clone)]
pub struct CodebookTable {
    mmap: Arc<Mmap>,
    offset: usize,
    vocab: usize,
    rank: usize,
    dtype: Dtype,
}

impl CodebookTable {
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Decode row `token` into `dst` (length `self.rank`).
    pub fn row_into(&self, token: u32, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.rank);
        let idx = token as usize;
        if idx >= self.vocab {
            dst.fill(0.0);
            return;
        }
        let width = dtype_width(self.dtype);
        let start = self.offset + idx * self.rank * width;
        let raw = &self.mmap[start..start + self.rank * width];
        decode_floats_into(self.dtype, raw, dst);
    }
}

/// Memory-mapped DFlash-2 safetensors checkpoint supporting BF16, NVFP4, and INT4 (`fractional_q4`).
pub struct DFlash2Checkpoint {
    config: DFlash2Config,
    mmaps: Vec<Arc<Mmap>>,
    tensors: HashMap<String, RawTensor>,
}

impl DFlash2Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, RuntimeError> {
        let config = DFlash2Config::from_dir(dir)?;
        let paths = collect_safetensors(dir)?;
        let mut mmaps = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        for (shard, path) in paths.iter().enumerate() {
            let file = File::open(path)
                .map_err(|e| RuntimeError::Model(format!("{}: {e}", path.display())))?;
            // SAFETY: Read-only memory map of an immutable checkpoint file.
            let mmap = unsafe { Mmap::map(&file) }
                .map_err(|e| RuntimeError::Model(format!("{}: {e}", path.display())))?;
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| RuntimeError::Model(format!("{}: {e}", path.display())))?;
            let base = mmap.as_ptr() as usize;
            for (name, view) in st.tensors() {
                let data = view.data();
                let offset = data.as_ptr() as usize - base;
                tensors.insert(
                    name,
                    RawTensor {
                        shard,
                        offset,
                        len: data.len(),
                        dtype: view.dtype(),
                        shape: view.shape().to_vec(),
                    },
                );
            }
            mmaps.push(Arc::new(mmap));
        }
        Ok(Self {
            config,
            mmaps,
            tensors,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    fn raw(&self, name: &str) -> Result<&RawTensor, RuntimeError> {
        self.tensors
            .get(name)
            .ok_or_else(|| RuntimeError::Model(format!("missing DFlash tensor '{name}'")))
    }

    fn bytes(&self, t: &RawTensor) -> &[u8] {
        &self.mmaps[t.shard][t.offset..t.offset + t.len]
    }

    /// Total GPU-resident weight bytes (all tensors except the host-resident selector codebooks).
    pub fn gpu_weight_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter(|(name, _)| {
                !name.starts_with("candidate_selector.predecessor_codebook")
                    && !name.starts_with("candidate_selector.successor_codebook")
            })
            .map(|(_, t)| t.len as u64)
            .sum()
    }

    /// Decode any plain floating-point tensor (`BF16`, `F16`, `F32`) to `Vec<f32>`.
    pub fn dequantize_plain(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), RuntimeError> {
        let t = self.raw(name)?;
        let n: usize = t.shape.iter().product();
        let mut out = vec![0.0f32; n];
        decode_floats_into(t.dtype, self.bytes(t), &mut out);
        Ok((out, t.shape.clone()))
    }

    /// Open a selector codebook (`[vocab, rank]`) as a zero-copy host table.
    pub fn codebook(&self, base: &str) -> Result<CodebookTable, RuntimeError> {
        // Support both `candidate_selector.predecessor_codebook` (published) and `.weight` (nn.Embedding).
        let t = self
            .tensors
            .get(base)
            .or_else(|| self.tensors.get(&format!("{base}.weight")))
            .ok_or_else(|| RuntimeError::Model(format!("missing codebook tensor '{base}'")))?;
        if t.shape.len() != 2 {
            return Err(RuntimeError::Model(format!(
                "codebook '{base}' expected 2D shape, got {:?}",
                t.shape
            )));
        }
        Ok(CodebookTable {
            mmap: Arc::clone(&self.mmaps[t.shard]),
            offset: t.offset,
            vocab: t.shape[0],
            rank: t.shape[1],
            dtype: t.dtype,
        })
    }

    /// Decode a linear weight matrix (`prefix` without `.weight` / `.weight_packed`) to `f32`
    /// row-major `[rows, cols]`. Supports BF16/F16/F32, NVFP4, and INT4 `fractional_q4`.
    pub fn dequantize_matrix(
        &self,
        prefix: &str,
    ) -> Result<(Vec<f32>, usize, usize), RuntimeError> {
        let packed_name = format!("{prefix}.weight_packed");
        if let Some(packed) = self.tensors.get(&packed_name) {
            let scale = self.raw(&format!("{prefix}.weight_scale"))?;
            let offset = self.raw(&format!("{prefix}.weight_offset"))?;
            let [rows, half_cols] = packed.shape[..] else {
                return Err(RuntimeError::Model(format!(
                    "expected 2D shape for {packed_name}, got {:?}",
                    packed.shape
                )));
            };
            let cols = half_cols * 2;
            let vals = dequantize_tensor_planes(
                self.bytes(packed),
                self.bytes(scale),
                self.bytes(offset),
                None,
                &[rows, cols],
                &[rows, cols],
                QuantFormat::FractionalQ4,
            )?;
            return Ok((vals, rows, cols));
        }

        let weight_name = format!("{prefix}.weight");
        let w = self.raw(&weight_name)?;
        let scale_name = format!("{prefix}.weight_scale");
        if let Some(scale) = self.tensors.get(&scale_name) {
            let factor_t = self.raw(&format!("{prefix}.weight_scale_2"))?;
            let mut factor_buf = [0.0f32; 1];
            decode_floats_into(factor_t.dtype, self.bytes(factor_t), &mut factor_buf);
            let [rows, half_cols] = w.shape[..] else {
                return Err(RuntimeError::Model(format!(
                    "expected 2D shape for {weight_name}, got {:?}",
                    w.shape
                )));
            };
            let cols = half_cols * 2;
            let vals = dequantize_tensor_planes(
                self.bytes(w),
                self.bytes(scale),
                &[],
                Some(factor_buf[0]),
                &[rows, cols],
                &[rows, cols],
                QuantFormat::Nvfp4E2m1,
            )?;
            return Ok((vals, rows, cols));
        }

        let [rows, cols] = w.shape[..] else {
            return Err(RuntimeError::Model(format!(
                "expected 2D shape for {weight_name}, got {:?}",
                w.shape
            )));
        };
        let mut out = vec![0.0f32; rows * cols];
        decode_floats_into(w.dtype, self.bytes(w), &mut out);
        Ok((out, rows, cols))
    }

    /// Upload one or more linear matrices sharing the same input width onto `client`, reusing
    /// `BlockEngine`'s BF16 / NVFP4 / INT4 `Linear` kernels.
    pub(crate) fn load_linear(
        &self,
        client: &Client,
        prefixes: &[&str],
    ) -> Result<Linear, RuntimeError> {
        let mut owned_bf16: Vec<Option<Vec<u8>>> = Vec::with_capacity(prefixes.len());
        let mut entries: Vec<TensorEntry> = Vec::with_capacity(prefixes.len());
        let mut raw_parts: Vec<(&[u8], &[u8], &[u8])> = Vec::with_capacity(prefixes.len());

        for &prefix in prefixes {
            let packed_name = format!("{prefix}.weight_packed");
            if let Some(packed) = self.tensors.get(&packed_name) {
                let scale = self.raw(&format!("{prefix}.weight_scale"))?;
                let offset = self.raw(&format!("{prefix}.weight_offset"))?;
                let [rows, half_cols] = packed.shape[..] else {
                    return Err(RuntimeError::Model(format!(
                        "expected 2D shape for {packed_name}"
                    )));
                };
                let cols = half_cols * 2;
                entries.push(make_entry(
                    prefix,
                    QuantFormat::FractionalQ4,
                    rows,
                    cols,
                    packed.len,
                    scale.len,
                    offset.len,
                    None,
                ));
                owned_bf16.push(None);
                raw_parts.push((self.bytes(packed), self.bytes(scale), self.bytes(offset)));
                continue;
            }

            let weight_name = format!("{prefix}.weight");
            let w = self.raw(&weight_name)?;
            let scale_name = format!("{prefix}.weight_scale");
            if let Some(scale) = self.tensors.get(&scale_name) {
                let factor_t = self.raw(&format!("{prefix}.weight_scale_2"))?;
                let mut factor_buf = [0.0f32; 1];
                decode_floats_into(factor_t.dtype, self.bytes(factor_t), &mut factor_buf);
                let [rows, half_cols] = w.shape[..] else {
                    return Err(RuntimeError::Model(format!(
                        "expected 2D shape for {weight_name}"
                    )));
                };
                let cols = half_cols * 2;
                entries.push(make_entry(
                    prefix,
                    QuantFormat::Nvfp4E2m1,
                    rows,
                    cols,
                    w.len,
                    scale.len,
                    0,
                    Some(factor_buf[0]),
                ));
                owned_bf16.push(None);
                raw_parts.push((self.bytes(w), self.bytes(scale), &[]));
                continue;
            }

            let [rows, cols] = w.shape[..] else {
                return Err(RuntimeError::Model(format!(
                    "expected 2D shape for {weight_name}"
                )));
            };
            if w.dtype == Dtype::BF16 {
                entries.push(make_entry(
                    prefix,
                    QuantFormat::Bf16,
                    rows,
                    cols,
                    w.len,
                    0,
                    0,
                    None,
                ));
                owned_bf16.push(None);
                raw_parts.push((self.bytes(w), &[], &[]));
            } else {
                // Convert F16/F32 tiny test weights to BF16 for the wide BF16 GEMM kernel.
                let mut f32s = vec![0.0f32; rows * cols];
                decode_floats_into(w.dtype, self.bytes(w), &mut f32s);
                let mut bytes = Vec::with_capacity(rows * cols * 2);
                for v in f32s {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                entries.push(make_entry(
                    prefix,
                    QuantFormat::Bf16,
                    rows,
                    cols,
                    bytes.len(),
                    0,
                    0,
                    None,
                ));
                owned_bf16.push(Some(bytes));
                raw_parts.push((&[], &[], &[]));
            }
        }

        let views: Vec<TensorView<'_>> = entries
            .iter()
            .zip(owned_bf16.iter())
            .zip(raw_parts.iter())
            .map(|((entry, owned), &(data, scales, offsets))| TensorView {
                entry,
                data: owned.as_deref().unwrap_or(data),
                scales,
                offsets,
            })
            .collect();
        Linear::from_views(client, &views)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_entry(
    name: &str,
    format: QuantFormat,
    rows: usize,
    cols: usize,
    data_len: usize,
    scale_len: usize,
    offset_len: usize,
    tensor_scale: Option<f32>,
) -> TensorEntry {
    TensorEntry {
        name: name.to_string(),
        format,
        logical_shape: vec![rows, cols],
        padded_shape: vec![rows, cols],
        block_size: format.block_size(),
        scale_dtype: format.scale_dtype(),
        tensor_scale,
        shard: 0,
        data_offset: 0,
        data_len: data_len as u64,
        scale_shard: None,
        scale_offset: 0,
        scale_len: scale_len as u64,
        offset_shard: None,
        offset_offset: 0,
        offset_len: offset_len as u64,
        layout: PackLayout::RowMajor,
        tier_hint: TierHint::Vram,
        expert_slice_id: None,
    }
}

fn collect_safetensors(dir: &Path) -> Result<Vec<PathBuf>, RuntimeError> {
    let idx = dir.join("model.safetensors.index.json");
    if idx.exists() {
        let text = std::fs::read_to_string(&idx)
            .map_err(|e| RuntimeError::Model(format!("{}: {e}", idx.display())))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| RuntimeError::Model(format!("{}: {e}", idx.display())))?;
        let map = val["weight_map"]
            .as_object()
            .ok_or_else(|| RuntimeError::Model("invalid weight_map in index".into()))?;
        let mut files: Vec<String> = map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        files.sort();
        files.dedup();
        return Ok(files.into_iter().map(|f| dir.join(f)).collect());
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)
        .map_err(|e| RuntimeError::Model(format!("{}: {e}", dir.display())))?
    {
        let path = entry
            .map_err(|e| RuntimeError::Model(format!("{}: {e}", dir.display())))?
            .path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            found.push(path);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(RuntimeError::Model(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    Ok(found)
}

fn dtype_width(dtype: Dtype) -> usize {
    match dtype {
        Dtype::BF16 | Dtype::F16 => 2,
        Dtype::F32 => 4,
        _ => 1,
    }
}

fn decode_floats_into(dtype: Dtype, raw: &[u8], dst: &mut [f32]) {
    match dtype {
        Dtype::BF16 => {
            for (&chunk, out) in raw.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = bf16::from_le_bytes(chunk).to_f32();
            }
        }
        Dtype::F16 => {
            for (&chunk, out) in raw.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = f16::from_le_bytes(chunk).to_f32();
            }
        }
        Dtype::F32 => {
            for (&chunk, out) in raw.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *out = f32::from_le_bytes(chunk);
            }
        }
        other => panic!("unsupported float dtype {other:?} in DFlash-2 checkpoint"),
    }
}
