//! Zero-copy `mmap` reader and SHA-256 verifier for packed `.cria` bundles.

use crate::{
    ExpertSliceEntry, Manifest, OcpError, OcpShardHeader, PAGE_ALIGN, SafetensorsSource,
    SourceInfo, TensorEntry, TensorSource, dequantize_tensor_planes, validate_text_tensors,
};
use cria_recipes::{Engine, QuantRecipe, SCHEMA_VERSION, arch};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Zero-copy borrowed view of a tensor's Data, Scale, and optional Offset planes inside an `mmap`'d shard.
pub struct TensorView<'a> {
    pub entry: &'a TensorEntry,
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub offsets: &'a [u8],
}

/// Memory-mapped `.cria` OCP Microscaling bundle.
pub struct OcpBundle {
    pub root: PathBuf,
    pub manifest: Manifest,
    mmaps: Vec<Mmap>,
    tensor_index: HashMap<String, usize>,
    slice_index: HashMap<String, usize>,
}

impl OcpBundle {
    /// Open a bundle, or a published checkpoint whose weights already have formats of a bundle.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, OcpError> {
        let root = dir.as_ref().to_path_buf();
        let packed = root.join("cria.manifest.json");
        if !packed.exists() && arch::config_file(&root).is_some() {
            return Self::open_checkpoint(root);
        }
        let manifest_text = std::fs::read_to_string(packed)?;
        let manifest: Manifest = serde_json::from_str(&manifest_text)?;

        let mut mmaps = Vec::with_capacity(manifest.shards.len());
        for shard in &manifest.shards {
            let file = File::open(root.join(&shard.path))?;
            // SAFETY: Read-only mmap of an immutable packed `.ocp` shard.
            let mmap = unsafe { Mmap::map(&file)? };
            let header = OcpShardHeader::from_bytes(&mmap)?;
            if header.shard_index != shard.index {
                return Err(OcpError::InvalidHeader(format!(
                    "shard {} index mismatch: header has {}, manifest has {}",
                    shard.path, header.shard_index, shard.index
                )));
            }
            mmaps.push(mmap);
        }
        Self::index(root, manifest, mmaps)
    }

    /// Read weights right from the files of a checkpoint.
    fn open_checkpoint(root: PathBuf) -> Result<Self, OcpError> {
        let model = arch::recipe_of(&root)?;
        if model.engine() != Engine::Blocks {
            return Err(OcpError::Safetensors(format!(
                "{} checkpoints must be packed first",
                model.meta.family
            )));
        }
        let source = SafetensorsSource::open_of(&root, &model)?;
        validate_text_tensors(&source, &model)?;
        let quant = QuantRecipe::native();
        let (shards, tensors) = source.as_shards(&quant)?;
        let mut mmaps = Vec::with_capacity(shards.len());
        for path in source.paths() {
            // SAFETY: published checkpoints are not modified while they are in use.
            mmaps.push(unsafe { Mmap::map(&File::open(path)?)? });
        }
        let manifest = Manifest {
            schema_version: SCHEMA_VERSION,
            model_recipe: model,
            quant_recipe: quant,
            source: SourceInfo {
                format: source.format_name().to_string(),
                repo_or_path: source.source_path().to_string(),
            },
            integer_metadata: source.integer_metadata(),
            shards,
            tensors,
            expert_slices: Vec::new(),
        };
        Self::index(root, manifest, mmaps)
    }

    fn index(root: PathBuf, manifest: Manifest, mmaps: Vec<Mmap>) -> Result<Self, OcpError> {
        let mut tensor_index = HashMap::with_capacity(manifest.tensors.len());
        for (i, t) in manifest.tensors.iter().enumerate() {
            if tensor_index.insert(t.name.clone(), i).is_some() {
                return Err(OcpError::InvalidHeader(format!(
                    "duplicate tensor {}",
                    t.name
                )));
            }
        }

        let mut slice_index = HashMap::with_capacity(manifest.expert_slices.len());
        for (i, s) in manifest.expert_slices.iter().enumerate() {
            slice_index.insert(s.id.clone(), i);
        }

        Ok(Self {
            root,
            manifest,
            mmaps,
            tensor_index,
            slice_index,
        })
    }

    pub fn tensor_view(&self, name: &str) -> Result<TensorView<'_>, OcpError> {
        let idx = *self
            .tensor_index
            .get(name)
            .ok_or_else(|| OcpError::TensorNotFound(name.to_string()))?;
        let entry = &self.manifest.tensors[idx];
        let invalid = || OcpError::InvalidShape(format!("tensor {name} out of shard bounds"));
        let plane = |shard: u32, start: u64, len: u64| {
            let mmap = self.mmaps.get(shard as usize)?;
            let end = usize::try_from(start.checked_add(len)?).ok()?;
            mmap.get(usize::try_from(start).ok()?..end)
        };
        Ok(TensorView {
            entry,
            data: plane(entry.shard, entry.data_offset, entry.data_len).ok_or_else(invalid)?,
            scales: plane(
                entry.scale_shard.unwrap_or(entry.shard),
                entry.scale_offset,
                entry.scale_len,
            )
            .ok_or_else(invalid)?,
            offsets: if entry.offset_len == 0 {
                &[]
            } else {
                plane(
                    entry.offset_shard.unwrap_or(entry.shard),
                    entry.offset_offset,
                    entry.offset_len,
                )
                .ok_or_else(invalid)?
            },
        })
    }

    /// Give up the memory of mapped pages that were read. They stay in the system's file cache, where
    /// any program can take their memory, and come back when they are used again. Windows otherwise
    /// counts everything that was ever read as memory of this process.
    pub fn release_pages(&self) {
        #[cfg(windows)]
        for map in &self.mmaps {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn VirtualUnlock(address: *const std::ffi::c_void, size: usize) -> i32;
            }
            // SAFETY: the range is a live mapping. Unlocking pages that are not locked only takes them
            // out of the working set, and the call then reports an error that means nothing here.
            unsafe { VirtualUnlock(map.as_ptr().cast(), map.len()) };
        }
    }

    /// Read a tensor's data into the system's file cache, without using memory of this process.
    pub fn read_ahead(&self, name: &str) -> Result<(), OcpError> {
        use std::io::{Read, Seek, SeekFrom};
        let entry = self.tensor_view(name)?.entry;
        let shard = &self.manifest.shards[entry.shard as usize];
        let mut file = File::open(self.root.join(&shard.path))?;
        file.seek(SeekFrom::Start(entry.data_offset))?;
        let mut data = file.take(entry.data_len);
        let mut buffer = vec![0; 1 << 20];
        while data.read(&mut buffer)? > 0 {}
        Ok(())
    }

    pub fn expert_slice(&self, slice_id: &str) -> Option<(&ExpertSliceEntry, &[u8])> {
        let idx = *self.slice_index.get(slice_id)?;
        let entry = &self.manifest.expert_slices[idx];
        let mmap = self.mmaps.get(entry.shard as usize)?;
        let start = entry.offset as usize;
        let end = start.checked_add(entry.byte_len as usize)?;
        Some((entry, mmap.get(start..end)?))
    }

    pub fn dequantize(&self, name: &str) -> Result<Vec<f32>, OcpError> {
        let view = self.tensor_view(name)?;
        dequantize_tensor_planes(
            view.data,
            view.scales,
            view.offsets,
            view.entry.tensor_scale,
            &view.entry.logical_shape,
            &view.entry.padded_shape,
            view.entry.format,
        )
    }

    /// Values of one row of a matrix.
    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>, OcpError> {
        let view = self.tensor_view(name)?;
        let &[rows, cols] = &view.entry.logical_shape[..] else {
            return Err(OcpError::InvalidShape(format!("{name} is no matrix")));
        };
        if row >= rows {
            return Err(OcpError::InvalidShape(format!("{name} has no row {row}")));
        }
        let part = |plane: &[u8]| {
            let width = plane.len() / rows;
            row * width..(row + 1) * width
        };
        let padded = view.entry.padded_shape.last().copied().unwrap_or(cols);
        dequantize_tensor_planes(
            &view.data[part(view.data)],
            &view.scales[part(view.scales)],
            if view.offsets.is_empty() {
                &[]
            } else {
                &view.offsets[part(view.offsets)]
            },
            view.entry.tensor_scale,
            &[1, cols],
            &[1, padded],
            view.entry.format,
        )
    }

    pub fn verify_all_sha256(&self) -> Result<(), OcpError> {
        use rayon::prelude::*;
        if self
            .manifest
            .shards
            .iter()
            .any(|s| s.payload_sha256.is_empty())
        {
            return Err(OcpError::InvalidHeader(
                "a checkpoint that was not packed has no checksums".into(),
            ));
        }
        let shards = self.manifest.shards.par_iter().zip(&self.mmaps);
        shards.try_for_each(|(shard, mmap)| {
            let header = OcpShardHeader::from_bytes(mmap)?;
            let mut hasher = Sha256::new();
            // Avoid faulting the whole mmap into RSS during post-pack verification.
            use std::io::{Read, Seek, SeekFrom};
            let mut file = File::open(self.root.join(&shard.path))?;
            file.seek(SeekFrom::Start(PAGE_ALIGN as u64))?;
            let mut buf = vec![0; 1024 * 1024];
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            let actual: [u8; 32] = hasher.finalize().into();
            let actual_hex = hex::encode(actual);
            let header_hex = hex::encode(header.payload_sha256);
            if actual != header.payload_sha256 {
                return Err(OcpError::ChecksumMismatch {
                    shard: shard.path.clone(),
                    expected: header_hex,
                    actual: actual_hex,
                });
            }
            if actual_hex != shard.payload_sha256 {
                return Err(OcpError::ChecksumMismatch {
                    shard: shard.path.clone(),
                    expected: shard.payload_sha256.clone(),
                    actual: actual_hex,
                });
            }
            Ok(())
        })
    }
}
