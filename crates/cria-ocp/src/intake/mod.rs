//! Universal checkpoint intake (`Safetensors` and `GGUF`).

pub mod gguf;
mod numbers;
pub mod safetensors;

pub use gguf::*;
pub use safetensors::*;

use crate::OcpError;
use cria_recipes::{ModelRecipe, QuantFormat};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceDtype {
    F32,
    F16,
    Bf16,
    F8E4m3,
    F8E5m2,
    /// Small integers, which are read as floats.
    I32,
    /// Two E2M1 codes per byte, with scales per block.
    F4E2m1,
    /// Two unsigned 4-bit affine codes per byte, with FP16 scale and offset per 256-value block.
    U4Affine,
    GgufQ4_0,
    GgufQ8_0,
    GgufQ4K,
}

#[derive(Debug, Clone)]
pub struct SourceTensorInfo {
    pub name: String,
    /// Values per dimension, however many of them share a byte.
    pub shape: Vec<usize>,
    pub dtype: SourceDtype,
    pub byte_len: u64,
}

/// Read-only checkpoint source. Packing uses bounded element ranges.
pub trait TensorSource: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn source_path(&self) -> &str;
    fn tensors(&self) -> &[SourceTensorInfo];
    fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, OcpError>;
    fn read_f32(&self, name: &str) -> Result<Vec<f32>, OcpError> {
        let tensor = self
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| OcpError::TensorNotFound(name.into()))?;
        self.read_range(name, 0, tensor.shape.iter().product())
    }
    /// Format of a tensor whose codes a bundle can hold as they are.
    fn stored_format(&self, _name: &str) -> Option<QuantFormat> {
        None
    }
    /// Factor for a whole tensor that has a [`Self::stored_format`].
    fn stored_factor(&self, _name: &str) -> Result<Option<f32>, OcpError> {
        Ok(None)
    }
    /// Codes and scales of whole rows of a tensor that has a [`Self::stored_format`]. The range counts
    /// values.
    fn read_stored(
        &self,
        name: &str,
        _start: usize,
        _len: usize,
    ) -> Result<(Vec<u8>, Vec<u8>), OcpError> {
        Err(OcpError::TensorNotFound(name.into()))
    }
    fn integer_metadata(&self) -> BTreeMap<String, Vec<i64>> {
        BTreeMap::new()
    }
    /// Tensors that were left out, by reason.
    fn skipped(&self) -> BTreeMap<&'static str, usize> {
        BTreeMap::new()
    }
}

/// Auto-detect and open a Safetensors file/directory or a GGUF file with standard tensor names.
pub fn open_source(path: impl AsRef<Path>) -> Result<Box<dyn TensorSource>, OcpError> {
    open(path.as_ref(), None)
}

/// Like [`open_source`], for a checkpoint of `model`'s family.
pub fn open_source_of(
    path: impl AsRef<Path>,
    model: &ModelRecipe,
) -> Result<Box<dyn TensorSource>, OcpError> {
    open(path.as_ref(), Some(model))
}

fn open(path: &Path, model: Option<&ModelRecipe>) -> Result<Box<dyn TensorSource>, OcpError> {
    let safetensors = || match model {
        Some(model) => SafetensorsSource::open_of(path, model),
        None => SafetensorsSource::open(path),
    };
    if path.is_dir() {
        return Ok(Box::new(safetensors()?));
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("gguf") => Ok(Box::new(GgufSource::open(path)?)),
        Some("safetensors") => Ok(Box::new(safetensors()?)),
        _ => Err(OcpError::InvalidHeader(format!(
            "cannot detect source format for {}",
            path.display()
        ))),
    }
}
