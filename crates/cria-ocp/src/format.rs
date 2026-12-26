//! Binary format definitions for `.cria` bundles and 4096-byte `.ocp` shard headers.

use crate::OcpError;
use cria_recipes::{ModelRecipe, PackLayout, QuantFormat, QuantRecipe, ScaleDtype, TierHint};
use serde::{Deserialize, Serialize};

/// 8-byte magic header for `.ocp` shard files.
pub const OCP_MAGIC: [u8; 8] = *b"CRIAOCP\0";

/// Binary shard format version.
pub const OCP_VERSION: u32 = 1;

/// OS page alignment for shard headers, tensor boundaries, and expert slices.
pub const PAGE_ALIGN: usize = 4096;

/// Internal plane alignment for coalesced 128-bit GPU / SIMD loads.
pub const PLANE_ALIGN: usize = 64;

/// Fixed 4096-byte little-endian header at offset `0` of every `.ocp` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcpShardHeader {
    pub version: u32,
    pub flags: u32,
    pub shard_index: u32,
    pub shard_count: u32,
    pub alignment: u64,
    pub tensor_count: u64,
    pub payload_sha256: [u8; 32],
}

impl OcpShardHeader {
    pub fn to_bytes(&self) -> [u8; PAGE_ALIGN] {
        let mut buf = [0u8; PAGE_ALIGN];
        buf[0x000..0x008].copy_from_slice(&OCP_MAGIC);
        buf[0x008..0x00C].copy_from_slice(&self.version.to_le_bytes());
        buf[0x00C..0x010].copy_from_slice(&self.flags.to_le_bytes());
        buf[0x010..0x014].copy_from_slice(&self.shard_index.to_le_bytes());
        buf[0x014..0x018].copy_from_slice(&self.shard_count.to_le_bytes());
        buf[0x018..0x020].copy_from_slice(&self.alignment.to_le_bytes());
        buf[0x020..0x028].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[0x028..0x048].copy_from_slice(&self.payload_sha256);
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OcpError> {
        if bytes.len() < PAGE_ALIGN {
            return Err(OcpError::InvalidHeader(format!(
                "shard too small: {} bytes (need at least {PAGE_ALIGN})",
                bytes.len()
            )));
        }
        if bytes[0x000..0x008] != OCP_MAGIC {
            return Err(OcpError::InvalidHeader("bad magic bytes".into()));
        }
        let version = u32::from_le_bytes(bytes[0x008..0x00C].try_into().unwrap());
        if version != OCP_VERSION {
            return Err(OcpError::InvalidHeader(format!(
                "unsupported shard version {version}; expected {OCP_VERSION}"
            )));
        }
        let flags = u32::from_le_bytes(bytes[0x00C..0x010].try_into().unwrap());
        let shard_index = u32::from_le_bytes(bytes[0x010..0x014].try_into().unwrap());
        let shard_count = u32::from_le_bytes(bytes[0x014..0x018].try_into().unwrap());
        let alignment = u64::from_le_bytes(bytes[0x018..0x020].try_into().unwrap());
        if alignment != PAGE_ALIGN as u64 {
            return Err(OcpError::InvalidHeader(format!(
                "unexpected alignment {alignment}; expected {PAGE_ALIGN}"
            )));
        }
        let tensor_count = u64::from_le_bytes(bytes[0x020..0x028].try_into().unwrap());
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&bytes[0x028..0x048]);
        Ok(Self {
            version,
            flags,
            shard_index,
            shard_count,
            alignment,
            tensor_count,
            payload_sha256,
        })
    }
}

/// Top-level `cria.manifest.json` written inside `<model>.cria/`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub model_recipe: ModelRecipe,
    pub quant_recipe: QuantRecipe,
    pub source: SourceInfo,
    #[serde(default)]
    pub integer_metadata: std::collections::BTreeMap<String, Vec<i64>>,
    pub shards: Vec<ShardEntry>,
    pub tensors: Vec<TensorEntry>,
    #[serde(default)]
    pub expert_slices: Vec<ExpertSliceEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceInfo {
    pub format: String,
    pub repo_or_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardEntry {
    pub index: u32,
    pub path: String,
    pub byte_len: u64,
    pub payload_sha256: String,
    pub tier_group: String,
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub shard: u32,
    pub data_offset: u64,
    pub data_len: u64,
    /// Shard of the scales, if it is not that of the codes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_shard: Option<u32>,
    pub scale_offset: u64,
    pub scale_len: u64,
    /// Separate per-block offset plane for unpacked checkpoints (e.g. `fractional_q4` `weight_offset`).
    /// Packed `.cria` bundles interleave `(scale, offset)` pairs in `scales`, leaving `offset_len == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_shard: Option<u32>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offset_offset: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offset_len: u64,
    pub tensor_scale: Option<f32>,
    pub logical_shape: Vec<usize>,
    pub padded_shape: Vec<usize>,
    pub format: QuantFormat,
    pub block_size: usize,
    pub scale_dtype: ScaleDtype,
    pub layout: PackLayout,
    pub tier_hint: TierHint,
    pub expert_slice_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertSliceEntry {
    pub id: String,
    pub layer: usize,
    pub expert: usize,
    pub shard: u32,
    pub offset: u64,
    pub byte_len: u64,
}
