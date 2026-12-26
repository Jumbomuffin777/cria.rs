//! Hardware & multi-GPU target recipe schema (`schema_version = 1`).

use crate::{QuantFormat, RecipeError, SCHEMA_VERSION};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareRecipe {
    pub schema_version: u32,
    pub meta: HardwareMeta,
    pub backend: BackendConfig,
    pub compute: ComputeCapabilities,
    pub tiles: TileConfigs,
    pub memory: MemoryConfig,
    pub multi_gpu: MultiGpuConfig,
    pub host_tiers: HostTierConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareMeta {
    pub id: String,
    pub vendor: String,
    pub arch: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendConfig {
    pub preferred: String,
    #[serde(default)]
    pub fallback: Option<String>,
    #[serde(default)]
    pub allow_ptx_escape_hatch: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeCapabilities {
    pub plane_width: usize,
    #[serde(default)]
    pub cooperative_matrix: bool,
    #[serde(default)]
    pub manual_mma: bool,
    #[serde(default)]
    pub native_fp8: bool,
    #[serde(default)]
    pub native_fp4: bool,
    #[serde(default)]
    pub scaled_mma: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileConfigs {
    pub decode: TileShape,
    pub prefill: TileShape,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileShape {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub stages: usize,
    pub num_planes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    pub vram_reserve_mb: u64,
    pub peak_bandwidth_gbps: f64,
    #[serde(default = "default_alignment")]
    pub alignment_bytes: usize,
    #[serde(default = "default_kv_dtype")]
    pub kv_cache_dtype: QuantFormat,
}

fn default_alignment() -> usize {
    4096
}

fn default_kv_dtype() -> QuantFormat {
    QuantFormat::Fp8E4m3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiGpuConfig {
    pub parallelism_policy: String,
    pub asymmetric_weighting: String,
    pub tp_min_interconnect_gbps: f64,
    pub collective_transport: String,
    pub expert_hot_cache_fraction: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostTierConfig {
    pub ram_budget_fraction: f64,
    #[serde(default)]
    pub cpu_simd_overflow: bool,
    #[serde(default)]
    pub nvme_direct_io: bool,
    #[serde(default)]
    pub nvme_prefetch_layers: usize,
}

impl HardwareRecipe {
    pub fn from_toml_str(s: &str) -> Result<Self, RecipeError> {
        let recipe: Self = toml::from_str(s)?;
        recipe.validate()?;
        Ok(recipe)
    }

    /// The recipe with the memory limits for GPUs of `vendor`. All cards share that of a desktop card, which
    /// leaves room for other programs.
    pub fn builtin(vendor: &str) -> Self {
        let text = match vendor {
            "apple" => include_str!("../../../recipes/hardware/apple-m-metal.toml"),
            _ => include_str!("../../../recipes/hardware/nvidia-sm89-ada.toml"),
        };
        Self::from_toml_str(text).expect("built-in recipes are valid")
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, RecipeError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| RecipeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text)
    }

    pub fn validate(&self) -> Result<(), RecipeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RecipeError::UnsupportedSchemaVersion {
                got: self.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        if self.meta.id.trim().is_empty() {
            return Err(RecipeError::Validation("meta.id must not be empty".into()));
        }
        if self.compute.plane_width == 0 || !self.compute.plane_width.is_power_of_two() {
            return Err(RecipeError::Validation(
                "compute.plane_width must be a power of two".into(),
            ));
        }
        if self.memory.alignment_bytes == 0 {
            return Err(RecipeError::Validation(
                "memory.alignment_bytes must be > 0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.multi_gpu.expert_hot_cache_fraction) {
            return Err(RecipeError::Validation(
                "multi_gpu.expert_hot_cache_fraction must be in 0.0..=1.0".into(),
            ));
        }
        if !(0.05..=0.95).contains(&self.host_tiers.ram_budget_fraction) {
            return Err(RecipeError::Validation(
                "host_tiers.ram_budget_fraction must be in 0.05..=0.95".into(),
            ));
        }
        Ok(())
    }
}
