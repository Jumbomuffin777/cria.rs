//! OCP Microscaling quantization recipe schema (`schema_version = 1`).

use crate::{RecipeError, SCHEMA_VERSION, align_up};
use globset::{Glob, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Canonical element & block format supported by `cria.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFormat {
    /// OCP MXFP4 (E2M1, block size 32, UE8M0 scale) -> 4.25 bpp.
    Mxfp4E2m1,
    /// Two-level NVFP4 (E2M1, block size 16, E4M3 scale + F32 tensor scale) -> 4.50 bpp.
    Nvfp4E2m1,
    /// Affine uint4 (`0..=15`) with group size 256 and FP16 `(scale, fractional offset)` -> 4.125 bpp.
    FractionalQ4,
    /// OCP MXFP6 (E3M2, block size 32, UE8M0 scale) -> 6.25 bpp.
    Mxfp6E3m2,
    /// OCP MXFP6 (E2M3, block size 32, UE8M0 scale) -> 6.25 bpp.
    Mxfp6E2m3,
    /// OCP MXFP8 (E4M3, block size 32, UE8M0 scale) -> 8.25 bpp.
    Mxfp8E4m3,
    /// OCP MXFP8 (E5M2, block size 32, UE8M0 scale) -> 8.25 bpp.
    Mxfp8E5m2,
    /// Brain Float 16 (unblocked) -> 16.0 bpp.
    Bf16,
    /// IEEE Float 16 (unblocked) -> 16.0 bpp.
    Fp16,
    /// IEEE Float 32, for the few values that are published in full precision -> 32.0 bpp.
    Fp32,
    /// Unblocked FP8 E4M3 (optional per-tensor F32 scale) -> 8.0 bpp.
    Fp8E4m3,
    /// Unblocked FP8 E5M2 (optional per-tensor F32 scale) -> 8.0 bpp.
    Fp8E5m2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleDtype {
    #[default]
    None,
    Ue8m0,
    E4m3,
    /// Interleaved `(scale: f16, offset: f16)` pairs (4 bytes per block).
    F16Pair,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorScaleKind {
    #[default]
    None,
    F32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierHint {
    #[default]
    Vram,
    AdaptiveHot,
    Ram,
    RamOrNvme,
    Nvme,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackLayout {
    #[default]
    RowMajor,
    ExpertGrouped,
    KPacked32,
}

/// Exact packed byte sizes for a 2D view (`rows × cols`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedSizes {
    pub padded_cols: usize,
    pub data_bytes: usize,
    pub scale_bytes: usize,
}

impl QuantFormat {
    /// Block size along the innermost dimension (`0` for unblocked formats).
    pub const fn block_size(self) -> usize {
        match self {
            Self::Mxfp4E2m1
            | Self::Mxfp6E3m2
            | Self::Mxfp6E2m3
            | Self::Mxfp8E4m3
            | Self::Mxfp8E5m2 => 32,
            Self::Nvfp4E2m1 => 16,
            Self::FractionalQ4 => 256,
            Self::Bf16 | Self::Fp16 | Self::Fp32 | Self::Fp8E4m3 | Self::Fp8E5m2 => 0,
        }
    }

    pub const fn scale_dtype(self) -> ScaleDtype {
        match self {
            Self::Mxfp4E2m1
            | Self::Mxfp6E3m2
            | Self::Mxfp6E2m3
            | Self::Mxfp8E4m3
            | Self::Mxfp8E5m2 => ScaleDtype::Ue8m0,
            Self::Nvfp4E2m1 => ScaleDtype::E4m3,
            Self::FractionalQ4 => ScaleDtype::F16Pair,
            Self::Bf16 | Self::Fp16 | Self::Fp32 | Self::Fp8E4m3 | Self::Fp8E5m2 => {
                ScaleDtype::None
            }
        }
    }

    pub const fn default_tensor_scale(self) -> TensorScaleKind {
        match self {
            Self::Nvfp4E2m1 | Self::Fp8E4m3 | Self::Fp8E5m2 => TensorScaleKind::F32,
            _ => TensorScaleKind::None,
        }
    }

    /// Effective bits per parameter (including block scales, excluding optional 4-byte tensor scale).
    pub const fn bits_per_param(self) -> f64 {
        match self {
            Self::Mxfp4E2m1 => 4.25,
            Self::Nvfp4E2m1 => 4.50,
            Self::FractionalQ4 => 4.125,
            Self::Mxfp6E3m2 | Self::Mxfp6E2m3 => 6.25,
            Self::Mxfp8E4m3 | Self::Mxfp8E5m2 => 8.25,
            Self::Bf16 | Self::Fp16 => 16.0,
            Self::Fp32 => 32.0,
            Self::Fp8E4m3 | Self::Fp8E5m2 => 8.0,
        }
    }

    /// Compute exact data and scale plane byte counts for a `[rows, cols]` matrix.
    pub const fn packed_sizes(self, rows: usize, cols: usize) -> PackedSizes {
        match self {
            Self::Mxfp4E2m1 => {
                let padded_cols = align_up(cols, 32);
                let data_bytes = rows * (padded_cols / 2);
                let scale_bytes = rows * (padded_cols / 32);
                PackedSizes {
                    padded_cols,
                    data_bytes,
                    scale_bytes,
                }
            }
            Self::Nvfp4E2m1 => {
                let padded_cols = align_up(cols, 16);
                let data_bytes = rows * (padded_cols / 2);
                let scale_bytes = rows * (padded_cols / 16);
                PackedSizes {
                    padded_cols,
                    data_bytes,
                    scale_bytes,
                }
            }
            Self::FractionalQ4 => {
                let padded_cols = align_up(cols, 256);
                let data_bytes = rows * (padded_cols / 2);
                let scale_bytes = rows * (padded_cols / 256) * 4;
                PackedSizes {
                    padded_cols,
                    data_bytes,
                    scale_bytes,
                }
            }
            Self::Mxfp6E3m2 | Self::Mxfp6E2m3 => {
                let padded_cols = align_up(cols, 32);
                let blocks = padded_cols / 32;
                let data_bytes = rows * blocks * 24; // 32 * 6 bits = 24 bytes
                let scale_bytes = rows * blocks;
                PackedSizes {
                    padded_cols,
                    data_bytes,
                    scale_bytes,
                }
            }
            Self::Mxfp8E4m3 | Self::Mxfp8E5m2 => {
                let padded_cols = align_up(cols, 32);
                let data_bytes = rows * padded_cols;
                let scale_bytes = rows * (padded_cols / 32);
                PackedSizes {
                    padded_cols,
                    data_bytes,
                    scale_bytes,
                }
            }
            Self::Bf16 | Self::Fp16 => PackedSizes {
                padded_cols: cols,
                data_bytes: rows * cols * 2,
                scale_bytes: 0,
            },
            Self::Fp32 => PackedSizes {
                padded_cols: cols,
                data_bytes: rows * cols * 4,
                scale_bytes: 0,
            },
            Self::Fp8E4m3 | Self::Fp8E5m2 => PackedSizes {
                padded_cols: cols,
                data_bytes: rows * cols,
                scale_bytes: 0,
            },
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4E2m1 => "mxfp4_e2m1",
            Self::Nvfp4E2m1 => "nvfp4_e2m1",
            Self::FractionalQ4 => "fractional_q4",
            Self::Mxfp6E3m2 => "mxfp6_e3m2",
            Self::Mxfp6E2m3 => "mxfp6_e2m3",
            Self::Mxfp8E4m3 => "mxfp8_e4m3",
            Self::Mxfp8E5m2 => "mxfp8_e5m2",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Fp8E5m2 => "fp8_e5m2",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantRecipe {
    pub schema_version: u32,
    pub meta: QuantMeta,
    pub defaults: QuantDefaults,
    #[serde(default)]
    pub rules: Vec<QuantRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantMeta {
    pub id: String,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantDefaults {
    pub format: QuantFormat,
    /// Keep weights in the format they were published in, if a bundle can hold it. `format` is then
    /// for all others.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keep_source: bool,
    #[serde(default)]
    pub tier_hint: TierHint,
    #[serde(default)]
    pub pack_layout: PackLayout,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantRule {
    #[serde(rename = "match")]
    pub patterns: Vec<String>,
    pub format: QuantFormat,
    /// See [`QuantDefaults::keep_source`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_source: Option<bool>,
    #[serde(default)]
    pub block_size: Option<usize>,
    #[serde(default)]
    pub scale_dtype: Option<ScaleDtype>,
    #[serde(default)]
    pub tensor_scale: Option<TensorScaleKind>,
    #[serde(default)]
    pub hadamard_block: usize,
    #[serde(default)]
    pub tier_hint: Option<TierHint>,
    #[serde(default)]
    pub pack_layout: Option<PackLayout>,
}

/// Resolved quantization policy for a single tensor name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedQuantRule {
    pub format: QuantFormat,
    pub keep_source: bool,
    pub block_size: usize,
    pub scale_dtype: ScaleDtype,
    pub tensor_scale: TensorScaleKind,
    pub hadamard_block: usize,
    pub tier_hint: TierHint,
    pub pack_layout: PackLayout,
}

impl ResolvedQuantRule {
    /// The rule for a weight that was published in `format`, if that is known.
    pub fn for_source(self, format: Option<QuantFormat>) -> Self {
        match format {
            Some(format) if self.keep_source => Self {
                format,
                block_size: format.block_size(),
                scale_dtype: format.scale_dtype(),
                tensor_scale: format.default_tensor_scale(),
                ..self
            },
            _ => self,
        }
    }
}

/// Compiled top-down first-match glob matcher for a [`QuantRecipe`].
pub struct CompiledQuantMatcher {
    defaults: ResolvedQuantRule,
    rules: Vec<(GlobSet, ResolvedQuantRule)>,
}

impl CompiledQuantMatcher {
    pub fn resolve(&self, tensor_name: &str) -> ResolvedQuantRule {
        for (set, rule) in &self.rules {
            if set.is_match(tensor_name) {
                return *rule;
            }
        }
        self.defaults
    }
}

impl QuantRecipe {
    /// Every weight in the format it was published in.
    pub fn native() -> Self {
        let text = include_str!("../../../recipes/quants/native.toml");
        Self::from_toml_str(text).expect("a valid built-in recipe")
    }

    pub fn from_toml_str(s: &str) -> Result<Self, RecipeError> {
        let recipe: Self = toml::from_str(s)?;
        recipe.validate()?;
        Ok(recipe)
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
        for (i, rule) in self.rules.iter().enumerate() {
            if rule.patterns.is_empty() {
                return Err(RecipeError::Validation(format!(
                    "rules[{i}].match must not be empty"
                )));
            }
            if let Some(bs) = rule.block_size {
                let expected = rule.format.block_size();
                if expected != 0 && bs != expected {
                    return Err(RecipeError::Validation(format!(
                        "rules[{i}]: format {} requires block_size={expected}, got {bs}",
                        rule.format.as_str()
                    )));
                }
            }
            if rule.hadamard_block != 0 && !rule.hadamard_block.is_power_of_two() {
                return Err(RecipeError::Validation(format!(
                    "rules[{i}].hadamard_block must be 0 or a power of two"
                )));
            }
        }
        Ok(())
    }

    pub fn compile(&self) -> Result<CompiledQuantMatcher, RecipeError> {
        self.validate()?;
        let defaults = ResolvedQuantRule {
            format: self.defaults.format,
            keep_source: self.defaults.keep_source,
            block_size: self.defaults.format.block_size(),
            scale_dtype: self.defaults.format.scale_dtype(),
            tensor_scale: self.defaults.format.default_tensor_scale(),
            hadamard_block: 0,
            tier_hint: self.defaults.tier_hint,
            pack_layout: self.defaults.pack_layout,
        };
        let mut compiled = Vec::with_capacity(self.rules.len());
        for rule in &self.rules {
            let mut builder = GlobSetBuilder::new();
            for pat in &rule.patterns {
                let glob = Glob::new(pat).map_err(|source| RecipeError::Glob {
                    pattern: pat.clone(),
                    source,
                })?;
                builder.add(glob);
            }
            let set = builder.build().map_err(|source| RecipeError::Glob {
                pattern: rule.patterns.join(","),
                source,
            })?;
            let resolved = ResolvedQuantRule {
                format: rule.format,
                keep_source: rule.keep_source.unwrap_or(self.defaults.keep_source),
                block_size: rule.block_size.unwrap_or_else(|| rule.format.block_size()),
                scale_dtype: rule
                    .scale_dtype
                    .unwrap_or_else(|| rule.format.scale_dtype()),
                tensor_scale: rule
                    .tensor_scale
                    .unwrap_or_else(|| rule.format.default_tensor_scale()),
                hadamard_block: rule.hadamard_block,
                tier_hint: rule.tier_hint.unwrap_or(self.defaults.tier_hint),
                pack_layout: rule.pack_layout.unwrap_or(self.defaults.pack_layout),
            };
            compiled.push((set, resolved));
        }
        Ok(CompiledQuantMatcher {
            defaults,
            rules: compiled,
        })
    }
}
