//! Portable CubeCL (`=0.11.4`) + CubeK (`=0.3.1`) compute layer.
//!
//! By design, this crate enables **zero** CubeCL hardware runtime features. Only binary crates
//! (such as `cria-cli`) select concrete runtimes (`cuda`, `vulkan`, `hip`, `metal-native`, `cpu`).

pub mod batch;
pub mod blocks;
pub mod collective;
pub mod cpu_simd;
pub mod launch;
pub mod ops;
pub mod ple;
pub mod recurrent;
pub mod resident;
mod rows;
pub mod sparse_attention;

pub use collective::*;
pub use cpu_simd::*;
pub use launch::*;
pub use ple::*;
pub use rows::{check_rows, supports_lanes};

use cria_recipes::QuantFormat;
use cubecl::{prelude::*, server::Handle};
use cubek::quantization::scheme::{QuantMode, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use thiserror::Error;

/// Hardware backend target selected by a binary or CLI invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    CudaLlvm,
    CudaCpp,
    VulkanSpirv,
    Hip,
    MetalNative,
    Cpu,
}

/// Matrix-core tier chosen from device properties and Hardware Recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmaTier {
    /// Blackwell `sm_120f` native block-scaled MMA (`MmaDefinition::new_scaled`). Unverified, see
    /// [`ScaledMma`](trait@ScaledMma).
    ScaledMma,
    /// Warp-level manual MMA with `ldmatrix`/`stmatrix`.
    ManualMma,
    /// Portable cooperative matrix (`cmma::Matrix` / `VK_KHR_cooperative_matrix` / `simdgroup_matrix`).
    CooperativeMatrix,
    /// Scalar / SIMT fallback.
    Scalar,
}

/// Multi-GPU collective transport strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectiveStrategy {
    /// CubeCL native NCCL (Linux CUDA) / RCCL (Linux HIP).
    CubeClNative,
    /// Direct CUDA P2P staging copies.
    CudaP2p,
    /// Universal portable fallback via pinned host memory (Windows, Vulkan, Metal, asymmetric/mixed rigs).
    PinnedHostRing,
}

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("unsupported quantization format {0:?} on backend {1:?}")]
    UnsupportedFormat(QuantFormat, BackendKind),

    #[error("kernel launch failed: {0}")]
    Launch(String),
}

/// Map a `cria-recipes` [`QuantFormat`] to the corresponding `cubek` [`QuantScheme`],
/// or `None` for formats handled by custom `#[cube]` bit-unpack kernels (e.g. `MXFP6`, `BF16`, `FP16`).
pub fn quant_scheme_for(format: QuantFormat) -> Option<QuantScheme> {
    match format {
        QuantFormat::Mxfp4E2m1 => Some(
            QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_store(QuantStore::PackedNative(0))
                .with_mode(QuantMode::Symmetric)
                .per_block([32], ScaleDtype::UE8M0),
        ),
        QuantFormat::Nvfp4E2m1 => Some(
            QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_store(QuantStore::PackedNative(0))
                .with_mode(QuantMode::Symmetric)
                .per_block([16], ScaleDtype::UE4M3)
                .per_tensor(ScaleDtype::F32),
        ),
        QuantFormat::Mxfp8E4m3 => Some(
            QuantScheme::default()
                .with_value(QuantValue::E4M3)
                .with_store(QuantStore::Native)
                .with_mode(QuantMode::Symmetric)
                .per_block([32], ScaleDtype::UE8M0),
        ),
        QuantFormat::Mxfp8E5m2 => Some(
            QuantScheme::default()
                .with_value(QuantValue::E5M2)
                .with_store(QuantStore::Native)
                .with_mode(QuantMode::Symmetric)
                .per_block([32], ScaleDtype::UE8M0),
        ),
        QuantFormat::Fp8E4m3 => Some(
            QuantScheme::default()
                .with_value(QuantValue::E4M3)
                .with_store(QuantStore::Native)
                .with_mode(QuantMode::Symmetric)
                .per_tensor(ScaleDtype::F32),
        ),
        QuantFormat::Fp8E5m2 => Some(
            QuantScheme::default()
                .with_value(QuantValue::E5M2)
                .with_store(QuantStore::Native)
                .with_mode(QuantMode::Symmetric)
                .per_tensor(ScaleDtype::F32),
        ),
        QuantFormat::FractionalQ4
        | QuantFormat::Mxfp6E3m2
        | QuantFormat::Mxfp6E2m3
        | QuantFormat::Bf16
        | QuantFormat::Fp16
        | QuantFormat::Fp32 => None,
    }
}

/// Trait boundary implemented by each CubeCL runtime backend.
pub trait KernelProvider: Send + Sync {
    fn backend(&self) -> BackendKind;
    fn mma_tier(&self) -> MmaTier;

    /// Block-scaled matrix units, if the provider can use them. Without them, the portable kernels do
    /// the work.
    fn scaled_mma(&self) -> Option<&dyn ScaledMma> {
        None
    }
}

/// Optional hook for the block-scaled matrix units of Blackwell GPUs (`sm_120`), for example through
/// PTX that a provider brings along.
///
/// **Unverified.** No such GPU was available, so nothing in this crate implements the hook or selects
/// [`MmaTier::ScaledMma`]. An implementation must first match [`gemm`](batch::gemm::gemm) on real
/// hardware.
pub trait ScaledMma: Send + Sync {
    /// Write the same values as [`gemm`](batch::gemm::gemm) without a fused nonlinearity.
    fn gemm(
        &self,
        client: &Client,
        w: &batch::gemm::Matrix,
        x: Handle,
        out: Handle,
        rows: &batch::gemm::RowCount,
    ) -> Result<(), KernelError>;
}

/// Trait boundary for portable multi-GPU collective operations (`all_reduce`, `all_to_all`).
pub trait CollectiveTransport: Send + Sync {
    fn strategy(&self) -> CollectiveStrategy;
    fn world_size(&self) -> usize;
}

/// Trait boundary for zero-copy `mmap` RAM/NVMe PLE / n-gram table lookup.
pub trait PleLookupOp: Send + Sync {
    fn table_entries(&self) -> usize;
    fn embed_dim(&self) -> usize;
    fn lookup_rows(&self, indices: &[u64], out: &mut [f32]) -> Result<(), KernelError>;
}

/// Minimal `#[cube(launch)]` smoke kernel proving macro expansion compiles cleanly
/// against pinned `cubecl = "=0.11.4"` with zero runtime crates linked.
#[cube(launch)]
pub fn scale_f32_smoke(input: &[f32], scale: f32, output: &mut [f32]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_scheme_bridge_matches_ocp_and_nvfp4() {
        let mx4 = quant_scheme_for(QuantFormat::Mxfp4E2m1).expect("MXFP4 scheme");
        assert_eq!(mx4.value, QuantValue::E2M1);
        assert_eq!(mx4.scale_dtype(), ScaleDtype::UE8M0);
        assert_eq!(mx4.num_levels(), 1);

        let nv4 = quant_scheme_for(QuantFormat::Nvfp4E2m1).expect("NVFP4 scheme");
        assert_eq!(nv4.value, QuantValue::E2M1);
        assert_eq!(nv4.scale_dtype(), ScaleDtype::UE4M3);
        assert_eq!(nv4.tensor_scale(), Some(ScaleDtype::F32));
        assert_eq!(nv4.num_levels(), 2);

        let mx8 = quant_scheme_for(QuantFormat::Mxfp8E4m3).expect("MXFP8 scheme");
        assert_eq!(mx8.value, QuantValue::E4M3);
        assert_eq!(mx8.scale_dtype(), ScaleDtype::UE8M0);

        let fp8 = quant_scheme_for(QuantFormat::Fp8E4m3).expect("FP8 scheme");
        assert_eq!(fp8.value, QuantValue::E4M3);
        assert_eq!(fp8.tensor_scale(), Some(ScaleDtype::F32));

        assert!(quant_scheme_for(QuantFormat::FractionalQ4).is_none());
        assert!(quant_scheme_for(QuantFormat::Mxfp6E3m2).is_none());
        assert!(quant_scheme_for(QuantFormat::Bf16).is_none());
    }
}
