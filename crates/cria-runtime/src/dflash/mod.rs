//! DFlash-2 parallel block-diffusion speculative drafters (BF16, NVFP4, and INT4 `fractional_q4`).
//!
//! Matches the official `z-lab/dflash` (`DFlash2DraftModel`) architecture for companion drafter
//! heads such as `meta-models/Muse-Glimmer-1.5-30B-{,NVFP4-,INT4-}assistant`.
//!
//! - [`HostDFlash2`] runs in exact `f32` on the CPU (for CI parity tests and [`HostBlocks`]).
//! - [`DeviceDFlash2`] runs on the GPU alongside [`BlockEngine`], reading watched hidden states
//!   and reusing the target model's `lm_head` directly on device without duplicating its VRAM,
//!   while keeping the large `predecessor_codebook` and `successor_codebook` tables zero-copy
//!   memory-mapped on the host.

mod config;
mod device;
mod host;
mod selector;
mod weights;

pub use config::{DFlash2Config, LayerAttention, dflash2_reserved_bytes, is_dflash2_dir};
pub use device::DeviceDFlash2;
pub use host::HostDFlash2;
pub use selector::{CandidateSelector, ProposedBlock};
pub use weights::DFlash2Checkpoint;
