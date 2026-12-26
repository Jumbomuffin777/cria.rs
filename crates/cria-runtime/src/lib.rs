//! `cria-runtime`: Qwen4/Qwen3 execution engine (`ReferenceEngine`, `GpuEngine`),
//! 3-tier adaptive expert cache, paged KV cache, Radix prefix tree, multi-agent slots,
//! and real Hugging Face `tokenizers 1.0` + Jinja2 chat template support.

pub mod answer;
pub mod blocks;
pub mod chat;
mod device_memory;
pub mod dflash;
pub mod executor;
pub mod expert_cache;
pub mod gpu_engine;
mod json;
pub mod math;
pub mod paged_kv;
mod qwen4;
pub mod radix;
mod recording;
pub mod reference;
pub mod sampling;
pub mod serving;
pub mod slots;
pub mod speculative;
pub mod state;
mod tekken;
pub mod tokenizer;
pub mod tuning;

pub use answer::*;
pub use blocks::*;
pub use chat::*;
pub use dflash::*;
pub use executor::*;
pub use expert_cache::*;
pub use gpu_engine::*;
pub use math::*;
pub use paged_kv::*;
pub use radix::*;
pub use reference::*;
pub use sampling::*;
pub use serving::*;
pub use slots::*;
pub use speculative::*;
pub use state::*;
pub use tokenizer::*;
pub use tuning::*;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("OCP bundle error: {0}")]
    Ocp(#[from] cria_ocp::OcpError),

    #[error("kernel error: {0}")]
    Kernel(#[from] cria_kernels::KernelError),

    #[error("model error: {0}")]
    Model(String),

    #[error("all slots are busy and the queue is full")]
    Busy,

    #[error("device readback error: {0}")]
    Readback(String),
}
