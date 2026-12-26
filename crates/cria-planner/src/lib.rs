//! Hardware probing (`cria probe`) and asymmetric multi-GPU + 3-tier memory planning.

pub mod batch;
mod blocks;
mod commit;
#[cfg(target_os = "macos")]
mod metal;
mod nvml;
pub mod planner;
pub mod probe;

pub use batch::*;
pub use planner::*;
pub use probe::*;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlannerError {
    #[error("recipe error: {0}")]
    Recipe(#[from] cria_recipes::RecipeError),

    #[error("no compute devices available in topology")]
    NoDevices,

    #[error("invalid planning request: {0}")]
    InvalidRequest(String),
}
