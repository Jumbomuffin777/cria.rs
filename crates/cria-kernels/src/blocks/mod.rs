//! Kernels of decoders that are put together from blocks.
//!
//! They share the step description of [`batch`](crate::batch): one row is one token of one sequence,
//! and all buffers are allocated once. A row's result depends on its own sequence only, down to the
//! last bit.

pub mod activate;
pub mod attention;
pub mod delta;
pub mod dflash;
pub mod draft;
pub mod experts;
pub mod gate;
pub mod hyper;
pub mod index;
pub mod latent;
pub mod lookup;
pub mod loops;
pub mod mamba;
pub mod norm;
pub mod product;
pub mod round;
pub mod stream;
pub mod vector;
mod window;
