//! bytepair-core: byte-level BPE encoding (tiktoken-compatible) and deterministic training.
//!
//! The Python package `bytepair` holds the readable reference implementation; this crate must
//! match it exactly (checked by the differential tests in `tests/test_backends.py`).

pub mod bpe;
pub mod encoder;
pub mod pretok;
pub mod train;

#[cfg(feature = "python")]
mod py;

pub use bpe::{Rank, Ranks};
pub use encoder::CoreBpe;
