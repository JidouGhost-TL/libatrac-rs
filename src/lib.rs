#![cfg_attr(feature = "alloc", doc = include_str!("../README.md"))]
#![cfg_attr(
    not(feature = "alloc"),
    doc = "Pure-Rust Sony ATRAC3 / ATRAC3+ audio decoder and ATRAC RIFF/WAVE container parser (clean-room, `#![no_std]`)."
)]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod atrac3;
pub mod atrac3plus;
mod atrac3plus_dsp;
mod atrac3plus_tables;
pub(crate) mod bitreader;
pub mod container;
pub(crate) mod huffman;
pub(crate) mod imdct;
pub(crate) mod qmf;

pub use atrac3::{Atrac3Decoder, Atrac3Mode};
pub use atrac3plus::{Atrac3PlusDecoder, Atrac3PlusFrameHeader, ChannelUnitType};
pub use container::{
    At9ChannelConfig, At9Config, AtracCodec, AtracWave, AtsConfig, FactChunk, SampleLoop,
};

use core::fmt;

/// Result type for `libatrac` operations.
pub type Result<T> = core::result::Result<T, Error>;

/// Error type returned by fallible `libatrac` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Input ended before the expected data completed.
    UnexpectedEof,
    /// Bitstream did not match any valid code or desynchronised.
    InvalidBitstream(&'static str),
    /// A field held a value outside its defined range.
    InvalidField {
        /// Name of the offending field.
        what: &'static str,
        /// The offending value.
        value: u64,
    },
    /// The input uses a feature this decoder does not support.
    Unsupported(&'static str),
    /// Magic bytes did not match the expected signature.
    BadMagic,
    /// Structurally malformed input.
    Malformed(&'static str),
    /// Output buffer too small for the decoded frame.
    OutputTooSmall {
        /// Samples needed.
        needed: usize,
        /// Samples provided.
        available: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => write!(f, "unexpected end of input"),
            Error::InvalidBitstream(m) => write!(f, "invalid bitstream: {m}"),
            Error::InvalidField { what, value } => write!(f, "invalid field {what}: {value}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::BadMagic => write!(f, "bad magic"),
            Error::Malformed(m) => write!(f, "malformed input: {m}"),
            Error::OutputTooSmall { needed, available } => {
                write!(f, "output too small: need {needed}, have {available}")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}
