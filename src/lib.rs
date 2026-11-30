//! Pure-Rust Sony ATRAC family audio decoder (clean-room implementation).
//!
//! `libatrac` decodes Sony ATRAC3, ATRAC3+ (16-band, 2048 samples/frame), and
//! ATRAC9 compressed audio and parses the RIFF/WAVE containers that carry
//! ATRAC3 (`0x0270`), ATRAC3+, and ATRAC9 (`0xFFFE` WAVEFORMATEXTENSIBLE).
//!
//! The crate has zero external dependencies, forbids unsafe code, and
//! supports bare `no_std` as well as `no_std + alloc` and `std`.
//!
//! # Quick start
//! ```no_run
//! use libatrac::{Atrac3Decoder, Atrac3PlusDecoder, Atrac9Decoder, At9Config};
//! let mut d3 = Atrac3Decoder::new(2, 384).unwrap();
//! let mut pcm = [0i16; 2048];
//! // d3.decode_i16(frame, &mut pcm).unwrap();
//! let mut d3p = Atrac3PlusDecoder::new(2, 280).unwrap();
//! let _ = &mut d3p;
//! let cfg = At9Config::parse([0xFE, 0x74, 0x07, 0xF0]).unwrap();
//! let mut d9 = Atrac9Decoder::new(cfg).unwrap();
//! let _ = &mut d9;
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod atrac3;
pub mod atrac3plus;
mod atrac3plus_dsp;
mod atrac3plus_tables;
pub mod atrac9;
pub mod bitreader;
pub mod container;
pub mod huffman;
pub mod imdct;
pub mod qmf;

pub use atrac3::{Atrac3Decoder, Atrac3Mode};
pub use atrac3plus::{Atrac3PlusDecoder, Atrac3PlusFrameHeader, ChannelUnitType};
pub use atrac9::{At9ChannelConfig, At9Config, Atrac9Decoder};
pub use container::{AtracCodec, AtracWave, AtsConfig, FactChunk, SampleLoop};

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
