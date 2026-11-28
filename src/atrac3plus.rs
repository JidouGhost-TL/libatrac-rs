//! Sony ATRAC3+ (16-band, 2048 samples/frame) frame/channel-unit header parser
//! and decoder scaffold.
//!
//! This module implements the real Sony ATRAC3+ frame framing, channel unit
//! header parsing (`Mono`, `Stereo`, `Extension`, `Terminator`), quantization
//! unit / subband mapping tables, and muted-frame decoding. Full non-muted
//! 16-band spectral VLC decoding (~156 Huffman codebooks), GHA tonal synthesis,
//! and 16-band IPQF synthesis return [`Error::Unsupported`] until integrated.

use crate::bitreader::BitReader;
use crate::{Error, Result};

/// Output PCM samples per ATRAC3+ frame per channel (`16 × 128`).
pub const FRAME_SAMPLES: usize = 2048;
/// Number of uniform QMF/PQF subbands in ATRAC3+.
pub const SUBBANDS: usize = 16;
/// Time/spectral samples per subband per frame.
pub const SUBBAND_SAMPLES: usize = 128;
/// Maximum number of quantization units per channel unit.
pub const MAX_QUANT_UNITS: usize = 32;

/// Mapping from quantization unit index (`0..32`) to QMF subband index (`0..16`).
pub const QU_TO_SUBBAND: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

/// Spectral coefficient start offsets for each quantization unit (`0..=32`, total 2048).
pub const QU_TO_SPEC_POS: [u16; 33] = [
    0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352,
    384, 416, 448, 480, 512, 576, 640, 704, 768, 896, 1024, 1536, 2048,
];

/// ATRAC3+ channel unit type (2-bit bitstream field).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelUnitType {
    /// Single-channel (monaural) unit (`0`).
    Mono,
    /// Two-channel (stereo) unit (`1`).
    Stereo,
    /// Extension payload unit (`2`).
    Extension,
    /// Frame terminator (`3`).
    Terminator,
}

impl ChannelUnitType {
    /// Decode from the 2-bit channel unit ID.
    pub fn from_bits(bits: u32) -> Result<Self> {
        match bits {
            0 => Ok(Self::Mono),
            1 => Ok(Self::Stereo),
            2 => Ok(Self::Extension),
            3 => Ok(Self::Terminator),
            _ => Err(Error::InvalidField {
                what: "atrac3+ channel unit type",
                value: bits as u64,
            }),
        }
    }
}

/// Parsed header of the leading channel unit in an ATRAC3+ frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Atrac3PlusFrameHeader {
    /// Channel unit type.
    pub unit_type: ChannelUnitType,
    /// Number of active quantization units (`1..=32`, or `0` for terminator/extension).
    pub num_quant_units: u8,
    /// Number of active QMF subbands (`1..=16`, or `0` for terminator/extension).
    pub num_coded_subbands: u8,
    /// True if the channel unit is muted (all-zero output).
    pub mute_flag: bool,
}

impl Atrac3PlusFrameHeader {
    /// Parse the leading ATRAC3+ frame and channel unit header from `frame`.
    pub fn parse(frame: &[u8]) -> Result<Self> {
        if frame.len() < 2 {
            return Err(Error::UnexpectedEof);
        }
        let mut br = BitReader::new(frame);
        let start_bit = br.read(1)?;
        if start_bit != 0 {
            return Err(Error::InvalidBitstream("atrac3+ non-zero frame start bit"));
        }
        let unit_type = ChannelUnitType::from_bits(br.read(2)?)?;
        match unit_type {
            ChannelUnitType::Mono | ChannelUnitType::Stereo => {
                let nqu = (br.read(5)? + 1) as u8;
                let mute_flag = br.read_bit()?;
                let num_coded_subbands = QU_TO_SUBBAND[(nqu - 1) as usize] + 1;
                Ok(Self {
                    unit_type,
                    num_quant_units: nqu,
                    num_coded_subbands,
                    mute_flag,
                })
            }
            ChannelUnitType::Extension | ChannelUnitType::Terminator => Ok(Self {
                unit_type,
                num_quant_units: 0,
                num_coded_subbands: 0,
                mute_flag: true,
            }),
        }
    }
}

/// Streaming Sony ATRAC3+ decoder (header-verified; muted frames decode to silence,
/// non-muted 16-band spectral decoding returns [`Error::Unsupported`]).
#[derive(Debug, Clone)]
pub struct Atrac3PlusDecoder {
    channels: u16,
    frame_bytes: usize,
    frame_index: u64,
}

impl Atrac3PlusDecoder {
    /// Create an ATRAC3+ decoder for `channels` (`1..=2`) and coded `frame_bytes`.
    pub fn new(channels: u16, frame_bytes: usize) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidField {
                what: "atrac3+ channels",
                value: channels as u64,
            });
        }
        if !(8..=8192).contains(&frame_bytes) || frame_bytes % 8 != 0 {
            return Err(Error::InvalidField {
                what: "atrac3+ frame_bytes",
                value: frame_bytes as u64,
            });
        }
        Ok(Self {
            channels,
            frame_bytes,
            frame_index: 0,
        })
    }

    /// Channel count.
    pub fn channels(&self) -> u16 {
        self.channels
    }
    /// Coded frame size in bytes.
    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }
    /// Frames decoded since creation/reset.
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }
    /// Reset decoder state.
    pub fn reset(&mut self) {
        self.frame_index = 0;
    }

    /// Decode one ATRAC3+ frame to planar `f32` (`channels × 2048`).
    ///
    /// Validates the frame header and outputs silence for muted/terminator frames;
    /// non-muted 16-band spectral frames return [`Error::Unsupported`].
    pub fn decode_f32_planar(&mut self, frame: &[u8], out: &mut [f32]) -> Result<usize> {
        if frame.len() < self.frame_bytes {
            return Err(Error::UnexpectedEof);
        }
        let need = self.channels as usize * FRAME_SAMPLES;
        if out.len() < need {
            return Err(Error::OutputTooSmall {
                needed: need,
                available: out.len(),
            });
        }
        let hdr = Atrac3PlusFrameHeader::parse(&frame[..self.frame_bytes])?;
        if hdr.mute_flag {
            out[..need].fill(0.0);
            self.frame_index += 1;
            return Ok(FRAME_SAMPLES);
        }
        Err(Error::Unsupported(
            "ATRAC3+ 16-band spectral VLC decoding not yet implemented",
        ))
    }

    /// Decode one ATRAC3+ frame to interleaved `i16`.
    pub fn decode_i16(&mut self, frame: &[u8], out: &mut [i16]) -> Result<usize> {
        let need = self.channels as usize * FRAME_SAMPLES;
        if out.len() < need {
            return Err(Error::OutputTooSmall {
                needed: need,
                available: out.len(),
            });
        }
        let hdr = Atrac3PlusFrameHeader::parse(&frame[..self.frame_bytes.min(frame.len())])?;
        if frame.len() < self.frame_bytes {
            return Err(Error::UnexpectedEof);
        }
        if hdr.mute_flag {
            out[..need].fill(0);
            self.frame_index += 1;
            return Ok(FRAME_SAMPLES);
        }
        Err(Error::Unsupported(
            "ATRAC3+ 16-band spectral VLC decoding not yet implemented",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_headers() {
        // start_bit=0, Stereo (01), nqu-1=25 (26 units -> subband 9 + 1 = 10), mute=0
        let hdr = Atrac3PlusFrameHeader::parse(&[0b0011_1001, 0b0000_0000]).unwrap();
        assert_eq!(hdr.unit_type, ChannelUnitType::Stereo);
        assert_eq!(hdr.num_quant_units, 26);
        assert_eq!(hdr.num_coded_subbands, 10);
        assert!(!hdr.mute_flag);

        // Muted mono frame decodes cleanly to silence
        let mut dec = Atrac3PlusDecoder::new(1, 192).unwrap();
        let mut pkt = [0u8; 192];
        pkt[0] = 0b0000_0000; // start=0, Mono, nqu=1
        pkt[1] = 0b1000_0000; // mute=1
        let mut out = [1.0f32; FRAME_SAMPLES];
        assert_eq!(dec.decode_f32_planar(&pkt, &mut out).unwrap(), FRAME_SAMPLES);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(dec.frame_index(), 1);
    }

    #[test]
    fn reject_invalid_start_bit() {
        assert!(matches!(
            Atrac3PlusFrameHeader::parse(&[0x80, 0x00]),
            Err(Error::InvalidBitstream(_))
        ));
    }
}
