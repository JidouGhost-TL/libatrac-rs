//! RIFF/WAVE container parsing for ATRAC3 (`0x0270`), ATRAC3+ and ATRAC9
//! (`0xFFFE` WAVEFORMATEXTENSIBLE), with zero-allocation views for `fact`,
//! `smpl` loop points and the ATRAC9 config word.
//!
//! ATRAC3+ note: this crate parses ATRAC3+ headers, the big-endian
//! [`AtsConfig`] word and frame boundaries. Full 16-band ATRAC3+
//! channel-unit sample decoding is intentionally out of scope; use
//! [`crate::Atrac3Decoder`] / [`crate::Atrac9Decoder`] for sample output.

use crate::atrac9::At9Config;
use crate::{Error, Result};

/// `wFormatTag` for ATRAC3.
pub const WAVE_FORMAT_ATRAC3: u16 = 0x0270;
/// `wFormatTag` for WAVEFORMATEXTENSIBLE.
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// KSDATAFORMAT_SUBTYPE_ATRAC9 bytes as stored.
pub const ATRAC9_GUID: [u8; 16] = [
    0xd2, 0x42, 0xe1, 0x47, 0xba, 0x36, 0x8d, 0x4d, 0x88, 0xfc, 0x61, 0x65, 0x4f, 0x8c, 0x83, 0x6c,
];
/// ATRAC3+ subformat GUID bytes as stored.
pub const ATRAC3PLUS_GUID: [u8; 16] = [
    0xbf, 0xaa, 0x23, 0xe9, 0x58, 0xcb, 0x71, 0x44, 0xa1, 0x19, 0xff, 0xfa, 0x01, 0xe4, 0xce, 0x62,
];

/// Which ATRAC codec a WAVE file carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtracCodec {
    /// ATRAC3 (`0x0270`).
    Atrac3,
    /// ATRAC3+ (extensible, ATRAC3+ GUID).
    Atrac3Plus,
    /// ATRAC9 (extensible, ATRAC9 GUID).
    Atrac9,
}

/// ATRAC3+ configuration word from the `fmt ` tail (big-endian word).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtsConfig {
    /// Raw word.
    pub raw: u16,
    /// Coded frame length: `(bits 0..=9 + 1) * 8`.
    pub frame_bytes: u32,
    /// Channel configuration, bits 10..=12.
    pub channel_config: u8,
    /// Sampling-frequency index, bits 13..=15.
    pub sample_rate_index: u8,
}

impl AtsConfig {
    /// Decode from the stored big-endian word.
    pub fn from_word(raw: u16) -> Self {
        Self {
            raw,
            frame_bytes: (u32::from(raw & 0x03FF) + 1) * 8,
            channel_config: ((raw >> 10) & 0x07) as u8,
            sample_rate_index: ((raw >> 13) & 0x07) as u8,
        }
    }
}

/// `fact` chunk view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FactChunk {
    /// Total PCM samples represented.
    pub total_samples: u32,
    /// Input overlap delay, when present.
    pub input_overlap_delay_samples: Option<u32>,
    /// Encoder delay, when present.
    pub encoder_delay_samples: Option<u32>,
}

/// One `smpl` loop (all fields as stored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleLoop {
    /// Cue point ID.
    pub cue_point_id: u32,
    /// Loop type (0 = forward).
    pub loop_type: u32,
    /// Start sample.
    pub start: u32,
    /// End sample.
    pub end: u32,
    /// Fraction.
    pub fraction: u32,
    /// Play count (0 = infinite).
    pub play_count: u32,
}

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// A parsed ATRAC WAVE file borrowing the input (zero-alloc views).
#[derive(Debug, Clone)]
pub struct AtracWave<'a> {
    raw: &'a [u8],
    codec: AtracCodec,
    channels: u16,
    sample_rate: u32,
    avg_bytes_per_sec: u32,
    block_align: u16,
    bits_per_sample: u16,
    fact: Option<FactChunk>,
    smpl: Option<&'a [u8]>,
    ats: Option<AtsConfig>,
    at9: Option<At9Config>,
    at9_version: Option<u32>,
    atrac3_joint: bool,
    data: &'a [u8],
}

impl<'a> AtracWave<'a> {
    /// Parse a RIFF/WAVE ATRAC file.
    pub fn parse(buf: &'a [u8]) -> Result<Self> {
        if buf.len() < 12 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
            return Err(Error::BadMagic);
        }
        let mut fmt: Option<&'a [u8]> = None;
        let mut data: Option<&'a [u8]> = None;
        let mut fact_raw: Option<&'a [u8]> = None;
        let mut smpl: Option<&'a [u8]> = None;
        let mut pos = 12usize;
        while pos + 8 <= buf.len() {
            let id = &buf[pos..pos + 4];
            let len = u32le(buf, pos + 4) as usize;
            let body = pos + 8;
            if body + len > buf.len() {
                return Err(Error::UnexpectedEof);
            }
            let chunk = &buf[body..body + len];
            match id {
                b"fmt " => fmt = Some(chunk),
                b"data" => {
                    if data.is_some() {
                        return Err(Error::Malformed("second data chunk"));
                    }
                    data = Some(chunk);
                }
                b"fact" => fact_raw = Some(chunk),
                b"smpl" => smpl = Some(chunk),
                _ => {}
            }
            pos = body + len + (len & 1);
        }
        let fmtb = fmt.ok_or(Error::Malformed("no fmt chunk"))?;
        let data = data.ok_or(Error::Malformed("no data chunk"))?;
        if fmtb.len() < 16 {
            return Err(Error::UnexpectedEof);
        }
        let tag = u16le(fmtb, 0);
        let mut ats = None;
        let mut at9 = None;
        let mut at9_version = None;
        let mut atrac3_joint = false;
        let codec = match tag {
            WAVE_FORMAT_ATRAC3 => {
                // Sony ATRAC3 fmt extra data (14 bytes starting at offset 18):
                // offset 24..26 (u16le) = coding_mode (1 = joint stereo)
                if fmtb.len() >= 26 {
                    atrac3_joint = u16le(fmtb, 24) == 1;
                }
                AtracCodec::Atrac3
            }
            WAVE_FORMAT_EXTENSIBLE => {
                if fmtb.len() < 40 {
                    return Err(Error::UnexpectedEof);
                }
                let guid = &fmtb[24..40];
                if guid == ATRAC3PLUS_GUID {
                    if fmtb.len() >= 52 {
                        ats = Some(AtsConfig::from_word(u16::from_be_bytes([
                            fmtb[42], fmtb[43],
                        ])));
                    }
                    AtracCodec::Atrac3Plus
                } else if guid == ATRAC9_GUID {
                    if fmtb.len() >= 52 {
                        at9_version = Some(u32le(fmtb, 40));
                        at9 = Some(At9Config::parse([fmtb[44], fmtb[45], fmtb[46], fmtb[47]])?);
                    }
                    AtracCodec::Atrac9
                } else {
                    return Err(Error::Unsupported("non-ATRAC extensible subtype"));
                }
            }
            _ => return Err(Error::Unsupported("WAVE tag is not ATRAC3/ATRAC3+/ATRAC9")),
        };
        let channels = u16le(fmtb, 2);
        let sample_rate = u32le(fmtb, 4);
        let block_align = u16le(fmtb, 12);
        if channels == 0 || sample_rate == 0 || block_align == 0 {
            return Err(Error::InvalidField {
                what: "fmt channels/rate/align",
                value: 0,
            });
        }
        if data.len() % block_align as usize != 0 {
            return Err(Error::Malformed("data not multiple of block align"));
        }
        // ATRAC9 cross-checks (config-derived fields must agree)
        if let Some(c) = at9 {
            if block_align as u32 != c.superframe_bytes() {
                return Err(Error::Malformed("nBlockAlign disagrees with configData"));
            }
            if sample_rate != c.sample_rate {
                return Err(Error::Malformed("sample rate disagrees with configData"));
            }
            if channels != c.channel_config.channels() as u16 {
                return Err(Error::Malformed("channels disagree with configData"));
            }
        }
        let fact = match fact_raw {
            Some(f) => {
                if f.len() < 4 {
                    return Err(Error::UnexpectedEof);
                }
                Some(FactChunk {
                    total_samples: u32le(f, 0),
                    input_overlap_delay_samples: (f.len() >= 12).then(|| u32le(f, 4)),
                    encoder_delay_samples: (f.len() >= 12).then(|| u32le(f, 8)),
                })
            }
            None => None,
        };
        Ok(Self {
            raw: buf,
            codec,
            channels,
            sample_rate,
            avg_bytes_per_sec: u32le(fmtb, 8),
            block_align,
            bits_per_sample: u16le(fmtb, 14),
            fact,
            smpl,
            ats,
            at9,
            at9_version,
            atrac3_joint: atrac3_joint || (codec == AtracCodec::Atrac3 && channels == 2 && block_align == 192),
            data,
        })
    }

    /// Whole input.
    pub fn raw(&self) -> &'a [u8] {
        self.raw
    }
    /// Codec kind.
    pub fn codec(&self) -> AtracCodec {
        self.codec
    }
    /// Channel count from `fmt `.
    pub fn channels(&self) -> u16 {
        self.channels
    }
    /// Sample rate from `fmt `.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    /// Average bytes/sec from `fmt `.
    pub fn avg_bytes_per_sec(&self) -> u32 {
        self.avg_bytes_per_sec
    }
    /// Block align (frame/superframe bytes).
    pub fn block_align(&self) -> u16 {
        self.block_align
    }
    /// Bits per sample field.
    pub fn bits_per_sample(&self) -> u16 {
        self.bits_per_sample
    }
    /// `fact` chunk, if present.
    pub fn fact(&self) -> Option<FactChunk> {
        self.fact
    }
    /// ATRAC3+ config word, if present.
    pub fn ats_config(&self) -> Option<AtsConfig> {
        self.ats
    }
    /// ATRAC9 config word, if present.
    pub fn at9_config(&self) -> Option<At9Config> {
        self.at9
    }
    /// ATRAC9 version info (1 = plain, 2 = band extension).
    pub fn at9_version(&self) -> Option<u32> {
        self.at9_version
    }
    /// True for ATRAC9 band-extension files.
    pub fn band_extension(&self) -> bool {
        self.at9_version == Some(2)
    }
    /// True for ATRAC3 joint-stereo streams (e.g. LP4).
    pub fn atrac3_joint_stereo(&self) -> bool {
        self.atrac3_joint
    }
    /// Coded payload (`data` chunk body).
    pub fn data(&self) -> &'a [u8] {
        self.data
    }
    /// Number of `block_align`-sized packets.
    pub fn packet_count(&self) -> usize {
        self.data.len() / self.block_align as usize
    }
    /// Iterate coded packets.
    pub fn packets(&self) -> impl ExactSizeIterator<Item = &'a [u8]> + '_ {
        self.data.chunks_exact(self.block_align as usize)
    }
    /// Number of `smpl` loops.
    pub fn loop_count(&self) -> usize {
        match self.smpl {
            Some(s) if s.len() >= 36 => u32le(s, 28) as usize,
            _ => 0,
        }
    }
    /// Decode loop `i` from the borrowed `smpl` view (no allocation).
    pub fn loop_at(&self, i: usize) -> Option<SampleLoop> {
        let s = self.smpl?;
        if s.len() < 36 || i >= self.loop_count() {
            return None;
        }
        let o = 36 + i * 24;
        if o + 24 > s.len() {
            return None;
        }
        Some(SampleLoop {
            cue_point_id: u32le(s, o),
            loop_type: u32le(s, o + 4),
            start: u32le(s, o + 8),
            end: u32le(s, o + 12),
            fraction: u32le(s, o + 16),
            play_count: u32le(s, o + 20),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "alloc")]
    fn build_at9() -> alloc::vec::Vec<u8> {
        let cfg = [0xFE, 0x74, 0x07, 0xF0];
        let mut fmt = alloc::vec::Vec::new();
        fmt.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&48000u32.to_le_bytes());
        fmt.extend_from_slice(&0u32.to_le_bytes());
        fmt.extend_from_slice(&256u16.to_le_bytes());
        fmt.extend_from_slice(&0u16.to_le_bytes());
        fmt.extend_from_slice(&34u16.to_le_bytes());
        fmt.extend_from_slice(&1024u16.to_le_bytes());
        fmt.extend_from_slice(&1u32.to_le_bytes());
        fmt.extend_from_slice(&ATRAC9_GUID);
        fmt.extend_from_slice(&1u32.to_le_bytes());
        fmt.extend_from_slice(&cfg);
        fmt.extend_from_slice(&0u32.to_le_bytes());
        let mut body = alloc::vec::Vec::new();
        body.extend_from_slice(b"WAVE");
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        body.extend_from_slice(&fmt);
        body.extend_from_slice(b"fact");
        body.extend_from_slice(&12u32.to_le_bytes());
        body.extend_from_slice(&1000u32.to_le_bytes());
        body.extend_from_slice(&256u32.to_le_bytes());
        body.extend_from_slice(&256u32.to_le_bytes());
        body.extend_from_slice(b"data");
        body.extend_from_slice(&512u32.to_le_bytes());
        body.extend(alloc::vec![0xABu8; 512]);
        let mut out = alloc::vec::Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn parse_at9_wave() {
        let buf = build_at9();
        let w = AtracWave::parse(&buf).unwrap();
        assert_eq!(w.codec(), AtracCodec::Atrac9);
        assert_eq!(w.packet_count(), 2);
        assert_eq!(w.fact().unwrap().total_samples, 1000);
        assert_eq!(w.at9_config().unwrap().frame_bytes(), 64);
        let mut bad = build_at9();
        bad[0] = b'X';
        assert!(matches!(AtracWave::parse(&bad), Err(Error::BadMagic)));
    }
    #[test]
    fn ats_word() {
        // frame_bytes 344 → (43-1)*8? (raw&0x3FF)=42 → 344
        let a = AtsConfig::from_word(42 | (2 << 10) | (2 << 13));
        assert_eq!(a.frame_bytes, 344);
        assert_eq!(a.channel_config, 2);
    }
}
