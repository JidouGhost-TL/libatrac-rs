//! RIFF/WAVE container parsing for ATRAC3 (`0x0270`), ATRAC3+ and ATRAC9
//! (`0xFFFE` WAVEFORMATEXTENSIBLE), with zero-allocation views for `fact`,
//! `smpl` loop points, [`AtsConfig`], and the ATRAC9 [`At9Config`] header word.
//!
//! Use [`crate::Atrac3Decoder`] or [`crate::Atrac3PlusDecoder`] to decode the
//! ATRAC3 / ATRAC3+ packet streams returned by [`AtracWave::packets`]. ATRAC9
//! containers are parsed for metadata inspection (`codec`, `at9_config`,
//! `packets`, `fact`, `smpl`).

use crate::{Error, Result};

/// ATRAC9 channel layout (from `channel_config_index` in the 4-byte config word).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum At9ChannelConfig {
    /// 1 ch, 1 block.
    Monaural,
    /// 2 ch dual-mono, 2 blocks.
    DualMonaural,
    /// 2 ch joint stereo, 1 block.
    Stereo,
    /// 6 ch (5.1), 4 blocks.
    Ch5_1,
    /// 8 ch (7.1), 5 blocks.
    Ch7_1,
    /// 4 ch, 2 blocks.
    Ch4,
}

impl At9ChannelConfig {
    /// Decode from index `0..=5`.
    pub fn from_index(i: u8) -> Result<Self> {
        Ok(match i {
            0 => Self::Monaural,
            1 => Self::DualMonaural,
            2 => Self::Stereo,
            3 => Self::Ch5_1,
            4 => Self::Ch7_1,
            5 => Self::Ch4,
            _ => {
                return Err(Error::InvalidField {
                    what: "channel_config_index",
                    value: i as u64,
                })
            }
        })
    }

    /// Coded channel count (`1..=8`).
    pub fn channels(self) -> u8 {
        match self {
            Self::Monaural => 1,
            Self::DualMonaural | Self::Stereo => 2,
            Self::Ch4 => 4,
            Self::Ch5_1 => 6,
            Self::Ch7_1 => 8,
        }
    }

    /// Audio blocks per frame.
    pub fn blocks(self) -> u8 {
        match self {
            Self::Monaural | Self::Stereo => 1,
            Self::DualMonaural | Self::Ch4 => 2,
            Self::Ch5_1 => 4,
            Self::Ch7_1 => 5,
        }
    }

    /// Block channel widths summing to [`channels`](Self::channels).
    pub fn block_widths(self) -> &'static [u8] {
        match self {
            Self::Monaural => &[1],
            Self::DualMonaural => &[1, 1],
            Self::Stereo => &[2],
            Self::Ch4 => &[2, 2],
            Self::Ch5_1 => &[2, 1, 1, 2],
            Self::Ch7_1 => &[2, 2, 1, 1, 2],
        }
    }

    /// Human-readable layout name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Monaural => "monaural",
            Self::DualMonaural => "dual monaural",
            Self::Stereo => "stereo",
            Self::Ch5_1 => "5.1ch",
            Self::Ch7_1 => "7.1ch",
            Self::Ch4 => "4ch",
        }
    }
}

/// Decoded 4-byte ATRAC9 `configData` header word (MSB-first bit layout).
///
/// Used for RIFF/WAVE container metadata inspection; currently supports the
/// standard 12/24/48 kHz sampling-rate indices (`1`, `4`, `7`) and 1- or
/// 4-frame superframe indices (`0`, `2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct At9Config {
    /// Raw config bytes.
    pub raw: [u8; 4],
    /// 4-bit sampling-rate index (`bits 23..=20`, currently supporting `1`, `4`, or `7`).
    pub sampling_rate_index: u8,
    /// Sample rate in Hz (`12000`, `24000`, or `48000`).
    pub sample_rate: u32,
    /// PCM samples per frame (`64`, `128`, or `256`).
    pub frame_samples: u16,
    /// Channel-config index (`0..=5`).
    pub channel_config_index: u8,
    /// Channel layout.
    pub channel_config: At9ChannelConfig,
    /// Frame-length index; frame bytes = `index + 1`.
    pub frame_length_index: u16,
    /// Superframe index (`0` or `2`).
    pub super_frame_index: u8,
    /// Frames per superframe (`1` or `4`).
    pub frames_in_superframe: u8,
    /// Reserved bits `(b16, low3)`.
    pub reserved: (u8, u8),
}

impl At9Config {
    /// Parse and validate a raw 4-byte ATRAC9 `configData` word.
    pub fn parse(raw: [u8; 4]) -> Result<Self> {
        let v = u32::from_be_bytes(raw);
        let id = (v >> 24) as u8;
        if id != 0xFE {
            return Err(Error::InvalidField {
                what: "configData atrac9_id",
                value: id as u64,
            });
        }
        let sampling_rate_index = ((v >> 20) & 0xF) as u8;
        let channel_config_index = ((v >> 17) & 0x7) as u8;
        let frame_length_index = ((v >> 5) & 0x7FF) as u16;
        let super_frame_index = ((v >> 3) & 0x3) as u8;
        let (sample_rate, frame_samples) = match sampling_rate_index {
            1 => (12000, 64),
            4 => (24000, 128),
            7 => (48000, 256),
            _ => {
                return Err(Error::Unsupported(
                    "ATRAC9 sampling_rate_index (only 1, 4, 7)",
                ))
            }
        };
        let frames_in_superframe = match super_frame_index {
            0 => 1,
            2 => 4,
            _ => return Err(Error::Unsupported("ATRAC9 super_frame_index (only 0, 2)")),
        };
        Ok(Self {
            raw,
            sampling_rate_index,
            sample_rate,
            frame_samples,
            channel_config_index,
            channel_config: At9ChannelConfig::from_index(channel_config_index)?,
            frame_length_index,
            super_frame_index,
            frames_in_superframe,
            reserved: (((v >> 16) & 1) as u8, (v & 0x7) as u8),
        })
    }

    /// Bytes per coded frame.
    pub fn frame_bytes(self) -> u32 {
        self.frame_length_index as u32 + 1
    }

    /// Bytes per superframe.
    pub fn superframe_bytes(self) -> u32 {
        self.frame_bytes() * self.frames_in_superframe as u32
    }

    /// PCM samples per superframe per channel.
    pub fn superframe_samples(self) -> u32 {
        self.frame_samples as u32 * self.frames_in_superframe as u32
    }
}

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
        let riff_size = u32le(buf, 4) as usize;
        if riff_size < 4 {
            return Err(Error::Malformed("RIFF payload size too small"));
        }
        let riff_end = 8usize
            .checked_add(riff_size)
            .map_or(buf.len(), |end| end.min(buf.len()));
        let mut fmt: Option<&'a [u8]> = None;
        let mut data: Option<&'a [u8]> = None;
        let mut fact_raw: Option<&'a [u8]> = None;
        let mut smpl: Option<&'a [u8]> = None;
        let mut pos = 12usize;
        while pos + 8 <= riff_end {
            let id = &buf[pos..pos + 4];
            let len = u32le(buf, pos + 4) as usize;
            let body = pos + 8;
            let end = body.checked_add(len).ok_or(Error::UnexpectedEof)?;
            if end > riff_end {
                return Err(Error::UnexpectedEof);
            }
            let chunk = &buf[body..end];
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
            pos = match end.checked_add(len & 1) {
                Some(next) => next,
                None => break,
            };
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
    /// Number of `smpl` loops (capped to complete 24-byte loop records present).
    pub fn loop_count(&self) -> usize {
        match self.smpl {
            Some(s) if s.len() >= 36 => {
                let declared = u32le(s, 28) as usize;
                let max_available = s.len().saturating_sub(36) / 24;
                declared.min(max_available)
            }
            _ => 0,
        }
    }
    /// Decode loop `i` from the borrowed `smpl` view (no allocation).
    pub fn loop_at(&self, i: usize) -> Option<SampleLoop> {
        let s = self.smpl?;
        if s.len() < 36 || i >= self.loop_count() {
            return None;
        }
        let o = i.checked_mul(24).and_then(|v| v.checked_add(36))?;
        let end = o.checked_add(24)?;
        if end > s.len() {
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
        // frame_bytes 344 → (raw&0x3FF)=42 → (42+1)*8 = 344
        let a = AtsConfig::from_word(42 | (2 << 10) | (2 << 13));
        assert_eq!(a.frame_bytes, 344);
        assert_eq!(a.channel_config, 2);
    }

    #[test]
    fn at9_config_parse_and_reject() {
        let c = At9Config::parse([0xFE, 0x74, 0x07, 0xF0]).unwrap();
        assert_eq!(c.sample_rate, 48000);
        assert_eq!(c.frame_samples, 256);
        assert_eq!(c.channel_config, At9ChannelConfig::Stereo);
        assert_eq!(c.frame_bytes(), 64);
        assert_eq!(c.superframe_bytes(), 256);
        assert_eq!(c.superframe_samples(), 1024);
        assert!(At9Config::parse([0xFE, 0x04, 0x07, 0xF0]).is_err());
        assert!(At9Config::parse([0xFE, 0xF4, 0x07, 0xF0]).is_err()); // bit 23 set -> sr_idx=15
        assert!(At9Config::parse([0xFF, 0x74, 0x07, 0xF0]).is_err());
        assert!(At9Config::parse([0xFE, 0x74, 0x07, 0xF8]).is_err());
        assert_eq!(At9ChannelConfig::Ch7_1.channels(), 8);
        assert_eq!(At9ChannelConfig::Ch5_1.block_widths(), &[2, 1, 1, 2]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn riff_size_bounds_and_smpl_loop_count_cap() {
        // Trailing garbage after declared RIFF size must be ignored
        let mut with_trailing = build_at9();
        with_trailing.extend_from_slice(b"data\xFF\xFF\xFF\x7Fgarbage");
        let w = AtracWave::parse(&with_trailing).unwrap();
        assert_eq!(w.packet_count(), 2);

        // RIFF payload size < 4 must be rejected
        let mut bad_riff = build_at9();
        bad_riff[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert!(matches!(
            AtracWave::parse(&bad_riff),
            Err(Error::Malformed(_))
        ));

        // smpl chunk declaring u32::MAX loops with only 1 loop record present -> capped to 1
        let mut smpl_body = alloc::vec![0u8; 36 + 24];
        smpl_body[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        smpl_body[36 + 8..36 + 12].copy_from_slice(&123u32.to_le_bytes()); // start
        smpl_body[36 + 12..36 + 16].copy_from_slice(&456u32.to_le_bytes()); // end

        let mut wav = build_at9();
        wav.extend_from_slice(b"smpl");
        wav.extend_from_slice(&(smpl_body.len() as u32).to_le_bytes());
        wav.extend_from_slice(&smpl_body);
        let new_riff_size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&new_riff_size.to_le_bytes());

        let w = AtracWave::parse(&wav).unwrap();
        assert_eq!(w.loop_count(), 1);
        let lp = w.loop_at(0).unwrap();
        assert_eq!(lp.start, 123);
        assert_eq!(lp.end, 456);
        assert!(w.loop_at(1).is_none());
    }
}
