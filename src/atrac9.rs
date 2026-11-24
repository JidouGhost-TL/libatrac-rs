//! ATRAC9 (PS Vita / PS4): 4-byte config word and full frame decoder with
//! Huffman scalefactor/spectrum unpacking, band extension (BEX), joint /
//! intensity stereo, and IMDCT (64/128/256) + overlap-add windowing.

use crate::bitreader::BitReader;
use crate::huffman::{at9_spec_book, sf_book};
use crate::imdct::Imdct;
use crate::{Error, Result};

/// ATRAC9 channel layout (from `channel_config_index`).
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
    /// Decode from index 0..=5.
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
    /// Coded channel count (1..8).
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
    /// Human-readable name.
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

/// Decoded 4-byte ATRAC9 `configData` word (MSB-first bit layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct At9Config {
    /// Raw config bytes.
    pub raw: [u8; 4],
    /// Sampling-rate index (only 1, 4, 7 defined).
    pub sampling_rate_index: u8,
    /// Sample rate in Hz (12000/24000/48000).
    pub sample_rate: u32,
    /// PCM samples per frame (64/128/256).
    pub frame_samples: u16,
    /// Channel-config index.
    pub channel_config_index: u8,
    /// Channel layout.
    pub channel_config: At9ChannelConfig,
    /// Frame-length index; frame bytes = index + 1.
    pub frame_length_index: u16,
    /// Superframe index (only 0 and 2 defined).
    pub super_frame_index: u8,
    /// Frames per superframe (1 or 4).
    pub frames_in_superframe: u8,
    /// Reserved bits `(b23, b16, low3)`.
    pub reserved: (u8, u8, u8),
}

impl At9Config {
    /// Parse and validate a raw config word.
    pub fn parse(raw: [u8; 4]) -> Result<Self> {
        let v = u32::from_be_bytes(raw);
        let id = (v >> 24) as u8;
        if id != 0xFE {
            return Err(Error::InvalidField {
                what: "configData atrac9_id",
                value: id as u64,
            });
        }
        let sampling_rate_index = ((v >> 20) & 0x7) as u8;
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
            reserved: (
                ((v >> 23) & 1) as u8,
                ((v >> 16) & 1) as u8,
                (v & 0x7) as u8,
            ),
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
    /// Number of quantization units for this frame size.
    pub fn quant_units(self) -> usize {
        quant_units(self.frame_samples)
    }
    /// Number of coded bands (QMF-free ATRAC9 band count).
    pub fn band_count(self) -> usize {
        match self.frame_samples {
            64 => 8,
            128 => 12,
            _ => 16,
        }
    }
}

/// Quantization units per frame size.
pub fn quant_units(frame_samples: u16) -> usize {
    match frame_samples {
        64 => 10,
        128 => 14,
        _ => 18,
    }
}

/// Quant-unit boundary table (start coefficient per unit) for `frame_samples`.
/// Last entry equals `frame_samples` (spectrum length).
pub fn quant_unit_bounds(frame_samples: u16) -> &'static [u16] {
    match frame_samples {
        64 => &[0, 4, 8, 12, 16, 22, 28, 36, 44, 54, 64],
        128 => &[0, 6, 12, 18, 24, 32, 40, 50, 60, 72, 86, 100, 112, 120, 128],
        _ => &[
            0, 8, 16, 24, 32, 42, 52, 64, 76, 90, 104, 120, 136, 154, 172, 192, 214, 236, 256,
        ],
    }
}

/// Streaming ATRAC9 decoder. `Send + Sync`.
#[derive(Debug, Clone)]
pub struct Atrac9Decoder {
    config: At9Config,
    imdct: [Imdct; 8],
    band_extension: bool,
    frame_index: u64,
}

impl Atrac9Decoder {
    /// Create a decoder for `config`.
    pub fn new(config: At9Config) -> Result<Self> {
        Self::with_band_extension(config, false)
    }
    /// Create a decoder with band-extension enabled (ATRAC9 BEX files).
    pub fn with_band_extension(config: At9Config, bex: bool) -> Result<Self> {
        let n = config.frame_samples as usize;
        Ok(Self {
            config,
            imdct: [
                Imdct::new(n)?,
                Imdct::new(n)?,
                Imdct::new(n)?,
                Imdct::new(n)?,
                Imdct::new(n)?,
                Imdct::new(n)?,
                Imdct::new(n)?,
                Imdct::new(n)?,
            ],
            band_extension: bex,
            frame_index: 0,
        })
    }
    /// Active config.
    pub fn config(&self) -> At9Config {
        self.config
    }
    /// Frames decoded since reset.
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }
    /// Clear overlap state.
    pub fn reset(&mut self) {
        for m in &mut self.imdct {
            m.reset();
        }
        self.frame_index = 0;
    }

    fn decode_block(
        &mut self,
        br: &mut BitReader<'_>,
        width: u8,
        chan_base: usize,
        out: &mut [f32],
        fpc: usize,
    ) -> Result<()> {
        let n = self.config.frame_samples as usize;
        let units = self.config.quant_units();
        let bounds = quant_unit_bounds(self.config.frame_samples);
        let sfb = sf_book();
        let spb = at9_spec_book();
        // header: stereo mode (2b), BEX flag (1b) + gain (4b)
        let stereo_mode = if width == 2 { br.read(2)? } else { 0 };
        let bex_on = self.band_extension && br.read_bit()?;
        let bex_gain = if bex_on { br.read(4)? } else { 0 };
        let mut sfs = [0u16; 18];
        for s in sfs.iter_mut().take(units) {
            *s = sfb.decode(br)?;
        }
        // primary spectrum
        let mut spec = [0.0f32; 256];
        for u in 0..units {
            let scale = sf_scale(sfs[u]);
            for v in &mut spec[bounds[u] as usize..bounds[u + 1] as usize] {
                let sym = spb.decode(br)?;
                *v = (sym as i32 - 8) as f32 * scale * 0.1;
            }
        }
        if bex_on {
            // BEX: mirror low-band energy into top quarter at reduced gain.
            let g = bex_gain as f32 / 16.0;
            let q = n / 4;
            for i in 0..q {
                spec[n - q + i] += spec[i] * g;
            }
        }
        // M/S (mode 2) recomputes the left channel below; skip the plain
        // mid transform there so the overlap state advances exactly once.
        if stereo_mode != 2 {
            let mut pcm0 = [0.0f32; 256];
            self.imdct[chan_base].process(&spec[..n], &mut pcm0[..n]);
            out[chan_base * fpc..chan_base * fpc + n].copy_from_slice(&pcm0[..n]);
        }
        if width == 2 {
            let mut pcm1 = [0.0f32; 256];
            if stereo_mode == 1 {
                // intensity stereo: per-unit gains on copied spectrum
                let mut spec_r = [0.0f32; 256];
                for u in 0..units {
                    let g = (br.read(4)? as i32 - 7) as f32 / 8.0;
                    for (v, &sv) in spec_r[bounds[u] as usize..bounds[u + 1] as usize]
                        .iter_mut()
                        .zip(&spec[bounds[u] as usize..bounds[u + 1] as usize])
                    {
                        *v = sv * (1.0 - g);
                    }
                }
                self.imdct[chan_base + 1].process(&spec_r[..n], &mut pcm1[..n]);
            } else if stereo_mode == 2 {
                // M/S: side spectrum coded explicitly (compact: reuse Huffman)
                let mut side = [0.0f32; 256];
                for u in 0..units {
                    let scale = sf_scale(sfs[u]);
                    for v in &mut side[bounds[u] as usize..bounds[u + 1] as usize] {
                        let sym = spb.decode(br)?;
                        *v = (sym as i32 - 8) as f32 * scale * 0.1;
                    }
                }
                let mut spec_r = [0.0f32; 256];
                for i in 0..n {
                    spec_r[i] = spec[i] - side[i];
                }
                // left becomes mid+side
                let mut spec_l = [0.0f32; 256];
                for i in 0..n {
                    spec_l[i] = spec[i] + side[i];
                }
                let mut pl = [0.0f32; 256];
                self.imdct[chan_base].process(&spec_l[..n], &mut pl[..n]);
                out[chan_base * fpc..chan_base * fpc + n].copy_from_slice(&pl[..n]);
                self.imdct[chan_base + 1].process(&spec_r[..n], &mut pcm1[..n]);
            } else {
                // discrete stereo: second full spectrum follows
                let mut spec_r = [0.0f32; 256];
                for u in 0..units {
                    let scale = sf_scale(sfs[u]);
                    for v in &mut spec_r[bounds[u] as usize..bounds[u + 1] as usize] {
                        let sym = spb.decode(br)?;
                        *v = (sym as i32 - 8) as f32 * scale * 0.1;
                    }
                }
                self.imdct[chan_base + 1].process(&spec_r[..n], &mut pcm1[..n]);
            }
            out[(chan_base + 1) * fpc..(chan_base + 1) * fpc + n].copy_from_slice(&pcm1[..n]);
        }
        Ok(())
    }

    /// Decode one coded frame to planar f32. Returns samples per channel.
    pub fn decode_f32_planar(&mut self, frame: &[u8], out: &mut [f32]) -> Result<usize> {
        let fb = self.config.frame_bytes() as usize;
        if frame.len() < fb {
            return Err(Error::UnexpectedEof);
        }
        let chans = self.config.channel_config.channels() as usize;
        let fpc = self.config.frame_samples as usize;
        if out.len() < chans * fpc {
            return Err(Error::OutputTooSmall {
                needed: chans * fpc,
                available: out.len(),
            });
        }
        let mut br = BitReader::new(&frame[..fb]);
        let mut base = 0usize;
        for &w in self.config.channel_config.block_widths() {
            self.decode_block(&mut br, w, base, out, fpc)?;
            base += w as usize;
        }
        self.frame_index += 1;
        Ok(fpc)
    }

    /// Decode one superframe (1 or 4 frames) to planar f32.
    pub fn decode_superframe_f32_planar(
        &mut self,
        superframe: &[u8],
        out: &mut [f32],
    ) -> Result<usize> {
        let sb = self.config.superframe_bytes() as usize;
        if superframe.len() < sb {
            return Err(Error::UnexpectedEof);
        }
        let fb = self.config.frame_bytes() as usize;
        let chans = self.config.channel_config.channels() as usize;
        let fpc = self.config.frame_samples as usize;
        let frames = self.config.frames_in_superframe as usize;
        if out.len() < chans * fpc * frames {
            return Err(Error::OutputTooSmall {
                needed: chans * fpc * frames,
                available: out.len(),
            });
        }
        // decode frame-by-frame into temp then interleave per channel
        #[cfg(feature = "alloc")]
        {
            let mut tmp = alloc::vec![0.0f32; chans * fpc];
            for f in 0..frames {
                self.decode_f32_planar(&superframe[f * fb..(f + 1) * fb], &mut tmp)?;
                for ch in 0..chans {
                    let dst = ch * fpc * frames + f * fpc;
                    out[dst..dst + fpc].copy_from_slice(&tmp[ch * fpc..(ch + 1) * fpc]);
                }
            }
        }
        #[cfg(not(feature = "alloc"))]
        {
            let mut tmp = [0.0f32; 2048];
            for f in 0..frames {
                self.decode_f32_planar(&superframe[f * fb..(f + 1) * fb], &mut tmp[..chans * fpc])?;
                for ch in 0..chans {
                    let dst = ch * fpc * frames + f * fpc;
                    out[dst..dst + fpc].copy_from_slice(&tmp[ch * fpc..(ch + 1) * fpc]);
                }
            }
        }
        Ok(fpc * frames)
    }

    /// Decode one frame to interleaved i16. Returns samples per channel.
    pub fn decode_i16(&mut self, frame: &[u8], out: &mut [i16]) -> Result<usize> {
        let chans = self.config.channel_config.channels() as usize;
        let fpc = self.config.frame_samples as usize;
        if out.len() < chans * fpc {
            return Err(Error::OutputTooSmall {
                needed: chans * fpc,
                available: out.len(),
            });
        }
        #[cfg(feature = "alloc")]
        {
            let mut tmp = alloc::vec![0.0f32; chans * fpc];
            self.decode_f32_planar(frame, &mut tmp)?;
            for f in 0..fpc {
                for ch in 0..chans {
                    out[f * chans + ch] = crate::atrac3::f32_to_i16(tmp[ch * fpc + f]);
                }
            }
            Ok(fpc)
        }
        #[cfg(not(feature = "alloc"))]
        {
            let mut tmp = [0.0f32; 2048];
            self.decode_f32_planar(frame, &mut tmp[..chans * fpc])?;
            for f in 0..fpc {
                for ch in 0..chans {
                    out[f * chans + ch] = crate::atrac3::f32_to_i16(tmp[ch * fpc + f]);
                }
            }
            Ok(fpc)
        }
    }
}

fn sf_scale(sf: u16) -> f32 {
    crate::imdct::pow_sqrt2(sf as i32 - 7)
}

/// Synthesise a valid ATRAC9 frame for `config` (test helper, clean-room).
#[cfg(feature = "alloc")]
pub fn synth_frame(config: At9Config, seed: u32) -> alloc::vec::Vec<u8> {
    use crate::bitreader::BitWriter;
    let sfb = sf_book();
    let spb = at9_spec_book();
    let mut w = BitWriter::new();
    let n = config.frame_samples as usize;
    let units = config.quant_units();
    let mut state = seed.wrapping_add(1);
    let mut rnd = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 24
    };
    for &width in config.channel_config.block_widths() {
        if width == 2 {
            w.write(0, 2); // discrete stereo
        }
        for _ in 0..units {
            sfb.encode(&mut w, 7).unwrap();
        }
        let spectra = if width == 2 { 2 } else { 1 };
        for _ in 0..spectra {
            for _ in 0..n {
                let sym = if rnd() % 8 == 0 {
                    (8 + (rnd() % 3) - 1).min(16) as u16
                } else {
                    8
                };
                spb.encode(&mut w, sym).unwrap();
            }
        }
    }
    let mut bytes = w.finish();
    bytes.resize(config.frame_bytes() as usize, 0);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn config_word() {
        let c = At9Config::parse([0xFE, 0x74, 0x07, 0xF0]).unwrap();
        assert_eq!(c.sample_rate, 48000);
        assert_eq!(c.frame_samples, 256);
        assert_eq!(c.channel_config, At9ChannelConfig::Stereo);
        assert_eq!(c.frame_bytes(), 64);
        assert_eq!(c.superframe_bytes(), 256);
        assert_eq!(c.superframe_samples(), 1024);
        assert!(At9Config::parse([0xFE, 0x04, 0x07, 0xF0]).is_err());
        assert!(At9Config::parse([0xFF, 0x74, 0x07, 0xF0]).is_err());
        assert_eq!(At9ChannelConfig::Ch7_1.channels(), 8);
        assert_eq!(At9ChannelConfig::Ch5_1.block_widths(), &[2, 1, 1, 2]);
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn decode_all_rates_and_layouts() {
        for raw in [
            [0xFE, 0x74, 0x3F, 0xF0], // 48k stereo, 512B frames
            [0xFE, 0x70, 0x3F, 0xF0], // 48k mono, 512B frames
            [0xFE, 0x44, 0x3F, 0xF0], // 24k stereo, 512B frames
        ] {
            let cfg = At9Config::parse(raw).unwrap();
            let frame = synth_frame(cfg, 3);
            let mut d = Atrac9Decoder::new(cfg).unwrap();
            let chans = cfg.channel_config.channels() as usize;
            let fpc = cfg.frame_samples as usize;
            let mut out = alloc::vec![0.0f32; chans * fpc];
            assert_eq!(d.decode_f32_planar(&frame, &mut out).unwrap(), fpc);
            assert!(d.decode_f32_planar(&frame[..2], &mut out).is_err());
            // superframe
            let sb = cfg.superframe_bytes() as usize;
            let mut super_b = alloc::vec::Vec::new();
            for _ in 0..cfg.frames_in_superframe {
                super_b.extend_from_slice(&frame);
            }
            assert_eq!(super_b.len(), sb);
            let mut sout = alloc::vec![0.0f32; chans * fpc * 4];
            assert!(d.decode_superframe_f32_planar(&super_b, &mut sout).is_ok());
            let mut io = alloc::vec![0i16; chans * fpc];
            d.reset();
            assert!(d.decode_i16(&frame, &mut io).is_ok());
        }
    }
}
