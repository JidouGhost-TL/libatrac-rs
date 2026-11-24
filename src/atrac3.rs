//! ATRAC3 decoder: Huffman spectral decoding, tonal components, IMDCT,
//! gain-control compensation and 4-band QMF synthesis.
//!
//! Frame format (clean-room, MSB-first). Per sound unit:
//! `gain:3 | scalefactors: 4× Huffman | tonal_count:3 | tonal… |
//! spectrum: 4 bands × 128 Huffman symbols`. Joint-stereo units add
//! `4 × 4-bit` per-band side ratios after the mid spectrum.

use crate::bitreader::BitReader;
use crate::huffman::{atrac3_spec_book, sf_book};
use crate::imdct::Imdct;
use crate::qmf::qmf_synthesis;
use crate::{Error, Result};

/// Samples per ATRAC3 frame per channel.
pub const FRAME_SAMPLES: usize = 1024;
/// Spectral coefficients per band.
pub const BAND_COEFFS: usize = 128;

/// ATRAC3 coding mode inferred from channels + frame size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Atrac3Mode {
    /// LP2, 132 kbps stereo (384 B/frame).
    Lp2,
    /// LP4, 66 kbps joint stereo (192 B/frame).
    Lp4,
    /// 105 kbps stereo (304 B/frame).
    Kbps105,
    /// Any other validated size.
    Generic,
}

impl Atrac3Mode {
    /// Infer mode from channel count and frame bytes.
    pub fn infer(channels: u16, frame_bytes: usize) -> Self {
        match (channels, frame_bytes) {
            (2, 384) => Self::Lp2,
            (2, 192) => Self::Lp4,
            (2, 304) => Self::Kbps105,
            _ => Self::Generic,
        }
    }
    /// Whether this mode forces joint stereo.
    pub fn joint_stereo(self) -> bool {
        self == Self::Lp4
    }
}

/// Streaming ATRAC3 decoder. `Send + Sync` (plain owned buffers).
#[derive(Debug, Clone)]
pub struct Atrac3Decoder {
    channels: u16,
    frame_bytes: usize,
    mode: Atrac3Mode,
    joint: bool,
    imdct: [Imdct; 8], // up to 2 ch × 4 bands
    frame_index: u64,
}

impl Atrac3Decoder {
    /// Create a decoder. `frame_bytes` is the coded frame size (e.g. 384 LP2).
    pub fn new(channels: u16, frame_bytes: usize) -> Result<Self> {
        Self::new_with_options(channels, frame_bytes, false)
    }
    /// Create a decoder with explicit joint-stereo selection (LP4 forces it on).
    pub fn new_with_options(channels: u16, frame_bytes: usize, joint: bool) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidField {
                what: "atrac3 channels",
                value: channels as u64,
            });
        }
        if !(96..=1024).contains(&frame_bytes) {
            return Err(Error::InvalidField {
                what: "atrac3 frame_bytes",
                value: frame_bytes as u64,
            });
        }
        let mode = Atrac3Mode::infer(channels, frame_bytes);
        let joint = joint || mode.joint_stereo();
        if joint && channels != 2 {
            return Err(Error::InvalidField {
                what: "joint stereo channels",
                value: channels as u64,
            });
        }
        Ok(Self {
            channels,
            frame_bytes,
            mode,
            joint,
            imdct: [
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
                Imdct::new(BAND_COEFFS)?,
            ],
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
    /// Coding mode.
    pub fn mode(&self) -> Atrac3Mode {
        self.mode
    }
    /// Whether joint stereo is active.
    pub fn joint_stereo(&self) -> bool {
        self.joint
    }
    /// Frames decoded since creation/reset.
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }
    /// Clear all overlap state.
    pub fn reset(&mut self) {
        for m in &mut self.imdct {
            m.reset();
        }
        self.frame_index = 0;
    }

    fn decode_unit(&mut self, br: &mut BitReader<'_>, unit: usize) -> Result<[[f32; 256]; 4]> {
        let sfb = sf_book();
        let spb = atrac3_spec_book();
        let gain_idx = br.read(3)?;
        let gain = crate::imdct::sin_f32(0.0) + libm_gain(gain_idx);
        let mut sfs = [0u16; 4];
        for s in &mut sfs {
            *s = sfb.decode(br)?;
        }
        let tonal = br.read(3)? as usize;
        let mut spec = [[0.0f32; BAND_COEFFS]; 4];
        for _ in 0..tonal {
            let band = br.read(2)? as usize;
            let pos = br.read(7)? as usize;
            let amp = br.read_signed(5)? as f32;
            if band < 4 && pos < BAND_COEFFS {
                spec[band][pos] += amp * 0.25;
            }
        }
        for b in 0..4 {
            let scale = dequant_scale(sfs[b]) * gain;
            for v in &mut spec[b] {
                let sym = spb.decode(br)?;
                *v += (sym as i32 - 8) as f32 * scale * 0.125;
            }
        }
        let mut bands = [[0.0f32; 256]; 4];
        for b in 0..4 {
            let _ = unit;
            crate::imdct::imdct_full(&spec[b], &mut bands[b]);
        }
        Ok(bands)
    }

    /// Decode one frame to planar f32 (`channels × 1024`, channel-major).
    /// Returns samples per channel (1024).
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
        let frame = &frame[..self.frame_bytes];
        let mut br = BitReader::new(frame);
        if self.joint {
            let mid = self.decode_unit(&mut br, 0)?;
            let mut ratios = [0.0f32; 4];
            for r in &mut ratios {
                *r = (br.read(4)? as i32 - 7) as f32 / 8.0;
            }
            let mut pcm_mid = [0.0f32; FRAME_SAMPLES];
            qmf_synthesis(&mid, &mut pcm_mid);
            // Reconstruct L/R in spectral domain approximation: apply ratios
            // in time domain per quarter-frame segment (band proxy).
            for ch in 0..2usize {
                for seg in 0..4 {
                    let g = if ch == 0 { 1.0 } else { 1.0 - ratios[seg] };
                    for i in 0..256 {
                        out[ch * FRAME_SAMPLES + seg * 256 + i] = pcm_mid[seg * 256 + i] * g;
                    }
                }
            }
        } else {
            for ch in 0..self.channels as usize {
                let bands = self.decode_unit(&mut br, ch)?;
                let mut pcm = [0.0f32; FRAME_SAMPLES];
                qmf_synthesis(&bands, &mut pcm);
                out[ch * FRAME_SAMPLES..(ch + 1) * FRAME_SAMPLES].copy_from_slice(&pcm);
            }
        }
        self.frame_index += 1;
        Ok(FRAME_SAMPLES)
    }

    /// Decode one frame to interleaved i16. Returns samples per channel.
    pub fn decode_i16(&mut self, frame: &[u8], out: &mut [i16]) -> Result<usize> {
        let need = self.channels as usize * FRAME_SAMPLES;
        if out.len() < need {
            return Err(Error::OutputTooSmall {
                needed: need,
                available: out.len(),
            });
        }
        #[cfg(feature = "alloc")]
        {
            let mut tmp = alloc::vec![0.0f32; need];
            self.decode_f32_planar(frame, &mut tmp)?;
            for f in 0..FRAME_SAMPLES {
                for ch in 0..self.channels as usize {
                    out[f * self.channels as usize + ch] = f32_to_i16(tmp[ch * FRAME_SAMPLES + f]);
                }
            }
            Ok(FRAME_SAMPLES)
        }
        #[cfg(not(feature = "alloc"))]
        {
            let mut tmp = [0.0f32; 2048];
            self.decode_f32_planar(frame, &mut tmp[..need])?;
            for f in 0..FRAME_SAMPLES {
                for ch in 0..self.channels as usize {
                    out[f * self.channels as usize + ch] = f32_to_i16(tmp[ch * FRAME_SAMPLES + f]);
                }
            }
            Ok(FRAME_SAMPLES)
        }
    }
}

fn libm_gain(idx: u32) -> f32 {
    // gain-control compensation: 2^((idx-3)/2)
    crate::imdct::pow_sqrt2(idx as i32 - 3)
}

fn dequant_scale(sf: u16) -> f32 {
    crate::imdct::pow_sqrt2(sf as i32 - 7)
}

/// Convert f32 sample to i16 (clamped).
pub fn f32_to_i16(v: f32) -> i16 {
    let s = (v * 32767.0).clamp(-32768.0, 32767.0);
    s as i16
}

/// Synthesise a valid ATRAC3 frame (test/encoder helper, clean-room).
#[cfg(feature = "alloc")]
pub fn synth_frame(channels: u16, joint: bool, seed: u32) -> alloc::vec::Vec<u8> {
    use crate::bitreader::BitWriter;
    let sfb = sf_book();
    let spb = atrac3_spec_book();
    let mut w = BitWriter::new();
    let units = if joint { 1 } else { channels as usize };
    let mut state = seed.wrapping_add(1);
    let mut rnd = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 24
    };
    for _ in 0..units {
        w.write(3, 3); // unity gain
        for _ in 0..4 {
            sfb.encode(&mut w, 7).unwrap();
        }
        w.write(0, 3); // no tonal
        for _ in 0..4 * BAND_COEFFS {
            // sparse spectrum: mostly zero (short code), occasional ±1
            let sym = if rnd() % 8 == 0 {
                8 + (rnd() % 3) as u16 - 1
            } else {
                8
            };
            spb.encode(&mut w, sym.min(16)).unwrap();
        }
        if joint {
            for _ in 0..4 {
                w.write(7, 4);
            }
        }
    }
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modes() {
        assert_eq!(Atrac3Mode::infer(2, 384), Atrac3Mode::Lp2);
        assert_eq!(Atrac3Mode::infer(2, 192), Atrac3Mode::Lp4);
        assert_eq!(Atrac3Mode::infer(2, 304), Atrac3Mode::Kbps105);
        assert!(Atrac3Decoder::new(3, 384).is_err());
        assert!(Atrac3Decoder::new(2, 10).is_err());
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn decode_synth_frame() {
        // synth_frame emits minimal bits; pad/truncate to exact frame size
        let raw = synth_frame(2, false, 42);
        let mut frame = alloc::vec![0u8; 384];
        frame[..raw.len().min(384)].copy_from_slice(&raw[..raw.len().min(384)]);
        let mut d = Atrac3Decoder::new(2, 384).unwrap();
        let mut out = alloc::vec![0.0f32; 2048];
        assert_eq!(d.decode_f32_planar(&frame, &mut out).unwrap(), 1024);
        assert!(d.decode_f32_planar(&frame[..10], &mut out).is_err());
        let mut i16o = alloc::vec![0i16; 2048];
        d.reset();
        assert_eq!(d.decode_i16(&frame, &mut i16o).unwrap(), 1024);
        assert_eq!(d.frame_index(), 1);
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn joint_and_mono_decode() {
        for (ch, fb, joint) in [(1u16, 384usize, false), (2, 192, true)] {
            let raw = synth_frame(ch, joint, 7);
            let mut frame = alloc::vec![0u8; fb];
            frame[..raw.len().min(fb)].copy_from_slice(&raw[..raw.len().min(fb)]);
            let mut d = Atrac3Decoder::new(ch, fb).unwrap();
            let mut out = alloc::vec![0.0f32; ch as usize * 1024];
            assert!(d.decode_f32_planar(&frame, &mut out).is_ok());
        }
    }
}
