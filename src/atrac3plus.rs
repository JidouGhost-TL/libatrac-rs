//! Sony ATRAC3+ (16-band, 2048 samples/frame) pure-Rust decoder.
//!
//! Decodes mono and stereo Sony ATRAC3+ channel units including quantization-unit
//! word lengths, scale-factor indices, canonical Huffman spectral decoding
//! across all 112 Sony codebooks, power compensation / noise dithering,
//! joint-stereo subband swapping & sign inversion, GHA tonal sine-wave
//! synthesis, 128-point IMDCT with dual sine/steep windowing, gain control
//! interpolation, and 16-band IPQF synthesis.

use crate::atrac3::f32_to_i16;
use crate::atrac3plus_dsp::{
    gain_compensation, generate_tones, imdct_subband, ipqf_synthesize, power_compensation,
    ChannelUnitState, GainInfo, WaveSynthParams, WavesData, POWER_COMP_OFF,
};
use crate::atrac3plus_tables::{
    CT_RESTRICTED_TO_FULL, CT_VLCS, GAIN_VLCS, MANT_TAB, QU_NUM_TO_SEG, QU_TO_SUBBAND_TAB,
    SF_SHAPES, SF_TAB, SF_VLCS, SF_WEIGHTS, SPEC_TABS, SPEC_VLCS, SUBBAND_TO_NUM_POWGRPS,
    TONE_VLCS, WL_SHAPES, WL_VLCS, WL_WEIGHTS,
};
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

/// Mapping from quantization unit index (`0..32`) to PQF subband index (`0..16`).
pub const QU_TO_SUBBAND: [u8; 32] = QU_TO_SUBBAND_TAB;

/// Spectral coefficient start offsets for each quantization unit (`0..=32`, total 2048).
pub const QU_TO_SPEC_POS: [u16; 33] = [
    0, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 512, 576,
    640, 704, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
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
    /// Number of active PQF subbands (`1..=16`, or `0` for terminator/extension).
    pub num_coded_subbands: u8,
    /// True if the channel unit is muted (all-zero residual spectrum).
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

#[inline]
fn sign_extend(val: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (val << shift) >> shift
}

#[inline]
fn ilog2(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        31 - x.leading_zeros()
    }
}

fn read_subband_flags(br: &mut BitReader<'_>, out: &mut [u8], num_flags: usize) -> Result<bool> {
    out[..num_flags].fill(0);
    let any = br.read_bit()?;
    if any {
        if br.read_bit()? {
            for slot in out.iter_mut().take(num_flags) {
                *slot = br.read(1)? as u8;
            }
        } else {
            out[..num_flags].fill(1);
        }
    }
    Ok(any)
}

fn read_num_coded_units(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
) -> Result<()> {
    let fill_mode = br.read(2)? as u8;
    ctx.channels[ch_num].fill_mode = fill_mode;
    if fill_mode == 0 {
        ctx.channels[ch_num].num_coded_vals = ctx.num_quant_units;
    } else {
        let n = br.read(5)? as usize;
        if n > ctx.num_quant_units {
            return Err(Error::InvalidField {
                what: "atrac3+ num_coded_vals",
                value: n as u64,
            });
        }
        ctx.channels[ch_num].num_coded_vals = n;
        if fill_mode == 3 {
            ctx.channels[ch_num].split_point = br.read(2)? as usize + (ch_num << 1) + 1;
        }
    }
    Ok(())
}

fn unpack_vq_shape(start_val: i32, shape_vec: &[i8; 9], dst: &mut [i32; 32], num_values: usize) {
    if num_values == 0 {
        return;
    }
    let lim = num_values.min(3);
    for slot in dst.iter_mut().take(lim) {
        *slot = start_val;
    }
    for i in 3..num_values {
        let seg = QU_NUM_TO_SEG[i] as usize - 1;
        dst[i] = start_val - shape_vec[seg] as i32;
    }
}

fn decode_channel_wordlen(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
) -> Result<()> {
    let mut weight_idx = 0usize;
    let mut wl = [0i32; 32];
    let ref_wl = ctx.channels[0].qu_wordlen;

    ctx.channels[ch_num].fill_mode = 0;

    match br.read(2)? {
        0 => {
            for slot in wl.iter_mut().take(ctx.num_quant_units) {
                *slot = br.read(3)? as i32;
            }
        }
        1 => {
            if ch_num != 0 {
                read_num_coded_units(br, ctx, ch_num)?;
                let n = ctx.channels[ch_num].num_coded_vals;
                if n > 0 {
                    let vlc = &WL_VLCS[br.read(2)? as usize];
                    for i in 0..n {
                        let delta = vlc.decode(br)? as i32;
                        wl[i] = (ref_wl[i] as i32 + delta) & 7;
                    }
                }
            } else {
                weight_idx = br.read(2)? as usize;
                read_num_coded_units(br, ctx, ch_num)?;
                let n = ctx.channels[ch_num].num_coded_vals;
                if n > 0 {
                    let pos = br.read(5)? as usize;
                    if pos > n {
                        return Err(Error::InvalidField {
                            what: "atrac3+ wl mode 1 pos",
                            value: pos as u64,
                        });
                    }
                    let delta_bits = br.read(2)?;
                    let min_val = br.read(3)? as i32;
                    for slot in wl.iter_mut().take(pos) {
                        *slot = br.read(3)? as i32;
                    }
                    for slot in wl.iter_mut().take(n).skip(pos) {
                        *slot = (min_val + br.read(delta_bits)? as i32) & 7;
                    }
                }
            }
        }
        2 => {
            read_num_coded_units(br, ctx, ch_num)?;
            let n = ctx.channels[ch_num].num_coded_vals;
            if ch_num != 0 && n > 0 {
                let vlc = &WL_VLCS[br.read(2)? as usize];
                let delta = vlc.decode(br)? as i32;
                wl[0] = (ref_wl[0] as i32 + delta) & 7;
                for i in 1..n {
                    let diff = ref_wl[i] as i32 - ref_wl[i - 1] as i32;
                    let delta = vlc.decode(br)? as i32;
                    wl[i] = (wl[i - 1] + diff + delta) & 7;
                }
            } else if n > 0 {
                let flag = br.read_bit()?;
                let vlc = &WL_VLCS[br.read(1)? as usize];
                let start_val = br.read(3)? as usize;
                let shape_idx = br.read(4)? as usize;
                unpack_vq_shape(start_val as i32, &WL_SHAPES[start_val][shape_idx], &mut wl, n);

                if !flag {
                    for slot in wl.iter_mut().take(n) {
                        let delta = vlc.decode(br)? as i32;
                        *slot = (*slot + delta) & 7;
                    }
                } else {
                    let pairs = n & !1;
                    let mut i = 0;
                    while i < pairs {
                        if !br.read_bit()? {
                            wl[i] = (wl[i] + vlc.decode(br)? as i32) & 7;
                            wl[i + 1] = (wl[i + 1] + vlc.decode(br)? as i32) & 7;
                        }
                        i += 2;
                    }
                    if n & 1 != 0 {
                        wl[n - 1] = (wl[n - 1] + vlc.decode(br)? as i32) & 7;
                    }
                }
            }
        }
        3 => {
            weight_idx = br.read(2)? as usize;
            read_num_coded_units(br, ctx, ch_num)?;
            let n = ctx.channels[ch_num].num_coded_vals;
            if n > 0 {
                let vlc = &WL_VLCS[br.read(2)? as usize];
                wl[0] = br.read(3)? as i32;
                for i in 1..n {
                    let delta = vlc.decode(br)? as i32;
                    wl[i] = (wl[i - 1] + delta) & 7;
                }
            }
        }
        _ => unreachable!(),
    }

    let fill_mode = ctx.channels[ch_num].fill_mode;
    let n_coded = ctx.channels[ch_num].num_coded_vals;
    if fill_mode == 2 {
        for slot in wl.iter_mut().take(ctx.num_quant_units).skip(n_coded) {
            *slot = if ch_num != 0 { br.read(1)? as i32 } else { 1 };
        }
    } else if fill_mode == 3 {
        let split = ctx.channels[ch_num].split_point;
        let pos = if ch_num != 0 {
            (n_coded + split).min(MAX_QUANT_UNITS)
        } else {
            ctx.num_quant_units.saturating_sub(split)
        };
        for slot in wl.iter_mut().take(pos).skip(n_coded) {
            *slot = 1;
        }
    }

    if weight_idx != 0 {
        let weights = &WL_WEIGHTS[ch_num * 3 + weight_idx - 1];
        for i in 0..ctx.num_quant_units {
            wl[i] += weights[i] as i32;
            if !(0..=7).contains(&wl[i]) {
                return Err(Error::InvalidField {
                    what: "atrac3+ qu_wordlen",
                    value: wl[i] as u64,
                });
            }
        }
    }

    for (dst, &src) in ctx.channels[ch_num]
        .qu_wordlen
        .iter_mut()
        .zip(wl.iter())
        .take(MAX_QUANT_UNITS)
    {
        *dst = src as u8;
    }
    Ok(())
}

fn decode_quant_wordlen(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    for ch in 0..num_channels {
        ctx.channels[ch].qu_wordlen = [0; 32];
        decode_channel_wordlen(br, ctx, ch)?;
    }

    let mut used = 0usize;
    for i in (0..ctx.num_quant_units).rev() {
        if ctx.channels[0].qu_wordlen[i] != 0
            || (num_channels == 2 && ctx.channels[1].qu_wordlen[i] != 0)
        {
            used = i + 1;
            break;
        }
    }
    ctx.used_quant_units = used;
    Ok(())
}

fn decode_channel_sf_idx(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
) -> Result<()> {
    let mut weight_idx = 0usize;
    let mut sf = [0i32; 32];
    let ref_sf = ctx.channels[0].qu_sf_idx;
    let used = ctx.used_quant_units;

    match br.read(2)? {
        0 => {
            for slot in sf.iter_mut().take(used) {
                *slot = br.read(6)? as i32;
            }
        }
        1 => {
            if ch_num != 0 {
                let vlc = &SF_VLCS[br.read(2)? as usize];
                for i in 0..used {
                    let delta = vlc.decode(br)? as i32;
                    sf[i] = (ref_sf[i] as i32 + delta) & 0x3F;
                }
            } else {
                weight_idx = br.read(2)? as usize;
                if weight_idx == 3 {
                    let start_val = br.read(6)? as i32;
                    let shape_idx = br.read(6)? as usize;
                    unpack_vq_shape(start_val, &SF_SHAPES[shape_idx], &mut sf, used);

                    let num_long = br.read(5)? as usize;
                    if num_long > used {
                        return Err(Error::InvalidField {
                            what: "atrac3+ sf num_long_vals",
                            value: num_long as u64,
                        });
                    }
                    let delta_bits = br.read(2)?;
                    let min_val = br.read(4)? as i32 - 7;

                    for slot in sf.iter_mut().take(num_long) {
                        *slot = (*slot + br.read(4)? as i32 - 7) & 0x3F;
                    }
                    for slot in sf.iter_mut().take(used).skip(num_long) {
                        *slot = (*slot + min_val + br.read(delta_bits)? as i32) & 0x3F;
                    }
                } else {
                    let num_long = br.read(5)? as usize;
                    let delta_bits = br.read(3)?;
                    let min_val = br.read(6)? as i32;
                    if num_long > used || delta_bits == 7 {
                        return Err(Error::InvalidField {
                            what: "atrac3+ sf mode 1",
                            value: delta_bits as u64,
                        });
                    }
                    for slot in sf.iter_mut().take(num_long) {
                        *slot = br.read(6)? as i32;
                    }
                    for slot in sf.iter_mut().take(used).skip(num_long) {
                        *slot = (min_val + br.read(delta_bits)? as i32) & 0x3F;
                    }
                }
            }
        }
        2 => {
            if ch_num != 0 {
                let vlc = &SF_VLCS[br.read(2)? as usize];
                let delta = vlc.decode(br)? as i32;
                sf[0] = (ref_sf[0] as i32 + delta) & 0x3F;
                for i in 1..used {
                    let diff = ref_sf[i] as i32 - ref_sf[i - 1] as i32;
                    let delta = vlc.decode(br)? as i32;
                    sf[i] = (sf[i - 1] + diff + delta) & 0x3F;
                }
            } else {
                let vlc = &SF_VLCS[br.read(2)? as usize + 4];
                let start_val = br.read(6)? as i32;
                let shape_idx = br.read(6)? as usize;
                unpack_vq_shape(start_val, &SF_SHAPES[shape_idx], &mut sf, used);
                for slot in sf.iter_mut().take(used) {
                    let delta = sign_extend(vlc.decode(br)? as i32, 4);
                    *slot = (*slot + delta) & 0x3F;
                }
            }
        }
        3 => {
            if ch_num != 0 {
                for i in 0..used {
                    sf[i] = ref_sf[i] as i32;
                }
            } else {
                weight_idx = br.read(2)? as usize;
                let vlc_sel = br.read(2)? as usize;
                if weight_idx == 3 {
                    let vlc = &SF_VLCS[vlc_sel + 4];
                    let start_val = br.read(6)? as i32;
                    let shape_idx = br.read(6)? as usize;
                    unpack_vq_shape(start_val, &SF_SHAPES[shape_idx], &mut sf, used);

                    let mut diff = (br.read(4)? as i32 + 56) & 0x3F;
                    sf[0] = (sf[0] + diff) & 0x3F;
                    for slot in sf.iter_mut().take(used).skip(1) {
                        let delta = sign_extend(vlc.decode(br)? as i32, 4);
                        diff = (diff + delta) & 0x3F;
                        *slot = (diff + *slot) & 0x3F;
                    }
                } else {
                    let vlc = &SF_VLCS[vlc_sel];
                    sf[0] = br.read(6)? as i32;
                    for i in 1..used {
                        let delta = vlc.decode(br)? as i32;
                        sf[i] = (sf[i - 1] + delta) & 0x3F;
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    if weight_idx == 1 || weight_idx == 2 {
        let weights = &SF_WEIGHTS[weight_idx - 1];
        for i in 0..used {
            sf[i] -= weights[i] as i32;
            if !(0..=63).contains(&sf[i]) {
                return Err(Error::InvalidField {
                    what: "atrac3+ qu_sf_idx",
                    value: sf[i] as u64,
                });
            }
        }
    }

    for (dst, &src) in ctx.channels[ch_num]
        .qu_sf_idx
        .iter_mut()
        .zip(sf.iter())
        .take(used)
    {
        *dst = src as u8;
    }
    Ok(())
}

fn decode_scale_factors(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    if ctx.used_quant_units == 0 {
        return Ok(());
    }
    for ch in 0..num_channels {
        ctx.channels[ch].qu_sf_idx = [0; 32];
        decode_channel_sf_idx(br, ctx, ch)?;
    }
    Ok(())
}

fn read_num_ct_values(br: &mut BitReader<'_>, used_qu: usize) -> Result<usize> {
    if br.read_bit()? {
        let n = br.read(5)? as usize;
        if n > used_qu {
            return Err(Error::InvalidField {
                what: "atrac3+ num_ct_values",
                value: n as u64,
            });
        }
        Ok(n)
    } else {
        Ok(used_qu)
    }
}

fn decode_channel_code_tab(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
) -> Result<()> {
    let full = ctx.use_full_table;
    let mask = if full { 7u8 } else { 3u8 };
    let used = ctx.used_quant_units;
    let ref_wl = ctx.channels[0].qu_wordlen;
    let ref_tab = ctx.channels[0].qu_tab_idx;

    ctx.channels[ch_num].table_type = br.read(1)? as usize;
    let mode = br.read(2)?;

    match mode {
        0 => {
            let num_bits = if full { 3 } else { 2 };
            let n = read_num_ct_values(br, used)?;
            for (i, &rwl) in ref_wl.iter().enumerate().take(n) {
                if ctx.channels[ch_num].qu_wordlen[i] != 0 {
                    ctx.channels[ch_num].qu_tab_idx[i] = br.read(num_bits)? as u8;
                } else if ch_num != 0 && rwl != 0 {
                    ctx.channels[ch_num].qu_tab_idx[i] = br.read(1)? as u8;
                }
            }
        }
        1 => {
            let vlc = &CT_VLCS[usize::from(full)];
            let n = read_num_ct_values(br, used)?;
            for (i, &rwl) in ref_wl.iter().enumerate().take(n) {
                if ctx.channels[ch_num].qu_wordlen[i] != 0 {
                    ctx.channels[ch_num].qu_tab_idx[i] = vlc.decode(br)?;
                } else if ch_num != 0 && rwl != 0 {
                    ctx.channels[ch_num].qu_tab_idx[i] = br.read(1)? as u8;
                }
            }
        }
        2 => {
            let (vlc, delta_vlc) = if full {
                (&CT_VLCS[1], &CT_VLCS[2])
            } else {
                (&CT_VLCS[0], &CT_VLCS[0])
            };
            let n = read_num_ct_values(br, used)?;
            let mut pred = 0u8;
            for (i, &rwl) in ref_wl.iter().enumerate().take(n) {
                if ctx.channels[ch_num].qu_wordlen[i] != 0 {
                    let v = if i == 0 {
                        vlc.decode(br)?
                    } else {
                        pred.wrapping_add(delta_vlc.decode(br)?) & mask
                    };
                    ctx.channels[ch_num].qu_tab_idx[i] = v;
                    pred = v;
                } else if ch_num != 0 && rwl != 0 {
                    ctx.channels[ch_num].qu_tab_idx[i] = br.read(1)? as u8;
                }
            }
        }
        3 => {
            if ch_num != 0 {
                let vlc = if full { &CT_VLCS[3] } else { &CT_VLCS[0] };
                let n = read_num_ct_values(br, used)?;
                for i in 0..n {
                    if ctx.channels[ch_num].qu_wordlen[i] != 0 {
                        ctx.channels[ch_num].qu_tab_idx[i] =
                            ref_tab[i].wrapping_add(vlc.decode(br)?) & mask;
                    } else if ref_wl[i] != 0 {
                        ctx.channels[ch_num].qu_tab_idx[i] = br.read(1)? as u8;
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

fn decode_code_table_indexes(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    if ctx.used_quant_units == 0 {
        return Ok(());
    }
    ctx.use_full_table = br.read_bit()?;
    for ch in 0..num_channels {
        ctx.channels[ch].qu_tab_idx = [0; 32];
        decode_channel_code_tab(br, ctx, ch)?;
    }
    Ok(())
}

fn decode_qu_spectra(
    br: &mut BitReader<'_>,
    tab_idx: usize,
    out: &mut [i16],
    num_specs: usize,
) -> Result<()> {
    let tab = &SPEC_TABS[tab_idx];
    let vlc = &SPEC_VLCS[tab_idx];
    let group_size = tab.group_size as usize;
    let num_coeffs = tab.num_coeffs as usize;
    let bits = tab.bits as u32;
    let is_signed = tab.is_signed;
    let mask = (1u32 << bits) - 1;

    let mut pos = 0usize;
    while pos < num_specs {
        if group_size == 1 || br.read_bit()? {
            for _ in 0..group_size {
                let mut val = vlc.decode(br)? as u32;
                for _ in 0..num_coeffs {
                    let mut cf = (val & mask) as i32;
                    if is_signed {
                        cf = sign_extend(cf, bits);
                    } else if cf != 0 && br.read_bit()? {
                        cf = -cf;
                    }
                    if pos < num_specs {
                        out[pos] = cf as i16;
                    }
                    pos += 1;
                    val >>= bits;
                }
            }
        } else {
            pos += group_size * num_coeffs;
        }
    }
    Ok(())
}

fn decode_spectrum(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    let used = ctx.used_quant_units;
    let full = ctx.use_full_table;

    for ch in 0..num_channels {
        ctx.channels[ch].spectrum.fill(0);
        ctx.channels[ch].power_levs = [POWER_COMP_OFF; 5];

        for qu in 0..used {
            let p0 = QU_TO_SPEC_POS[qu] as usize;
            let p1 = QU_TO_SPEC_POS[qu + 1] as usize;
            let num_specs = p1 - p0;

            let wordlen = ctx.channels[ch].qu_wordlen[qu] as usize;
            let mut codetab = ctx.channels[ch].qu_tab_idx[qu] as usize;
            if wordlen != 0 {
                let tt = ctx.channels[ch].table_type;
                if !full {
                    codetab = CT_RESTRICTED_TO_FULL[tt][wordlen - 1][codetab & 3] as usize;
                }
                let tab_index = (tt * 8 + codetab) * 7 + wordlen - 1;
                decode_qu_spectra(br, tab_index, &mut ctx.channels[ch].spectrum[p0..p1], num_specs)?;
            } else if ch != 0 && ctx.channels[0].qu_wordlen[qu] != 0 && codetab == 0 {
                let master_wl = ctx.channels[0].qu_wordlen[qu];
                for k in 0..num_specs {
                    ctx.channels[ch].spectrum[p0 + k] = ctx.channels[0].spectrum[p0 + k];
                }
                ctx.channels[ch].qu_wordlen[qu] = master_wl;
            }
        }

        if used > 2 {
            let ngrp = SUBBAND_TO_NUM_POWGRPS[ctx.num_coded_subbands - 1] as usize;
            for i in 0..ngrp {
                ctx.channels[ch].power_levs[i] = br.read(4)? as u8;
            }
        }
    }
    Ok(())
}

fn decode_gainc_npoints(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    coded_subbands: usize,
) -> Result<()> {
    let cur = ctx.cur_idx;
    match br.read(2)? {
        0 => {
            for sb in 0..coded_subbands {
                ctx.channels[ch_num].gain_data_hist[cur][sb].num_points = br.read(3)? as u8;
            }
        }
        1 => {
            for sb in 0..coded_subbands {
                ctx.channels[ch_num].gain_data_hist[cur][sb].num_points = GAIN_VLCS[0].decode(br)?;
            }
        }
        2 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let delta = GAIN_VLCS[1].decode(br)?;
                    let r = ctx.channels[0].gain_data_hist[cur][sb].num_points;
                    ctx.channels[ch_num].gain_data_hist[cur][sb].num_points =
                        r.wrapping_add(delta) & 7;
                }
            } else {
                ctx.channels[0].gain_data_hist[cur][0].num_points = GAIN_VLCS[0].decode(br)?;
                for sb in 1..coded_subbands {
                    let delta = GAIN_VLCS[1].decode(br)?;
                    let prev = ctx.channels[0].gain_data_hist[cur][sb - 1].num_points;
                    ctx.channels[0].gain_data_hist[cur][sb].num_points =
                        prev.wrapping_add(delta) & 7;
                }
            }
        }
        3 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let r = ctx.channels[0].gain_data_hist[cur][sb].num_points;
                    ctx.channels[ch_num].gain_data_hist[cur][sb].num_points = r;
                }
            } else {
                let delta_bits = br.read(2)?;
                let min_val = br.read(3)? as u8;
                for sb in 0..coded_subbands {
                    let v = min_val + br.read(delta_bits)? as u8;
                    if v > 7 {
                        return Err(Error::InvalidField {
                            what: "atrac3+ gain num_points",
                            value: v as u64,
                        });
                    }
                    ctx.channels[0].gain_data_hist[cur][sb].num_points = v;
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn gainc_level_mode3s(dst: &mut GainInfo, ref_g: &GainInfo) {
    for i in 0..dst.num_points as usize {
        dst.lev_code[i] = if i >= ref_g.num_points as usize {
            7
        } else {
            ref_g.lev_code[i]
        };
    }
}

fn gainc_level_mode1m(br: &mut BitReader<'_>, dst: &mut GainInfo) -> Result<()> {
    let n = dst.num_points as usize;
    if n > 0 {
        dst.lev_code[0] = GAIN_VLCS[2].decode(br)?;
        for i in 1..n {
            let delta = GAIN_VLCS[3].decode(br)?;
            dst.lev_code[i] = dst.lev_code[i - 1].wrapping_add(delta) & 0xF;
        }
    }
    Ok(())
}

fn decode_gainc_levels(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    coded_subbands: usize,
) -> Result<()> {
    let cur = ctx.cur_idx;
    match br.read(2)? {
        0 => {
            for sb in 0..coded_subbands {
                let n = ctx.channels[ch_num].gain_data_hist[cur][sb].num_points as usize;
                for i in 0..n {
                    ctx.channels[ch_num].gain_data_hist[cur][sb].lev_code[i] = br.read(4)? as u8;
                }
            }
        }
        1 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let ref_g = ctx.channels[0].gain_data_hist[cur][sb];
                    let dst = &mut ctx.channels[ch_num].gain_data_hist[cur][sb];
                    for i in 0..dst.num_points as usize {
                        let delta = GAIN_VLCS[5].decode(br)?;
                        let pred = if i >= ref_g.num_points as usize {
                            7
                        } else {
                            ref_g.lev_code[i]
                        };
                        dst.lev_code[i] = pred.wrapping_add(delta) & 0xF;
                    }
                }
            } else {
                for sb in 0..coded_subbands {
                    gainc_level_mode1m(br, &mut ctx.channels[0].gain_data_hist[cur][sb])?;
                }
            }
        }
        2 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let ref_g = ctx.channels[0].gain_data_hist[cur][sb];
                    let dst = &mut ctx.channels[ch_num].gain_data_hist[cur][sb];
                    if dst.num_points > 0 {
                        if br.read_bit()? {
                            gainc_level_mode1m(br, dst)?;
                        } else {
                            gainc_level_mode3s(dst, &ref_g);
                        }
                    }
                }
            } else {
                if ctx.channels[0].gain_data_hist[cur][0].num_points > 0 {
                    gainc_level_mode1m(br, &mut ctx.channels[0].gain_data_hist[cur][0])?;
                }
                for sb in 1..coded_subbands {
                    let prev_g = ctx.channels[0].gain_data_hist[cur][sb - 1];
                    let dst = &mut ctx.channels[0].gain_data_hist[cur][sb];
                    for i in 0..dst.num_points as usize {
                        let delta = GAIN_VLCS[4].decode(br)?;
                        let pred = if i >= prev_g.num_points as usize {
                            7
                        } else {
                            prev_g.lev_code[i]
                        };
                        dst.lev_code[i] = pred.wrapping_add(delta) & 0xF;
                    }
                }
            }
        }
        3 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let ref_g = ctx.channels[0].gain_data_hist[cur][sb];
                    gainc_level_mode3s(&mut ctx.channels[ch_num].gain_data_hist[cur][sb], &ref_g);
                }
            } else {
                let delta_bits = br.read(2)?;
                let min_val = br.read(4)? as u8;
                for sb in 0..coded_subbands {
                    let dst = &mut ctx.channels[0].gain_data_hist[cur][sb];
                    for i in 0..dst.num_points as usize {
                        let v = min_val + br.read(delta_bits)? as u8;
                        if v > 15 {
                            return Err(Error::InvalidField {
                                what: "atrac3+ gain lev_code",
                                value: v as u64,
                            });
                        }
                        dst.lev_code[i] = v;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn gainc_loc_mode0(br: &mut BitReader<'_>, dst: &mut GainInfo, pos: usize) -> Result<()> {
    if pos == 0 || dst.loc_code[pos - 1] < 15 {
        dst.loc_code[pos] = br.read(5)? as u8;
    } else if dst.loc_code[pos - 1] >= 30 {
        dst.loc_code[pos] = 31;
    } else {
        let delta_bits = ilog2(30 - dst.loc_code[pos - 1] as u32) + 1;
        dst.loc_code[pos] = dst.loc_code[pos - 1] + br.read(delta_bits)? as u8 + 1;
    }
    Ok(())
}

fn gainc_loc_mode1(br: &mut BitReader<'_>, dst: &mut GainInfo) -> Result<()> {
    let n = dst.num_points as usize;
    if n > 0 {
        dst.loc_code[0] = br.read(5)? as u8;
        for i in 1..n {
            let tab = if dst.lev_code[i] <= dst.lev_code[i - 1] {
                &GAIN_VLCS[7]
            } else {
                &GAIN_VLCS[9]
            };
            dst.loc_code[i] = dst.loc_code[i - 1].wrapping_add(tab.decode(br)?);
        }
    }
    Ok(())
}

fn decode_gainc_loc_codes(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    coded_subbands: usize,
) -> Result<()> {
    let cur = ctx.cur_idx;
    match br.read(2)? {
        0 => {
            for sb in 0..coded_subbands {
                let n = ctx.channels[ch_num].gain_data_hist[cur][sb].num_points as usize;
                for i in 0..n {
                    gainc_loc_mode0(br, &mut ctx.channels[ch_num].gain_data_hist[cur][sb], i)?;
                }
            }
        }
        1 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let ref_g = ctx.channels[0].gain_data_hist[cur][sb];
                    let dst = &mut ctx.channels[ch_num].gain_data_hist[cur][sb];
                    if dst.num_points == 0 {
                        continue;
                    }
                    let delta = GAIN_VLCS[10].decode(br)?;
                    let pred = if ref_g.num_points > 0 {
                        ref_g.loc_code[0]
                    } else {
                        0
                    };
                    dst.loc_code[0] = pred.wrapping_add(delta) & 0x1F;

                    for i in 1..dst.num_points as usize {
                        let more = i >= ref_g.num_points as usize;
                        if dst.lev_code[i] > dst.lev_code[i - 1] {
                            if more {
                                let d = GAIN_VLCS[9].decode(br)?;
                                dst.loc_code[i] = dst.loc_code[i - 1].wrapping_add(d);
                            } else if br.read_bit()? {
                                gainc_loc_mode0(br, dst, i)?;
                            } else {
                                dst.loc_code[i] = ref_g.loc_code[i];
                            }
                        } else {
                            let tab = if more { &GAIN_VLCS[7] } else { &GAIN_VLCS[10] };
                            let d = tab.decode(br)?;
                            if more {
                                dst.loc_code[i] = dst.loc_code[i - 1].wrapping_add(d);
                            } else {
                                dst.loc_code[i] = ref_g.loc_code[i].wrapping_add(d) & 0x1F;
                            }
                        }
                    }
                }
            } else {
                for sb in 0..coded_subbands {
                    gainc_loc_mode1(br, &mut ctx.channels[0].gain_data_hist[cur][sb])?;
                }
            }
        }
        2 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let ref_g = ctx.channels[0].gain_data_hist[cur][sb];
                    let dst = &mut ctx.channels[ch_num].gain_data_hist[cur][sb];
                    if dst.num_points == 0 {
                        continue;
                    }
                    if dst.num_points > ref_g.num_points || br.read_bit()? {
                        gainc_loc_mode1(br, dst)?;
                    } else {
                        for i in 0..dst.num_points as usize {
                            dst.loc_code[i] = ref_g.loc_code[i];
                        }
                    }
                }
            } else {
                let n0 = ctx.channels[0].gain_data_hist[cur][0].num_points as usize;
                for i in 0..n0 {
                    gainc_loc_mode0(br, &mut ctx.channels[0].gain_data_hist[cur][0], i)?;
                }
                for sb in 1..coded_subbands {
                    let prev_g = ctx.channels[0].gain_data_hist[cur][sb - 1];
                    let dst = &mut ctx.channels[0].gain_data_hist[cur][sb];
                    if dst.num_points == 0 {
                        continue;
                    }
                    let delta = GAIN_VLCS[6].decode(br)?;
                    let pred = if prev_g.num_points > 0 {
                        prev_g.loc_code[0]
                    } else {
                        0
                    };
                    dst.loc_code[0] = pred.wrapping_add(delta) & 0x1F;

                    for i in 1..dst.num_points as usize {
                        let more = usize::from(i >= prev_g.num_points as usize);
                        let asc = usize::from(dst.lev_code[i] > dst.lev_code[i - 1]);
                        let tab = &GAIN_VLCS[asc * 2 + more + 6];
                        let d = tab.decode(br)?;
                        if more != 0 {
                            dst.loc_code[i] = dst.loc_code[i - 1].wrapping_add(d);
                        } else {
                            dst.loc_code[i] = prev_g.loc_code[i].wrapping_add(d) & 0x1F;
                        }
                    }
                }
            }
        }
        3 => {
            if ch_num != 0 {
                for sb in 0..coded_subbands {
                    let ref_g = ctx.channels[0].gain_data_hist[cur][sb];
                    let dst = &mut ctx.channels[ch_num].gain_data_hist[cur][sb];
                    for i in 0..dst.num_points as usize {
                        if i >= ref_g.num_points as usize {
                            gainc_loc_mode0(br, dst, i)?;
                        } else {
                            dst.loc_code[i] = ref_g.loc_code[i];
                        }
                    }
                }
            } else {
                let delta_bits = br.read(2)? + 1;
                let min_val = br.read(5)? as u8;
                for sb in 0..coded_subbands {
                    let dst = &mut ctx.channels[0].gain_data_hist[cur][sb];
                    for i in 0..dst.num_points as usize {
                        dst.loc_code[i] =
                            min_val.wrapping_add(i as u8).wrapping_add(br.read(delta_bits)? as u8);
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    for sb in 0..coded_subbands {
        let dst = &ctx.channels[ch_num].gain_data_hist[cur][sb];
        for i in 0..dst.num_points as usize {
            if dst.loc_code[i] > 31 || (i > 0 && dst.loc_code[i] <= dst.loc_code[i - 1]) {
                return Err(Error::InvalidField {
                    what: "atrac3+ gain loc_code",
                    value: dst.loc_code[i] as u64,
                });
            }
        }
    }
    Ok(())
}

fn decode_gainc_data(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    let cur = ctx.cur_idx;
    for ch in 0..num_channels {
        ctx.channels[ch].gain_data_hist[cur] = [GainInfo::default(); SUBBANDS];
        if br.read_bit()? {
            let coded_subbands = br.read(4)? as usize + 1;
            let num_gain_subbands = if br.read_bit()? {
                br.read(4)? as usize + 1
            } else {
                coded_subbands
            };
            ctx.channels[ch].num_gain_subbands = num_gain_subbands;

            decode_gainc_npoints(br, ctx, ch, coded_subbands)?;
            decode_gainc_levels(br, ctx, ch, coded_subbands)?;
            decode_gainc_loc_codes(br, ctx, ch, coded_subbands)?;

            if coded_subbands > 0 {
                for sb in coded_subbands..num_gain_subbands {
                    ctx.channels[ch].gain_data_hist[cur][sb] =
                        ctx.channels[ch].gain_data_hist[cur][sb - 1];
                }
            }
        } else {
            ctx.channels[ch].num_gain_subbands = 0;
        }
    }
    Ok(())
}

fn decode_tones_envelope(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    band_has_tones: &[bool; SUBBANDS],
) -> Result<()> {
    let cur = ctx.cur_idx;
    let n_bands = ctx.wave_synth_hist[cur].num_tone_bands;
    if ch_num == 0 || !br.read_bit()? {
        for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
            if !has {
                continue;
            }
            let has_start = br.read_bit()?;
            let start_pos = if has_start { br.read(5)? as i32 } else { -1 };
            let has_stop = br.read_bit()?;
            let stop_pos = if has_stop { br.read(5)? as i32 } else { 32 };
            let env = &mut ctx.channels[ch_num].tones_info_hist[cur][sb].pend_env;
            env.has_start_point = has_start;
            env.start_pos = start_pos;
            env.has_stop_point = has_stop;
            env.stop_pos = stop_pos;
        }
    } else {
        for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
            if !has {
                continue;
            }
            let r = ctx.channels[0].tones_info_hist[cur][sb].pend_env;
            ctx.channels[ch_num].tones_info_hist[cur][sb].pend_env = r;
        }
    }
    Ok(())
}

fn decode_band_numwavs(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    band_has_tones: &[bool; SUBBANDS],
) -> Result<()> {
    let cur = ctx.cur_idx;
    let n_bands = ctx.wave_synth_hist[cur].num_tone_bands;
    let mode = br.read((ch_num + 1) as u32)?;
    match mode {
        0 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                if has {
                    ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs = br.read(4)? as u8;
                }
            }
        }
        1 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                if has {
                    ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs =
                        TONE_VLCS[1].decode(br)?;
                }
            }
        }
        2 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                if has {
                    let delta = sign_extend(TONE_VLCS[2].decode(br)? as i32, 3);
                    let r = ctx.channels[0].tones_info_hist[cur][sb].num_wavs as i32;
                    ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs =
                        ((r + delta) & 0xF) as u8;
                }
            }
        }
        3 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                if has {
                    let r = ctx.channels[0].tones_info_hist[cur][sb].num_wavs;
                    ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs = r;
                }
            }
        }
        _ => unreachable!(),
    }

    for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
        if has {
            let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
            if ctx.wave_synth_hist[cur].tones_index + nw > 48 {
                return Err(Error::InvalidField {
                    what: "atrac3+ tone count",
                    value: (ctx.wave_synth_hist[cur].tones_index + nw) as u64,
                });
            }
            ctx.channels[ch_num].tones_info_hist[cur][sb].start_index =
                ctx.wave_synth_hist[cur].tones_index as u8;
            ctx.wave_synth_hist[cur].tones_index += nw;
        }
    }
    Ok(())
}

fn decode_tones_frequency(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    band_has_tones: &[bool; SUBBANDS],
) -> Result<()> {
    let cur = ctx.cur_idx;
    let n_bands = ctx.wave_synth_hist[cur].num_tone_bands;
    if ch_num == 0 || !br.read_bit()? {
        for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
            let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
            if !has || nw == 0 {
                continue;
            }
            let start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
            let direction = if nw > 1 { br.read_bit()? } else { false };
            if direction {
                ctx.wave_synth_hist[cur].waves[start + nw - 1].freq_index = br.read(10)? as u16;
                for i in (0..nw - 1).rev() {
                    let nbits =
                        ilog2(ctx.wave_synth_hist[cur].waves[start + i + 1].freq_index as u32) + 1;
                    ctx.wave_synth_hist[cur].waves[start + i].freq_index = br.read(nbits)? as u16;
                }
            } else {
                for i in 0..nw {
                    if i == 0 || ctx.wave_synth_hist[cur].waves[start + i - 1].freq_index < 512 {
                        ctx.wave_synth_hist[cur].waves[start + i].freq_index = br.read(10)? as u16;
                    } else {
                        let prev_f = ctx.wave_synth_hist[cur].waves[start + i - 1].freq_index;
                        let nbits = ilog2((1023 - prev_f) as u32) + 1;
                        let v = br.read(nbits)? + 1024 - (1 << nbits);
                        ctx.wave_synth_hist[cur].waves[start + i].freq_index = v as u16;
                    }
                }
            }
        }
    } else {
        for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
            let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
            if !has || nw == 0 {
                continue;
            }
            let r_start = ctx.channels[0].tones_info_hist[cur][sb].start_index as usize;
            let r_nw = ctx.channels[0].tones_info_hist[cur][sb].num_wavs as usize;
            let d_start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
            for i in 0..nw {
                let delta = sign_extend(TONE_VLCS[6].decode(br)? as i32, 8);
                let pred = if i < r_nw {
                    ctx.wave_synth_hist[cur].waves[r_start + i].freq_index as i32
                } else if r_nw > 0 {
                    ctx.wave_synth_hist[cur].waves[r_start + r_nw - 1].freq_index as i32
                } else {
                    0
                };
                ctx.wave_synth_hist[cur].waves[d_start + i].freq_index =
                    ((pred + delta) & 0x3FF) as u16;
            }
        }
    }
    Ok(())
}

fn decode_tones_amplitude(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    band_has_tones: &[bool; SUBBANDS],
) -> Result<()> {
    let cur = ctx.cur_idx;
    let n_bands = ctx.wave_synth_hist[cur].num_tone_bands;
    let amp_mode = ctx.wave_synth_hist[cur].amplitude_mode;
    let mut refwaves = [-1i32; 48];

    if ch_num != 0 {
        for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
            let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
            if !has || nw == 0 {
                continue;
            }
            let d_start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
            let r_start = ctx.channels[0].tones_info_hist[cur][sb].start_index as usize;
            let r_nw = ctx.channels[0].tones_info_hist[cur][sb].num_wavs as usize;
            for j in 0..nw {
                let mut fi = 0usize;
                let mut maxdiff = 1024i32;
                let sf = ctx.wave_synth_hist[cur].waves[d_start + j].freq_index as i32;
                for i in 0..r_nw {
                    let rf = ctx.wave_synth_hist[cur].waves[r_start + i].freq_index as i32;
                    let diff = (sf - rf).abs();
                    if diff < maxdiff {
                        maxdiff = diff;
                        fi = i;
                    }
                }
                if maxdiff < 8 {
                    refwaves[d_start + j] = (fi + r_start) as i32;
                } else if j < r_nw {
                    refwaves[d_start + j] = (j + r_start) as i32;
                } else {
                    refwaves[d_start + j] = -1;
                }
            }
        }
    }

    let mode = br.read((ch_num + 1) as u32)?;
    match mode {
        0 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
                if !has || nw == 0 {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
                if amp_mode {
                    for i in 0..nw {
                        ctx.wave_synth_hist[cur].waves[start + i].amp_sf = br.read(6)? as u8;
                    }
                } else {
                    ctx.wave_synth_hist[cur].waves[start].amp_sf = br.read(6)? as u8;
                }
            }
        }
        1 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
                if !has || nw == 0 {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
                if amp_mode {
                    for i in 0..nw {
                        ctx.wave_synth_hist[cur].waves[start + i].amp_sf =
                            TONE_VLCS[3].decode(br)? + 20;
                    }
                } else {
                    ctx.wave_synth_hist[cur].waves[start].amp_sf = TONE_VLCS[4].decode(br)? + 24;
                }
            }
        }
        2 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
                if !has || nw == 0 {
                    continue;
                }
                let start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
                for i in 0..nw {
                    let delta = sign_extend(TONE_VLCS[5].decode(br)? as i32, 5);
                    let rw = refwaves[start + i];
                    let pred = if rw >= 0 {
                        ctx.wave_synth_hist[cur].waves[rw as usize].amp_sf as i32
                    } else {
                        34
                    };
                    ctx.wave_synth_hist[cur].waves[start + i].amp_sf = ((pred + delta) & 0x3F) as u8;
                }
            }
        }
        3 => {
            for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
                if !has {
                    continue;
                }
                let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
                let start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
                for i in 0..nw {
                    let rw = refwaves[start + i];
                    ctx.wave_synth_hist[cur].waves[start + i].amp_sf = if rw >= 0 {
                        ctx.wave_synth_hist[cur].waves[rw as usize].amp_sf
                    } else {
                        32
                    };
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn decode_tones_phase(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    band_has_tones: &[bool; SUBBANDS],
) -> Result<()> {
    let cur = ctx.cur_idx;
    let n_bands = ctx.wave_synth_hist[cur].num_tone_bands;
    for (sb, &has) in band_has_tones.iter().enumerate().take(n_bands) {
        if !has {
            continue;
        }
        let nw = ctx.channels[ch_num].tones_info_hist[cur][sb].num_wavs as usize;
        let start = ctx.channels[ch_num].tones_info_hist[cur][sb].start_index as usize;
        for i in 0..nw {
            ctx.wave_synth_hist[cur].waves[start + i].phase_index = br.read(5)? as u8;
        }
    }
    Ok(())
}

fn decode_tones_info(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    let cur = ctx.cur_idx;
    for ch in 0..num_channels {
        ctx.channels[ch].tones_info_hist[cur] = [WavesData::default(); SUBBANDS];
    }
    ctx.wave_synth_hist[cur] = WaveSynthParams::default();

    let tones_present = br.read_bit()?;
    ctx.wave_synth_hist[cur].tones_present = tones_present;
    if !tones_present {
        return Ok(());
    }

    let amplitude_mode = br.read_bit()?;
    ctx.wave_synth_hist[cur].amplitude_mode = amplitude_mode;
    if !amplitude_mode {
        return Err(Error::Unsupported("atrac3+ GHA amplitude mode 0"));
    }

    let num_tone_bands = TONE_VLCS[0].decode(br)? as usize + 1;
    if num_tone_bands > SUBBANDS {
        return Err(Error::InvalidField {
            what: "atrac3+ num_tone_bands",
            value: num_tone_bands as u64,
        });
    }
    ctx.wave_synth_hist[cur].num_tone_bands = num_tone_bands;

    if num_channels == 2 {
        read_subband_flags(br, &mut ctx.wave_synth_hist[cur].tone_sharing, num_tone_bands)?;
        read_subband_flags(br, &mut ctx.wave_synth_hist[cur].tone_master, num_tone_bands)?;
        read_subband_flags(br, &mut ctx.wave_synth_hist[cur].invert_phase, num_tone_bands)?;
    }

    ctx.wave_synth_hist[cur].tones_index = 0;

    for ch in 0..num_channels {
        let mut band_has_tones = [false; SUBBANDS];
        for (i, slot) in band_has_tones.iter_mut().enumerate().take(num_tone_bands) {
            *slot = if ch == 0 {
                true
            } else {
                ctx.wave_synth_hist[cur].tone_sharing[i] == 0
            };
        }
        decode_tones_envelope(br, ctx, ch, &band_has_tones)?;
        decode_band_numwavs(br, ctx, ch, &band_has_tones)?;
        decode_tones_frequency(br, ctx, ch, &band_has_tones)?;
        decode_tones_amplitude(br, ctx, ch, &band_has_tones)?;
        decode_tones_phase(br, ctx, ch, &band_has_tones)?;
    }

    if num_channels == 2 {
        for i in 0..num_tone_bands {
            if ctx.wave_synth_hist[cur].tone_sharing[i] != 0 {
                let master = ctx.channels[0].tones_info_hist[cur][i];
                ctx.channels[1].tones_info_hist[cur][i] = master;
            }
            if ctx.wave_synth_hist[cur].tone_master[i] != 0 {
                let a = ctx.channels[0].tones_info_hist[cur][i];
                let b = ctx.channels[1].tones_info_hist[cur][i];
                ctx.channels[0].tones_info_hist[cur][i] = b;
                ctx.channels[1].tones_info_hist[cur][i] = a;
            }
        }
    }

    Ok(())
}

fn decode_channel_unit(
    br: &mut BitReader<'_>,
    ctx: &mut ChannelUnitState,
    num_channels: usize,
) -> Result<()> {
    let nqu = br.read(5)? as usize + 1;
    if (29..=31).contains(&nqu) {
        return Err(Error::InvalidField {
            what: "atrac3+ num_quant_units",
            value: nqu as u64,
        });
    }
    ctx.num_quant_units = nqu;
    ctx.mute_flag = br.read_bit()?;

    decode_quant_wordlen(br, ctx, num_channels)?;

    ctx.num_subbands = QU_TO_SUBBAND[ctx.num_quant_units - 1] as usize + 1;
    ctx.num_coded_subbands = if ctx.used_quant_units > 0 {
        QU_TO_SUBBAND[ctx.used_quant_units - 1] as usize + 1
    } else {
        0
    };

    decode_scale_factors(br, ctx, num_channels)?;
    decode_code_table_indexes(br, ctx, num_channels)?;
    decode_spectrum(br, ctx, num_channels)?;

    if num_channels == 2 {
        read_subband_flags(br, &mut ctx.swap_channels, ctx.num_coded_subbands)?;
        read_subband_flags(br, &mut ctx.negate_coeffs, ctx.num_coded_subbands)?;
    } else {
        ctx.swap_channels = [0; SUBBANDS];
        ctx.negate_coeffs = [0; SUBBANDS];
    }

    let cur = ctx.cur_idx;
    let n_sb = ctx.num_subbands;
    for ch in 0..num_channels {
        ctx.channels[ch].wnd_shape_hist[cur].fill(0);
        read_subband_flags(br, &mut ctx.channels[ch].wnd_shape_hist[cur], n_sb)?;
    }

    decode_gainc_data(br, ctx, num_channels)?;
    decode_tones_info(br, ctx, num_channels)?;

    ctx.noise_present = br.read_bit()?;
    if ctx.noise_present {
        ctx.noise_level_index = br.read(4)? as u8;
        ctx.noise_table_index = br.read(4)? as u8;
    }
    Ok(())
}

fn decode_residual_spectrum(
    ctx: &ChannelUnitState,
    out: &mut [f32],
    num_channels: usize,
) {
    if ctx.mute_flag {
        out[..num_channels * FRAME_SAMPLES].fill(0.0);
        return;
    }

    let mut rng_index = 0usize;
    for qu in 0..ctx.used_quant_units {
        rng_index += ctx.channels[0].qu_sf_idx[qu] as usize
            + ctx.channels[1].qu_sf_idx[qu] as usize;
    }

    let mut sb_rng_index = [0usize; SUBBANDS];
    for slot in sb_rng_index.iter_mut().take(ctx.num_coded_subbands) {
        *slot = rng_index & 0x3FC;
        rng_index += 128;
    }

    for ch in 0..num_channels {
        let out_ch = &mut out[ch * FRAME_SAMPLES..(ch + 1) * FRAME_SAMPLES];
        out_ch.fill(0.0);
        for qu in 0..ctx.used_quant_units {
            let wl = ctx.channels[ch].qu_wordlen[qu] as usize;
            if wl > 0 {
                let p0 = QU_TO_SPEC_POS[qu] as usize;
                let p1 = QU_TO_SPEC_POS[qu + 1] as usize;
                let q = SF_TAB[ctx.channels[ch].qu_sf_idx[qu] as usize & 0x3F] * MANT_TAB[wl & 7];
                for (dst, &src) in out_ch[p0..p1]
                    .iter_mut()
                    .zip(ctx.channels[ch].spectrum[p0..p1].iter())
                {
                    *dst = src as f32 * q;
                }
            }
        }
        for (sb, &ridx) in sb_rng_index.iter().enumerate().take(ctx.num_coded_subbands) {
            power_compensation(ctx, ch, out_ch, ridx, sb);
        }
    }

    if ctx.is_stereo && num_channels == 2 {
        let (ch0, ch1) = out.split_at_mut(FRAME_SAMPLES);
        for sb in 0..ctx.num_coded_subbands {
            let base = sb * SUBBAND_SAMPLES;
            if ctx.swap_channels[sb] != 0 {
                for i in 0..SUBBAND_SAMPLES {
                    core::mem::swap(&mut ch0[base + i], &mut ch1[base + i]);
                }
            }
            if ctx.negate_coeffs[sb] != 0 {
                for i in 0..SUBBAND_SAMPLES {
                    ch1[base + i] = -ch1[base + i];
                }
            }
        }
    }
}

fn reconstruct_frame(
    ctx: &mut ChannelUnitState,
    out: &mut [f32],
    num_channels: usize,
) {
    let cur = ctx.cur_idx;
    let prev = ctx.prev_idx();
    let n_sb = ctx.num_subbands;

    let mut mdct_buf = [0.0f32; SUBBAND_SAMPLES * 2];
    let mut time_buf = [0.0f32; FRAME_SAMPLES];

    for ch in 0..num_channels {
        let ch_buf = &mut out[ch * FRAME_SAMPLES..(ch + 1) * FRAME_SAMPLES];
        for sb in 0..n_sb {
            let base = sb * SUBBAND_SAMPLES;
            let wind_id = (ctx.channels[ch].wnd_shape_hist[prev][sb] << 1)
                | ctx.channels[ch].wnd_shape_hist[cur][sb];
            imdct_subband(
                &mut ch_buf[base..base + SUBBAND_SAMPLES],
                &mut mdct_buf,
                wind_id,
                sb,
            );

            let gc_now = ctx.channels[ch].gain_data_hist[prev][sb];
            let gc_next = ctx.channels[ch].gain_data_hist[cur][sb];
            gain_compensation(
                &mdct_buf,
                &mut ctx.prev_buf[ch][base..base + SUBBAND_SAMPLES],
                &gc_now,
                &gc_next,
                &mut time_buf[base..base + SUBBAND_SAMPLES],
            );
        }

        let tail = n_sb * SUBBAND_SAMPLES;
        ctx.prev_buf[ch][tail..].fill(0.0);
        time_buf[tail..].fill(0.0);

        if ctx.wave_synth_hist[cur].tones_present || ctx.wave_synth_hist[prev].tones_present {
            for sb in 0..n_sb {
                if ctx.channels[ch].tones_info_hist[cur][sb].num_wavs > 0
                    || ctx.channels[ch].tones_info_hist[prev][sb].num_wavs > 0
                {
                    let base = sb * SUBBAND_SAMPLES;
                    generate_tones(ctx, ch, sb, &mut time_buf[base..base + SUBBAND_SAMPLES]);
                }
            }
        }

        ipqf_synthesize(&mut ctx.ipqf[ch], &time_buf, ch_buf);
    }

    ctx.swap_history();
}

/// Streaming Sony ATRAC3+ (16-band, 2048 samples/frame) decoder.
#[derive(Debug, Clone)]
pub struct Atrac3PlusDecoder {
    channels: u16,
    frame_bytes: usize,
    frame_index: u64,
    #[cfg(feature = "alloc")]
    unit: alloc::boxed::Box<ChannelUnitState>,
    #[cfg(not(feature = "alloc"))]
    unit: ChannelUnitState,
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
            #[cfg(feature = "alloc")]
            unit: alloc::boxed::Box::new(ChannelUnitState::new()),
            #[cfg(not(feature = "alloc"))]
            unit: ChannelUnitState::new(),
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
    /// Reset decoder overlap, GHA, gain, and IPQF state.
    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.unit.reset();
    }

    /// Decode one ATRAC3+ frame to planar `f32` (`channels × 2048`).
    pub fn decode_f32_planar(&mut self, frame: &[u8], out: &mut [f32]) -> Result<usize> {
        if frame.len() < self.frame_bytes {
            return Err(Error::UnexpectedEof);
        }
        let chs = self.channels as usize;
        let need = chs * FRAME_SAMPLES;
        if out.len() < need {
            return Err(Error::OutputTooSmall {
                needed: need,
                available: out.len(),
            });
        }

        let mut br = BitReader::new(&frame[..self.frame_bytes]);
        if br.read(1)? != 0 {
            return Err(Error::InvalidBitstream("atrac3+ non-zero frame start bit"));
        }

        let expected = if self.channels == 1 {
            ChannelUnitType::Mono
        } else {
            ChannelUnitType::Stereo
        };

        let mut decoded_unit = false;

        while br.remaining() >= 2 {
            let unit_type = ChannelUnitType::from_bits(br.read(2)?)?;
            match unit_type {
                ChannelUnitType::Terminator => break,
                ChannelUnitType::Extension => {
                    return Err(Error::Unsupported("atrac3+ channel unit extension"));
                }
                ChannelUnitType::Mono | ChannelUnitType::Stereo => {
                    if decoded_unit || unit_type != expected {
                        return Err(Error::InvalidBitstream(
                            "atrac3+ unit type mismatches channel config",
                        ));
                    }
                    self.unit.is_stereo = unit_type == ChannelUnitType::Stereo;
                    decode_channel_unit(&mut br, &mut self.unit, chs)?;
                    decode_residual_spectrum(&self.unit, out, chs);
                    reconstruct_frame(&mut self.unit, out, chs);
                    decoded_unit = true;
                }
            }
        }

        if !decoded_unit {
            out[..need].fill(0.0);
        }

        self.frame_index += 1;
        Ok(FRAME_SAMPLES)
    }

    /// Decode one ATRAC3+ frame to interleaved `i16` (`channels × 2048`).
    pub fn decode_i16(&mut self, frame: &[u8], out: &mut [i16]) -> Result<usize> {
        let chs = self.channels as usize;
        let need = chs * FRAME_SAMPLES;
        if out.len() < need {
            return Err(Error::OutputTooSmall {
                needed: need,
                available: out.len(),
            });
        }
        let mut planar = [0.0f32; 2 * FRAME_SAMPLES];
        self.decode_f32_planar(frame, &mut planar[..need])?;
        for f in 0..FRAME_SAMPLES {
            for ch in 0..chs {
                out[f * chs + ch] = f32_to_i16(planar[ch * FRAME_SAMPLES + f]);
            }
        }
        Ok(FRAME_SAMPLES)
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

        // Muted mono frame with terminator decodes cleanly to silence:
        // start=0 (1b), Mono=00 (2b), nqu-1=00000 (5b), mute=1 (1b),
        // wl_mode=00 (2b), wl[0]=000 (3b), wnd=0 (1b), gain=0 (1b),
        // tones=0 (1b), noise=0 (1b), terminator=11 (2b) -> 20 bits total.
        let mut dec = Atrac3PlusDecoder::new(1, 192).unwrap();
        let mut pkt = [0u8; 192];
        pkt[0] = 0b0000_0000;
        pkt[1] = 0b1000_0000;
        pkt[2] = 0b0011_0000;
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

    #[test]
    fn terminator_only_frame_decodes_to_silence() {
        let mut dec = Atrac3PlusDecoder::new(2, 280).unwrap();
        let mut pkt = [0u8; 280];
        pkt[0] = 0b0110_0000; // start=0, Terminator=11
        let mut out = [1i16; 2 * FRAME_SAMPLES];
        assert_eq!(dec.decode_i16(&pkt, &mut out).unwrap(), FRAME_SAMPLES);
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn reject_invalid_unit_and_nqu() {
        let mut dec = Atrac3PlusDecoder::new(2, 280).unwrap();
        let mut out = [0.0f32; 2 * FRAME_SAMPLES];

        // Mono unit in a Stereo decoder -> mismatch error
        let mut mono_pkt = [0u8; 280];
        mono_pkt[0] = 0b0000_0000;
        assert!(matches!(
            dec.decode_f32_planar(&mono_pkt, &mut out),
            Err(Error::InvalidBitstream(_))
        ));

        // Extension unit -> Unsupported
        let mut ext_pkt = [0u8; 280];
        ext_pkt[0] = 0b0100_0000;
        assert!(matches!(
            dec.decode_f32_planar(&ext_pkt, &mut out),
            Err(Error::Unsupported(_))
        ));

        // Invalid num_quant_units (29 -> nqu-1 = 28 = 0b11100)
        let mut bad_nqu = [0u8; 280];
        bad_nqu[0] = 0b0011_1100;
        assert!(matches!(
            dec.decode_f32_planar(&bad_nqu, &mut out),
            Err(Error::InvalidField { .. })
        ));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn synth_non_muted_mono_with_tones_and_gain() {
        use crate::bitreader::BitWriter;
        let mut w = BitWriter::new();
        w.write(0, 1); // start_bit = 0
        w.write(0, 2); // Mono
        w.write(0, 5); // nqu = 1 (16 spectral lines in subband 0)
        w.write(0, 1); // mute = 0
        // WL mode 0 (direct 3-bit): wl[0] = 1
        w.write(0, 2);
        w.write(1, 3);
        // SF mode 0 (direct 6-bit): sf[0] = 30
        w.write(0, 2);
        w.write(30, 6);
        // Code table: use_full_table = 0, table_type = 0, mode = 0, num_vals_flag = 0, tab = 0
        w.write(0, 1);
        w.write(0, 1);
        w.write(0, 2);
        w.write(0, 1);
        w.write(0, 2);
        // Spectrum: tab_index = 0 (group_size=1, num_coeffs=4, bits=2, signed).
        // 16 lines = 4 symbols. First code in SPEC_VLCS[0] is length 1 bit = 0 (all zeros)
        // or length 4 bits = 0b1000..; use 0b1000 (non-zero symbol) x 4.
        for _ in 0..4 {
            w.write(0b1000, 4);
        }
        // Window shape: subband 0 = 0 (1 bit = 0)
        w.write(0, 1);
        // Gain control: present=1, coded_sb-1=0 (1 sb), rep=0,
        // npoints mode=0 -> 1 point, levels mode=0 -> lev=5, loc mode=0 -> loc=8
        w.write(1, 1);
        w.write(0, 4);
        w.write(0, 1);
        w.write(0, 2);
        w.write(1, 3);
        w.write(0, 2);
        w.write(5, 4);
        w.write(0, 2);
        w.write(8, 5);
        // Tones: present=1, amplitude_mode=1, num_tone_bands=1 (VLC[0] code 0 = 1 bit '0')
        w.write(1, 1);
        w.write(1, 1);
        w.write(0, 1);
        // Envelope: has_start=0, has_stop=0
        w.write(0, 1);
        w.write(0, 1);
        // num_wavs: mode=0 (1 bit for ch 0), nw=1 (4 bits)
        w.write(0, 1);
        w.write(1, 4);
        // freq: ascending, freq_index=64 (10 bits)
        w.write(64, 10);
        // amp: mode=0 (1 bit for ch 0), amp_sf=35 (6 bits)
        w.write(0, 1);
        w.write(35, 6);
        // phase: 5 bits = 4
        w.write(4, 5);
        // Global noise: present=0
        w.write(0, 1);
        // Terminator = 11
        w.write(3, 2);

        let mut pkt = w.finish();
        pkt.resize(192, 0);

        let mut dec = Atrac3PlusDecoder::new(1, 192).unwrap();
        let mut out1 = [0.0f32; FRAME_SAMPLES];
        let mut out2 = [0.0f32; FRAME_SAMPLES];
        assert_eq!(dec.decode_f32_planar(&pkt, &mut out1).unwrap(), FRAME_SAMPLES);
        assert_eq!(dec.decode_f32_planar(&pkt, &mut out2).unwrap(), FRAME_SAMPLES);
        let energy: f32 = out2.iter().map(|v| v * v).sum();
        assert!(energy > 1e-4, "expected non-zero synthesized PCM, got energy={energy}");
        assert!(out2.iter().all(|v| v.is_finite()));

        // Reset must reproduce exact first-frame output
        dec.reset();
        let mut out1_again = [0.0f32; FRAME_SAMPLES];
        dec.decode_f32_planar(&pkt, &mut out1_again).unwrap();
        assert_eq!(out1, out1_again);
    }

    #[test]
    fn code_table_mode_3_on_ch0_is_noop() {
        let mut ctx = ChannelUnitState::new();
        ctx.used_quant_units = 4;
        ctx.channels[0].qu_wordlen[0] = 2;
        ctx.channels[0].qu_tab_idx = [0; 32];
        // table_type = 1 (1 bit), mode = 3 (0b11, 2 bits), followed by sentinel bits 0b10101
        let buf = [0b1111_0101u8, 0xAA];
        let mut br = BitReader::new(&buf);
        decode_channel_code_tab(&mut br, &mut ctx, 0).unwrap();
        assert_eq!(ctx.channels[0].table_type, 1);
        assert_eq!(ctx.channels[0].qu_tab_idx, [0; 32]);
        // Only table_type (1 bit) + mode (2 bits) = 3 bits should be consumed.
        assert_eq!(br.remaining(), 16 - 3);
        assert_eq!(br.read(5).unwrap(), 0b10101);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn synth_stereo_ch0_code_table_mode_3() {
        use crate::bitreader::BitWriter;
        let mut w = BitWriter::new();
        w.write(0, 1); // start_bit = 0
        w.write(1, 2); // Stereo
        w.write(0, 5); // nqu = 1 (16 spectral lines in subband 0)
        w.write(0, 1); // mute = 0
        // WL ch 0: mode 0, wl[0] = 0 (silent primary channel)
        w.write(0, 2);
        w.write(0, 3);
        // WL ch 1: mode 0, wl[0] = 1 (active secondary channel -> used_quant_units = 1)
        w.write(0, 2);
        w.write(1, 3);
        // SF ch 0: mode 0, sf[0] = 0
        w.write(0, 2);
        w.write(0, 6);
        // SF ch 1: mode 0, sf[0] = 30
        w.write(0, 2);
        w.write(30, 6);
        // Code table: use_full_table = 1
        w.write(1, 1);
        // CT ch 0: table_type = 0, mode = 3 (no-op on ch 0 -> 0 extra bits)
        w.write(0, 1);
        w.write(3, 2);
        // CT ch 1: table_type = 0, mode = 0, num_vals_flag = 0, tab[0] = 0 (3 bits)
        w.write(0, 1);
        w.write(0, 2);
        w.write(0, 1);
        w.write(0, 3);
        // Spectrum ch 0: wl[0] == 0 -> 0 bits
        // Spectrum ch 1: tab_index = 0 (group_size=1, num_coeffs=4, bits=2, signed), 4 symbols
        for _ in 0..4 {
            w.write(0b1000, 4);
        }
        // Stereo flags: swap_channels = 0, negate_coeffs = 0
        w.write(0, 1);
        w.write(0, 1);
        // Window shape: ch 0 = 0, ch 1 = 0
        w.write(0, 1);
        w.write(0, 1);
        // Gain control: ch 0 present = 0, ch 1 present = 0
        w.write(0, 1);
        w.write(0, 1);
        // Tones: present = 0
        w.write(0, 1);
        // Global noise: present = 0
        w.write(0, 1);
        // Terminator = 11
        w.write(3, 2);

        let mut pkt = w.finish();
        pkt.resize(280, 0);

        let mut dec = Atrac3PlusDecoder::new(2, 280).unwrap();
        let mut out1 = [0.0f32; 2 * FRAME_SAMPLES];
        let mut out2 = [0.0f32; 2 * FRAME_SAMPLES];
        assert_eq!(dec.decode_f32_planar(&pkt, &mut out1).unwrap(), FRAME_SAMPLES);
        assert_eq!(dec.decode_f32_planar(&pkt, &mut out2).unwrap(), FRAME_SAMPLES);
        let ch0_energy: f32 = out2[..FRAME_SAMPLES].iter().map(|v| v * v).sum();
        let ch1_energy: f32 = out2[FRAME_SAMPLES..].iter().map(|v| v * v).sum();
        assert_eq!(ch0_energy, 0.0);
        assert!(ch1_energy > 1e-4, "expected non-zero ch1 PCM, got {ch1_energy}");
        assert!(out2.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn wnd_shape_hist_clears_tail_when_num_subbands_shrinks() {
        use crate::bitreader::BitWriter;

        let build_mono_unit = |nqu: u32, wnd_all_ones: bool| -> alloc::vec::Vec<u8> {
            let mut w = BitWriter::new();
            w.write(nqu - 1, 5); // num_quant_units
            w.write(0, 1); // mute = 0
            // Wordlen: mode 0, all zeros -> used_quant_units = 0
            // (decode_scale_factors, decode_code_table_indexes, decode_spectrum consume 0 bits)
            w.write(0, 2);
            for _ in 0..nqu {
                w.write(0, 3);
            }
            // Window shape: present = wnd_all_ones, explicit = 0 (fill all n_sb with 1s)
            if wnd_all_ones {
                w.write(1, 1);
                w.write(0, 1);
            } else {
                w.write(0, 1);
            }
            // Gain control: present = 0
            w.write(0, 1);
            // Tones: present = 0
            w.write(0, 1);
            // Global noise: present = 0
            w.write(0, 1);
            w.finish()
        };

        let mut ctx = ChannelUnitState::new();

        // Frame 0 (cur_idx = 0): 16 subbands (nqu = 32), all wnd_shape = 1
        let f0 = build_mono_unit(32, true);
        let mut br0 = BitReader::new(&f0);
        decode_channel_unit(&mut br0, &mut ctx, 1).unwrap();
        assert_eq!(ctx.num_subbands, 16);
        assert_eq!(ctx.channels[0].wnd_shape_hist[0], [1u8; SUBBANDS]);
        ctx.swap_history(); // cur_idx -> 1

        // Frame 1 (cur_idx = 1): 16 subbands (nqu = 32), all wnd_shape = 0
        let f1 = build_mono_unit(32, false);
        let mut br1 = BitReader::new(&f1);
        decode_channel_unit(&mut br1, &mut ctx, 1).unwrap();
        assert_eq!(ctx.num_subbands, 16);
        assert_eq!(ctx.channels[0].wnd_shape_hist[1], [0u8; SUBBANDS]);
        ctx.swap_history(); // cur_idx -> 0 (slot 0 previously had all 1s!)

        // Frame 2 (cur_idx = 0): shrinks to 1 subband (nqu = 1), wnd_shape = 0
        // Tail [1..SUBBANDS] in slot 0 MUST be cleared rather than retaining stale 1s from Frame 0.
        let f2 = build_mono_unit(1, false);
        let mut br2 = BitReader::new(&f2);
        decode_channel_unit(&mut br2, &mut ctx, 1).unwrap();
        assert_eq!(ctx.num_subbands, 1);
        assert_eq!(ctx.channels[0].wnd_shape_hist[0], [0u8; SUBBANDS]);
        ctx.swap_history(); // cur_idx -> 1, prev_idx -> 0

        // Frame 3 (cur_idx = 1): expands back to 16 subbands (nqu = 32), wnd_shape = 0
        // prev_idx (slot 0) must still be all zeros across all 16 subbands.
        let f3 = build_mono_unit(32, false);
        let mut br3 = BitReader::new(&f3);
        decode_channel_unit(&mut br3, &mut ctx, 1).unwrap();
        assert_eq!(ctx.num_subbands, 16);
        assert_eq!(
            ctx.channels[0].wnd_shape_hist[ctx.prev_idx()],
            [0u8; SUBBANDS]
        );
    }
}
