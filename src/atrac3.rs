//! Sony ATRAC3 decoder (LP2 132 kbps, 105 kbps, LP4 66 kbps Joint Stereo, Mono).
//!
//! Clean-room pure-Rust implementation supporting `#![no_std]` (no heap allocation
//! required for decoding):
//! - Sound Unit bitstream parser (`0x28` header, gain control, tonal components,
//!   32 subband coding units with 7 canonical Huffman codebooks & CLC mode)
//! - Joint Stereo byte-reversed SU2 decoding, reverse matrixing with 8-sample
//!   interpolation, and channel weighting with delay line
//! - Odd-band spectral reversal, fast radix-2 512-point IMDCT with Sony's
//!   normalized raised-cosine window, gain compensation & overlap-add
//! - 3-stage 48-tap symmetric QMF synthesis filterbank

use crate::bitreader::BitReader;
use crate::huffman::ATRAC3_HUFF_BOOKS;
use crate::imdct::{imdct_unwindowed_fast, sqrt_f32};
use crate::qmf::SonyQmf4Band;
use crate::{Error, Result};

/// Samples per ATRAC3 frame per channel.
pub const FRAME_SAMPLES: usize = 1024;
/// Spectral coefficients per QMF subband.
pub const BAND_COEFFS: usize = 256;

const SUBBAND_TAB: [usize; 33] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 288, 320,
    352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 896, 1024,
];

const CLC_LENGTH_TAB: [u32; 8] = [0, 4, 3, 3, 4, 4, 5, 6];
const MANTISSA_CLC_TAB: [i32; 4] = [0, 1, -2, -1];
const MANTISSA_VLC_TAB: [i32; 18] = [
    0, 0, 0, 1, 0, -1, 1, 0, -1, 0, 1, 1, 1, -1, -1, 1, -1, -1,
];
const INV_MAX_QUANT: [f32; 8] = [
    0.0,
    1.0 / 1.5,
    1.0 / 2.5,
    1.0 / 3.5,
    1.0 / 4.5,
    1.0 / 7.5,
    1.0 / 15.5,
    1.0 / 31.5,
];
const MATRIX_COEFFS: [f32; 8] = [0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0];

/// `2^((i - 15) / 3)` for `i in 0..64` (Sony ATRAC scale-factor table).
#[allow(clippy::excessive_precision)]
static SF_TABLE: [f32; 64] = [
    0.03125, 0.0393725336, 0.0496062823, 0.0625, 0.0787450671, 0.0992125645, 0.125, 0.157490134,
    0.198425129, 0.25, 0.314980268, 0.396850258, 0.5, 0.629960537, 0.793700516, 1.0,
    1.25992107, 1.58740103, 2.0, 2.51984215, 3.17480206, 4.0, 5.0396843, 6.34960413,
    8.0, 10.0793686, 12.6992083, 16.0, 20.1587372, 25.3984165, 32.0, 40.3174744,
    50.796833, 64.0, 80.6349487, 101.593666, 128.0, 161.269897, 203.187332, 256.0,
    322.539795, 406.374664, 512.0, 645.07959, 812.749329, 1024.0, 1290.15918, 1625.49866,
    2048.0, 2580.31836, 3250.99731, 4096.0, 5160.63672, 6501.99463, 8192.0, 10321.2734,
    13003.9893, 16384.0, 20642.5469, 26007.9785, 32768.0, 41285.0938, 52015.957, 65536.0,
];

/// `2^(4 - i)` for `i in 0..16` (gain level table).
const GAIN_TAB1: [f32; 16] = [
    16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125,
    0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.001953125, 0.0009765625, 0.00048828125,
];

/// `2^((i - 15) * -0.125)` for `i in 0..31` (gain interpolation multiplier table).
#[allow(clippy::excessive_precision)]
static GAIN_TAB2: [f32; 31] = [
    3.6680162, 3.36358571, 3.08442163, 2.82842708, 2.59367919, 2.37841415, 2.18101549, 2.0,
    1.8340081, 1.68179286, 1.54221082, 1.41421354, 1.29683959, 1.18920708, 1.09050775, 1.0,
    0.917004049, 0.840896428, 0.771105409, 0.707106769, 0.648419797, 0.594603539, 0.545253873, 0.5,
    0.458502024, 0.420448214, 0.385552704, 0.353553385, 0.324209899, 0.297301769, 0.272626936,
];

/// First half of the symmetric Sony ATRAC3 normalized raised-cosine 512-point MDCT window.
/// `win[511 - i] == win[i]` for `i in 0..256`.
#[allow(clippy::excessive_precision)]
static MDCT_WINDOW_HALF: [f32; 256] = [
    9.4125362e-06, 8.47234551e-05, 0.000235401996, 0.000461561605, 0.000763372518, 0.00114106189, 0.00159491366, 0.00212526903,
    0.00273252674, 0.00341714243, 0.0041796295, 0.00502056023, 0.00594056305, 0.00694032712, 0.00802059844, 0.00918218307,
    0.0104259457, 0.0117528113, 0.013163765, 0.0146598509, 0.0162421763, 0.0179119054, 0.0196702685, 0.0215185545,
    0.0234581176, 0.0254903678, 0.0276167858, 0.0298389122, 0.032158345, 0.0345767587, 0.0370958745, 0.0397174954,
    0.0424434692, 0.0452757254, 0.0482162461, 0.0512670763, 0.054430332, 0.0577081852, 0.0611028746, 0.064616695,
    0.0682520047, 0.0720112324, 0.0758968443, 0.079911381, 0.0840574428, 0.0883376598, 0.092754744, 0.0973114371,
    0.102010548, 0.106854908, 0.111847408, 0.116990976, 0.122288562, 0.12774317, 0.133357808, 0.13913551,
    0.145079345, 0.151192367, 0.157477647, 0.163938269, 0.170577258, 0.177397683, 0.18440254, 0.191594809,
    0.198977426, 0.206553251, 0.214325085, 0.222295657, 0.230467603, 0.238843441, 0.247425586, 0.256216317,
    0.265217721, 0.274431765, 0.283860207, 0.293504626, 0.303366333, 0.313446492, 0.323745877, 0.334265083,
    0.34500435, 0.355963618, 0.367142469, 0.378540128, 0.390155435, 0.401986808, 0.414032251, 0.426289231,
    0.438754857, 0.451425672, 0.464297712, 0.477366447, 0.490626842, 0.504073262, 0.51769948, 0.531498671,
    0.545463383, 0.559585571, 0.573856592, 0.588267088, 0.602807105, 0.617466092, 0.632232785, 0.647095382,
    0.662041485, 0.677058041, 0.692131519, 0.707247794, 0.722392261, 0.737549782, 0.752704859, 0.767841518,
    0.782943487, 0.797994256, 0.812976897, 0.827874422, 0.842669785, 0.857345581, 0.871884763, 0.886270046,
    0.900484443, 0.914511085, 0.928333402, 0.941935122, 0.95530045, 0.968413949, 0.981260836, 0.993826687,
    1.00609803, 1.01806176, 1.02970588, 1.04101896, 1.05199039, 1.06261039, 1.07287049, 1.0827626,
    1.09227991, 1.10141647, 1.11016726, 1.11852849, 1.12649691, 1.13407052, 1.14124835, 1.14803004,
    1.15441644, 1.16040921, 1.16601062, 1.171224, 1.17605352, 1.18050385, 1.18458045, 1.18828964,
    1.19163787, 1.19463265, 1.19728172, 1.19959319, 1.20157599, 1.20323908, 1.20459175, 1.20564377,
    1.20640492, 1.20688522, 1.20709503, 1.2070446, 1.20674443, 1.20620489, 1.20543647, 1.20444942,
    1.20325434, 1.2018615, 1.2002809, 1.19852281, 1.1965971, 1.19451344, 1.19228137, 1.18991041,
    1.18740964, 1.18478787, 1.18205404, 1.17921662, 1.17628372, 1.17326343, 1.17016339, 1.16699123,
    1.16375411, 1.16045904, 1.15711284, 1.15372193, 1.15029252, 1.14683056, 1.14334202, 1.13983238,
    1.13630676, 1.1327703, 1.12922788, 1.12568414, 1.12214351, 1.11861014, 1.11508799, 1.11158097,
    1.10809278, 1.10462677, 1.10118616, 1.09777427, 1.09439385, 1.09104788, 1.08773887, 1.08446932,
    1.08124173, 1.07805824, 1.07492101, 1.07183194, 1.06879306, 1.06580603, 1.06287265, 1.05999434,
    1.05717266, 1.05440903, 1.05170465, 1.0490607, 1.04647851, 1.04395902, 1.04150331, 1.03911221,
    1.03678679, 1.03452766, 1.03233564, 1.03021145, 1.0281558, 1.0261693, 1.02425241, 1.02240586,
    1.02062988, 1.01892519, 1.01729202, 1.01573086, 1.01424205, 1.01282597, 1.01148283, 1.0102129,
    1.00901651, 1.00789392, 1.00684536, 1.00587082, 1.00497067, 1.00414503, 1.00339389, 1.00271773,
    1.00211632, 1.00158989, 1.00113845, 1.00076222, 1.0004611, 1.00023532, 1.00008476, 1.00000942,
];

#[derive(Debug, Clone, Copy, Default)]
struct GainInfo {
    num_points: usize,
    lev_code: [u8; 7],
    loc_code: [u8; 7],
}

#[derive(Debug, Clone, Copy, Default)]
struct TonalComponent {
    pos: usize,
    num_coefs: usize,
    coeffs: [f32; 8],
}

#[derive(Debug, Clone)]
struct ChannelState {
    prev_buf: [[f32; 256]; 4],
    gc_prev: [GainInfo; 4],
    qmf: SonyQmf4Band,
}

impl ChannelState {
    fn new() -> Self {
        Self {
            prev_buf: [[0.0; 256]; 4],
            gc_prev: [GainInfo::default(); 4],
            qmf: SonyQmf4Band::new(),
        }
    }

    fn reset(&mut self) {
        self.prev_buf = [[0.0; 256]; 4];
        self.gc_prev = [GainInfo::default(); 4];
        self.qmf.reset();
    }
}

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

/// Streaming Sony ATRAC3 decoder. `Send + Sync` (plain owned buffers, zero heap allocs).
#[derive(Debug, Clone)]
pub struct Atrac3Decoder {
    channels: u16,
    frame_bytes: usize,
    mode: Atrac3Mode,
    joint: bool,
    ch_state: [ChannelState; 2],
    // Joint stereo delay state
    weighting_delay: [u8; 6],
    matrix_coeff_prev: [u8; 4],
    matrix_coeff_now: [u8; 4],
    matrix_coeff_next: [u8; 4],
    frame_index: u64,
}

impl Atrac3Decoder {
    /// Create a decoder. `frame_bytes` is the coded frame size (e.g. 384 LP2, 304 105k, 192 LP4).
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
        if !joint && channels == 2 && frame_bytes % 2 != 0 {
            return Err(Error::InvalidField {
                what: "atrac3 stereo frame_bytes",
                value: frame_bytes as u64,
            });
        }
        Ok(Self {
            channels,
            frame_bytes,
            mode,
            joint,
            ch_state: [ChannelState::new(), ChannelState::new()],
            weighting_delay: [0, 7, 0, 7, 0, 7],
            matrix_coeff_prev: [3; 4],
            matrix_coeff_now: [3; 4],
            matrix_coeff_next: [3; 4],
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

    /// Clear all overlap, gain-control, QMF, and joint-stereo delay state.
    pub fn reset(&mut self) {
        self.ch_state[0].reset();
        self.ch_state[1].reset();
        self.weighting_delay = [0, 7, 0, 7, 0, 7];
        self.matrix_coeff_prev = [3; 4];
        self.matrix_coeff_now = [3; 4];
        self.matrix_coeff_next = [3; 4];
        self.frame_index = 0;
    }

    fn read_quant_spectral_coeffs(
        &self,
        br: &mut BitReader<'_>,
        selector: usize,
        coding_mode: u32,
        mantissas: &mut [i32],
        num_codes: usize,
    ) -> Result<()> {
        if selector == 0 || selector > 7 {
            return Err(Error::InvalidBitstream("atrac3 invalid spectral selector"));
        }
        if selector == 1 {
            let pairs = num_codes / 2;
            if coding_mode != 0 {
                // CLC: 4 bits per pair of mantissas
                for i in 0..pairs {
                    let c = br.read(4)? as usize;
                    mantissas[2 * i] = MANTISSA_CLC_TAB[c >> 2];
                    mantissas[2 * i + 1] = MANTISSA_CLC_TAB[c & 3];
                }
            } else {
                // VLC: Huffman table 1 yields a pair of mantissas
                let book = &ATRAC3_HUFF_BOOKS[0];
                for i in 0..pairs {
                    let sym = book.decode(br)? as usize;
                    mantissas[2 * i] = MANTISSA_VLC_TAB[2 * sym];
                    mantissas[2 * i + 1] = MANTISSA_VLC_TAB[2 * sym + 1];
                }
            }
            if num_codes % 2 == 1 {
                mantissas[num_codes - 1] = 0;
            }
        } else if coding_mode != 0 {
            // CLC: signed fixed-width codes
            let nbits = CLC_LENGTH_TAB[selector];
            for slot in mantissas.iter_mut().take(num_codes) {
                *slot = br.read_signed(nbits)?;
            }
        } else {
            // VLC: canonical Huffman table `selector`
            let book = &ATRAC3_HUFF_BOOKS[selector - 1];
            for slot in mantissas.iter_mut().take(num_codes) {
                let sym = book.decode(br)? as i32 + 1;
                let mag = sym >> 1;
                *slot = if (sym & 1) != 0 { -mag } else { mag };
            }
        }
        Ok(())
    }

    fn decode_gain_control(
        br: &mut BitReader<'_>,
        num_bands: usize,
        gains: &mut [GainInfo; 4],
    ) -> Result<()> {
        for g in gains.iter_mut() {
            g.num_points = 0;
        }
        for gain in gains.iter_mut().take(num_bands + 1) {
            let num_points = br.read(3)? as usize;
            gain.num_points = num_points;
            for j in 0..num_points {
                let lev = br.read(4)? as u8;
                let loc = br.read(5)? as u8;
                if j > 0 && loc <= gain.loc_code[j - 1] {
                    return Err(Error::InvalidBitstream("atrac3 non-increasing gain loc"));
                }
                gain.lev_code[j] = lev;
                gain.loc_code[j] = loc;
            }
        }
        Ok(())
    }

    fn decode_tonal_components(
        &self,
        br: &mut BitReader<'_>,
        num_bands: usize,
        components: &mut [TonalComponent; 64],
    ) -> Result<usize> {
        let nb_components = br.read(5)? as usize;
        if nb_components == 0 {
            return Ok(0);
        }
        let coding_mode_selector = br.read(2)?;
        if coding_mode_selector == 2 {
            return Err(Error::InvalidBitstream("atrac3 invalid tonal coding mode 2"));
        }
        let mut coding_mode = coding_mode_selector & 1;
        let mut component_count = 0usize;
        let mut band_flags = [false; 4];
        let mut mantissas = [0i32; 8];

        for _ in 0..nb_components {
            for flag in band_flags.iter_mut().take(num_bands + 1) {
                *flag = br.read_bit()?;
            }
            let coded_values_per_component = br.read(3)? as usize;
            let quant_step_index = br.read(3)? as usize;
            if coding_mode_selector == 3 {
                coding_mode = br.read(1)?;
            }
            for b in 0..(num_bands + 1) * 4 {
                if band_flags[b >> 2] {
                    let num_coded_tones = br.read(3)? as usize;
                    for _ in 0..num_coded_tones {
                        let sf_index = br.read(6)? as usize;
                        if component_count >= 64 {
                            return Err(Error::InvalidBitstream("atrac3 too many tonal components"));
                        }
                        let pos = b * 64 + br.read(6)? as usize;
                        let max_coded = FRAME_SAMPLES.saturating_sub(pos);
                        let coded_values = (coded_values_per_component + 1).min(max_coded);
                        let scale = SF_TABLE[sf_index] * INV_MAX_QUANT[quant_step_index];
                        if quant_step_index != 0 {
                            self.read_quant_spectral_coeffs(
                                br,
                                quant_step_index,
                                coding_mode,
                                &mut mantissas,
                                coded_values,
                            )?;
                        } else {
                            mantissas[..coded_values].fill(0);
                        }
                        let cmp = &mut components[component_count];
                        cmp.pos = pos;
                        cmp.num_coefs = coded_values;
                        for (m, &val) in mantissas.iter().enumerate().take(coded_values) {
                            cmp.coeffs[m] = val as f32 * scale;
                        }
                        component_count += 1;
                    }
                }
            }
        }
        Ok(component_count)
    }

    fn decode_spectrum(&self, br: &mut BitReader<'_>, spectrum: &mut [f32; FRAME_SAMPLES]) -> Result<()> {
        spectrum.fill(0.0);
        let num_subbands = br.read(5)? as usize;
        let coding_mode = br.read(1)?;

        let mut vlc_index = [0usize; 32];
        for slot in vlc_index.iter_mut().take(num_subbands + 1) {
            *slot = br.read(3)? as usize;
        }
        let mut sf_index = [0usize; 32];
        for i in 0..=num_subbands {
            if vlc_index[i] != 0 {
                sf_index[i] = br.read(6)? as usize;
            }
        }

        let mut mantissas = [0i32; 128];
        for i in 0..=num_subbands {
            let sel = vlc_index[i];
            if sel == 0 {
                continue;
            }
            let first = SUBBAND_TAB[i];
            let last = SUBBAND_TAB[i + 1];
            let size = last - first;
            self.read_quant_spectral_coeffs(br, sel, coding_mode, &mut mantissas, size)?;
            let scale = SF_TABLE[sf_index[i]] * INV_MAX_QUANT[sel];
            for j in 0..size {
                spectrum[first + j] = mantissas[j] as f32 * scale;
            }
        }
        Ok(())
    }

    fn gain_compensate(
        &self,
        im: &[f32; 512],
        prev: &mut [f32; 256],
        gc_now: &GainInfo,
        gc_next: &GainInfo,
        out: &mut [f32; 256],
    ) {
        let gc_scale = if gc_next.num_points > 0 {
            GAIN_TAB1[gc_next.lev_code[0] as usize]
        } else {
            1.0
        };
        if gc_now.num_points == 0 {
            for p in 0..256 {
                out[p] = im[p] * gc_scale + prev[p];
            }
        } else {
            let mut p = 0usize;
            for i in 0..gc_now.num_points {
                let lastpos = (gc_now.loc_code[i] as usize) << 3;
                let lv = gc_now.lev_code[i] as usize;
                let mut lev = GAIN_TAB1[lv];
                let nxt = if i + 1 < gc_now.num_points {
                    gc_now.lev_code[i + 1] as i32
                } else {
                    4
                };
                let ginc = GAIN_TAB2[(nxt - lv as i32 + 15) as usize];
                while p < lastpos && p < 256 {
                    out[p] = (im[p] * gc_scale + prev[p]) * lev;
                    p += 1;
                }
                let ramp_end = (lastpos + 8).min(256);
                while p < ramp_end {
                    out[p] = (im[p] * gc_scale + prev[p]) * lev;
                    lev *= ginc;
                    p += 1;
                }
            }
            while p < 256 {
                out[p] = im[p] * gc_scale + prev[p];
                p += 1;
            }
        }
        prev.copy_from_slice(&im[256..512]);
    }

    /// Decode one channel Sound Unit into 4 subbands × 256 time-domain samples.
    fn decode_channel_sound_unit(
        &mut self,
        br: &mut BitReader<'_>,
        ch: usize,
        is_joint_su2: bool,
        bands_out: &mut [[f32; 256]; 4],
    ) -> Result<()> {
        if is_joint_su2 {
            // Shift joint-stereo delay lines and read 14-bit joint header from SU2.
            self.weighting_delay.copy_within(2..6, 0);
            self.weighting_delay[4] = br.read(1)? as u8;
            self.weighting_delay[5] = br.read(3)? as u8;
            for i in 0..4 {
                self.matrix_coeff_prev[i] = self.matrix_coeff_now[i];
                self.matrix_coeff_now[i] = self.matrix_coeff_next[i];
                self.matrix_coeff_next[i] = br.read(2)? as u8;
            }
            let _ = br.read(2)?;
        } else {
            let id = br.read(6)?;
            if id != 0x28 {
                return Err(Error::InvalidBitstream("atrac3 bad sound unit id"));
            }
        }

        let num_bands = br.read(2)? as usize;
        let mut gc_next = [GainInfo::default(); 4];
        Self::decode_gain_control(br, num_bands, &mut gc_next)?;

        let mut tones = [TonalComponent::default(); 64];
        let num_tones = self.decode_tonal_components(br, num_bands, &mut tones)?;

        let mut spectrum = [0.0f32; FRAME_SAMPLES];
        self.decode_spectrum(br, &mut spectrum)?;

        for cmp in tones.iter().take(num_tones) {
            for j in 0..cmp.num_coefs {
                spectrum[cmp.pos + j] += cmp.coeffs[j];
            }
        }

        // IMDCT + window + gain compensation per QMF band
        let mut band_spec = [0.0f32; 256];
        let mut im_buf = [0.0f32; 512];
        for b in 0..4 {
            band_spec.copy_from_slice(&spectrum[b * 256..(b + 1) * 256]);
            if (b & 1) != 0 {
                band_spec.reverse();
            }
            imdct_unwindowed_fast(&band_spec, &mut im_buf, -1.0 / 32768.0);
            for (i, &win_v) in MDCT_WINDOW_HALF.iter().enumerate() {
                im_buf[i] *= win_v;
                im_buf[511 - i] *= win_v;
            }
            let gc_now = self.ch_state[ch].gc_prev[b];
            let mut prev = self.ch_state[ch].prev_buf[b];
            self.gain_compensate(&im_buf, &mut prev, &gc_now, &gc_next[b], &mut bands_out[b]);
            self.ch_state[ch].prev_buf[b] = prev;
            self.ch_state[ch].gc_prev[b] = gc_next[b];
        }
        Ok(())
    }

    fn reverse_matrixing(&self, su1: &mut [[f32; 256]; 4], su2: &mut [[f32; 256]; 4]) {
        for b in 0..4 {
            let s1 = self.matrix_coeff_prev[b] as usize;
            let s2 = self.matrix_coeff_now[b] as usize;
            let mc1_l = MATRIX_COEFFS[s1 * 2];
            let mc1_r = MATRIX_COEFFS[s1 * 2 + 1];
            let mc2_l = MATRIX_COEFFS[s2 * 2];
            let mc2_r = MATRIX_COEFFS[s2 * 2 + 1];

            let start = if s1 != s2 {
                for n in 0..8 {
                    let frac = n as f32 * 0.125;
                    let ml = mc1_l + frac * (mc2_l - mc1_l);
                    let mr = mc1_r + frac * (mc2_r - mc1_r);
                    let c1 = su1[b][n];
                    let c2 = su2[b][n];
                    let c2_new = c1 * ml + c2 * mr;
                    su1[b][n] = c2_new;
                    su2[b][n] = c1 * 2.0 - c2_new;
                }
                8
            } else {
                0
            };

            for n in start..256 {
                let c1 = su1[b][n];
                let c2 = su2[b][n];
                let c2_new = c1 * mc2_l + c2 * mc2_r;
                su1[b][n] = c2_new;
                su2[b][n] = c1 * 2.0 - c2_new;
            }
        }
    }

    fn channel_weighting(&self, su1: &mut [[f32; 256]; 4], su2: &mut [[f32; 256]; 4]) {
        if self.weighting_delay[1] == 7 && self.weighting_delay[3] == 7 {
            return;
        }
        let w0 = get_channel_weights(self.weighting_delay[1], self.weighting_delay[0]);
        let w1 = get_channel_weights(self.weighting_delay[3], self.weighting_delay[2]);
        for b in 1..4 {
            for n in 0..8 {
                let frac = n as f32 * 0.125;
                su1[b][n] *= w0[0] + frac * (w1[0] - w0[0]);
                su2[b][n] *= w0[1] + frac * (w1[1] - w0[1]);
            }
            for n in 8..256 {
                su1[b][n] *= w1[0];
                su2[b][n] *= w1[1];
            }
        }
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

        if self.joint {
            let mut su1_bands = [[0.0f32; 256]; 4];
            let mut su2_bands = [[0.0f32; 256]; 4];
            let mut br1 = BitReader::new(frame);
            self.decode_channel_sound_unit(&mut br1, 0, false, &mut su1_bands)?;

            // SU2 is stored byte-reversed from the end of the joint frame.
            let mut rev = [0u8; 1024];
            for i in 0..self.frame_bytes {
                rev[i] = frame[self.frame_bytes - 1 - i];
            }
            let mut br2 = BitReader::new(&rev[..self.frame_bytes]);
            self.decode_channel_sound_unit(&mut br2, 1, true, &mut su2_bands)?;

            self.reverse_matrixing(&mut su1_bands, &mut su2_bands);
            self.channel_weighting(&mut su1_bands, &mut su2_bands);

            let mut pcm0 = [0.0f32; FRAME_SAMPLES];
            let mut pcm1 = [0.0f32; FRAME_SAMPLES];
            self.ch_state[0].qmf.synthesize(&su1_bands, &mut pcm0);
            self.ch_state[1].qmf.synthesize(&su2_bands, &mut pcm1);
            out[0..FRAME_SAMPLES].copy_from_slice(&pcm0);
            out[FRAME_SAMPLES..2 * FRAME_SAMPLES].copy_from_slice(&pcm1);
        } else {
            let su_bytes = self.frame_bytes / self.channels as usize;
            let mut bands = [[0.0f32; 256]; 4];
            let mut pcm = [0.0f32; FRAME_SAMPLES];
            for ch in 0..self.channels as usize {
                let mut br = BitReader::new(&frame[ch * su_bytes..(ch + 1) * su_bytes]);
                self.decode_channel_sound_unit(&mut br, ch, false, &mut bands)?;
                self.ch_state[ch].qmf.synthesize(&bands, &mut pcm);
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
        let mut tmp = [0.0f32; 2 * FRAME_SAMPLES];
        self.decode_f32_planar(frame, &mut tmp[..need])?;
        let chs = self.channels as usize;
        for f in 0..FRAME_SAMPLES {
            for ch in 0..chs {
                out[f * chs + ch] = f32_to_i16(tmp[ch * FRAME_SAMPLES + f]);
            }
        }
        Ok(FRAME_SAMPLES)
    }
}

fn get_channel_weights(index: u8, flag: u8) -> [f32; 2] {
    if index == 7 {
        return [1.0, 1.0];
    }
    let w0 = (index & 7) as f32 / 7.0;
    let w1 = sqrt_f32(2.0 - w0 * w0);
    if flag != 0 {
        [w1, w0]
    } else {
        [w0, w1]
    }
}

/// Convert normalized `f32` sample to `i16` (rounded/clamped).
pub fn f32_to_i16(v: f32) -> i16 {
    let s = v * 32768.0;
    if s >= 32767.0 {
        32767
    } else if s <= -32768.0 {
        -32768
    } else if s >= 0.0 {
        (s + 0.5) as i16
    } else {
        (s - 0.5) as i16
    }
}

/// Synthesise a valid Sony ATRAC3 frame (test helper, clean-room).
#[cfg(all(test, feature = "alloc"))]
pub(crate) fn synth_frame(channels: u16, joint: bool, seed: u32) -> alloc::vec::Vec<u8> {
    use crate::bitreader::BitWriter;
    let books = &ATRAC3_HUFF_BOOKS;
    let mut state = seed.wrapping_add(1);
    let mut next_u32 = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 24
    };

    let mut build_su = |is_su2: bool| -> alloc::vec::Vec<u8> {
        let mut w = BitWriter::new();
        if is_su2 {
            // 14-bit joint header: w_flag=0, w_idx=7, mc=[3,3,3,3], pad=3
            w.write(0, 1);
            w.write(7, 3);
            for _ in 0..4 {
                w.write(3, 2);
            }
            w.write(3, 2);
        } else {
            w.write(0x28, 6);
        }
        w.write(0, 2); // num_bands = 0 (1 active QMF band)
        w.write(0, 3); // 0 gain control points
        w.write(0, 5); // 0 tonal components
        w.write(3, 5); // num_subbands = 3 (4 coding units: 32 coeffs)
        w.write(0, 1); // VLC mode
        // selectors: [2, 2, 0, 0]
        w.write(2, 3);
        w.write(2, 3);
        w.write(0, 3);
        w.write(0, 3);
        // scalefactors for units 0 and 1
        w.write(24, 6);
        w.write(20, 6);
        // 16 coeffs in book 2 (selector 2 -> index 1)
        for _ in 0..16 {
            let sym = (next_u32() % 5) as u16;
            books[1].encode(&mut w, sym).unwrap();
        }
        w.finish()
    };

    if joint {
        let mut frame = alloc::vec![0u8; 192];
        let su1 = build_su(false);
        let su2 = build_su(true);
        let n1 = su1.len().min(96);
        frame[..n1].copy_from_slice(&su1[..n1]);
        let n2 = su2.len().min(96);
        for i in 0..n2 {
            frame[191 - i] = su2[i];
        }
        frame
    } else if channels == 2 {
        let mut frame = alloc::vec![0u8; 384];
        let su1 = build_su(false);
        let su2 = build_su(false);
        let n1 = su1.len().min(192);
        let n2 = su2.len().min(192);
        frame[..n1].copy_from_slice(&su1[..n1]);
        frame[192..192 + n2].copy_from_slice(&su2[..n2]);
        frame
    } else {
        let mut frame = alloc::vec![0u8; 192];
        let su1 = build_su(false);
        let n1 = su1.len().min(192);
        frame[..n1].copy_from_slice(&su1[..n1]);
        frame
    }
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
        let frame = synth_frame(2, false, 42);
        let mut d = Atrac3Decoder::new(2, 384).unwrap();
        let mut out = alloc::vec![0.0f32; 2048];
        assert_eq!(d.decode_f32_planar(&frame, &mut out).unwrap(), 1024);
        assert!(d.decode_f32_planar(&frame[..10], &mut out).is_err());
        let mut i16o = alloc::vec![0i16; 2048];
        d.reset();
        assert_eq!(d.decode_i16(&frame, &mut i16o).unwrap(), 1024);
        assert_eq!(d.frame_index(), 1);
    }

    #[test]
    fn channel_weighting_interpolates_per_channel_across_frames() {
        let mut d = Atrac3Decoder::new(2, 192).unwrap();
        // Transition from (flag=0, idx=2) -> (flag=1, idx=5)
        d.weighting_delay = [0, 2, 1, 5, 0, 7];
        let w0 = get_channel_weights(2, 0);
        let w1 = get_channel_weights(5, 1);
        let mut su1 = [[1.0f32; 256]; 4];
        let mut su2 = [[1.0f32; 256]; 4];
        d.channel_weighting(&mut su1, &mut su2);
        // Band 0 is untouched
        assert_eq!(su1[0][0], 1.0);
        assert_eq!(su2[0][0], 1.0);
        // Bands 1..4 ramp su1 from w0[0]->w1[0] and su2 from w0[1]->w1[1] over n=0..8, then hold w1
        for b in 1..4 {
            assert!((su1[b][0] - w0[0]).abs() < 1e-6);
            assert!((su2[b][0] - w0[1]).abs() < 1e-6);
            let mid_su1 = 0.5 * (w0[0] + w1[0]);
            let mid_su2 = 0.5 * (w0[1] + w1[1]);
            assert!((su1[b][4] - mid_su1).abs() < 1e-6);
            assert!((su2[b][4] - mid_su2).abs() < 1e-6);
            assert!((su1[b][8] - w1[0]).abs() < 1e-6);
            assert!((su2[b][8] - w1[1]).abs() < 1e-6);
            // Smooth step from sample 7 to sample 8
            let step1 = (w1[0] - w0[0]) * 0.125;
            let step2 = (w1[1] - w0[1]) * 0.125;
            assert!(((su1[b][8] - su1[b][7]) - step1).abs() < 1e-5);
            assert!(((su2[b][8] - su2[b][7]) - step2).abs() < 1e-5);
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn joint_and_mono_decode() {
        for (ch, fb, joint) in [(1u16, 192usize, false), (2, 192, true)] {
            let frame = synth_frame(ch, joint, 7);
            let mut d = Atrac3Decoder::new(ch, fb).unwrap();
            let mut out = alloc::vec![0.0f32; ch as usize * 1024];
            assert!(d.decode_f32_planar(&frame, &mut out).is_ok());
        }
    }
}
