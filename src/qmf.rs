//! QMF filterbanks: Sony ATRAC3 3-stage 48-tap symmetric QMF synthesis bank
//! and generic 4-band cosine-modulated QMF utilities.

use crate::imdct::{cos_f32, sin_f32, PI};

/// Prototype length.
pub const PROTO_LEN: usize = 48;
/// Number of subbands.
pub const BANDS: usize = 4;

/// Sony ATRAC3 48-tap QMF symmetric half-prototype (24 taps, scaled by 2.0 in synthesis).
#[allow(clippy::excessive_precision)]
pub const SONY_QMF_48TAP_HALF: [f32; 24] = [
    -0.000_014_619_07,
    -0.000_092_054_79,
    -0.000_056_157_569,
    0.000_301_172_69,
    0.000_242_251_9,
    -0.000_852_938_97,
    -0.000_520_557_4,
    0.002_034_016_9,
    0.000_783_338_91,
    -0.004_215_386_2,
    -0.000_756_149_88,
    0.007_840_294_4,
    -0.000_061_169_922,
    -0.013_441_62,
    0.002_462_682_1,
    0.021_736_089,
    -0.007_801_671,
    -0.034_090_221,
    0.018_809_49,
    0.054_326_009,
    -0.043_596_379,
    -0.099_384_367,
    0.132_079_09,
    0.464_241_59,
];

/// Full 48-tap Sony ATRAC3 QMF synthesis window (`SONY_QMF_48TAP_HALF * 2.0`, mirrored).
pub const fn sony_qmf_window() -> [f32; PROTO_LEN] {
    let mut w = [0.0f32; PROTO_LEN];
    let mut i = 0usize;
    while i < 24 {
        let s = SONY_QMF_48TAP_HALF[i] * 2.0;
        w[i] = s;
        w[47 - i] = s;
        i += 1;
    }
    w
}

const SONY_QMF_WIN: [f32; PROTO_LEN] = sony_qmf_window();

/// Single-stage 2-band Sony ATRAC3 inverse QMF synthesis (`n_in` samples per band
/// -> `2 * n_in` output samples), updating the 46-sample delay line in place.
///
/// `temp` must have length at least `46 + 2 * n_in`.
pub fn sony_iqmf(
    in_lo: &[f32],
    in_hi: &[f32],
    out: &mut [f32],
    delay: &mut [f32; 46],
    temp: &mut [f32],
) {
    let n_in = in_lo.len();
    debug_assert_eq!(in_hi.len(), n_in);
    debug_assert_eq!(out.len(), 2 * n_in);
    debug_assert!(temp.len() >= 46 + 2 * n_in);

    temp[..46].copy_from_slice(delay);
    for i in 0..n_in {
        temp[46 + 2 * i] = in_lo[i] + in_hi[i];
        temp[46 + 2 * i + 1] = in_lo[i] - in_hi[i];
    }

    for j in 0..n_in {
        let base = 2 * j;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut k = 0usize;
        while k < 48 {
            s1 += temp[base + k] * SONY_QMF_WIN[k];
            s2 += temp[base + k + 1] * SONY_QMF_WIN[k + 1];
            k += 2;
        }
        out[2 * j] = s2;
        out[2 * j + 1] = s1;
    }

    delay.copy_from_slice(&temp[2 * n_in..2 * n_in + 46]);
}

/// Stateful 3-stage 4-band Sony ATRAC3 QMF synthesis filterbank for one channel.
#[derive(Debug, Clone)]
pub struct SonyQmf4Band {
    delay_lo: [f32; 46],
    delay_hi: [f32; 46],
    delay_out: [f32; 46],
}

impl SonyQmf4Band {
    /// Create a zero-initialized 4-band synthesis filterbank.
    pub fn new() -> Self {
        Self {
            delay_lo: [0.0; 46],
            delay_hi: [0.0; 46],
            delay_out: [0.0; 46],
        }
    }

    /// Clear all delay lines.
    pub fn reset(&mut self) {
        self.delay_lo = [0.0; 46];
        self.delay_hi = [0.0; 46];
        self.delay_out = [0.0; 46];
    }

    /// Synthesise 4 subbands of 256 samples into 1024 full-band samples.
    ///
    /// Note: per Sony ATRAC3's QMF tree, the upper stage takes `(band3, band2)`
    /// because the outer QMF stage mirrors the high-pass half-spectrum.
    pub fn synthesize(&mut self, bands: &[[f32; 256]; 4], out: &mut [f32; 1024]) {
        let mut lo = [0.0f32; 512];
        let mut hi = [0.0f32; 512];
        let mut temp = [0.0f32; 46 + 1024];
        sony_iqmf(
            &bands[0],
            &bands[1],
            &mut lo,
            &mut self.delay_lo,
            &mut temp[..46 + 512],
        );
        sony_iqmf(
            &bands[3],
            &bands[2],
            &mut hi,
            &mut self.delay_hi,
            &mut temp[..46 + 512],
        );
        sony_iqmf(&lo, &hi, out, &mut self.delay_out, &mut temp);
    }
}

impl Default for SonyQmf4Band {
    fn default() -> Self {
        Self::new()
    }
}

/// 48-tap symmetric lowpass prototype (windowed sinc, Hamming), normalised.
pub fn prototype() -> [f32; PROTO_LEN] {
    let mut h = [0.0f32; PROTO_LEN];
    let mid = (PROTO_LEN as f32 - 1.0) / 2.0;
    for (i, v) in h.iter_mut().enumerate() {
        let d = i as f32 - mid;
        let sinc = if d.abs() < 1e-6 {
            0.25
        } else {
            sin_f32(PI * 0.25 * d) / (PI * d)
        };
        let w = 0.54 - 0.46 * cos_f32(2.0 * PI * i as f32 / (PROTO_LEN as f32 - 1.0));
        *v = sinc * w;
    }
    for i in 0..PROTO_LEN / 2 {
        let a = 0.5 * (h[i] + h[PROTO_LEN - 1 - i]);
        h[i] = a;
        h[PROTO_LEN - 1 - i] = a;
    }
    h
}

fn analysis_filter(h: &[f32; PROTO_LEN], k: usize, out: &mut [f32; PROTO_LEN]) {
    for n in 0..PROTO_LEN {
        let phase = (2 * k + 1) as f32 * PI / 8.0 * (n as f32 - 23.5);
        out[n] = 2.0 * h[n] * cos_f32(phase);
    }
}

/// QMF analysis: `input` (1024) → `bands` (4 × 256), decimation by 4.
pub fn qmf_analysis(input: &[f32; 1024], bands: &mut [[f32; 256]; BANDS]) {
    let h = prototype();
    let mut filt = [[0.0f32; PROTO_LEN]; BANDS];
    for (k, f) in filt.iter_mut().enumerate() {
        analysis_filter(&h, k, f);
    }
    for (k, band) in bands.iter_mut().enumerate() {
        for (m, dst) in band.iter_mut().enumerate() {
            let center = m * 4;
            let mut acc = 0.0f32;
            for (n, &tap) in filt[k].iter().enumerate() {
                let idx = center as isize + (PROTO_LEN as isize - 1 - n as isize) - 24;
                if idx >= 0 && (idx as usize) < 1024 {
                    acc += tap * input[idx as usize];
                }
            }
            *dst = acc;
        }
    }
}

/// QMF synthesis: `bands` (4 × 256) → `out` (1024). Adjoint of analysis × 2.
pub fn qmf_synthesis(bands: &[[f32; 256]; BANDS], out: &mut [f32; 1024]) {
    let h = prototype();
    let mut filt = [[0.0f32; PROTO_LEN]; BANDS];
    for (k, f) in filt.iter_mut().enumerate() {
        analysis_filter(&h, k, f);
    }
    out.iter_mut().for_each(|v| *v = 0.0);
    for (k, band) in bands.iter().enumerate() {
        for (m, &s) in band.iter().enumerate() {
            if s == 0.0 {
                continue;
            }
            let center = m * 4;
            for (n, &tap) in filt[k].iter().enumerate() {
                let idx = center as isize + (PROTO_LEN as isize - 1 - n as isize) - 24;
                if idx >= 0 && (idx as usize) < 1024 {
                    out[idx as usize] += tap * s * 0.5;
                }
            }
        }
    }
}

/// Stateful synthesis wrapper matching decoder usage.
#[derive(Debug, Clone)]
pub struct QmfSynthesis {
    _priv: (),
}

impl QmfSynthesis {
    /// Create a synthesis bank.
    pub fn new() -> Self {
        Self { _priv: () }
    }
    /// Synthesise one frame.
    pub fn process(&mut self, bands: &[[f32; 256]; BANDS], out: &mut [f32; 1024]) {
        qmf_synthesis(bands, out);
    }
    /// Reset (stateless bank; present for API symmetry).
    pub fn reset(&mut self) {}
}

impl Default for QmfSynthesis {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prototype_symmetric() {
        let h = prototype();
        for i in 0..PROTO_LEN {
            assert_eq!(h[i], h[PROTO_LEN - 1 - i]);
        }
        let sw = sony_qmf_window();
        for i in 0..PROTO_LEN {
            assert_eq!(sw[i], sw[PROTO_LEN - 1 - i]);
        }
    }

    #[test]
    fn qmf_impulse_energy_preserved() {
        let mut input = [0.0f32; 1024];
        input[512] = 1.0;
        let mut bands = [[0.0f32; 256]; BANDS];
        qmf_analysis(&input, &mut bands);
        let mut out = [0.0f32; 1024];
        qmf_synthesis(&bands, &mut out);
        let peak = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.2, "peak {peak}");
    }

    #[test]
    fn sony_qmf_dc_response() {
        let mut qmf = SonyQmf4Band::new();
        let mut bands = [[0.0f32; 256]; 4];
        bands[0].fill(1.0);
        let mut out = [0.0f32; 1024];
        qmf.synthesize(&bands, &mut out);
        // Steady-state DC output in band 0 should be nonzero and constant.
        let steady = out[512];
        assert!(steady.abs() > 0.5, "steady={steady}");
        for &v in &out[512..900] {
            assert!((v - steady).abs() < 1e-4, "v={v} steady={steady}");
        }
    }
}
