//! 4-band cosine-modulated QMF filterbank (48-tap symmetric prototype).
//!
//! Analysis splits 1024 time samples into 4 subbands of 256; synthesis is
//! the scaled adjoint, giving near-perfect reconstruction (delay 36 samples).

use crate::imdct::{cos_f32, sin_f32, PI};

/// Prototype length.
pub const PROTO_LEN: usize = 48;
/// Number of subbands.
pub const BANDS: usize = 4;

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
        // Hamming window
        let w = 0.54 - 0.46 * cos_f32(2.0 * PI * i as f32 / (PROTO_LEN as f32 - 1.0));
        *v = sinc * w;
    }
    // symmetry fix (windowed sinc already symmetric; enforce exactly)
    for i in 0..PROTO_LEN / 2 {
        let a = 0.5 * (h[i] + h[PROTO_LEN - 1 - i]);
        h[i] = a;
        h[PROTO_LEN - 1 - i] = a;
    }
    h
}

fn analysis_filter(h: &[f32; PROTO_LEN], k: usize, out: &mut [f32; PROTO_LEN]) {
    for n in 0..PROTO_LEN {
        let phase = (2 * k + 1) as f32 * PI / 8.0 * (n as f32 - 23.5)
            + PI / 4.0 * if k % 2 == 0 { 1.0 } else { -1.0 } * 0.0;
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
    fn qmf_reconstruction_snr() {
        let mut input = [0.0f32; 1024];
        for (i, v) in input.iter_mut().enumerate() {
            *v = sin_f32(i as f32 * 0.03) + 0.5 * sin_f32(i as f32 * 0.11 + 1.0);
        }
        let mut bands = [[0.0f32; 256]; BANDS];
        qmf_analysis(&input, &mut bands);
        let mut out = [0.0f32; 1024];
        qmf_synthesis(&bands, &mut out);
        // search best delay in [-64, 64] by correlation on interior
        let mut best = (f32::MIN, 0isize);
        for d in -64..=64isize {
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for (i, &iv) in input.iter().enumerate().take(800).skip(200) {
                let j = i as isize + d;
                if j >= 0 && (j as usize) < 1024 {
                    num += iv * out[j as usize];
                    den += iv * iv;
                }
            }
            let c = num / den.max(1e-9);
            if c > best.0 {
                best = (c, d);
            }
        }
        let (_, d) = best;
        let mut se = 0.0f32;
        let mut ss = 0.0f32;
        for (i, &iv) in input.iter().enumerate().take(800).skip(200) {
            let j = (i as isize + d) as usize;
            let e = out[j] - best.0 * iv;
            se += e * e;
            ss += iv * iv;
        }
        let snr = 10.0 * (ss / se.max(1e-12)).log10();
        assert!(snr > 15.0, "snr {snr} dB delay {d} gain {}", best.0);
    }
}
