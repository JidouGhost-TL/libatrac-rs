//! Inverse MDCT with sine windowing and overlap-add, plus polyphase-free
//! `no_std`-compatible trigonometry (polynomial sine, no libm dependency).

/// π as `f32`.
pub const PI: f32 = core::f32::consts::PI;

/// Sine via range reduction + 7th-order polynomial (max err ~2e-4).
pub fn sin_f32(x: f32) -> f32 {
    // reduce to [-π, π]
    let two_pi = 2.0 * PI;
    let mut v = x % two_pi;
    if v > PI {
        v -= two_pi;
    } else if v < -PI {
        v += two_pi;
    }
    // fold to [-π/2, π/2] using sin(π - x) = sin x
    if v > PI / 2.0 {
        v = PI - v;
    } else if v < -PI / 2.0 {
        v = -PI - v;
    }
    let v2 = v * v;
    v * (1.0 + v2 * (-1.0 / 6.0 + v2 * (1.0 / 120.0 + v2 * (-1.0 / 5040.0))))
}

/// Cosine via sine shift.
pub fn cos_f32(x: f32) -> f32 {
    sin_f32(x + PI / 2.0)
}

/// `(√2)^steps` for gain/scalefactor steps (no libm).
pub fn pow_sqrt2(steps: i32) -> f32 {
    let mut v = 1.0f32;
    let mut s = steps;
    while s > 0 {
        v *= core::f32::consts::SQRT_2;
        s -= 1;
    }
    while s < 0 {
        v *= core::f32::consts::FRAC_1_SQRT_2;
        s += 1;
    }
    v
}

/// Sine window of length `2n`: `w[i] = sin(π/(2·2n) · (i + 0.5))` style TDAC window.
///
/// Uses `sin(π (i + 0.5) / (2N))` for `i in 0..2N` where `N = spectrum len`.
pub fn sine_window(n: usize, out: &mut [f32]) {
    let two_n = 2 * n;
    for (i, o) in out.iter_mut().enumerate().take(two_n) {
        *o = sin_f32(PI * (i as f32 + 0.5) / (two_n as f32));
    }
}

/// `cos((π/N)(t + N/2 + 1/2)(k + 1/2))` via exact integer phase reduction.
///
/// Direct `f32` evaluation loses phase precision for large `t·k`; reducing
/// `(2t + N + 1)(2k + 1) mod 8N` in integers keeps the angle in `[0, 2π)`.
/// This phase/scale pairing is TDAC-exact (verified numerically to ~1e-15
/// in `f64`; the MDCT→IMDCT overlap-add round-trip test covers it in `f32`).
pub fn cos_mdct(t: usize, k: usize, n: usize) -> f32 {
    let m = ((2 * t + n + 1) as u64 * (2 * k + 1) as u64) % (8 * n as u64);
    cos_f32(2.0 * PI * m as f32 / (8 * n) as f32)
}

/// Full IMDCT: `spectrum` (N coeffs) → `out` (2N time samples, windowed).
///
/// `y[n] = w[n] · (2/N) Σ_k X[k] cos( (π/N)(n + N/2 + 1/2)(k + 0.5) )`
/// with the sine window — the TDAC-exact pairing (see [`cos_mdct`]).
pub fn imdct_full(spectrum: &[f32], out: &mut [f32]) {
    let n = spectrum.len();
    let two_n = 2 * n;
    assert_eq!(out.len(), two_n);
    let nf = n as f32;
    for (t, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (k, &xk) in spectrum.iter().enumerate() {
            acc += xk * cos_mdct(t, k, n);
        }
        let _ = nf;
        let w = sin_f32(PI * (t as f32 + 0.5) / (two_n as f32));
        *o = w * acc * (2.0 / nf);
    }
}

/// Forward MDCT (analysis pair of [`imdct_full`], used for round-trip tests).
pub fn mdct_full(input: &[f32], out: &mut [f32]) {
    let two_n = input.len();
    let n = two_n / 2;
    assert_eq!(out.len(), n);
    let nf = n as f32;
    for (k, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (t, &x) in input.iter().enumerate() {
            let w = sin_f32(PI * (t as f32 + 0.5) / (two_n as f32));
            acc += w * x * cos_mdct(t, k, n);
        }
        let _ = nf;
        *o = acc;
    }
}

/// Streaming IMDCT with overlap-add state for one fixed size N (coeffs).
///
/// Holds the second half of the previous IMDCT output; each
/// [`process`](Self::process) call emits N time samples.
#[derive(Debug, Clone)]
pub struct Imdct {
    n: usize,
    #[cfg(feature = "alloc")]
    overlap: alloc::vec::Vec<f32>,
    #[cfg(not(feature = "alloc"))]
    overlap: [f32; 256],
}

impl Imdct {
    /// Create an IMDCT for `n` spectral coefficients (64/128/256 supported
    /// without `alloc`; any `n ≤ 256` works in all configurations).
    pub fn new(n: usize) -> crate::Result<Self> {
        if n == 0 || n > 256 {
            return Err(crate::Error::InvalidField {
                what: "imdct size",
                value: n as u64,
            });
        }
        Ok(Self {
            n,
            #[cfg(feature = "alloc")]
            overlap: alloc::vec![0.0; n],
            #[cfg(not(feature = "alloc"))]
            overlap: [0.0; 256],
        })
    }
    /// Spectral size N.
    pub fn size(&self) -> usize {
        self.n
    }
    /// Clear overlap state.
    pub fn reset(&mut self) {
        #[cfg(feature = "alloc")]
        self.overlap.iter_mut().for_each(|v| *v = 0.0);
        #[cfg(not(feature = "alloc"))]
        self.overlap.iter_mut().for_each(|v| *v = 0.0);
    }
    /// Transform one spectrum block (`n` coeffs) into `out` (`n` samples).
    pub fn process(&mut self, spectrum: &[f32], out: &mut [f32]) {
        assert_eq!(spectrum.len(), self.n);
        assert_eq!(out.len(), self.n);
        #[cfg(feature = "alloc")]
        {
            let mut full = alloc::vec![0.0f32; 2 * self.n];
            imdct_full(spectrum, &mut full);
            for i in 0..self.n {
                out[i] = full[i] + self.overlap[i];
            }
            self.overlap.copy_from_slice(&full[self.n..]);
        }
        #[cfg(not(feature = "alloc"))]
        {
            let mut full = [0.0f32; 512];
            imdct_full(spectrum, &mut full[..2 * self.n]);
            for i in 0..self.n {
                out[i] = full[i] + self.overlap[i];
            }
            self.overlap[..self.n].copy_from_slice(&full[self.n..2 * self.n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trig_accuracy() {
        for i in 0..64 {
            let x = i as f32 * 0.1 - 3.0;
            let (s, c) = (sin_f32(x), cos_f32(x));
            assert!((s * s + c * c - 1.0).abs() < 0.01, "x={x}");
        }
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn mdct_imdct_overlap_roundtrip() {
        // Two overlapping windowed blocks must reconstruct the middle.
        let n = 64usize;
        let two_n = 2 * n;
        let signal: alloc::vec::Vec<f32> = (0..4 * n)
            .map(|i| sin_f32(i as f32 * 0.05) + 0.5 * sin_f32(i as f32 * 0.013))
            .collect();
        let mut im = Imdct::new(n).unwrap();
        let mut recon = alloc::vec![0.0f32; 4 * n];
        for b in 0..3 {
            let frame = &signal[b * n..b * n + two_n];
            let mut spec = alloc::vec![0.0f32; n];
            mdct_full(frame, &mut spec);
            let mut out = alloc::vec![0.0f32; n];
            im.process(&spec, &mut out);
            recon[b * n..b * n + n].copy_from_slice(&out);
        }
        // Middle block region [n, 2n) is fully overlapped → near-exact.
        let mut err = 0.0f32;
        for i in n..2 * n {
            err = err.max((recon[i] - signal[i]).abs());
        }
        assert!(err < 0.05, "max err {err}");
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn imdct_orthogonality_zero_and_impulse() {
        let mut out = alloc::vec![0.0f32; 256];
        imdct_full(&[0.0; 128], &mut out);
        assert!(out.iter().all(|v| *v == 0.0));
        let mut spec = [0.0f32; 128];
        spec[0] = 1.0;
        imdct_full(&spec, &mut out);
        let e: f32 = out.iter().map(|v| v * v).sum();
        assert!(e > 0.01, "impulse energy {e}");
    }
}
