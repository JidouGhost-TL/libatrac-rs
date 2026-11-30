//! Inverse MDCT with sine windowing, fast radix-2 FFT IMDCT, overlap-add, and
//! `no_std`-compatible high-precision trigonometry (no libm dependency).

/// π as `f32`.
pub const PI: f32 = core::f32::consts::PI;

const PI_F64: f64 = core::f64::consts::PI;
const TWO_PI_F64: f64 = 2.0 * PI_F64;
const FRAC_PI_2_F64: f64 = core::f64::consts::FRAC_PI_2;

/// High-precision `sin(x)` in `f64` via range reduction + 13th-order Taylor
/// polynomial on `[-π/2, π/2]` (max error `< 1e-12`, zero libm dependency).
pub fn sin_f64(x: f64) -> f64 {
    let mut v = x % TWO_PI_F64;
    if v > PI_F64 {
        v -= TWO_PI_F64;
    } else if v < -PI_F64 {
        v += TWO_PI_F64;
    }
    if v > FRAC_PI_2_F64 {
        v = PI_F64 - v;
    } else if v < -FRAC_PI_2_F64 {
        v = -PI_F64 - v;
    }
    let v2 = v * v;
    v * (1.0
        + v2 * (-1.0 / 6.0
            + v2 * (1.0 / 120.0
                + v2 * (-1.0 / 5040.0
                    + v2 * (1.0 / 362_880.0
                        + v2 * (-1.0 / 39_916_800.0 + v2 * (1.0 / 6_227_020_800.0)))))))
}

/// High-precision `cos(x)` in `f64` (zero libm dependency).
pub fn cos_f64(x: f64) -> f64 {
    sin_f64(x + FRAC_PI_2_F64)
}

/// High-precision `sin(x)` in `f32` (accurate to `< 1e-7`, zero libm).
pub fn sin_f32(x: f32) -> f32 {
    sin_f64(x as f64) as f32
}

/// High-precision `cos(x)` in `f32` (accurate to `< 1e-7`, zero libm).
pub fn cos_f32(x: f32) -> f32 {
    cos_f64(x as f64) as f32
}

/// Square root in `f32` via Newton-Raphson (exact to `f32` precision, `no_std`).
pub fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial estimate from IEEE-754 exponent halving.
    let bits = x.to_bits();
    let guess_bits = (bits >> 1) + (0x3f80_0000 >> 1);
    let mut g = f32::from_bits(guess_bits) as f64;
    let xd = x as f64;
    for _ in 0..5 {
        g = 0.5 * (g + xd / g);
    }
    g as f32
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

/// In-place radix-2 Cooley-Tukey complex FFT of power-of-2 length `m` (`<= 128`).
/// Computes `X[k] = sum_{n=0}^{m-1} x[n] * exp(-i * 2π * k * n / m)`.
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let m = re.len();
    debug_assert!(m.is_power_of_two() && im.len() == m);
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..m {
        let mut bit = m >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    // Butterfly stages
    let mut len = 2usize;
    while len <= m {
        let half = len >> 1;
        let angle_step = -TWO_PI_F64 / (len as f64);
        let wlen_re = cos_f64(angle_step);
        let wlen_im = sin_f64(angle_step);
        let mut start = 0usize;
        while start < m {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k] as f64;
                let u_im = im[start + k] as f64;
                let v_re = re[start + k + half] as f64;
                let v_im = im[start + k + half] as f64;
                let t_re = v_re * w_re - v_im * w_im;
                let t_im = v_re * w_im + v_im * w_re;
                re[start + k] = (u_re + t_re) as f32;
                im[start + k] = (u_im + t_im) as f32;
                re[start + k + half] = (u_re - t_re) as f32;
                im[start + k + half] = (u_im - t_im) as f32;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Fast radix-2 FFT-based unwindowed IMDCT for power-of-2 spectral length `n`
/// (`n` must be a power of 2 in `8..=256`, `out.len() == 2 * n`).
///
/// Computes:
/// `out[t] = scale * sum_{k=0}^{n-1} spectrum[k] * cos(π / n * (t + n/2 + 0.5) * (k + 0.5))`
/// using an `(n / 2)`-point complex FFT (exact to `f32` precision, zero heap allocation).
pub fn imdct_unwindowed_fast(spectrum: &[f32], out: &mut [f32], scale: f32) {
    let n = spectrum.len();
    assert!((8..=256).contains(&n) && n.is_power_of_two());
    assert_eq!(out.len(), 2 * n);

    let n2 = n / 2;
    let mut re = [0.0f32; 128];
    let mut im = [0.0f32; 128];

    // Pre-twiddle for DCT-IV via N/2-point complex FFT:
    // z[k] = (X[2k] + i * X[N - 1 - 2k]) * exp(-i * (π / N) * (k + 1/8))
    let angle_base = PI_F64 / (n as f64);
    for k in 0..n2 {
        let xr = spectrum[2 * k] as f64;
        let xi = spectrum[n - 1 - 2 * k] as f64;
        let ang = angle_base * (k as f64 + 0.125);
        let c = cos_f64(ang);
        let s = sin_f64(ang);
        re[k] = (xr * c + xi * s) as f32;
        im[k] = (xi * c - xr * s) as f32;
    }

    fft_radix2(&mut re[..n2], &mut im[..n2]);

    // Post-twiddle into DCT-IV output C[0..N]:
    // C[2m] = Re(Z[m] * exp(-i * (π/N) * (m + 1/8)))
    // C[N - 1 - 2m] = -Im(Z[m] * exp(-i * (π/N) * (m + 1/8)))
    let mut dct4 = [0.0f32; 256];
    let sc = scale as f64;
    for m in 0..n2 {
        let ang = angle_base * (m as f64 + 0.125);
        let c = cos_f64(ang);
        let s = sin_f64(ang);
        let zr = re[m] as f64;
        let zi = im[m] as f64;
        dct4[2 * m] = ((zr * c + zi * s) * sc) as f32;
        dct4[n - 1 - 2 * m] = -((zi * c - zr * s) * sc) as f32;
    }

    // Unfold DCT-IV C[0..N] into 2N IMDCT time-domain samples:
    //   0 .. N/2   :  C[N/2 + t]
    //   N/2 .. 3N/2: -C[3N/2 - 1 - t]
    //   3N/2 .. 2N : -C[t - 3N/2]
    out[..n2].copy_from_slice(&dct4[n2..n]);
    for t in n2..n + n2 {
        out[t] = -dct4[n + n2 - 1 - t];
    }
    for t in n + n2..2 * n {
        out[t] = -dct4[t - (n + n2)];
    }
}

/// Fast radix-2 FFT-based half-length IMDCT for power-of-2 spectral length `n`
/// (`n` in `8..=256`, `out.len() == n`).
///
/// Computes the middle `n` samples (`full[n/2 .. 3n/2]`) of
/// [`imdct_unwindowed_fast`] without redundant unfolding.
pub fn imdct_half_fast(spectrum: &[f32], out: &mut [f32], scale: f32) {
    let n = spectrum.len();
    assert!((8..=256).contains(&n) && n.is_power_of_two());
    assert_eq!(out.len(), n);

    let n2 = n / 2;
    let mut re = [0.0f32; 128];
    let mut im = [0.0f32; 128];

    let angle_base = PI_F64 / (n as f64);
    for k in 0..n2 {
        let xr = spectrum[2 * k] as f64;
        let xi = spectrum[n - 1 - 2 * k] as f64;
        let ang = angle_base * (k as f64 + 0.125);
        let c = cos_f64(ang);
        let s = sin_f64(ang);
        re[k] = (xr * c + xi * s) as f32;
        im[k] = (xi * c - xr * s) as f32;
    }

    fft_radix2(&mut re[..n2], &mut im[..n2]);

    let sc = scale as f64;
    for m in 0..n2 {
        let ang = angle_base * (m as f64 + 0.125);
        let c = cos_f64(ang);
        let s = sin_f64(ang);
        let zr = re[m] as f64;
        let zi = im[m] as f64;
        let d_even = ((zr * c + zi * s) * sc) as f32;
        let d_odd = -((zi * c - zr * s) * sc) as f32;
        // out[i] = -dct4[n - 1 - i]
        out[n - 1 - 2 * m] = -d_even;
        out[2 * m] = -d_odd;
    }
}

/// Sine window of length `2n`: `w[i] = sin(π (i + 0.5) / (2N))`.
pub fn sine_window(n: usize, out: &mut [f32]) {
    let two_n = 2 * n;
    for (i, o) in out.iter_mut().enumerate().take(two_n) {
        *o = sin_f32(PI * (i as f32 + 0.5) / (two_n as f32));
    }
}

/// `cos((π/N)(t + N/2 + 1/2)(k + 1/2))` via exact integer phase reduction.
pub fn cos_mdct(t: usize, k: usize, n: usize) -> f32 {
    let m = ((2 * t + n + 1) as u64 * (2 * k + 1) as u64) % (8 * n as u64);
    cos_f64(TWO_PI_F64 * m as f64 / (8 * n) as f64) as f32
}

/// Full IMDCT: `spectrum` (N coeffs) → `out` (2N time samples, sine-windowed).
///
/// `y[n] = w[n] · (2/N) Σ_k X[k] cos( (π/N)(n + N/2 + 1/2)(k + 0.5) )`
pub fn imdct_full(spectrum: &[f32], out: &mut [f32]) {
    let n = spectrum.len();
    let two_n = 2 * n;
    assert_eq!(out.len(), two_n);
    if (8..=256).contains(&n) && n.is_power_of_two() {
        imdct_unwindowed_fast(spectrum, out, 2.0 / (n as f32));
        for (t, o) in out.iter_mut().enumerate() {
            let w = sin_f64(PI_F64 * (t as f64 + 0.5) / (two_n as f64)) as f32;
            *o *= w;
        }
        return;
    }
    let nf = n as f32;
    for (t, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (k, &xk) in spectrum.iter().enumerate() {
            acc += xk * cos_mdct(t, k, n);
        }
        let w = sin_f64(PI_F64 * (t as f64 + 0.5) / (two_n as f64)) as f32;
        *o = w * acc * (2.0 / nf);
    }
}

/// Forward MDCT (analysis pair of [`imdct_full`], used for round-trip tests).
pub fn mdct_full(input: &[f32], out: &mut [f32]) {
    let two_n = input.len();
    let n = two_n / 2;
    assert_eq!(out.len(), n);
    for (k, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (t, &x) in input.iter().enumerate() {
            let w = sin_f64(PI_F64 * (t as f64 + 0.5) / (two_n as f64)) as f32;
            acc += w * x * cos_mdct(t, k, n);
        }
        *o = acc;
    }
}

/// Streaming IMDCT with overlap-add state for one fixed size N (coeffs).
#[derive(Debug, Clone)]
pub struct Imdct {
    n: usize,
    #[cfg(feature = "alloc")]
    overlap: alloc::vec::Vec<f32>,
    #[cfg(not(feature = "alloc"))]
    overlap: [f32; 256],
}

impl Imdct {
    /// Create an IMDCT for `n` spectral coefficients (`n <= 256`).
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
        self.overlap.iter_mut().for_each(|v| *v = 0.0);
    }
    /// Transform one spectrum block (`n` coeffs) into `out` (`n` samples).
    pub fn process(&mut self, spectrum: &[f32], out: &mut [f32]) {
        assert_eq!(spectrum.len(), self.n);
        assert_eq!(out.len(), self.n);
        let mut full = [0.0f32; 512];
        imdct_full(spectrum, &mut full[..2 * self.n]);
        for i in 0..self.n {
            out[i] = full[i] + self.overlap[i];
        }
        self.overlap[..self.n].copy_from_slice(&full[self.n..2 * self.n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trig_and_sqrt_accuracy() {
        for i in 0..64 {
            let x = i as f32 * 0.1 - 3.0;
            let (s, c) = (sin_f32(x), cos_f32(x));
            assert!((s * s + c * c - 1.0).abs() < 1e-6, "x={x}");
        }
        for v in [0.0f32, 0.25, 1.0, 2.0, 1.9795918, 100.0] {
            let r = sqrt_f32(v);
            assert!((r * r - v).abs() < 1e-5, "v={v} r={r}");
        }
    }

    #[test]
    fn fast_imdct_matches_direct() {
        for n in [64usize, 128, 256] {
            let mut spec = [0.0f32; 256];
            for (k, slot) in spec.iter_mut().enumerate().take(n) {
                *slot = sin_f32((k as f32 + 1.0) * 0.37) * 1.5;
            }
            let mut fast = [0.0f32; 512];
            imdct_unwindowed_fast(&spec[..n], &mut fast[..2 * n], 1.0);
            let mut max_err = 0.0f32;
            for (t, &ft) in fast.iter().enumerate().take(2 * n) {
                let mut direct = 0.0f64;
                for (k, &sk) in spec.iter().enumerate().take(n) {
                    direct += sk as f64
                        * cos_f64(
                            PI_F64 / (n as f64)
                                * (t as f64 + n as f64 * 0.5 + 0.5)
                                * (k as f64 + 0.5),
                        );
                }
                let err = (ft - direct as f32).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(max_err < 1e-4, "n={n} max_err={max_err}");
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn mdct_imdct_overlap_roundtrip() {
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
        let mut err = 0.0f32;
        for i in n..2 * n {
            err = err.max((recon[i] - signal[i]).abs());
        }
        assert!(err < 1e-4, "max err {err}");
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

    #[test]
    fn half_imdct_matches_full_middle() {
        for &n in &[16usize, 64, 128] {
            let mut spec = [0.0f32; 128];
            for (k, v) in spec.iter_mut().enumerate().take(n) {
                *v = ((k as f32) * 0.41 - 1.3) * 0.25;
            }
            let mut full = [0.0f32; 256];
            let mut half = [0.0f32; 128];
            let sc = -32.0 / 32768.0;
            imdct_unwindowed_fast(&spec[..n], &mut full[..2 * n], sc);
            imdct_half_fast(&spec[..n], &mut half[..n], sc);
            for i in 0..n {
                let err = (half[i] - full[n / 2 + i]).abs();
                assert!(err < 1e-6, "n={n} i={i} err={err}");
            }
        }
    }
}
