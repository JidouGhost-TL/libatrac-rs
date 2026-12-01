//! Fast radix-2 FFT-based IMDCT with precomputed `f32` twiddle tables and
//! `no_std`-compatible trigonometry / square root (zero libm dependency).

const PI_F64: f64 = core::f64::consts::PI;
const TWO_PI_F64: f64 = 2.0 * PI_F64;
const FRAC_PI_2_F64: f64 = core::f64::consts::FRAC_PI_2;

/// Precomputed `(cos(π/16 * (k + 1/8)), sin(π/16 * (k + 1/8)))` for `k in 0..8`.
#[allow(clippy::excessive_precision)]
const MDCT_TWIDDLE_16: [(f32, f32); 8] = [
    (9.996988187e-01, 2.454122852e-02),
    (9.757021300e-01, 2.191012402e-01),
    (9.142097557e-01, 4.052413140e-01),
    (8.175848132e-01, 5.758081914e-01),
    (6.895405447e-01, 7.242470830e-01),
    (5.349976199e-01, 8.448535652e-01),
    (3.598950365e-01, 9.329927988e-01),
    (1.709618888e-01, 9.852776424e-01),
];

/// Precomputed `(cos(π/128 * (k + 1/8)), sin(π/128 * (k + 1/8)))` for `k in 0..64`.
#[allow(clippy::excessive_precision)]
const MDCT_TWIDDLE_128: [(f32, f32); 64] = [
    (9.999952938e-01, 3.067956763e-03),
    (9.996188225e-01, 2.760814578e-02),
    (9.986402182e-01, 5.213170468e-02),
    (9.970600703e-01, 7.662386139e-02),
    (9.948793308e-01, 1.010698628e-01),
    (9.920993131e-01, 1.254549834e-01),
    (9.887216920e-01, 1.497645347e-01),
    (9.847485018e-01, 1.739838734e-01),
    (9.801821360e-01, 1.980984107e-01),
    (9.750253451e-01, 2.220936210e-01),
    (9.692812354e-01, 2.459550503e-01),
    (9.629532669e-01, 2.696683256e-01),
    (9.560452513e-01, 2.932191627e-01),
    (9.485613499e-01, 3.165933756e-01),
    (9.405060706e-01, 3.397768844e-01),
    (9.318842656e-01, 3.627557244e-01),
    (9.227011283e-01, 3.855160538e-01),
    (9.129621904e-01, 4.080441629e-01),
    (9.026733182e-01, 4.303264813e-01),
    (8.918407094e-01, 4.523495872e-01),
    (8.804708891e-01, 4.741002147e-01),
    (8.685707060e-01, 4.955652618e-01),
    (8.561473284e-01, 5.167317990e-01),
    (8.432082396e-01, 5.375870763e-01),
    (8.297612338e-01, 5.581185312e-01),
    (8.158144108e-01, 5.783137964e-01),
    (8.013761717e-01, 5.981607070e-01),
    (7.864552136e-01, 6.176473079e-01),
    (7.710605243e-01, 6.367618612e-01),
    (7.552013769e-01, 6.554928530e-01),
    (7.388873245e-01, 6.738290004e-01),
    (7.221281939e-01, 6.917592584e-01),
    (7.049340804e-01, 7.092728264e-01),
    (6.873153409e-01, 7.263591551e-01),
    (6.692825883e-01, 7.430079521e-01),
    (6.508466850e-01, 7.592091890e-01),
    (6.320187359e-01, 7.749531066e-01),
    (6.128100824e-01, 7.902302214e-01),
    (5.932322950e-01, 8.050313311e-01),
    (5.732971667e-01, 8.193475201e-01),
    (5.530167056e-01, 8.331701647e-01),
    (5.324031279e-01, 8.464909388e-01),
    (5.114688504e-01, 8.593018184e-01),
    (4.902264833e-01, 8.715950867e-01),
    (4.686888220e-01, 8.833633387e-01),
    (4.468688402e-01, 8.945994856e-01),
    (4.247796812e-01, 9.052967593e-01),
    (4.024346509e-01, 9.154487161e-01),
    (3.798472089e-01, 9.250492408e-01),
    (3.570309612e-01, 9.340925504e-01),
    (3.339996514e-01, 9.425731976e-01),
    (3.107671527e-01, 9.504860739e-01),
    (2.873474595e-01, 9.578264130e-01),
    (2.637546790e-01, 9.645897933e-01),
    (2.400030224e-01, 9.707721407e-01),
    (2.161067971e-01, 9.763697313e-01),
    (1.920803970e-01, 9.813791933e-01),
    (1.679382950e-01, 9.857975092e-01),
    (1.436950332e-01, 9.896220175e-01),
    (1.193652148e-01, 9.928504145e-01),
    (9.496349533e-02, 9.954807555e-01),
    (7.050457339e-02, 9.975114561e-01),
    (4.600318213e-02, 9.989412932e-01),
    (2.147408028e-02, 9.997694054e-01),
];

/// Precomputed `(cos(π/256 * (k + 1/8)), sin(π/256 * (k + 1/8)))` for `k in 0..128`.
#[allow(clippy::excessive_precision)]
const MDCT_TWIDDLE_256: [(f32, f32); 128] = [
    (9.999988235e-01, 1.533980186e-03),
    (9.999047011e-01, 1.380538853e-02),
    (9.996599967e-01, 2.607471783e-02),
    (9.992647473e-01, 3.834012037e-02),
    (9.987190122e-01, 5.059974904e-02),
    (9.980228738e-01, 6.285175756e-02),
    (9.971764367e-01, 7.509430085e-02),
    (9.961798286e-01, 8.732553521e-02),
    (9.950331994e-01, 9.954361866e-02),
    (9.937367219e-01, 1.117467112e-01),
    (9.922905913e-01, 1.239329751e-01),
    (9.906950254e-01, 1.361005752e-01),
    (9.889502645e-01, 1.482476790e-01),
    (9.870565713e-01, 1.603724572e-01),
    (9.850142310e-01, 1.724730840e-01),
    (9.828235512e-01, 1.845477369e-01),
    (9.804848618e-01, 1.965945977e-01),
    (9.779985149e-01, 2.086118520e-01),
    (9.753648851e-01, 2.205976901e-01),
    (9.725843689e-01, 2.325503070e-01),
    (9.696573851e-01, 2.444679027e-01),
    (9.665843745e-01, 2.563486825e-01),
    (9.633657998e-01, 2.681908571e-01),
    (9.600021457e-01, 2.799926431e-01),
    (9.564939189e-01, 2.917522632e-01),
    (9.528416476e-01, 3.034679466e-01),
    (9.490458819e-01, 3.151379288e-01),
    (9.451071933e-01, 3.267604523e-01),
    (9.410261751e-01, 3.383337670e-01),
    (9.368034417e-01, 3.498561298e-01),
    (9.324396293e-01, 3.613258056e-01),
    (9.279353948e-01, 3.727410670e-01),
    (9.232914167e-01, 3.841001950e-01),
    (9.185083943e-01, 3.954014789e-01),
    (9.135870479e-01, 4.066432169e-01),
    (9.085281187e-01, 4.178237158e-01),
    (9.033323685e-01, 4.289412921e-01),
    (8.980005797e-01, 4.399942713e-01),
    (8.925335554e-01, 4.509809890e-01),
    (8.869321188e-01, 4.618997907e-01),
    (8.811971135e-01, 4.727490320e-01),
    (8.753294031e-01, 4.835270789e-01),
    (8.693298713e-01, 4.942323085e-01),
    (8.631994217e-01, 5.048631085e-01),
    (8.569389774e-01, 5.154178780e-01),
    (8.505494813e-01, 5.258950275e-01),
    (8.440318955e-01, 5.362929791e-01),
    (8.373872016e-01, 5.466101669e-01),
    (8.306164003e-01, 5.568450373e-01),
    (8.237205112e-01, 5.669960488e-01),
    (8.167005729e-01, 5.770616729e-01),
    (8.095576424e-01, 5.870403935e-01),
    (8.022927955e-01, 5.969307081e-01),
    (7.949071263e-01, 6.067311270e-01),
    (7.874017470e-01, 6.164401745e-01),
    (7.797777879e-01, 6.260563884e-01),
    (7.720363972e-01, 6.355783205e-01),
    (7.641787405e-01, 6.450045368e-01),
    (7.562060014e-01, 6.543336178e-01),
    (7.481193805e-01, 6.635641586e-01),
    (7.399200955e-01, 6.726947691e-01),
    (7.316093812e-01, 6.817240742e-01),
    (7.231884893e-01, 6.906507141e-01),
    (7.146586879e-01, 6.994733446e-01),
    (7.060212614e-01, 7.081906370e-01),
    (6.972775108e-01, 7.168012785e-01),
    (6.884287528e-01, 7.253039724e-01),
    (6.794763199e-01, 7.336974381e-01),
    (6.704215604e-01, 7.419804117e-01),
    (6.612658378e-01, 7.501516458e-01),
    (6.520105311e-01, 7.582099098e-01),
    (6.426570340e-01, 7.661539902e-01),
    (6.332067551e-01, 7.739826906e-01),
    (6.236611175e-01, 7.816948321e-01),
    (6.140215589e-01, 7.892892532e-01),
    (6.042895309e-01, 7.967648102e-01),
    (5.944664992e-01, 8.041203774e-01),
    (5.845539430e-01, 8.113548470e-01),
    (5.745533550e-01, 8.184671296e-01),
    (5.644662415e-01, 8.254561540e-01),
    (5.542941215e-01, 8.323208678e-01),
    (5.440385267e-01, 8.390602371e-01),
    (5.337010018e-01, 8.456732470e-01),
    (5.232831035e-01, 8.521589016e-01),
    (5.127864006e-01, 8.585162243e-01),
    (5.022124740e-01, 8.647442575e-01),
    (4.915629161e-01, 8.708420635e-01),
    (4.808393306e-01, 8.768087238e-01),
    (4.700433325e-01, 8.826433400e-01),
    (4.591765475e-01, 8.883450333e-01),
    (4.482406123e-01, 8.939129451e-01),
    (4.372371737e-01, 8.993462370e-01),
    (4.261678887e-01, 9.046440906e-01),
    (4.150344245e-01, 9.098057081e-01),
    (4.038384576e-01, 9.148303122e-01),
    (3.925816741e-01, 9.197171463e-01),
    (3.812657692e-01, 9.244654743e-01),
    (3.698924471e-01, 9.290745813e-01),
    (3.584634206e-01, 9.335437730e-01),
    (3.469804108e-01, 9.378723764e-01),
    (3.354451471e-01, 9.420597398e-01),
    (3.238593665e-01, 9.461052324e-01),
    (3.122248139e-01, 9.500082450e-01),
    (3.005432414e-01, 9.537681899e-01),
    (2.888164082e-01, 9.573845008e-01),
    (2.770460803e-01, 9.608566331e-01),
    (2.652340303e-01, 9.641840640e-01),
    (2.533820370e-01, 9.673662922e-01),
    (2.414918853e-01, 9.704028387e-01),
    (2.295653658e-01, 9.732932461e-01),
    (2.176042746e-01, 9.760370790e-01),
    (2.056104131e-01, 9.786339244e-01),
    (1.935855873e-01, 9.810833912e-01),
    (1.815316083e-01, 9.833851103e-01),
    (1.694502912e-01, 9.855387353e-01),
    (1.573434556e-01, 9.875439418e-01),
    (1.452129247e-01, 9.894004278e-01),
    (1.330605252e-01, 9.911079137e-01),
    (1.208880872e-01, 9.926661424e-01),
    (1.086974440e-01, 9.940748793e-01),
    (9.649043136e-02, 9.953339121e-01),
    (8.426888759e-02, 9.964430514e-01),
    (7.203465325e-02, 9.974021299e-01),
    (5.978957075e-02, 9.982110034e-01),
    (4.753548416e-02, 9.988695499e-01),
    (3.527423890e-02, 9.993776704e-01),
    (2.300768147e-02, 9.997352883e-01),
    (1.073765917e-02, 9.999423497e-01),
];

/// Precomputed `exp(-i * 2π * k / 128)` for `k in 0..64` (covers all power-of-2 FFTs `<= 128`).
#[allow(clippy::excessive_precision)]
const FFT_TWIDDLE_128: [(f32, f32); 64] = [
    (1.000000000e+00, 0.000000000e+00),
    (9.987954562e-01, -4.906767433e-02),
    (9.951847267e-01, -9.801714033e-02),
    (9.891765100e-01, -1.467304745e-01),
    (9.807852804e-01, -1.950903220e-01),
    (9.700312532e-01, -2.429801799e-01),
    (9.569403357e-01, -2.902846773e-01),
    (9.415440652e-01, -3.368898534e-01),
    (9.238795325e-01, -3.826834324e-01),
    (9.039892931e-01, -4.275550934e-01),
    (8.819212643e-01, -4.713967368e-01),
    (8.577286100e-01, -5.141027442e-01),
    (8.314696123e-01, -5.555702330e-01),
    (8.032075315e-01, -5.956993045e-01),
    (7.730104534e-01, -6.343932842e-01),
    (7.409511254e-01, -6.715589548e-01),
    (7.071067812e-01, -7.071067812e-01),
    (6.715589548e-01, -7.409511254e-01),
    (6.343932842e-01, -7.730104534e-01),
    (5.956993045e-01, -8.032075315e-01),
    (5.555702330e-01, -8.314696123e-01),
    (5.141027442e-01, -8.577286100e-01),
    (4.713967368e-01, -8.819212643e-01),
    (4.275550934e-01, -9.039892931e-01),
    (3.826834324e-01, -9.238795325e-01),
    (3.368898534e-01, -9.415440652e-01),
    (2.902846773e-01, -9.569403357e-01),
    (2.429801799e-01, -9.700312532e-01),
    (1.950903220e-01, -9.807852804e-01),
    (1.467304745e-01, -9.891765100e-01),
    (9.801714033e-02, -9.951847267e-01),
    (4.906767433e-02, -9.987954562e-01),
    (0.000000000e+00, -1.000000000e+00),
    (-4.906767433e-02, -9.987954562e-01),
    (-9.801714033e-02, -9.951847267e-01),
    (-1.467304745e-01, -9.891765100e-01),
    (-1.950903220e-01, -9.807852804e-01),
    (-2.429801799e-01, -9.700312532e-01),
    (-2.902846773e-01, -9.569403357e-01),
    (-3.368898534e-01, -9.415440652e-01),
    (-3.826834324e-01, -9.238795325e-01),
    (-4.275550934e-01, -9.039892931e-01),
    (-4.713967368e-01, -8.819212643e-01),
    (-5.141027442e-01, -8.577286100e-01),
    (-5.555702330e-01, -8.314696123e-01),
    (-5.956993045e-01, -8.032075315e-01),
    (-6.343932842e-01, -7.730104534e-01),
    (-6.715589548e-01, -7.409511254e-01),
    (-7.071067812e-01, -7.071067812e-01),
    (-7.409511254e-01, -6.715589548e-01),
    (-7.730104534e-01, -6.343932842e-01),
    (-8.032075315e-01, -5.956993045e-01),
    (-8.314696123e-01, -5.555702330e-01),
    (-8.577286100e-01, -5.141027442e-01),
    (-8.819212643e-01, -4.713967368e-01),
    (-9.039892931e-01, -4.275550934e-01),
    (-9.238795325e-01, -3.826834324e-01),
    (-9.415440652e-01, -3.368898534e-01),
    (-9.569403357e-01, -2.902846773e-01),
    (-9.700312532e-01, -2.429801799e-01),
    (-9.807852804e-01, -1.950903220e-01),
    (-9.891765100e-01, -1.467304745e-01),
    (-9.951847267e-01, -9.801714033e-02),
    (-9.987954562e-01, -4.906767433e-02),
];

/// High-precision `sin(x)` in `f64` via range reduction + 13th-order Taylor
/// polynomial on `[-π/2, π/2]` (max error `< 1e-12`, zero libm dependency).
pub(crate) fn sin_f64(x: f64) -> f64 {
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
pub(crate) fn cos_f64(x: f64) -> f64 {
    sin_f64(x + FRAC_PI_2_F64)
}

/// Square root in `f32` via Newton-Raphson (exact to `f32` precision, `no_std`).
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let guess_bits = (bits >> 1) + (0x3f80_0000 >> 1);
    let mut g = f32::from_bits(guess_bits) as f64;
    let xd = x as f64;
    for _ in 0..5 {
        g = 0.5 * (g + xd / g);
    }
    g as f32
}

/// Unrolled in-place 8-point complex FFT (`exp(-i * 2π * k * n / 8)`).
#[inline(always)]
fn fft8(re: &mut [f32; 8], im: &mut [f32; 8]) {
    const C: f32 = core::f32::consts::FRAC_1_SQRT_2;

    // Stage 1 (bit-reversed pairs: (0,4), (2,6), (1,5), (3,7))
    let a0r = re[0] + re[4];
    let a0i = im[0] + im[4];
    let a1r = re[0] - re[4];
    let a1i = im[0] - im[4];

    let a2r = re[2] + re[6];
    let a2i = im[2] + im[6];
    let a3r = re[2] - re[6];
    let a3i = im[2] - im[6];

    let a4r = re[1] + re[5];
    let a4i = im[1] + im[5];
    let a5r = re[1] - re[5];
    let a5i = im[1] - im[5];

    let a6r = re[3] + re[7];
    let a6i = im[3] + im[7];
    let a7r = re[3] - re[7];
    let a7i = im[3] - im[7];

    // Stage 2 (W_4^1 = -i)
    let b0r = a0r + a2r;
    let b0i = a0i + a2i;
    let b2r = a0r - a2r;
    let b2i = a0i - a2i;
    let b1r = a1r + a3i;
    let b1i = a1i - a3r;
    let b3r = a1r - a3i;
    let b3i = a1i + a3r;

    let b4r = a4r + a6r;
    let b4i = a4i + a6i;
    let b6r = a4r - a6r;
    let b6i = a4i - a6i;
    let b5r = a5r + a7i;
    let b5i = a5i - a7r;
    let b7r = a5r - a7i;
    let b7i = a5i + a7r;

    // Stage 3
    re[0] = b0r + b4r;
    im[0] = b0i + b4i;
    re[4] = b0r - b4r;
    im[4] = b0i - b4i;

    let t1r = C * (b5r + b5i);
    let t1i = C * (b5i - b5r);
    re[1] = b1r + t1r;
    im[1] = b1i + t1i;
    re[5] = b1r - t1r;
    im[5] = b1i - t1i;

    re[2] = b2r + b6i;
    im[2] = b2i - b6r;
    re[6] = b2r - b6i;
    im[6] = b2i + b6r;

    let t3r = C * (b7i - b7r);
    let t3i = -C * (b7r + b7i);
    re[3] = b3r + t3r;
    im[3] = b3i + t3i;
    re[7] = b3r - t3r;
    im[7] = b3i - t3i;
}

/// In-place radix-2 Cooley-Tukey complex FFT of power-of-2 length `m` (`<= 128`).
/// Computes `X[k] = sum_{n=0}^{m-1} x[n] * exp(-i * 2π * k * n / m)` in `f32`
/// using static precomputed twiddles.
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let m = re.len();
    debug_assert!(m.is_power_of_two() && m <= 128 && im.len() == m);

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

    // Butterfly stages using static FFT_TWIDDLE_128 table
    let mut len = 2usize;
    while len <= m {
        let half = len >> 1;
        let stride = 128 / len;
        let mut start = 0usize;
        while start < m {
            for k in 0..half {
                let (w_re, w_im) = FFT_TWIDDLE_128[k * stride];
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half];
                let v_im = im[start + k + half];
                let t_re = v_re * w_re - v_im * w_im;
                let t_im = v_re * w_im + v_im * w_re;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[inline]
fn static_mdct_twiddles(n: usize) -> Option<&'static [(f32, f32)]> {
    match n {
        16 => Some(&MDCT_TWIDDLE_16),
        128 => Some(&MDCT_TWIDDLE_128),
        256 => Some(&MDCT_TWIDDLE_256),
        _ => None,
    }
}

/// Fast radix-2 FFT-based unwindowed IMDCT for power-of-2 spectral length `n`
/// (`n` must be a power of 2 in `8..=256`, `out.len() == 2 * n`).
///
/// Computes:
/// `out[t] = scale * sum_{k=0}^{n-1} spectrum[k] * cos(π / n * (t + n/2 + 0.5) * (k + 0.5))`
/// using an `(n / 2)`-point complex FFT (exact to `f32` precision, zero heap allocation).
pub(crate) fn imdct_unwindowed_fast(spectrum: &[f32], out: &mut [f32], scale: f32) {
    let n = spectrum.len();
    assert!((8..=256).contains(&n) && n.is_power_of_two());
    assert_eq!(out.len(), 2 * n);

    let n2 = n / 2;
    let mut re = [0.0f32; 128];
    let mut im = [0.0f32; 128];
    let mut dct4 = [0.0f32; 256];

    if let Some(tw) = static_mdct_twiddles(n) {
        // Pre-twiddle for DCT-IV via N/2-point complex FFT
        for k in 0..n2 {
            let xr = spectrum[2 * k];
            let xi = spectrum[n - 1 - 2 * k];
            let (c, s) = tw[k];
            re[k] = xr * c + xi * s;
            im[k] = xi * c - xr * s;
        }

        if n2 == 8 {
            let mut r8 = [0.0f32; 8];
            let mut i8 = [0.0f32; 8];
            r8.copy_from_slice(&re[..8]);
            i8.copy_from_slice(&im[..8]);
            fft8(&mut r8, &mut i8);
            re[..8].copy_from_slice(&r8);
            im[..8].copy_from_slice(&i8);
        } else {
            fft_radix2(&mut re[..n2], &mut im[..n2]);
        }

        // Post-twiddle into DCT-IV output C[0..N]
        for m in 0..n2 {
            let (c, s) = tw[m];
            let zr = re[m];
            let zi = im[m];
            dct4[2 * m] = (zr * c + zi * s) * scale;
            dct4[n - 1 - 2 * m] = -(zi * c - zr * s) * scale;
        }
    } else {
        // Fallback for non-standard power-of-2 sizes (e.g. n = 8, 32, 64 in tests)
        let angle_base = PI_F64 / (n as f64);
        let mut tw_c = [0.0f32; 128];
        let mut tw_s = [0.0f32; 128];
        for k in 0..n2 {
            let ang = angle_base * (k as f64 + 0.125);
            let c = cos_f64(ang) as f32;
            let s = sin_f64(ang) as f32;
            tw_c[k] = c;
            tw_s[k] = s;
            let xr = spectrum[2 * k];
            let xi = spectrum[n - 1 - 2 * k];
            re[k] = xr * c + xi * s;
            im[k] = xi * c - xr * s;
        }

        fft_radix2(&mut re[..n2], &mut im[..n2]);

        for m in 0..n2 {
            let c = tw_c[m];
            let s = tw_s[m];
            let zr = re[m];
            let zi = im[m];
            dct4[2 * m] = (zr * c + zi * s) * scale;
            dct4[n - 1 - 2 * m] = -(zi * c - zr * s) * scale;
        }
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

/// Fast-path 16-point half-length IMDCT using `[f32; 8]` registers and unrolled `fft8`.
#[inline]
fn imdct_half_16(spectrum: &[f32], out: &mut [f32], scale: f32) {
    let mut re = [0.0f32; 8];
    let mut im = [0.0f32; 8];

    for k in 0..8 {
        let xr = spectrum[2 * k];
        let xi = spectrum[15 - 2 * k];
        let (c, s) = MDCT_TWIDDLE_16[k];
        re[k] = xr * c + xi * s;
        im[k] = xi * c - xr * s;
    }

    fft8(&mut re, &mut im);

    for m in 0..8 {
        let (c, s) = MDCT_TWIDDLE_16[m];
        let zr = re[m];
        let zi = im[m];
        let d_even = (zr * c + zi * s) * scale;
        let d_odd = -(zi * c - zr * s) * scale;
        // out[i] = -dct4[15 - i]
        out[15 - 2 * m] = -d_even;
        out[2 * m] = -d_odd;
    }
}

/// Fast radix-2 FFT-based half-length IMDCT for power-of-2 spectral length `n`
/// (`n` in `8..=256`, `out.len() == n`).
///
/// Computes the middle `n` samples (`full[n/2 .. 3n/2]`) of
/// [`imdct_unwindowed_fast`] without redundant unfolding.
pub(crate) fn imdct_half_fast(spectrum: &[f32], out: &mut [f32], scale: f32) {
    let n = spectrum.len();
    assert!((8..=256).contains(&n) && n.is_power_of_two());
    assert_eq!(out.len(), n);

    if n == 16 {
        imdct_half_16(spectrum, out, scale);
        return;
    }

    let n2 = n / 2;
    let mut re = [0.0f32; 128];
    let mut im = [0.0f32; 128];

    if let Some(tw) = static_mdct_twiddles(n) {
        for k in 0..n2 {
            let xr = spectrum[2 * k];
            let xi = spectrum[n - 1 - 2 * k];
            let (c, s) = tw[k];
            re[k] = xr * c + xi * s;
            im[k] = xi * c - xr * s;
        }

        fft_radix2(&mut re[..n2], &mut im[..n2]);

        for m in 0..n2 {
            let (c, s) = tw[m];
            let zr = re[m];
            let zi = im[m];
            let d_even = (zr * c + zi * s) * scale;
            let d_odd = -(zi * c - zr * s) * scale;
            out[n - 1 - 2 * m] = -d_even;
            out[2 * m] = -d_odd;
        }
    } else {
        let angle_base = PI_F64 / (n as f64);
        let mut tw_c = [0.0f32; 128];
        let mut tw_s = [0.0f32; 128];
        for k in 0..n2 {
            let ang = angle_base * (k as f64 + 0.125);
            let c = cos_f64(ang) as f32;
            let s = sin_f64(ang) as f32;
            tw_c[k] = c;
            tw_s[k] = s;
            let xr = spectrum[2 * k];
            let xi = spectrum[n - 1 - 2 * k];
            re[k] = xr * c + xi * s;
            im[k] = xi * c - xr * s;
        }

        fft_radix2(&mut re[..n2], &mut im[..n2]);

        for m in 0..n2 {
            let c = tw_c[m];
            let s = tw_s[m];
            let zr = re[m];
            let zi = im[m];
            let d_even = (zr * c + zi * s) * scale;
            let d_odd = -(zi * c - zr * s) * scale;
            out[n - 1 - 2 * m] = -d_even;
            out[2 * m] = -d_odd;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sin_f32(x: f32) -> f32 {
        sin_f64(x as f64) as f32
    }

    fn cos_f32(x: f32) -> f32 {
        cos_f64(x as f64) as f32
    }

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
        for n in [16usize, 64, 128, 256] {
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

    #[test]
    fn half_imdct_matches_full_middle() {
        for &n in &[16usize, 64, 128, 256] {
            let mut spec = [0.0f32; 256];
            for (k, v) in spec.iter_mut().enumerate().take(n) {
                *v = ((k as f32) * 0.41 - 1.3) * 0.25;
            }
            let mut full = [0.0f32; 512];
            let mut half = [0.0f32; 256];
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
