///|
/// Special mathematical functions: error functions, Faddeeva/Voigt, Gamma/Beta,
/// incomplete Gamma/Beta, Bessel functions, and orthogonal polynomials.

///|
/// Cody's rational Chebyshev approximation for erf, erfc, and erfcx (full IEEE 754 precision).
fn erfc_cody(x : Double, mode : Int) -> Double {
  // mode: 0 = erf, 1 = erfc, 2 = erfcx
  let y = x.abs()
  if y <= 0.46875 {
    // Evaluate erf(x) directly for |x| <= 0.46875
    let ysq = if y > 1.11e-16 { y * y } else { 0.0 }
    let num = ((((1.85777706184603153e-01 * ysq + 3.16112374387056560e00) * ysq +
          1.13864154151050156e02) *
        ysq +
        3.77485237685302021e02) *
      ysq +
      3.20937758913846947e03)
    let den = ((((1.0 * ysq + 2.36012909523441209e01) * ysq +
          2.44024637934444173e02) *
        ysq +
        1.28261652607737228e03) *
      ysq +
      2.84423683343917062e03)
    let res = x * num / den
    if mode == 0 {
      return res
    }
    let erfc_val = 1.0 - res
    if mode == 1 {
      return erfc_val
    }
    return @math.exp(x * x) * erfc_val
  } else if y <= 4.0 {
    // Evaluate erfc(|x|) for 0.46875 < |x| <= 4.0
    let num = (((((((2.15311535474403846e-08 * y + 5.64188496988670089e-01) * y +
              8.88314979438837594e00) *
            y +
            6.61191906371416295e01) *
          y +
          2.98635138197400131e02) *
        y +
        8.81952221241769090e02) *
      y +
      1.71204761263407058e03) *
    y +
    2.05107837782607147e03) *
    y +
    1.23033935479799725e03
    let den = (((((((1.0 * y + 1.57449261107098347e01) * y +
              1.17693950891312499e02) *
            y +
            5.37181101862009858e02) *
          y +
          1.62138957456669019e03) *
        y +
        3.29079923573345963e03) *
      y +
      4.36261909014324716e03) *
    y +
    3.43936767414372164e03) *
    y +
    1.23033935480374942e03
    let erfcx_pos = num / den
    if mode == 2 {
      if x >= 0.0 {
        return erfcx_pos
      } else {
        return 2.0 * @math.exp(x * x) - erfcx_pos
      }
    }
    let ysq = @math.trunc(y * 16.0) / 16.0
    let del = (y - ysq) * (y + ysq)
    let erfc_pos = @math.exp(-ysq * ysq) * @math.exp(-del) * erfcx_pos
    if mode == 0 {
      let erf_pos = 1.0 - erfc_pos
      return if x < 0.0 { -erf_pos } else { erf_pos }
    } else {
      return if x < 0.0 { 2.0 - erfc_pos } else { erfc_pos }
    }
  } else {
    // Evaluate erfc(|x|) for |x| > 4.0
    let ysq = 1.0 / (y * y)
    let num = ((((1.63153871373020978e-02 * ysq + 3.05326634961232344e-01) * ysq +
          3.60344899949804439e-01) *
        ysq +
        1.25781726111229246e-01) *
      ysq +
      1.60837851487422766e-02) *
      ysq +
      6.58749161529837803e-04
    let den = ((((1.0 * ysq + 2.56852019228982242e00) * ysq +
          1.87295284992346047e00) *
        ysq +
        5.27905102951428412e-01) *
      ysq +
      6.05183413124413191e-02) *
      ysq +
      2.33520497626869185e-03
    let inv_sqrt_pi = 0.56418958354775628695
    let erfcx_pos = (inv_sqrt_pi - ysq * num / den) / y
    if mode == 2 {
      if x >= 0.0 {
        return erfcx_pos
      } else {
        return 2.0 * @math.exp(x * x) - erfcx_pos
      }
    }
    let erfc_pos = if y >= 27.0 {
      0.0
    } else {
      let ys = @math.trunc(y * 16.0) / 16.0
      let del = (y - ys) * (y + ys)
      @math.exp(-ys * ys) * @math.exp(-del) * erfcx_pos
    }
    if mode == 0 {
      let erf_pos = 1.0 - erfc_pos
      return if x < 0.0 { -erf_pos } else { erf_pos }
    } else {
      return if x < 0.0 { 2.0 - erfc_pos } else { erfc_pos }
    }
  }
}

///|
/// Error function `erf(x) = (2/sqrt(pi)) * integral_0^x exp(-t^2) dt`.
pub fn erf(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  if x.is_inf() {
    return if x > 0.0 { 1.0 } else { -1.0 }
  }
  erfc_cody(x, 0)
}

///|
/// Complementary error function `erfc(x) = 1 - erf(x)`.
pub fn erfc(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  if x.is_inf() {
    return if x > 0.0 { 0.0 } else { 2.0 }
  }
  erfc_cody(x, 1)
}

///|
/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`.
pub fn erfcx(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  erfc_cody(x, 2)
}

///|
/// Inverse error function `erfinv(y)` for `y in (-1, 1)`.
pub fn erfinv(y : Double) -> Double raise @numeric.NumericError {
  if y < -1.0 || y > 1.0 || y.is_nan() {
    raise @numeric.OutOfRange("erfinv: input \{y} outside [-1, 1]")
  }
  if y == 0.0 {
    return 0.0
  }
  if y == 1.0 {
    return 1.0 / 0.0
  }
  if y == -1.0 {
    return -1.0 / 0.0
  }
  // Winitzki initial approximation
  let a = 0.147
  let ln_term = @math.ln(1.0 - y * y)
  let t1 = 2.0 / (@numeric.PI * a) + 0.5 * ln_term
  let t2 = ln_term / a
  let mut x = @numeric.sign(y) * ((t1 * t1 - t2).sqrt() - t1).sqrt()
  // Halley's refinement to machine precision
  let two_over_sqrt_pi = 2.0 / @numeric.SQRT_PI
  for _iter = 0; _iter < 4; _iter = _iter + 1 {
    let err = erf(x) - y
    let df = two_over_sqrt_pi * @math.exp(-x * x)
    let u = err / df
    x -= u / (1.0 + x * u)
  }
  x
}

///|
/// Inverse complementary error function `erfcinv(y)` for `y in (0, 2)`.
pub fn erfcinv(y : Double) -> Double raise @numeric.NumericError {
  if y < 0.0 || y > 2.0 || y.is_nan() {
    raise @numeric.OutOfRange("erfcinv: input \{y} outside [0, 2]")
  }
  if y == 1.0 {
    return 0.0
  }
  if y >= 0.5 && y <= 1.5 {
    return erfinv(1.0 - y)
  }
  let mut x = if y < 0.5 {
    let t = (-2.0 * @math.ln(y)).sqrt()
    (t - (2.30753 + 0.27061 * t) / (1.0 + (0.99229 + 0.04481 * t) * t)) /
    @numeric.SQRT_2
  } else {
    -erfcinv(2.0 - y)
  }
  let two_over_sqrt_pi = 2.0 / @numeric.SQRT_PI
  for _iter = 0; _iter < 5; _iter = _iter + 1 {
    let err = erfc(x) - y
    let df = -two_over_sqrt_pi * @math.exp(-x * x)
    let u = err / df
    x -= u / (1.0 + x * u)
  }
  x
}

///|
/// Precomputes Weideman's N=36 rational expansion coefficients for the Faddeeva function w(z).
fn compute_weideman_coeffs(n : Int) -> (Double, FixedArray[Double]) {
  let l = (n.to_double() / @numeric.SQRT_2).sqrt()
  let m = 2 * n
  // Compute real even DFT of f(theta) = exp(-t^2) * (L^2 + t^2)
  // Sample points: theta_k = k * pi / M for k = -M+1 .. M-1 (and theta = pi gives f = 0)
  let f = FixedArray::make(m, 0.0)
  for k = 0; k < m; k = k + 1 {
    let theta = k.to_double() * @numeric.PI / m.to_double()
    if k == 0 {
      f[0] = l * l
    } else {
      let t = l * @math.tan(0.5 * theta)
      let t2 = t * t
      f[k] = @math.exp(-t2) * (l * l + t2)
    }
  }
  // Cosine Fourier coefficients a_j for j = 0 .. N-1:
  // a_j = (1 / (2M)) * (f[0] + 2 * sum_{k=1}^{M-1} f[k] * cos(j * k * pi / M))
  // In Weideman (1994), a_j is coefficient of Z^{j} in polynomial expansion of w(z),
  // with coefficient index shifted by 1: c[j] corresponds to Z^(j) for j = 0..N-1.
  let coeffs = FixedArray::make(n, 0.0)
  let inv_2m = 1.0 / (2.0 * m.to_double())
  for j = 0; j < n; j = j + 1 {
    let freq = (j + 1).to_double() * @numeric.PI / m.to_double()
    let mut s = f[0]
    for k = 1; k < m; k = k + 1 {
      s += 2.0 * f[k] * @math.cos(freq * k.to_double())
    }
    coeffs[j] = s * inv_2m
  }
  (l, coeffs)
}

///|
let weideman_data : (Double, FixedArray[Double]) = compute_weideman_coeffs(36)

///|
let inv_sqrt_pi_val : Double = 0.564189583547756286948079451560772585844

///|
/// Allocation-free unboxed upper-half-plane Faddeeva evaluation returning `(Re[w(z)], Im[w(z)])`.
/// Uses staged Laplace continued fractions for `|z| > 7` and Weideman's N=36 rational expansion
/// with real-coefficient 2-step Goertzel/Knuth Horner (halving multiplications) for `|z| <= 7`.
fn wofz_uhp_raw(zr : Double, zi : Double) -> (Double, Double) {
  if zr == 0.0 {
    return (erfcx(zi), 0.0)
  }
  let r2 = zr * zr + zi * zi
  if r2 > 49.0 {
    // Staged unboxed Laplace continued fraction:
    // |z| > 25: 5 steps, |z| > 15: 6 steps, |z| > 10: 8 steps, |z| > 7: 12 steps (all <= 2.4e-14 rel err)
    let steps = if r2 > 625.0 {
      5
    } else if r2 > 225.0 {
      6
    } else if r2 > 100.0 {
      8
    } else {
      12
    }
    let mut cfr = zr
    let mut cfi = zi
    for k = steps; k >= 1; k = k - 1 {
      let ak = 0.5 * k.to_double()
      let inv_d = ak / (cfr * cfr + cfi * cfi)
      cfr = zr - cfr * inv_d
      cfi = zi + cfi * inv_d
    }
    let scale = inv_sqrt_pi_val / (cfr * cfr + cfi * cfi)
    let wr = if zi == 0.0 {
      let x2 = zr * zr
      if x2 < 700.0 { @math.exp(-x2) } else { 0.0 }
    } else {
      cfi * scale
    }
    return (wr, cfr * scale)
  }
  // Weideman's N=36 rational approximation with 2-step Goertzel/Knuth real-coeff Horner:
  let (l, coeffs) = weideman_data
  let n = coeffs.length()
  let lp_r = l - zi
  let lp_i = zr
  let lm_r = l + zi
  let lm_i = -zr
  let lm_norm2 = lm_r * lm_r + lm_i * lm_i
  let inv_lm2 = 1.0 / lm_norm2
  let bz_r = (lp_r * lm_r + lp_i * lm_i) * inv_lm2
  let bz_i = (lp_i * lm_r - lp_r * lm_i) * inv_lm2
  let q = 2.0 * bz_r
  let r = bz_r * bz_r + bz_i * bz_i
  let mut b2 = coeffs.unsafe_get(n - 1)
  let mut b1 = coeffs.unsafe_get(n - 2) + q * b2
  for j = n - 3; j >= 1; j = j - 1 {
    let b0 = coeffs.unsafe_get(j) + q * b1 - r * b2
    b2 = b1
    b1 = b0
  }
  let pr = coeffs.unsafe_get(0) + bz_r * b1 - r * b2
  let pi = bz_i * b1
  let lm2_r = lm_r * lm_r - lm_i * lm_i
  let lm2_i = 2.0 * lm_r * lm_i
  let inv_lm4 = 2.0 * inv_lm2 * inv_lm2
  let t1_r = (pr * lm2_r + pi * lm2_i) * inv_lm4
  let t1_i = (pi * lm2_r - pr * lm2_i) * inv_lm4
  let c2 = inv_sqrt_pi_val * inv_lm2
  let t2_r = lm_r * c2
  let t2_i = -lm_i * c2
  (t1_r + t2_r, t1_i + t2_i)
}

///|
/// Real part of upper-half-plane Faddeeva `Re[w(zr + i*zi)]` for Voigt profile hot loops.
fn wofz_uhp_re(zr : Double, zi : Double) -> Double {
  if zr == 0.0 {
    return erfcx(zi)
  }
  let r2 = zr * zr + zi * zi
  if r2 > 49.0 {
    let steps = if r2 > 625.0 {
      5
    } else if r2 > 225.0 {
      6
    } else if r2 > 100.0 {
      8
    } else {
      12
    }
    let mut cfr = zr
    let mut cfi = zi
    for k = steps; k >= 1; k = k - 1 {
      let ak = 0.5 * k.to_double()
      let inv_d = ak / (cfr * cfr + cfi * cfi)
      cfr = zr - cfr * inv_d
      cfi = zi + cfi * inv_d
    }
    return cfi * inv_sqrt_pi_val / (cfr * cfr + cfi * cfi)
  }
  let (l, coeffs) = weideman_data
  let n = coeffs.length()
  let lp_r = l - zi
  let lp_i = zr
  let lm_r = l + zi
  let lm_i = -zr
  let inv_lm2 = 1.0 / (lm_r * lm_r + lm_i * lm_i)
  let bz_r = (lp_r * lm_r + lp_i * lm_i) * inv_lm2
  let bz_i = (lp_i * lm_r - lp_r * lm_i) * inv_lm2
  let q = 2.0 * bz_r
  let r = bz_r * bz_r + bz_i * bz_i
  let mut b2 = coeffs.unsafe_get(n - 1)
  let mut b1 = coeffs.unsafe_get(n - 2) + q * b2
  for j = n - 3; j >= 1; j = j - 1 {
    let b0 = coeffs.unsafe_get(j) + q * b1 - r * b2
    b2 = b1
    b1 = b0
  }
  let pr = coeffs.unsafe_get(0) + bz_r * b1 - r * b2
  let pi = bz_i * b1
  let lm2_r = lm_r * lm_r - lm_i * lm_i
  let lm2_i = 2.0 * lm_r * lm_i
  let inv_lm4 = 2.0 * inv_lm2 * inv_lm2
  (pr * lm2_r + pi * lm2_i) * inv_lm4 + lm_r * inv_sqrt_pi_val * inv_lm2
}

///|
/// Faddeeva function `w(z) = exp(-z^2) * erfc(-i*z)` in the complex plane.
/// Uses Weideman's N=36 rational expansion (upper half-plane), Laplace continued
/// fraction for large `|z|`, and exact reflection symmetry for `Im(z) < 0`.
pub fn wofz(z : @complex.Complex) -> @complex.Complex {
  if z.im < 0.0 {
    // Symmetry: w(z) = 2*exp(-z^2) - w(-z)
    let (nr, ni) = wofz_uhp_raw(-z.re, -z.im)
    let x2_minus_y2 = z.re * z.re - z.im * z.im
    let two_xy = 2.0 * z.re * z.im
    let emag = 2.0 * @math.exp(-x2_minus_y2)
    let er = emag * @math.cos(-two_xy)
    let ei = emag * @math.sin(-two_xy)
    return @complex.Complex::new(er - nr, ei - ni)
  }
  let (wr, wi) = wofz_uhp_raw(z.re, z.im)
  @complex.Complex::new(wr, wi)
}

///|
/// Normalized Voigt profile (convolution of Gaussian with std `sigma` and Lorentzian with HWHM `gamma`).
/// Matches `scipy.special.voigt_profile(x, sigma, gamma)` with unit integral over `(-inf, +inf)`.
pub fn voigt_profile(
  x : Double,
  sigma : Double,
  gamma : Double,
) -> Double raise @numeric.NumericError {
  if sigma < 0.0 || gamma < 0.0 {
    raise @numeric.InvalidInput(
      "voigt_profile: sigma (\{sigma}) and gamma (\{gamma}) must be non-negative",
    )
  }
  if sigma == 0.0 && gamma == 0.0 {
    raise @numeric.InvalidInput(
      "voigt_profile: sigma and gamma cannot both be zero",
    )
  }
  if sigma == 0.0 {
    return gamma / (@numeric.PI * (x * x + gamma * gamma))
  }
  if gamma == 0.0 {
    let inv_s = 1.0 / sigma
    let u = x * inv_s
    return @math.exp(-0.5 * u * u) * inv_s * (0.5 * @numeric.SQRT_2 * inv_sqrt_pi_val)
  }
  let inv_denom = (0.5 * @numeric.SQRT_2) / sigma
  wofz_uhp_re(x * inv_denom, gamma * inv_denom) * (inv_denom * inv_sqrt_pi_val)
}

///|
/// High-throughput batch evaluation of `voigt_profile(xs[i], sigma, gamma)` hoisting
/// validation and scale factors outside the loop (zero per-point error overhead or tuple boxing).
pub fn voigt_profile_array(
  xs : Array[Double],
  sigma : Double,
  gamma : Double,
) -> Array[Double] raise @numeric.NumericError {
  if sigma < 0.0 || gamma < 0.0 {
    raise @numeric.InvalidInput(
      "voigt_profile_array: sigma (\{sigma}) and gamma (\{gamma}) must be non-negative",
    )
  }
  if sigma == 0.0 && gamma == 0.0 {
    raise @numeric.InvalidInput(
      "voigt_profile_array: sigma and gamma cannot both be zero",
    )
  }
  let n = xs.length()
  let out = Array::make(n, 0.0)
  if sigma == 0.0 {
    let norm = gamma / @numeric.PI
    let g2 = gamma * gamma
    for i = 0; i < n; i = i + 1 {
      let x = xs.unsafe_get(i)
      out.unsafe_set(i, norm / (x * x + g2))
    }
    return out
  }
  if gamma == 0.0 {
    let norm = (0.5 * @numeric.SQRT_2 * inv_sqrt_pi_val) / sigma
    let inv_2s2 = -0.5 / (sigma * sigma)
    for i = 0; i < n; i = i + 1 {
      let x = xs.unsafe_get(i)
      out.unsafe_set(i, norm * @math.exp(x * x * inv_2s2))
    }
    return out
  }
  let inv_denom = (0.5 * @numeric.SQRT_2) / sigma
  let zi = gamma * inv_denom
  let scale = inv_denom * inv_sqrt_pi_val
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, wofz_uhp_re(xs.unsafe_get(i) * inv_denom, zi) * scale)
  }
  out
}

///|
/// High-throughput batch evaluation of `erf(xs[i])`.
pub fn erf_array(xs : Array[Double]) -> Array[Double] {
  let n = xs.length()
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, erf(xs.unsafe_get(i)))
  }
  out
}

///|
/// Lanczos g=7 coefficients for double-precision lgamma/gamma.
let lanczos_p : FixedArray[Double] = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
]

///|
/// Natural logarithm of the absolute value of the Gamma function `ln|Gamma(x)|`.
pub fn lgamma(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  if x < 0.5 {
    // Reflection formula: Gamma(x) * Gamma(1-x) = pi / sin(pi*x)
    let sin_pi_x = @math.sin(@numeric.PI * x).abs()
    if sin_pi_x == 0.0 {
      return 1.0 / 0.0
    }
    return @math.ln(@numeric.PI / sin_pi_x) - lgamma(1.0 - x)
  }
  let z = x - 1.0
  let mut acc = lanczos_p[0]
  for i = 1; i < 9; i = i + 1 {
    acc += lanczos_p[i] / (z + i.to_double())
  }
  let t = z + 7.5
  0.5 * @math.ln(@numeric.TAU) + (z + 0.5) * @math.ln(t) - t + @math.ln(acc)
}

///|
/// Gamma function `Gamma(x)` with reflection formula for negative non-integers.
pub fn gamma(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  if x < 0.5 {
    let sin_pi_x = @math.sin(@numeric.PI * x)
    if sin_pi_x == 0.0 {
      return 0.0 / 0.0
    }
    return @numeric.PI / (sin_pi_x * gamma(1.0 - x))
  }
  let z = x - 1.0
  let mut acc = lanczos_p[0]
  for i = 1; i < 9; i = i + 1 {
    acc += lanczos_p[i] / (z + i.to_double())
  }
  let t = z + 7.5
  @numeric.TAU.sqrt() * @math.pow(t, z + 0.5) * @math.exp(-t) * acc
}

///|
/// Digamma function `psi(x) = d/dx ln(Gamma(x))`.
pub fn digamma(x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  if x <= 0.0 {
    let f = @math.floor(x)
    if x == f {
      return 0.0 / 0.0
    }
    return digamma(1.0 - x) - @numeric.PI / @math.tan(@numeric.PI * x)
  }
  let mut z = x
  let mut result = 0.0
  while z < 16.0 {
    result -= 1.0 / z
    z += 1.0
  }
  let inv = 1.0 / z
  let inv2 = inv * inv
  result += @math.ln(z) -
    0.5 * inv -
    inv2 * (
      1.0 / 12.0 -
      inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0)))
    )
  result
}

///|
/// Natural logarithm of the Beta function `ln(B(a, b))`.
pub fn lbeta(a : Double, b : Double) -> Double {
  lgamma(a) + lgamma(b) - lgamma(a + b)
}

///|
/// Euler Beta function `B(a, b) = Gamma(a)*Gamma(b) / Gamma(a+b)`.
pub fn beta(a : Double, b : Double) -> Double {
  @math.exp(lbeta(a, b))
}

///|
/// Series representation for regularized lower incomplete gamma P(a, x).
fn gammainc_series(a : Double, x : Double) -> Double {
  let mut ap = a
  let mut term = 1.0 / a
  let mut sum = term
  for _n = 0; _n < 300; _n = _n + 1 {
    ap += 1.0
    term *= x / ap
    sum += term
    if term.abs() < sum.abs() * 1.0e-15 {
      break
    }
  }
  sum * @math.exp(-x + a * @math.ln(x) - lgamma(a))
}

///|
/// Continued fraction representation for regularized upper incomplete gamma Q(a, x).
fn gammaincc_cf(a : Double, x : Double) -> Double {
  let fpmin = 1.0e-300
  let mut b = x + 1.0 - a
  let mut c = 1.0 / fpmin
  let mut d = 1.0 / b
  let mut h = d
  for i = 1; i <= 300; i = i + 1 {
    let an = -i.to_double() * (i.to_double() - a)
    b += 2.0
    d = an * d + b
    if d.abs() < fpmin {
      d = fpmin
    }
    c = b + an / c
    if c.abs() < fpmin {
      c = fpmin
    }
    d = 1.0 / d
    let del = d * c
    h *= del
    if (del - 1.0).abs() < 1.0e-15 {
      break
    }
  }
  @math.exp(-x + a * @math.ln(x) - lgamma(a)) * h
}

///|
/// Regularized lower incomplete gamma function `P(a, x) = (1/Gamma(a)) * int_0^x t^(a-1) e^-t dt`.
pub fn gammainc(a : Double, x : Double) -> Double raise @numeric.NumericError {
  if a <= 0.0 || x < 0.0 {
    raise @numeric.OutOfRange("gammainc: requires a > 0 and x >= 0")
  }
  if x == 0.0 {
    return 0.0
  }
  if x < a + 1.0 {
    gammainc_series(a, x)
  } else {
    1.0 - gammaincc_cf(a, x)
  }
}

///|
/// Regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`.
pub fn gammaincc(a : Double, x : Double) -> Double raise @numeric.NumericError {
  if a <= 0.0 || x < 0.0 {
    raise @numeric.OutOfRange("gammaincc: requires a > 0 and x >= 0")
  }
  if x == 0.0 {
    return 1.0
  }
  if x < a + 1.0 {
    1.0 - gammainc_series(a, x)
  } else {
    gammaincc_cf(a, x)
  }
}

///|
/// Lentz continued fraction for regularized incomplete beta.
fn betacf(a : Double, b : Double, x : Double) -> Double {
  let fpmin = 1.0e-300
  let qab = a + b
  let qap = a + 1.0
  let qam = a - 1.0
  let mut c = 1.0
  let mut d = 1.0 - qab * x / qap
  if d.abs() < fpmin {
    d = fpmin
  }
  d = 1.0 / d
  let mut h = d
  for m = 1; m <= 300; m = m + 1 {
    let fm = m.to_double()
    let m2 = 2.0 * fm
    let aa1 = fm * (b - fm) * x / ((qam + m2) * (a + m2))
    d = 1.0 + aa1 * d
    if d.abs() < fpmin {
      d = fpmin
    }
    c = 1.0 + aa1 / c
    if c.abs() < fpmin {
      c = fpmin
    }
    d = 1.0 / d
    h *= d * c
    let aa2 = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2))
    d = 1.0 + aa2 * d
    if d.abs() < fpmin {
      d = fpmin
    }
    c = 1.0 + aa2 / c
    if c.abs() < fpmin {
      c = fpmin
    }
    d = 1.0 / d
    let del = d * c
    h *= del
    if (del - 1.0).abs() < 1.0e-15 {
      break
    }
  }
  h
}

///|
/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0`, `b > 0`.
pub fn betainc(
  a : Double,
  b : Double,
  x : Double,
) -> Double raise @numeric.NumericError {
  if a <= 0.0 || b <= 0.0 || x < 0.0 || x > 1.0 {
    raise @numeric.OutOfRange(
      "betainc: requires a > 0, b > 0, and 0 <= x <= 1",
    )
  }
  if x == 0.0 {
    return 0.0
  }
  if x == 1.0 {
    return 1.0
  }
  let bt = @math.exp(
    lgamma(a + b) -
    lgamma(a) -
    lgamma(b) +
    a * @math.ln(x) +
    b * @math.ln(1.0 - x),
  )
  if x < (a + 1.0) / (a + b + 2.0) {
    bt * betacf(a, b, x) / a
  } else {
    1.0 - bt * betacf(b, a, 1.0 - x) / b
  }
}

///|
/// Clenshaw evaluation of Chebyshev series `0.5 * c[0] + sum_{k=1}^{n-1} c[k] * T_k(u)`.
fn cheb_eval(c : FixedArray[Double], u : Double) -> Double {
  let u2 = 2.0 * u
  let mut b1 = 0.0
  let mut b2 = 0.0
  for k = c.length() - 1; k >= 1; k = k - 1 {
    let b0 = u2 * b1 - b2 + c.unsafe_get(k)
    b2 = b1
    b1 = b0
  }
  u * b1 - b2 + 0.5 * c.unsafe_get(0)
}

///|
/// Verified 15-16 digit Chebyshev minimax tables for Bessel functions J0, J1, Y0, Y1, I0, I1, K0, K1.
let ch_j0_a : FixedArray[Double] = [
  1.00254161968939104e-01, -6.65223007764405128e-01, 2.48983703498281250e-01, -3.32527231700357195e-02,
  2.31141793046928242e-03, -9.91127741993840135e-05, 2.89167086435368958e-06, -6.12108585684376094e-08,
  9.83864945107914765e-10, -1.24237347026798922e-11, 1.26408866013560939e-13, -8.13138076836972257e-16,
  -2.41234983378024737e-17,
]

///|
let ch_j0_b : FixedArray[Double] = [
  6.74561680397157970e-02, 3.19140889776101055e-01, -1.71387866226127561e-01, -2.95972169514387186e-02,
  2.43165668954113019e-02, -5.09791789318435589e-03, 5.91202733686400895e-04, -4.53408338432088526e-05,
  2.50770849838594448e-06, -1.05502511838211511e-07, 3.50342101382576827e-09, -9.43809017755776331e-11,
  2.10741114907127616e-12, -3.90504956929854652e-14, 1.38571879665372322e-15, 4.16141357755406976e-16,
  4.32894822419149783e-16,
]

///|
let ch_j1_a : FixedArray[Double] = [
  3.82738584866672116e-01, -2.53615218307906398e-01, 5.01270809844695450e-02, -4.63151480962504993e-03,
  2.47996229415856269e-04, -8.67894868626204386e-06, 2.14293917128853686e-07, -3.93609304700994096e-09,
  5.59117759576239072e-11, -6.32893234957872426e-13, 5.75397951399318763e-15, 9.29576307964231907e-17,
  7.03037346221069281e-18,
]

///|
let ch_j1_b : FixedArray[Double] = [
  -3.40902188429396749e-02, 4.03236919568351684e-02, 1.90999294530770740e-02, -1.68055967852073530e-02,
  4.30132097735780750e-03, -5.94552188266659894e-04, 5.30560663705723019e-05, -3.34945458031424399e-06,
  1.58426886541660156e-07, -5.84325015471140333e-09, 1.73117752912563760e-10, -4.21600594198304549e-12,
  8.59847115790247571e-14, -1.44018132109628022e-15, 7.62600703071991681e-17, 1.14931994788804691e-16,
  1.19499408198636692e-16,
]

///|
let ch_r0_a : FixedArray[Double] = [
  6.94482886219498385e-01, 1.65198517546482682e-01, -2.14248185697088783e-01, 3.83362182506313751e-02,
  -3.11035381228595221e-03, 1.47711066775575516e-04, -4.64575823566019258e-06, 1.04304431716202442e-07,
  -1.75912805603175605e-09, 2.31302862673259287e-11, -2.43940867397478278e-13, 2.06136648549237744e-15,
  3.98173247845301503e-17, -3.85637160225937858e-17,
]

///|
let ch_r0_b : FixedArray[Double] = [
  -2.79495706953601653e-01, -1.45483959049815176e-01, 3.27209389844654031e-01, -2.96437891609154791e-02,
  -2.16694996464541177e-02, 6.41844684469775571e-03, -8.63426462218661820e-04, 7.26155509095706837e-05,
  -4.29188647266914543e-06, 1.90139427195934040e-07, -6.58601602341300513e-09, 1.83851048646358492e-10,
  -4.23405647497518238e-12, 7.99919187488497448e-14, -3.25505274860818372e-15, -1.76092051096948810e-15,
  -1.62992178347892702e-15, -8.62347302940658089e-17,
]

///|
let ch_r1_a : FixedArray[Double] = [
  6.20844776753860517e-02, 1.69102101343425931e-01, -5.17966743481077171e-02, 5.83380933783064510e-03,
  -3.52918238798295670e-04, 1.34641269333632803e-05, -3.55108410873545936e-07, 6.87712890311577003e-09,
  -1.02079599547527655e-10, 1.19872755249611149e-12, -1.07461528418189081e-14, -5.96216327176934957e-16,
  6.45984595025808628e-16, -5.67241024117259851e-16,
]

///|
let ch_r1_b : FixedArray[Double] = [
  7.70162591424385506e-02, -1.14793232032694523e-01, 1.92062492842842887e-02, 1.27199499142349234e-02,
  -5.02978187641084373e-03, 8.28244113242246642e-04, -8.20920968797942796e-05, 5.57976331796526789e-06,
  -2.79275533106572937e-07, 1.07814120238743463e-08, -3.31836152909451444e-10, 8.34963340330154014e-12,
  -1.75472915752285068e-13, 2.75298582758445876e-15, -2.62212601349724739e-16, -5.75948522815034059e-17,
  -8.75561016917825174e-17, 2.82163615389352529e-17,
]

///|
let ch_p0 : FixedArray[Double] = [
  1.99892069869503697e+00, -5.36522046812966478e-04, 3.07518478733512582e-06, -5.17059454059089207e-08,
  1.63064632586681912e-09, -7.86408837355478951e-11, 5.16824907523250054e-12, -4.30431623503479965e-13,
  4.31842062109666358e-14, -5.42708239459344099e-15, 6.55942314353730183e-16,
]

///|
let ch_q0 : FixedArray[Double] = [
  -3.11117092106740177e-02, 6.83851994261155174e-05, -7.41449841104394340e-07, 1.79724572469626339e-08,
  -7.27191592281761692e-10, 4.22012212993044681e-11, -3.20674707965438836e-12, 3.00612933187122643e-13,
  -3.33628253062351332e-14, 4.26188693169148036e-15, -6.10016187953602018e-16,
]

///|
let ch_p1 : FixedArray[Double] = [
  2.00180608172002694e+00, 8.98989833085986367e-04, -3.98728430049720764e-06, 6.17763396130229653e-08,
  -1.87189104928348060e-09, 8.81690113713889945e-11, -5.70488968565374677e-12, 4.69941143291241481e-13,
  -4.69390151747184348e-14, 5.08902815721246071e-15, -9.32413868337533813e-16,
]

///|
let ch_q1 : FixedArray[Double] = [
  9.35555741390706463e-02, -9.62772354915654839e-05, 9.13861525795564610e-07, -2.09597813834348713e-08,
  8.22919328979845183e-10, -4.68636376517559024e-11, 3.51521875572701620e-12, -3.26434917237352490e-13,
  3.59651002555805288e-14, -4.58177739455153943e-15, 6.51307350066354651e-16,
]

///|
let ch_i0_a : FixedArray[Double] = [
  1.03930183012532389e+01, 5.06025120666107142e+00, 9.49299927173001823e-01, 9.05165805147484653e-02,
  5.14677562426518395e-03, 1.93087948321849856e-04, 5.12110958693812353e-06, 1.00925488428897127e-07,
  1.53451094192513793e-09, 1.85339002175058387e-11, 1.82322689931679882e-13, 1.63584423784612909e-15,
  5.78530279238265166e-16,
]

///|
let ch_i0_b : FixedArray[Double] = [
  8.15661383428713305e-01, 5.89105997014989155e-03, 2.58813300271653560e-04, 2.32834554957075859e-05,
  8.14959214025289327e-07, -6.99212947516338230e-07, -1.53270906247003277e-07, 2.39458123559347334e-08,
  9.76169865383666457e-09, -1.83742839644568043e-09, -5.30043181871595048e-10, 1.96896692201443957e-10,
  9.29805061070099192e-12, -1.72470344212902194e-11, 3.02540598910022718e-12, 6.93949617821404408e-13,
  -4.44735394344863977e-13, 6.87788584766146904e-14, 1.81431475745896797e-14, -1.19950165251847540e-14,
]

///|
let ch_i0_c : FixedArray[Double] = [
  8.01088358871623551e-01, 1.61683915845777350e-03, 1.52078533754578015e-05, 2.75070447139488718e-07,
  7.61931580328667479e-09, 2.91944194025835907e-10, 1.46424727811428346e-11, 9.31239189493754393e-13,
  7.38571530323195446e-14, 7.15465013623184376e-15, 8.63675450601952832e-16, 2.01336343430558173e-16,
  6.87384177355809811e-17, -1.20400651254515267e-16,
]

///|
let ch_i1_a : FixedArray[Double] = [
  2.66638354729608373e+00, 9.59608847889243166e-01, 1.36257943965548162e-01, 1.03089207162412200e-02,
  4.83073193425615464e-04, 1.53694677106179511e-05, 3.53322620580344589e-07, 6.13895081541223145e-09,
  8.34118837368669208e-11, 9.10023412962340794e-13, 8.12078269213367676e-15, 1.91144843009194432e-16,
  7.78457159844592184e-17,
]

///|
let ch_i1_b : FixedArray[Double] = [
  7.47669012928897203e-01, -1.59189297724607291e-02, -3.83269010378388137e-04, -3.01797067681653384e-05,
  -1.33768436341328775e-06, 7.40599928664305816e-07, 1.79659349800126780e-07, -2.27260159327237130e-08,
  -1.10047282410839775e-08, 1.77801095629362069e-09, 6.07518712311509723e-10, -2.00648568452529291e-10,
  -1.40258646710855750e-11, 1.83110675060216277e-11, -2.88893757006969398e-12, -8.05809737512708235e-13,
  4.61701857301655139e-13, -6.44782079291250643e-14, -2.06093822563424567e-14, 1.26305758386957567e-14,
]

///|
let ch_i1_c : FixedArray[Double] = [
  7.88390602362533444e-01, -4.77153188918253736e-03, -2.49218292633878987e-05, -3.78447331784938137e-07,
  -9.62129802304506621e-09, -3.50205022967009505e-10, -1.69699408605200608e-11, -1.05261058116340456e-12,
  -8.19197140677907498e-14, -8.07063834165622218e-15, -1.02131844648134518e-15, 1.66425033476524931e-17,
  4.22838847269346729e-17, -1.24845880161705836e-16,
]

///|
let ch_k0_a : FixedArray[Double] = [
  -5.35327393233902438e-01, 3.44289899924628107e-01, 3.59799365153619100e-02, 1.26461541144646844e-03,
  2.28621210316607668e-05, 2.53479107487135326e-07, 1.90451677575153222e-09, 1.03493347043876784e-11,
  4.29498423588567380e-14, 2.85687272449930418e-17, 4.14253321315977141e-16,
]

///|
let ch_k0_b : FixedArray[Double] = [
  2.42356052096672059e+00, -2.23565260569981092e-02, 7.73418115469267069e-04, -4.28100668886538006e-05,
  3.08170017363938384e-06, -2.63936722280167305e-07, 2.56371302561741315e-08, -2.74270556569963797e-09,
  3.16942938907716076e-10, -3.90239263429667527e-11, 5.06803084741880294e-12, -6.88503616098901094e-13,
  9.76801105279090365e-14, -1.45418616384618282e-14,
]

///|
let ch_k0_c : FixedArray[Double] = [
  2.48798130173692389e+00, -9.17485269102560723e-03, 1.44455093177586020e-04, -4.01361417529978726e-06,
  1.56783180930118726e-07, -7.77011061536218156e-09, 4.61118200480864493e-10, -3.15858927554812929e-11,
  2.43501920016431228e-12, -2.07826919736142646e-13, 1.91730312182336604e-14, -1.67899548431105217e-15,
]

///|
let ch_k1_a : FixedArray[Double] = [
  1.52530022733894799e+00, -3.53155960776545208e-01, -1.22611180822656735e-01, -6.97572385964013823e-03,
  -1.73028895751148369e-04, -2.43340614184745689e-06, -2.21338761433736986e-08, -1.41148932521423590e-10,
  -6.66618019465325951e-13, -2.90292421177562598e-15, -3.44776290850390410e-17,
]

///|
let ch_k1_b : FixedArray[Double] = [
  2.77443134069738750e+00, 7.57198995319934426e-02, -1.44105155647554582e-03, 6.65011695514207066e-05,
  -4.36998470957489227e-06, 3.54027749804993949e-07, -3.31116376864858120e-08, 3.44597779478039712e-09,
  -3.89893298202714789e-10, 4.72078322613644907e-11, -6.04815243027134741e-12, 8.13152279885431817e-13,
  -1.13646071719930575e-13, 1.60507458019099047e-14,
]

///|
let ch_k1_c : FixedArray[Double] = [
  2.56379308343738987e+00, 2.83288781304972467e-02, -2.47537067390537742e-04, 5.77197245167887073e-06,
  -2.06893921997179653e-07, 9.73998324224970013e-09, -5.58533548187731266e-10, 3.73300940940263226e-11,
  -2.82499110909606443e-12, 2.36860661292914720e-13, -2.18414696051549839e-14, 2.39619522141021335e-15,
]

///|
let two_over_pi_val : Double = 0.6366197723675813430755350534900574481378

///|
/// Bessel function of the first kind of order 0: `J_0(x)` (full double precision via Chebyshev minimax).
pub fn bessel_j0(x : Double) -> Double {
  let ax = x.abs()
  if ax.is_nan() {
    return ax
  }
  if ax <= 4.0 {
    return cheb_eval(ch_j0_a, ax * ax * 0.125 - 1.0)
  }
  if ax <= 8.0 {
    return cheb_eval(ch_j0_b, (ax * ax - 40.0) / 24.0)
  }
  if ax.is_inf() {
    return 0.0
  }
  let z = 8.0 / ax
  let u = 2.0 * z * z - 1.0
  let p = cheb_eval(ch_p0, u)
  let q = z * cheb_eval(ch_q0, u)
  let chi = ax - 0.25 * @numeric.PI
  (two_over_pi_val / ax).sqrt() * (p * @math.cos(chi) - q * @math.sin(chi))
}

///|
/// Bessel function of the first kind of order 1: `J_1(x)` (full double precision via Chebyshev minimax).
pub fn bessel_j1(x : Double) -> Double {
  let ax = x.abs()
  if ax.is_nan() {
    return ax
  }
  let mag = if ax <= 4.0 {
    ax * cheb_eval(ch_j1_a, ax * ax * 0.125 - 1.0)
  } else if ax <= 8.0 {
    ax * cheb_eval(ch_j1_b, (ax * ax - 40.0) / 24.0)
  } else if ax.is_inf() {
    0.0
  } else {
    let z = 8.0 / ax
    let u = 2.0 * z * z - 1.0
    let p = cheb_eval(ch_p1, u)
    let q = z * cheb_eval(ch_q1, u)
    let chi = ax - 0.75 * @numeric.PI
    (two_over_pi_val / ax).sqrt() * (p * @math.cos(chi) - q * @math.sin(chi))
  }
  if x < 0.0 { -mag } else { mag }
}

///|
/// Bessel function of the first kind of integer order `n`: `J_n(x)`.
pub fn bessel_jn(n : Int, x : Double) -> Double {
  if n < 0 {
    let val = bessel_jn(-n, x)
    return if (-n) % 2 == 1 { -val } else { val }
  }
  if n == 0 {
    return bessel_j0(x)
  }
  if n == 1 {
    return bessel_j1(x)
  }
  let ax = x.abs()
  if ax == 0.0 {
    return 0.0
  }
  let ans = if ax > n.to_double() {
    let tox = 2.0 / ax
    let mut bjm = bessel_j0(ax)
    let mut bj = bessel_j1(ax)
    for j = 1; j < n; j = j + 1 {
      let bjp = j.to_double() * tox * bj - bjm
      bjm = bj
      bj = bjp
    }
    bj
  } else {
    let tox = 2.0 / ax
    let m = 2 * ((n + (40.0 * n.to_double()).sqrt().to_int()) / 2) + 2
    let mut bjp = 0.0
    let mut bj = 1.0
    let mut sum = 0.0
    let mut target = 0.0
    for j = m; j >= 1; j = j - 1 {
      if j == n {
        target = bj
      }
      if j % 2 == 0 {
        sum += 2.0 * bj
      }
      let bjm = j.to_double() * tox * bj - bjp
      bjp = bj
      bj = bjm
      if bj.abs() > 1.0e10 {
        bj *= 1.0e-10
        bjp *= 1.0e-10
        target *= 1.0e-10
        sum *= 1.0e-10
      }
    }
    sum += bj
    target / sum
  }
  if x < 0.0 && n % 2 == 1 { -ans } else { ans }
}

///|
/// Bessel function of the second kind of order 0: `Y_0(x)` for `x > 0` (full double precision).
pub fn bessel_y0(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_y0: requires x > 0")
  }
  if x <= 4.0 {
    let u = x * x * 0.125 - 1.0
    return cheb_eval(ch_r0_a, u) +
      two_over_pi_val * @math.ln(x) * cheb_eval(ch_j0_a, u)
  }
  if x <= 8.0 {
    let u = (x * x - 40.0) / 24.0
    return cheb_eval(ch_r0_b, u) +
      two_over_pi_val * @math.ln(x) * cheb_eval(ch_j0_b, u)
  }
  if x.is_inf() {
    return 0.0
  }
  let z = 8.0 / x
  let u = 2.0 * z * z - 1.0
  let p = cheb_eval(ch_p0, u)
  let q = z * cheb_eval(ch_q0, u)
  let chi = x - 0.25 * @numeric.PI
  (two_over_pi_val / x).sqrt() * (p * @math.sin(chi) + q * @math.cos(chi))
}

///|
/// Bessel function of the second kind of order 1: `Y_1(x)` for `x > 0` (full double precision).
pub fn bessel_y1(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_y1: requires x > 0")
  }
  if x <= 4.0 {
    let u = x * x * 0.125 - 1.0
    return x * (cheb_eval(ch_r1_a, u) +
      two_over_pi_val * @math.ln(x) * cheb_eval(ch_j1_a, u)) -
      two_over_pi_val / x
  }
  if x <= 8.0 {
    let u = (x * x - 40.0) / 24.0
    return x * (cheb_eval(ch_r1_b, u) +
      two_over_pi_val * @math.ln(x) * cheb_eval(ch_j1_b, u)) -
      two_over_pi_val / x
  }
  if x.is_inf() {
    return 0.0
  }
  let z = 8.0 / x
  let u = 2.0 * z * z - 1.0
  let p = cheb_eval(ch_p1, u)
  let q = z * cheb_eval(ch_q1, u)
  let chi = x - 0.75 * @numeric.PI
  (two_over_pi_val / x).sqrt() * (p * @math.sin(chi) + q * @math.cos(chi))
}

///|
/// Modified Bessel function of the first kind of order 0: `I_0(x)` (full double precision).
pub fn bessel_i0(x : Double) -> Double {
  let ax = x.abs()
  if ax.is_nan() {
    return ax
  }
  if ax == 0.0 {
    return 1.0
  }
  if ax <= 4.0 {
    return cheb_eval(ch_i0_a, ax * ax * 0.125 - 1.0)
  }
  if ax <= 16.0 {
    let z = 4.0 / ax
    let val = cheb_eval(ch_i0_b, (8.0 * z - 5.0) / 3.0)
    return @math.exp(ax) * val / ax.sqrt()
  }
  let z = 16.0 / ax
  let val = cheb_eval(ch_i0_c, 2.0 * z - 1.0)
  let half_e = @math.exp(0.5 * ax)
  (half_e / ax.sqrt()) * (half_e * val)
}

///|
/// Modified Bessel function of the first kind of order 1: `I_1(x)` (full double precision).
pub fn bessel_i1(x : Double) -> Double {
  let ax = x.abs()
  if ax.is_nan() {
    return ax
  }
  if ax == 0.0 {
    return 0.0
  }
  let ans = if ax <= 4.0 {
    ax * cheb_eval(ch_i1_a, ax * ax * 0.125 - 1.0)
  } else if ax <= 16.0 {
    let z = 4.0 / ax
    let val = cheb_eval(ch_i1_b, (8.0 * z - 5.0) / 3.0)
    @math.exp(ax) * val / ax.sqrt()
  } else {
    let z = 16.0 / ax
    let val = cheb_eval(ch_i1_c, 2.0 * z - 1.0)
    let half_e = @math.exp(0.5 * ax)
    (half_e / ax.sqrt()) * (half_e * val)
  }
  if x < 0.0 { -ans } else { ans }
}

///|
/// Bessel function of the second kind of integer order `n`: `Y_n(x)` for `x > 0`.
pub fn bessel_yn(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 {
    raise @numeric.OutOfRange("bessel_yn: requires x > 0")
  }
  if n < 0 {
    let val = bessel_yn(-n, x)
    return if (-n) % 2 == 1 { -val } else { val }
  }
  if n == 0 {
    return bessel_y0(x)
  }
  if n == 1 {
    return bessel_y1(x)
  }
  let tox = 2.0 / x
  let mut bym = bessel_y0(x)
  let mut by = bessel_y1(x)
  for j = 1; j < n; j = j + 1 {
    let byp = j.to_double() * tox * by - bym
    bym = by
    by = byp
  }
  by
}

///|
/// Modified Bessel function of the second kind of order 0: `K_0(x)` for `x > 0` (full double precision).
pub fn bessel_k0(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_k0: requires x > 0")
  }
  if x <= 2.0 {
    let x2 = x * x
    let i0 = cheb_eval(ch_i0_a, x2 * 0.125 - 1.0)
    return cheb_eval(ch_k0_a, 0.5 * x2 - 1.0) - @math.ln(0.5 * x) * i0
  }
  if x > 745.0 {
    return 0.0
  }
  let val = if x <= 8.0 {
    let z = 2.0 / x
    cheb_eval(ch_k0_b, (8.0 * z - 5.0) / 3.0)
  } else {
    let z = 8.0 / x
    cheb_eval(ch_k0_c, 2.0 * z - 1.0)
  }
  if x > 700.0 {
    let half_e = @math.exp(-0.5 * x)
    (half_e / x.sqrt()) * (half_e * val)
  } else {
    @math.exp(-x) * val / x.sqrt()
  }
}

///|
/// Modified Bessel function of the second kind of order 1: `K_1(x)` for `x > 0` (full double precision).
pub fn bessel_k1(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_k1: requires x > 0")
  }
  if x <= 2.0 {
    let x2 = x * x
    let i1 = x * cheb_eval(ch_i1_a, x2 * 0.125 - 1.0)
    return cheb_eval(ch_k1_a, 0.5 * x2 - 1.0) / x + @math.ln(0.5 * x) * i1
  }
  if x > 745.0 {
    return 0.0
  }
  let val = if x <= 8.0 {
    let z = 2.0 / x
    cheb_eval(ch_k1_b, (8.0 * z - 5.0) / 3.0)
  } else {
    let z = 8.0 / x
    cheb_eval(ch_k1_c, 2.0 * z - 1.0)
  }
  if x > 700.0 {
    let half_e = @math.exp(-0.5 * x)
    (half_e / x.sqrt()) * (half_e * val)
  } else {
    @math.exp(-x) * val / x.sqrt()
  }
}

///|
/// Modified Bessel function of the first kind of integer order `n`: `I_n(x)` (full double precision).
/// Uses Miller's stable downward recurrence normalized against `I_0(x)` (exact symmetry `I_{-n}(x) = I_n(x)`).
pub fn bessel_in(n : Int, x : Double) -> Double {
  if x.is_nan() {
    return x
  }
  let an = if n < 0 { -n } else { n }
  if an == 0 {
    return bessel_i0(x)
  }
  if an == 1 {
    return bessel_i1(x)
  }
  let ax = x.abs()
  if ax == 0.0 {
    return 0.0
  }
  // Miller's downward recurrence: I_{k-1}(x) = (2k / x) * I_k(x) + I_{k+1}(x)
  // Must start well above max(n, x) so K_k contamination is below machine epsilon!
  let tox = 2.0 / ax
  let base = if an.to_double() > ax { an.to_double() } else { ax }
  let m_start = 2 * (((base + (40.0 * base).sqrt()).to_int() + 18) / 2 + 2)
  let mut bip = 0.0
  let mut bi = 1.0
  let mut ans = 0.0
  for j = m_start; j >= 1; j = j - 1 {
    let bim = bip + j.to_double() * tox * bi
    bip = bi
    bi = bim
    if bi.abs() > 1.0e100 {
      ans *= 1.0e-100
      bi *= 1.0e-100
      bip *= 1.0e-100
    }
    if j == an {
      ans = bip
    }
  }
  let res = ans * bessel_i0(ax) / bi
  if x < 0.0 && an % 2 == 1 { -res } else { res }
}

///|
/// Modified Bessel function of the second kind of integer order `n`: `K_n(x)` for `x > 0`
/// (full double precision via unconditionally stable upward recurrence; `K_{-n}(x) = K_n(x)`).
pub fn bessel_kn(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_kn: requires x > 0")
  }
  let an = if n < 0 { -n } else { n }
  if an == 0 {
    return bessel_k0(x)
  }
  if an == 1 {
    return bessel_k1(x)
  }
  let tox = 2.0 / x
  let mut bkm = bessel_k0(x)
  let mut bk = bessel_k1(x)
  for j = 1; j < an; j = j + 1 {
    let bkp = bkm + j.to_double() * tox * bk
    bkm = bk
    bk = bkp
  }
  bk
}

///|
/// Natural logarithm of `n!`: `ln(Gamma(n + 1))`.
pub fn ln_factorial(n : Int) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.OutOfRange("ln_factorial: requires n >= 0")
  }
  lgamma((n + 1).to_double())
}

///|
/// Exact-for-small-n floating-point factorial `n!`.
pub fn factorial(n : Int) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.OutOfRange("factorial: requires n >= 0")
  }
  if n <= 20 {
    let mut acc = 1.0
    for k = 2; k <= n; k = k + 1 {
      acc *= k.to_double()
    }
    return acc
  }
  @math.exp(ln_factorial(n))
}

///|
/// Binomial coefficient `C(n, k) = n! / (k! (n - k)!)`.
pub fn binomial(n : Int, k : Int) -> Double raise @numeric.NumericError {
  if n < 0 || k < 0 || k > n {
    raise @numeric.OutOfRange("binomial: requires 0 <= k <= n")
  }
  if k == 0 || k == n {
    return 1.0
  }
  let m = if k < n - k { k } else { n - k }
  if n <= 30 {
    let mut res = 1.0
    for i = 1; i <= m; i = i + 1 {
      res = res * (n - m + i).to_double() / i.to_double()
    }
    return @math.round(res)
  }
  @math.round(@math.exp(ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)))
}

///|
/// Legendre polynomial `P_n(x)` via three-term recurrence.
pub fn legendre_p(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidInput("legendre_p: degree n must be >= 0")
  }
  if n == 0 {
    return 1.0
  }
  if n == 1 {
    return x
  }
  let mut p_prev = 1.0
  let mut p_curr = x
  for k = 2; k <= n; k = k + 1 {
    let fk = k.to_double()
    let p_next = ((2.0 * fk - 1.0) * x * p_curr - (fk - 1.0) * p_prev) / fk
    p_prev = p_curr
    p_curr = p_next
  }
  p_curr
}

///|
/// Evaluates all Legendre polynomials `[P_0(x), P_1(x), ..., P_{n_max}(x)]`.
pub fn legendre_p_all(
  n_max : Int,
  x : Double,
) -> Array[Double] raise @numeric.NumericError {
  if n_max < 0 {
    raise @numeric.InvalidInput("legendre_p_all: n_max must be >= 0")
  }
  let out = Array::make(n_max + 1, 0.0)
  out[0] = 1.0
  if n_max >= 1 {
    out[1] = x
  }
  for k = 2; k <= n_max; k = k + 1 {
    let fk = k.to_double()
    out[k] = ((2.0 * fk - 1.0) * x * out[k - 1] - (fk - 1.0) * out[k - 2]) / fk
  }
  out
}

///|
/// Chebyshev polynomial of the first kind `T_n(x)`.
pub fn chebyshev_t(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidInput("chebyshev_t: degree n must be >= 0")
  }
  if n == 0 {
    return 1.0
  }
  if n == 1 {
    return x
  }
  let mut t_prev = 1.0
  let mut t_curr = x
  for _k = 2; _k <= n; _k = _k + 1 {
    let t_next = 2.0 * x * t_curr - t_prev
    t_prev = t_curr
    t_curr = t_next
  }
  t_curr
}

///|
/// Physicist's Hermite polynomial `H_n(x)`.
pub fn hermite_h(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidInput("hermite_h: degree n must be >= 0")
  }
  if n == 0 {
    return 1.0
  }
  if n == 1 {
    return 2.0 * x
  }
  let mut h_prev = 1.0
  let mut h_curr = 2.0 * x
  for k = 2; k <= n; k = k + 1 {
    let h_next = 2.0 * x * h_curr - 2.0 * (k - 1).to_double() * h_prev
    h_prev = h_curr
    h_curr = h_next
  }
  h_curr
}
