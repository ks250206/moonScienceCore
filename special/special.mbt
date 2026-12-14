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
    let xnum = (((3.16112374387056560e00 * ysq + 1.13864154151050156e02) * ysq +
        3.77485237685302021e02) *
      ysq +
      3.20937758913846947e03) *
      ysq +
      1.85777706184603153e-01
    let xden = (((2.36012909523441209e01 * ysq + 2.44024637934444173e02) * ysq +
        1.28261652607737228e03) *
      ysq +
      2.84423683343917062e03) *
      ysq +
      1.0
    // Cody's form uses numerator * x / denominator with swapped constant term:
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
    ignore(xnum)
    ignore(xden)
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
/// Allocation-free unboxed upper-half-plane Faddeeva evaluation returning `(Re[w(z)], Im[w(z)])`.
fn wofz_uhp_raw(zr : Double, zi : Double) -> (Double, Double) {
  if zr == 0.0 {
    return (erfcx(zi), 0.0)
  }
  let r2 = zr * zr + zi * zi
  if r2 > 225.0 {
    // Unboxed Laplace continued fraction: w(z) = (i / sqrt(pi)) / (z - 0.5 / (z - 1.0 / ...))
    let mut cfr = zr
    let mut cfi = zi
    for k = 16; k >= 1; k = k - 1 {
      let ak = 0.5 * k.to_double()
      let inv_d = ak / (cfr * cfr + cfi * cfi)
      cfr = zr - cfr * inv_d
      cfi = zi + cfi * inv_d
    }
    let scale = (1.0 / @numeric.SQRT_PI) / (cfr * cfr + cfi * cfi)
    return (cfi * scale, cfr * scale)
  }
  // Weideman's N=36 rational approximation with zero heap allocations:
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
  // Unboxed Horner evaluation of p(Z) = sum_{j=0}^{n-1} coeffs[j] * Z^j
  let mut pr = coeffs.unsafe_get(n - 1)
  let mut pi = 0.0
  for j = n - 2; j >= 0; j = j - 1 {
    let nr = pr * bz_r - pi * bz_i + coeffs.unsafe_get(j)
    pi = pr * bz_i + pi * bz_r
    pr = nr
  }
  let lm2_r = lm_r * lm_r - lm_i * lm_i
  let lm2_i = 2.0 * lm_r * lm_i
  let inv_lm4 = 2.0 * inv_lm2 * inv_lm2
  let t1_r = (pr * lm2_r + pi * lm2_i) * inv_lm4
  let t1_i = (pi * lm2_r - pr * lm2_i) * inv_lm4
  let c2 = (1.0 / @numeric.SQRT_PI) * inv_lm2
  let t2_r = lm_r * c2
  let t2_i = -lm_i * c2
  (t1_r + t2_r, t1_i + t2_i)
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
    return @math.exp(-0.5 * u * u) * inv_s / (@numeric.SQRT_2 * @numeric.SQRT_PI)
  }
  let inv_denom = 1.0 / (sigma * @numeric.SQRT_2)
  let (wr, _) = wofz_uhp_raw(x * inv_denom, gamma * inv_denom)
  wr * inv_denom / @numeric.SQRT_PI
}

///|
/// High-throughput batch evaluation of `voigt_profile(xs[i], sigma, gamma)` hoisting
/// validation and scale factors outside the loop (zero per-point error overhead).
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
    let norm = 1.0 / (sigma * @numeric.SQRT_2 * @numeric.SQRT_PI)
    let inv_2s2 = -0.5 / (sigma * sigma)
    for i = 0; i < n; i = i + 1 {
      let x = xs.unsafe_get(i)
      out.unsafe_set(i, norm * @math.exp(x * x * inv_2s2))
    }
    return out
  }
  let inv_denom = 1.0 / (sigma * @numeric.SQRT_2)
  let zi = gamma * inv_denom
  let scale = inv_denom / @numeric.SQRT_PI
  for i = 0; i < n; i = i + 1 {
    let (wr, _) = wofz_uhp_raw(xs.unsafe_get(i) * inv_denom, zi)
    out.unsafe_set(i, wr * scale)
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
/// Bessel function of the first kind of order 0: `J_0(x)`.
pub fn bessel_j0(x : Double) -> Double {
  let ax = x.abs()
  if ax < 8.0 {
    // Power series J_0(x) = sum_{k=0}^\infty (-x^2/4)^k / (k!)^2
    let z = -0.25 * x * x
    let mut term = 1.0
    let mut sum = 1.0
    for k = 1; k <= 50; k = k + 1 {
      let fk = k.to_double()
      term *= z / (fk * fk)
      sum += term
      if term.abs() <= sum.abs() * 1.0e-16 {
        break
      }
    }
    sum
  } else {
    let z = 8.0 / ax
    let y = z * z
    let xx = ax - 0.785398164
    let ans1 = 1.0 +
      y * (
        -0.1098628627e-2 +
        y * (
          0.2734510407e-4 +
          y * (-0.2073370639e-5 + y * 0.2093887211e-6)
        )
      )
    let ans2 = -0.1562499995e-1 +
      y * (
        0.1430488765e-3 +
        y * (
          -0.6911147651e-5 +
          y * (0.7621095161e-6 - y * 0.934945152e-7)
        )
      )
    (0.636619772 / ax).sqrt() *
    (@math.cos(xx) * ans1 - z * @math.sin(xx) * ans2)
  }
}

///|
/// Bessel function of the first kind of order 1: `J_1(x)`.
pub fn bessel_j1(x : Double) -> Double {
  let ax = x.abs()
  let res = if ax < 8.0 {
    // Power series J_1(x) = (x/2) * sum_{k=0}^\infty (-x^2/4)^k / (k! (k+1)!)
    let z = -0.25 * x * x
    let mut term = 0.5 * x
    let mut sum = term
    for k = 1; k <= 50; k = k + 1 {
      let fk = k.to_double()
      term *= z / (fk * (fk + 1.0))
      sum += term
      if term.abs() <= sum.abs() * 1.0e-16 {
        break
      }
    }
    sum
  } else {
    let z = 8.0 / ax
    let y = z * z
    let xx = ax - 2.356194491
    let ans1 = 1.0 +
      y * (
        0.183105e-2 +
        y * (
          -0.3516396496e-4 +
          y * (0.2457520174e-5 + y * -0.240337019e-6)
        )
      )
    let ans2 = 0.04687499995 +
      y * (
        -0.2002690873e-3 +
        y * (
          0.8449199096e-5 +
          y * (-0.88228987e-6 + y * 0.105787412e-6)
        )
      )
    let mag = (0.636619772 / ax).sqrt() *
      (@math.cos(xx) * ans1 - z * @math.sin(xx) * ans2)
    if x < 0.0 { -mag } else { mag }
  }
  res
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
    // Upward recurrence is stable for |x| > n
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
    // Miller's downward recurrence for |x| <= n using J_0 + 2*(J_2 + J_4 + ...) = 1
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
let euler_gamma_val : Double = 0.57721566490153286060651209

///|
/// Exact Watson-Hankel contour quadrature for `Y_nu(x) = Im[H_nu^{(1)}(x)]` (`nu` in `{0, 1}`, `x >= 2.5`).
/// Non-oscillatory Gaussian integrand converges to full IEEE-754 double precision (~1e-15) in ~30 evaluations.
fn bessel_y_watson(nu : Int, x : Double) -> Double {
  let h = 0.2
  let mut acc_re = if nu == 0 { 0.5 } else { 0.0 }
  let mut acc_im = 0.0
  let inv_2x = 0.5 / x
  for k = 1; k <= 40; k = k + 1 {
    let s = k.to_double() * h
    let s2 = s * s
    let w = @math.exp(-s2)
    if w < 1.0e-18 {
      break
    }
    // z = 1 + i * s^2 / (2x); compute sqrt(z) = a + i*b with a > 0, b > 0
    let y = s2 * inv_2x
    let r = (1.0 + y * y).sqrt()
    let a = (0.5 * (r + 1.0)).sqrt()
    let b = 0.5 * y / a
    if nu == 0 {
      // 1 / sqrt(z) = (a - i*b) / r
      let inv_r = w / r
      acc_re += a * inv_r
      acc_im -= b * inv_r
    } else {
      let scale = w * 2.0 * s2
      acc_re += scale * a
      acc_im += scale * b
    }
  }
  let pref = (2.0 / (@numeric.PI * x)).sqrt() * (2.0 / @numeric.SQRT_PI) * h
  let chi = x - (0.5 * nu.to_double() + 0.25) * @numeric.PI
  let s_chi = @math.sin(chi)
  let c_chi = @math.cos(chi)
  pref * (s_chi * acc_re + c_chi * acc_im)
}

///|
/// Bessel function of the second kind of order 0: `Y_0(x)` for `x > 0` (full double precision).
pub fn bessel_y0(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_y0: requires x > 0")
  }
  if x >= 2.5 {
    return bessel_y_watson(0, x)
  }
  let half_x = 0.5 * x
  let z = -half_x * half_x
  let mut term = 1.0
  let mut h_k = 0.0
  let mut sum = 0.0
  for k = 1; k <= 40; k = k + 1 {
    let fk = k.to_double()
    term *= z / (fk * fk)
    h_k += 1.0 / fk
    let contrib = term * h_k
    sum += contrib
    if contrib.abs() <= 1.0e-17 * (1.0 + sum.abs()) && k > 4 {
      break
    }
  }
  (2.0 / @numeric.PI) * ((@math.ln(half_x) + euler_gamma_val) * bessel_j0(x) - sum)
}

///|
/// Bessel function of the second kind of order 1: `Y_1(x)` for `x > 0` (full double precision).
pub fn bessel_y1(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_y1: requires x > 0")
  }
  if x >= 2.5 {
    return bessel_y_watson(1, x)
  }
  let half_x = 0.5 * x
  let z = -half_x * half_x
  let mut term = 1.0
  let mut h_k = 0.0
  let mut sum = 1.0 // k = 0: H_0 + H_1 = 1
  for k = 1; k <= 40; k = k + 1 {
    let fk = k.to_double()
    term *= z / (fk * (fk + 1.0))
    h_k += 1.0 / fk
    let contrib = term * (2.0 * h_k + 1.0 / (fk + 1.0))
    sum += contrib
    if contrib.abs() <= 1.0e-17 * (1.0 + sum.abs()) && k > 4 {
      break
    }
  }
  (2.0 / @numeric.PI) *
  ((@math.ln(half_x) + euler_gamma_val) * bessel_j1(x) - 1.0 / x - 0.5 * half_x * sum)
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
  if ax <= 18.0 {
    let z = 0.25 * ax * ax
    let mut sum = 1.0
    let mut term = 1.0
    for k = 1; k <= 80; k = k + 1 {
      let fk = k.to_double()
      term *= z / (fk * fk)
      sum += term
      if term <= 1.0e-17 * sum {
        break
      }
    }
    sum
  } else {
    let eight_x = 8.0 * ax
    let mut sum = 1.0
    let mut term = 1.0
    let mut prev_abs = 1.0e300
    for k = 1; k <= 28; k = k + 1 {
      let odd = (2 * k - 1).to_double()
      term *= odd * odd / (k.to_double() * eight_x)
      if term > prev_abs {
        break
      }
      prev_abs = term
      sum += term
      if term <= 1.0e-17 * sum {
        break
      }
    }
    let half_e = @math.exp(0.5 * ax)
    (half_e / (@numeric.TAU * ax).sqrt()) * (half_e * sum)
  }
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
  let ans = if ax <= 18.0 {
    let z = 0.25 * ax * ax
    let mut sum = 1.0
    let mut term = 1.0
    for k = 1; k <= 80; k = k + 1 {
      let fk = k.to_double()
      term *= z / (fk * (fk + 1.0))
      sum += term
      if term <= 1.0e-17 * sum {
        break
      }
    }
    0.5 * ax * sum
  } else {
    let eight_x = 8.0 * ax
    let mut sum = 1.0
    let mut term = 1.0
    let mut prev_abs = 1.0e300
    for k = 1; k <= 28; k = k + 1 {
      let odd = (2 * k - 1).to_double()
      term *= -(4.0 - odd * odd) / (k.to_double() * eight_x)
      let ta = term.abs()
      if ta > prev_abs {
        break
      }
      prev_abs = ta
      sum += term
      if ta <= 1.0e-17 * sum.abs() {
        break
      }
    }
    let half_e = @math.exp(0.5 * ax)
    (half_e / (@numeric.TAU * ax).sqrt()) * (half_e * sum)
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
/// Double-exponential trapezoidal quadrature for `K_nu(x) = int_0^inf exp(-x cosh t) cosh(nu t) dt`
/// (`x >= 1.0`). Adapts step `h = min(0.08, 0.25 / sqrt(x))` to resolve the `O(1/sqrt(x))` peak
/// for arbitrarily large `x`, achieving ~1e-15 accuracy across the full double-precision range.
fn bessel_k_quad(nu : Int, x : Double) -> Double {
  let h_raw = 0.25 / x.sqrt()
  let h = if h_raw < 0.08 { h_raw } else { 0.08 }
  let mut sum = 0.5 // t = 0: exp(0) * cosh(0) = 1, half-weight at endpoint
  let mut t = h
  for _k = 1; _k <= 600; _k = _k + 1 {
    let ct = @math.cosh(t)
    let arg = x * (ct - 1.0)
    let factor = if nu == 0 { 1.0 } else { ct }
    if arg > 700.0 {
      break
    }
    let val = @math.exp(-arg) * factor
    sum += val
    if val <= 1.0e-17 * sum {
      break
    }
    t += h
  }
  @math.exp(-x) * sum * h
}

///|
/// Modified Bessel function of the second kind of order 0: `K_0(x)` for `x > 0` (full double precision).
pub fn bessel_k0(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_k0: requires x > 0")
  }
  if x <= 1.5 {
    let half_x = 0.5 * x
    let z = half_x * half_x
    let mut term = 1.0
    let mut h_k = 0.0
    let mut sum = 0.0
    for k = 1; k <= 40; k = k + 1 {
      let fk = k.to_double()
      term *= z / (fk * fk)
      h_k += 1.0 / fk
      let contrib = term * h_k
      sum += contrib
      if contrib <= 1.0e-17 * (1.0 + sum) {
        break
      }
    }
    -(@math.ln(half_x) + euler_gamma_val) * bessel_i0(x) + sum
  } else {
    bessel_k_quad(0, x)
  }
}

///|
/// Modified Bessel function of the second kind of order 1: `K_1(x)` for `x > 0` (full double precision).
pub fn bessel_k1(x : Double) -> Double raise @numeric.NumericError {
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("bessel_k1: requires x > 0")
  }
  if x <= 1.5 {
    let half_x = 0.5 * x
    let z = half_x * half_x
    let mut term = 1.0
    let mut h_k = 0.0
    let mut sum = 1.0 - 2.0 * euler_gamma_val
    for k = 1; k <= 40; k = k + 1 {
      let fk = k.to_double()
      term *= z / (fk * (fk + 1.0))
      h_k += 1.0 / fk
      let contrib = term * (2.0 * h_k + 1.0 / (fk + 1.0) - 2.0 * euler_gamma_val)
      sum += contrib
      if contrib.abs() <= 1.0e-17 * (1.0 + sum.abs()) {
        break
      }
    }
    1.0 / x + @math.ln(half_x) * bessel_i1(x) - 0.5 * half_x * sum
  } else {
    bessel_k_quad(1, x)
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
