///|
/// Physics and materials-science special functions:
/// - Spherical Bessel functions `spherical_jn`, `spherical_yn`
/// - Associated Legendre & Spherical Harmonics `assoc_legendre_p`, `spherical_harmonic` (Condon-Shortley)
/// - Debye functions `debye(n, x)` for lattice heat capacity / thermal properties
/// - Complete Fermi-Dirac integrals `fermi_dirac(j, eta)` for semiconductor carrier statistics
/// - Lambert W function `lambert_w0(x)` and `lambert_wm1(x)` (diode I-V / kinetics)

///|
/// Spherical Bessel function of the first kind `j_n(x)` for `n >= 0`.
/// Uses Miller's downward recurrence when `|x| < n + 1` for full stability.
pub fn spherical_jn(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidInput("spherical_jn: order n must be >= 0")
  }
  if x.is_nan() {
    return x
  }
  let ax = x.abs()
  if ax == 0.0 {
    return if n == 0 { 1.0 } else { 0.0 }
  }
  if n == 0 {
    return if ax < 1.0e-4 {
      let x2 = x * x
      1.0 - x2 / 6.0 + x2 * x2 / 120.0
    } else {
      @math.sin(x) / x
    }
  }
  if n == 1 {
    return if ax < 1.0e-3 {
      let x2 = x * x
      x * (1.0 / 3.0 - x2 / 30.0 + x2 * x2 / 840.0)
    } else {
      (@math.sin(x) / x - @math.cos(x)) / x
    }
  }
  let res = if ax >= (n + 1).to_double() {
    let mut jm = @math.sin(ax) / ax
    let mut j = (jm - @math.cos(ax)) / ax
    for k = 1; k < n; k = k + 1 {
      let jp = (2.0 * k.to_double() + 1.0) / ax * j - jm
      jm = j
      j = jp
    }
    j
  } else {
    // Miller's downward recurrence normalized by whichever of j_0(ax), j_1(ax) has larger magnitude
    // (avoids 0/0 cancellation when ax is near k * pi where j_0(ax) == 0!)
    let m = n + 30 + (2.0 * ax).to_int()
    let mut jp = 0.0
    let mut j = 1.0e-100
    let mut target = 0.0
    let mut j1_rec = 0.0
    for k = m; k >= 1; k = k - 1 {
      if k == n {
        target = j
      }
      if k == 1 {
        j1_rec = j
      }
      let jm = (2.0 * k.to_double() + 1.0) / ax * j - jp
      jp = j
      j = jm
      if j.abs() > 1.0e100 {
        j *= 1.0e-100
        jp *= 1.0e-100
        target *= 1.0e-100
        j1_rec *= 1.0e-100
      }
    }
    let j0_exact = if ax < 1.0e-4 {
      let x2 = ax * ax
      1.0 - x2 / 6.0 + x2 * x2 / 120.0
    } else {
      @math.sin(ax) / ax
    }
    let j1_exact = if ax < 1.0e-3 {
      let x2 = ax * ax
      ax * (1.0 / 3.0 - x2 / 30.0 + x2 * x2 / 840.0)
    } else {
      (@math.sin(ax) / ax - @math.cos(ax)) / ax
    }
    if j0_exact.abs() >= j1_exact.abs() {
      target * (j0_exact / j)
    } else {
      target * (j1_exact / j1_rec)
    }
  }
  if x < 0.0 && n % 2 == 1 { -res } else { res }
}

///|
/// Spherical Bessel function of the second kind `y_n(x)` for `n >= 0` and `x > 0`.
pub fn spherical_yn(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidInput("spherical_yn: order n must be >= 0")
  }
  if x <= 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("spherical_yn: requires x > 0")
  }
  let y0 = -@math.cos(x) / x
  if n == 0 {
    return y0
  }
  let y1 = (-@math.cos(x) / x - @math.sin(x)) / x
  if n == 1 {
    return y1
  }
  let mut ym = y0
  let mut y = y1
  for k = 1; k < n; k = k + 1 {
    let yp = (2.0 * k.to_double() + 1.0) / x * y - ym
    ym = y
    y = yp
  }
  y
}

///|
/// Associated Legendre function `P_l^m(x)` including the Condon-Shortley phase `(-1)^m`,
/// for `l >= 0`, `0 <= m <= l`, and `x in [-1, 1]`.
pub fn assoc_legendre_p(
  l : Int,
  m : Int,
  x : Double,
) -> Double raise @numeric.NumericError {
  if l < 0 || m < 0 || m > l {
    raise @numeric.InvalidInput("assoc_legendre_p: requires 0 <= m <= l")
  }
  if x < -1.0 || x > 1.0 || x.is_nan() {
    raise @numeric.OutOfRange("assoc_legendre_p: x must be in [-1, 1]")
  }
  let mut pmm = 1.0
  if m > 0 {
    let somx2 = (1.0 - x * x).sqrt()
    let mut fact = 1.0
    for _i = 1; _i <= m; _i = _i + 1 {
      pmm = -pmm * fact * somx2
      fact += 2.0
    }
  }
  if l == m {
    return pmm
  }
  let mut pmmp1 = x * (2 * m + 1).to_double() * pmm
  if l == m + 1 {
    return pmmp1
  }
  let mut pll = 0.0
  for ll = m + 2; ll <= l; ll = ll + 1 {
    pll = ((2 * ll - 1).to_double() * x * pmmp1 - (ll + m - 1).to_double() * pmm) /
      (ll - m).to_double()
    pmm = pmmp1
    pmmp1 = pll
  }
  pll
}

///|
/// Complex spherical harmonic `Y_l^m(theta, phi)` with Condon-Shortley phase,
/// where `theta` is the polar (colatitude) angle in `[0, pi]` and `phi` is the azimuthal angle.
/// Uses direct fully-orthonormalized recurrence for `Pbar_l^m(cos theta)` so high degrees
/// (`l, |m| > 150`) never overflow. Matches `scipy.special.sph_harm_y(l, m, theta, phi)`.
pub fn spherical_harmonic(
  l : Int,
  m : Int,
  theta : Double,
  phi : Double,
) -> @complex.Complex raise @numeric.NumericError {
  if l < 0 || m.abs() > l {
    raise @numeric.InvalidInput("spherical_harmonic: requires |m| <= l and l >= 0")
  }
  let am = m.abs()
  let x = @math.cos(theta)
  let s = @math.sin(theta).abs()
  // Orthonormalized recurrence: Pbar_0^0 = 1 / sqrt(4*pi)
  let mut pmm = 1.0 / (4.0 * @numeric.PI).sqrt()
  for k = 1; k <= am; k = k + 1 {
    let fk = k.to_double()
    pmm = -pmm * ((2.0 * fk + 1.0) / (2.0 * fk)).sqrt() * s
  }
  let mag = if l == am {
    pmm
  } else {
    let mut pmmp1 = x * (2 * am + 3).to_double().sqrt() * pmm
    if l == am + 1 {
      pmmp1
    } else {
      let fam = am.to_double()
      let mut pll = 0.0
      for ll = am + 2; ll <= l; ll = ll + 1 {
        let fll = ll.to_double()
        let denom = (fll - fam) * (fll + fam)
        let a = ((2.0 * fll - 1.0) * (2.0 * fll + 1.0) / denom).sqrt()
        let b = ((2.0 * fll + 1.0) * (fll - fam - 1.0) * (fll + fam - 1.0) /
          ((2.0 * fll - 3.0) * denom)).sqrt()
        pll = a * x * pmmp1 - b * pmm
        pmm = pmmp1
        pmmp1 = pll
      }
      pll
    }
  }
  let angle = m.to_double() * phi
  let raw = @complex.Complex::new(mag * @math.cos(angle), mag * @math.sin(angle))
  if m < 0 && am % 2 == 1 {
    -raw
  } else {
    raw
  }
}

///|
/// Debye function `D_n(x) = (n / x^n) * int_0^x t^n / (e^t - 1) dt` for `n >= 1`, `x >= 0`.
/// Used in solid-state lattice heat capacity (`n = 3`), Debye-Waller factors (`n = 1`), and thermal expansion.
pub fn debye(n : Int, x : Double) -> Double raise @numeric.NumericError {
  if n < 1 {
    raise @numeric.InvalidInput("debye: order n must be >= 1")
  }
  if x < 0.0 || x.is_nan() {
    raise @numeric.OutOfRange("debye: requires x >= 0")
  }
  if x == 0.0 {
    return 1.0
  }
  let fn_d = n.to_double()
  // 16-point Gauss-Legendre on [0, 1] scaled by x (exact to ~1e-15 on smooth integrand)
  // For large x > 40, integrate [0, 40] + [40, x] (tail decays as e^{-t})
  let gl_nodes : FixedArray[Double] = [
    -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
    -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
    0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
    0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
  ]
  let gl_weights : FixedArray[Double] = [
    0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
    0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
    0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
    0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
  ]
  let integrand = fn(t : Double) -> Double {
    if t == 0.0 {
      if n == 1 { 1.0 } else { 0.0 }
    } else if t > 700.0 {
      0.0
    } else {
      let etm1 = @math.expm1(t)
      @math.pow(t, fn_d) / etm1
    }
  }
  let quad_seg = fn(a : Double, b : Double) -> Double {
    let mid = 0.5 * (a + b)
    let half = 0.5 * (b - a)
    let mut s = 0.0
    for i = 0; i < 16; i = i + 1 {
      s += gl_weights[i] * integrand(mid + half * gl_nodes[i])
    }
    s * half
  }
  let cap = 45.0 + 4.0 * fn_d
  let upper = if x > cap { cap } else { x }
  let n_sub = if upper <= 4.0 { 1 } else if upper <= 16.0 { 2 } else if upper <= 50.0 { 4 } else { 8 }
  let h = upper / n_sub.to_double()
  let mut integral = 0.0
  for s = 0; s < n_sub; s = s + 1 {
    integral += quad_seg(s.to_double() * h, (s + 1).to_double() * h)
  }
  fn_d * integral / @math.pow(x, fn_d)
}

///|
/// Complete Fermi-Dirac integral of order `j > -1`:
/// `F_j(eta) = (1 / Gamma(j + 1)) * int_0^inf t^j / (exp(t - eta) + 1) dt`.
/// Matches the standard normalized semiconductor physics convention (`F_j(eta) -> exp(eta)` as `eta -> -inf`).
pub fn fermi_dirac(j : Double, eta : Double) -> Double raise @numeric.NumericError {
  if j <= -1.0 || j.is_nan() || eta.is_nan() {
    raise @numeric.InvalidInput("fermi_dirac: requires j > -1 and finite inputs")
  }
  // Boltzmann non-degenerate limit: F_j(eta) = e^eta * (1 - 2^{-(j+1)} e^eta + ...)
  // Exact to IEEE-754 double precision for eta < -36 and avoids underflow down to -745!
  if eta < -36.0 {
    return @math.exp(eta)
  }
  let norm = 1.0 / gamma(j + 1.0)
  if eta <= 1.0 {
    // Double-exponential substitution t = exp(u - exp(-u)) maps (-inf, +inf) -> (0, +inf)
    let h = 0.04
    let mut sum = 0.0
    for k = -130; k <= 150; k = k + 1 {
      let u = k.to_double() * h
      let emu = @math.exp(-u)
      let arg = u - emu
      if arg > 500.0 || arg < -500.0 {
        continue
      }
      let t = @math.exp(arg)
      let dt_du = t * (1.0 + emu)
      let diff = t - eta
      if diff > 500.0 {
        continue
      }
      let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
      let val = @math.pow(t, j) * denom_inv * dt_du
      if @numeric.is_finite(val) {
        sum += val
      }
    }
    return norm * sum * h
  }
  // Degenerate regime (eta > 1): split at Fermi edge t = eta
  // Part 1: [0, eta] via cancellation-free tanh-sinh quadrature
  let h1 = 0.04
  let mut s1 = 0.0
  for k = -120; k <= 120; k = k + 1 {
    let z = k.to_double() * h1
    let sh = @math.sinh(z)
    let ch = @math.cosh(z)
    let q = 0.5 * @numeric.PI * sh
    if q.abs() > 40.0 {
      continue
    }
    let (u, om_u) = if q >= 0.0 {
      let em2q = @math.exp(-2.0 * q)
      let inv = 1.0 / (1.0 + em2q)
      (inv, em2q * inv)
    } else {
      let e2q = @math.exp(2.0 * q)
      let inv = 1.0 / (1.0 + e2q)
      (e2q * inv, inv)
    }
    if u <= 0.0 || om_u <= 0.0 {
      continue
    }
    let du = @numeric.PI * ch * u * om_u
    let t = eta * u
    let d = -eta * om_u
    let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
    let val = @math.pow(t, j) * denom_inv * (eta * du)
    if @numeric.is_finite(val) {
      s1 += val
    }
  }
  // Part 2: [eta, +inf) via t = eta + r, r = exp(u - exp(-u))
  let h2 = 0.04
  let mut s2 = 0.0
  for k = -110; k <= 110; k = k + 1 {
    let u = k.to_double() * h2
    let emu = @math.exp(-u)
    let arg = u - emu
    if arg > 500.0 || arg < -500.0 {
      continue
    }
    let r = @math.exp(arg)
    if r > 500.0 {
      continue
    }
    let dr = r * (1.0 + emu)
    let t = eta + r
    let denom_inv = 1.0 / (@math.exp(r) + 1.0)
    let val = @math.pow(t, j) * denom_inv * dr
    if @numeric.is_finite(val) {
      s2 += val
    }
  }
  norm * (s1 * h1 + s2 * h2)
}

///|
/// Principal branch of the Lambert W function `W_0(x)` satisfying `W_0(x) * exp(W_0(x)) = x`,
/// defined for `x >= -1/e` (Halley's method to machine precision).
pub fn lambert_w0(x : Double) -> Double raise @numeric.NumericError {
  let neg_inv_e = -1.0 / @numeric.E
  if x.is_nan() || x < neg_inv_e - 1.0e-15 {
    raise @numeric.OutOfRange("lambert_w0: requires x >= -1/e")
  }
  if x == 0.0 {
    return 0.0
  }
  if (x - neg_inv_e).abs() <= 1.0e-15 {
    return -1.0
  }
  let mut w = if x < -0.25 {
    let p = (2.0 * (@numeric.E * x + 1.0)).sqrt()
    -1.0 + p * (1.0 - p / 3.0 + 11.0 * p * p / 72.0)
  } else if x < 2.5 {
    // Smooth, strictly finite initializer across [-0.25, 2.5] including x = 1.0
    @math.ln(1.0 + x)
  } else {
    let l1 = @math.ln(x)
    let l2 = @math.ln(l1)
    l1 - l2 + l2 / l1
  }
  for _iter = 0; _iter < 50; _iter = _iter + 1 {
    let ew = @math.exp(w)
    let f = w * ew - x
    let wp1 = w + 1.0
    let denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1)
    let dw = f / denom
    w -= dw
    if dw.abs() <= 1.0e-15 * (1.0 + w.abs()) {
      break
    }
  }
  w
}

///|
/// Lower real branch of the Lambert W function `W_{-1}(x)` satisfying `W_{-1}(x) * exp(W_{-1}(x)) = x`,
/// defined for `-1/e <= x < 0` (Halley's method to machine precision).
pub fn lambert_wm1(x : Double) -> Double raise @numeric.NumericError {
  let neg_inv_e = -1.0 / @numeric.E
  if x.is_nan() || x < neg_inv_e - 1.0e-15 || x >= 0.0 {
    raise @numeric.OutOfRange("lambert_wm1: requires -1/e <= x < 0")
  }
  if (x - neg_inv_e).abs() <= 1.0e-15 {
    return -1.0
  }
  let mut w = if x > -0.25 {
    let l1 = @math.ln(-x)
    let l2 = @math.ln(-l1)
    l1 - l2 + l2 / l1
  } else {
    let p = -(2.0 * (@numeric.E * x + 1.0)).sqrt()
    -1.0 + p * (1.0 - p / 3.0 + 11.0 * p * p / 72.0)
  }
  for _iter = 0; _iter < 50; _iter = _iter + 1 {
    let ew = @math.exp(w)
    let f = w * ew - x
    let wp1 = w + 1.0
    let denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1)
    let dw = f / denom
    w -= dw
    if dw.abs() <= 1.0e-15 * (1.0 + w.abs()) {
      break
    }
  }
  w
}
