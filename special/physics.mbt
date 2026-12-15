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
  let mag = if l <= 40 {
    // Fast unnormalized unphased P_l^|m|(x) recurrence (zero sqrt in inner loop)
    let mut pmm = 1.0
    if am > 0 {
      let mut odd = 1.0
      for _k = 1; _k <= am; _k = _k + 1 {
        pmm *= odd * s
        odd += 2.0
      }
    }
    let p_val = if l == am {
      pmm
    } else {
      let mut pmmp1 = x * (2 * am + 1).to_double() * pmm
      if l == am + 1 {
        pmmp1
      } else {
        let mut pll = 0.0
        for ll = am + 2; ll <= l; ll = ll + 1 {
          pll = ((2 * ll - 1).to_double() * x * pmmp1 -
            (ll + am - 1).to_double() * pmm) /
            (ll - am).to_double()
          pmm = pmmp1
          pmmp1 = pll
        }
        pll
      }
    }
    let norm = ((2 * l + 1).to_double() *
      fact_table.unsafe_get(l - am) /
      (4.0 * @numeric.PI * fact_table.unsafe_get(l + am))).sqrt()
    let val = norm * p_val
    // Condon-Shortley phase (-1)^m for m > 0; cancelled for m < 0
    if m > 0 && (am & 1) == 1 { -val } else { val }
  } else {
    let mut pmm = 1.0 / (4.0 * @numeric.PI).sqrt()
    for k = 1; k <= am; k = k + 1 {
      let fk = k.to_double()
      pmm = -pmm * ((2.0 * fk + 1.0) / (2.0 * fk)).sqrt() * s
    }
    let raw_mag = if l == am {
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
    if m < 0 && am % 2 == 1 { -raw_mag } else { raw_mag }
  }
  let angle = m.to_double() * phi
  @complex.Complex::new(mag * @math.cos(angle), mag * @math.sin(angle))
}

///|
/// Module-level hoisted 16-point Gauss-Legendre nodes and weights on `[-1, 1]` for `debye`.
let debye_gl_nodes : FixedArray[Double] = [
  -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
  -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
  0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
  0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
]

///|
let debye_gl_weights : FixedArray[Double] = [
  0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
  0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
  0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
  0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
]

///|
/// Bernoulli series coefficients `B_{2k} / (2k)!` for `k = 1..12` (converges to 1e-16 on `x <= 2.0`).
let debye_bern_c : FixedArray[Double] = [
  8.33333333333333287e-02, -1.38888888888888894e-03, 3.30687830687830710e-05, -8.26719576719576754e-07,
  2.08767569878681002e-08, -5.28419013868749322e-10, 1.33825365306846789e-11, -3.38968029632258272e-13,
  8.58606205627784517e-15, -2.17486869855806192e-16, 5.50900282836022953e-18, -1.39544646858125223e-19,
]

///|
/// Exact asymptotic numerator `n * n! * zeta(n + 1)` for `n = 1..10` (index `n - 1`).
let debye_asymp_num : FixedArray[Double] = [
  1.64493406684822641e+00, 4.80822761263837695e+00, 1.94818182068004866e+01, 9.95450644937635190e+01,
  6.10405837190669558e+02, 4.35606887828990693e+03, 3.54238491266634737e+04, 3.23207827189981064e+05,
  3.26916820280144317e+06, 3.63059331160662845e+07,
]

///|
fn pow_pos_int(t : Double, n : Int) -> Double {
  if n == 1 {
    return t
  }
  if n == 2 {
    return t * t
  }
  if n == 3 {
    return t * t * t
  }
  if n == 4 {
    let t2 = t * t
    return t2 * t2
  }
  let mut acc = 1.0
  let mut base = t
  let mut e = n
  while e > 0 {
    if (e & 1) == 1 {
      acc *= base
    }
    base *= base
    e = e >> 1
  }
  acc
}

///|
/// Debye function `D_n(x) = (n / x^n) * int_0^x t^n / (e^t - 1) dt` for `n >= 1`, `x >= 0`.
/// Uses Bernoulli series for `x <= 2.0`, exact `n * n! * zeta(n+1) / x^n` for large `x`,
/// and inlined zero-allocation 16-point Gauss-Legendre quadrature in between.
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
  // Small x <= 2.0: fast Bernoulli power series (zero exp/pow calls, ~1e-15 accuracy)
  if x <= 2.0 {
    let x2 = x * x
    let mut sum = 1.0 - fn_d * x / (2.0 * (fn_d + 1.0))
    let mut xk = x2
    for k = 0; k < 12; k = k + 1 {
      let term = fn_d * debye_bern_c.unsafe_get(k) * xk / (2 * (k + 1) + n).to_double()
      sum += term
      if term.abs() <= 1.0e-16 * sum.abs() {
        break
      }
      xk *= x2
    }
    return sum
  }
  // Large x: exact asymptotic n * n! * zeta(n + 1) / x^n (exponentially small tail < 1e-14)
  let asymp_thresh = 38.0 + 2.0 * fn_d
  if x > asymp_thresh {
    let num = if n <= 10 {
      debye_asymp_num.unsafe_get(n - 1)
    } else {
      // For n > 10, zeta(n + 1) = 1 + 2^{-(n+1)} + 3^{-(n+1)} + ... converges in <= 8 terms
      let mut zeta = 1.0
      for k = 2; k <= 12; k = k + 1 {
        let term = 1.0 / pow_pos_int(k.to_double(), n + 1)
        zeta += term
        if term <= 1.0e-16 {
          break
        }
      }
      fn_d * gamma(fn_d + 1.0) * zeta
    }
    return num / pow_pos_int(x, n)
  }
  // Intermediate regime (2.0 < x <= asymp_thresh): inlined 16-point GL quadrature (zero closures)
  let n_sub = if x <= 4.0 { 1 } else if x <= 16.0 { 2 } else if x <= 50.0 { 4 } else { 8 }
  let h = x / n_sub.to_double()
  let half = 0.5 * h
  let mut integral = 0.0
  for s = 0; s < n_sub; s = s + 1 {
    let mid = (s.to_double() + 0.5) * h
    let mut seg = 0.0
    for i = 0; i < 16; i = i + 1 {
      let t = mid + half * debye_gl_nodes.unsafe_get(i)
      if t < 700.0 {
        let val = pow_pos_int(t, n) / @math.expm1(t)
        seg += debye_gl_weights.unsafe_get(i) * val
      }
    }
    integral += seg * half
  }
  fn_d * integral / pow_pos_int(x, n)
}

///|
/// Sommerfeld expansion coefficients `c_m = 2 * (1 - 2^{1-2m}) * zeta(2m)` for `m = 1..7`.
let fd_somm_c : FixedArray[Double] = [
  1.64493406684822618e+00, 1.89406565899449153e+00, 1.97110218259487002e+00,
  1.99246600370529503e+00, 1.99807901519654263e+00, 1.99951537028771531e+00,
  1.99987834069195847e+00,
]

///|
/// Precomputed static double-exponential quadrature tables for `fermi_dirac` (`h = 0.08`).
/// Split into non-negative (`k = 0, 1, ...`) and negative (`k = -1, -2, ...`) halves for outward early exit.
priv struct FdQuadTables {
  h : Double
  // Regime 1 (eta <= 1): t = exp(u - exp(-u)), dt = t * (1 + exp(-u))
  t1_pos : FixedArray[Double]
  w1_pos : FixedArray[Double]
  t1_neg : FixedArray[Double]
  w1_neg : FixedArray[Double]
  // Regime 2a (eta > 1, [0, eta]): tanh-sinh u, 1-u, du
  u2_pos : FixedArray[Double]
  omu2_pos : FixedArray[Double]
  du2_pos : FixedArray[Double]
  u2_neg : FixedArray[Double]
  omu2_neg : FixedArray[Double]
  du2_neg : FixedArray[Double]
  // Regime 2b (eta > 1, [eta, inf)): r = exp(u - exp(-u)), w = dr / (exp(r) + 1)
  r3_pos : FixedArray[Double]
  w3_pos : FixedArray[Double]
  r3_neg : FixedArray[Double]
  w3_neg : FixedArray[Double]
}

///|
fn build_fd_tables() -> FdQuadTables {
  let h = 0.08
  let n1p = 76
  let n1n = 65
  let t1_pos = FixedArray::make(n1p, 0.0)
  let w1_pos = FixedArray::make(n1p, 0.0)
  for idx = 0; idx < n1p; idx = idx + 1 {
    let u = idx.to_double() * h
    let emu = @math.exp(-u)
    let arg = u - emu
    if arg < 500.0 {
      let t = @math.exp(arg)
      t1_pos.unsafe_set(idx, t)
      w1_pos.unsafe_set(idx, t * (1.0 + emu))
    }
  }
  let t1_neg = FixedArray::make(n1n, 0.0)
  let w1_neg = FixedArray::make(n1n, 0.0)
  for idx = 0; idx < n1n; idx = idx + 1 {
    let u = -(idx + 1).to_double() * h
    let emu = @math.exp(-u)
    let arg = u - emu
    if arg > -500.0 {
      let t = @math.exp(arg)
      t1_neg.unsafe_set(idx, t)
      w1_neg.unsafe_set(idx, t * (1.0 + emu))
    }
  }
  let n2 = 56
  let u2_pos = FixedArray::make(n2, 0.0)
  let omu2_pos = FixedArray::make(n2, 0.0)
  let du2_pos = FixedArray::make(n2, 0.0)
  let u2_neg = FixedArray::make(n2, 0.0)
  let omu2_neg = FixedArray::make(n2, 0.0)
  let du2_neg = FixedArray::make(n2, 0.0)
  for idx = 0; idx < n2; idx = idx + 1 {
    let z = idx.to_double() * h
    let sh = @math.sinh(z)
    let ch = @math.cosh(z)
    let q = 0.5 * @numeric.PI * sh
    if q < 80.0 {
      let em2q = @math.exp(-2.0 * q)
      let inv = 1.0 / (1.0 + em2q)
      let u = inv
      let omu = em2q * inv
      u2_pos.unsafe_set(idx, u)
      omu2_pos.unsafe_set(idx, omu)
      du2_pos.unsafe_set(idx, @numeric.PI * ch * u * omu)
    }
    let zn = -(idx + 1).to_double() * h
    let shn = @math.sinh(zn)
    let chn = @math.cosh(zn)
    let qn = 0.5 * @numeric.PI * shn
    if qn > -80.0 {
      let e2q = @math.exp(2.0 * qn)
      let inv = 1.0 / (1.0 + e2q)
      let u = e2q * inv
      let omu = inv
      u2_neg.unsafe_set(idx, u)
      omu2_neg.unsafe_set(idx, omu)
      du2_neg.unsafe_set(idx, @numeric.PI * chn * u * omu)
    }
  }
  let n3 = 56
  let r3_pos = FixedArray::make(n3, 0.0)
  let w3_pos = FixedArray::make(n3, 0.0)
  let r3_neg = FixedArray::make(n3, 0.0)
  let w3_neg = FixedArray::make(n3, 0.0)
  for idx = 0; idx < n3; idx = idx + 1 {
    let u = idx.to_double() * h
    let emu = @math.exp(-u)
    let arg = u - emu
    if arg < 500.0 {
      let r = @math.exp(arg)
      if r < 500.0 {
        r3_pos.unsafe_set(idx, r)
        w3_pos.unsafe_set(idx, r * (1.0 + emu) / (@math.exp(r) + 1.0))
      }
    }
    let un = -(idx + 1).to_double() * h
    let emun = @math.exp(-un)
    let argn = un - emun
    if argn > -500.0 {
      let r = @math.exp(argn)
      r3_neg.unsafe_set(idx, r)
      w3_neg.unsafe_set(idx, r * (1.0 + emun) / (@math.exp(r) + 1.0))
    }
  }
  {
    h,
    t1_pos,
    w1_pos,
    t1_neg,
    w1_neg,
    u2_pos,
    omu2_pos,
    du2_pos,
    u2_neg,
    omu2_neg,
    du2_neg,
    r3_pos,
    w3_pos,
    r3_neg,
    w3_neg,
  }
}

///|
let fd_tables : FdQuadTables = build_fd_tables()

///|
fn fd_pow(t : Double, j_kind : Int, j : Double) -> Double {
  match j_kind {
    0 => 1.0 / t.sqrt()
    1 => t.sqrt()
    2 => t
    3 => t * t.sqrt()
    4 => t * t
    5 => t * t * t
    _ => @math.pow(t, j)
  }
}

///|
/// Complete Fermi-Dirac integral of order `j > -1`:
/// `F_j(eta) = (1 / Gamma(j + 1)) * int_0^inf t^j / (exp(t - eta) + 1) dt`.
/// Uses closed-form `j = 0`, Boltzmann limit `eta < -36`, Sommerfeld asymptotic expansion for
/// large `eta`, fast algebraic powers for common orders `{-0.5, 0.5, 1.0, 1.5, 2.0, 3.0}`,
/// and precomputed static double-exponential quadrature tables with early exit.
pub fn fermi_dirac(j : Double, eta : Double) -> Double raise @numeric.NumericError {
  if j <= -1.0 || j.is_nan() || eta.is_nan() {
    raise @numeric.InvalidInput("fermi_dirac: requires j > -1 and finite inputs")
  }
  // Boltzmann non-degenerate limit (overflow/underflow safe down to eta = -700)
  if eta < -36.0 {
    return @math.exp(eta)
  }
  // Exact closed form for j == 0.0: F_0(eta) = ln(1 + exp(eta))
  if j == 0.0 {
    if eta > 36.0 {
      return eta
    }
    if eta > 0.0 {
      let em = @math.exp(-eta)
      return eta + (if em < 1.0e-5 { em * (1.0 - em * (0.5 - em / 3.0)) } else { @math.ln(1.0 + em) })
    }
    let ep = @math.exp(eta)
    return if ep < 1.0e-5 {
      ep * (1.0 - ep * (0.5 - ep / 3.0))
    } else {
      @math.ln(1.0 + ep)
    }
  }
  // Classify common physics orders for fast sqrt/mul power evaluation
  let j_kind = if j == -0.5 {
    0
  } else if j == 0.5 {
    1
  } else if j == 1.0 {
    2
  } else if j == 1.5 {
    3
  } else if j == 2.0 {
    4
  } else if j == 3.0 {
    5
  } else {
    -1
  }
  // Sommerfeld asymptotic expansion for strongly degenerate regime
  if eta > 25.0 {
    if j_kind == 2 {
      // Exact up to O(e^-eta): F_1(eta) = eta^2 / 2 + pi^2 / 6
      return 0.5 * eta * eta + 1.64493406684822641
    }
    if j_kind == 4 {
      // Exact up to O(e^-eta): F_2(eta) = eta^3 / 6 + (pi^2 / 6) * eta
      return eta * (eta * eta / 6.0 + 1.64493406684822641)
    }
    if j_kind == 5 {
      // Exact up to O(e^-eta): F_3(eta) = eta^4 / 24 + (pi^2 / 12) * eta^2 + 7*pi^4 / 360
      let e2 = eta * eta
      return e2 * (e2 / 24.0 + 0.82246703342411321) + 1.89406565899449153
    }
    if j >= 0.5 || eta > 32.0 {
      let inv_e2 = 1.0 / (eta * eta)
      let mut s = 1.0
      let mut ff = 1.0
      let mut ep = inv_e2
      for m = 0; m < 7; m = m + 1 {
        let two_m = (2 * (m + 1)).to_double()
        ff *= (j + 3.0 - two_m) * (j + 2.0 - two_m)
        let term = fd_somm_c.unsafe_get(m) * ff * ep
        s += term
        if term.abs() <= 1.0e-16 * s.abs() {
          break
        }
        ep *= inv_e2
      }
      let pref = if j_kind == 1 {
        // eta^1.5 / Gamma(2.5) = eta * sqrt(eta) / (0.75 * sqrt(pi))
        eta * eta.sqrt() / (0.75 * @numeric.SQRT_PI)
      } else if j_kind == 0 {
        // eta^0.5 / Gamma(1.5) = sqrt(eta) / (0.5 * sqrt(pi))
        eta.sqrt() / (0.5 * @numeric.SQRT_PI)
      } else if j_kind == 3 {
        // eta^2.5 / Gamma(3.5) = eta^2 * sqrt(eta) / (1.875 * sqrt(pi))
        eta * eta * eta.sqrt() / (1.875 * @numeric.SQRT_PI)
      } else {
        @math.pow(eta, j + 1.0) / gamma(j + 2.0)
      }
      return pref * s
    }
  }
  let norm = match j_kind {
    0 => 1.0 / @numeric.SQRT_PI
    1 => 2.0 / @numeric.SQRT_PI
    2 => 1.0
    3 => 4.0 / (3.0 * @numeric.SQRT_PI)
    4 => 0.5
    5 => 1.0 / 6.0
    _ => 1.0 / gamma(j + 1.0)
  }
  let tbl = fd_tables
  if eta <= 1.0 {
    let t_pos = tbl.t1_pos
    let w_pos = tbl.w1_pos
    let t_neg = tbl.t1_neg
    let w_neg = tbl.w1_neg
    if j < 0.0 {
      // Split [0, inf) = [0, 1] U [1, inf):
      // Part A [0, 1]: t = u^(1/(j+1)) removes t^j singularity at t = 0 cleanly with u in [0, 1]
      // Part B [1, inf): t = 1 + r has no singularity at r = 0
      let jp1 = j + 1.0
      let inv_jp1 = 1.0 / jp1
      let is_mhalf = j_kind == 0
      let u2p = tbl.u2_pos
      let du2p = tbl.du2_pos
      let u2n = tbl.u2_neg
      let du2n = tbl.du2_neg
      let mut sa = 0.0
      for i = 0; i < u2p.length(); i = i + 1 {
        let du = du2p.unsafe_get(i)
        if du == 0.0 {
          break
        }
        let u = u2p.unsafe_get(i)
        let t = if is_mhalf { u * u } else { @math.pow(u, inv_jp1) }
        let diff = t - eta
        let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
        let val = denom_inv * du
        sa += val
        if i > 6 && val <= 1.0e-17 * sa {
          break
        }
      }
      for i = 0; i < u2n.length(); i = i + 1 {
        let du = du2n.unsafe_get(i)
        if du == 0.0 {
          break
        }
        let u = u2n.unsafe_get(i)
        let t = if is_mhalf { u * u } else { @math.pow(u, inv_jp1) }
        let diff = t - eta
        let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
        let val = denom_inv * du
        sa += val
        if i > 6 && val <= 1.0e-17 * sa {
          break
        }
      }
      let mut sb = 0.0
      for i = 0; i < t_pos.length(); i = i + 1 {
        let w = w_pos.unsafe_get(i)
        if w == 0.0 {
          break
        }
        let t = 1.0 + t_pos.unsafe_get(i)
        let diff = t - eta
        if diff > 500.0 {
          break
        }
        let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
        let val = fd_pow(t, j_kind, j) * denom_inv * w
        sb += val
        if i > 6 && val <= 1.0e-17 * sb {
          break
        }
      }
      for i = 0; i < t_neg.length(); i = i + 1 {
        let w = w_neg.unsafe_get(i)
        if w == 0.0 {
          break
        }
        let t = 1.0 + t_neg.unsafe_get(i)
        let diff = t - eta
        let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
        let val = fd_pow(t, j_kind, j) * denom_inv * w
        sb += val
        if i > 6 && val <= 1.0e-17 * sb {
          break
        }
      }
      return norm * (sa / jp1 + sb) * tbl.h
    }
    let mut sum = 0.0
    for i = 0; i < t_pos.length(); i = i + 1 {
      let w = w_pos.unsafe_get(i)
      if w == 0.0 {
        break
      }
      let t = t_pos.unsafe_get(i)
      let diff = t - eta
      if diff > 500.0 {
        break
      }
      let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
      let val = fd_pow(t, j_kind, j) * denom_inv * w
      sum += val
      if i > 6 && val <= 1.0e-17 * sum {
        break
      }
    }
    for i = 0; i < t_neg.length(); i = i + 1 {
      let w = w_neg.unsafe_get(i)
      if w == 0.0 {
        break
      }
      let t = t_neg.unsafe_get(i)
      let diff = t - eta
      let denom_inv = if diff < -500.0 { 1.0 } else { 1.0 / (@math.exp(diff) + 1.0) }
      let val = fd_pow(t, j_kind, j) * denom_inv * w
      sum += val
      if i > 6 && val <= 1.0e-17 * sum {
        break
      }
    }
    return norm * sum * tbl.h
  }
  // Degenerate regime (1 < eta <= 25/32): split at Fermi edge t = eta
  // Part 1: [0, eta] via precomputed tanh-sinh table
  let u2p = tbl.u2_pos
  let omu2p = tbl.omu2_pos
  let du2p = tbl.du2_pos
  let u2n = tbl.u2_neg
  let omu2n = tbl.omu2_neg
  let du2n = tbl.du2_neg
  let mut s1_val = 0.0
  if j < 0.0 {
    // Isolate t^j singularity on [0, 1] via t = u^(1/(j+1)), and Fermi edge on [1, eta] via t = 1 + (eta - 1) * u
    let jp1 = j + 1.0
    let inv_jp1 = 1.0 / jp1
    let is_mhalf = j_kind == 0
    let mut sa = 0.0
    for i = 0; i < u2p.length(); i = i + 1 {
      let du = du2p.unsafe_get(i)
      if du == 0.0 {
        break
      }
      let u = u2p.unsafe_get(i)
      let t = if is_mhalf { u * u } else { @math.pow(u, inv_jp1) }
      let d = t - eta
      let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
      let val = denom_inv * du
      sa += val
      if i > 6 && val <= 1.0e-17 * sa {
        break
      }
    }
    for i = 0; i < u2n.length(); i = i + 1 {
      let du = du2n.unsafe_get(i)
      if du == 0.0 {
        break
      }
      let u = u2n.unsafe_get(i)
      let t = if is_mhalf { u * u } else { @math.pow(u, inv_jp1) }
      let d = t - eta
      let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
      let val = denom_inv * du
      sa += val
      if i > 6 && val <= 1.0e-17 * sa {
        break
      }
    }
    let span = eta - 1.0
    let mut sb = 0.0
    for i = 0; i < u2p.length(); i = i + 1 {
      let du = du2p.unsafe_get(i)
      if du == 0.0 {
        break
      }
      let t = 1.0 + span * u2p.unsafe_get(i)
      let d = -span * omu2p.unsafe_get(i)
      let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
      let val = fd_pow(t, j_kind, j) * denom_inv * du
      sb += val
      if i > 6 && val <= 1.0e-17 * sb {
        break
      }
    }
    for i = 0; i < u2n.length(); i = i + 1 {
      let du = du2n.unsafe_get(i)
      if du == 0.0 {
        break
      }
      let t = 1.0 + span * u2n.unsafe_get(i)
      let d = -span * omu2n.unsafe_get(i)
      let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
      let val = fd_pow(t, j_kind, j) * denom_inv * du
      sb += val
      if i > 6 && val <= 1.0e-17 * sb {
        break
      }
    }
    s1_val = sa / jp1 + span * sb
  } else {
    let mut s1 = 0.0
    for i = 0; i < u2p.length(); i = i + 1 {
      let du = du2p.unsafe_get(i)
      if du == 0.0 {
        break
      }
      let t = eta * u2p.unsafe_get(i)
      let d = -eta * omu2p.unsafe_get(i)
      let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
      let val = fd_pow(t, j_kind, j) * denom_inv * du
      s1 += val
      if i > 6 && val <= 1.0e-17 * s1 {
        break
      }
    }
    for i = 0; i < u2n.length(); i = i + 1 {
      let du = du2n.unsafe_get(i)
      if du == 0.0 {
        break
      }
      let t = eta * u2n.unsafe_get(i)
      let d = -eta * omu2n.unsafe_get(i)
      let denom_inv = if d < -500.0 { 1.0 } else { 1.0 / (@math.exp(d) + 1.0) }
      let val = fd_pow(t, j_kind, j) * denom_inv * du
      s1 += val
      if i > 6 && val <= 1.0e-17 * s1 {
        break
      }
    }
    s1_val = eta * s1
  }
  // Part 2: [eta, +inf) via precomputed r and w = dr / (exp(r) + 1) -> ZERO exp calls!
  let r3p = tbl.r3_pos
  let w3p = tbl.w3_pos
  let r3n = tbl.r3_neg
  let w3n = tbl.w3_neg
  let mut s2 = 0.0
  for i = 0; i < r3p.length(); i = i + 1 {
    let w = w3p.unsafe_get(i)
    if w == 0.0 {
      break
    }
    let val = fd_pow(eta + r3p.unsafe_get(i), j_kind, j) * w
    s2 += val
    if i > 6 && val <= 1.0e-17 * s2 {
      break
    }
  }
  for i = 0; i < r3n.length(); i = i + 1 {
    let w = w3n.unsafe_get(i)
    if w == 0.0 {
      break
    }
    let val = fd_pow(eta + r3n.unsafe_get(i), j_kind, j) * w
    s2 += val
    if i > 6 && val <= 1.0e-17 * s2 {
      break
    }
  }
  norm * (s1_val + s2) * tbl.h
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
