///|
/// Quantum mechanics & electronic structure special functions:
/// - `real_spherical_harmonic`: real orthonormal spherical harmonics `Y_{lm}^{real}(theta, phi)`
/// - `assoc_laguerre_l`: generalized Laguerre polynomial `L_n^{(alpha)}(x)`
/// - `boys_fn`: Boys function `F_m(T) = int_0^1 u^{2m} exp(-T u^2) du` for Gaussian-type orbitals
/// - `wigner_3j`: Wigner 3-j symbols (integer and half-integer angular momenta)
/// - `clebsch_gordan`: Clebsch-Gordan coupling coefficients `<j1 m1 j2 m2 | j m>`
/// - `gaunt_coeff`: Gaunt coefficients `int_{S^2} Y_{l1}^{m1} Y_{l2}^{m2} Y_{l3}^{m3} dOmega`

///|
/// Real orthonormal spherical harmonic `Y_{l, m}^{real}(theta, phi)` for `l >= 0`, `-l <= m <= l`.
///
/// Convention (standard real quantum-chemistry / Tesseral harmonics, positive lobes along
/// canonical axes so `Y_{1,1} ~ x/r`, `Y_{1,-1} ~ y/r`, `Y_{1,0} ~ z/r`):
/// - `m == 0`: `Y_{l, 0}(theta, phi)`
/// - `m > 0`:  `sqrt(2) * (-1)^m * Re[Y_l^m(theta, phi)] = sqrt(2) * N_{l,m} * P_l^m(cos theta) * cos(m phi)`
/// - `m < 0`:  `sqrt(2) * (-1)^|m| * Im[Y_l^|m|(theta, phi)] = sqrt(2) * N_{l,|m|} * P_l^|m|(cos theta) * sin(|m| phi)`
/// where `P_l^m` is unphased (Condon-Shortley phase cancelled).
/// Satisfies `int_{S^2} Y_{l,m}^{real} * Y_{l',m'}^{real} dOmega = delta_{l,l'} * delta_{m,m'}`.
pub fn real_spherical_harmonic(
  l : Int,
  m : Int,
  theta : Double,
  phi : Double,
) -> Double raise @numeric.NumericError {
  if l < 0 || m.abs() > l {
    raise @numeric.InvalidInput(
      "real_spherical_harmonic: requires l >= 0 and |m| <= l",
    )
  }
  let am = m.abs()
  let x = @math.cos(theta)
  let s = @math.sin(theta).abs()
  // Orthonormalized unphased Pbar_l^|m|(x) without Condon-Shortley sign
  let mut pmm = 1.0 / (4.0 * @numeric.PI).sqrt()
  for k = 1; k <= am; k = k + 1 {
    let fk = k.to_double()
    pmm = pmm * ((2.0 * fk + 1.0) / (2.0 * fk)).sqrt() * s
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
        let b = ((2.0 * fll + 1.0) *
          (fll - fam - 1.0) *
          (fll + fam - 1.0) /
          ((2.0 * fll - 3.0) * denom)).sqrt()
        pll = a * x * pmmp1 - b * pmm
        pmm = pmmp1
        pmmp1 = pll
      }
      pll
    }
  }
  if m == 0 {
    mag
  } else if m > 0 {
    @numeric.SQRT_2 * mag * @math.cos(am.to_double() * phi)
  } else {
    @numeric.SQRT_2 * mag * @math.sin(am.to_double() * phi)
  }
}

///|
/// Generalized (associated) Laguerre polynomial `L_n^{(alpha)}(x)` for `n >= 0`,
/// computed via the stable three-term recurrence relation:
/// `(k + 1) L_{k+1}^{(alpha)}(x) = (2k + 1 + alpha - x) L_k^{(alpha)}(x) - (k + alpha) L_{k-1}^{(alpha)}(x)`.
pub fn assoc_laguerre_l(
  n : Int,
  alpha : Double,
  x : Double,
) -> Double raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidInput("assoc_laguerre_l: degree n must be >= 0")
  }
  if alpha.is_nan() || x.is_nan() {
    raise @numeric.InvalidInput("assoc_laguerre_l: alpha and x must not be NaN")
  }
  if n == 0 {
    return 1.0
  }
  let mut l_prev = 1.0
  let mut l_curr = 1.0 + alpha - x
  if n == 1 {
    return l_curr
  }
  for k = 1; k < n; k = k + 1 {
    let fk = k.to_double()
    let l_next = ((2.0 * fk + 1.0 + alpha - x) * l_curr - (fk + alpha) * l_prev) /
      (fk + 1.0)
    l_prev = l_curr
    l_curr = l_next
  }
  l_curr
}

///|
/// Boys function `F_m(T) = int_0^1 u^{2m} * exp(-T * u^2) du` for integer `m >= 0` and `T >= 0`.
/// Fundamental nuclear-attraction and electron-repulsion integral kernel in Gaussian-basis quantum chemistry.
///
/// Uses:
/// - Exact `1 / (2m + 1)` at `T = 0`
/// - All-positive Kummer series `exp(-T) * sum_{k=0}^inf (2T)^k / ((2m+1)(2m+3)...(2m+2k+1))`
///   for small/moderate `T` (zero catastrophic cancellation)
/// - Upward recurrence from `F_0(T) = sqrt(pi / (4T)) * erf(sqrt(T))` when `T > m + 30`
/// - Regularized incomplete gamma `gammainc` in log-space for extreme `(m, T)` avoiding overflow/underflow.
pub fn boys_fn(m : Int, t : Double) -> Double raise @numeric.NumericError {
  if m < 0 {
    raise @numeric.InvalidInput("boys_fn: order m must be >= 0")
  }
  if t < 0.0 || t.is_nan() {
    raise @numeric.OutOfRange("boys_fn: argument t must be >= 0")
  }
  let fm = m.to_double()
  if t == 0.0 {
    return 1.0 / (2.0 * fm + 1.0)
  }
  if t.is_inf() {
    return 0.0
  }
  // Regime 1: T <= 500 and T <= m + 30 -> cancellation-free all-positive series
  if t <= 500.0 && t <= fm + 30.0 {
    let two_t = 2.0 * t
    let mut denom = 2.0 * fm + 1.0
    let mut term = 1.0 / denom
    let mut sum = term
    for _k = 1; _k < 2000; _k = _k + 1 {
      denom += 2.0
      term = term * two_t / denom
      sum += term
      if term <= 1.0e-17 * sum {
        break
      }
    }
    return @math.exp(-t) * sum
  }
  // Regime 2: T > m + 30 and m <= 150 -> stable upward recurrence from F_0(T)
  if t > fm + 30.0 && m <= 150 {
    let st = t.sqrt()
    let erf_st = if t > 40.0 { 1.0 } else { erf(st) }
    let mut f = 0.5 * @numeric.SQRT_PI * erf_st / st
    if m == 0 {
      return f
    }
    let exp_mt = if t > 745.0 { 0.0 } else { @math.exp(-t) }
    let inv_2t = 0.5 / t
    for k = 0; k < m; k = k + 1 {
      f = ((2 * k + 1).to_double() * f - exp_mt) * inv_2t
    }
    return f
  }
  // Regime 3: Extreme (m, T) -> log-space incomplete gamma F_m(T) = Gamma(m+1/2) * P(m+1/2, T) / (2 * T^(m+1/2))
  let a = fm + 0.5
  let p = gammainc(a, t)
  if p == 0.0 {
    return 0.0
  }
  let log_val = lgamma(a) - @numeric.LN_2 - a * @math.ln(t)
  @math.exp(log_val) * p
}

///|
/// Helper: converts a Double expected to be an integer or half-integer into `2 * val`.
fn to_twice_half_int(
  v : Double,
  fn_name : String,
) -> Int raise @numeric.NumericError {
  if !@numeric.is_finite(v) {
    raise @numeric.InvalidInput("\{fn_name}: arguments must be finite")
  }
  let twice_f = 2.0 * v
  let twice_r = twice_f.round()
  if (twice_f - twice_r).abs() > 1.0e-12 {
    raise @numeric.InvalidInput(
      "\{fn_name}: angular momentum arguments must be integers or half-integers",
    )
  }
  twice_r.to_int()
}

///|
/// Exact factorial `n!` as `BigInt` for cancellation-free angular-momentum coupling.
fn fact_bigint(n : Int) -> BigInt {
  let mut acc = BigInt::from_int(1)
  for k = 2; k <= n; k = k + 1 {
    acc = acc * BigInt::from_int(k)
  }
  acc
}

///|
/// Decomposes a positive `BigInt` as `mantissa * 2^shift` with >= 53 bits of precision
/// and zero Double overflow regardless of bit length.
fn bigint_to_mantissa_exp2(x : BigInt) -> (Double, Int) {
  let bl = x.bit_length()
  if bl <= 60 {
    (x.to_double(), 0)
  } else {
    let shift = bl - 60
    ((x >> shift).to_double(), shift)
  }
}

///|
/// Wigner 3-j symbol `((j1, j2, j3), (m1, m2, m3))` supporting both integer and half-integer
/// angular momenta.
///
/// Validates half-integer inputs and non-negative `j_i`, enforces all triangle, parity,
/// projection (`|m_i| <= j_i`), and conservation (`m1 + m2 + m3 = 0`) selection rules,
/// and evaluates the exact Racah sum in arbitrary-precision `BigInt` rational arithmetic
/// with backward Horner evaluation so there is zero floating-point cancellation even at
/// large angular momenta (`j >= 100`).
pub fn wigner_3j(
  j1 : Double,
  j2 : Double,
  j3 : Double,
  m1 : Double,
  m2 : Double,
  m3 : Double,
) -> Double raise @numeric.NumericError {
  let tj1 = to_twice_half_int(j1, "wigner_3j")
  let tj2 = to_twice_half_int(j2, "wigner_3j")
  let tj3 = to_twice_half_int(j3, "wigner_3j")
  let tm1 = to_twice_half_int(m1, "wigner_3j")
  let tm2 = to_twice_half_int(m2, "wigner_3j")
  let tm3 = to_twice_half_int(m3, "wigner_3j")
  if tj1 < 0 || tj2 < 0 || tj3 < 0 {
    raise @numeric.InvalidInput("wigner_3j: j1, j2, j3 must be >= 0")
  }
  // Selection rules
  if ((tj1 - tm1) & 1) != 0 || ((tj2 - tm2) & 1) != 0 || ((tj3 - tm3) & 1) != 0 {
    return 0.0
  }
  if tm1.abs() > tj1 || tm2.abs() > tj2 || tm3.abs() > tj3 {
    return 0.0
  }
  if tm1 + tm2 + tm3 != 0 {
    return 0.0
  }
  let perim2 = tj1 + tj2 + tj3
  if (perim2 & 1) != 0 {
    return 0.0
  }
  if tj1 + tj2 < tj3 || tj2 + tj3 < tj1 || tj3 + tj1 < tj2 {
    return 0.0
  }
  let perim = perim2 / 2
  if tm1 == 0 && tm2 == 0 && tm3 == 0 && (perim & 1) != 0 {
    return 0.0
  }
  let a1 = (tj1 + tj2 - tj3) / 2
  let a2 = (tj1 - tj2 + tj3) / 2
  let a3 = (-tj1 + tj2 + tj3) / 2
  let a4 = perim + 1
  let b1 = (tj1 + tm1) / 2
  let b2 = (tj1 - tm1) / 2
  let b3 = (tj2 + tm2) / 2
  let b4 = (tj2 - tm2) / 2
  let b5 = (tj3 + tm3) / 2
  let b6 = (tj3 - tm3) / 2
  let c1 = (tj3 - tj2 + tm1) / 2
  let c2 = (tj3 - tj1 - tm2) / 2
  let mut t_min = 0
  if -c1 > t_min {
    t_min = -c1
  }
  if -c2 > t_min {
    t_min = -c2
  }
  let mut t_max = a1
  if b2 < t_max {
    t_max = b2
  }
  if b3 < t_max {
    t_max = b3
  }
  if t_min > t_max {
    return 0.0
  }
  // Exact BigInt rational backward Horner evaluation:
  // sum_{t=t_min}^{t_max} (-1)^t / D_t = (-1)^{t_min} * num / (den * D_{t_min})
  let mut num = BigInt::from_int(1)
  let mut den = BigInt::from_int(1)
  for t = t_max - 1; t >= t_min; t = t - 1 {
    let p = BigInt::from_int(a1 - t) *
      BigInt::from_int(b2 - t) *
      BigInt::from_int(b3 - t)
    let q = BigInt::from_int(t + 1) *
      BigInt::from_int(t + c1 + 1) *
      BigInt::from_int(t + c2 + 1)
    num = den * q - num * p
    den = den * q
  }
  if num.is_zero() {
    return 0.0
  }
  let num_neg = num.compare_int(0) < 0
  let d_tmin = fact_bigint(t_min) *
    fact_bigint(t_min + c1) *
    fact_bigint(t_min + c2) *
    fact_bigint(a1 - t_min) *
    fact_bigint(b2 - t_min) *
    fact_bigint(b3 - t_min)
  let pref_num = fact_bigint(a1) *
    fact_bigint(a2) *
    fact_bigint(a3) *
    fact_bigint(b1) *
    fact_bigint(b2) *
    fact_bigint(b3) *
    fact_bigint(b4) *
    fact_bigint(b5) *
    fact_bigint(b6)
  let pref_den = fact_bigint(a4)
  let (mn, sn) = bigint_to_mantissa_exp2(num.abs())
  let (md, sd) = bigint_to_mantissa_exp2(den * d_tmin)
  let (mpn, spn) = bigint_to_mantissa_exp2(pref_num)
  let (mpd, spd) = bigint_to_mantissa_exp2(pref_den)
  let mut d_sp = spn - spd
  let mut ratio_p = mpn / mpd
  if (d_sp & 1) != 0 {
    ratio_p *= 2.0
    d_sp -= 1
  }
  let exp2_total = sn - sd + d_sp / 2
  let mag = mn / md * ratio_p.sqrt() * @math.pow(2.0, exp2_total.to_double())
  let phase_exp = (tj1 - tj2 - tm3) / 2 + t_min
  let neg = ((phase_exp & 1) != 0) != num_neg
  if neg {
    -mag
  } else {
    mag
  }
}

///|
/// Clebsch-Gordan coupling coefficient `<j1 m1 j2 m2 | j m>`, supporting integer
/// and half-integer angular momenta:
/// `<j1 m1 j2 m2 | j m> = (-1)^(j1 - j2 + m) * sqrt(2j + 1) * wigner_3j(j1, j2, j, m1, m2, -m)`.
pub fn clebsch_gordan(
  j1 : Double,
  m1 : Double,
  j2 : Double,
  m2 : Double,
  j : Double,
  m : Double,
) -> Double raise @numeric.NumericError {
  let w = wigner_3j(j1, j2, j, m1, m2, -m)
  if w == 0.0 {
    return 0.0
  }
  let tj1 = (2.0 * j1).round().to_int()
  let tj2 = (2.0 * j2).round().to_int()
  let tm = (2.0 * m).round().to_int()
  let phase_exp = (tj1 - tj2 + tm) / 2
  let mag = (2.0 * j + 1.0).sqrt() * w
  if (phase_exp & 1) != 0 {
    -mag
  } else {
    mag
  }
}

///|
/// Gaunt coefficient `G(l1, m1; l2, m2; l3, m3) = int_{S^2} Y_{l1}^{m1} Y_{l2}^{m2} Y_{l3}^{m3} dOmega`
/// for complex spherical harmonics with Condon-Shortley phase.
pub fn gaunt_coeff(
  l1 : Int,
  m1 : Int,
  l2 : Int,
  m2 : Int,
  l3 : Int,
  m3 : Int,
) -> Double raise @numeric.NumericError {
  if l1 < 0 || l2 < 0 || l3 < 0 {
    raise @numeric.InvalidInput("gaunt_coeff: l1, l2, l3 must be >= 0")
  }
  if m1.abs() > l1 || m2.abs() > l2 || m3.abs() > l3 {
    return 0.0
  }
  if m1 + m2 + m3 != 0 || ((l1 + l2 + l3) & 1) != 0 {
    return 0.0
  }
  if l1 + l2 < l3 || l2 + l3 < l1 || l3 + l1 < l2 {
    return 0.0
  }
  let fl1 = l1.to_double()
  let fl2 = l2.to_double()
  let fl3 = l3.to_double()
  let w0 = wigner_3j(fl1, fl2, fl3, 0.0, 0.0, 0.0)
  if w0 == 0.0 {
    return 0.0
  }
  let wm = wigner_3j(
    fl1,
    fl2,
    fl3,
    m1.to_double(),
    m2.to_double(),
    m3.to_double(),
  )
  let pre = ((2.0 * fl1 + 1.0) *
    (2.0 * fl2 + 1.0) *
    (2.0 * fl3 + 1.0) /
    (4.0 * @numeric.PI)).sqrt()
  pre * w0 * wm
}
