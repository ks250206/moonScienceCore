///|
/// Quantum mechanics & electronic structure special functions:
/// - `real_spherical_harmonic`: real orthonormal spherical harmonics `Y_{lm}^{real}(theta, phi)`
/// - `assoc_laguerre_l`: generalized Laguerre polynomial `L_n^{(alpha)}(x)`
/// - `boys_fn`: Boys function `F_m(T) = int_0^1 u^{2m} exp(-T u^2) du` for Gaussian-type orbitals
/// - `wigner_3j`: Wigner 3-j symbols (integer and half-integer angular momenta)
/// - `clebsch_gordan`: Clebsch-Gordan coupling coefficients `<j1 m1 j2 m2 | j m>`
/// - `gaunt_coeff`: Gaunt coefficients `int_{S^2} Y_{l1}^{m1} Y_{l2}^{m2} Y_{l3}^{m3} dOmega`

///|
/// Precomputed 22 x 22 Pascal triangle `C(n, k)` in `Int64` (`0 <= n, k <= 21`).
let binom_i64 : FixedArray[Int64] = {
  let tbl = FixedArray::make(22 * 22, 0L)
  for n = 0; n < 22; n = n + 1 {
    tbl.unsafe_set(n * 22, 1L)
    tbl.unsafe_set(n * 22 + n, 1L)
    for k = 1; k < n; k = k + 1 {
      tbl.unsafe_set(
        n * 22 + k,
        tbl.unsafe_get((n - 1) * 22 + k - 1) + tbl.unsafe_get((n - 1) * 22 + k),
      )
    }
  }
  tbl
}

///|
/// Precomputed `k!` in `Double` for `0 <= k <= 170` (exact for `k <= 22`).
let fact_table : FixedArray[Double] = {
  let tbl = FixedArray::make(171, 1.0)
  let mut acc = 1.0
  for k = 2; k <= 170; k = k + 1 {
    acc *= k.to_double()
    tbl.unsafe_set(k, acc)
  }
  tbl
}

///|
/// Precomputed `ln(k!)` in `Double` for `0 <= k <= 170` (Kahan-summed for < 1 ULP accuracy).
let lnfact_table : FixedArray[Double] = {
  let tbl = FixedArray::make(171, 0.0)
  let mut s = 0.0
  let mut c = 0.0
  for k = 2; k <= 170; k = k + 1 {
    let x = @math.ln(k.to_double())
    let y = x - c
    let t = s + y
    c = t - s - y
    s = t
    tbl.unsafe_set(k, s)
  }
  tbl
}

///|
/// Precomputed central binomial coefficients `C(2k, k)` in `Double` for `0 <= k <= 85`.
let central_binom_f64 : FixedArray[Double] = {
  let tbl = FixedArray::make(86, 1.0)
  let mut acc = 1.0
  for k = 1; k <= 85; k = k + 1 {
    acc = acc * (4 * k - 2).to_double() / k.to_double()
    tbl.unsafe_set(k, acc)
  }
  tbl
}

///|
/// Lazily memoized exact `BigInt` factorials for large-j angular-momentum coupling.
let fact_bigint_cache : Array[BigInt] = [BigInt::from_int(1)]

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
    norm * p_val
  } else {
    // Orthonormalized unphased Pbar_l^|m|(x) for high l > 40 (never overflows)
    let mut pmm = 1.0 / (4.0 * @numeric.PI).sqrt()
    for k = 1; k <= am; k = k + 1 {
      let fk = k.to_double()
      pmm = pmm * ((2.0 * fk + 1.0) / (2.0 * fk)).sqrt() * s
    }
    if l == am {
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
  // O(1) exact closed-form fast path for m == 0 and t >= 1e-4
  if m == 0 && t >= 1.0e-4 {
    let st = t.sqrt()
    let erf_st = if t > 40.0 { 1.0 } else { erf(st) }
    return 0.5 * @numeric.SQRT_PI * erf_st / st
  }
  // Tuned upward-recurrence threshold: ensures exp(-Delta^2 / (2m)) < 1e-3 so zero cancellation
  let up_thresh = if m <= 20 {
    let t_sm = fm + 5.0 + 3.8 * fm.sqrt()
    if t_sm < fm + 30.0 { t_sm } else { fm + 30.0 }
  } else {
    fm + 30.0
  }
  // Regime 1: T <= 500 and T <= up_thresh -> cancellation-free all-positive series
  if t <= 500.0 && t <= up_thresh {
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
  // Regime 2: T > up_thresh and m <= 150 -> stable upward recurrence from F_0(T)
  if t > up_thresh && m <= 150 {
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
/// Exact factorial `n!` as `BigInt` with lazy module-level memoization for cancellation-free
/// angular-momentum coupling.
fn fact_bigint(n : Int) -> BigInt {
  let len = fact_bigint_cache.length()
  if n < len {
    return fact_bigint_cache.unsafe_get(n)
  }
  let mut acc = fact_bigint_cache.unsafe_get(len - 1)
  for k = len; k <= n; k = k + 1 {
    acc = acc * BigInt::from_int(k)
    fact_bigint_cache.push(acc)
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
/// Internal integer-doubled (`2 * j`, `2 * m`) Wigner 3-j core kernel.
fn wigner_3j_twice(
  tj1 : Int,
  tj2 : Int,
  tj3 : Int,
  tm1 : Int,
  tm2 : Int,
  tm3 : Int,
) -> Double {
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
  let a1 = (tj1 + tj2 - tj3) / 2
  let a2 = (tj1 - tj2 + tj3) / 2
  let a3 = (-tj1 + tj2 + tj3) / 2
  let a4 = perim + 1
  // O(1) exact Racah closed-form fast path when m1 == m2 == m3 == 0 (zero summation!)
  if tm1 == 0 && tm2 == 0 && tm3 == 0 {
    if (perim & 1) != 0 {
      return 0.0
    }
    let g = perim / 2
    let g1 = a3 / 2
    let g2 = a2 / 2
    let g3 = a1 / 2
    if g <= 85 {
      // Exact identity: mag^2 = C(2*g1, g1) * C(2*g2, g2) * C(2*g3, g3) / ((2*g + 1) * C(2*g, g))
      let num = central_binom_f64.unsafe_get(g1) *
        central_binom_f64.unsafe_get(g2) *
        central_binom_f64.unsafe_get(g3)
      let den = a4.to_double() * central_binom_f64.unsafe_get(g)
      let mag = (num / den).sqrt()
      return if (g & 1) != 0 { -mag } else { mag }
    }
    // Large-j exact BigInt closed form (zero summation, < 1 ULP accuracy for arbitrary j)
    let fg = fact_bigint(g)
    let fg_prod = fact_bigint(g1) * fact_bigint(g2) * fact_bigint(g3)
    let pref_num = fact_bigint(a1) * fact_bigint(a2) * fact_bigint(a3)
    let pref_den = fact_bigint(a4)
    let (mn, sn) = bigint_to_mantissa_exp2(fg)
    let (md, sd) = bigint_to_mantissa_exp2(fg_prod)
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
    return if (g & 1) != 0 { -mag } else { mag }
  }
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
  // O(1) single-term fast path when t_min == t_max and a4 <= 170 (zero cancellation!)
  if t_min == t_max && a4 <= 170 {
    let t = t_min
    let log_mag = 0.5 *
      (lnfact_table.unsafe_get(a1) +
        lnfact_table.unsafe_get(a2) +
        lnfact_table.unsafe_get(a3) +
        lnfact_table.unsafe_get(b1) +
        lnfact_table.unsafe_get(b2) +
        lnfact_table.unsafe_get(b3) +
        lnfact_table.unsafe_get(b4) +
        lnfact_table.unsafe_get(b5) +
        lnfact_table.unsafe_get(b6) -
        lnfact_table.unsafe_get(a4)) -
      (lnfact_table.unsafe_get(t) +
        lnfact_table.unsafe_get(t + c1) +
        lnfact_table.unsafe_get(t + c2) +
        lnfact_table.unsafe_get(a1 - t) +
        lnfact_table.unsafe_get(b2 - t) +
        lnfact_table.unsafe_get(b3 - t))
    let mag = @math.exp(log_mag)
    let phase_exp = (tj1 - tj2 - tm3) / 2 + t
    return if (phase_exp & 1) != 0 { -mag } else { mag }
  }
  // Exact Int64 fast path when max(a1, a2, a3) <= 20 and a4 <= 170:
  // sum_t (-1)^t * C(a1, t) * C(a2, b2 - t) * C(a3, b3 - t) (max |sum| <= 1.3e17 < 2^63)
  if a1 <= 20 && a2 <= 20 && a3 <= 20 && a4 <= 170 {
    let row1 = a1 * 22
    let row2 = a2 * 22
    let row3 = a3 * 22
    let mut sum_i64 = 0L
    for t = t_min; t <= t_max; t = t + 1 {
      let term = binom_i64.unsafe_get(row1 + t) *
        binom_i64.unsafe_get(row2 + b2 - t) *
        binom_i64.unsafe_get(row3 + b3 - t)
      if (t & 1) != 0 {
        sum_i64 -= term
      } else {
        sum_i64 += term
      }
    }
    if sum_i64 == 0L {
      return 0.0
    }
    let log_pref = 0.5 *
      (lnfact_table.unsafe_get(b1) +
        lnfact_table.unsafe_get(b2) +
        lnfact_table.unsafe_get(b3) +
        lnfact_table.unsafe_get(b4) +
        lnfact_table.unsafe_get(b5) +
        lnfact_table.unsafe_get(b6) -
        lnfact_table.unsafe_get(a1) -
        lnfact_table.unsafe_get(a2) -
        lnfact_table.unsafe_get(a3) -
        lnfact_table.unsafe_get(a4))
    let val = sum_i64.to_double() * @math.exp(log_pref)
    let phase_exp = (tj1 - tj2 - tm3) / 2
    return if (phase_exp & 1) != 0 { -val } else { val }
  }
  // Exact BigInt rational backward Horner evaluation for large angular momenta:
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
/// Wigner 3-j symbol `((j1, j2, j3), (m1, m2, m3))` supporting both integer and half-integer
/// angular momenta.
///
/// Validates half-integer inputs and non-negative `j_i`, enforces all triangle, parity,
/// projection (`|m_i| <= j_i`), and conservation (`m1 + m2 + m3 = 0`) selection rules,
/// and evaluates the exact Racah sum via O(1) closed form (`m_i = 0`), exact `Int64`
/// binomial arithmetic (small/moderate `j`), or arbitrary-precision `BigInt` backward
/// Horner evaluation so there is zero floating-point cancellation even at large `j >= 100`.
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
  wigner_3j_twice(tj1, tj2, tj3, tm1, tm2, tm3)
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
  let tj1 = to_twice_half_int(j1, "wigner_3j")
  let tj2 = to_twice_half_int(j2, "wigner_3j")
  let tj = to_twice_half_int(j, "wigner_3j")
  let tm1 = to_twice_half_int(m1, "wigner_3j")
  let tm2 = to_twice_half_int(m2, "wigner_3j")
  let tm = to_twice_half_int(m, "wigner_3j")
  if tj1 < 0 || tj2 < 0 || tj < 0 {
    raise @numeric.InvalidInput("wigner_3j: j1, j2, j3 must be >= 0")
  }
  let w = wigner_3j_twice(tj1, tj2, tj, tm1, tm2, -tm)
  if w == 0.0 {
    return 0.0
  }
  let phase_exp = (tj1 - tj2 + tm) / 2
  let mag = (tj + 1).to_double().sqrt() * w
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
  let tl1 = 2 * l1
  let tl2 = 2 * l2
  let tl3 = 2 * l3
  let w0 = wigner_3j_twice(tl1, tl2, tl3, 0, 0, 0)
  if w0 == 0.0 {
    return 0.0
  }
  let wm = wigner_3j_twice(tl1, tl2, tl3, 2 * m1, 2 * m2, 2 * m3)
  let pre = ((tl1 + 1).to_double() *
    (tl2 + 1).to_double() *
    (tl3 + 1).to_double() /
    (4.0 * @numeric.PI)).sqrt()
  pre * w0 * wm
}
