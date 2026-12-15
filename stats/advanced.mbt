///|
/// Advanced statistical analysis: Spearman rank correlation, F-distribution CDF,
/// Multiple Linear Regression (OLS with standard errors & F-stat), Mann-Whitney U,
/// two-sample Kolmogorov-Smirnov test, and 1D Gaussian Kernel Density Estimation (KDE).

///|
/// Assigns 1-based average ranks to elements of `xs` (exact tie handling).
fn average_ranks(xs : Array[Double]) -> Array[Double] {
  let n = xs.length()
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) {
    if xs[a] < xs[b] {
      -1
    } else if xs[a] > xs[b] {
      1
    } else {
      0
    }
  })
  let ranks = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    let mut j = i + 1
    while j < n && xs[order[j]] == xs[order[i]] {
      j += 1
    }
    let avg = 0.5 * (i + 1 + j).to_double()
    for k = i; k < j; k = k + 1 {
      ranks[order[k]] = avg
    }
    i = j
  }
  ranks
}

///|
/// Spearman rank-order correlation coefficient `rho in [-1, 1]`.
pub fn spearman_r(
  x : Array[Double],
  y : Array[Double],
) -> Double raise @numeric.NumericError {
  if x.length() != y.length() || x.length() < 2 {
    raise @numeric.InvalidDimension(
      "stats::spearman_r: equal lengths >= 2 required",
    )
  }
  pearson_r(average_ranks(x), average_ranks(y))
}

///|
/// F-distribution CDF `P(F <= x)` for `d1, d2 > 0`.
pub fn f_cdf(
  x : Double,
  d1 : Double,
  d2 : Double,
) -> Double raise @numeric.NumericError {
  if d1 <= 0.0 || d2 <= 0.0 {
    raise @numeric.OutOfRange("stats::f_cdf: degrees of freedom must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  let z = d1 * x / (d1 * x + d2)
  @special.betainc(0.5 * d1, 0.5 * d2, z)
}

///|
/// Multiple Ordinary Least Squares (OLS) regression result.
#derive(Debug)
pub struct OlsResult {
  coefficients : Array[Double]
  std_errors : Array[Double]
  t_stats : Array[Double]
  r_squared : Double
  adj_r_squared : Double
  f_statistic : Double
  f_p_value : Double
  residual_std : Double
}

///|
/// Fits multiple linear regression `y = X * beta + eps` via a single SVD of `X`,
/// computing `beta`, `(X^T X)^+` diagonals (standard errors), t-statistics, R^2, adjusted R^2,
/// and overall F-test without forming `X^T X` or running a second SVD.
pub fn ols(
  x_design : @matrix.Matrix,
  y : Array[Double],
) -> OlsResult raise @numeric.NumericError {
  let n = x_design.rows()
  let p = x_design.cols()
  if y.length() != n || n <= p || p == 0 {
    raise @numeric.InvalidDimension(
      "stats::ols: requires n > p >= 1 and y.length() == n",
    )
  }
  let dec = @linalg.svd(x_design)
  let s_max = if dec.s.length() > 0 { dec.s.unsafe_get(0) } else { 0.0 }
  let cutoff = s_max * 1.0e-12
  // Compute u^T * y in row-major order over U (n x p)
  let u_raw = dec.u.raw_data()
  let u_cols = dec.u.cols()
  let uty = FixedArray::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let yi = y.unsafe_get(i)
    let u_off = i * u_cols
    for j = 0; j < p; j = j + 1 {
      uty.unsafe_set(j, uty.unsafe_get(j) + u_raw.unsafe_get(u_off + j) * yi)
    }
  }
  let inv_s = FixedArray::make(p, 0.0)
  let c_vec = FixedArray::make(p, 0.0)
  for k = 0; k < p; k = k + 1 {
    let sk = dec.s.unsafe_get(k)
    if sk > cutoff {
      let isv = 1.0 / sk
      inv_s.unsafe_set(k, isv)
      c_vec.unsafe_set(k, uty.unsafe_get(k) * isv)
    }
  }
  // beta = V * c = Vt^T * c, and diag((X^T X)^+)_j = sum_k (Vt[k, j] * inv_s[k])^2
  let vt_raw = dec.vt.raw_data()
  let beta = Array::make(p, 0.0)
  let xtx_inv_diag = FixedArray::make(p, 0.0)
  for k = 0; k < p; k = k + 1 {
    let ck = c_vec.unsafe_get(k)
    let is2 = inv_s.unsafe_get(k) * inv_s.unsafe_get(k)
    let vt_off = k * p
    for j = 0; j < p; j = j + 1 {
      let vkj = vt_raw.unsafe_get(vt_off + j)
      beta.unsafe_set(j, beta.unsafe_get(j) + vkj * ck)
      xtx_inv_diag.unsafe_set(j, xtx_inv_diag.unsafe_get(j) + vkj * vkj * is2)
    }
  }
  let y_hat = x_design.mat_vec(beta)
  let y_mean = mean(y)
  let mut ss_res = 0.0
  let mut ss_tot = 0.0
  for i = 0; i < n; i = i + 1 {
    let e = y[i] - y_hat[i]
    ss_res += e * e
    let d = y[i] - y_mean
    ss_tot += d * d
  }
  let dof_res = (n - p).to_double()
  let mse = ss_res / dof_res
  let r2 = if ss_tot > 1.0e-30 { 1.0 - ss_res / ss_tot } else { 1.0 }
  let adj_r2 = 1.0 - (1.0 - r2) * (n - 1).to_double() / dof_res
  let se = Array::makei(p, fn(j) {
    @cmp.maximum(0.0, mse * xtx_inv_diag.unsafe_get(j)).sqrt()
  })
  let t_stats = Array::makei(p, fn(j) {
    if se[j] > 1.0e-30 {
      beta[j] / se[j]
    } else {
      0.0
    }
  })
  let df_model = @cmp.maximum(1, p - 1).to_double()
  let f_stat = if ss_res > 1.0e-30 {
    (ss_tot - ss_res) / df_model / mse
  } else {
    1.0e30
  }
  let f_p = 1.0 - f_cdf(@cmp.maximum(0.0, f_stat), df_model, dof_res)
  {
    coefficients: beta,
    std_errors: se,
    t_stats,
    r_squared: r2,
    adj_r_squared: adj_r2,
    f_statistic: f_stat,
    f_p_value: f_p,
    residual_std: mse.sqrt(),
  }
}

///|
/// Non-parametric Mann-Whitney U two-sample rank-sum test (two-sided normal approximation).
pub fn mann_whitney_u(
  x : Array[Double],
  y : Array[Double],
) -> TestResult raise @numeric.NumericError {
  let n1 = x.length()
  let n2 = y.length()
  if n1 < 1 || n2 < 1 {
    raise @numeric.InvalidInput("mann_whitney_u: non-empty samples required")
  }
  let combined = x.copy()
  for v in y {
    combined.push(v)
  }
  let ranks = average_ranks(combined)
  let mut r1 = 0.0
  for i = 0; i < n1; i = i + 1 {
    r1 += ranks[i]
  }
  let f1 = n1.to_double()
  let f2 = n2.to_double()
  let u1 = r1 - 0.5 * f1 * (f1 + 1.0)
  let mean_u = 0.5 * f1 * f2
  let std_u = (f1 * f2 * (f1 + f2 + 1.0) / 12.0).sqrt()
  let z = if std_u > 1.0e-30 {
    ((u1 - mean_u).abs() - 0.5) / std_u
  } else {
    0.0
  }
  let p = 2.0 * (1.0 - normal_cdf(@cmp.maximum(0.0, z)))
  { statistic: u1, p_value: @numeric.clamp(p, 0.0, 1.0), dof: f1 + f2 - 2.0, }
}

///|
/// Two-sample Kolmogorov-Smirnov test comparing empirical CDFs of `x` and `y`.
pub fn ks_2samp(
  x : Array[Double],
  y : Array[Double],
) -> TestResult raise @numeric.NumericError {
  let n1 = x.length()
  let n2 = y.length()
  if n1 < 1 || n2 < 1 {
    raise @numeric.InvalidInput("ks_2samp: non-empty samples required")
  }
  let sx = x.copy()
  let sy = y.copy()
  sx.sort()
  sy.sort()
  let mut i = 0
  let mut j = 0
  let mut d_max = 0.0
  let f1 = n1.to_double()
  let f2 = n2.to_double()
  while i < n1 || j < n2 {
    let cur = if i < n1 && j < n2 {
      if sx[i] <= sy[j] {
        sx[i]
      } else {
        sy[j]
      }
    } else if i < n1 {
      sx[i]
    } else {
      sy[j]
    }
    while i < n1 && sx[i] == cur {
      i += 1
    }
    while j < n2 && sy[j] == cur {
      j += 1
    }
    let diff = (i.to_double() / f1 - j.to_double() / f2).abs()
    if diff > d_max {
      d_max = diff
    }
  }
  // Asymptotic Kolmogorov distribution survival function
  let en = (f1 * f2 / (f1 + f2)).sqrt()
  let lam = (en + 0.12 + 0.11 / en) * d_max
  let mut p = 0.0
  if lam > 0.0 {
    for k = 1; k <= 50; k = k + 1 {
      let fk = k.to_double()
      let term = @math.exp(-2.0 * fk * fk * lam * lam)
      p += if k % 2 == 1 { 2.0 * term } else { -2.0 * term }
      if term < 1.0e-14 {
        break
      }
    }
  } else {
    p = 1.0
  }
  { statistic: d_max, p_value: @numeric.clamp(p, 0.0, 1.0), dof: f1 + f2, }
}

///|
fn quantile_from_sorted(sorted : Array[Double], q : Double) -> Double {
  let n = sorted.length()
  let pos = q * (n - 1).to_double()
  let lo = @math.floor(pos).to_int()
  let hi = @cmp.minimum(n - 1, lo + 1)
  let frac = pos - lo.to_double()
  sorted.unsafe_get(lo) + frac * (sorted.unsafe_get(hi) - sorted.unsafe_get(lo))
}

///|
/// 1D Gaussian Kernel Density Estimation (KDE) with Silverman's automatic bandwidth rule.
/// Uses an exact multiplicative Gaussian recurrence (`O(N)` `exp` calls total instead of `O(NM)`)
/// on uniformly spaced grids and a 4-way unrolled `[x - 8.5*bw, x + 8.5*bw]` sorted-window
/// evaluator with monotonic pointer tracking for arbitrary non-uniform query points.
pub fn kde_1d(
  samples : Array[Double],
  eval_xs : Array[Double],
  bandwidth? : Double,
) -> Array[Double] raise @numeric.NumericError {
  let n = samples.length()
  if n < 2 {
    raise @numeric.InvalidInput("kde_1d: requires at least 2 samples")
  }
  let m = eval_xs.length()
  let out = Array::make(m, 0.0)
  if m == 0 {
    return out
  }
  let mut sorted_opt : Array[Double]? = None
  let bw = match bandwidth {
    Some(h) =>
      if h <= 0.0 {
        raise @numeric.OutOfRange("kde_1d: bandwidth must be > 0")
      } else {
        h
      }
    None => {
      let sorted = samples.copy()
      sorted.sort()
      sorted_opt = Some(sorted)
      let sd = std_dev(samples)
      let iqr = quantile_from_sorted(sorted, 0.75) -
        quantile_from_sorted(sorted, 0.25)
      let scale = if iqr > 0.0 { @cmp.minimum(sd, iqr / 1.34) } else { sd }
      @cmp.maximum(1.0e-6, 0.9 * scale * @math.pow(n.to_double(), -0.2))
    }
  }
  let inv_bw = 1.0 / bw
  let half_inv_bw2 = -0.5 * inv_bw * inv_bw
  let radius = 8.5 * bw
  let norm = inv_bw / (n.to_double() * @numeric.SQRT_2 * @numeric.SQRT_PI)

  // Guard non-finite inputs with exact direct fallback so NaN/Inf propagate accurately
  let mut all_finite = true
  for j = 0; j < n; j = j + 1 {
    if !@numeric.is_finite(samples.unsafe_get(j)) {
      all_finite = false
      break
    }
  }
  if all_finite {
    for i = 0; i < m; i = i + 1 {
      if !@numeric.is_finite(eval_xs.unsafe_get(i)) {
        all_finite = false
        break
      }
    }
  }
  if !all_finite {
    for i = 0; i < m; i = i + 1 {
      let x = eval_xs.unsafe_get(i)
      let mut acc = 0.0
      for j = 0; j < n; j = j + 1 {
        let d = x - samples.unsafe_get(j)
        acc += @math.exp(half_inv_bw2 * d * d)
      }
      out.unsafe_set(i, acc * norm)
    }
    return out
  }

  // Fast path: check if eval_xs is a uniform ascending grid with moderate step ratio dx / bw
  let mut is_uniform = false
  let mut x0 = 0.0
  let mut dx = 0.0
  if m >= 3 {
    x0 = eval_xs.unsafe_get(0)
    let x_last = eval_xs.unsafe_get(m - 1)
    dx = (x_last - x0) / (m - 1).to_double()
    let ratio = dx * inv_bw
    if @numeric.is_finite(dx) && ratio >= 0.02 && ratio <= 2.0 {
      let tol_u = 1.0e-11 * @cmp.minimum(dx, bw)
      is_uniform = true
      for i = 1; i < m - 1; i = i + 1 {
        let diff = (eval_xs.unsafe_get(i) - (x0 + i.to_double() * dx)).abs()
        if !@numeric.is_finite(diff) || diff > tol_u {
          is_uniform = false
          break
        }
      }
    }
  }
  if is_uniform {
    // Exact Gaussian recurrence: f(delta + (k+1)*dx) = f(delta + k*dx) * r_k, r_{k+1} = r_k * c2
    let x_last = eval_xs.unsafe_get(m - 1)
    let inv_dx = 1.0 / dx
    let c2 = @math.exp(2.0 * half_inv_bw2 * dx * dx)
    let acc = FixedArray::make(m, 0.0)
    for j = 0; j < n; j = j + 1 {
      let sj = samples.unsafe_get(j)
      let lo_x = sj - radius
      let hi_x = sj + radius
      if hi_x < x0 || lo_x > x_last {
        continue
      }
      let mut i_lo = @math.ceil((lo_x - x0) * inv_dx).to_int()
      if i_lo < 0 {
        i_lo = 0
      }
      let mut i_hi = @math.floor((hi_x - x0) * inv_dx).to_int()
      if i_hi >= m {
        i_hi = m - 1
      }
      if i_lo > i_hi {
        continue
      }
      let mut i0 = @math.floor((sj - x0) * inv_dx + 0.5).to_int()
      if i0 < i_lo {
        i0 = i_lo
      } else if i0 > i_hi {
        i0 = i_hi
      }
      let delta = x0 + i0.to_double() * dx - sj
      let g0 = @math.exp(half_inv_bw2 * delta * delta)
      acc.unsafe_set(i0, acc.unsafe_get(i0) + g0)
      if i0 < i_hi && i0 > i_lo {
        let r_right = @math.exp(half_inv_bw2 * (2.0 * delta + dx) * dx)
        let mut g = g0
        let mut r = r_right
        for i = i0 + 1; i <= i_hi; i = i + 1 {
          g *= r
          acc.unsafe_set(i, acc.unsafe_get(i) + g)
          r *= c2
        }
        g = g0
        r = c2 / r_right
        for i = i0 - 1; i >= i_lo; i = i - 1 {
          g *= r
          acc.unsafe_set(i, acc.unsafe_get(i) + g)
          r *= c2
        }
      } else if i0 < i_hi {
        let mut r = @math.exp(half_inv_bw2 * (2.0 * delta + dx) * dx)
        let mut g = g0
        for i = i0 + 1; i <= i_hi; i = i + 1 {
          g *= r
          acc.unsafe_set(i, acc.unsafe_get(i) + g)
          r *= c2
        }
      } else if i0 > i_lo {
        let mut r = @math.exp(half_inv_bw2 * (-2.0 * delta + dx) * dx)
        let mut g = g0
        for i = i0 - 1; i >= i_lo; i = i - 1 {
          g *= r
          acc.unsafe_set(i, acc.unsafe_get(i) + g)
          r *= c2
        }
      }
    }
    for i = 0; i < m; i = i + 1 {
      out.unsafe_set(i, acc.unsafe_get(i) * norm)
    }
    return out
  }

  // General non-uniform path: sorted cutoff window + monotonic pointer tracking + 4-way unroll
  let sorted = match sorted_opt {
    Some(s) => s
    None => {
      let s = samples.copy()
      s.sort()
      s
    }
  }
  let s_flat = FixedArray::makei(n, fn(i) { sorted.unsafe_get(i) })
  let s_min = s_flat.unsafe_get(0)
  let s_max = s_flat.unsafe_get(n - 1)
  let mut prev_x = -1.0 / 0.0
  let mut lo_hint = 0
  let mut hi_hint = 0
  for i = 0; i < m; i = i + 1 {
    let x = eval_xs.unsafe_get(i)
    let lo_val = x - radius
    let hi_val = x + radius
    if lo_val > s_max || hi_val < s_min {
      continue
    }
    let mut lo = 0
    let mut hi_end = 0
    if x >= prev_x {
      lo = lo_hint
      while lo < n && s_flat.unsafe_get(lo) < lo_val {
        lo += 1
      }
      hi_end = if hi_hint > lo { hi_hint } else { lo }
      while hi_end < n && s_flat.unsafe_get(hi_end) <= hi_val {
        hi_end += 1
      }
    } else {
      let mut l = 0
      let mut r = n
      while l < r {
        let mid = (l + r) >> 1
        if s_flat.unsafe_get(mid) < lo_val {
          l = mid + 1
        } else {
          r = mid
        }
      }
      lo = l
      let mut l2 = lo
      let mut r2 = n
      while l2 < r2 {
        let mid = (l2 + r2) >> 1
        if s_flat.unsafe_get(mid) <= hi_val {
          l2 = mid + 1
        } else {
          r2 = mid
        }
      }
      hi_end = l2
    }
    prev_x = x
    lo_hint = lo
    hi_hint = hi_end
    let mut acc0 = 0.0
    let mut acc1 = 0.0
    let mut acc2 = 0.0
    let mut acc3 = 0.0
    let mut j = lo
    let lim4 = hi_end - 3
    while j < lim4 {
      let d0 = x - s_flat.unsafe_get(j)
      let d1 = x - s_flat.unsafe_get(j + 1)
      let d2 = x - s_flat.unsafe_get(j + 2)
      let d3 = x - s_flat.unsafe_get(j + 3)
      acc0 += @math.exp(half_inv_bw2 * d0 * d0)
      acc1 += @math.exp(half_inv_bw2 * d1 * d1)
      acc2 += @math.exp(half_inv_bw2 * d2 * d2)
      acc3 += @math.exp(half_inv_bw2 * d3 * d3)
      j += 4
    }
    let mut acc = acc0 + acc1 + (acc2 + acc3)
    while j < hi_end {
      let d = x - s_flat.unsafe_get(j)
      acc += @math.exp(half_inv_bw2 * d * d)
      j += 1
    }
    out.unsafe_set(i, acc * norm)
  }
  out
}
