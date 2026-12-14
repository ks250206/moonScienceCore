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
    if xs[a] < xs[b] { -1 } else if xs[a] > xs[b] { 1 } else { 0 }
  })
  let ranks = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    let mut j = i + 1
    while j < n && xs[order[j]] == xs[order[i]] {
      j += 1
    }
    let avg = 0.5 * ((i + 1) + j).to_double()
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
    raise @numeric.InvalidDimension("stats::spearman_r: equal lengths >= 2 required")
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
  let z = (d1 * x) / (d1 * x + d2)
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
/// Fits multiple linear regression `y = X * beta + eps` via SVD least squares,
/// computing standard errors, t-statistics, R^2, adjusted R^2, and overall F-test.
pub fn ols(
  x_design : @matrix.Matrix,
  y : Array[Double],
) -> OlsResult raise @numeric.NumericError {
  let n = x_design.rows()
  let p = x_design.cols()
  if y.length() != n || n <= p || p == 0 {
    raise @numeric.InvalidDimension("stats::ols: requires n > p >= 1 and y.length() == n")
  }
  let ls = @linalg.lstsq(x_design, y)
  let beta = ls.x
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
  let xtx_inv = @linalg.pinv(x_design.transpose().mat_mul(x_design))
  let se = Array::makei(p, fn(j) {
    @cmp.maximum(0.0, mse * xtx_inv.unsafe_get(j, j)).sqrt()
  })
  let t_stats = Array::makei(p, fn(j) {
    if se[j] > 1.0e-30 { beta[j] / se[j] } else { 0.0 }
  })
  let df_model = @cmp.maximum(1, p - 1).to_double()
  let f_stat = if ss_res > 1.0e-30 {
    ((ss_tot - ss_res) / df_model) / mse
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
  for v in y { combined.push(v) }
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
  { statistic: u1, p_value: @numeric.clamp(p, 0.0, 1.0), dof: f1 + f2 - 2.0 }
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
      if sx[i] <= sy[j] { sx[i] } else { sy[j] }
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
  { statistic: d_max, p_value: @numeric.clamp(p, 0.0, 1.0), dof: f1 + f2 }
}

///|
/// 1D Gaussian Kernel Density Estimation (KDE) with Silverman's automatic bandwidth rule.
pub fn kde_1d(
  samples : Array[Double],
  eval_xs : Array[Double],
  bandwidth? : Double,
) -> Array[Double] raise @numeric.NumericError {
  let n = samples.length()
  if n < 2 {
    raise @numeric.InvalidInput("kde_1d: requires at least 2 samples")
  }
  let bw = match bandwidth {
    Some(h) =>
      if h <= 0.0 {
        raise @numeric.OutOfRange("kde_1d: bandwidth must be > 0")
      } else {
        h
      }
    None => {
      let sd = std_dev(samples)
      let iqr = quantile(samples, 0.75) - quantile(samples, 0.25)
      let scale = if iqr > 0.0 { @cmp.minimum(sd, iqr / 1.34) } else { sd }
      @cmp.maximum(1.0e-6, 0.9 * scale * @math.pow(n.to_double(), -0.2))
    }
  }
  let inv_bw = 1.0 / bw
  let norm = inv_bw / (n.to_double() * @numeric.SQRT_2 * @numeric.SQRT_PI)
  Array::makei(eval_xs.length(), fn(i) {
    let x = eval_xs[i]
    let mut acc = 0.0
    for s in samples {
      let z = (x - s) * inv_bw
      acc += @math.exp(-0.5 * z * z)
    }
    acc * norm
  })
}
