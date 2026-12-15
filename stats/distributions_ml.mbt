///|
/// Additional probability distributions (Gamma, Beta, Weibull, LogNormal, Poisson, Binomial),
/// regularized linear regression (Ridge, Lasso, ElasticNet), Partial Least Squares (PLS),
/// and clustering / mixture modeling (K-Means++, DBSCAN, Gaussian Mixture Models).

///|
/// Gamma distribution PDF with shape `k > 0` and scale `theta > 0`.
pub fn gamma_pdf(
  x : Double,
  shape : Double,
  scale~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if shape <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("gamma_pdf: shape and scale must be > 0")
  }
  if x < 0.0 {
    return 0.0
  }
  if x == 0.0 {
    return if shape < 1.0 {
      1.0 / 0.0
    } else if shape == 1.0 {
      1.0 / scale
    } else {
      0.0
    }
  }
  let log_p = (shape - 1.0) * @math.ln(x) -
    x / scale -
    shape * @math.ln(scale) -
    @special.lgamma(shape)
  @math.exp(log_p)
}

///|
/// Gamma distribution CDF `P(X <= x)` with shape `k > 0` and scale `theta > 0`.
pub fn gamma_cdf(
  x : Double,
  shape : Double,
  scale~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if shape <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("gamma_cdf: shape and scale must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  @special.gammainc(shape, x / scale)
}

///|
/// Gamma distribution quantile (PPF) via monotone bracketed Newton-bisection.
pub fn gamma_ppf(
  p : Double,
  shape : Double,
  scale~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if shape <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("gamma_ppf: shape and scale must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("gamma_ppf: p must be in [0, 1]")
  }
  if p == 0.0 {
    return 0.0
  }
  if p == 1.0 {
    return 1.0 / 0.0
  }
  let mut lo = 0.0
  let mut hi = @cmp.maximum(1.0, shape * scale)
  while gamma_cdf(hi, shape, scale~) < p {
    lo = hi
    hi *= 2.0
  }
  let mut x = 0.5 * (lo + hi)
  let rel_f_tol = 1.0e-14 * @cmp.minimum(p, 1.0 - p)
  for _it = 0; _it < 80; _it = _it + 1 {
    let f = gamma_cdf(x, shape, scale~) - p
    if f.abs() <= rel_f_tol {
      break
    }
    if f < 0.0 {
      lo = x
    } else {
      hi = x
    }
    let fp = gamma_pdf(x, shape, scale~)
    let cand = if fp > 1.0e-300 { x - f / fp } else { 0.5 * (lo + hi) }
    x = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
    if hi - lo <= 1.0e-13 * @cmp.maximum(1.0e-300, x) {
      break
    }
  }
  x
}

///|
/// Beta distribution PDF on `[0, 1]` with `a > 0`, `b > 0`.
pub fn beta_pdf(
  x : Double,
  a : Double,
  b : Double,
) -> Double raise @numeric.NumericError {
  if a <= 0.0 || b <= 0.0 {
    raise @numeric.OutOfRange("beta_pdf: a and b must be > 0")
  }
  if x <= 0.0 || x >= 1.0 {
    return 0.0
  }
  let log_b = @special.lgamma(a) + @special.lgamma(b) - @special.lgamma(a + b)
  @math.exp((a - 1.0) * @math.ln(x) + (b - 1.0) * @math.ln(1.0 - x) - log_b)
}

///|
/// Beta distribution CDF `I_x(a, b)` on `[0, 1]`.
pub fn beta_cdf(
  x : Double,
  a : Double,
  b : Double,
) -> Double raise @numeric.NumericError {
  if a <= 0.0 || b <= 0.0 {
    raise @numeric.OutOfRange("beta_cdf: a and b must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  if x >= 1.0 {
    return 1.0
  }
  @special.betainc(a, b, x)
}

///|
/// Beta distribution quantile (PPF) via safeguarded Newton-bisection.
pub fn beta_ppf(
  p : Double,
  a : Double,
  b : Double,
) -> Double raise @numeric.NumericError {
  if a <= 0.0 || b <= 0.0 {
    raise @numeric.OutOfRange("beta_ppf: a and b must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("beta_ppf: p must be in [0, 1]")
  }
  if p == 0.0 {
    return 0.0
  }
  if p == 1.0 {
    return 1.0
  }
  let mut lo = 0.0
  let mut hi = 1.0
  let mut x = a / (a + b)
  let rel_f_tol = 1.0e-14 * @cmp.minimum(p, 1.0 - p)
  for _it = 0; _it < 80; _it = _it + 1 {
    let f = beta_cdf(x, a, b) - p
    if f.abs() <= rel_f_tol {
      break
    }
    if f < 0.0 {
      lo = x
    } else {
      hi = x
    }
    let fp = beta_pdf(x, a, b)
    let cand = if fp > 1.0e-300 { x - f / fp } else { 0.5 * (lo + hi) }
    x = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
    if hi - lo <= 1.0e-13 * @cmp.maximum(1.0e-300, @cmp.minimum(x, 1.0 - x)) {
      break
    }
  }
  x
}

///|
/// Weibull distribution PDF (shape `c > 0`, scale `scale > 0`) for materials fracture & reliability.
pub fn weibull_pdf(
  x : Double,
  c : Double,
  scale~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if c <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("weibull_pdf: c and scale must be > 0")
  }
  if x < 0.0 {
    return 0.0
  }
  if x == 0.0 {
    return if c < 1.0 {
      1.0 / 0.0
    } else if c == 1.0 {
      1.0 / scale
    } else {
      0.0
    }
  }
  let u = x / scale
  c / scale * @math.pow(u, c - 1.0) * @math.exp(-@math.pow(u, c))
}

///|
/// Weibull distribution CDF `1 - exp(-(x / scale)^c)`.
pub fn weibull_cdf(
  x : Double,
  c : Double,
  scale~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if c <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("weibull_cdf: c and scale must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  -@math.expm1(-@math.pow(x / scale, c))
}

///|
/// Weibull distribution quantile `scale * (-ln(1 - p))^(1/c)`.
pub fn weibull_ppf(
  p : Double,
  c : Double,
  scale~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if c <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("weibull_ppf: c and scale must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("weibull_ppf: p must be in [0, 1]")
  }
  if p == 0.0 {
    return 0.0
  }
  if p == 1.0 {
    return 1.0 / 0.0
  }
  scale * @math.pow(-@math.ln_1p(-p), 1.0 / c)
}

///|
/// Log-normal distribution PDF (`ln(X) ~ N(mu, sigma^2)`).
pub fn lognormal_pdf(
  x : Double,
  mu~ : Double = 0.0,
  sigma~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("lognormal_pdf: sigma must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  let z = (@math.ln(x) - mu) / sigma
  @math.exp(-0.5 * z * z) / (x * sigma * @numeric.SQRT_2 * @numeric.SQRT_PI)
}

///|
/// Log-normal distribution CDF.
pub fn lognormal_cdf(
  x : Double,
  mu~ : Double = 0.0,
  sigma~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("lognormal_cdf: sigma must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  normal_cdf(@math.ln(x), mu~, sigma~)
}

///|
/// Log-normal distribution quantile.
pub fn lognormal_ppf(
  p : Double,
  mu~ : Double = 0.0,
  sigma~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("lognormal_ppf: sigma must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("lognormal_ppf: p must be in [0, 1]")
  }
  if p == 0.0 {
    return 0.0
  }
  if p == 1.0 {
    return 1.0 / 0.0
  }
  @math.exp(normal_ppf(p, mu~, sigma~))
}

///|
/// Poisson PMF `P(X = k) = lambda^k * exp(-lambda) / k!`.
pub fn poisson_pmf(
  k : Int32,
  lam : Double,
) -> Double raise @numeric.NumericError {
  if lam < 0.0 {
    raise @numeric.OutOfRange("poisson_pmf: lam must be >= 0")
  }
  if k < 0 {
    return 0.0
  }
  if lam == 0.0 {
    return if k == 0 { 1.0 } else { 0.0 }
  }
  @math.exp(k.to_double() * @math.ln(lam) - lam - @special.ln_factorial(k))
}

///|
/// Poisson CDF `P(X <= k) = Q(k + 1, lambda)` via regularized upper incomplete gamma.
pub fn poisson_cdf(
  k : Int32,
  lam : Double,
) -> Double raise @numeric.NumericError {
  if lam < 0.0 {
    raise @numeric.OutOfRange("poisson_cdf: lam must be >= 0")
  }
  if k < 0 {
    return 0.0
  }
  if lam == 0.0 {
    return 1.0
  }
  @special.gammaincc((k + 1).to_double(), lam)
}

///|
/// Binomial PMF `C(n, k) * p^k * (1 - p)^(n - k)`.
pub fn binomial_pmf(
  k : Int32,
  n : Int32,
  p : Double,
) -> Double raise @numeric.NumericError {
  if n < 0 || p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("binomial_pmf: requires n >= 0 and p in [0, 1]")
  }
  if k < 0 || k > n {
    return 0.0
  }
  if p == 0.0 {
    return if k == 0 { 1.0 } else { 0.0 }
  }
  if p == 1.0 {
    return if k == n { 1.0 } else { 0.0 }
  }
  let log_c = @special.ln_factorial(n) -
    @special.ln_factorial(k) -
    @special.ln_factorial(n - k)
  @math.exp(
    log_c +
    k.to_double() * @math.ln(p) +
    (n - k).to_double() * @math.ln(1.0 - p),
  )
}

///|
/// Binomial CDF `P(X <= k) = I_{1 - p}(n - k, k + 1)`.
pub fn binomial_cdf(
  k : Int32,
  n : Int32,
  p : Double,
) -> Double raise @numeric.NumericError {
  if n < 0 || p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("binomial_cdf: requires n >= 0 and p in [0, 1]")
  }
  if k < 0 {
    return 0.0
  }
  if k >= n {
    return 1.0
  }
  if p == 0.0 {
    return 1.0
  }
  if p == 1.0 {
    return 0.0
  }
  @special.betainc((n - k).to_double(), (k + 1).to_double(), 1.0 - p)
}

///|
/// Result of regularized linear regression (`ridge`, `lasso`, `elastic_net`).
#derive(Debug)
pub struct RegularizedRegressionResult {
  coefficients : Array[Double]
  intercept : Double
  r_squared : Double
  n_iter : Int32
}

///|
/// Predicts responses `X * coefficients + intercept` for new feature rows `x`.
pub fn RegularizedRegressionResult::predict(
  self : RegularizedRegressionResult,
  x : @matrix.Matrix,
) -> Array[Double] raise @numeric.NumericError {
  if x.cols() != self.coefficients.length() {
    raise @numeric.InvalidDimension(
      "RegularizedRegressionResult::predict: feature count mismatch",
    )
  }
  let n = x.rows()
  let p = x.cols()
  Array::makei(n, fn(i) {
    let mut s = self.intercept
    for j = 0; j < p; j = j + 1 {
      s += x.unsafe_get(i, j) * self.coefficients[j]
    }
    s
  })
}

///|
fn center_xy(
  x : @matrix.Matrix,
  y : Array[Double],
  fit_intercept : Bool,
) -> (@matrix.Matrix, Array[Double], Array[Double], Double) raise @numeric.NumericError {
  let n = x.rows()
  let p = x.cols()
  if n == 0 || p == 0 || y.length() != n {
    raise @numeric.InvalidDimension("regression: X and y dimension mismatch")
  }
  let x_mean = Array::make(p, 0.0)
  let mut y_mean = 0.0
  if fit_intercept {
    for i = 0; i < n; i = i + 1 {
      y_mean += y[i]
      for j = 0; j < p; j = j + 1 {
        x_mean[j] = x_mean[j] + x.unsafe_get(i, j)
      }
    }
    let inv_n = 1.0 / n.to_double()
    y_mean *= inv_n
    for j = 0; j < p; j = j + 1 {
      x_mean[j] = x_mean[j] * inv_n
    }
  }
  let xc = @matrix.Matrix::zeros(n, p)
  let yc = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    yc[i] = y[i] - y_mean
    for j = 0; j < p; j = j + 1 {
      xc.unsafe_set(i, j, x.unsafe_get(i, j) - x_mean[j])
    }
  }
  (xc, yc, x_mean, y_mean)
}

///|
fn compute_r2(
  x : @matrix.Matrix,
  y : Array[Double],
  coef : Array[Double],
  intercept : Double,
) -> Double {
  let n = y.length()
  let p = coef.length()
  let mut ym = 0.0
  for yi in y {
    ym += yi
  }
  ym /= n.to_double()
  let mut ss_tot = 0.0
  let mut ss_res = 0.0
  for i = 0; i < n; i = i + 1 {
    let mut pred = intercept
    for j = 0; j < p; j = j + 1 {
      pred += x.unsafe_get(i, j) * coef[j]
    }
    let dr = y[i] - pred
    let dt = y[i] - ym
    ss_res += dr * dr
    ss_tot += dt * dt
  }
  if ss_tot > 1.0e-30 {
    1.0 - ss_res / ss_tot
  } else {
    1.0
  }
}

///|
/// L2-regularized Ridge regression minimizing `||X w + b - y||_2^2 + alpha * ||w||_2^2`.
pub fn ridge(
  x : @matrix.Matrix,
  y : Array[Double],
  alpha : Double,
  fit_intercept~ : Bool = true,
) -> RegularizedRegressionResult raise @numeric.NumericError {
  if alpha < 0.0 {
    raise @numeric.OutOfRange("ridge: alpha must be >= 0")
  }
  let (xc, yc, x_mean, y_mean) = center_xy(x, y, fit_intercept)
  let p = xc.cols()
  let n = xc.rows()
  // Solve (X_c^T X_c + alpha I) w = X_c^T y_c with row-major sequential accumulation
  let xtx = @matrix.Matrix::zeros(p, p)
  let xtx_raw = xtx.raw_data()
  let xc_raw = xc.raw_data()
  let xty = Array::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row_off = i * p
    let yi = yc.unsafe_get(i)
    for j = 0; j < p; j = j + 1 {
      let xij = xc_raw.unsafe_get(row_off + j)
      xty.unsafe_set(j, xty.unsafe_get(j) + xij * yi)
      let xtx_row = j * p
      for k = j; k < p; k = k + 1 {
        xtx_raw.unsafe_set(
          xtx_row + k,
          xtx_raw.unsafe_get(xtx_row + k) + xij * xc_raw.unsafe_get(row_off + k),
        )
      }
    }
  }
  for j = 0; j < p; j = j + 1 {
    let xtx_row = j * p
    xtx_raw.unsafe_set(xtx_row + j, xtx_raw.unsafe_get(xtx_row + j) + alpha)
    for k = j + 1; k < p; k = k + 1 {
      xtx_raw.unsafe_set(k * p + j, xtx_raw.unsafe_get(xtx_row + k))
    }
  }
  let coef = @linalg.solve(xtx, xty)
  let mut intercept = y_mean
  if fit_intercept {
    for j = 0; j < p; j = j + 1 {
      intercept -= x_mean[j] * coef[j]
    }
  } else {
    intercept = 0.0
  }
  {
    coefficients: coef,
    intercept,
    r_squared: compute_r2(x, y, coef, intercept),
    n_iter: 1,
  }
}

///|
fn soft_threshold(z : Double, thresh : Double) -> Double {
  if z > thresh {
    z - thresh
  } else if z < -thresh {
    z + thresh
  } else {
    0.0
  }
}

///|
/// Elastic Net regression minimizing:
/// `(1 / (2n)) * ||X w + b - y||_2^2 + alpha * l1_ratio * ||w||_1 + 0.5 * alpha * (1 - l1_ratio) * ||w||_2^2`
/// via cyclic coordinate descent on column-major `FixedArray` with active-set inner sweeps
/// (matches scikit-learn's `ElasticNet`).
pub fn elastic_net(
  x : @matrix.Matrix,
  y : Array[Double],
  alpha : Double,
  l1_ratio~ : Double = 0.5,
  fit_intercept~ : Bool = true,
  tol~ : Double = 1.0e-8,
  max_iter~ : Int32 = 2000,
) -> RegularizedRegressionResult raise @numeric.NumericError {
  if alpha < 0.0 || l1_ratio < 0.0 || l1_ratio > 1.0 {
    raise @numeric.OutOfRange(
      "elastic_net: requires alpha >= 0 and l1_ratio in [0, 1]",
    )
  }
  let (xc, yc, x_mean, y_mean) = center_xy(x, y, fit_intercept)
  let n = xc.rows()
  let p = xc.cols()
  let nf = n.to_double()
  let l1 = alpha * l1_ratio * nf
  let l2 = alpha * (1.0 - l1_ratio) * nf
  // Transpose xc once into contiguous column-major FixedArray and compute col_norm2
  let xc_raw = xc.raw_data()
  let xt = FixedArray::make(p * n, 0.0)
  let col_norm2 = FixedArray::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row_off = i * p
    for j = 0; j < p; j = j + 1 {
      let v = xc_raw.unsafe_get(row_off + j)
      xt.unsafe_set(j * n + i, v)
      col_norm2.unsafe_set(j, col_norm2.unsafe_get(j) + v * v)
    }
  }
  let w = Array::make(p, 0.0)
  let r = FixedArray::makei(n, fn(i) { yc.unsafe_get(i) })
  let active = FixedArray::make(p, 0)
  let in_active = FixedArray::make(p, false)
  let mut n_active = 0
  let mut n_iter = 0

  while n_iter < max_iter {
    // Full sweep over all p features (KKT check & active set discovery)
    n_iter += 1
    let mut max_delta = 0.0
    for j = 0; j < p; j = j + 1 {
      let cn2 = col_norm2.unsafe_get(j)
      let denom = cn2 + l2
      if denom <= 1.0e-30 {
        continue
      }
      let w_old = w.unsafe_get(j)
      let col_off = j * n
      let mut dot_xr = 0.0
      for i = 0; i < n; i = i + 1 {
        dot_xr += xt.unsafe_get(col_off + i) * r.unsafe_get(i)
      }
      let rho = dot_xr + cn2 * w_old
      let w_new = soft_threshold(rho, l1) / denom
      let dw = w_new - w_old
      if dw != 0.0 {
        w.unsafe_set(j, w_new)
        for i = 0; i < n; i = i + 1 {
          r.unsafe_set(i, r.unsafe_get(i) - xt.unsafe_get(col_off + i) * dw)
        }
        let ad = dw.abs()
        if ad > max_delta {
          max_delta = ad
        }
      }
      if w_new != 0.0 && !in_active.unsafe_get(j) {
        in_active.unsafe_set(j, true)
        active.unsafe_set(n_active, j)
        n_active += 1
      }
    }
    if max_delta <= tol {
      break
    }
    // Active-set inner loop over nonzero weights until active set converges
    if n_active > 0 && n_active < p {
      while n_iter < max_iter {
        n_iter += 1
        let mut act_delta = 0.0
        for ai = 0; ai < n_active; ai = ai + 1 {
          let j = active.unsafe_get(ai)
          let cn2 = col_norm2.unsafe_get(j)
          let denom = cn2 + l2
          if denom <= 1.0e-30 {
            continue
          }
          let w_old = w.unsafe_get(j)
          let col_off = j * n
          let mut dot_xr = 0.0
          for i = 0; i < n; i = i + 1 {
            dot_xr += xt.unsafe_get(col_off + i) * r.unsafe_get(i)
          }
          let rho = dot_xr + cn2 * w_old
          let w_new = soft_threshold(rho, l1) / denom
          let dw = w_new - w_old
          if dw != 0.0 {
            w.unsafe_set(j, w_new)
            for i = 0; i < n; i = i + 1 {
              r.unsafe_set(i, r.unsafe_get(i) - xt.unsafe_get(col_off + i) * dw)
            }
            let ad = dw.abs()
            if ad > act_delta {
              act_delta = ad
            }
          }
        }
        if act_delta <= tol {
          break
        }
      }
    }
  }
  let mut intercept = y_mean
  if fit_intercept {
    for j = 0; j < p; j = j + 1 {
      intercept -= x_mean[j] * w[j]
    }
  } else {
    intercept = 0.0
  }
  {
    coefficients: w,
    intercept,
    r_squared: compute_r2(x, y, w, intercept),
    n_iter,
  }
}

///|
/// L1-regularized Lasso regression (`elastic_net` with `l1_ratio = 1.0`).
pub fn lasso(
  x : @matrix.Matrix,
  y : Array[Double],
  alpha : Double,
  fit_intercept~ : Bool = true,
  tol~ : Double = 1.0e-8,
  max_iter~ : Int32 = 2000,
) -> RegularizedRegressionResult raise @numeric.NumericError {
  elastic_net(x, y, alpha, l1_ratio=1.0, fit_intercept~, tol~, max_iter~)
}

///|
/// Result of Partial Least Squares (PLS1 / NIPALS) chemometric regression.
#derive(Debug)
pub struct PlsResult {
  coefficients : Array[Double]
  intercept : Double
  x_scores : @matrix.Matrix
  x_loadings : @matrix.Matrix
  x_weights : @matrix.Matrix
  y_loadings : Array[Double]
  r_squared : Double
}

///|
/// Predicts responses `X * coefficients + intercept` for new spectra/feature rows `x`.
pub fn PlsResult::predict(
  self : PlsResult,
  x : @matrix.Matrix,
) -> Array[Double] raise @numeric.NumericError {
  if x.cols() != self.coefficients.length() {
    raise @numeric.InvalidDimension(
      "PlsResult::predict: feature count mismatch",
    )
  }
  let n = x.rows()
  let p = x.cols()
  Array::makei(n, fn(i) {
    let mut s = self.intercept
    for j = 0; j < p; j = j + 1 {
      s += x.unsafe_get(i, j) * self.coefficients[j]
    }
    s
  })
}

///|
/// Partial Least Squares (PLS1 via NIPALS) regression for high-dimensional collinear spectral data.
pub fn pls_regression(
  x : @matrix.Matrix,
  y : Array[Double],
  n_components : Int32,
) -> PlsResult raise @numeric.NumericError {
  let n = x.rows()
  let p = x.cols()
  if n == 0 || p == 0 || y.length() != n {
    raise @numeric.InvalidDimension(
      "pls_regression: X and y dimension mismatch",
    )
  }
  if n_components <= 0 || n_components > @cmp.minimum(n, p) {
    raise @numeric.InvalidInput(
      "pls_regression: n_components must be in 1..min(n, p)",
    )
  }
  let (e_mat, f_vec, x_mean, y_mean) = center_xy(x, y, true)
  let e_raw = e_mat.raw_data()
  let t_mat = @matrix.Matrix::zeros(n, n_components)
  let p_mat = @matrix.Matrix::zeros(p, n_components)
  let w_mat = @matrix.Matrix::zeros(p, n_components)
  let q_vec = Array::make(n_components, 0.0)
  let w = FixedArray::make(p, 0.0)
  let t = FixedArray::make(n, 0.0)
  let p_a = FixedArray::make(p, 0.0)
  let mut init_wn = 0.0
  let mut actual_k = 0
  for a = 0; a < n_components; a = a + 1 {
    // w = E^T f / ||E^T f|| (row-major sequential traversal)
    for j = 0; j < p; j = j + 1 {
      w.unsafe_set(j, 0.0)
    }
    for i = 0; i < n; i = i + 1 {
      let fi = f_vec.unsafe_get(i)
      let row_off = i * p
      for j = 0; j < p; j = j + 1 {
        w.unsafe_set(j, w.unsafe_get(j) + e_raw.unsafe_get(row_off + j) * fi)
      }
    }
    let mut wn2 = 0.0
    for j = 0; j < p; j = j + 1 {
      let wj = w.unsafe_get(j)
      wn2 += wj * wj
    }
    let wn = wn2.sqrt()
    if a == 0 {
      init_wn = wn
    }
    if wn == 0.0 || wn <= 1.0e-14 * init_wn {
      break
    }
    let inv_wn = 1.0 / wn
    for j = 0; j < p; j = j + 1 {
      let wj = w.unsafe_get(j) * inv_wn
      w.unsafe_set(j, wj)
      w_mat.unsafe_set(j, a, wj)
    }
    // t = E w
    let mut tt = 0.0
    for i = 0; i < n; i = i + 1 {
      let row_off = i * p
      let mut s = 0.0
      for j = 0; j < p; j = j + 1 {
        s += e_raw.unsafe_get(row_off + j) * w.unsafe_get(j)
      }
      t.unsafe_set(i, s)
      t_mat.unsafe_set(i, a, s)
      tt += s * s
    }
    if tt == 0.0 {
      break
    }
    // p_a = E^T t / (t^T t), q_a = f^T t / (t^T t) (row-major sequential traversal)
    let inv_tt = 1.0 / tt
    for j = 0; j < p; j = j + 1 {
      p_a.unsafe_set(j, 0.0)
    }
    let mut ft = 0.0
    for i = 0; i < n; i = i + 1 {
      let ti = t.unsafe_get(i)
      ft += f_vec.unsafe_get(i) * ti
      let row_off = i * p
      for j = 0; j < p; j = j + 1 {
        p_a.unsafe_set(
          j,
          p_a.unsafe_get(j) + e_raw.unsafe_get(row_off + j) * ti,
        )
      }
    }
    for j = 0; j < p; j = j + 1 {
      let paj = p_a.unsafe_get(j) * inv_tt
      p_a.unsafe_set(j, paj)
      p_mat.unsafe_set(j, a, paj)
    }
    let qa = ft * inv_tt
    q_vec[a] = qa
    actual_k = a + 1
    // Deflate E and f
    for i = 0; i < n; i = i + 1 {
      let ti = t.unsafe_get(i)
      f_vec.unsafe_set(i, f_vec.unsafe_get(i) - qa * ti)
      let row_off = i * p
      for j = 0; j < p; j = j + 1 {
        e_raw.unsafe_set(
          row_off + j,
          e_raw.unsafe_get(row_off + j) - ti * p_a.unsafe_get(j),
        )
      }
    }
  }
  // Regression coefficients from the extracted non-degenerate leading `actual_k` components
  let coef = if actual_k == 0 {
    Array::make(p, 0.0)
  } else {
    let ptw = @matrix.Matrix::zeros(actual_k, actual_k)
    let q_sub = Array::makei(actual_k, fn(a) { q_vec[a] })
    for a = 0; a < actual_k; a = a + 1 {
      for b = 0; b < actual_k; b = b + 1 {
        let mut s = 0.0
        for j = 0; j < p; j = j + 1 {
          s += p_mat.unsafe_get(j, a) * w_mat.unsafe_get(j, b)
        }
        ptw.unsafe_set(a, b, s)
      }
    }
    let r_vec = @linalg.solve(ptw, q_sub)
    Array::makei(p, fn(j) {
      let mut s = 0.0
      for a = 0; a < actual_k; a = a + 1 {
        s += w_mat.unsafe_get(j, a) * r_vec[a]
      }
      s
    })
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * coef[j]
  }
  {
    coefficients: coef,
    intercept,
    x_scores: t_mat,
    x_loadings: p_mat,
    x_weights: w_mat,
    y_loadings: q_vec,
    r_squared: compute_r2(x, y, coef, intercept),
  }
}

///|
fn sq_dist_flat(
  a : FixedArray[Double],
  a_off : Int32,
  b : FixedArray[Double],
  b_off : Int32,
  d : Int32,
) -> Double {
  let mut s = 0.0
  for j = 0; j < d; j = j + 1 {
    let diff = a.unsafe_get(a_off + j) - b.unsafe_get(b_off + j)
    s += diff * diff
  }
  s
}

///|
/// Result of K-Means++ clustering.
#derive(Debug)
pub struct KMeansResult {
  centroids : Array[Array[Double]]
  labels : Array[Int32]
  inertia : Double
  n_iter : Int32
}

///|
/// Assigns each query point in `data` to its nearest learned centroid index.
pub fn KMeansResult::predict(
  self : KMeansResult,
  data : Array[Array[Double]],
) -> Array[Int32] raise @numeric.NumericError {
  let k = self.centroids.length()
  if k == 0 {
    raise @numeric.InvalidInput("KMeansResult::predict: no centroids")
  }
  let d = self.centroids[0].length()
  let n = data.length()
  let c_flat = FixedArray::make(k * d, 0.0)
  for c = 0; c < k; c = c + 1 {
    let cc = self.centroids.unsafe_get(c)
    let c_off = c * d
    for j = 0; j < d; j = j + 1 {
      c_flat.unsafe_set(c_off + j, cc.unsafe_get(j))
    }
  }
  let out = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let xi = data.unsafe_get(i)
    if xi.length() != d {
      raise @numeric.InvalidDimension(
        "KMeansResult::predict: point dimension mismatch",
      )
    }
    let mut best_c = 0
    let mut best_d = 0.0
    for j = 0; j < d; j = j + 1 {
      let diff = xi.unsafe_get(j) - c_flat.unsafe_get(j)
      best_d += diff * diff
    }
    for c = 1; c < k; c = c + 1 {
      let c_off = c * d
      let mut dc = 0.0
      for j = 0; j < d; j = j + 1 {
        let diff = xi.unsafe_get(j) - c_flat.unsafe_get(c_off + j)
        dc += diff * diff
      }
      if dc < best_d {
        best_d = dc
        best_c = c
      }
    }
    out.unsafe_set(i, best_c)
  }
  out
}

///|
/// K-Means clustering with deterministic K-Means++ initialization and Hamerly's exact
/// triangle-inequality accelerated Lloyd iterations on flattened `FixedArray`s.
pub fn kmeans(
  data : Array[Array[Double]],
  k : Int32,
  max_iter~ : Int32 = 200,
  tol~ : Double = 1.0e-6,
  seed~ : UInt64 = 42UL,
) -> KMeansResult raise @numeric.NumericError {
  let n = data.length()
  if n == 0 || data[0].is_empty() {
    raise @numeric.InvalidDimension("kmeans: empty dataset")
  }
  let d = data[0].length()
  let x_flat = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row = data.unsafe_get(i)
    if row.length() != d {
      raise @numeric.InvalidDimension("kmeans: ragged data rows")
    }
    let row_off = i * d
    for j = 0; j < d; j = j + 1 {
      x_flat.unsafe_set(row_off + j, row.unsafe_get(j))
    }
  }
  if k <= 0 || k > n {
    raise @numeric.InvalidInput("kmeans: k must satisfy 1 <= k <= n")
  }
  let mut rng = if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed }
  let next_u01 = fn() -> Double {
    rng = rng ^ (rng >> 12)
    rng = rng ^ (rng << 25)
    rng = rng ^ (rng >> 27)
    ((rng * 0x2545F4914F6CDD1DUL) >> 11).to_double() *
    (1.0 / 9007199254740992.0)
  }
  // K-Means++ initialization into contiguous c_flat
  let c_flat = FixedArray::make(k * d, 0.0)
  let first_idx = (next_u01() * n.to_double()).to_int() % n
  let first_off = first_idx * d
  for j = 0; j < d; j = j + 1 {
    c_flat.unsafe_set(j, x_flat.unsafe_get(first_off + j))
  }
  let min_d2 = FixedArray::make(n, 1.0e300)
  for c = 1; c < k; c = c + 1 {
    let last_off = (c - 1) * d
    let mut sum_d2 = 0.0
    for i = 0; i < n; i = i + 1 {
      let d2 = sq_dist_flat(x_flat, i * d, c_flat, last_off, d)
      let cur = min_d2.unsafe_get(i)
      let nd = if d2 < cur {
        min_d2.unsafe_set(i, d2)
        d2
      } else {
        cur
      }
      sum_d2 += nd
    }
    let target = next_u01() * sum_d2
    let mut acc = 0.0
    let mut pick = n - 1
    for i = 0; i < n; i = i + 1 {
      acc += min_d2.unsafe_get(i)
      if acc >= target {
        pick = i
        break
      }
    }
    let pick_off = pick * d
    let dst_off = c * d
    for j = 0; j < d; j = j + 1 {
      c_flat.unsafe_set(dst_off + j, x_flat.unsafe_get(pick_off + j))
    }
  }

  let labels = Array::make(n, 0)
  let sums = FixedArray::make(k * d, 0.0)
  let counts = FixedArray::make(k, 0)
  let mut n_iter = 0

  if k == 1 {
    if max_iter > 0 {
      n_iter = 1
      for i = 0; i < n; i = i + 1 {
        let row_off = i * d
        for j = 0; j < d; j = j + 1 {
          sums.unsafe_set(
            j,
            sums.unsafe_get(j) + x_flat.unsafe_get(row_off + j),
          )
        }
      }
      let inv_n = 1.0 / n.to_double()
      for j = 0; j < d; j = j + 1 {
        c_flat.unsafe_set(j, sums.unsafe_get(j) * inv_n)
      }
    }
  } else {
    // Hamerly's exact triangle-inequality accelerated Lloyd iterations
    let upper = FixedArray::make(n, 0.0)
    let lower = FixedArray::make(n, 0.0)
    let s_half = FixedArray::make(k, 0.0)
    let p_move = FixedArray::make(k, 0.0)
    let inf = 1.0 / 0.0
    for it = 0; it < max_iter; it = it + 1 {
      n_iter = it + 1
      if it == 0 {
        for i = 0; i < n; i = i + 1 {
          let x_off = i * d
          let mut best_c = 0
          let mut best_d2 = sq_dist_flat(x_flat, x_off, c_flat, 0, d)
          let mut sec_d2 = inf
          for c = 1; c < k; c = c + 1 {
            let d2 = sq_dist_flat(x_flat, x_off, c_flat, c * d, d)
            if d2 < best_d2 {
              sec_d2 = best_d2
              best_d2 = d2
              best_c = c
            } else if d2 < sec_d2 {
              sec_d2 = d2
            }
          }
          labels.unsafe_set(i, best_c)
          upper.unsafe_set(i, best_d2.sqrt())
          lower.unsafe_set(i, sec_d2.sqrt())
        }
      } else {
        // Compute s_half[c] = 0.5 * min_{c' != c} d(c, c')
        for c = 0; c < k; c = c + 1 {
          s_half.unsafe_set(c, inf)
        }
        for c = 0; c < k; c = c + 1 {
          let c_off = c * d
          for c2 = c + 1; c2 < k; c2 = c2 + 1 {
            let half_dist = 0.5 *
              sq_dist_flat(c_flat, c_off, c_flat, c2 * d, d).sqrt()
            if half_dist < s_half.unsafe_get(c) {
              s_half.unsafe_set(c, half_dist)
            }
            if half_dist < s_half.unsafe_get(c2) {
              s_half.unsafe_set(c2, half_dist)
            }
          }
        }
        for i = 0; i < n; i = i + 1 {
          let c0 = labels.unsafe_get(i)
          let sh = s_half.unsafe_get(c0)
          let lo = lower.unsafe_get(i)
          let m = if sh > lo { sh } else { lo }
          let mut u = upper.unsafe_get(i)
          if u >= m - 1.0e-12 * (1.0 + u) {
            let x_off = i * d
            u = sq_dist_flat(x_flat, x_off, c_flat, c0 * d, d).sqrt()
            upper.unsafe_set(i, u)
            if u >= m - 1.0e-12 * (1.0 + u) {
              let mut best_c = 0
              let mut best_d2 = sq_dist_flat(x_flat, x_off, c_flat, 0, d)
              let mut sec_d2 = inf
              for c = 1; c < k; c = c + 1 {
                let d2 = sq_dist_flat(x_flat, x_off, c_flat, c * d, d)
                if d2 < best_d2 {
                  sec_d2 = best_d2
                  best_d2 = d2
                  best_c = c
                } else if d2 < sec_d2 {
                  sec_d2 = d2
                }
              }
              labels.unsafe_set(i, best_c)
              upper.unsafe_set(i, best_d2.sqrt())
              lower.unsafe_set(i, sec_d2.sqrt())
            }
          }
        }
      }
      // Reset hoisted sums and counts
      for idx = 0; idx < k * d; idx = idx + 1 {
        sums.unsafe_set(idx, 0.0)
      }
      for c = 0; c < k; c = c + 1 {
        counts.unsafe_set(c, 0)
      }
      for i = 0; i < n; i = i + 1 {
        let c = labels.unsafe_get(i)
        counts.unsafe_set(c, counts.unsafe_get(c) + 1)
        let x_off = i * d
        let s_off = c * d
        for j = 0; j < d; j = j + 1 {
          sums.unsafe_set(
            s_off + j,
            sums.unsafe_get(s_off + j) + x_flat.unsafe_get(x_off + j),
          )
        }
      }
      let mut max_shift = 0.0
      let mut max_p1 = -1.0
      let mut max_p2 = -1.0
      let mut r1 = 0
      for c = 0; c < k; c = c + 1 {
        let cnt = counts.unsafe_get(c)
        let c_off = c * d
        let shift = if cnt > 0 {
          let inv_cnt = 1.0 / cnt.to_double()
          let mut sh = 0.0
          for j = 0; j < d; j = j + 1 {
            let nv = sums.unsafe_get(c_off + j) * inv_cnt
            let diff = nv - c_flat.unsafe_get(c_off + j)
            sh += diff * diff
            c_flat.unsafe_set(c_off + j, nv)
          }
          let s_rt = sh.sqrt()
          if s_rt > max_shift {
            max_shift = s_rt
          }
          s_rt
        } else {
          // Reseed empty cluster at the point farthest from its assigned centroid
          let mut far_idx = 0
          let mut far_d = -1.0
          for i = 0; i < n; i = i + 1 {
            let di = sq_dist_flat(
              x_flat,
              i * d,
              c_flat,
              labels.unsafe_get(i) * d,
              d,
            )
            if di > far_d {
              far_d = di
              far_idx = i
            }
          }
          let far_off = far_idx * d
          let mut sh = 0.0
          for j = 0; j < d; j = j + 1 {
            let nv = x_flat.unsafe_get(far_off + j)
            let diff = nv - c_flat.unsafe_get(c_off + j)
            sh += diff * diff
            c_flat.unsafe_set(c_off + j, nv)
          }
          max_shift = tol + 1.0
          sh.sqrt()
        }
        p_move.unsafe_set(c, shift)
        if shift > max_p1 {
          max_p2 = max_p1
          max_p1 = shift
          r1 = c
        } else if shift > max_p2 {
          max_p2 = shift
        }
      }
      // Update Hamerly bounds for next iteration
      for i = 0; i < n; i = i + 1 {
        let c = labels.unsafe_get(i)
        upper.unsafe_set(i, upper.unsafe_get(i) + p_move.unsafe_get(c))
        let other = if c == r1 { max_p2 } else { max_p1 }
        lower.unsafe_set(i, lower.unsafe_get(i) - other)
      }
      if max_shift <= tol {
        break
      }
    }
    // Recompute final labels (using tightened Hamerly bounds) and exact inertia
    for c = 0; c < k; c = c + 1 {
      s_half.unsafe_set(c, inf)
    }
    for c = 0; c < k; c = c + 1 {
      let c_off = c * d
      for c2 = c + 1; c2 < k; c2 = c2 + 1 {
        let half_dist = 0.5 *
          sq_dist_flat(c_flat, c_off, c_flat, c2 * d, d).sqrt()
        if half_dist < s_half.unsafe_get(c) {
          s_half.unsafe_set(c, half_dist)
        }
        if half_dist < s_half.unsafe_get(c2) {
          s_half.unsafe_set(c2, half_dist)
        }
      }
    }
    let mut final_inertia = 0.0
    for i = 0; i < n; i = i + 1 {
      let x_off = i * d
      let c0 = labels.unsafe_get(i)
      let sh = s_half.unsafe_get(c0)
      let lo = lower.unsafe_get(i)
      let m = if sh > lo { sh } else { lo }
      let d0_sq = sq_dist_flat(x_flat, x_off, c_flat, c0 * d, d)
      let d0 = d0_sq.sqrt()
      if d0 < m - 1.0e-12 * (1.0 + d0) && max_iter > 0 {
        final_inertia += d0_sq
      } else {
        let mut best_c = 0
        let mut best_d2 = sq_dist_flat(x_flat, x_off, c_flat, 0, d)
        for c = 1; c < k; c = c + 1 {
          let d2 = sq_dist_flat(x_flat, x_off, c_flat, c * d, d)
          if d2 < best_d2 {
            best_d2 = d2
            best_c = c
          }
        }
        labels.unsafe_set(i, best_c)
        final_inertia += best_d2
      }
    }
    let centroids : Array[Array[Double]] = Array::makei(k, fn(c) {
      let c_off = c * d
      Array::makei(d, fn(j) { c_flat.unsafe_get(c_off + j) })
    })
    return { centroids, labels, inertia: final_inertia, n_iter, }
  }
  // k == 1 final inertia
  let mut inertia = 0.0
  for i = 0; i < n; i = i + 1 {
    inertia += sq_dist_flat(x_flat, i * d, c_flat, 0, d)
  }
  let centroids : Array[Array[Double]] = [
    Array::makei(d, fn(j) { c_flat.unsafe_get(j) }),
  ]
  { centroids, labels, inertia, n_iter, }
}

///|
/// Density-Based Spatial Clustering (DBSCAN) accelerated with `@spatial.KdTree` (`O(N log N)` average).
/// Returns an array of cluster labels (`0, 1, ...`) with `-1` marking noise points.
pub fn dbscan(
  data : Array[Array[Double]],
  eps : Double,
  min_samples~ : Int32 = 5,
) -> Array[Int32] raise @numeric.NumericError {
  let n = data.length()
  if eps <= 0.0 || min_samples < 1 {
    raise @numeric.InvalidInput("dbscan: requires eps > 0 and min_samples >= 1")
  }
  if n == 0 {
    return []
  }
  let tree = @spatial.KdTree::new(data)
  let labels = Array::make(n, -2) // -2: unvisited, -1: noise, >=0: cluster
  let in_queue = Array::make(n, false)
  let mut cluster_id = 0
  for i = 0; i < n; i = i + 1 {
    if labels[i] != -2 {
      continue
    }
    let neighbors = tree.radius_search_indices(data[i], eps)
    if neighbors.length() < min_samples {
      labels[i] = -1
      continue
    }
    labels[i] = cluster_id
    in_queue[i] = true
    let queue : Array[Int32] = []
    for v in neighbors {
      if !in_queue[v] {
        in_queue[v] = true
        queue.push(v)
      }
    }
    let mut qhead = 0
    while qhead < queue.length() {
      let cur = queue[qhead]
      qhead += 1
      if labels[cur] == -1 {
        labels[cur] = cluster_id
      }
      if labels[cur] != -2 {
        continue
      }
      labels[cur] = cluster_id
      let nb2 = tree.radius_search_indices(data[cur], eps)
      if nb2.length() >= min_samples {
        for v in nb2 {
          if !in_queue[v] && (labels[v] == -2 || labels[v] == -1) {
            in_queue[v] = true
            queue.push(v)
          }
        }
      }
    }
    cluster_id += 1
  }
  labels
}

///|
/// Result of Gaussian Mixture Model EM fitting (`gmm_fit`).
#derive(Debug)
pub struct GmmResult {
  weights : Array[Double]
  means : Array[Array[Double]]
  covariances : Array[@matrix.Matrix]
  responsibilities : @matrix.Matrix
  labels : Array[Int32]
  log_likelihood : Double
  n_iter : Int32
  converged : Bool
}

///|
fn gmm_log_prob_matrix(
  weights : Array[Double],
  means : Array[Array[Double]],
  covariances : Array[@matrix.Matrix],
  data : Array[Array[Double]],
) -> @matrix.Matrix raise @numeric.NumericError {
  let k = weights.length()
  let n = data.length()
  if k == 0 || n == 0 {
    raise @numeric.InvalidDimension("GmmResult: empty model or data")
  }
  let d = means[0].length()
  let x_flat = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row = data.unsafe_get(i)
    if row.length() != d {
      raise @numeric.InvalidDimension("GmmResult: point dimension mismatch")
    }
    let off = i * d
    for a = 0; a < d; a = a + 1 {
      x_flat.unsafe_set(off + a, row.unsafe_get(a))
    }
  }
  let log_2pi_d = d.to_double() * @math.ln(@numeric.TAU)
  let log_prob = @matrix.Matrix::zeros(n, k)
  let lp_raw = log_prob.raw_data()
  let diff = FixedArray::make(d, 0.0)
  let z_sol = FixedArray::make(d, 0.0)
  let inv_diag = FixedArray::make(d, 0.0)
  for c = 0; c < k; c = c + 1 {
    let chol = @linalg.cholesky(covariances[c])
    let l_raw = chol.l.raw_data()
    let mut log_det = 0.0
    for a = 0; a < d; a = a + 1 {
      let laa = l_raw.unsafe_get(a * d + a)
      log_det += 2.0 * @math.ln(@cmp.maximum(1.0e-300, laa))
      inv_diag.unsafe_set(a, 1.0 / laa)
    }
    let lw = @math.ln(@cmp.maximum(1.0e-300, weights[c]))
    let base_c = lw - 0.5 * (log_2pi_d + log_det)
    let mc = means.unsafe_get(c)
    for i = 0; i < n; i = i + 1 {
      let x_off = i * d
      for a = 0; a < d; a = a + 1 {
        diff.unsafe_set(a, x_flat.unsafe_get(x_off + a) - mc.unsafe_get(a))
      }
      let mut maha = 0.0
      for a = 0; a < d; a = a + 1 {
        let l_row = a * d
        let mut s = diff.unsafe_get(a)
        for b = 0; b < a; b = b + 1 {
          s -= l_raw.unsafe_get(l_row + b) * z_sol.unsafe_get(b)
        }
        let za = s * inv_diag.unsafe_get(a)
        z_sol.unsafe_set(a, za)
        maha += za * za
      }
      lp_raw.unsafe_set(i * k + c, base_c - 0.5 * maha)
    }
  }
  log_prob
}

///|
/// Computes per-sample log-density `log p(x_i)` under the fitted Gaussian Mixture Model.
pub fn GmmResult::score_samples(
  self : GmmResult,
  data : Array[Array[Double]],
) -> Array[Double] raise @numeric.NumericError {
  let lp = gmm_log_prob_matrix(self.weights, self.means, self.covariances, data)
  let n = data.length()
  let k = self.weights.length()
  Array::makei(n, fn(i) {
    let mut max_lp = lp.unsafe_get(i, 0)
    for c = 1; c < k; c = c + 1 {
      let v = lp.unsafe_get(i, c)
      if v > max_lp {
        max_lp = v
      }
    }
    let mut sum_e = 0.0
    for c = 0; c < k; c = c + 1 {
      sum_e += @math.exp(lp.unsafe_get(i, c) - max_lp)
    }
    max_lp + @math.ln(sum_e)
  })
}

///|
/// Computes posterior component responsibility probabilities `P(z = c | x_i)` (`n x k` matrix).
pub fn GmmResult::predict_proba(
  self : GmmResult,
  data : Array[Array[Double]],
) -> @matrix.Matrix raise @numeric.NumericError {
  let lp = gmm_log_prob_matrix(self.weights, self.means, self.covariances, data)
  let n = data.length()
  let k = self.weights.length()
  let out = @matrix.Matrix::zeros(n, k)
  for i = 0; i < n; i = i + 1 {
    let mut max_lp = lp.unsafe_get(i, 0)
    for c = 1; c < k; c = c + 1 {
      let v = lp.unsafe_get(i, c)
      if v > max_lp {
        max_lp = v
      }
    }
    let mut sum_e = 0.0
    for c = 0; c < k; c = c + 1 {
      let e = @math.exp(lp.unsafe_get(i, c) - max_lp)
      out.unsafe_set(i, c, e)
      sum_e += e
    }
    let inv_s = 1.0 / sum_e
    for c = 0; c < k; c = c + 1 {
      out.unsafe_set(i, c, out.unsafe_get(i, c) * inv_s)
    }
  }
  out
}

///|
/// Predicts the most likely Gaussian component index for each point in `data`.
pub fn GmmResult::predict(
  self : GmmResult,
  data : Array[Array[Double]],
) -> Array[Int32] raise @numeric.NumericError {
  let proba = self.predict_proba(data)
  let n = proba.rows()
  let k = proba.cols()
  Array::makei(n, fn(i) {
    let mut best_c = 0
    let mut best_r = proba.unsafe_get(i, 0)
    for c = 1; c < k; c = c + 1 {
      let r = proba.unsafe_get(i, c)
      if r > best_r {
        best_r = r
        best_c = c
      }
    }
    best_c
  })
}

///|
/// Fits a `k`-component full-covariance Gaussian Mixture Model via Expectation-Maximization (EM),
/// initialized with `kmeans`. Flattens data and hoists all EM workspaces outside the loop.
pub fn gmm_fit(
  data : Array[Array[Double]],
  k : Int32,
  max_iter~ : Int32 = 200,
  tol~ : Double = 1.0e-6,
  reg_covar~ : Double = 1.0e-6,
  seed~ : UInt64 = 42UL,
) -> GmmResult raise @numeric.NumericError {
  let n = data.length()
  if n == 0 || data[0].is_empty() {
    raise @numeric.InvalidDimension("gmm_fit: empty dataset")
  }
  let d = data[0].length()
  if k <= 0 || k > n {
    raise @numeric.InvalidInput("gmm_fit: k must satisfy 1 <= k <= n")
  }
  // Flatten dataset once into contiguous FixedArray
  let x_flat = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row = data.unsafe_get(i)
    if row.length() != d {
      raise @numeric.InvalidDimension("gmm_fit: ragged data rows")
    }
    let off = i * d
    for a = 0; a < d; a = a + 1 {
      x_flat.unsafe_set(off + a, row.unsafe_get(a))
    }
  }
  // Initialize with K-Means++
  let km = kmeans(data, k, max_iter=30, seed~)
  let means_flat = FixedArray::make(k * d, 0.0)
  for c = 0; c < k; c = c + 1 {
    let mc = km.centroids.unsafe_get(c)
    let m_off = c * d
    for a = 0; a < d; a = a + 1 {
      means_flat.unsafe_set(m_off + a, mc.unsafe_get(a))
    }
  }
  let inv_n = 1.0 / n.to_double()
  let weights = Array::make(k, 1.0 / k.to_double())
  let covs : Array[@matrix.Matrix] = []
  let diff = FixedArray::make(d, 0.0)
  let z_sol = FixedArray::make(d, 0.0)
  let inv_diag = FixedArray::make(d, 0.0)
  for c = 0; c < k; c = c + 1 {
    let cov = @matrix.Matrix::zeros(d, d)
    let cov_raw = cov.raw_data()
    let m_off = c * d
    let mut cnt = 0
    for i = 0; i < n; i = i + 1 {
      if km.labels.unsafe_get(i) == c {
        cnt += 1
        let x_off = i * d
        for a = 0; a < d; a = a + 1 {
          diff.unsafe_set(
            a,
            x_flat.unsafe_get(x_off + a) - means_flat.unsafe_get(m_off + a),
          )
        }
        for a = 0; a < d; a = a + 1 {
          let da = diff.unsafe_get(a)
          let c_row = a * d
          for b = a; b < d; b = b + 1 {
            cov_raw.unsafe_set(
              c_row + b,
              cov_raw.unsafe_get(c_row + b) + da * diff.unsafe_get(b),
            )
          }
        }
      }
    }
    let scale = if cnt > 1 { 1.0 / cnt.to_double() } else { 1.0 }
    for a = 0; a < d; a = a + 1 {
      let c_row = a * d
      cov_raw.unsafe_set(
        c_row + a,
        cov_raw.unsafe_get(c_row + a) * scale + reg_covar,
      )
      for b = a + 1; b < d; b = b + 1 {
        let v = cov_raw.unsafe_get(c_row + b) * scale
        cov_raw.unsafe_set(c_row + b, v)
        cov_raw.unsafe_set(b * d + a, v)
      }
    }
    if cnt > 0 {
      weights.unsafe_set(c, cnt.to_double() * inv_n)
    }
    covs.push(cov)
  }

  let resp = @matrix.Matrix::zeros(n, k)
  let resp_raw = resp.raw_data()
  let log_prob = FixedArray::make(n * k, 0.0)
  let log_2pi_d = d.to_double() * @math.ln(@numeric.TAU)
  let dd = d * d
  let mut prev_ll = -1.0e300
  let mut curr_ll = 0.0
  let mut n_iter = 0
  let mut converged = false

  for it = 0; it < max_iter; it = it + 1 {
    n_iter = it + 1
    // E-step: compute log p(x_i, z=c) using Cholesky of each covariance with precomputed inv_diag
    for c = 0; c < k; c = c + 1 {
      let chol = @linalg.cholesky(covs.unsafe_get(c))
      let l_raw = chol.l.raw_data()
      let mut log_det = 0.0
      for a = 0; a < d; a = a + 1 {
        let laa = l_raw.unsafe_get(a * d + a)
        log_det += 2.0 * @math.ln(@cmp.maximum(1.0e-300, laa))
        inv_diag.unsafe_set(a, 1.0 / laa)
      }
      let lw = @math.ln(@cmp.maximum(1.0e-300, weights.unsafe_get(c)))
      let base_c = lw - 0.5 * (log_2pi_d + log_det)
      let m_off = c * d
      for i = 0; i < n; i = i + 1 {
        let x_off = i * d
        for a = 0; a < d; a = a + 1 {
          diff.unsafe_set(
            a,
            x_flat.unsafe_get(x_off + a) - means_flat.unsafe_get(m_off + a),
          )
        }
        // Forward substitution L z = diff
        let mut maha = 0.0
        for a = 0; a < d; a = a + 1 {
          let l_row = a * d
          let mut s = diff.unsafe_get(a)
          for b = 0; b < a; b = b + 1 {
            s -= l_raw.unsafe_get(l_row + b) * z_sol.unsafe_get(b)
          }
          let za = s * inv_diag.unsafe_get(a)
          z_sol.unsafe_set(a, za)
          maha += za * za
        }
        log_prob.unsafe_set(i * k + c, base_c - 0.5 * maha)
      }
    }
    curr_ll = 0.0
    for i = 0; i < n; i = i + 1 {
      let r_off = i * k
      let mut max_lp = log_prob.unsafe_get(r_off)
      for c = 1; c < k; c = c + 1 {
        let v = log_prob.unsafe_get(r_off + c)
        if v > max_lp {
          max_lp = v
        }
      }
      let mut sum_exp = 0.0
      for c = 0; c < k; c = c + 1 {
        let e = @math.exp(log_prob.unsafe_get(r_off + c) - max_lp)
        resp_raw.unsafe_set(r_off + c, e)
        sum_exp += e
      }
      curr_ll += max_lp + @math.ln(sum_exp)
      let inv_s = 1.0 / sum_exp
      for c = 0; c < k; c = c + 1 {
        resp_raw.unsafe_set(r_off + c, resp_raw.unsafe_get(r_off + c) * inv_s)
      }
    }
    if (curr_ll - prev_ll).abs() <= tol * (1.0 + curr_ll.abs()) && it > 0 {
      converged = true
      break
    }
    prev_ll = curr_ll
    // M-step: reuse covs[c] in-place, row-major mean update, skip w_ic < 1e-16
    for c = 0; c < k; c = c + 1 {
      let m_off = c * d
      for a = 0; a < d; a = a + 1 {
        means_flat.unsafe_set(m_off + a, 0.0)
      }
      let mut nk = 0.0
      for i = 0; i < n; i = i + 1 {
        let w_ic = resp_raw.unsafe_get(i * k + c)
        nk += w_ic
        if w_ic >= 1.0e-16 {
          let x_off = i * d
          for a = 0; a < d; a = a + 1 {
            means_flat.unsafe_set(
              m_off + a,
              means_flat.unsafe_get(m_off + a) +
              w_ic * x_flat.unsafe_get(x_off + a),
            )
          }
        }
      }
      nk = @cmp.maximum(1.0e-12, nk)
      let inv_nk = 1.0 / nk
      weights.unsafe_set(c, nk * inv_n)
      for a = 0; a < d; a = a + 1 {
        means_flat.unsafe_set(
          m_off + a,
          means_flat.unsafe_get(m_off + a) * inv_nk,
        )
      }
      let cov_raw = covs.unsafe_get(c).raw_data()
      for idx = 0; idx < dd; idx = idx + 1 {
        cov_raw.unsafe_set(idx, 0.0)
      }
      for i = 0; i < n; i = i + 1 {
        let w_ic = resp_raw.unsafe_get(i * k + c)
        if w_ic < 1.0e-16 {
          continue
        }
        let x_off = i * d
        for a = 0; a < d; a = a + 1 {
          diff.unsafe_set(
            a,
            x_flat.unsafe_get(x_off + a) - means_flat.unsafe_get(m_off + a),
          )
        }
        for a = 0; a < d; a = a + 1 {
          let wda = w_ic * diff.unsafe_get(a)
          let c_row = a * d
          for b = a; b < d; b = b + 1 {
            cov_raw.unsafe_set(
              c_row + b,
              cov_raw.unsafe_get(c_row + b) + wda * diff.unsafe_get(b),
            )
          }
        }
      }
      for a = 0; a < d; a = a + 1 {
        let c_row = a * d
        cov_raw.unsafe_set(
          c_row + a,
          cov_raw.unsafe_get(c_row + a) * inv_nk + reg_covar,
        )
        for b = a + 1; b < d; b = b + 1 {
          let v = cov_raw.unsafe_get(c_row + b) * inv_nk
          cov_raw.unsafe_set(c_row + b, v)
          cov_raw.unsafe_set(b * d + a, v)
        }
      }
    }
  }
  let labels = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let r_off = i * k
    let mut best_c = 0
    let mut best_r = resp_raw.unsafe_get(r_off)
    for c = 1; c < k; c = c + 1 {
      let r = resp_raw.unsafe_get(r_off + c)
      if r > best_r {
        best_r = r
        best_c = c
      }
    }
    labels.unsafe_set(i, best_c)
  }
  let means : Array[Array[Double]] = Array::makei(k, fn(c) {
    let m_off = c * d
    Array::makei(d, fn(a) { means_flat.unsafe_get(m_off + a) })
  })
  {
    weights,
    means,
    covariances: covs,
    responsibilities: resp,
    labels,
    log_likelihood: curr_ll,
    n_iter,
    converged,
  }
}
