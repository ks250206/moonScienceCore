///|
/// Additional probability distributions (Gamma, Beta, Weibull, LogNormal, Poisson, Binomial),
/// regularized linear regression (Ridge, Lasso, ElasticNet), Partial Least Squares (PLS),
/// and clustering / mixture modeling (K-Means++, DBSCAN, Gaussian Mixture Models).

///|
/// Gamma distribution PDF with shape `k > 0` and scale `theta > 0`.
pub fn gamma_pdf(
  x : Double,
  shape : Double,
  scale? : Double = 1.0,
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
  let log_p = (shape - 1.0) * @math.ln(x) - x / scale - shape * @math.ln(scale) -
    @special.lgamma(shape)
  @math.exp(log_p)
}

///|
/// Gamma distribution CDF `P(X <= x)` with shape `k > 0` and scale `theta > 0`.
pub fn gamma_cdf(
  x : Double,
  shape : Double,
  scale? : Double = 1.0,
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
  scale? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if shape <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("gamma_ppf: shape and scale must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("gamma_ppf: p must be in [0, 1]")
  }
  if p == 0.0 { return 0.0 }
  if p == 1.0 { return 1.0 / 0.0 }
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
    if f < 0.0 { lo = x } else { hi = x }
    let fp = gamma_pdf(x, shape, scale~)
    let cand = if fp > 1.0e-300 { x - f / fp } else { 0.5 * (lo + hi) }
    x = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
    if (hi - lo) <= 1.0e-13 * @cmp.maximum(1.0e-300, x) {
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
  if x <= 0.0 { return 0.0 }
  if x >= 1.0 { return 1.0 }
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
  if p == 0.0 { return 0.0 }
  if p == 1.0 { return 1.0 }
  let mut lo = 0.0
  let mut hi = 1.0
  let mut x = a / (a + b)
  let rel_f_tol = 1.0e-14 * @cmp.minimum(p, 1.0 - p)
  for _it = 0; _it < 80; _it = _it + 1 {
    let f = beta_cdf(x, a, b) - p
    if f.abs() <= rel_f_tol {
      break
    }
    if f < 0.0 { lo = x } else { hi = x }
    let fp = beta_pdf(x, a, b)
    let cand = if fp > 1.0e-300 { x - f / fp } else { 0.5 * (lo + hi) }
    x = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
    if (hi - lo) <= 1.0e-13 * @cmp.maximum(1.0e-300, @cmp.minimum(x, 1.0 - x)) {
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
  scale? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if c <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("weibull_pdf: c and scale must be > 0")
  }
  if x < 0.0 { return 0.0 }
  if x == 0.0 {
    return if c < 1.0 { 1.0 / 0.0 } else if c == 1.0 { 1.0 / scale } else { 0.0 }
  }
  let u = x / scale
  (c / scale) * @math.pow(u, c - 1.0) * @math.exp(-@math.pow(u, c))
}

///|
/// Weibull distribution CDF `1 - exp(-(x / scale)^c)`.
pub fn weibull_cdf(
  x : Double,
  c : Double,
  scale? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if c <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("weibull_cdf: c and scale must be > 0")
  }
  if x <= 0.0 { return 0.0 }
  -@math.expm1(-@math.pow(x / scale, c))
}

///|
/// Weibull distribution quantile `scale * (-ln(1 - p))^(1/c)`.
pub fn weibull_ppf(
  p : Double,
  c : Double,
  scale? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if c <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("weibull_ppf: c and scale must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("weibull_ppf: p must be in [0, 1]")
  }
  if p == 0.0 { return 0.0 }
  if p == 1.0 { return 1.0 / 0.0 }
  scale * @math.pow(-@math.ln_1p(-p), 1.0 / c)
}

///|
/// Log-normal distribution PDF (`ln(X) ~ N(mu, sigma^2)`).
pub fn lognormal_pdf(
  x : Double,
  mu? : Double = 0.0,
  sigma? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("lognormal_pdf: sigma must be > 0")
  }
  if x <= 0.0 { return 0.0 }
  let z = (@math.ln(x) - mu) / sigma
  @math.exp(-0.5 * z * z) / (x * sigma * @numeric.SQRT_2 * @numeric.SQRT_PI)
}

///|
/// Log-normal distribution CDF.
pub fn lognormal_cdf(
  x : Double,
  mu? : Double = 0.0,
  sigma? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("lognormal_cdf: sigma must be > 0")
  }
  if x <= 0.0 { return 0.0 }
  normal_cdf(@math.ln(x), mu~, sigma~)
}

///|
/// Log-normal distribution quantile.
pub fn lognormal_ppf(
  p : Double,
  mu? : Double = 0.0,
  sigma? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("lognormal_ppf: sigma must be > 0")
  }
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("lognormal_ppf: p must be in [0, 1]")
  }
  if p == 0.0 { return 0.0 }
  if p == 1.0 { return 1.0 / 0.0 }
  @math.exp(normal_ppf(p, mu~, sigma~))
}

///|
/// Poisson PMF `P(X = k) = lambda^k * exp(-lambda) / k!`.
pub fn poisson_pmf(
  k : Int,
  lam : Double,
) -> Double raise @numeric.NumericError {
  if lam < 0.0 {
    raise @numeric.OutOfRange("poisson_pmf: lam must be >= 0")
  }
  if k < 0 { return 0.0 }
  if lam == 0.0 { return if k == 0 { 1.0 } else { 0.0 } }
  @math.exp(k.to_double() * @math.ln(lam) - lam - @special.ln_factorial(k))
}

///|
/// Poisson CDF `P(X <= k) = Q(k + 1, lambda)` via regularized upper incomplete gamma.
pub fn poisson_cdf(
  k : Int,
  lam : Double,
) -> Double raise @numeric.NumericError {
  if lam < 0.0 {
    raise @numeric.OutOfRange("poisson_cdf: lam must be >= 0")
  }
  if k < 0 { return 0.0 }
  if lam == 0.0 { return 1.0 }
  @special.gammaincc((k + 1).to_double(), lam)
}

///|
/// Binomial PMF `C(n, k) * p^k * (1 - p)^(n - k)`.
pub fn binomial_pmf(
  k : Int,
  n : Int,
  p : Double,
) -> Double raise @numeric.NumericError {
  if n < 0 || p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("binomial_pmf: requires n >= 0 and p in [0, 1]")
  }
  if k < 0 || k > n { return 0.0 }
  if p == 0.0 { return if k == 0 { 1.0 } else { 0.0 } }
  if p == 1.0 { return if k == n { 1.0 } else { 0.0 } }
  let log_c = @special.ln_factorial(n) - @special.ln_factorial(k) - @special.ln_factorial(n - k)
  @math.exp(log_c + k.to_double() * @math.ln(p) + (n - k).to_double() * @math.ln(1.0 - p))
}

///|
/// Binomial CDF `P(X <= k) = I_{1 - p}(n - k, k + 1)`.
pub fn binomial_cdf(
  k : Int,
  n : Int,
  p : Double,
) -> Double raise @numeric.NumericError {
  if n < 0 || p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("binomial_cdf: requires n >= 0 and p in [0, 1]")
  }
  if k < 0 { return 0.0 }
  if k >= n { return 1.0 }
  if p == 0.0 { return 1.0 }
  if p == 1.0 { return 0.0 }
  @special.betainc((n - k).to_double(), (k + 1).to_double(), 1.0 - p)
}

///|
/// Result of regularized linear regression (`ridge`, `lasso`, `elastic_net`).
#derive(Debug)
pub struct RegularizedRegressionResult {
  coefficients : Array[Double]
  intercept : Double
  r_squared : Double
  n_iter : Int
}

///|
/// Predicts responses `X * coefficients + intercept` for new feature rows `x`.
pub fn RegularizedRegressionResult::predict(
  self : RegularizedRegressionResult,
  x : @matrix.Matrix,
) -> Array[Double] raise @numeric.NumericError {
  if x.cols() != self.coefficients.length() {
    raise @numeric.InvalidDimension("RegularizedRegressionResult::predict: feature count mismatch")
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
  for yi in y { ym += yi }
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
  if ss_tot > 1.0e-30 { 1.0 - ss_res / ss_tot } else { 1.0 }
}

///|
/// L2-regularized Ridge regression minimizing `||X w + b - y||_2^2 + alpha * ||w||_2^2`.
pub fn ridge(
  x : @matrix.Matrix,
  y : Array[Double],
  alpha : Double,
  fit_intercept? : Bool = true,
) -> RegularizedRegressionResult raise @numeric.NumericError {
  if alpha < 0.0 {
    raise @numeric.OutOfRange("ridge: alpha must be >= 0")
  }
  let (xc, yc, x_mean, y_mean) = center_xy(x, y, fit_intercept)
  let p = xc.cols()
  let n = xc.rows()
  // Solve (X_c^T X_c + alpha I) w = X_c^T y_c
  let xtx = @matrix.Matrix::zeros(p, p)
  let xty = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut rhs_j = 0.0
    for i = 0; i < n; i = i + 1 {
      rhs_j += xc.unsafe_get(i, j) * yc[i]
    }
    xty[j] = rhs_j
    for k = j; k < p; k = k + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xc.unsafe_get(i, j) * xc.unsafe_get(i, k)
      }
      if j == k { s += alpha }
      xtx.unsafe_set(j, k, s)
      xtx.unsafe_set(k, j, s)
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
/// via cyclic coordinate descent (matches scikit-learn's `ElasticNet`).
pub fn elastic_net(
  x : @matrix.Matrix,
  y : Array[Double],
  alpha : Double,
  l1_ratio? : Double = 0.5,
  fit_intercept? : Bool = true,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 2000,
) -> RegularizedRegressionResult raise @numeric.NumericError {
  if alpha < 0.0 || l1_ratio < 0.0 || l1_ratio > 1.0 {
    raise @numeric.OutOfRange("elastic_net: requires alpha >= 0 and l1_ratio in [0, 1]")
  }
  let (xc, yc, x_mean, y_mean) = center_xy(x, y, fit_intercept)
  let n = xc.rows()
  let p = xc.cols()
  let nf = n.to_double()
  let l1 = alpha * l1_ratio * nf
  let l2 = alpha * (1.0 - l1_ratio) * nf
  let col_norm2 = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      let v = xc.unsafe_get(i, j)
      s += v * v
    }
    col_norm2[j] = s
  }
  let w = Array::make(p, 0.0)
  let r = yc.copy() // residual r = yc - Xc * w
  let mut n_iter = 0
  for it = 0; it < max_iter; it = it + 1 {
    n_iter = it + 1
    let mut max_delta = 0.0
    for j = 0; j < p; j = j + 1 {
      let denom = col_norm2[j] + l2
      if denom <= 1.0e-30 {
        continue
      }
      let w_old = w[j]
      let mut rho = 0.0
      for i = 0; i < n; i = i + 1 {
        let xij = xc.unsafe_get(i, j)
        rho += xij * (r[i] + xij * w_old)
      }
      let w_new = soft_threshold(rho, l1) / denom
      let dw = w_new - w_old
      if dw != 0.0 {
        w[j] = w_new
        for i = 0; i < n; i = i + 1 {
          r[i] = r[i] - xc.unsafe_get(i, j) * dw
        }
        let ad = dw.abs()
        if ad > max_delta { max_delta = ad }
      }
    }
    if max_delta <= tol {
      break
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
  fit_intercept? : Bool = true,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 2000,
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
    raise @numeric.InvalidDimension("PlsResult::predict: feature count mismatch")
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
  n_components : Int,
) -> PlsResult raise @numeric.NumericError {
  let n = x.rows()
  let p = x.cols()
  if n == 0 || p == 0 || y.length() != n {
    raise @numeric.InvalidDimension("pls_regression: X and y dimension mismatch")
  }
  if n_components <= 0 || n_components > @cmp.minimum(n, p) {
    raise @numeric.InvalidInput("pls_regression: n_components must be in 1..min(n, p)")
  }
  let (e_mat, f_vec, x_mean, y_mean) = center_xy(x, y, true)
  let t_mat = @matrix.Matrix::zeros(n, n_components)
  let p_mat = @matrix.Matrix::zeros(p, n_components)
  let w_mat = @matrix.Matrix::zeros(p, n_components)
  let q_vec = Array::make(n_components, 0.0)
  let mut init_wn = 0.0
  let mut actual_k = 0
  for a = 0; a < n_components; a = a + 1 {
    // w = E^T f / ||E^T f||
    let w = Array::make(p, 0.0)
    let mut wn2 = 0.0
    for j = 0; j < p; j = j + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += e_mat.unsafe_get(i, j) * f_vec[i]
      }
      w[j] = s
      wn2 += s * s
    }
    let wn = wn2.sqrt()
    if a == 0 { init_wn = wn }
    if wn == 0.0 || wn <= 1.0e-14 * init_wn {
      break
    }
    for j = 0; j < p; j = j + 1 {
      w[j] = w[j] / wn
      w_mat.unsafe_set(j, a, w[j])
    }
    // t = E w
    let t = Array::make(n, 0.0)
    let mut tt = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut s = 0.0
      for j = 0; j < p; j = j + 1 {
        s += e_mat.unsafe_get(i, j) * w[j]
      }
      t[i] = s
      t_mat.unsafe_set(i, a, s)
      tt += s * s
    }
    if tt == 0.0 {
      break
    }
    // p_a = E^T t / (t^T t), q_a = f^T t / (t^T t)
    let p_a = Array::make(p, 0.0)
    for j = 0; j < p; j = j + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += e_mat.unsafe_get(i, j) * t[i]
      }
      p_a[j] = s / tt
      p_mat.unsafe_set(j, a, p_a[j])
    }
    let mut ft = 0.0
    for i = 0; i < n; i = i + 1 {
      ft += f_vec[i] * t[i]
    }
    let qa = ft / tt
    q_vec[a] = qa
    actual_k = a + 1
    // Deflate E and f
    for i = 0; i < n; i = i + 1 {
      f_vec[i] = f_vec[i] - qa * t[i]
      for j = 0; j < p; j = j + 1 {
        e_mat.unsafe_set(i, j, e_mat.unsafe_get(i, j) - t[i] * p_a[j])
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
fn sq_dist(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    let d = a[i] - b[i]
    s += d * d
  }
  s
}

///|
/// Result of K-Means++ clustering.
#derive(Debug)
pub struct KMeansResult {
  centroids : Array[Array[Double]]
  labels : Array[Int]
  inertia : Double
  n_iter : Int
}

///|
/// Assigns each query point in `data` to its nearest learned centroid index.
pub fn KMeansResult::predict(
  self : KMeansResult,
  data : Array[Array[Double]],
) -> Array[Int] raise @numeric.NumericError {
  let k = self.centroids.length()
  if k == 0 {
    raise @numeric.InvalidInput("KMeansResult::predict: no centroids")
  }
  let d = self.centroids[0].length()
  let out = Array::make(data.length(), 0)
  for i = 0; i < data.length(); i = i + 1 {
    if data[i].length() != d {
      raise @numeric.InvalidDimension("KMeansResult::predict: point dimension mismatch")
    }
    let mut best_c = 0
    let mut best_d = sq_dist(data[i], self.centroids[0])
    for c = 1; c < k; c = c + 1 {
      let dc = sq_dist(data[i], self.centroids[c])
      if dc < best_d {
        best_d = dc
        best_c = c
      }
    }
    out[i] = best_c
  }
  out
}

///|
/// K-Means clustering with deterministic K-Means++ initialization and Lloyd iterations.
pub fn kmeans(
  data : Array[Array[Double]],
  k : Int,
  max_iter? : Int = 200,
  tol? : Double = 1.0e-6,
  seed? : UInt64 = 42UL,
) -> KMeansResult raise @numeric.NumericError {
  let n = data.length()
  if n == 0 || data[0].is_empty() {
    raise @numeric.InvalidDimension("kmeans: empty dataset")
  }
  let d = data[0].length()
  for row in data {
    if row.length() != d {
      raise @numeric.InvalidDimension("kmeans: ragged data rows")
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
    ((rng * 0x2545F4914F6CDD1DUL) >> 11).to_double() * (1.0 / 9007199254740992.0)
  }
  // K-Means++ initialization
  let centroids : Array[Array[Double]] = []
  let first_idx = (next_u01() * n.to_double()).to_int() % n
  centroids.push(data[first_idx].copy())
  let min_d2 = Array::make(n, 1.0e300)
  for _c = 1; _c < k; _c = _c + 1 {
    let last = centroids[centroids.length() - 1]
    let mut sum_d2 = 0.0
    for i = 0; i < n; i = i + 1 {
      let d2 = sq_dist(data[i], last)
      if d2 < min_d2[i] { min_d2[i] = d2 }
      sum_d2 += min_d2[i]
    }
    let target = next_u01() * sum_d2
    let mut acc = 0.0
    let mut pick = n - 1
    for i = 0; i < n; i = i + 1 {
      acc += min_d2[i]
      if acc >= target {
        pick = i
        break
      }
    }
    centroids.push(data[pick].copy())
  }
  let labels = Array::make(n, 0)
  let mut inertia = 0.0
  let mut n_iter = 0
  for it = 0; it < max_iter; it = it + 1 {
    n_iter = it + 1
    inertia = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut best_c = 0
      let mut best_d = sq_dist(data[i], centroids[0])
      for c = 1; c < k; c = c + 1 {
        let dc = sq_dist(data[i], centroids[c])
        if dc < best_d {
          best_d = dc
          best_c = c
        }
      }
      labels[i] = best_c
      inertia += best_d
    }
    let sums = Array::makei(k, fn(_) { Array::make(d, 0.0) })
    let counts = Array::make(k, 0)
    for i = 0; i < n; i = i + 1 {
      let c = labels[i]
      counts[c] = counts[c] + 1
      for j = 0; j < d; j = j + 1 {
        sums[c][j] = sums[c][j] + data[i][j]
      }
    }
    let mut max_shift = 0.0
    for c = 0; c < k; c = c + 1 {
      if counts[c] > 0 {
        let inv_cnt = 1.0 / counts[c].to_double()
        let mut sh = 0.0
        for j = 0; j < d; j = j + 1 {
          let nv = sums[c][j] * inv_cnt
          let diff = nv - centroids[c][j]
          sh += diff * diff
          centroids[c][j] = nv
        }
        let s_rt = sh.sqrt()
        if s_rt > max_shift { max_shift = s_rt }
      } else {
        // Reseed empty cluster at the point farthest from its assigned centroid
        let mut far_idx = 0
        let mut far_d = -1.0
        for i = 0; i < n; i = i + 1 {
          let di = sq_dist(data[i], centroids[labels[i]])
          if di > far_d {
            far_d = di
            far_idx = i
          }
        }
        centroids[c] = data[far_idx].copy()
        max_shift = tol + 1.0
      }
    }
    if max_shift <= tol {
      break
    }
  }
  // Recompute final labels & inertia consistent with final centroids
  inertia = 0.0
  for i = 0; i < n; i = i + 1 {
    let mut best_c = 0
    let mut best_d = sq_dist(data[i], centroids[0])
    for c = 1; c < k; c = c + 1 {
      let dc = sq_dist(data[i], centroids[c])
      if dc < best_d {
        best_d = dc
        best_c = c
      }
    }
    labels[i] = best_c
    inertia += best_d
  }
  { centroids, labels, inertia, n_iter }
}

///|
/// Density-Based Spatial Clustering (DBSCAN) accelerated with `@spatial.KdTree` (`O(N log N)` average).
/// Returns an array of cluster labels (`0, 1, ...`) with `-1` marking noise points.
pub fn dbscan(
  data : Array[Array[Double]],
  eps : Double,
  min_samples? : Int = 5,
) -> Array[Int] raise @numeric.NumericError {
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
    let queue : Array[Int] = []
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
  labels : Array[Int]
  log_likelihood : Double
  n_iter : Int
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
  let log_2pi_d = d.to_double() * @math.ln(@numeric.TAU)
  let log_prob = @matrix.Matrix::zeros(n, k)
  for c = 0; c < k; c = c + 1 {
    let chol = @linalg.cholesky(covariances[c])
    let l = chol.l
    let mut log_det = 0.0
    for a = 0; a < d; a = a + 1 {
      log_det += 2.0 * @math.ln(@cmp.maximum(1.0e-300, l.unsafe_get(a, a)))
    }
    let lw = @math.ln(@cmp.maximum(1.0e-300, weights[c]))
    let diff = Array::make(d, 0.0)
    let z_sol = Array::make(d, 0.0)
    for i = 0; i < n; i = i + 1 {
      if data[i].length() != d {
        raise @numeric.InvalidDimension("GmmResult: point dimension mismatch")
      }
      for a = 0; a < d; a = a + 1 {
        diff[a] = data[i][a] - means[c][a]
      }
      let mut maha = 0.0
      for a = 0; a < d; a = a + 1 {
        let mut s = diff[a]
        for b = 0; b < a; b = b + 1 {
          s -= l.unsafe_get(a, b) * z_sol[b]
        }
        let za = s / l.unsafe_get(a, a)
        z_sol[a] = za
        maha += za * za
      }
      log_prob.unsafe_set(i, c, lw - 0.5 * (log_2pi_d + log_det + maha))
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
      if v > max_lp { max_lp = v }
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
      if v > max_lp { max_lp = v }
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
) -> Array[Int] raise @numeric.NumericError {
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
/// initialized with `kmeans`.
pub fn gmm_fit(
  data : Array[Array[Double]],
  k : Int,
  max_iter? : Int = 200,
  tol? : Double = 1.0e-6,
  reg_covar? : Double = 1.0e-6,
  seed? : UInt64 = 42UL,
) -> GmmResult raise @numeric.NumericError {
  let n = data.length()
  if n == 0 || data[0].is_empty() {
    raise @numeric.InvalidDimension("gmm_fit: empty dataset")
  }
  let d = data[0].length()
  if k <= 0 || k > n {
    raise @numeric.InvalidInput("gmm_fit: k must satisfy 1 <= k <= n")
  }
  // Initialize with K-Means++
  let km = kmeans(data, k, max_iter=30, seed~)
  let means = Array::makei(k, fn(c) { km.centroids[c].copy() })
  let weights = Array::make(k, 1.0 / k.to_double())
  let covs : Array[@matrix.Matrix] = []
  for c = 0; c < k; c = c + 1 {
    let cov = @matrix.Matrix::zeros(d, d)
    let mut cnt = 0
    for i = 0; i < n; i = i + 1 {
      if km.labels[i] == c {
        cnt += 1
        for a = 0; a < d; a = a + 1 {
          let da = data[i][a] - means[c][a]
          for b = 0; b < d; b = b + 1 {
            cov.unsafe_set(a, b, cov.unsafe_get(a, b) + da * (data[i][b] - means[c][b]))
          }
        }
      }
    }
    let scale = if cnt > 1 { 1.0 / cnt.to_double() } else { 1.0 }
    for a = 0; a < d; a = a + 1 {
      for b = 0; b < d; b = b + 1 {
        let mut v = cov.unsafe_get(a, b) * scale
        if a == b { v += reg_covar }
        cov.unsafe_set(a, b, v)
      }
    }
    if cnt > 0 {
      weights[c] = cnt.to_double() / n.to_double()
    }
    covs.push(cov)
  }

  let resp = @matrix.Matrix::zeros(n, k)
  let log_2pi_d = d.to_double() * @math.ln(@numeric.TAU)
  let mut prev_ll = -1.0e300
  let mut curr_ll = 0.0
  let mut n_iter = 0
  let mut converged = false

  for it = 0; it < max_iter; it = it + 1 {
    n_iter = it + 1
    // E-step: compute log p(x_i, z=c) using Cholesky of each covariance
    let log_prob = @matrix.Matrix::zeros(n, k)
    for c = 0; c < k; c = c + 1 {
      let chol = @linalg.cholesky(covs[c])
      let l = chol.l
      let mut log_det = 0.0
      for a = 0; a < d; a = a + 1 {
        log_det += 2.0 * @math.ln(@cmp.maximum(1.0e-300, l.unsafe_get(a, a)))
      }
      let lw = @math.ln(@cmp.maximum(1.0e-300, weights[c]))
      let diff = Array::make(d, 0.0)
      let z_sol = Array::make(d, 0.0)
      for i = 0; i < n; i = i + 1 {
        for a = 0; a < d; a = a + 1 {
          diff[a] = data[i][a] - means[c][a]
        }
        // Forward substitution L z = diff
        let mut maha = 0.0
        for a = 0; a < d; a = a + 1 {
          let mut s = diff[a]
          for b = 0; b < a; b = b + 1 {
            s -= l.unsafe_get(a, b) * z_sol[b]
          }
          let za = s / l.unsafe_get(a, a)
          z_sol[a] = za
          maha += za * za
        }
        log_prob.unsafe_set(i, c, lw - 0.5 * (log_2pi_d + log_det + maha))
      }
    }
    curr_ll = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut max_lp = log_prob.unsafe_get(i, 0)
      for c = 1; c < k; c = c + 1 {
        let v = log_prob.unsafe_get(i, c)
        if v > max_lp { max_lp = v }
      }
      let mut sum_exp = 0.0
      for c = 0; c < k; c = c + 1 {
        let e = @math.exp(log_prob.unsafe_get(i, c) - max_lp)
        resp.unsafe_set(i, c, e)
        sum_exp += e
      }
      curr_ll += max_lp + @math.ln(sum_exp)
      let inv_s = 1.0 / sum_exp
      for c = 0; c < k; c = c + 1 {
        resp.unsafe_set(i, c, resp.unsafe_get(i, c) * inv_s)
      }
    }
    if (curr_ll - prev_ll).abs() <= tol * (1.0 + curr_ll.abs()) && it > 0 {
      converged = true
      break
    }
    prev_ll = curr_ll
    // M-step
    for c = 0; c < k; c = c + 1 {
      let mut nk = 0.0
      for i = 0; i < n; i = i + 1 {
        nk += resp.unsafe_get(i, c)
      }
      nk = @cmp.maximum(1.0e-12, nk)
      weights[c] = nk / n.to_double()
      for a = 0; a < d; a = a + 1 {
        let mut s = 0.0
        for i = 0; i < n; i = i + 1 {
          s += resp.unsafe_get(i, c) * data[i][a]
        }
        means[c][a] = s / nk
      }
      let cov = @matrix.Matrix::zeros(d, d)
      for i = 0; i < n; i = i + 1 {
        let w_ic = resp.unsafe_get(i, c)
        for a = 0; a < d; a = a + 1 {
          let da = data[i][a] - means[c][a]
          for b = a; b < d; b = b + 1 {
            let db = data[i][b] - means[c][b]
            cov.unsafe_set(a, b, cov.unsafe_get(a, b) + w_ic * da * db)
          }
        }
      }
      let inv_nk = 1.0 / nk
      for a = 0; a < d; a = a + 1 {
        for b = a; b < d; b = b + 1 {
          let mut v = cov.unsafe_get(a, b) * inv_nk
          if a == b { v += reg_covar }
          cov.unsafe_set(a, b, v)
          cov.unsafe_set(b, a, v)
        }
      }
      covs[c] = cov
    }
  }
  let labels = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let mut best_c = 0
    let mut best_r = resp.unsafe_get(i, 0)
    for c = 1; c < k; c = c + 1 {
      let r = resp.unsafe_get(i, c)
      if r > best_r {
        best_r = r
        best_c = c
      }
    }
    labels[i] = best_c
  }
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
