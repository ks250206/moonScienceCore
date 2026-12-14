///|
/// Statistical analysis: descriptive statistics, covariance/correlation, probability distributions
/// (Normal, Student-t, Chi-squared, F), linear/multiple regression, PCA via SVD, and hypothesis tests.

///|
pub fn mean(xs : Array[Double]) -> Double raise @numeric.NumericError {
  if xs.is_empty() {
    raise @numeric.InvalidInput("stats::mean: empty array")
  }
  @numeric.neumaier_sum(xs) / xs.length().to_double()
}

///|
pub fn variance(
  xs : Array[Double],
  ddof? : Int = 1,
) -> Double raise @numeric.NumericError {
  let n = xs.length()
  if n <= ddof {
    raise @numeric.InvalidInput("stats::variance: length must exceed ddof")
  }
  let m = mean(xs)
  let mut sum = 0.0
  let mut c = 0.0
  for x in xs {
    let d = x - m
    let sq = d * d
    let t = sum + sq
    if sum.abs() >= sq.abs() {
      c += sum - t + sq
    } else {
      c += sq - t + sum
    }
    sum = t
  }
  (sum + c) / (n - ddof).to_double()
}

///|
pub fn std_dev(
  xs : Array[Double],
  ddof? : Int = 1,
) -> Double raise @numeric.NumericError {
  variance(xs, ddof~).sqrt()
}

///|
/// Linear-interpolated quantile for `q in [0, 1]`.
pub fn quantile(
  xs : Array[Double],
  q : Double,
) -> Double raise @numeric.NumericError {
  if xs.is_empty() {
    raise @numeric.InvalidInput("stats::quantile: empty array")
  }
  if q < 0.0 || q > 1.0 {
    raise @numeric.OutOfRange("stats::quantile: q must be in [0, 1]")
  }
  let sorted = xs.copy()
  sorted.sort()
  let n = sorted.length()
  if n == 1 {
    return sorted[0]
  }
  let pos = q * (n - 1).to_double()
  let lo = @math.floor(pos).to_int()
  let hi = @cmp.minimum(n - 1, lo + 1)
  let frac = pos - lo.to_double()
  sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

///|
pub fn median(xs : Array[Double]) -> Double raise @numeric.NumericError {
  quantile(xs, 0.5)
}

///|
pub fn covariance(
  x : Array[Double],
  y : Array[Double],
  ddof? : Int = 1,
) -> Double raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n <= ddof {
    raise @numeric.InvalidDimension("stats::covariance: invalid lengths")
  }
  let mx = mean(x)
  let my = mean(y)
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += (x[i] - mx) * (y[i] - my)
  }
  s / (n - ddof).to_double()
}

///|
/// Pearson product-moment correlation coefficient `r in [-1, 1]`.
pub fn pearson_r(
  x : Array[Double],
  y : Array[Double],
) -> Double raise @numeric.NumericError {
  let sx = std_dev(x)
  let sy = std_dev(y)
  if sx == 0.0 || sy == 0.0 {
    raise @numeric.InvalidInput("stats::pearson_r: zero variance input")
  }
  @numeric.clamp(covariance(x, y) / (sx * sy), -1.0, 1.0)
}

///|
/// Sample covariance matrix of an `n_samples x n_features` data matrix.
pub fn cov_matrix(
  data : @matrix.Matrix,
  ddof? : Int = 1,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = data.rows()
  let p = data.cols()
  if n <= ddof || p == 0 {
    raise @numeric.InvalidDimension("stats::cov_matrix: insufficient samples")
  }
  let means = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s += data.unsafe_get(i, j)
    }
    means[j] = s / n.to_double()
  }
  let out = @matrix.Matrix::zeros(p, p)
  let denom = (n - ddof).to_double()
  for j = 0; j < p; j = j + 1 {
    for k = j; k < p; k = k + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += (data.unsafe_get(i, j) - means[j]) * (data.unsafe_get(i, k) - means[k])
      }
      let c = s / denom
      out.unsafe_set(j, k, c)
      out.unsafe_set(k, j, c)
    }
  }
  out
}

///|
/// Standard or scaled Normal PDF.
pub fn normal_pdf(
  x : Double,
  mu? : Double = 0.0,
  sigma? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("normal_pdf: sigma must be > 0")
  }
  let z = (x - mu) / sigma
  @math.exp(-0.5 * z * z) / (sigma * @numeric.SQRT_2 * @numeric.SQRT_PI)
}

///|
/// Normal CDF `P(X <= x)`.
pub fn normal_cdf(
  x : Double,
  mu? : Double = 0.0,
  sigma? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("normal_cdf: sigma must be > 0")
  }
  0.5 * (1.0 + @special.erf((x - mu) / (sigma * @numeric.SQRT_2)))
}

///|
/// Normal inverse CDF (quantile function) for `p in (0, 1)`.
pub fn normal_ppf(
  p : Double,
  mu? : Double = 0.0,
  sigma? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if p <= 0.0 || p >= 1.0 || sigma <= 0.0 {
    raise @numeric.OutOfRange("normal_ppf: requires p in (0, 1) and sigma > 0")
  }
  mu + sigma * @numeric.SQRT_2 * @special.erfinv(2.0 * p - 1.0)
}

///|
/// Student-t CDF `P(T <= t)` with `dof > 0`.
pub fn student_t_cdf(t : Double, dof : Double) -> Double raise @numeric.NumericError {
  if dof <= 0.0 {
    raise @numeric.OutOfRange("student_t_cdf: dof must be > 0")
  }
  let x = dof / (dof + t * t)
  let ib = @special.betainc(0.5 * dof, 0.5, x)
  if t >= 0.0 {
    1.0 - 0.5 * ib
  } else {
    0.5 * ib
  }
}

///|
/// Chi-squared CDF `P(X <= x)` with `dof > 0`.
pub fn chi2_cdf(x : Double, dof : Double) -> Double raise @numeric.NumericError {
  if dof <= 0.0 {
    raise @numeric.OutOfRange("chi2_cdf: dof must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  @special.gammainc(0.5 * dof, 0.5 * x)
}

///|
/// Chi-squared survival function `P(X >= x) = 1 - CDF(x)`.
pub fn chi2_sf(x : Double, dof : Double) -> Double raise @numeric.NumericError {
  if dof <= 0.0 {
    raise @numeric.OutOfRange("chi2_sf: dof must be > 0")
  }
  if x <= 0.0 {
    return 1.0
  }
  @special.gammaincc(0.5 * dof, 0.5 * x)
}

///|
/// Result of simple linear regression `y = slope * x + intercept`.
#derive(Debug)
pub struct LinRegressResult {
  slope : Double
  intercept : Double
  r_value : Double
  p_value : Double
  std_err : Double
}

///|
/// Ordinary least-squares simple linear regression with two-sided slope p-value.
pub fn linregress(
  x : Array[Double],
  y : Array[Double],
) -> LinRegressResult raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n < 3 {
    raise @numeric.InvalidDimension("linregress: requires equal lengths >= 3")
  }
  let mx = mean(x)
  let my = mean(y)
  let mut sxx = 0.0
  let mut sxy = 0.0
  let mut syy = 0.0
  for i = 0; i < n; i = i + 1 {
    let dx = x[i] - mx
    let dy = y[i] - my
    sxx += dx * dx
    sxy += dx * dy
    syy += dy * dy
  }
  if sxx <= 1.0e-30 {
    raise @numeric.InvalidInput("linregress: zero variance in x")
  }
  let slope = sxy / sxx
  let intercept = my - slope * mx
  let r = if syy > 1.0e-30 {
    @numeric.clamp(sxy / (sxx * syy).sqrt(), -1.0, 1.0)
  } else {
    0.0
  }
  let dof = (n - 2).to_double()
  let mut ss_res = 0.0
  for i = 0; i < n; i = i + 1 {
    let e = y[i] - (slope * x[i] + intercept)
    ss_res += e * e
  }
  let std_err = (ss_res / (dof * sxx)).sqrt()
  let p_value = if (1.0 - r * r).abs() <= 1.0e-15 {
    0.0
  } else {
    let t_stat = r.abs() * (dof / (1.0 - r * r)).sqrt()
    2.0 * (1.0 - student_t_cdf(t_stat, dof))
  }
  { slope, intercept, r_value: r, p_value, std_err }
}

///|
/// Result of Principal Component Analysis (PCA).
#derive(Debug)
pub struct PcaResult {
  components : @matrix.Matrix // k x p principal axes (rows)
  explained_variance : Array[Double]
  explained_variance_ratio : Array[Double]
  mean : Array[Double]
  transformed : @matrix.Matrix // n x k scores
}

///|
/// Principal Component Analysis via SVD of mean-centered `n_samples x n_features` matrix.
pub fn pca(
  data : @matrix.Matrix,
  n_components? : Int,
) -> PcaResult raise @numeric.NumericError {
  let n = data.rows()
  let p = data.cols()
  if n < 2 || p == 0 {
    raise @numeric.InvalidDimension("pca: requires at least 2 samples and 1 feature")
  }
  let max_k = @cmp.minimum(n, p)
  let k = match n_components {
    Some(v) =>
      if v < 1 || v > max_k {
        raise @numeric.OutOfRange("pca: n_components must be in [1, min(n, p)]")
      } else {
        v
      }
    None => max_k
  }
  let col_means = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s += data.unsafe_get(i, j)
    }
    col_means[j] = s / n.to_double()
  }
  let centered = @matrix.Matrix::zeros(n, p)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < p; j = j + 1 {
      centered.unsafe_set(i, j, data.unsafe_get(i, j) - col_means[j])
    }
  }
  let dec = @linalg.svd(centered)
  let denom = (n - 1).to_double()
  let mut total_var = 0.0
  for sv in dec.s {
    total_var += sv * sv / denom
  }
  let exp_var = Array::makei(k, fn(i) { dec.s[i] * dec.s[i] / denom })
  let exp_ratio = Array::makei(k, fn(i) {
    if total_var > 1.0e-30 { exp_var[i] / total_var } else { 0.0 }
  })
  let comps = @matrix.Matrix::zeros(k, p)
  for i = 0; i < k; i = i + 1 {
    for j = 0; j < p; j = j + 1 {
      comps.unsafe_set(i, j, dec.vt.unsafe_get(i, j))
    }
  }
  let transformed = centered.mat_mul(comps.transpose())
  {
    components: comps,
    explained_variance: exp_var,
    explained_variance_ratio: exp_ratio,
    mean: col_means,
    transformed,
  }
}

///|
/// Result of a statistical hypothesis test.
#derive(Debug)
pub struct TestResult {
  statistic : Double
  p_value : Double
  dof : Double
}

///|
/// One-sample two-sided Student-t test of `H0: mean(x) == popmean`.
pub fn ttest_1samp(
  x : Array[Double],
  popmean : Double,
) -> TestResult raise @numeric.NumericError {
  let n = x.length()
  if n < 2 {
    raise @numeric.InvalidInput("ttest_1samp: requires at least 2 samples")
  }
  let m = mean(x)
  let s = std_dev(x)
  let se = s / n.to_double().sqrt()
  let dof = (n - 1).to_double()
  if se <= 1.0e-30 {
    return { statistic: 0.0, p_value: 1.0, dof }
  }
  let t = (m - popmean) / se
  let p = 2.0 * (1.0 - student_t_cdf(t.abs(), dof))
  { statistic: t, p_value: p, dof }
}

///|
/// Welch's two-sample unequal-variance t-test (`H0: mean(x) == mean(y)`).
pub fn ttest_ind(
  x : Array[Double],
  y : Array[Double],
) -> TestResult raise @numeric.NumericError {
  let nx = x.length().to_double()
  let ny = y.length().to_double()
  if x.length() < 2 || y.length() < 2 {
    raise @numeric.InvalidInput("ttest_ind: requires >= 2 samples in each group")
  }
  let vx = variance(x)
  let vy = variance(y)
  let vn1 = vx / nx
  let vn2 = vy / ny
  let se = (vn1 + vn2).sqrt()
  let dof = (vn1 + vn2) * (vn1 + vn2) /
    (vn1 * vn1 / (nx - 1.0) + vn2 * vn2 / (ny - 1.0))
  let t = (mean(x) - mean(y)) / se
  let p = 2.0 * (1.0 - student_t_cdf(t.abs(), dof))
  { statistic: t, p_value: p, dof }
}

///|
/// Pearson chi-squared goodness-of-fit test.
pub fn chi2_test(
  observed : Array[Double],
  expected : Array[Double],
) -> TestResult raise @numeric.NumericError {
  let n = observed.length()
  if n != expected.length() || n < 2 {
    raise @numeric.InvalidDimension("chi2_test: equal lengths >= 2 required")
  }
  let mut stat = 0.0
  for i = 0; i < n; i = i + 1 {
    if expected[i] <= 0.0 {
      raise @numeric.InvalidInput("chi2_test: expected frequencies must be > 0")
    }
    let d = observed[i] - expected[i]
    stat += d * d / expected[i]
  }
  let dof = (n - 1).to_double()
  { statistic: stat, p_value: chi2_sf(stat, dof), dof }
}
