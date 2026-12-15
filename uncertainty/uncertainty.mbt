///|
/// Uncertainty quantification: analytical error propagation (`UFloat` & correlated covariance),
/// Monte Carlo propagation, non-parametric bootstrap, and Sobol global sensitivity analysis.

///|
/// Measurement value with 1-sigma standard uncertainty (`nominal +/- std_dev`).
#derive(Eq, Debug)
pub(all) struct UFloat {
  nominal : Double
  std_dev : Double
}

///|
pub fn UFloat::new(nominal : Double, std_dev : Double) -> UFloat {
  { nominal, std_dev: std_dev.abs() }
}

///|
pub fn UFloat::exact(nominal : Double) -> UFloat {
  { nominal, std_dev: 0.0 }
}

///|
/// Independent-variable first-order Gaussian error propagation.
pub impl Add for UFloat with fn add(self, other) {
  {
    nominal: self.nominal + other.nominal,
    std_dev: @math.hypot(self.std_dev, other.std_dev),
  }
}

///|
pub impl Sub for UFloat with fn sub(self, other) {
  {
    nominal: self.nominal - other.nominal,
    std_dev: @math.hypot(self.std_dev, other.std_dev),
  }
}

///|
pub impl Neg for UFloat with fn neg(self) {
  { nominal: -self.nominal, std_dev: self.std_dev }
}

///|
pub impl Mul for UFloat with fn mul(self, other) {
  {
    nominal: self.nominal * other.nominal,
    std_dev: @math.hypot(
      other.nominal * self.std_dev,
      self.nominal * other.std_dev,
    ),
  }
}

///|
pub impl Div for UFloat with fn div(self, other) {
  let val = self.nominal / other.nominal
  let d1 = self.std_dev / other.nominal
  let d2 = self.nominal * other.std_dev / (other.nominal * other.nominal)
  { nominal: val, std_dev: @math.hypot(d1, d2) }
}

///|
pub fn UFloat::pow(self : UFloat, p : Double) -> UFloat {
  let val = @math.pow(self.nominal, p)
  let deriv = p * @math.pow(self.nominal, p - 1.0)
  { nominal: val, std_dev: (deriv * self.std_dev).abs() }
}

///|
pub fn UFloat::sqrt(self : UFloat) -> UFloat {
  let s = self.nominal.sqrt()
  { nominal: s, std_dev: self.std_dev / (2.0 * s) }
}

///|
pub fn UFloat::exp(self : UFloat) -> UFloat {
  let e = @math.exp(self.nominal)
  { nominal: e, std_dev: (e * self.std_dev).abs() }
}

///|
pub fn UFloat::ln(self : UFloat) -> UFloat {
  { nominal: @math.ln(self.nominal), std_dev: (self.std_dev / self.nominal).abs() }
}

///|
/// First-order correlated multivariate error propagation: `var(f) = grad^T * cov * grad`.
pub fn propagate_correlated(
  f : (Array[Double]) -> Double,
  means : Array[Double],
  cov : @matrix.Matrix,
) -> UFloat raise @numeric.NumericError {
  let n = means.length()
  if cov.rows() != n || cov.cols() != n {
    raise @numeric.InvalidDimension("propagate_correlated: cov must be n x n")
  }
  let val = f(means)
  let g = @numeric.numerical_gradient(f, means)
  let cg = cov.mat_vec(g)
  let mut var_f = 0.0
  for i = 0; i < n; i = i + 1 {
    var_f += g[i] * cg[i]
  }
  { nominal: val, std_dev: (if var_f > 0.0 { var_f } else { 0.0 }).sqrt() }
}

///|
/// Summary statistics of an empirical uncertainty distribution.
#derive(Debug)
pub struct UncertaintySummary {
  mean : Double
  std_dev : Double
  median : Double
  ci_low : Double
  ci_high : Double
}

///|
fn summarize_samples(
  samples : Array[Double],
) -> UncertaintySummary raise @numeric.NumericError {
  {
    mean: @stats.mean(samples),
    std_dev: @stats.std_dev(samples),
    median: @stats.median(samples),
    ci_low: @stats.quantile(samples, 0.025),
    ci_high: @stats.quantile(samples, 0.975),
  }
}

///|
/// Monte Carlo uncertainty propagation for independent Gaussian inputs `N(means[i], stds[i]^2)`.
pub fn monte_carlo_propagate(
  f : (Array[Double]) -> Double,
  means : Array[Double],
  stds : Array[Double],
  n_samples? : Int = 2000,
  seed? : UInt64 = 42UL,
) -> UncertaintySummary raise @numeric.NumericError {
  let n = means.length()
  if n != stds.length() || n_samples < 10 {
    raise @numeric.InvalidInput("monte_carlo_propagate: invalid input sizes")
  }
  let rng = @random.Rng::new(seed)
  let ys = Array::make(n_samples, 0.0)
  let draw = Array::make(n, 0.0)
  for s = 0; s < n_samples; s = s + 1 {
    for i = 0; i < n; i = i + 1 {
      draw[i] = rng.normal(mean=means[i], std=stds[i])
    }
    ys[s] = f(draw.copy())
  }
  summarize_samples(ys)
}

///|
/// Non-parametric bootstrap distribution of any scalar statistic `stat_fn(sample)`.
pub fn bootstrap_statistic(
  data : Array[Double],
  stat_fn : (Array[Double]) -> Double,
  n_resamples? : Int = 1000,
  seed? : UInt64 = 42UL,
) -> UncertaintySummary raise @numeric.NumericError {
  let n = data.length()
  if n < 2 || n_resamples < 10 {
    raise @numeric.InvalidInput("bootstrap_statistic: invalid input")
  }
  let rng = @random.Rng::new(seed)
  let stats_out = Array::make(n_resamples, 0.0)
  let buf = Array::make(n, 0.0)
  for b = 0; b < n_resamples; b = b + 1 {
    for i = 0; i < n; i = i + 1 {
      let idx = rng.int_range(0, n)
      buf[i] = data[idx]
    }
    stats_out[b] = stat_fn(buf.copy())
  }
  summarize_samples(stats_out)
}

///|
/// First-order (`S_i`) and total-effect (`S_Ti`) Sobol global sensitivity indices.
#derive(Debug)
pub struct SobolIndices {
  first_order : Array[Double]
  total_order : Array[Double]
  output_variance : Double
}

///|
/// Variance-based Sobol global sensitivity analysis (Saltelli / Jansen estimator) over `[lower, upper]`.
pub fn sobol_sensitivity(
  f : (Array[Double]) -> Double,
  lower : Array[Double],
  upper : Array[Double],
  n_base? : Int = 512,
  seed? : UInt64 = 42UL,
) -> SobolIndices raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || d != upper.length() || n_base < 16 {
    raise @numeric.InvalidInput("sobol_sensitivity: invalid dimensions or n_base")
  }
  let rng = @random.Rng::new(seed)
  let a_pts = @random.latin_hypercube(n_base, d, rng)
  let b_pts = @random.latin_hypercube(n_base, d, rng)
  // Pre-scale A and B once in-place into physical coordinates
  let spans = FixedArray::makei(d, fn(j) { upper.unsafe_get(j) - lower.unsafe_get(j) })
  for i = 0; i < n_base; i = i + 1 {
    let ai = a_pts.unsafe_get(i)
    let bi = b_pts.unsafe_get(i)
    for j = 0; j < d; j = j + 1 {
      let lo = lower.unsafe_get(j)
      let sp = spans.unsafe_get(j)
      ai.unsafe_set(j, lo + ai.unsafe_get(j) * sp)
      bi.unsafe_set(j, lo + bi.unsafe_get(j) * sp)
    }
  }
  let ya = Array::makei(n_base, fn(i) { f(a_pts.unsafe_get(i).copy()) })
  let yb = Array::makei(n_base, fn(i) { f(b_pts.unsafe_get(i).copy()) })
  let all_y = Array::make(2 * n_base, 0.0)
  for i = 0; i < n_base; i = i + 1 {
    all_y.unsafe_set(i, ya.unsafe_get(i))
    all_y.unsafe_set(n_base + i, yb.unsafe_get(i))
  }
  let total_var = @stats.variance(all_y, ddof=0)
  if total_var <= 1.0e-30 {
    return {
      first_order: Array::make(d, 0.0),
      total_order: Array::make(d, 0.0),
      output_variance: 0.0,
    }
  }
  let sum_s1 = FixedArray::make(d, 0.0)
  let sum_st = FixedArray::make(d, 0.0)
  let ab_phys = Array::make(d, 0.0)
  for i = 0; i < n_base; i = i + 1 {
    let ai = a_pts.unsafe_get(i)
    let bi = b_pts.unsafe_get(i)
    let ya_i = ya.unsafe_get(i)
    let yb_i = yb.unsafe_get(i)
    for j = 0; j < d; j = j + 1 {
      ab_phys.unsafe_set(j, ai.unsafe_get(j))
    }
    for j = 0; j < d; j = j + 1 {
      // A_B^(j): row i of A with column j swapped to B[i][j]
      let orig = ab_phys.unsafe_get(j)
      ab_phys.unsafe_set(j, bi.unsafe_get(j))
      let y_ab = f(ab_phys.copy())
      ab_phys.unsafe_set(j, orig)
      // Saltelli first-order and Jansen total-effect estimators
      sum_s1.unsafe_set(j, sum_s1.unsafe_get(j) + yb_i * (y_ab - ya_i))
      let diff = ya_i - y_ab
      sum_st.unsafe_set(j, sum_st.unsafe_get(j) + diff * diff)
    }
  }
  let inv_n_var = 1.0 / (n_base.to_double() * total_var)
  let s1 = Array::makei(d, fn(j) { sum_s1.unsafe_get(j) * inv_n_var })
  let st = Array::makei(d, fn(j) { 0.5 * sum_st.unsafe_get(j) * inv_n_var })
  { first_order: s1, total_order: st, output_variance: total_var }
}
