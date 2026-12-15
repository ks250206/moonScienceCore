///|
/// Multiple testing corrections (Benjamini-Hochberg FDR, Holm-Bonferroni FWER)
/// and Bias-Corrected and Accelerated (BCa) bootstrap confidence intervals.

///|
fn validate_pvalues(
  p_values : Array[Double],
  caller : String,
) -> Unit raise @numeric.NumericError {
  for p in p_values {
    if !@numeric.is_finite(p) || p < 0.0 || p > 1.0 {
      raise @numeric.OutOfRange(
        "\{caller}: all p-values must be finite and in [0, 1]",
      )
    }
  }
}

///|
/// Benjamini-Hochberg step-up FDR-adjusted p-values.
///
/// Validates all `p in [0, 1]`, sorts ascending, computes
/// `q_(i) = min(1.0, min_{j >= i} (m / j) * p_(j))` (1-based `j`),
/// and restores the original input order. Matches `scipy.stats.false_discovery_control(ps, method='bh')`.
pub fn adjust_pvalues_bh(
  p_values : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  validate_pvalues(p_values, "stats::adjust_pvalues_bh")
  let m = p_values.length()
  if m == 0 {
    return []
  }
  let order = Array::makei(m, fn(i) { i })
  order.sort_by(fn(a, b) {
    let pa = p_values[a]
    let pb = p_values[b]
    if pa < pb {
      -1
    } else if pa > pb {
      1
    } else if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  let out = Array::make(m, 0.0)
  let mf = m.to_double()
  let mut running_min = 1.0
  for i = m - 1; i >= 0; i = i - 1 {
    let idx = order[i]
    let rank = (i + 1).to_double()
    let q = mf / rank * p_values[idx]
    if q < running_min {
      running_min = q
    }
    out[idx] = running_min
  }
  out
}

///|
/// Holm-Bonferroni step-down FWER-adjusted p-values.
///
/// Validates all `p in [0, 1]`, sorts ascending, computes
/// `q_(i) = min(1.0, max_{j <= i} (m - j + 1) * p_(j))` (1-based `j`),
/// and restores the original input order.
pub fn adjust_pvalues_holm(
  p_values : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  validate_pvalues(p_values, "stats::adjust_pvalues_holm")
  let m = p_values.length()
  if m == 0 {
    return []
  }
  let order = Array::makei(m, fn(i) { i })
  order.sort_by(fn(a, b) {
    let pa = p_values[a]
    let pb = p_values[b]
    if pa < pb {
      -1
    } else if pa > pb {
      1
    } else if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  let out = Array::make(m, 0.0)
  let mut running_max = 0.0
  for i = 0; i < m; i = i + 1 {
    let idx = order[i]
    let mult = (m - i).to_double()
    let q = mult * p_values[idx]
    if q > running_max {
      running_max = q
    }
    out[idx] = @cmp.minimum(1.0, running_max)
  }
  out
}

///|
/// Result of a Bias-Corrected and Accelerated (BCa) bootstrap confidence interval.
#derive(Debug)
pub struct BcaCiResult {
  estimate : Double
  lower : Double
  upper : Double
  bias_z0 : Double
  acceleration : Double
}

///|
pub impl Show for BcaCiResult with output(self, logger) {
  logger.write_string(
    "BcaCiResult(estimate=\{self.estimate}, lower=\{self.lower}, upper=\{self.upper}, bias_z0=\{self.bias_z0}, acceleration=\{self.acceleration})",
  )
}

///|
/// Computes a two-sided `(1 - alpha)` Bias-Corrected and Accelerated (BCa) bootstrap
/// confidence interval for `statistic(data)`.
///
/// Uses the deterministic Xoshiro256**/SplitMix64 PRNG (`@random.Rng`) for resampling
/// and leave-one-out jackknife replicates to estimate the acceleration parameter `a`.
pub fn bootstrap_bca_ci(
  data : Array[Double],
  statistic : (Array[Double]) -> Double,
  alpha? : Double = 0.05,
  n_resamples? : Int = 2000,
  seed? : UInt64 = 42UL,
) -> BcaCiResult raise @numeric.NumericError {
  let n = data.length()
  if n < 3 {
    raise @numeric.InvalidInput(
      "stats::bootstrap_bca_ci: requires data.length() >= 3",
    )
  }
  if !@numeric.is_finite(alpha) || alpha <= 0.0 || alpha >= 1.0 {
    raise @numeric.OutOfRange(
      "stats::bootstrap_bca_ci: alpha must be finite and in (0, 1)",
    )
  }
  if n_resamples < 100 {
    raise @numeric.OutOfRange(
      "stats::bootstrap_bca_ci: n_resamples must be >= 100",
    )
  }
  let theta_hat = statistic(data.copy())
  if !@numeric.is_finite(theta_hat) {
    raise @numeric.NumericalInstability(
      "stats::bootstrap_bca_ci: statistic(data) is not finite",
    )
  }

  // Generate bootstrap replicates with deterministic Xoshiro256**/SplitMix64 PRNG
  let rng = @random.Rng::new(seed)
  let boot = Array::make(n_resamples, 0.0)
  let sample = Array::make(n, 0.0)
  let mut n_below = 0
  let mut all_equal_hat = true
  for b = 0; b < n_resamples; b = b + 1 {
    for j = 0; j < n; j = j + 1 {
      let idx = rng.int_range(0, n)
      sample.unsafe_set(j, data.unsafe_get(idx))
    }
    let val = statistic(sample)
    boot.unsafe_set(b, val)
    if val < theta_hat {
      n_below += 1
    }
    if val != theta_hat {
      all_equal_hat = false
    }
  }
  boot.sort()
  if all_equal_hat || boot[0] == boot[n_resamples - 1] {
    return {
      estimate: theta_hat,
      lower: theta_hat,
      upper: theta_hat,
      bias_z0: 0.0,
      acceleration: 0.0,
    }
  }

  // Bias-correction parameter z0 = Phi^{-1}(prop_below)
  let b_f = n_resamples.to_double()
  let eps = 0.5 / b_f
  let prop_below = @numeric.clamp(n_below.to_double() / b_f, eps, 1.0 - eps)
  let z0 = normal_ppf(prop_below)

  // Jackknife leave-one-out statistics and acceleration parameter a
  let jack = Array::make(n, 0.0)
  let jack_sample = Array::make(n - 1, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut dst = 0
    for j = 0; j < n; j = j + 1 {
      if j != i {
        jack_sample.unsafe_set(dst, data.unsafe_get(j))
        dst += 1
      }
    }
    jack.unsafe_set(i, statistic(jack_sample))
  }
  let theta_bar = mean(jack)
  let mut max_abs_d = 0.0
  for i = 0; i < n; i = i + 1 {
    let ad = (theta_bar - jack.unsafe_get(i)).abs()
    if ad > max_abs_d {
      max_abs_d = ad
    }
  }
  let accel = if max_abs_d == 0.0 {
    0.0
  } else {
    let inv_scale = 1.0 / max_abs_d
    let mut sum_sq = 0.0
    let mut sum_cube = 0.0
    for i = 0; i < n; i = i + 1 {
      let u = (theta_bar - jack.unsafe_get(i)) * inv_scale
      let u2 = u * u
      sum_sq += u2
      sum_cube += u2 * u
    }
    if sum_sq == 0.0 {
      0.0
    } else {
      sum_cube / (6.0 * sum_sq * sum_sq.sqrt())
    }
  }

  // Adjusted BCa quantiles
  let z_lo = normal_ppf(0.5 * alpha)
  let z_hi = normal_ppf(1.0 - 0.5 * alpha)
  let adj_alpha = fn(z_a : Double) -> Double {
    let num = z0 + z_a
    let den = 1.0 - accel * num
    if den <= 1.0e-12 {
      if num >= 0.0 {
        1.0
      } else {
        0.0
      }
    } else {
      let arg = z0 + num / den
      @numeric.clamp(0.5 * (1.0 + @special.erf(arg / @numeric.SQRT_2)), 0.0, 1.0)
    }
  }
  let a1 = adj_alpha(z_lo)
  let a2 = adj_alpha(z_hi)
  let p_lo = @cmp.minimum(a1, a2)
  let p_hi = @cmp.maximum(a1, a2)
  let lower = quantile_from_sorted(boot, p_lo)
  let upper = quantile_from_sorted(boot, p_hi)
  { estimate: theta_hat, lower, upper, bias_z0: z0, acceleration: accel }
}
