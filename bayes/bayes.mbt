///|
/// Bayesian inference & black-box optimization:
/// - Gaussian Process Regression (RBF, Matern-3/2, Matern-5/2 kernels, Cholesky posterior & log marginal likelihood)
/// - Bayesian Optimization (GP surrogate with Expected Improvement / UCB acquisition)
/// - TPE (Tree-structured Parzen Estimator, Optuna-style adaptive hyperparameter/materials optimization)
/// - General Metropolis-Hastings MCMC sampler.

///|
/// Covariance kernel family for `GaussianProcess`.
#derive(Eq, Debug)
pub(all) enum Kernel {
  Rbf(Double, Double) // length_scale, signal_variance
  Matern32(Double, Double)
  Matern52(Double, Double)
}

///|
fn eval_kernel(kernel : Kernel, x1 : Array[Double], x2 : Array[Double]) -> Double {
  let mut r2 = 0.0
  for i = 0; i < x1.length(); i = i + 1 {
    let d = x1[i] - x2[i]
    r2 += d * d
  }
  match kernel {
    Rbf(l, var_s) => var_s * @math.exp(-0.5 * r2 / (l * l))
    Matern32(l, var_s) => {
      let s3r = (3.0 * r2).sqrt() / l
      var_s * (1.0 + s3r) * @math.exp(-s3r)
    }
    Matern52(l, var_s) => {
      let r = r2.sqrt() / l
      let s5r = (5.0).sqrt() * r
      var_s * (1.0 + s5r + 5.0 / 3.0 * r * r) * @math.exp(-s5r)
    }
  }
}

///|
/// Fitted Gaussian Process Regression model.
#derive(Debug)
pub struct GaussianProcess {
  kernel : Kernel
  noise_var : Double
  x_train : Array[Array[Double]]
  alpha : Array[Double] // (K + sigma^2 I)^-1 * y
  chol : @linalg.CholeskyResult
  log_marginal_likelihood : Double
}

///|
/// Fits an exact Gaussian Process to `(x_train, y_train)` via Cholesky factorization.
pub fn GaussianProcess::fit(
  x_train : Array[Array[Double]],
  y_train : Array[Double],
  kernel? : Kernel = Kernel::Matern52(1.0, 1.0),
  noise_var? : Double = 1.0e-6,
) -> GaussianProcess raise @numeric.NumericError {
  let n = x_train.length()
  if n == 0 || n != y_train.length() {
    raise @numeric.InvalidDimension("GaussianProcess::fit: x/y size mismatch")
  }
  let k_mat = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = i; j < n; j = j + 1 {
      let kij = eval_kernel(kernel, x_train[i], x_train[j])
      let v = if i == j { kij + @cmp.maximum(noise_var, 1.0e-10) } else { kij }
      k_mat.unsafe_set(i, j, v)
      k_mat.unsafe_set(j, i, v)
    }
  }
  let chol = @linalg.cholesky(k_mat)
  let alpha = @linalg.cholesky_solve(chol, y_train)
  let mut y_alpha = 0.0
  let mut log_det = 0.0
  for i = 0; i < n; i = i + 1 {
    y_alpha += y_train[i] * alpha[i]
    log_det += @math.ln(chol.l.unsafe_get(i, i))
  }
  let lml = -0.5 * y_alpha - log_det - 0.5 * n.to_double() * @math.ln(@numeric.TAU)
  {
    kernel,
    noise_var,
    x_train: x_train.map(fn(p) { p.copy() }),
    alpha,
    chol,
    log_marginal_likelihood: lml,
  }
}

///|
/// Predicts posterior `(mean, std)` at a single query point `x`.
pub fn GaussianProcess::predict_one(
  self : GaussianProcess,
  x : Array[Double],
) -> (Double, Double) {
  let n = self.x_train.length()
  let k_star = Array::makei(n, fn(i) { eval_kernel(self.kernel, x, self.x_train[i]) })
  let mut mean = 0.0
  for i = 0; i < n; i = i + 1 {
    mean += k_star[i] * self.alpha[i]
  }
  // Forward solve L * v = k_star
  let v = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = k_star[i]
    for j = 0; j < i; j = j + 1 {
      s -= self.chol.l.unsafe_get(i, j) * v[j]
    }
    v[i] = s / self.chol.l.unsafe_get(i, i)
  }
  let mut v_sq = 0.0
  for vi in v {
    v_sq += vi * vi
  }
  let k_xx = eval_kernel(self.kernel, x, x)
  let var_pred = @cmp.maximum(0.0, k_xx - v_sq)
  (mean, var_pred.sqrt())
}

///|
/// Predicts posterior `(means, stds)` for an array of query points.
pub fn GaussianProcess::predict(
  self : GaussianProcess,
  xs : Array[Array[Double]],
) -> (Array[Double], Array[Double]) {
  let m = xs.length()
  let means = Array::make(m, 0.0)
  let stds = Array::make(m, 0.0)
  for i = 0; i < m; i = i + 1 {
    let (mu, sd) = self.predict_one(xs[i])
    means[i] = mu
    stds[i] = sd
  }
  (means, stds)
}

///|
/// Acquisition function for GP Bayesian optimization (minimization).
#derive(Eq, Debug)
pub(all) enum Acquisition {
  ExpectedImprovement(Double) // exploration jitter xi
  LowerConfidenceBound(Double) // kappa > 0
}

///|
/// Result of Bayesian Optimization or TPE black-box minimization.
#derive(Debug)
pub struct BayesOptResult {
  best_x : Array[Double]
  best_y : Double
  x_history : Array[Array[Double]]
  y_history : Array[Double]
}

///|
fn std_normal_pdf(z : Double) -> Double {
  @math.exp(-0.5 * z * z) / (@numeric.SQRT_2 * @numeric.SQRT_PI)
}

///|
fn std_normal_cdf(z : Double) -> Double {
  0.5 * (1.0 + @special.erf(z / @numeric.SQRT_2))
}

///|
/// Gaussian-Process Bayesian Optimization minimizing black-box `f` over box `[lower, upper]`.
pub fn bayesian_optimize(
  f : (Array[Double]) -> Double,
  lower : Array[Double],
  upper : Array[Double],
  n_init? : Int = 8,
  n_iter? : Int = 20,
  kernel? : Kernel = Kernel::Matern52(0.5, 1.0),
  acquisition? : Acquisition = Acquisition::ExpectedImprovement(0.01),
  n_candidates? : Int = 256,
  seed? : UInt64 = 42UL,
) -> BayesOptResult raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || d != upper.length() {
    raise @numeric.InvalidDimension("bayesian_optimize: bounds mismatch")
  }
  let rng = @random.Rng::new(seed)
  let init_unit = @random.latin_hypercube(n_init, d, rng)
  let x_hist : Array[Array[Double]] = []
  let y_hist : Array[Double] = []
  let to_phys = fn(u : Array[Double]) -> Array[Double] {
    Array::makei(d, fn(j) { lower[j] + u[j] * (upper[j] - lower[j]) })
  }
  let mut best_idx = 0
  for i = 0; i < n_init; i = i + 1 {
    let xp = to_phys(init_unit[i])
    let yp = f(xp)
    x_hist.push(init_unit[i]) // store normalized [0,1]^d for well-scaled GP kernel
    y_hist.push(yp)
    if yp < y_hist[best_idx] {
      best_idx = i
    }
  }
  for _step = 0; _step < n_iter; _step = _step + 1 {
    // Standardize y for numerical stability
    let mut y_mean = 0.0
    for y in y_hist {
      y_mean += y
    }
    y_mean /= y_hist.length().to_double()
    let mut y_var = 0.0
    for y in y_hist {
      y_var += (y - y_mean) * (y - y_mean)
    }
    let y_std = @cmp.maximum(1.0e-6, (y_var / y_hist.length().to_double()).sqrt())
    let y_norm = y_hist.map(fn(y) { (y - y_mean) / y_std })
    let y_best_norm = (y_hist[best_idx] - y_mean) / y_std
    let gp = GaussianProcess::fit(x_hist, y_norm, kernel~, noise_var=1.0e-5)

    // Evaluate acquisition over random + local candidates around current best
    let mut best_acq = -1.0e300
    let mut next_u = Array::make(d, 0.5)
    for c = 0; c < n_candidates; c = c + 1 {
      let cand = if c < n_candidates / 3 {
        // Local refinement around current best
        Array::makei(d, fn(j) {
          @numeric.clamp(x_hist[best_idx][j] + rng.normal(std=0.1), 0.0, 1.0)
        })
      } else {
        Array::makei(d, fn(_) { rng.uniform() })
      }
      let (mu, sd) = gp.predict_one(cand)
      let score = match acquisition {
        ExpectedImprovement(xi) =>
          if sd <= 1.0e-12 {
            0.0
          } else {
            let imp = y_best_norm - mu - xi
            let z = imp / sd
            imp * std_normal_cdf(z) + sd * std_normal_pdf(z)
          }
        LowerConfidenceBound(kappa) => -(mu - kappa * sd)
      }
      if score > best_acq {
        best_acq = score
        next_u = cand
      }
    }
    let y_new = f(to_phys(next_u))
    x_hist.push(next_u)
    y_hist.push(y_new)
    if y_new < y_hist[best_idx] {
      best_idx = y_hist.length() - 1
    }
  }
  let phys_hist = x_hist.map(to_phys)
  {
    best_x: phys_hist[best_idx],
    best_y: y_hist[best_idx],
    x_history: phys_hist,
    y_history: y_hist,
  }
}

///|
/// Optuna-style Tree-structured Parzen Estimator (TPE) black-box minimizer over `[lower, upper]`.
/// Splits history into top-`gamma` good trials `l(x)` and remaining trials `g(x)`, proposing candidates
/// that maximize the density ratio `l(x) / g(x)`.
pub fn tpe_optimize(
  f : (Array[Double]) -> Double,
  lower : Array[Double],
  upper : Array[Double],
  n_trials? : Int = 60,
  n_startup? : Int = 15,
  gamma? : Double = 0.15,
  n_candidates? : Int = 24,
  seed? : UInt64 = 42UL,
) -> BayesOptResult raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || d != upper.length() {
    raise @numeric.InvalidDimension("tpe_optimize: bounds mismatch")
  }
  let rng = @random.Rng::new(seed)
  let x_hist : Array[Array[Double]] = []
  let y_hist : Array[Double] = []
  let mut best_idx = 0
  let kde_log_density = fn(
    x : Double,
    centers : Array[Double],
    bw : Double,
    span : Double,
  ) -> Double {
    // Gaussian KDE mixed with uniform prior weight 1.0 (Bergstra et al. 2011 / Optuna TPE)
    let mut sum = 1.0 / span
    let inv_s = 1.0 / bw
    let norm = inv_s / (@numeric.SQRT_2 * @numeric.SQRT_PI)
    for c in centers {
      let z = (x - c) * inv_s
      sum += norm * @math.exp(-0.5 * z * z)
    }
    @math.ln(sum / (centers.length() + 1).to_double())
  }
  for trial = 0; trial < n_trials; trial = trial + 1 {
    let cand_x = if trial < n_startup {
      Array::makei(d, fn(j) { lower[j] + rng.uniform() * (upper[j] - lower[j]) })
    } else {
      // Sort trial indices by objective ascending
      let n_obs = y_hist.length()
      let order = Array::makei(n_obs, fn(i) { i })
      order.sort_by(fn(a, b) {
        if y_hist[a] < y_hist[b] { -1 } else if y_hist[a] > y_hist[b] { 1 } else { 0 }
      })
      let n_good = @cmp.maximum(1, (gamma * n_obs.to_double()).to_int())
      let next_pt = Array::make(d, 0.0)
      for j = 0; j < d; j = j + 1 {
        let span = upper[j] - lower[j]
        let good_vals = Array::makei(n_good, fn(i) { x_hist[order[i]][j] })
        let bad_vals = Array::makei(n_obs - n_good, fn(i) {
          x_hist[order[n_good + i]][j]
        })
        let emp_std = fn(vs : Array[Double]) -> Double {
          if vs.length() <= 1 {
            return 0.2 * span
          }
          let mut m = 0.0
          for v in vs {
            m += v
          }
          m /= vs.length().to_double()
          let mut va = 0.0
          for v in vs {
            va += (v - m) * (v - m)
          }
          (va / vs.length().to_double()).sqrt()
        }
        let sg = emp_std(good_vals)
        let sb = emp_std(bad_vals)
        let bw_good = @numeric.clamp(
          1.06 * sg / @math.pow(n_good.to_double(), 0.2),
          1.0e-3 * span,
          0.25 * span,
        )
        let bw_bad = @numeric.clamp(
          1.06 * sb / @math.pow(@cmp.maximum(1, bad_vals.length()).to_double(), 0.2),
          1.0e-3 * span,
          0.35 * span,
        )
        let mut best_ratio = -1.0e300
        let mut best_xj = good_vals[0]
        for _c = 0; _c < n_candidates; _c = _c + 1 {
          let xj = if rng.uniform() < 1.0 / (n_good + 1).to_double() {
            lower[j] + rng.uniform() * span
          } else {
            let pick = good_vals[rng.int_range(0, n_good)]
            @numeric.clamp(pick + rng.normal(std=bw_good), lower[j], upper[j])
          }
          let ratio = kde_log_density(xj, good_vals, bw_good, span) -
            kde_log_density(xj, bad_vals, bw_bad, span)
          if ratio > best_ratio {
            best_ratio = ratio
            best_xj = xj
          }
        }
        next_pt[j] = best_xj
      }
      next_pt
    }
    let y = f(cand_x)
    x_hist.push(cand_x)
    y_hist.push(y)
    if y < y_hist[best_idx] {
      best_idx = trial
    }
  }
  {
    best_x: x_hist[best_idx],
    best_y: y_hist[best_idx],
    x_history: x_hist,
    y_history: y_hist,
  }
}

///|
/// Result of general Metropolis-Hastings MCMC sampling.
#derive(Debug)
pub struct McmcChain {
  samples : Array[Array[Double]]
  means : Array[Double]
  stds : Array[Double]
  acceptance_rate : Double
}

///|
/// General Metropolis-Hastings MCMC sampler for arbitrary unnormalized `log_prob(x)`.
pub fn metropolis_hastings(
  log_prob : (Array[Double]) -> Double,
  x0 : Array[Double],
  step_sizes : Array[Double],
  n_steps? : Int = 2000,
  burn_in? : Int = 400,
  seed? : UInt64 = 42UL,
) -> McmcChain raise @numeric.NumericError {
  let d = x0.length()
  if d == 0 || d != step_sizes.length() || n_steps <= burn_in {
    raise @numeric.InvalidInput("metropolis_hastings: invalid dimensions or steps")
  }
  let rng = @random.Rng::new(seed)
  let mut curr = x0.copy()
  let mut curr_lp = log_prob(curr)
  let kept : Array[Array[Double]] = []
  let mut accepted = 0
  for step = 0; step < n_steps; step = step + 1 {
    let cand = Array::makei(d, fn(j) { curr[j] + rng.normal(std=step_sizes[j]) })
    let cand_lp = log_prob(cand)
    let log_a = cand_lp - curr_lp
    if @numeric.is_finite(cand_lp) &&
      (log_a >= 0.0 || @math.ln(@cmp.maximum(1.0e-300, rng.uniform())) < log_a) {
      curr = cand
      curr_lp = cand_lp
      accepted += 1
    }
    if step >= burn_in {
      kept.push(curr.copy())
    }
  }
  let m = kept.length().to_double()
  let means = Array::make(d, 0.0)
  for s in kept {
    for j = 0; j < d; j = j + 1 {
      means[j] += s[j]
    }
  }
  for j = 0; j < d; j = j + 1 {
    means[j] /= m
  }
  let stds = Array::make(d, 0.0)
  for s in kept {
    for j = 0; j < d; j = j + 1 {
      let diff = s[j] - means[j]
      stds[j] += diff * diff
    }
  }
  for j = 0; j < d; j = j + 1 {
    stds[j] = (stds[j] / m).sqrt()
  }
  {
    samples: kept,
    means,
    stds,
    acceptance_rate: accepted.to_double() / n_steps.to_double(),
  }
}
