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
/// Fitted Gaussian Process Regression model.
#derive(Debug)
pub struct GaussianProcess {
  kernel : Kernel
  noise_var : Double
  x_train : Array[Array[Double]]
  alpha : Array[Double] // (K + sigma^2 I)^-1 * y
  chol : @linalg.CholeskyResult
  log_marginal_likelihood : Double
  priv dim : Int
  priv x_flat : FixedArray[Double]
  priv inv_l_diag : FixedArray[Double]
  priv v_buf : FixedArray[Double]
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
  let d = x_train[0].length()
  let x_flat = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let xi = x_train.unsafe_get(i)
    let off = i * d
    for k = 0; k < d; k = k + 1 {
      x_flat.unsafe_set(off + k, xi.unsafe_get(k))
    }
  }
  let k_mat = @matrix.Matrix::zeros(n, n)
  let k_raw = k_mat.raw_data()
  let jitter = @cmp.maximum(noise_var, 1.0e-10)
  // Hoist kernel family dispatch outside the O(n^2) Gram matrix loop
  match kernel {
    Rbf(l, var_s) => {
      let neg_half_inv_l2 = -0.5 / (l * l)
      let diag_v = var_s + jitter
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let row_i = i * n
        k_raw.unsafe_set(row_i + i, diag_v)
        for j = i + 1; j < n; j = j + 1 {
          let xj_off = j * d
          let mut r2 = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = x_flat.unsafe_get(xi_off + k) - x_flat.unsafe_get(xj_off + k)
            r2 += diff * diff
          }
          let kij = var_s * @math.exp(neg_half_inv_l2 * r2)
          k_raw.unsafe_set(row_i + j, kij)
          k_raw.unsafe_set(j * n + i, kij)
        }
      }
    }
    Matern32(l, var_s) => {
      let s3_inv_l = (3.0).sqrt() / l
      let diag_v = var_s + jitter
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let row_i = i * n
        k_raw.unsafe_set(row_i + i, diag_v)
        for j = i + 1; j < n; j = j + 1 {
          let xj_off = j * d
          let mut r2 = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = x_flat.unsafe_get(xi_off + k) - x_flat.unsafe_get(xj_off + k)
            r2 += diff * diff
          }
          let s3r = s3_inv_l * r2.sqrt()
          let kij = var_s * (1.0 + s3r) * @math.exp(-s3r)
          k_raw.unsafe_set(row_i + j, kij)
          k_raw.unsafe_set(j * n + i, kij)
        }
      }
    }
    Matern52(l, var_s) => {
      let inv_l = 1.0 / l
      let s5 = (5.0).sqrt()
      let diag_v = var_s + jitter
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let row_i = i * n
        k_raw.unsafe_set(row_i + i, diag_v)
        for j = i + 1; j < n; j = j + 1 {
          let xj_off = j * d
          let mut r2 = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = x_flat.unsafe_get(xi_off + k) - x_flat.unsafe_get(xj_off + k)
            r2 += diff * diff
          }
          let r = r2.sqrt() * inv_l
          let s5r = s5 * r
          let kij = var_s * (1.0 + s5r + (5.0 / 3.0) * r * r) * @math.exp(-s5r)
          k_raw.unsafe_set(row_i + j, kij)
          k_raw.unsafe_set(j * n + i, kij)
        }
      }
    }
  }
  let chol = @linalg.cholesky(k_mat)
  let alpha = @linalg.cholesky_solve(chol, y_train)
  let inv_l_diag = FixedArray::make(n, 0.0)
  let l_raw = chol.l.raw_data()
  let mut y_alpha = 0.0
  let mut log_det = 0.0
  for i = 0; i < n; i = i + 1 {
    let lii = l_raw.unsafe_get(i * n + i)
    inv_l_diag.unsafe_set(i, 1.0 / lii)
    y_alpha += y_train.unsafe_get(i) * alpha.unsafe_get(i)
    log_det += @math.ln(lii)
  }
  let lml = -0.5 * y_alpha - log_det - 0.5 * n.to_double() * @math.ln(@numeric.TAU)
  {
    kernel,
    noise_var,
    x_train: x_train.map(fn(p) { p.copy() }),
    alpha,
    chol,
    log_marginal_likelihood: lml,
    dim: d,
    x_flat,
    inv_l_diag,
    v_buf: FixedArray::make(n, 0.0),
  }
}

///|
/// Predicts posterior `(mean, std)` at a single query point `x` with zero heap allocations.
pub fn GaussianProcess::predict_one(
  self : GaussianProcess,
  x : Array[Double],
) -> (Double, Double) {
  let n = self.x_train.length()
  let d = self.dim
  let x_flat = self.x_flat
  let l_raw = self.chol.l.raw_data()
  let inv_l_diag = self.inv_l_diag
  let v_buf = self.v_buf
  let alpha = self.alpha
  let mut mean = 0.0
  let mut v_sq = 0.0
  let var_s = match self.kernel {
    Rbf(l, vs) => {
      let neg_half_inv_l2 = -0.5 / (l * l)
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = x.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
          r2 += diff * diff
        }
        let ki = vs * @math.exp(neg_half_inv_l2 * r2)
        mean += ki * alpha.unsafe_get(i)
        let l_row = i * n
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_raw.unsafe_get(l_row + j) * v_buf.unsafe_get(j)
        }
        let vi = s * inv_l_diag.unsafe_get(i)
        v_buf.unsafe_set(i, vi)
        v_sq += vi * vi
      }
      vs
    }
    Matern32(l, vs) => {
      let s3_inv_l = (3.0).sqrt() / l
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = x.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
          r2 += diff * diff
        }
        let s3r = s3_inv_l * r2.sqrt()
        let ki = vs * (1.0 + s3r) * @math.exp(-s3r)
        mean += ki * alpha.unsafe_get(i)
        let l_row = i * n
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_raw.unsafe_get(l_row + j) * v_buf.unsafe_get(j)
        }
        let vi = s * inv_l_diag.unsafe_get(i)
        v_buf.unsafe_set(i, vi)
        v_sq += vi * vi
      }
      vs
    }
    Matern52(l, vs) => {
      let inv_l = 1.0 / l
      let s5 = (5.0).sqrt()
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = x.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
          r2 += diff * diff
        }
        let r = r2.sqrt() * inv_l
        let s5r = s5 * r
        let ki = vs * (1.0 + s5r + (5.0 / 3.0) * r * r) * @math.exp(-s5r)
        mean += ki * alpha.unsafe_get(i)
        let l_row = i * n
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_raw.unsafe_get(l_row + j) * v_buf.unsafe_get(j)
        }
        let vi = s * inv_l_diag.unsafe_get(i)
        v_buf.unsafe_set(i, vi)
        v_sq += vi * vi
      }
      vs
    }
  }
  let var_pred = @cmp.maximum(0.0, var_s - v_sq)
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
/// Evaluates kernel `k(a[a_off..a_off+d], b[b_off..b_off+d])` on flat `FixedArray`s.
fn eval_kernel_flat(
  kernel : Kernel,
  a : FixedArray[Double],
  a_off : Int,
  b : FixedArray[Double],
  b_off : Int,
  d : Int,
) -> Double {
  let mut r2 = 0.0
  for k = 0; k < d; k = k + 1 {
    let diff = a.unsafe_get(a_off + k) - b.unsafe_get(b_off + k)
    r2 += diff * diff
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
      var_s * (1.0 + s5r + (5.0 / 3.0) * r * r) * @math.exp(-s5r)
    }
  }
}

///|
/// Appends row `m` (0-based, current size `m` -> `m + 1`) to incremental Cholesky factor `l_mat`
/// (stored with row stride `stride`) in `O(m^2)` instead of `O(m^3)` refactorization.
fn incremental_cholesky_append(
  kernel : Kernel,
  noise_var : Double,
  x_flat : FixedArray[Double],
  d : Int,
  l_mat : FixedArray[Double],
  inv_l_diag : FixedArray[Double],
  stride : Int,
  m : Int,
) -> Unit raise @numeric.NumericError {
  let xm_off = m * d
  let row_m = m * stride
  let mut row_sq = 0.0
  for j = 0; j < m; j = j + 1 {
    let kmj = eval_kernel_flat(kernel, x_flat, xm_off, x_flat, j * d, d)
    let row_j = j * stride
    let mut s = kmj
    for t = 0; t < j; t = t + 1 {
      s -= l_mat.unsafe_get(row_j + t) * l_mat.unsafe_get(row_m + t)
    }
    let lmj = s * inv_l_diag.unsafe_get(j)
    l_mat.unsafe_set(row_m + j, lmj)
    row_sq += lmj * lmj
  }
  let var_s = match kernel {
    Rbf(_, vs) => vs
    Matern32(_, vs) => vs
    Matern52(_, vs) => vs
  }
  let diag = var_s + @cmp.maximum(noise_var, 1.0e-10) - row_sq
  if diag <= 0.0 {
    raise @numeric.SingularMatrix("incremental_cholesky_append: matrix not positive definite")
  }
  let lmm = diag.sqrt()
  l_mat.unsafe_set(row_m + m, lmm)
  inv_l_diag.unsafe_set(m, 1.0 / lmm)
}

///|
/// Solves `(L L^T) * alpha = rhs` in-place into `alpha` (using `z_buf`) for prefix size `n`
/// with row stride `stride` in `O(n^2)`.
fn cholesky_solve_strided(
  l_mat : FixedArray[Double],
  inv_l_diag : FixedArray[Double],
  stride : Int,
  n : Int,
  rhs : FixedArray[Double],
  z_buf : FixedArray[Double],
  alpha : FixedArray[Double],
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let row_i = i * stride
    let mut s = rhs.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      s -= l_mat.unsafe_get(row_i + j) * z_buf.unsafe_get(j)
    }
    z_buf.unsafe_set(i, s * inv_l_diag.unsafe_get(i))
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = z_buf.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      s -= l_mat.unsafe_get(j * stride + i) * alpha.unsafe_get(j)
    }
    alpha.unsafe_set(i, s * inv_l_diag.unsafe_get(i))
  }
}

///|
/// Zero-allocation GP posterior `(mean, std)` at flat query `cand` against strided Cholesky `l_mat`.
fn predict_one_strided(
  kernel : Kernel,
  x_flat : FixedArray[Double],
  d : Int,
  l_mat : FixedArray[Double],
  inv_l_diag : FixedArray[Double],
  alpha : FixedArray[Double],
  v_buf : FixedArray[Double],
  stride : Int,
  n : Int,
  cand : FixedArray[Double],
) -> (Double, Double) {
  let mut mean = 0.0
  let mut v_sq = 0.0
  let var_s = match kernel {
    Rbf(l, vs) => {
      let neg_half_inv_l2 = -0.5 / (l * l)
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = cand.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
          r2 += diff * diff
        }
        let ki = vs * @math.exp(neg_half_inv_l2 * r2)
        mean += ki * alpha.unsafe_get(i)
        let row_i = i * stride
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_mat.unsafe_get(row_i + j) * v_buf.unsafe_get(j)
        }
        let vi = s * inv_l_diag.unsafe_get(i)
        v_buf.unsafe_set(i, vi)
        v_sq += vi * vi
      }
      vs
    }
    Matern32(l, vs) => {
      let s3_inv_l = (3.0).sqrt() / l
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = cand.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
          r2 += diff * diff
        }
        let s3r = s3_inv_l * r2.sqrt()
        let ki = vs * (1.0 + s3r) * @math.exp(-s3r)
        mean += ki * alpha.unsafe_get(i)
        let row_i = i * stride
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_mat.unsafe_get(row_i + j) * v_buf.unsafe_get(j)
        }
        let vi = s * inv_l_diag.unsafe_get(i)
        v_buf.unsafe_set(i, vi)
        v_sq += vi * vi
      }
      vs
    }
    Matern52(l, vs) => {
      let inv_l = 1.0 / l
      let s5 = (5.0).sqrt()
      for i = 0; i < n; i = i + 1 {
        let xi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = cand.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
          r2 += diff * diff
        }
        let r = r2.sqrt() * inv_l
        let s5r = s5 * r
        let ki = vs * (1.0 + s5r + (5.0 / 3.0) * r * r) * @math.exp(-s5r)
        mean += ki * alpha.unsafe_get(i)
        let row_i = i * stride
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_mat.unsafe_get(row_i + j) * v_buf.unsafe_get(j)
        }
        let vi = s * inv_l_diag.unsafe_get(i)
        v_buf.unsafe_set(i, vi)
        v_sq += vi * vi
      }
      vs
    }
  }
  let var_pred = @cmp.maximum(0.0, var_s - v_sq)
  (mean, var_pred.sqrt())
}

///|
/// Gaussian-Process Bayesian Optimization minimizing black-box `f` over box `[lower, upper]`.
/// Uses `O(n^2)` incremental rank-1 Cholesky row appends and zero-allocation acquisition scoring.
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
  let max_n = n_init + n_iter
  let x_hist : Array[Array[Double]] = []
  let y_hist : Array[Double] = []
  let x_flat = FixedArray::make(max_n * d, 0.0)
  let l_mat = FixedArray::make(max_n * max_n, 0.0)
  let inv_l_diag = FixedArray::make(max_n, 0.0)
  let y_norm = FixedArray::make(max_n, 0.0)
  let z_buf = FixedArray::make(max_n, 0.0)
  let alpha = FixedArray::make(max_n, 0.0)
  let v_buf = FixedArray::make(max_n, 0.0)
  let cand = FixedArray::make(d, 0.0)
  let noise_var = 1.0e-5
  let to_phys = fn(u : Array[Double]) -> Array[Double] {
    Array::makei(d, fn(j) { lower[j] + u[j] * (upper[j] - lower[j]) })
  }
  let mut best_idx = 0
  for i = 0; i < n_init; i = i + 1 {
    let ui = init_unit[i]
    let xp = to_phys(ui)
    let yp = f(xp)
    let off = i * d
    for j = 0; j < d; j = j + 1 {
      x_flat.unsafe_set(off + j, ui.unsafe_get(j))
    }
    incremental_cholesky_append(kernel, noise_var, x_flat, d, l_mat, inv_l_diag, max_n, i)
    x_hist.push(ui) // store normalized [0,1]^d for well-scaled GP kernel
    y_hist.push(yp)
    if yp < y_hist[best_idx] {
      best_idx = i
    }
  }
  let local_cut = n_candidates / 3
  for _step = 0; _step < n_iter; _step = _step + 1 {
    let cur_n = y_hist.length()
    // Standardize y for numerical stability
    let mut y_mean = 0.0
    for i = 0; i < cur_n; i = i + 1 {
      y_mean += y_hist.unsafe_get(i)
    }
    y_mean /= cur_n.to_double()
    let mut y_var = 0.0
    for i = 0; i < cur_n; i = i + 1 {
      let diff = y_hist.unsafe_get(i) - y_mean
      y_var += diff * diff
    }
    let y_std = @cmp.maximum(1.0e-6, (y_var / cur_n.to_double()).sqrt())
    let inv_ystd = 1.0 / y_std
    for i = 0; i < cur_n; i = i + 1 {
      y_norm.unsafe_set(i, (y_hist.unsafe_get(i) - y_mean) * inv_ystd)
    }
    let y_best_norm = (y_hist.unsafe_get(best_idx) - y_mean) * inv_ystd
    cholesky_solve_strided(l_mat, inv_l_diag, max_n, cur_n, y_norm, z_buf, alpha)

    // Evaluate acquisition over random + local candidates around current best (zero per-cand allocs)
    let mut best_acq = -1.0e300
    let next_u = Array::make(d, 0.5)
    let best_off = best_idx * d
    for c = 0; c < n_candidates; c = c + 1 {
      if c < local_cut {
        for j = 0; j < d; j = j + 1 {
          cand.unsafe_set(
            j,
            @numeric.clamp(x_flat.unsafe_get(best_off + j) + rng.normal(std=0.1), 0.0, 1.0),
          )
        }
      } else {
        for j = 0; j < d; j = j + 1 {
          cand.unsafe_set(j, rng.uniform())
        }
      }
      let (mu, sd) = predict_one_strided(
        kernel,
        x_flat,
        d,
        l_mat,
        inv_l_diag,
        alpha,
        v_buf,
        max_n,
        cur_n,
        cand,
      )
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
        for j = 0; j < d; j = j + 1 {
          next_u.unsafe_set(j, cand.unsafe_get(j))
        }
      }
    }
    let y_new = f(to_phys(next_u))
    let new_off = cur_n * d
    for j = 0; j < d; j = j + 1 {
      x_flat.unsafe_set(new_off + j, next_u.unsafe_get(j))
    }
    incremental_cholesky_append(kernel, noise_var, x_flat, d, l_mat, inv_l_diag, max_n, cur_n)
    x_hist.push(next_u)
    y_hist.push(y_new)
    if y_new < y_hist[best_idx] {
      best_idx = cur_n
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
  let eff_burn = if burn_in < 0 { 0 } else { burn_in }
  if d == 0 || d != step_sizes.length() || n_steps <= eff_burn {
    raise @numeric.InvalidInput("metropolis_hastings: invalid dimensions or steps")
  }
  let rng = @random.Rng::new(seed)
  let mut curr = x0.copy()
  let mut cand = Array::make(d, 0.0)
  let mut curr_lp = log_prob(curr.copy())
  let n_kept = n_steps - eff_burn
  let kept : Array[Array[Double]] = Array::make(n_kept, [])
  let mut accepted = 0
  for step = 0; step < n_steps; step = step + 1 {
    for j = 0; j < d; j = j + 1 {
      cand.unsafe_set(
        j,
        curr.unsafe_get(j) + rng.normal(std=step_sizes.unsafe_get(j)),
      )
    }
    let cand_lp = log_prob(cand.copy())
    let log_a = cand_lp - curr_lp
    if @numeric.is_finite(cand_lp) &&
      (log_a >= 0.0 || @math.ln(@cmp.maximum(1.0e-300, rng.uniform())) < log_a) {
      let tmp = curr
      curr = cand
      cand = tmp
      curr_lp = cand_lp
      accepted += 1
    }
    if step >= eff_burn {
      kept.unsafe_set(step - eff_burn, curr.copy())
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
