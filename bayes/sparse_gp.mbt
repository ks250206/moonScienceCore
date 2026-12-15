///|
/// Inducing-Point Sparse Gaussian Process Regression (VFE / DTC stabilized Nyström approximation).
/// Scales in `O(N M^2 + M^3)` training time and `O(M^2)` per prediction instead of `O(N^3)`.

///|
/// Fitted Sparse Gaussian Process model using `M` inducing points.
#derive(Debug)
pub struct SparseGaussianProcess {
  kernel : Kernel
  noise_var : Double
  inducing_x : Array[Array[Double]]
  n_train : Int
  n_inducing : Int
  priv dim : Int
  priv z_flat : FixedArray[Double]
  priv l_m : FixedArray[Double]
  priv inv_lm_diag : FixedArray[Double]
  priv l_b : FixedArray[Double]
  priv inv_lb_diag : FixedArray[Double]
  priv beta : FixedArray[Double]
}

///|
pub impl Show for SparseGaussianProcess with output(self, logger) {
  logger.write_string(
    "SparseGaussianProcess(n_train=\{self.n_train}, n_inducing=\{self.n_inducing}, noise_var=\{self.noise_var})",
  )
}

///|
fn validate_sparse_kernel(kernel : Kernel) -> Double raise @numeric.NumericError {
  let (l, var_s) = match kernel {
    Rbf(l, vs) => (l, vs)
    Matern32(l, vs) => (l, vs)
    Matern52(l, vs) => (l, vs)
  }
  if !@numeric.is_finite(l) ||
    !@numeric.is_finite(var_s) ||
    l <= 0.0 ||
    var_s <= 0.0 {
    raise @numeric.OutOfRange(
      "SparseGaussianProcess: kernel length_scale and signal_variance must be finite and > 0",
    )
  }
  var_s
}

///|
/// Fits an Inducing-Point Sparse Gaussian Process (VFE/DTC) in `O(N M^2 + M^3)`.
///
/// Uses Cholesky factorizations of `K_mm + jitter * I` and
/// `B = I + (1 / noise) * L_m^{-1} K_mn K_nm L_m^{-T}` for numerical stability.
/// Recovers the exact full `GaussianProcess` posterior when `inducing_x == x`.
pub fn SparseGaussianProcess::fit(
  x : Array[Array[Double]],
  y : Array[Double],
  inducing_x : Array[Array[Double]],
  kernel? : Kernel = Kernel::Matern52(1.0, 1.0),
  noise? : Double = 1.0e-4,
) -> SparseGaussianProcess raise @numeric.NumericError {
  let var_s = validate_sparse_kernel(kernel)
  if !@numeric.is_finite(noise) || noise <= 0.0 {
    raise @numeric.OutOfRange(
      "SparseGaussianProcess::fit: noise must be finite and > 0",
    )
  }
  let n = x.length()
  if n == 0 || n != y.length() {
    raise @numeric.InvalidDimension(
      "SparseGaussianProcess::fit: x/y size mismatch",
    )
  }
  let m = inducing_x.length()
  if m == 0 {
    raise @numeric.InvalidDimension(
      "SparseGaussianProcess::fit: inducing_x must be non-empty",
    )
  }
  let d = x[0].length()
  if d == 0 {
    raise @numeric.InvalidDimension(
      "SparseGaussianProcess::fit: input dimension must be >= 1",
    )
  }
  let x_flat = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let xi = x.unsafe_get(i)
    if xi.length() != d {
      raise @numeric.InvalidDimension(
        "SparseGaussianProcess::fit: inconsistent training point dimensions",
      )
    }
    let off = i * d
    for k = 0; k < d; k = k + 1 {
      x_flat.unsafe_set(off + k, xi.unsafe_get(k))
    }
  }
  let z_flat = FixedArray::make(m * d, 0.0)
  for i = 0; i < m; i = i + 1 {
    let zi = inducing_x.unsafe_get(i)
    if zi.length() != d {
      raise @numeric.InvalidDimension(
        "SparseGaussianProcess::fit: inducing point dimension mismatch",
      )
    }
    let off = i * d
    for k = 0; k < d; k = k + 1 {
      z_flat.unsafe_set(off + k, zi.unsafe_get(k))
    }
  }

  // Build K_mm (M x M)
  let k_mm_base = FixedArray::make(m * m, 0.0)
  for i = 0; i < m; i = i + 1 {
    let zi_off = i * d
    let row_i = i * m
    k_mm_base.unsafe_set(row_i + i, var_s)
    for j = i + 1; j < m; j = j + 1 {
      let kij = eval_kernel_flat(kernel, z_flat, zi_off, z_flat, j * d, d)
      k_mm_base.unsafe_set(row_i + j, kij)
      k_mm_base.unsafe_set(j * m + i, kij)
    }
  }

  // Stabilized Cholesky of K_mm + jitter * I with adaptive jitter escalation
  let jitter_scale = @cmp.maximum(1.0, var_s)
  let jitters = [1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4]
  let mut chol_m_opt : @linalg.CholeskyResult? = None
  for jit in jitters {
    let k_mm_data = FixedArray::makei(m * m, fn(idx) {
      k_mm_base.unsafe_get(idx)
    })
    let eps = jit * jitter_scale
    for i = 0; i < m; i = i + 1 {
      k_mm_data.unsafe_set(i * m + i, k_mm_data.unsafe_get(i * m + i) + eps)
    }
    let k_mm_mat = @matrix.Matrix::from_fixed(m, m, k_mm_data)
    try @linalg.cholesky(k_mm_mat) catch {
      _ => ()
    } noraise {
      res => {
        chol_m_opt = Some(res)
        break
      }
    }
  }
  let chol_m = match chol_m_opt {
    Some(c) => c
    None =>
      raise @numeric.NotPositiveDefinite(
        "SparseGaussianProcess::fit: K_mm is not positive definite even with jitter",
      )
  }
  let l_m_raw = chol_m.l.raw_data()
  let l_m = FixedArray::makei(m * m, fn(idx) { l_m_raw.unsafe_get(idx) })
  let inv_lm_diag = FixedArray::makei(m, fn(i) {
    1.0 / l_m.unsafe_get(i * m + i)
  })

  // Compute V = L_m^{-1} K_mn (M x N, row-major) in O(N M^2)
  let v_mat = FixedArray::make(m * n, 0.0)
  for i = 0; i < m; i = i + 1 {
    let zi_off = i * d
    let v_row = i * n
    for t = 0; t < n; t = t + 1 {
      v_mat.unsafe_set(
        v_row + t,
        eval_kernel_flat(kernel, z_flat, zi_off, x_flat, t * d, d),
      )
    }
    let lm_row = i * m
    for j = 0; j < i; j = j + 1 {
      let lij = l_m.unsafe_get(lm_row + j)
      if lij != 0.0 {
        let vj_row = j * n
        for t = 0; t < n; t = t + 1 {
          v_mat.unsafe_set(
            v_row + t,
            v_mat.unsafe_get(v_row + t) - lij * v_mat.unsafe_get(vj_row + t),
          )
        }
      }
    }
    let inv_lii = inv_lm_diag.unsafe_get(i)
    for t = 0; t < n; t = t + 1 {
      v_mat.unsafe_set(v_row + t, v_mat.unsafe_get(v_row + t) * inv_lii)
    }
  }

  // Form B = I + (1 / noise) * V * V^T (M x M) in O(N M^2)
  let inv_noise = 1.0 / noise
  let b_mat = @matrix.Matrix::zeros(m, m)
  let b_raw = b_mat.raw_data()
  for i = 0; i < m; i = i + 1 {
    let vi_row = i * n
    for j = i; j < m; j = j + 1 {
      let vj_row = j * n
      let mut s = 0.0
      for t = 0; t < n; t = t + 1 {
        s += v_mat.unsafe_get(vi_row + t) * v_mat.unsafe_get(vj_row + t)
      }
      let val = (if i == j { 1.0 } else { 0.0 }) + inv_noise * s
      b_raw.unsafe_set(i * m + j, val)
      b_raw.unsafe_set(j * m + i, val)
    }
  }
  let chol_b = @linalg.cholesky(b_mat)
  let l_b_raw = chol_b.l.raw_data()
  let l_b = FixedArray::makei(m * m, fn(idx) { l_b_raw.unsafe_get(idx) })
  let inv_lb_diag = FixedArray::makei(m, fn(i) {
    1.0 / l_b.unsafe_get(i * m + i)
  })

  // Compute rhs = (1 / noise) * V * y and solve B * beta = rhs
  let rhs = Array::make(m, 0.0)
  for i = 0; i < m; i = i + 1 {
    let vi_row = i * n
    let mut s = 0.0
    for t = 0; t < n; t = t + 1 {
      s += v_mat.unsafe_get(vi_row + t) * y.unsafe_get(t)
    }
    rhs.unsafe_set(i, inv_noise * s)
  }
  let beta_arr = @linalg.cholesky_solve(chol_b, rhs)
  let beta = FixedArray::makei(m, fn(i) { beta_arr.unsafe_get(i) })
  {
    kernel,
    noise_var: noise,
    inducing_x: inducing_x.map(fn(p) { p.copy() }),
    n_train: n,
    n_inducing: m,
    dim: d,
    z_flat,
    l_m,
    inv_lm_diag,
    l_b,
    inv_lb_diag,
    beta,
  }
}

///|
/// Selects `n_inducing` inducing points via deterministic k-means++ initialization
/// followed by Lloyd's refinement (with farthest-point fallback for empty clusters),
/// and fits a `SparseGaussianProcess`.
pub fn SparseGaussianProcess::fit_kmeans(
  x : Array[Array[Double]],
  y : Array[Double],
  n_inducing : Int,
  kernel? : Kernel = Kernel::Matern52(1.0, 1.0),
  noise? : Double = 1.0e-4,
  seed? : UInt64 = 42UL,
) -> SparseGaussianProcess raise @numeric.NumericError {
  let n = x.length()
  if n == 0 || n != y.length() {
    raise @numeric.InvalidDimension(
      "SparseGaussianProcess::fit_kmeans: x/y size mismatch",
    )
  }
  if n_inducing < 1 {
    raise @numeric.OutOfRange(
      "SparseGaussianProcess::fit_kmeans: n_inducing must be >= 1",
    )
  }
  let d = x[0].length()
  if d == 0 {
    raise @numeric.InvalidDimension(
      "SparseGaussianProcess::fit_kmeans: input dimension must be >= 1",
    )
  }
  for i = 0; i < n; i = i + 1 {
    if x[i].length() != d {
      raise @numeric.InvalidDimension(
        "SparseGaussianProcess::fit_kmeans: inconsistent point dimensions",
      )
    }
  }
  let m = @cmp.minimum(n_inducing, n)
  if m == n {
    return SparseGaussianProcess::fit(x, y, x, kernel~, noise~)
  }

  let rng = @random.Rng::new(seed)
  let centers : Array[Array[Double]] = Array::make(m, [])
  let first_idx = rng.int_range(0, n)
  centers[0] = x[first_idx].copy()

  let min_dist_sq = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let xi = x[i]
    let c0 = centers[0]
    let mut r2 = 0.0
    for k = 0; k < d; k = k + 1 {
      let diff = xi[k] - c0[k]
      r2 += diff * diff
    }
    min_dist_sq.unsafe_set(i, r2)
  }

  // k-means++ probabilistic D^2 seeding (deterministic for given seed)
  for c = 1; c < m; c = c + 1 {
    let mut total = 0.0
    for i = 0; i < n; i = i + 1 {
      total += min_dist_sq.unsafe_get(i)
    }
    let chosen = if total <= 0.0 {
      c % n
    } else {
      let target = rng.uniform() * total
      let mut acc = 0.0
      let mut idx = n - 1
      for i = 0; i < n; i = i + 1 {
        acc += min_dist_sq.unsafe_get(i)
        if acc >= target {
          idx = i
          break
        }
      }
      idx
    }
    let new_c = x[chosen].copy()
    centers[c] = new_c
    for i = 0; i < n; i = i + 1 {
      let xi = x[i]
      let mut r2 = 0.0
      for k = 0; k < d; k = k + 1 {
        let diff = xi[k] - new_c[k]
        r2 += diff * diff
      }
      if r2 < min_dist_sq.unsafe_get(i) {
        min_dist_sq.unsafe_set(i, r2)
      }
    }
  }

  // Lloyd's refinement with farthest-point re-seeding for any empty cluster
  let labels = FixedArray::make(n, 0)
  let assign_dist = FixedArray::make(n, 0.0)
  let counts = FixedArray::make(m, 0)
  let sums = FixedArray::make(m * d, 0.0)
  for _iter = 0; _iter < 20; _iter = _iter + 1 {
    for c = 0; c < m; c = c + 1 {
      counts.unsafe_set(c, 0)
      let off = c * d
      for k = 0; k < d; k = k + 1 {
        sums.unsafe_set(off + k, 0.0)
      }
    }
    for i = 0; i < n; i = i + 1 {
      let xi = x[i]
      let mut best_c = 0
      let mut best_d2 = 1.0 / 0.0
      for c = 0; c < m; c = c + 1 {
        let cc = centers[c]
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = xi[k] - cc[k]
          r2 += diff * diff
        }
        if r2 < best_d2 {
          best_d2 = r2
          best_c = c
        }
      }
      labels.unsafe_set(i, best_c)
      assign_dist.unsafe_set(i, best_d2)
      counts.unsafe_set(best_c, counts.unsafe_get(best_c) + 1)
      let off = best_c * d
      for k = 0; k < d; k = k + 1 {
        sums.unsafe_set(off + k, sums.unsafe_get(off + k) + xi[k])
      }
    }
    let mut max_shift_sq = 0.0
    for c = 0; c < m; c = c + 1 {
      let cnt = counts.unsafe_get(c)
      if cnt > 0 {
        let inv_cnt = 1.0 / cnt.to_double()
        let off = c * d
        let cc = centers[c]
        let mut shift_sq = 0.0
        for k = 0; k < d; k = k + 1 {
          let next_v = sums.unsafe_get(off + k) * inv_cnt
          let diff = next_v - cc[k]
          shift_sq += diff * diff
          cc[k] = next_v
        }
        if shift_sq > max_shift_sq {
          max_shift_sq = shift_sq
        }
      } else {
        // Farthest-point fallback
        let mut far_idx = 0
        let mut far_d2 = -1.0
        for i = 0; i < n; i = i + 1 {
          let d2 = assign_dist.unsafe_get(i)
          if d2 > far_d2 {
            far_d2 = d2
            far_idx = i
          }
        }
        assign_dist.unsafe_set(far_idx, 0.0)
        centers[c] = x[far_idx].copy()
        max_shift_sq = 1.0
      }
    }
    if max_shift_sq < 1.0e-12 {
      break
    }
  }
  SparseGaussianProcess::fit(x, y, centers, kernel~, noise~)
}

///|
/// Predicts posterior `(mean, std)` at a single query point `x_star` in `O(M^2)`
/// with guaranteed `std >= 0.0`. Raises `InvalidDimension` if `x_star.length() != dim`.
pub fn SparseGaussianProcess::predict_one(
  self : SparseGaussianProcess,
  x_star : Array[Double],
) -> (Double, Double) raise @numeric.NumericError {
  let m = self.n_inducing
  let d = self.dim
  if x_star.length() != d {
    raise @numeric.InvalidDimension(
      "SparseGaussianProcess::predict_one: expected dimension \{d}, got \{x_star.length()}",
    )
  }
  let z_flat = self.z_flat
  let l_m = self.l_m
  let inv_lm_diag = self.inv_lm_diag
  let l_b = self.l_b
  let inv_lb_diag = self.inv_lb_diag
  let beta = self.beta
  let c_buf = FixedArray::make(m, 0.0)
  let w_buf = FixedArray::make(m, 0.0)

  let mut mean = 0.0
  let mut c_sq = 0.0
  let var_s = match self.kernel {
    Rbf(l, vs) => {
      let neg_half_inv_l2 = -0.5 / (l * l)
      for i = 0; i < m; i = i + 1 {
        let zi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = x_star.unsafe_get(k) - z_flat.unsafe_get(zi_off + k)
          r2 += diff * diff
        }
        let ki = vs * @math.exp(neg_half_inv_l2 * r2)
        let row_i = i * m
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_m.unsafe_get(row_i + j) * c_buf.unsafe_get(j)
        }
        let ci = s * inv_lm_diag.unsafe_get(i)
        c_buf.unsafe_set(i, ci)
        mean += ci * beta.unsafe_get(i)
        c_sq += ci * ci
      }
      vs
    }
    Matern32(l, vs) => {
      let s3_inv_l = (3.0).sqrt() / l
      for i = 0; i < m; i = i + 1 {
        let zi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = x_star.unsafe_get(k) - z_flat.unsafe_get(zi_off + k)
          r2 += diff * diff
        }
        let s3r = s3_inv_l * r2.sqrt()
        let ki = vs * (1.0 + s3r) * @math.exp(-s3r)
        let row_i = i * m
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_m.unsafe_get(row_i + j) * c_buf.unsafe_get(j)
        }
        let ci = s * inv_lm_diag.unsafe_get(i)
        c_buf.unsafe_set(i, ci)
        mean += ci * beta.unsafe_get(i)
        c_sq += ci * ci
      }
      vs
    }
    Matern52(l, vs) => {
      let inv_l = 1.0 / l
      let s5 = (5.0).sqrt()
      for i = 0; i < m; i = i + 1 {
        let zi_off = i * d
        let mut r2 = 0.0
        for k = 0; k < d; k = k + 1 {
          let diff = x_star.unsafe_get(k) - z_flat.unsafe_get(zi_off + k)
          r2 += diff * diff
        }
        let r = r2.sqrt() * inv_l
        let s5r = s5 * r
        let ki = vs * (1.0 + s5r + (5.0 / 3.0) * r * r) * @math.exp(-s5r)
        let row_i = i * m
        let mut s = ki
        for j = 0; j < i; j = j + 1 {
          s -= l_m.unsafe_get(row_i + j) * c_buf.unsafe_get(j)
        }
        let ci = s * inv_lm_diag.unsafe_get(i)
        c_buf.unsafe_set(i, ci)
        mean += ci * beta.unsafe_get(i)
        c_sq += ci * ci
      }
      vs
    }
  }

  let mut w_sq = 0.0
  for i = 0; i < m; i = i + 1 {
    let row_i = i * m
    let mut s = c_buf.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      s -= l_b.unsafe_get(row_i + j) * w_buf.unsafe_get(j)
    }
    let wi = s * inv_lb_diag.unsafe_get(i)
    w_buf.unsafe_set(i, wi)
    w_sq += wi * wi
  }
  let var_pred = @cmp.maximum(0.0, var_s - c_sq + w_sq)
  (mean, var_pred.sqrt())
}

///|
/// Predicts posterior `(means, stds)` for an array of query points `x_test`.
pub fn SparseGaussianProcess::predict(
  self : SparseGaussianProcess,
  x_test : Array[Array[Double]],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let q = x_test.length()
  let means = Array::make(q, 0.0)
  let stds = Array::make(q, 0.0)
  for i = 0; i < q; i = i + 1 {
    let (mu, sd) = self.predict_one(x_test[i])
    means[i] = mu
    stds[i] = sd
  }
  (means, stds)
}
