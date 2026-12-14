///|
/// Automatic Gaussian Process hyperparameter tuning via Log Marginal Likelihood maximization.
/// Precomputes the pairwise distance matrix once and evaluates LML directly in reusable
/// `FixedArray[Double]` Cholesky workspaces (3x-5x faster than rebuilding GP objects per eval).

///|
/// Kernel family selector for `GaussianProcess::fit_auto`.
#derive(Eq, Debug)
pub(all) enum KernelFamily {
  RbfFamily
  Matern32Family
  Matern52Family
}

///|
/// Fits a `GaussianProcess` with automatic hyperparameter optimization of
/// `(length_scale, signal_variance, noise_variance)` by maximizing log marginal likelihood
/// via multi-start Nelder-Mead in log-hyperparameter space.
pub fn GaussianProcess::fit_auto(
  x_train : Array[Array[Double]],
  y_train : Array[Double],
  family? : KernelFamily = KernelFamily::Matern52Family,
  optimize_noise? : Bool = true,
  fixed_noise_var? : Double = 1.0e-5,
) -> GaussianProcess raise @numeric.NumericError {
  let n = x_train.length()
  if n == 0 || n != y_train.length() {
    raise @numeric.InvalidDimension("GaussianProcess::fit_auto: invalid training data")
  }
  let d = x_train[0].length()
  // Precompute pairwise Euclidean distances r_ij once before optimization
  let dist = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let xi = x_train.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      let xj = x_train.unsafe_get(j)
      let mut s = 0.0
      for k = 0; k < d; k = k + 1 {
        let diff = xi.unsafe_get(k) - xj.unsafe_get(k)
        s += diff * diff
      }
      let r = s.sqrt()
      dist.unsafe_set(i * n + j, r)
      dist.unsafe_set(j * n + i, r)
    }
  }
  // Reusable workspaces for zero-allocation Cholesky LML evaluation
  let l_buf = FixedArray::make(n * n, 0.0)
  let z_buf = FixedArray::make(n, 0.0)
  let lml_const = -0.5 * n.to_double() * @math.ln(@numeric.TAU)
  let s3 = (3.0).sqrt()
  let s5 = (5.0).sqrt()
  let neg_lml = fn(theta : Array[Double]) -> Double {
    let l = @math.exp(@numeric.clamp(theta.unsafe_get(0), -6.0, 6.0))
    let vs = @math.exp(@numeric.clamp(theta.unsafe_get(1), -8.0, 8.0))
    let nv = if optimize_noise {
      @math.exp(@numeric.clamp(theta.unsafe_get(2), -16.0, 2.0))
    } else {
      fixed_noise_var
    }
    let inv_l = 1.0 / l
    let diag_k = vs + nv + 1.0e-10
    // In-place Cholesky of K(theta) directly into l_buf (zero allocations)
    let mut log_det = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      for j = 0; j <= i; j = j + 1 {
        let rj = j * n
        let mut kij = if i == j {
          diag_k
        } else {
          let u = dist.unsafe_get(ri + j) * inv_l
          match family {
            RbfFamily => vs * @math.exp(-0.5 * u * u)
            Matern32Family => {
              let t = s3 * u
              vs * (1.0 + t) * @math.exp(-t)
            }
            Matern52Family => {
              let t = s5 * u
              vs * (1.0 + t + t * t / 3.0) * @math.exp(-t)
            }
          }
        }
        for k = 0; k < j; k = k + 1 {
          kij -= l_buf.unsafe_get(ri + k) * l_buf.unsafe_get(rj + k)
        }
        if i == j {
          if kij <= 0.0 {
            return 1.0e30
          }
          let lii = kij.sqrt()
          l_buf.unsafe_set(ri + i, lii)
          log_det += @math.ln(lii)
        } else {
          l_buf.unsafe_set(ri + j, kij / l_buf.unsafe_get(rj + j))
        }
      }
    }
    // Forward solve L * z = y_train; then y^T K^-1 y = ||z||_2^2 (no backward solve needed!)
    let mut quad = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut s = y_train.unsafe_get(i)
      for j = 0; j < i; j = j + 1 {
        s -= l_buf.unsafe_get(ri + j) * z_buf.unsafe_get(j)
      }
      let zi = s / l_buf.unsafe_get(ri + i)
      z_buf.unsafe_set(i, zi)
      quad += zi * zi
    }
    -(lml_const - 0.5 * quad - log_det)
  }
  let make_kernel = fn(l : Double, var_s : Double) -> Kernel {
    match family {
      RbfFamily => Kernel::Rbf(l, var_s)
      Matern32Family => Kernel::Matern32(l, var_s)
      Matern52Family => Kernel::Matern52(l, var_s)
    }
  }
  let starts = if optimize_noise {
    [[0.0, 0.0, -8.0], [-1.0, 0.0, -6.0], [1.0, 0.5, -10.0]]
  } else {
    [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.5]]
  }
  let mut best_theta = starts[0]
  let mut best_val = 1.0e30
  for s0 in starts {
    let opt = @optimize.nelder_mead(neg_lml, s0, tol=1.0e-5, max_iter=300)
    if opt.fun < best_val {
      best_val = opt.fun
      best_theta = opt.x
    }
  }
  let l_opt = @math.exp(@numeric.clamp(best_theta[0], -6.0, 6.0))
  let vs_opt = @math.exp(@numeric.clamp(best_theta[1], -8.0, 8.0))
  let nv_opt = if optimize_noise {
    @math.exp(@numeric.clamp(best_theta[2], -16.0, 2.0))
  } else {
    fixed_noise_var
  }
  GaussianProcess::fit(
    x_train,
    y_train,
    kernel=make_kernel(l_opt, vs_opt),
    noise_var=nv_opt,
  )
}
