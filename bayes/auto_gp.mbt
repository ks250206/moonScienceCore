///|
/// Automatic Gaussian Process hyperparameter tuning via Log Marginal Likelihood maximization.
/// Uses exact analytic LML gradients (`Q = alpha alpha^T - K^{-1}` from the already-computed
/// Cholesky factor `L`) with multi-start `@optimize.l_bfgs_b` in reusable `FixedArray` workspaces.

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
/// via multi-start L-BFGS-B with exact analytic gradients in log-hyperparameter space.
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
  // Reusable workspaces for zero-allocation Cholesky LML & analytic gradient evaluation
  let l_buf = FixedArray::make(n * n, 0.0)
  let exp_buf = FixedArray::make(n * n, 0.0)
  let inv_diag = FixedArray::make(n, 0.0)
  let z_buf = FixedArray::make(n, 0.0)
  let alpha_buf = FixedArray::make(n, 0.0)
  let linv_buf = FixedArray::make(n * n, 0.0)
  let linvt_buf = if n >= 48 { FixedArray::make(n * n, 0.0) } else { [] }
  let kinv_buf = FixedArray::make(n * n, 0.0)
  let lml_const = -0.5 * n.to_double() * @math.ln(@numeric.TAU)
  let s3 = (3.0).sqrt()
  let s5 = (5.0).sqrt()
  let nf = n.to_double()

  // Cache Cholesky state between f(theta) and grad(theta) at identical theta
  let mut cache_valid = false
  let mut cache_ok = false
  let mut cache_t0 = 0.0
  let mut cache_t1 = 0.0
  let mut cache_t2 = 0.0
  let mut cache_quad = 0.0
  let mut cache_f = 1.0e30

  let neg_lml = fn(theta : Array[Double]) -> Double {
    let t0 = @numeric.clamp(theta.unsafe_get(0), -6.0, 6.0)
    let t1 = @numeric.clamp(theta.unsafe_get(1), -8.0, 8.0)
    let t2 = if optimize_noise {
      @numeric.clamp(theta.unsafe_get(2), -16.0, 2.0)
    } else {
      0.0
    }
    if cache_valid && t0 == cache_t0 && t1 == cache_t1 && t2 == cache_t2 {
      return cache_f
    }
    let l = @math.exp(t0)
    let vs = @math.exp(t1)
    let nv = if optimize_noise { @math.exp(t2) } else { fixed_noise_var }
    let inv_l = 1.0 / l
    let diag_k = vs + nv + 1.0e-10
    // Fill lower triangle of K into l_buf and cache exp(...) factors in exp_buf for grad reuse
    match family {
      RbfFamily => {
        let neg_half_inv_l2 = -0.5 * inv_l * inv_l
        for i = 0; i < n; i = i + 1 {
          let ri = i * n
          l_buf.unsafe_set(ri + i, diag_k)
          for j = 0; j < i; j = j + 1 {
            let r = dist.unsafe_get(ri + j)
            let e = @math.exp(neg_half_inv_l2 * r * r)
            exp_buf.unsafe_set(ri + j, e)
            l_buf.unsafe_set(ri + j, vs * e)
          }
        }
      }
      Matern32Family => {
        let s3_inv_l = s3 * inv_l
        for i = 0; i < n; i = i + 1 {
          let ri = i * n
          l_buf.unsafe_set(ri + i, diag_k)
          for j = 0; j < i; j = j + 1 {
            let t = s3_inv_l * dist.unsafe_get(ri + j)
            let e = @math.exp(-t)
            exp_buf.unsafe_set(ri + j, e)
            l_buf.unsafe_set(ri + j, vs * (1.0 + t) * e)
          }
        }
      }
      Matern52Family => {
        let s5_inv_l = s5 * inv_l
        for i = 0; i < n; i = i + 1 {
          let ri = i * n
          l_buf.unsafe_set(ri + i, diag_k)
          for j = 0; j < i; j = j + 1 {
            let t = s5_inv_l * dist.unsafe_get(ri + j)
            let e = @math.exp(-t)
            exp_buf.unsafe_set(ri + j, e)
            l_buf.unsafe_set(ri + j, vs * (1.0 + t + t * t / 3.0) * e)
          }
        }
      }
    }
    // In-place Cholesky factorization on lower triangle of l_buf
    let mut log_det = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      for j = 0; j < i; j = j + 1 {
        let rj = j * n
        let mut kij = l_buf.unsafe_get(ri + j)
        for k = 0; k < j; k = k + 1 {
          kij -= l_buf.unsafe_get(ri + k) * l_buf.unsafe_get(rj + k)
        }
        l_buf.unsafe_set(ri + j, kij * inv_diag.unsafe_get(j))
      }
      let mut diag = l_buf.unsafe_get(ri + i)
      for k = 0; k < i; k = k + 1 {
        let lik = l_buf.unsafe_get(ri + k)
        diag -= lik * lik
      }
      if diag <= 0.0 {
        cache_valid = true
        cache_ok = false
        cache_t0 = t0
        cache_t1 = t1
        cache_t2 = t2
        cache_f = 1.0e30
        return 1.0e30
      }
      let lii = diag.sqrt()
      l_buf.unsafe_set(ri + i, lii)
      inv_diag.unsafe_set(i, 1.0 / lii)
      log_det += @math.ln(lii)
    }
    // Forward solve L * z = y_train; y^T K^-1 y = ||z||_2^2
    let mut quad = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut s = y_train.unsafe_get(i)
      for j = 0; j < i; j = j + 1 {
        s -= l_buf.unsafe_get(ri + j) * z_buf.unsafe_get(j)
      }
      let zi = s * inv_diag.unsafe_get(i)
      z_buf.unsafe_set(i, zi)
      quad += zi * zi
    }
    let val = -(lml_const - 0.5 * quad - log_det)
    cache_valid = true
    cache_ok = true
    cache_t0 = t0
    cache_t1 = t1
    cache_t2 = t2
    cache_quad = quad
    cache_f = val
    val
  }

  let neg_lml_grad = fn(theta : Array[Double]) -> Array[Double] {
    let t0 = @numeric.clamp(theta.unsafe_get(0), -6.0, 6.0)
    let t1 = @numeric.clamp(theta.unsafe_get(1), -8.0, 8.0)
    let t2 = if optimize_noise {
      @numeric.clamp(theta.unsafe_get(2), -16.0, 2.0)
    } else {
      0.0
    }
    if !(cache_valid && t0 == cache_t0 && t1 == cache_t1 && t2 == cache_t2) {
      ignore(neg_lml(theta))
    }
    if !cache_ok {
      return Array::make(theta.length(), 0.0)
    }
    let l = @math.exp(t0)
    let vs = @math.exp(t1)
    let nv = if optimize_noise { @math.exp(t2) } else { fixed_noise_var }
    let inv_l = 1.0 / l
    // Backward solve L^T * alpha = z
    for i = n - 1; i >= 0; i = i - 1 {
      let mut s = z_buf.unsafe_get(i)
      for j = i + 1; j < n; j = j + 1 {
        s -= l_buf.unsafe_get(j * n + i) * alpha_buf.unsafe_get(j)
      }
      alpha_buf.unsafe_set(i, s * inv_diag.unsafe_get(i))
    }
    // Invert lower-triangular L into linv_buf
    for j = 0; j < n; j = j + 1 {
      linv_buf.unsafe_set(j * n + j, inv_diag.unsafe_get(j))
      for i = j + 1; i < n; i = i + 1 {
        let ri = i * n
        let mut s = 0.0
        for k = j; k < i; k = k + 1 {
          s -= l_buf.unsafe_get(ri + k) * linv_buf.unsafe_get(k * n + j)
        }
        linv_buf.unsafe_set(ri + j, s * inv_diag.unsafe_get(i))
      }
    }
    // Form K^{-1} = L^{-T} L^{-1}: use dgemm_raw for n >= 48, direct lower-triangle loop otherwise
    if n >= 48 {
      for i = 0; i < n; i = i + 1 {
        let ri = i * n
        for j = 0; j <= i; j = j + 1 {
          linvt_buf.unsafe_set(j * n + i, linv_buf.unsafe_get(ri + j))
        }
      }
      try {
        @matrix.dgemm_raw(n, n, n, 1.0, linvt_buf, linv_buf, 0.0, kinv_buf)
      } catch {
        _ => abort("bayes::auto_gp: dgemm_raw dimension mismatch")
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        let ri = i * n
        for j = 0; j <= i; j = j + 1 {
          kinv_buf.unsafe_set(ri + j, 0.0)
        }
      }
      for k = 0; k < n; k = k + 1 {
        let rk = k * n
        for i = 0; i <= k; i = i + 1 {
          let lki = linv_buf.unsafe_get(rk + i)
          let ri = i * n
          for j = 0; j <= i; j = j + 1 {
            kinv_buf.unsafe_set(
              ri + j,
              kinv_buf.unsafe_get(ri + j) + lki * linv_buf.unsafe_get(rk + j),
            )
          }
        }
      }
    }
    // tr(Q) = sum_i (alpha_i^2 - (K^{-1})_ii)
    let mut tr_q = 0.0
    for i = 0; i < n; i = i + 1 {
      let ai = alpha_buf.unsafe_get(i)
      tr_q += ai * ai - kinv_buf.unsafe_get(i * n + i)
    }
    // Exact identity: tr(Q * K_sig) = (y^T K^{-1} y - n) - (nv + 1e-10) * tr(Q)
    let g_vs = -0.5 * ((cache_quad - nf) - (nv + 1.0e-10) * tr_q)
    // g_l = -sum_{i > j} Q_ij * dK_ij/d(log_l) reusing cached exp_buf (zero exp calls!)
    let mut g_l = 0.0
    match family {
      RbfFamily => {
        for i = 1; i < n; i = i + 1 {
          let ri = i * n
          let ai = alpha_buf.unsafe_get(i)
          for j = 0; j < i; j = j + 1 {
            let u = dist.unsafe_get(ri + j) * inv_l
            let dk = vs * u * u * exp_buf.unsafe_get(ri + j)
            let qij = ai * alpha_buf.unsafe_get(j) - kinv_buf.unsafe_get(ri + j)
            g_l -= qij * dk
          }
        }
      }
      Matern32Family => {
        let s3_inv_l = s3 * inv_l
        for i = 1; i < n; i = i + 1 {
          let ri = i * n
          let ai = alpha_buf.unsafe_get(i)
          for j = 0; j < i; j = j + 1 {
            let t = s3_inv_l * dist.unsafe_get(ri + j)
            let dk = vs * t * t * exp_buf.unsafe_get(ri + j)
            let qij = ai * alpha_buf.unsafe_get(j) - kinv_buf.unsafe_get(ri + j)
            g_l -= qij * dk
          }
        }
      }
      Matern52Family => {
        let s5_inv_l = s5 * inv_l
        for i = 1; i < n; i = i + 1 {
          let ri = i * n
          let ai = alpha_buf.unsafe_get(i)
          for j = 0; j < i; j = j + 1 {
            let t = s5_inv_l * dist.unsafe_get(ri + j)
            let dk = vs * (t * t * (1.0 + t) / 3.0) * exp_buf.unsafe_get(ri + j)
            let qij = ai * alpha_buf.unsafe_get(j) - kinv_buf.unsafe_get(ri + j)
            g_l -= qij * dk
          }
        }
      }
    }
    if optimize_noise {
      let g_nv = -0.5 * nv * tr_q
      [g_l, g_vs, g_nv]
    } else {
      [g_l, g_vs]
    }
  }

  let make_kernel = fn(l : Double, var_s : Double) -> Kernel {
    match family {
      RbfFamily => Kernel::Rbf(l, var_s)
      Matern32Family => Kernel::Matern32(l, var_s)
      Matern52Family => Kernel::Matern52(l, var_s)
    }
  }
  let bounds = if optimize_noise {
    @optimize.Bounds::new(
      [Some(-6.0), Some(-8.0), Some(-16.0)],
      [Some(6.0), Some(8.0), Some(2.0)],
    )
  } else {
    @optimize.Bounds::new([Some(-6.0), Some(-8.0)], [Some(6.0), Some(8.0)])
  }
  let starts = if optimize_noise {
    [[0.0, 0.0, -8.0], [-1.0, 0.0, -6.0], [1.0, 0.5, -10.0]]
  } else {
    [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.5]]
  }
  let mut best_theta = starts[0]
  let mut best_val = 1.0e30
  for s0 in starts {
    let opt = @optimize.l_bfgs_b(
      neg_lml,
      s0,
      bounds,
      grad=neg_lml_grad,
      gtol=1.0e-5,
      max_iter=40,
    )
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
