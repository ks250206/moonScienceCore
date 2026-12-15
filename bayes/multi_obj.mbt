///|
/// Multi-Objective Bayesian Optimization (MOBO):
/// - `pareto_front`: Extracts the non-dominated Pareto set (`O(N log N)` sweep for `M == 2`)
/// - `hypervolume_2d`: Exact `O(N log N)` 2D dominated hypervolume indicator
/// - `multi_objective_bo`: Multi-objective GP surrogate optimizer using exact analytical 2D EHVI
///   (Expected Hypervolume Improvement) over the `P + 1` non-dominated boxes, or ParEGO augmented
///   Chebyshev scalarization for `M >= 2`, with shared incremental Cholesky updates.

///|
/// Result of multi-objective Bayesian optimization.
#derive(Debug)
pub struct MultiObjectiveResult {
  pareto_x : Array[Array[Double]]
  pareto_y : Array[Array[Double]]
  x_history : Array[Array[Double]]
  y_history : Array[Array[Double]]
  hypervolume : Double
}

///|
fn mobo_dominates(a : Array[Double], b : Array[Double]) -> Bool {
  let mut strict = false
  for i = 0; i < a.length(); i = i + 1 {
    if a[i] > b[i] {
      return false
    }
    if a[i] < b[i] {
      strict = true
    }
  }
  strict
}

///|
/// Extracts the non-dominated Pareto front `(pareto_x, pareto_y)` for minimization.
/// Uses an `O(N log N)` sweep when `M == 2`.
pub fn pareto_front(
  xs : Array[Array[Double]],
  ys : Array[Array[Double]],
) -> (Array[Array[Double]], Array[Array[Double]]) {
  let n = xs.length()
  if n == 0 {
    return ([], [])
  }
  if ys[0].length() == 2 {
    let order = Array::makei(n, fn(i) { i })
    order.sort_by(fn(a, b) {
      let ya = ys.unsafe_get(a)
      let yb = ys.unsafe_get(b)
      let a0 = ya.unsafe_get(0)
      let b0 = yb.unsafe_get(0)
      if a0 < b0 {
        -1
      } else if a0 > b0 {
        1
      } else {
        let a1 = ya.unsafe_get(1)
        let b1 = yb.unsafe_get(1)
        if a1 < b1 { -1 } else if a1 > b1 { 1 } else { 0 }
      }
    })
    let keep = FixedArray::make(n, false)
    let mut best_y1 = 1.0 / 0.0
    let mut best_x0 = -1.0 / 0.0
    for k = 0; k < n; k = k + 1 {
      let idx = order.unsafe_get(k)
      let pt = ys.unsafe_get(idx)
      let x0 = pt.unsafe_get(0)
      let y1 = pt.unsafe_get(1)
      if y1 < best_y1 {
        best_y1 = y1
        best_x0 = x0
        keep.unsafe_set(idx, true)
      } else if y1 == best_y1 && x0 == best_x0 {
        keep.unsafe_set(idx, true)
      }
    }
    let px : Array[Array[Double]] = []
    let py : Array[Array[Double]] = []
    for i = 0; i < n; i = i + 1 {
      if keep.unsafe_get(i) {
        px.push(xs[i].copy())
        py.push(ys[i].copy())
      }
    }
    return (px, py)
  }
  let px : Array[Array[Double]] = []
  let py : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let mut dom = false
    for j = 0; j < n; j = j + 1 {
      if i != j && mobo_dominates(ys[j], ys[i]) {
        dom = true
        break
      }
    }
    if !dom {
      px.push(xs[i].copy())
      py.push(ys[i].copy())
    }
  }
  (px, py)
}

///|
/// Exact `O(N log N)` 2D dominated hypervolume indicator for minimization relative to `ref_point = [r0, r1]`.
/// Only points strictly better than `ref_point` in both coordinates contribute.
pub fn hypervolume_2d(
  points : Array[Array[Double]],
  ref_point : Array[Double],
) -> Double raise @numeric.NumericError {
  if ref_point.length() != 2 {
    raise @numeric.InvalidDimension("hypervolume_2d: ref_point must have length 2")
  }
  let r0 = ref_point[0]
  let r1 = ref_point[1]
  let valid : Array[(Double, Double)] = []
  for p in points {
    if p.length() == 2 && p[0] < r0 && p[1] < r1 {
      valid.push((p[0], p[1]))
    }
  }
  if valid.is_empty() {
    return 0.0
  }
  // Sort by ascending f0 (tie-break by ascending f1)
  valid.sort_by(fn(a, b) {
    if a.0 < b.0 { -1 } else if a.0 > b.0 { 1 } else if a.1 < b.1 { -1 } else if a.1 > b.1 { 1 } else { 0 }
  })
  // Sweep left-to-right keeping strictly decreasing envelope in f1
  let env : Array[(Double, Double)] = []
  let mut best_y = r1
  for pt in valid {
    if pt.1 < best_y {
      env.push(pt)
      best_y = pt.1
    }
  }
  let mut hv = 0.0
  for i = 0; i < env.length(); i = i + 1 {
    let next_x = if i + 1 < env.length() { env[i + 1].0 } else { r0 }
    hv += (next_x - env[i].0) * (r1 - env[i].1)
  }
  hv
}

///|
/// Computes 1D truncated expectation `Psi(u, mean, std) = E[max(0, u - Y)]` for `Y ~ N(mean, std^2)`.
fn expected_improvement_min(mean : Double, std : Double, best : Double) -> Double {
  if std <= 1.0e-12 {
    return if best > mean { best - mean } else { 0.0 }
  }
  let z = (best - mean) / std
  (best - mean) * std_normal_cdf(z) + std * std_normal_pdf(z)
}

///|
/// Builds the strictly non-dominated 2D Pareto envelope `(env_x, env_y)` strictly inside
/// `(r0, r1)`, sorted by strictly ascending `env_x` and strictly descending `env_y`.
fn build_2d_envelope(
  points : Array[Array[Double]],
  r0 : Double,
  r1 : Double,
) -> (FixedArray[Double], FixedArray[Double], Int) {
  let valid : Array[(Double, Double)] = []
  for p in points {
    let p0 = p.unsafe_get(0)
    let p1 = p.unsafe_get(1)
    if p0 < r0 && p1 < r1 {
      valid.push((p0, p1))
    }
  }
  valid.sort_by(fn(a, b) {
    if a.0 < b.0 { -1 } else if a.0 > b.0 { 1 } else if a.1 < b.1 { -1 } else if a.1 > b.1 { 1 } else { 0 }
  })
  let nv = valid.length()
  let env_x = FixedArray::make(nv, 0.0)
  let env_y = FixedArray::make(nv, 0.0)
  let mut p_len = 0
  let mut best_y = r1
  for i = 0; i < nv; i = i + 1 {
    let pt = valid.unsafe_get(i)
    if pt.1 < best_y {
      env_x.unsafe_set(p_len, pt.0)
      env_y.unsafe_set(p_len, pt.1)
      p_len += 1
      best_y = pt.1
    }
  }
  (env_x, env_y, p_len)
}

///|
/// Exact analytical 2D Expected Hypervolume Improvement (EHVI) over the `p_len + 1` disjoint
/// non-dominated strips of `env` relative to `(r0, r1)` with zero heap allocations.
fn analytical_ehvi_2d(
  mu0 : Double,
  s0 : Double,
  mu1 : Double,
  s1 : Double,
  env_x : FixedArray[Double],
  env_y : FixedArray[Double],
  p_len : Int,
  r0 : Double,
  r1 : Double,
) -> Double {
  let mut ehvi = 0.0
  let mut psi_prev = 0.0
  for i = 0; i <= p_len; i = i + 1 {
    let bx = if i < p_len { env_x.unsafe_get(i) } else { r0 }
    let uy = if i == 0 { r1 } else { env_y.unsafe_get(i - 1) }
    let psi_cur = expected_improvement_min(mu0, s0, bx)
    let ex_i = psi_cur - psi_prev
    psi_prev = psi_cur
    if ex_i > 0.0 {
      ehvi += ex_i * expected_improvement_min(mu1, s1, uy)
    }
  }
  ehvi
}

///|
/// Multi-Objective Bayesian Optimization over `[lower, upper]` for `n_objectives >= 2`.
/// - For `n_objectives == 2` with `use_ehvi=true`: maximizes exact analytical 2D Expected
///   Hypervolume Improvement (EHVI) over independent Gaussian Process surrogates.
/// - For `n_objectives >= 3` or `use_ehvi=false`: uses ParEGO augmented Chebyshev scalarization
///   with random Simplex weight vectors + Expected Improvement.
pub fn multi_objective_bo(
  f : (Array[Double]) -> Array[Double],
  lower : Array[Double],
  upper : Array[Double],
  n_objectives : Int,
  n_init? : Int = 8,
  n_iter? : Int = 24,
  ref_point? : Array[Double],
  use_ehvi? : Bool = true,
  n_candidates? : Int = 192,
  seed? : UInt64 = 42UL,
) -> MultiObjectiveResult raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || upper.length() != d {
    raise @numeric.InvalidDimension("multi_objective_bo: bounds mismatch")
  }
  if n_objectives < 2 {
    raise @numeric.InvalidInput("multi_objective_bo: n_objectives must be >= 2")
  }
  let rng = @random.Rng::new(seed)
  let x_hist : Array[Array[Double]] = []
  let y_hist : Array[Array[Double]] = []

  // Initial Latin Hypercube Design with independent random permutation per dimension
  let n0 = @cmp.maximum(4, n_init)
  let max_n = n0 + n_iter
  let perms : Array[Array[Int]] = Array::makei(d, fn(_) {
    let p = Array::makei(n0, fn(i) { i })
    for i = n0 - 1; i >= 1; i = i - 1 {
      let j = (rng.uniform() * (i + 1).to_double()).to_int() % (i + 1)
      let tmp = p[i]
      p[i] = p[j]
      p[j] = tmp
    }
    p
  })

  // Shared incremental Cholesky state for fixed Matern52(0.5, 1.0) kernel across all objectives
  let kernel = Kernel::Matern52(0.5, 1.0)
  let noise_var = 1.0e-5
  let x_flat = FixedArray::make(max_n * d, 0.0)
  let l_mat = FixedArray::make(max_n * max_n, 0.0)
  let inv_l_diag = FixedArray::make(max_n, 0.0)
  let z_buf = FixedArray::make(max_n, 0.0)
  let rhs_buf = FixedArray::make(max_n, 0.0)
  let alpha0 = FixedArray::make(max_n, 0.0)
  let alpha1 = FixedArray::make(max_n, 0.0)
  let v_buf = FixedArray::make(max_n, 0.0)
  let cand_u = FixedArray::make(d, 0.0)
  let spans = FixedArray::makei(d, fn(j) { upper[j] - lower[j] })
  let inv_spans = FixedArray::makei(d, fn(j) {
    let s = upper[j] - lower[j]
    if s > 0.0 { 1.0 / s } else { 0.0 }
  })

  for k = 0; k < n0; k = k + 1 {
    let x = Array::makei(d, fn(j) {
      let strata = (perms[j][k].to_double() + rng.uniform()) / n0.to_double()
      lower[j] + strata * spans.unsafe_get(j)
    })
    let off = k * d
    for j = 0; j < d; j = j + 1 {
      x_flat.unsafe_set(off + j, (x.unsafe_get(j) - lower.unsafe_get(j)) * inv_spans.unsafe_get(j))
    }
    incremental_cholesky_append(kernel, noise_var, x_flat, d, l_mat, inv_l_diag, max_n, k)
    x_hist.push(x)
    y_hist.push(f(x))
  }

  let best_x_phys = Array::make(d, 0.0)
  let best_x_unit = Array::make(d, 0.0)

  for _it = 0; _it < n_iter; _it = _it + 1 {
    let cur_n = y_hist.length()
    let mut best_acq = -1.0e300

    if n_objectives == 2 && use_ehvi {
      // Standardize both objectives and solve against the shared Cholesky factor L (O(n^2))
      let mut mu_y0 = 0.0
      let mut mu_y1 = 0.0
      for i = 0; i < cur_n; i = i + 1 {
        let yi = y_hist.unsafe_get(i)
        mu_y0 += yi.unsafe_get(0)
        mu_y1 += yi.unsafe_get(1)
      }
      let inv_cn = 1.0 / cur_n.to_double()
      mu_y0 *= inv_cn
      mu_y1 *= inv_cn
      let mut var_y0 = 0.0
      let mut var_y1 = 0.0
      for i = 0; i < cur_n; i = i + 1 {
        let yi = y_hist.unsafe_get(i)
        let d0 = yi.unsafe_get(0) - mu_y0
        let d1 = yi.unsafe_get(1) - mu_y1
        var_y0 += d0 * d0
        var_y1 += d1 * d1
      }
      let sd_y0 = @cmp.maximum(1.0e-12, (var_y0 * inv_cn).sqrt())
      let sd_y1 = @cmp.maximum(1.0e-12, (var_y1 * inv_cn).sqrt())
      let inv_sd0 = 1.0 / sd_y0
      let inv_sd1 = 1.0 / sd_y1
      for i = 0; i < cur_n; i = i + 1 {
        rhs_buf.unsafe_set(i, (y_hist.unsafe_get(i).unsafe_get(0) - mu_y0) * inv_sd0)
      }
      cholesky_solve_strided(l_mat, inv_l_diag, max_n, cur_n, rhs_buf, z_buf, alpha0)
      for i = 0; i < cur_n; i = i + 1 {
        rhs_buf.unsafe_set(i, (y_hist.unsafe_get(i).unsafe_get(1) - mu_y1) * inv_sd1)
      }
      cholesky_solve_strided(l_mat, inv_l_diag, max_n, cur_n, rhs_buf, z_buf, alpha1)

      let (r0, r1) = match ref_point {
        Some(r) => (r[0], r[1])
        None => {
          let mut m0 = y_hist[0][0]
          let mut m1 = y_hist[0][1]
          for y in y_hist {
            if y[0] > m0 { m0 = y[0] }
            if y[1] > m1 { m1 = y[1] }
          }
          (m0 + 0.1 * @cmp.maximum(1.0, m0.abs()), m1 + 0.1 * @cmp.maximum(1.0, m1.abs()))
        }
      }
      // Build sorted 2D Pareto envelope ONCE per iteration
      let (env_x, env_y, p_len) = build_2d_envelope(y_hist, r0, r1)

      // Score all candidates with shared GP variance solve & exact analytical 2D EHVI (zero allocs)
      let inv_l = 1.0 / 0.5
      let s5 = (5.0).sqrt()
      for _ci = 0; _ci < n_candidates; _ci = _ci + 1 {
        for j = 0; j < d; j = j + 1 {
          cand_u.unsafe_set(j, rng.uniform())
        }
        // Single fused kernel + forward Cholesky solve gives BOTH means and shared std!
        let mut mean0 = 0.0
        let mut mean1 = 0.0
        let mut v_sq = 0.0
        for i = 0; i < cur_n; i = i + 1 {
          let xi_off = i * d
          let mut r2 = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = cand_u.unsafe_get(k) - x_flat.unsafe_get(xi_off + k)
            r2 += diff * diff
          }
          let r = r2.sqrt() * inv_l
          let s5r = s5 * r
          let ki = (1.0 + s5r + (5.0 / 3.0) * r * r) * @math.exp(-s5r)
          mean0 += ki * alpha0.unsafe_get(i)
          mean1 += ki * alpha1.unsafe_get(i)
          let row_i = i * max_n
          let mut s = ki
          for j = 0; j < i; j = j + 1 {
            s -= l_mat.unsafe_get(row_i + j) * v_buf.unsafe_get(j)
          }
          let vi = s * inv_l_diag.unsafe_get(i)
          v_buf.unsafe_set(i, vi)
          v_sq += vi * vi
        }
        let std_n = @cmp.maximum(0.0, 1.0 - v_sq).sqrt()
        let mu0 = mu_y0 + sd_y0 * mean0
        let mu1 = mu_y1 + sd_y1 * mean1
        let s0 = sd_y0 * std_n
        let s1 = sd_y1 * std_n
        let ehvi = analytical_ehvi_2d(mu0, s0, mu1, s1, env_x, env_y, p_len, r0, r1)
        if ehvi > best_acq {
          best_acq = ehvi
          for j = 0; j < d; j = j + 1 {
            let uj = cand_u.unsafe_get(j)
            best_x_unit.unsafe_set(j, uj)
            best_x_phys.unsafe_set(j, lower.unsafe_get(j) + uj * spans.unsafe_get(j))
          }
        }
      }
    } else {
      // ParEGO: random simplex weight vector + augmented Chebyshev scalarization
      let w = FixedArray::make(n_objectives, 0.0)
      let mut ws = 0.0
      for m = 0; m < n_objectives; m = m + 1 {
        let wm = -@math.ln(@cmp.maximum(1.0e-12, rng.uniform()))
        w.unsafe_set(m, wm)
        ws += wm
      }
      for m = 0; m < n_objectives; m = m + 1 {
        w.unsafe_set(m, w.unsafe_get(m) / ws)
      }
      let ymin = FixedArray::makei(n_objectives, fn(m) { y_hist[0][m] })
      let ymax = FixedArray::makei(n_objectives, fn(m) { y_hist[0][m] })
      for i = 1; i < cur_n; i = i + 1 {
        let yi = y_hist.unsafe_get(i)
        for m = 0; m < n_objectives; m = m + 1 {
          let v = yi.unsafe_get(m)
          if v < ymin.unsafe_get(m) { ymin.unsafe_set(m, v) }
          if v > ymax.unsafe_get(m) { ymax.unsafe_set(m, v) }
        }
      }
      let mut best_s = 1.0e300
      for i = 0; i < cur_n; i = i + 1 {
        let yi = y_hist.unsafe_get(i)
        let mut max_w = -1.0e300
        let mut sum_w = 0.0
        for m = 0; m < n_objectives; m = m + 1 {
          let span = @cmp.maximum(1.0e-12, ymax.unsafe_get(m) - ymin.unsafe_get(m))
          let wy = w.unsafe_get(m) * ((yi.unsafe_get(m) - ymin.unsafe_get(m)) / span)
          if wy > max_w { max_w = wy }
          sum_w += wy
        }
        let sc = max_w + 0.05 * sum_w
        rhs_buf.unsafe_set(i, sc)
        if sc < best_s { best_s = sc }
      }
      cholesky_solve_strided(l_mat, inv_l_diag, max_n, cur_n, rhs_buf, z_buf, alpha0)
      for _ci = 0; _ci < n_candidates; _ci = _ci + 1 {
        for j = 0; j < d; j = j + 1 {
          cand_u.unsafe_set(j, rng.uniform())
        }
        let (mu, std) = predict_one_strided(
          kernel,
          x_flat,
          d,
          l_mat,
          inv_l_diag,
          alpha0,
          v_buf,
          max_n,
          cur_n,
          cand_u,
        )
        let ei = expected_improvement_min(mu, @cmp.maximum(0.0, std), best_s)
        if ei > best_acq {
          best_acq = ei
          for j = 0; j < d; j = j + 1 {
            let uj = cand_u.unsafe_get(j)
            best_x_unit.unsafe_set(j, uj)
            best_x_phys.unsafe_set(j, lower.unsafe_get(j) + uj * spans.unsafe_get(j))
          }
        }
      }
    }
    let next_x = best_x_phys.copy()
    let off = cur_n * d
    for j = 0; j < d; j = j + 1 {
      x_flat.unsafe_set(off + j, best_x_unit.unsafe_get(j))
    }
    incremental_cholesky_append(kernel, noise_var, x_flat, d, l_mat, inv_l_diag, max_n, cur_n)
    x_hist.push(next_x)
    y_hist.push(f(next_x))
  }

  let (px, py) = pareto_front(x_hist, y_hist)
  let hv = if n_objectives == 2 {
    let rp = match ref_point {
      Some(r) => r
      None => {
        let mut m0 = y_hist[0][0]
        let mut m1 = y_hist[0][1]
        for y in y_hist {
          if y[0] > m0 { m0 = y[0] }
          if y[1] > m1 { m1 = y[1] }
        }
        [m0 + 0.1 * @cmp.maximum(1.0, m0.abs()), m1 + 0.1 * @cmp.maximum(1.0, m1.abs())]
      }
    }
    hypervolume_2d(py, rp)
  } else {
    0.0
  }
  { pareto_x: px, pareto_y: py, x_history: x_hist, y_history: y_hist, hypervolume: hv }
}
