///|
/// Multi-Objective Bayesian Optimization (MOBO):
/// - `pareto_front`: Extracts the non-dominated Pareto set for arbitrary `M >= 2` objectives
/// - `hypervolume_2d`: Exact `O(N log N)` 2D dominated hypervolume indicator
/// - `multi_objective_bo`: Multi-objective GP surrogate optimizer using exact 2D Monte-Carlo EHVI
///   (Expected Hypervolume Improvement) or ParEGO augmented Chebyshev scalarization for `M >= 2`.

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
pub fn pareto_front(
  xs : Array[Array[Double]],
  ys : Array[Array[Double]],
) -> (Array[Array[Double]], Array[Array[Double]]) {
  let n = xs.length()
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
fn expected_improvement_min(mean : Double, std : Double, best : Double) -> Double {
  if std <= 1.0e-12 {
    return 0.0
  }
  let z = (best - mean) / std
  (best - mean) * std_normal_cdf(z) + std * std_normal_pdf(z)
}

///|
/// Multi-Objective Bayesian Optimization over `[lower, upper]` for `n_objectives >= 2`.
/// - For `n_objectives == 2` with `use_ehvi=true`: maximizes Monte-Carlo Expected Hypervolume
///   Improvement (EHVI) over independent Gaussian Process surrogates.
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
  for k = 0; k < n0; k = k + 1 {
    let x = Array::makei(d, fn(j) {
      let strata = (perms[j][k].to_double() + rng.uniform()) / n0.to_double()
      lower[j] + strata * (upper[j] - lower[j])
    })
    x_hist.push(x)
    y_hist.push(f(x))
  }

  let to_unit = fn(x : Array[Double]) -> Array[Double] {
    Array::makei(d, fn(j) {
      let span = upper[j] - lower[j]
      if span > 0.0 { (x[j] - lower[j]) / span } else { 0.0 }
    })
  }

  for _it = 0; _it < n_iter; _it = _it + 1 {
    let x_unit = Array::makei(x_hist.length(), fn(i) { to_unit(x_hist[i]) })
    // Fit one GP per objective on [0, 1]^d inputs and standardized outputs
    let gps : Array[GaussianProcess] = []
    let y_means = Array::make(n_objectives, 0.0)
    let y_stds = Array::make(n_objectives, 1.0)
    for m = 0; m < n_objectives; m = m + 1 {
      let ym = Array::makei(y_hist.length(), fn(i) { y_hist[i][m] })
      let mut mu_y = 0.0
      for v in ym { mu_y += v }
      mu_y /= ym.length().to_double()
      let mut var_y = 0.0
      for v in ym {
        let diff = v - mu_y
        var_y += diff * diff
      }
      let sd_y = @cmp.maximum(1.0e-12, (var_y / ym.length().to_double()).sqrt())
      y_means[m] = mu_y
      y_stds[m] = sd_y
      let ym_std = Array::makei(ym.length(), fn(i) { (ym[i] - mu_y) / sd_y })
      let gp = GaussianProcess::fit(x_unit, ym_std, kernel=Kernel::Matern52(0.5, 1.0), noise_var=1.0e-5)
      gps.push(gp)
    }
    // Draw random candidate points in [lower, upper]
    let cands : Array[Array[Double]] = Array::makei(n_candidates, fn(_) {
      Array::makei(d, fn(j) { lower[j] + rng.uniform() * (upper[j] - lower[j]) })
    })
    let cands_unit = Array::makei(n_candidates, fn(i) { to_unit(cands[i]) })
    let mut best_idx = 0
    let mut best_acq = -1.0e300

    if n_objectives == 2 && use_ehvi {
      // Determine reference point slightly worse than current worst observed values if omitted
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
      let (_, cur_py) = pareto_front(x_hist, y_hist)
      let base_hv = hypervolume_2d(cur_py, rp)
      // MC normal samples for EHVI (predict_one already returns (mean, std)!)
      let n_mc = 16
      let z0 = Array::makei(n_mc, fn(_) { rng.normal() })
      let z1 = Array::makei(n_mc, fn(_) { rng.normal() })
      for ci = 0; ci < n_candidates; ci = ci + 1 {
        let (mu0_n, std0_n) = gps[0].predict_one(cands_unit[ci])
        let (mu1_n, std1_n) = gps[1].predict_one(cands_unit[ci])
        let mu0 = y_means[0] + y_stds[0] * mu0_n
        let mu1 = y_means[1] + y_stds[1] * mu1_n
        let s0 = y_stds[0] * @cmp.maximum(0.0, std0_n)
        let s1 = y_stds[1] * @cmp.maximum(0.0, std1_n)
        let mut sum_gain = 0.0
        for s = 0; s < n_mc; s = s + 1 {
          let y0s = mu0 + s0 * z0[s]
          let y1s = mu1 + s1 * z1[s]
          if y0s < rp[0] && y1s < rp[1] {
            let aug = cur_py.copy()
            aug.push([y0s, y1s])
            let hv_new = hypervolume_2d(aug, rp)
            if hv_new > base_hv {
              sum_gain += hv_new - base_hv
            }
          }
        }
        let ehvi = sum_gain / n_mc.to_double()
        if ehvi > best_acq {
          best_acq = ehvi
          best_idx = ci
        }
      }
    } else {
      // ParEGO: random simplex weight vector + augmented Chebyshev scalarization
      let w = Array::makei(n_objectives, fn(_) { -@math.ln(@cmp.maximum(1.0e-12, rng.uniform())) })
      let mut ws = 0.0
      for wi in w { ws += wi }
      for m = 0; m < n_objectives; m = m + 1 { w[m] = w[m] / ws }
      // Normalize objectives to [0, 1] using observed min/max
      let ymin = Array::makei(n_objectives, fn(m) { y_hist[0][m] })
      let ymax = Array::makei(n_objectives, fn(m) { y_hist[0][m] })
      for y in y_hist {
        for m = 0; m < n_objectives; m = m + 1 {
          if y[m] < ymin[m] { ymin[m] = y[m] }
          if y[m] > ymax[m] { ymax[m] = y[m] }
        }
      }
      let scalarize = fn(y : Array[Double]) -> Double {
        let mut max_w = -1.0e300
        let mut sum_w = 0.0
        for m = 0; m < n_objectives; m = m + 1 {
          let span = @cmp.maximum(1.0e-12, ymax[m] - ymin[m])
          let yn = (y[m] - ymin[m]) / span
          let wy = w[m] * yn
          if wy > max_w { max_w = wy }
          sum_w += wy
        }
        max_w + 0.05 * sum_w
      }
      let y_scal = Array::makei(y_hist.length(), fn(i) { scalarize(y_hist[i]) })
      let mut best_s = y_scal[0]
      for v in y_scal { if v < best_s { best_s = v } }
      let gp_s = GaussianProcess::fit(x_unit, y_scal, kernel=Kernel::Matern52(0.5, 1.0), noise_var=1.0e-5)
      for ci = 0; ci < n_candidates; ci = ci + 1 {
        let (mu, std) = gp_s.predict_one(cands_unit[ci])
        let ei = expected_improvement_min(mu, @cmp.maximum(0.0, std), best_s)
        if ei > best_acq {
          best_acq = ei
          best_idx = ci
        }
      }
    }
    let next_x = cands[best_idx].copy()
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
