///|
/// Advanced Bayesian Optimization:
/// - Constrained Bayesian Optimization via Expected Feasible Improvement (EFI)
/// - Parallel Batch Bayesian Optimization via Kriging Believer

///|
/// Result of Constrained Bayesian Optimization (`c_j(x) <= 0.0` for all `j`).
#derive(Debug)
pub struct ConstrainedBoResult {
  best_x : Array[Double]
  best_y : Double
  best_feasible : Bool
  xs : Array[Array[Double]]
  ys : Array[Double]
  constraints : Array[Array[Double]]
}

///|
pub impl Show for ConstrainedBoResult with output(self, logger) {
  logger.write_string(
    "ConstrainedBoResult(best_y=\{self.best_y}, best_feasible=\{self.best_feasible}, n_evals=\{self.ys.length()})",
  )
}

///|
fn validate_bo_bounds(
  bounds : Array[(Double, Double)],
  caller : String,
) -> Unit raise @numeric.NumericError {
  if bounds.is_empty() {
    raise @numeric.InvalidDimension("\{caller}: bounds must be non-empty")
  }
  for b in bounds {
    let (lo, hi) = b
    if !@numeric.is_finite(lo) || !@numeric.is_finite(hi) || hi <= lo {
      raise @numeric.OutOfRange(
        "\{caller}: each bound (lo, hi) must be finite with lo < hi",
      )
    }
  }
}

///|
fn standardize_series(ys : Array[Double]) -> (Array[Double], Double, Double) {
  let n = ys.length()
  let mut m = 0.0
  for i = 0; i < n; i = i + 1 {
    m += ys[i]
  }
  m /= n.to_double()
  let mut v = 0.0
  for i = 0; i < n; i = i + 1 {
    let diff = ys[i] - m
    v += diff * diff
  }
  let sd = @cmp.maximum(1.0e-6, (v / n.to_double()).sqrt())
  let inv_sd = 1.0 / sd
  let norm = Array::makei(n, fn(i) { (ys[i] - m) * inv_sd })
  (norm, m, sd)
}

///|
/// Numerically stable `ln(Phi(z))` that avoids underflow for large negative `z`.
fn log_std_normal_cdf(z : Double) -> Double {
  if z >= -8.0 {
    @math.ln(@cmp.maximum(1.0e-300, std_normal_cdf(z)))
  } else {
    // Asymptotic Mills-ratio expansion: Phi(z) ~ phi(z) / (-z)
    let neg_z = -z
    -0.5 * z * z - @math.ln(neg_z) - 0.5 * @math.ln(@numeric.TAU)
  }
}

///|
fn compute_ei_min(mu : Double, sd : Double, y_best : Double, xi : Double) -> Double {
  if sd <= 1.0e-12 {
    0.0
  } else {
    let imp = y_best - mu - xi
    let z = imp / sd
    @cmp.maximum(0.0, imp * std_normal_cdf(z) + sd * std_normal_pdf(z))
  }
}

///|
/// Constrained Bayesian Optimization over box `bounds` using Expected Feasible Improvement (EFI).
///
/// A point `x` is feasible iff `c_j(x) <= 0.0` for every constraint `c_j` in `constraints`.
/// Fits an independent `GaussianProcess` to the objective and to each constraint `c_j`,
/// maximizing `EFI(x) = EI(x) * prod_j Phi((0 - mu_j(x)) / sigma_j(x))` once at least one
/// feasible point is known, and maximizing joint feasibility probability `prod_j P(c_j(x) <= 0)`
/// before any feasible point has been observed.
pub fn constrained_bo(
  objective : (Array[Double]) -> Double,
  constraints : Array[(Array[Double]) -> Double],
  bounds : Array[(Double, Double)],
  n_init? : Int = 8,
  n_iter? : Int = 25,
  minimize? : Bool = true,
  seed? : UInt64 = 42UL,
) -> ConstrainedBoResult raise @numeric.NumericError {
  validate_bo_bounds(bounds, "constrained_bo")
  if n_init < 1 || n_iter < 0 {
    raise @numeric.OutOfRange(
      "constrained_bo: requires n_init >= 1 and n_iter >= 0",
    )
  }
  let d = bounds.length()
  let n_con = constraints.length()
  let rng = @random.Rng::new(seed)
  let init_u = @random.latin_hypercube(n_init, d, rng)

  let to_phys = fn(u : Array[Double]) -> Array[Double] {
    Array::makei(d, fn(j) {
      let (lo, hi) = bounds[j]
      lo + u[j] * (hi - lo)
    })
  }
  let is_feasible = fn(cv : Array[Double]) -> Bool {
    for v in cv {
      if !@numeric.is_finite(v) || v > 0.0 {
        return false
      }
    }
    true
  }
  let total_violation = fn(cv : Array[Double]) -> Double {
    let mut viol = 0.0
    for v in cv {
      if v > 0.0 {
        viol += v
      }
    }
    viol
  }
  let is_better_obj = fn(a : Double, b : Double) -> Bool {
    if minimize {
      a < b
    } else {
      a > b
    }
  }

  let u_hist : Array[Array[Double]] = []
  let x_hist : Array[Array[Double]] = []
  let y_hist : Array[Double] = []
  let c_hist : Array[Array[Double]] = []

  let mut best_feas_idx = -1
  let mut best_infeas_idx = 0
  let mut best_infeas_viol = 1.0 / 0.0

  for i = 0; i < n_init; i = i + 1 {
    let ui = init_u[i]
    let xp = to_phys(ui)
    let yp = objective(xp)
    let cv = Array::makei(n_con, fn(j) { constraints[j](xp) })
    u_hist.push(ui)
    x_hist.push(xp)
    y_hist.push(yp)
    c_hist.push(cv)
    if is_feasible(cv) {
      if best_feas_idx < 0 || is_better_obj(yp, y_hist[best_feas_idx]) {
        best_feas_idx = i
      }
    } else {
      let viol = total_violation(cv)
      if viol < best_infeas_viol ||
        (viol == best_infeas_viol && is_better_obj(yp, y_hist[best_infeas_idx])) {
        best_infeas_viol = viol
        best_infeas_idx = i
      }
    }
  }

  let kernel = Kernel::Matern52(0.5, 1.0)
  let noise_var = 1.0e-5
  let n_candidates = 512
  let local_cut = n_candidates / 3
  let xi = 0.01

  for _step = 0; _step < n_iter; _step = _step + 1 {
    let cur_n = y_hist.length()
    let eff_y = Array::makei(cur_n, fn(i) {
      if minimize {
        y_hist[i]
      } else {
        -y_hist[i]
      }
    })
    let (y_norm, y_mean, y_std) = standardize_series(eff_y)
    let obj_gp = GaussianProcess::fit(u_hist, y_norm, kernel~, noise_var~)

    let con_gps : Array[GaussianProcess] = []
    let con_thresh : Array[Double] = []
    for j = 0; j < n_con; j = j + 1 {
      let cj_vals = Array::makei(cur_n, fn(i) { c_hist[i][j] })
      let (cj_norm, cj_mean, cj_std) = standardize_series(cj_vals)
      con_gps.push(GaussianProcess::fit(u_hist, cj_norm, kernel~, noise_var~))
      con_thresh.push(-cj_mean / cj_std)
    }

    let has_feas = best_feas_idx >= 0
    let anchor_u = if has_feas {
      u_hist[best_feas_idx]
    } else {
      u_hist[best_infeas_idx]
    }
    let y_best_norm = if has_feas {
      (eff_y[best_feas_idx] - y_mean) / y_std
    } else {
      0.0
    }

    let mut best_score = -1.0 / 0.0
    let mut best_log_pf = -1.0 / 0.0
    let mut best_pf_u = Array::make(d, 0.5)
    let mut next_u = Array::make(d, 0.5)
    let mut found_positive_efi = false

    for c = 0; c < n_candidates; c = c + 1 {
      let cand_u = if c < local_cut {
        let local_std = if c < local_cut / 2 { 0.05 } else { 0.12 }
        Array::makei(d, fn(j) {
          @numeric.clamp(anchor_u[j] + rng.normal(std=local_std), 0.0, 1.0)
        })
      } else {
        Array::makei(d, fn(_) { rng.uniform() })
      }

      let mut pf = 1.0
      let mut log_pf = 0.0
      for j = 0; j < n_con; j = j + 1 {
        let (mu_c, sd_c) = con_gps[j].predict_one(cand_u)
        let th = con_thresh[j]
        if sd_c <= 1.0e-12 {
          if mu_c <= th {
            ()
          } else {
            pf = 0.0
            log_pf += -1.0e6
          }
        } else {
          let zc = (th - mu_c) / sd_c
          pf *= std_normal_cdf(zc)
          log_pf += log_std_normal_cdf(zc)
        }
      }

      if log_pf > best_log_pf {
        best_log_pf = log_pf
        best_pf_u = cand_u
      }

      if has_feas {
        let (mu, sd) = obj_gp.predict_one(cand_u)
        let ei = compute_ei_min(mu, sd, y_best_norm, xi)
        let efi = ei * pf
        if efi > 0.0 {
          found_positive_efi = true
        }
        if efi > best_score {
          best_score = efi
          next_u = cand_u
        }
      } else if log_pf > best_score {
        best_score = log_pf
        next_u = cand_u
      }
    }

    if has_feas && !found_positive_efi {
      next_u = best_pf_u
    }

    let xp = to_phys(next_u)
    let yp = objective(xp)
    let cv = Array::makei(n_con, fn(j) { constraints[j](xp) })
    let new_idx = y_hist.length()
    u_hist.push(next_u)
    x_hist.push(xp)
    y_hist.push(yp)
    c_hist.push(cv)

    if is_feasible(cv) {
      if best_feas_idx < 0 || is_better_obj(yp, y_hist[best_feas_idx]) {
        best_feas_idx = new_idx
      }
    } else if best_feas_idx < 0 {
      let viol = total_violation(cv)
      if viol < best_infeas_viol ||
        (viol == best_infeas_viol && is_better_obj(yp, y_hist[best_infeas_idx])) {
        best_infeas_viol = viol
        best_infeas_idx = new_idx
      }
    }
  }

  let (best_idx, best_feasible) = if best_feas_idx >= 0 {
    (best_feas_idx, true)
  } else {
    (best_infeas_idx, false)
  }
  {
    best_x: x_hist[best_idx].copy(),
    best_y: y_hist[best_idx],
    best_feasible,
    xs: x_hist,
    ys: y_hist,
    constraints: c_hist,
  }
}

///|
/// Suggests a parallel batch of `batch_size` candidate points within `bounds` using the
/// Kriging Believer heuristic.
///
/// Iteratively selects `x_k = argmax EI(x)` under the current GP surrogate, hallucinates
/// `y_hat = mu(x_k)`, refits the GP with `(x_k, y_hat)`, and repeats `batch_size` times
/// to obtain diverse, high-utility batch proposals.
pub fn suggest_batch_kriging_believer(
  xs : Array[Array[Double]],
  ys : Array[Double],
  bounds : Array[(Double, Double)],
  batch_size : Int,
  minimize? : Bool = true,
  xi? : Double = 0.01,
  seed? : UInt64 = 42UL,
) -> Array[Array[Double]] raise @numeric.NumericError {
  validate_bo_bounds(bounds, "suggest_batch_kriging_believer")
  let d = bounds.length()
  let n = xs.length()
  if n == 0 || n != ys.length() {
    raise @numeric.InvalidDimension(
      "suggest_batch_kriging_believer: xs/ys must be non-empty and equal length",
    )
  }
  if batch_size < 1 {
    raise @numeric.OutOfRange(
      "suggest_batch_kriging_believer: batch_size must be >= 1",
    )
  }
  for i = 0; i < n; i = i + 1 {
    if xs[i].length() != d {
      raise @numeric.InvalidDimension(
        "suggest_batch_kriging_believer: point dimension mismatch with bounds",
      )
    }
  }

  let to_phys = fn(u : Array[Double]) -> Array[Double] {
    Array::makei(d, fn(j) {
      let (lo, hi) = bounds[j]
      lo + u[j] * (hi - lo)
    })
  }
  let u_work : Array[Array[Double]] = Array::makei(n, fn(i) {
    Array::makei(d, fn(j) {
      let (lo, hi) = bounds[j]
      (xs[i][j] - lo) / (hi - lo)
    })
  })
  let eff_y = Array::makei(n, fn(i) { if minimize { ys[i] } else { -ys[i] } })
  let (y_work_norm, _, _) = standardize_series(eff_y)

  let mut best_obs_idx = 0
  let mut y_best_norm = y_work_norm[0]
  for i = 1; i < n; i = i + 1 {
    if y_work_norm[i] < y_best_norm {
      y_best_norm = y_work_norm[i]
      best_obs_idx = i
    }
  }

  let rng = @random.Rng::new(seed)
  let kernel = Kernel::Matern52(0.5, 1.0)
  let noise_var = 1.0e-5
  let n_candidates = 512
  let local_cut = n_candidates / 4
  let batch : Array[Array[Double]] = []

  for _b = 0; _b < batch_size; _b = _b + 1 {
    let gp = GaussianProcess::fit(u_work, y_work_norm, kernel~, noise_var~)
    let anchor_u = u_work[best_obs_idx]
    let mut best_ei = -1.0
    let mut best_u = Array::make(d, 0.5)
    let mut best_sd = -1.0
    let mut best_sd_u = Array::make(d, 0.5)

    for c = 0; c < n_candidates; c = c + 1 {
      let cand_u = if c < local_cut {
        Array::makei(d, fn(j) {
          @numeric.clamp(anchor_u[j] + rng.normal(std=0.12), 0.0, 1.0)
        })
      } else {
        Array::makei(d, fn(_) { rng.uniform() })
      }
      let (mu, sd) = gp.predict_one(cand_u)
      if sd > best_sd {
        best_sd = sd
        best_sd_u = cand_u
      }
      let ei = compute_ei_min(mu, sd, y_best_norm, xi)
      if ei > best_ei {
        best_ei = ei
        best_u = cand_u
      }
    }

    // If EI collapsed to 0 everywhere (e.g. flat objective), fall back to max uncertainty
    if best_ei <= 0.0 {
      best_u = best_sd_u
    } else {
      // Local refinement around top EI candidate
      let center_u = best_u.copy()
      for _r = 0; _r < 64; _r = _r + 1 {
        let cand_u = Array::makei(d, fn(j) {
          @numeric.clamp(center_u[j] + rng.normal(std=0.04), 0.0, 1.0)
        })
        let (mu, sd) = gp.predict_one(cand_u)
        let ei = compute_ei_min(mu, sd, y_best_norm, xi)
        if ei > best_ei {
          best_ei = ei
          best_u = cand_u
        }
      }
    }

    // Hallucinate observation y_hat = mu(best_u) and update GP working set
    let (y_hat, _) = gp.predict_one(best_u)
    u_work.push(best_u)
    y_work_norm.push(y_hat)
    if y_hat < y_best_norm {
      y_best_norm = y_hat
      best_obs_idx = u_work.length() - 1
    }
    batch.push(to_phys(best_u))
  }
  batch
}
