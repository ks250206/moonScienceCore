///|
/// Advanced fitting models & uncertainty quantification:
/// - Doniach-Sunjic, Power-Law, and Erf-Step built-in composable models
/// - Exact forward-mode `@autodiff` Jacobian fitting (`fit_with_autodiff`)
/// - Asymmetric Profile-Likelihood confidence intervals (`profile_confidence_intervals`)
/// - Goodman-Weare Affine-Invariant Ensemble MCMC (`ensemble_mcmc`, emcee-style).

///|
/// Doniach-Sunjic asymmetric XPS metallic core-level model (`amplitude`, `center`, `gamma`, `alpha`).
pub fn doniach_sunjic_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_c = "\{prefix}center"
  let p_g = "\{prefix}gamma"
  let p_al = "\{prefix}alpha"
  let cname = if prefix == "" { "doniach_sunjic" } else { "\{prefix}doniach_sunjic" }
  custom_model(cname, [p_a, p_c, p_g, p_al], (x, vals) => {
    let a = require_param(vals, p_a)
    let c = require_param(vals, p_c)
    let g = require_param(vals, p_g)
    let al = require_param(vals, p_al)
    Array::makei(x.length(), fn(i) { @signal.doniach_sunjic(x[i], a, c, g, al) })
  })
}

///|
/// Power-law model: `f(x) = amplitude * x^exponent`.
pub fn power_law_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_e = "\{prefix}exponent"
  let cname = if prefix == "" { "power_law" } else { "\{prefix}power_law" }
  custom_model(cname, [p_a, p_e], (x, vals) => {
    let a = require_param(vals, p_a)
    let e = require_param(vals, p_e)
    Array::makei(x.length(), fn(i) { a * @math.pow(x[i], e) })
  })
}

///|
/// Smooth error-function step model: `f(x) = amplitude * 0.5 * (1 + erf((x - center) / (sigma * sqrt(2))))`.
pub fn step_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_c = "\{prefix}center"
  let p_s = "\{prefix}sigma"
  let cname = if prefix == "" { "step" } else { "\{prefix}step" }
  custom_model(cname, [p_a, p_c, p_s], (x, vals) => {
    let a = require_param(vals, p_a)
    let c = require_param(vals, p_c)
    let s = require_param(vals, p_s)
    let inv = 1.0 / (s * @numeric.SQRT_2)
    Array::makei(x.length(), fn(i) { 0.5 * a * (1.0 + @special.erf((x[i] - c) * inv)) })
  })
}

///|
/// Nonlinear least-squares fit using exact forward-mode `@autodiff` Jacobians (zero finite-difference error).
/// `dual_model(x, dual_params)` evaluates the model over `x` given free parameters in `params.free_names()` order.
pub fn fit_with_autodiff(
  dual_model : (Array[Double], Array[@autodiff.Dual]) -> Array[@autodiff.Dual],
  x : Array[Double],
  y : Array[Double],
  params : Parameters,
  loss? : @optimize.LossFunction = @optimize.LossFunction::Linear,
  max_iter? : Int = 500,
) -> FitResult raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n == 0 {
    raise @numeric.InvalidDimension("fit_with_autodiff: x/y mismatch")
  }
  let free_names = params.free_names()
  let k = free_names.length()
  if k == 0 {
    raise @numeric.InvalidInput("fit_with_autodiff: no free parameters")
  }
  let x0 = Array::makei(k, fn(i) { params.get(free_names[i]).unwrap().value })
  let lowers : Array[Double?] = []
  let uppers : Array[Double?] = []
  for name in free_names {
    let p = params.get(name).unwrap()
    lowers.push(p.min)
    uppers.push(p.max)
  }
  let bounds = @optimize.Bounds::new(lowers, uppers)
  let res_fn = fn(pv : Array[Double]) -> Array[Double] {
    let duals = pv.map(fn(v) { @autodiff.Dual::const_val(v) })
    let pred = dual_model(x, duals)
    Array::makei(n, fn(i) { pred[i].val - y[i] })
  }
  let jac_fn = fn(pv : Array[Double]) -> @matrix.Matrix {
    try {
      let (_, j) = @autodiff.forward_jacobian(
        fn(ds) { dual_model(x, ds) },
        pv,
      )
      j
    } catch {
      _ => @matrix.Matrix::zeros(n, k) catch { _ => abort("unreachable") }
    }
  }
  let lm = @optimize.levenberg_marquardt(
    res_fn,
    x0,
    jac=jac_fn,
    bounds~,
    loss~,
    max_iter~,
  )
  let best_values = params.resolve(free_names, lm.x)
  let mut chi_sq = 0.0
  for r in lm.residuals {
    chi_sq += r * r
  }
  let dof = @cmp.maximum(1, n - k)
  let red_chi2 = chi_sq / dof.to_double()
  let mut y_mean = 0.0
  for yi in y { y_mean += yi }
  y_mean /= n.to_double()
  let mut ss_tot = 0.0
  for yi in y { ss_tot += (yi - y_mean) * (yi - y_mean) }
  let r_sq = if ss_tot > 1.0e-30 { 1.0 - chi_sq / ss_tot } else { 1.0 }
  let nf = n.to_double()
  let kf = k.to_double()
  let ln_mse = @math.ln(@cmp.maximum(1.0e-300, chi_sq / nf))
  let jtj = lm.jacobian.transpose().mat_mul(lm.jacobian)
  let (cov_opt, corr_opt, se_map) = try {
    let cov = @linalg.pinv(jtj, rcond=1.0e-12).scale(red_chi2)
    let se : Map[String, Double] = Map([])
    let corr = @matrix.Matrix::zeros(k, k)
    for i = 0; i < k; i = i + 1 {
      se[free_names[i]] = @cmp.maximum(0.0, cov.unsafe_get(i, i)).sqrt()
    }
    for i = 0; i < k; i = i + 1 {
      let si = se[free_names[i]]
      for j = 0; j < k; j = j + 1 {
        let sj = se[free_names[j]]
        corr.unsafe_set(
          i,
          j,
          if si > 1.0e-30 && sj > 1.0e-30 {
            @numeric.clamp(cov.unsafe_get(i, j) / (si * sj), -1.0, 1.0)
          } else if i == j { 1.0 } else { 0.0 },
        )
      }
    }
    (Some(cov), Some(corr), se)
  } catch {
    _ => (None, None, Map([]))
  }
  {
    best_values,
    std_errors: se_map,
    free_names,
    covariance: cov_opt,
    correlation: corr_opt,
    residuals: lm.residuals,
    chi_sq,
    reduced_chi_sq: red_chi2,
    r_squared: r_sq,
    rmse: (chi_sq / nf).sqrt(),
    aic: nf * ln_mse + 2.0 * kf,
    bic: nf * ln_mse + kf * @math.ln(nf),
    n_data: n,
    n_vary: k,
    dof,
    n_iter: lm.n_iter,
    n_fev: lm.n_fev,
    converged: lm.converged,
  }
}

///|
/// Asymmetric profile-likelihood confidence intervals (lmfit `conf_interval` F-test algorithm).
/// Re-optimizes nuisance parameters while scanning each target parameter until `chi^2(p) = chi^2_min * (1 + t^2 / dof)`.
pub fn profile_confidence_intervals(
  model : Model,
  x : Array[Double],
  y : Array[Double],
  params : Parameters,
  level? : Double = 0.95,
  weights? : Array[Double],
) -> Map[String, (Double, Double)] raise @numeric.NumericError {
  let base = fit(model, x, y, params, weights?)
  let t_crit = student_t_quantile(level, @cmp.maximum(1, base.dof))
  let target_chi2 = base.chi_sq * (1.0 + t_crit * t_crit / @cmp.maximum(1, base.dof).to_double())
  let out : Map[String, (Double, Double)] = Map([])
  for target_name in base.free_names {
    let best_v = base.best_values[target_name]
    let se = @cmp.maximum(1.0e-6, base.std_errors.get(target_name).unwrap_or(1.0e-3))
    let eval_profile = fn(fixed_val : Double) -> Double {
      let sub = Parameters::new()
      for nm in params.order {
        match params.get(nm) {
          Some(p) => {
            let init = base.best_values.get(nm).unwrap_or(p.value)
            if nm == target_name {
              sub.add(nm, fixed_val, min?=p.min, max?=p.max, vary=false)
            } else {
              sub.add(nm, init, min?=p.min, max?=p.max, vary=p.vary, expr?=p.expr)
            }
          }
          None => ()
        }
      }
      try {
        fit(model, x, y, sub, weights?, max_iter=80).chi_sq
      } catch {
        _ => 1.0e30
      }
    }
    let find_bound = fn(dir : Double) -> Double {
      let mut step = t_crit * se
      let mut lo = 0.0
      let mut hi = step
      for _exp = 0; _exp < 8; _exp = _exp + 1 {
        if eval_profile(best_v + dir * hi) >= target_chi2 {
          break
        }
        lo = hi
        step *= 2.0
        hi += step
      }
      for _bi = 0; _bi < 18; _bi = _bi + 1 {
        let mid = 0.5 * (lo + hi)
        if eval_profile(best_v + dir * mid) < target_chi2 {
          lo = mid
        } else {
          hi = mid
        }
      }
      best_v + dir * 0.5 * (lo + hi)
    }
    out[target_name] = (find_bound(-1.0), find_bound(1.0))
  }
  out
}

///|
/// Goodman-Weare Affine-Invariant Ensemble MCMC (`emcee`-style stretch-move sampler).
/// Excels on strongly correlated, non-Gaussian posteriors (e.g. Voigt sigma/gamma coupling).
pub fn ensemble_mcmc(
  model : Model,
  x : Array[Double],
  y : Array[Double],
  params : Parameters,
  n_walkers? : Int,
  n_steps? : Int = 400,
  burn_in? : Int = 100,
  sigma_obs? : Double,
  stretch_a? : Double = 2.0,
  seed? : UInt64 = 42UL,
) -> McmcResult raise @numeric.NumericError {
  if n_steps <= burn_in {
    raise @numeric.InvalidInput("ensemble_mcmc: n_steps must exceed burn_in")
  }
  let base = fit(model, x, y, params)
  let free_names = base.free_names
  let k = free_names.length()
  if k == 0 {
    return { stats: Map([]), acceptance_rate: 1.0, n_samples: 0 }
  }
  let nw = match n_walkers {
    Some(w) => @cmp.maximum(w, 2 * k + 2)
    None => @cmp.maximum(2 * k + 4, 12)
  }
  let sigma = match sigma_obs {
    Some(s) => s
    None => @cmp.maximum(1.0e-6, base.reduced_chi_sq.sqrt())
  }
  let inv_2sig2 = 0.5 / (sigma * sigma)
  let log_post = fn(vec : Array[Double]) -> Double? {
    for i = 0; i < k; i = i + 1 {
      let p = params.get(free_names[i]).unwrap()
      match p.min {
        Some(lo) => if vec[i] < lo { return None }
        None => ()
      }
      match p.max {
        Some(hi) => if vec[i] > hi { return None }
        None => ()
      }
    }
    try {
      let vals = params.resolve(free_names, vec)
      let pred = model.eval(x, vals)
      let mut ss = 0.0
      for i = 0; i < x.length(); i = i + 1 {
        let d = pred[i] - y[i]
        ss += d * d
      }
      Some(-ss * inv_2sig2)
    } catch {
      _ => None
    }
  }
  let rng = @random.Rng::new(seed)
  // Initialize walker cloud in a small ball around MAP estimate
  let walkers = Array::makei(nw, fn(_) {
    Array::makei(k, fn(j) {
      let se = @cmp.maximum(1.0e-5, base.std_errors.get(free_names[j]).unwrap_or(1.0e-3))
      let p = params.get(free_names[j]).unwrap()
      let mut v = base.best_values[free_names[j]] + rng.normal(std=0.2 * se)
      match p.min { Some(lo) => if v < lo { v = lo + 1.0e-9 }; None => () }
      match p.max { Some(hi) => if v > hi { v = hi - 1.0e-9 }; None => () }
      v
    })
  })
  let lps = Array::makei(nw, fn(w) { log_post(walkers[w]).unwrap_or(-1.0e30) })
  let traces : Map[String, Array[Double]] = Map([])
  for nm in params.order { traces[nm] = [] }
  let mut accepted = 0
  let total_proposals = n_steps * nw
  let kf = k.to_double()
  for step = 0; step < n_steps; step = step + 1 {
    for w = 0; w < nw; w = w + 1 {
      // Pick random complementary walker j != w
      let mut j = rng.int_range(0, nw - 1)
      if j >= w { j += 1 }
      // Sample z from g(z) propto 1/sqrt(z) on [1/a, a]
      let u = rng.uniform()
      let z_sqrt = (1.0 / stretch_a.sqrt()) + u * (stretch_a.sqrt() - 1.0 / stretch_a.sqrt())
      let z = z_sqrt * z_sqrt
      let cand = Array::makei(k, fn(d) {
        walkers[j][d] + z * (walkers[w][d] - walkers[j][d])
      })
      match log_post(cand) {
        Some(cand_lp) => {
          let log_alpha = (kf - 1.0) * @math.ln(z) + cand_lp - lps[w]
          if log_alpha >= 0.0 || @math.ln(@cmp.maximum(1.0e-300, rng.uniform())) < log_alpha {
            walkers[w] = cand
            lps[w] = cand_lp
            accepted += 1
          }
        }
        None => ()
      }
    }
    if step >= burn_in {
      for w = 0; w < nw; w = w + 1 {
        let vals = params.resolve(free_names, walkers[w])
        for nm in params.order {
          match (traces.get(nm), vals.get(nm)) {
            (Some(arr), Some(v)) => arr.push(v)
            _ => ()
          }
        }
      }
    }
  }
  let stats : Map[String, BootstrapStats] = Map([])
  for nm, arr in traces {
    if arr.is_empty() { continue }
    let sorted = arr.copy()
    sorted.sort()
    let m = sorted.length()
    let mean = @numeric.neumaier_sum(sorted) / m.to_double()
    let mut va = 0.0
    for v in sorted { va += (v - mean) * (v - mean) }
    let std_dev = (va / @cmp.maximum(1, m - 1).to_double()).sqrt()
    let lo_idx = @cmp.maximum(0, (0.025 * (m - 1).to_double()).to_int())
    let hi_idx = @cmp.minimum(m - 1, (0.975 * (m - 1).to_double()).to_int())
    stats[nm] = { mean, std_dev, ci_low: sorted[lo_idx], ci_high: sorted[hi_idx] }
  }
  {
    stats,
    acceptance_rate: accepted.to_double() / total_proposals.to_double(),
    n_samples: (n_steps - burn_in) * nw,
  }
}
