///|
/// Advanced Optuna-style TPE:
/// - Multivariate TPE (full-covariance Cholesky Gaussian mixture KDE capturing parameter correlations)
/// - Mixed search spaces (Float with linear/log scale, Int, Categorical)
/// - Early stopping Pruners (MedianPruner, SuccessiveHalvingPruner)

///|
/// Parameter space dimension specification for mixed-type optimization.
#derive(Eq, Debug)
pub(all) enum SearchDim {
  /// Continuous float in `[low, high]`; third flag enables log-uniform scaling (`low > 0`).
  Float(Double, Double, Bool)
  /// Discrete integer in inclusive range `[low, high]`.
  Int(Int, Int)
  /// Categorical choice with `n_choices` categories `0 .. n_choices - 1`.
  Categorical(Int)
}

///|
/// Sampled parameter value matching a `SearchDim`.
#derive(Eq, Debug)
pub(all) enum ParamValue {
  FloatVal(Double)
  IntVal(Int)
  CatVal(Int)
}

///|
pub fn ParamValue::as_float(self : ParamValue) -> Double {
  match self {
    FloatVal(v) => v
    IntVal(i) => i.to_double()
    CatVal(c) => c.to_double()
  }
}

///|
pub fn ParamValue::as_int(self : ParamValue) -> Int {
  match self {
    IntVal(i) => i
    CatVal(c) => c
    FloatVal(v) => v.to_int()
  }
}

///|
pub fn ParamValue::as_cat(self : ParamValue) -> Int {
  match self {
    CatVal(c) => c
    IntVal(i) => i
    FloatVal(v) => v.to_int()
  }
}

///|
/// Early-stopping trial pruner for iterative objectives.
#derive(Eq, Debug)
pub(all) enum Pruner {
  NoPruner
  /// `MedianPruner(n_startup_trials, n_warmup_steps)`
  MedianPruner(Int, Int)
  /// `SuccessiveHalvingPruner(min_resource, reduction_factor)`
  SuccessiveHalvingPruner(Int, Int)
}

///|
/// Result of mixed-type / pruned TPE optimization.
#derive(Debug)
pub struct MixedTpeResult {
  best_params : Array[ParamValue]
  best_y : Double
  n_completed : Int
  n_pruned : Int
  total_step_evals : Int
  history_params : Array[Array[ParamValue]]
  history_y : Array[Double]
  history_pruned : Array[Bool]
}

///|
/// Compute Cholesky factor `L` of Scott-scaled empirical covariance matrix
/// `Sigma = h^2 * Cov(centers) + diag(dim_floors)` on normalized `[0, 1]^d` points.
fn fit_mv_kde_chol(
  centers : Array[Array[Double]],
  d : Int,
  dim_floors : Array[Double],
) -> (@matrix.Matrix, Double) raise @numeric.NumericError {
  let n = centers.length()
  let cov = @matrix.Matrix::zeros(d, d)
  if n <= 1 {
    for i = 0; i < d; i = i + 1 {
      cov.unsafe_set(i, i, @cmp.maximum(0.04, dim_floors[i]))
    }
  } else {
    let mean = Array::make(d, 0.0)
    for c in centers {
      for j = 0; j < d; j = j + 1 {
        mean[j] += c[j]
      }
    }
    let nf = n.to_double()
    for j = 0; j < d; j = j + 1 {
      mean[j] /= nf
    }
    // Scott's rule bandwidth factor: n^(-1/(d + 4)) with per-dimension floor
    // so integer dimensions can always transition and small samples keep exploring.
    let h = @math.pow(nf, -1.0 / (d + 4).to_double())
    let h2 = 1.25 * h * h
    let small_n_floor = 0.03 / nf
    let cov_raw = cov.raw_data()
    let diff = FixedArray::make(d, 0.0)
    for k = 0; k < n; k = k + 1 {
      let c = centers.unsafe_get(k)
      for i = 0; i < d; i = i + 1 {
        diff.unsafe_set(i, c.unsafe_get(i) - mean.unsafe_get(i))
      }
      for i = 0; i < d; i = i + 1 {
        let di = diff.unsafe_get(i)
        let row_i = i * d
        for j = 0; j <= i; j = j + 1 {
          cov_raw.unsafe_set(row_i + j, cov_raw.unsafe_get(row_i + j) + di * diff.unsafe_get(j))
        }
      }
    }
    let scale = h2 / nf
    for i = 0; i < d; i = i + 1 {
      let row_i = i * d
      for j = 0; j < i; j = j + 1 {
        let val = cov_raw.unsafe_get(row_i + j) * scale
        cov_raw.unsafe_set(row_i + j, val)
        cov_raw.unsafe_set(j * d + i, val)
      }
      cov_raw.unsafe_set(
        row_i + i,
        cov_raw.unsafe_get(row_i + i) * scale + @cmp.maximum(dim_floors[i], small_n_floor),
      )
    }
  }
  let fac = @linalg.cholesky(cov)
  let l = fac.l
  let mut log_det_l = 0.0
  for i = 0; i < d; i = i + 1 {
    log_det_l += @math.ln(@cmp.maximum(1.0e-30, l.unsafe_get(i, i)))
  }
  (l, log_det_l)
}

///|
/// Pre-whitened multivariate Gaussian KDE evaluator (`W_k = L^{-1} c_k` computed once per trial).
/// Reduces per-candidate evaluation from `O(N D^2)` triangular solves to a single `O(D^2)`
/// whitening solve plus `O(N D)` squared distances on flat `FixedArray`s with zero heap allocs.
priv struct WhitenedMvKde {
  d : Int
  n : Int
  l_raw : FixedArray[Double]
  inv_diag : FixedArray[Double]
  w_centers : FixedArray[Double] // n * d, row k = L^{-1} centers[k]
  const_term : Double
  log_n1 : Double
  wx_buf : FixedArray[Double]
  lt_buf : FixedArray[Double]
}

///|
fn WhitenedMvKde::new(
  centers : Array[Array[Double]],
  chol_l : @matrix.Matrix,
  log_det_l : Double,
) -> WhitenedMvKde {
  let d = chol_l.rows()
  let n = centers.length()
  let l_raw = chol_l.raw_data()
  let inv_diag = FixedArray::makei(d, fn(i) { 1.0 / l_raw.unsafe_get(i * d + i) })
  let w_centers = FixedArray::make(n * d, 0.0)
  for k = 0; k < n; k = k + 1 {
    let ck = centers.unsafe_get(k)
    let w_off = k * d
    for i = 0; i < d; i = i + 1 {
      let l_row = i * d
      let mut s = ck.unsafe_get(i)
      for j = 0; j < i; j = j + 1 {
        s -= l_raw.unsafe_get(l_row + j) * w_centers.unsafe_get(w_off + j)
      }
      w_centers.unsafe_set(w_off + i, s * inv_diag.unsafe_get(i))
    }
  }
  let log_2pi = @math.ln(@numeric.TAU)
  {
    d,
    n,
    l_raw,
    inv_diag,
    w_centers,
    const_term: -0.5 * d.to_double() * log_2pi - log_det_l,
    log_n1: @math.ln((n + 1).to_double()),
    wx_buf: FixedArray::make(d, 0.0),
    lt_buf: FixedArray::make(n + 1, 0.0),
  }
}

///|
/// Zero-allocation multivariate Gaussian KDE log-density (mixed with unit-hypercube uniform prior).
fn WhitenedMvKde::log_density(self : WhitenedMvKde, x : Array[Double]) -> Double {
  let d = self.d
  let n = self.n
  let l_raw = self.l_raw
  let inv_diag = self.inv_diag
  let wx = self.wx_buf
  let w_centers = self.w_centers
  let lt_buf = self.lt_buf
  // Whiten candidate once: L * wx = x (O(D^2))
  for i = 0; i < d; i = i + 1 {
    let l_row = i * d
    let mut s = x.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      s -= l_raw.unsafe_get(l_row + j) * wx.unsafe_get(j)
    }
    wx.unsafe_set(i, s * inv_diag.unsafe_get(i))
  }
  // Uniform prior on [0, 1]^d has density 1.0 => log_density = 0.0
  lt_buf.unsafe_set(0, 0.0)
  let mut max_lt = 0.0
  let ct = self.const_term
  for k = 0; k < n; k = k + 1 {
    let w_off = k * d
    let mut q = 0.0
    for i = 0; i < d; i = i + 1 {
      let diff = wx.unsafe_get(i) - w_centers.unsafe_get(w_off + i)
      q += diff * diff
    }
    let lt = ct - 0.5 * q
    lt_buf.unsafe_set(k + 1, lt)
    if lt > max_lt {
      max_lt = lt
    }
  }
  let mut sum_e = 0.0
  for k = 0; k <= n; k = k + 1 {
    sum_e += @math.exp(lt_buf.unsafe_get(k) - max_lt)
  }
  max_lt + @math.ln(sum_e) - self.log_n1
}

///|
/// Multivariate Optuna-style TPE minimizer on continuous box `[lower, upper]`.
/// Models all dimensions jointly with a full-covariance Cholesky Gaussian mixture KDE,
/// capturing strong parameter correlations that independent 1D TPE misses.
pub fn tpe_optimize_multivariate(
  f : (Array[Double]) -> Double,
  lower : Array[Double],
  upper : Array[Double],
  n_trials? : Int = 80,
  n_startup? : Int = 15,
  gamma? : Double = 0.15,
  n_candidates? : Int = 32,
  seed? : UInt64 = 42UL,
) -> BayesOptResult raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || d != upper.length() {
    raise @numeric.InvalidDimension("tpe_optimize_multivariate: bounds mismatch")
  }
  for j = 0; j < d; j = j + 1 {
    if upper[j] <= lower[j] {
      raise @numeric.InvalidInput("tpe_optimize_multivariate: upper <= lower")
    }
  }
  let rng = @random.Rng::new(seed)
  let u_hist : Array[Array[Double]] = []
  let x_hist : Array[Array[Double]] = []
  let y_hist : Array[Double] = []
  let mut best_idx = 0
  let to_phys = fn(u : Array[Double]) -> Array[Double] {
    Array::makei(d, fn(j) { lower[j] + u[j] * (upper[j] - lower[j]) })
  }
  let init_lhs = if n_startup > 0 {
    @random.latin_hypercube(@cmp.minimum(n_startup, n_trials), d, rng)
  } else {
    []
  }
  let good_floors = Array::make(d, 4.0e-4)
  let bad_floors = Array::make(d, 1.5e-3)
  for trial = 0; trial < n_trials; trial = trial + 1 {
    let cand_u = if trial < init_lhs.length() {
      init_lhs[trial]
    } else {
      let n_obs = y_hist.length()
      let order = Array::makei(n_obs, fn(i) { i })
      order.sort_by(fn(a, b) {
        if y_hist[a] < y_hist[b] { -1 } else if y_hist[a] > y_hist[b] { 1 } else { 0 }
      })
      let n_good = @cmp.maximum(2, (gamma * n_obs.to_double()).to_int())
      let n_good_c = @cmp.minimum(n_good, @cmp.maximum(1, n_obs - 1))
      let good_u = Array::makei(n_good_c, fn(i) { u_hist[order[i]] })
      let bad_u = Array::makei(n_obs - n_good_c, fn(i) { u_hist[order[n_good_c + i]] })
      let (l_good, ld_good) = fit_mv_kde_chol(good_u, d, good_floors)
      let (l_bad, ld_bad) = fit_mv_kde_chol(bad_u, d, bad_floors)
      let kde_good = WhitenedMvKde::new(good_u, l_good, ld_good)
      let kde_bad = WhitenedMvKde::new(bad_u, l_bad, ld_bad)
      let mut best_score = -1.0e300
      let best_u = good_u[0].copy()
      let eps_buf = FixedArray::make(d, 0.0)
      let u_buf = Array::make(d, 0.0)
      let lg_raw = l_good.raw_data()
      let p_prior = @cmp.maximum(0.15, 1.0 / (n_good_c + 1).to_double())
      for _c = 0; _c < n_candidates; _c = _c + 1 {
        if rng.uniform() < p_prior {
          for i = 0; i < d; i = i + 1 {
            u_buf.unsafe_set(i, rng.uniform())
          }
        } else {
          let base = good_u.unsafe_get(rng.int_range(0, n_good_c))
          for i = 0; i < d; i = i + 1 {
            eps_buf.unsafe_set(i, rng.normal())
          }
          for i = 0; i < d; i = i + 1 {
            let ri = i * d
            let mut delta = 0.0
            for j = 0; j <= i; j = j + 1 {
              delta += lg_raw.unsafe_get(ri + j) * eps_buf.unsafe_get(j)
            }
            u_buf.unsafe_set(i, @numeric.clamp(base.unsafe_get(i) + delta, 0.0, 1.0))
          }
        }
        let score = kde_good.log_density(u_buf) - kde_bad.log_density(u_buf)
        if score > best_score {
          best_score = score
          for i = 0; i < d; i = i + 1 {
            best_u.unsafe_set(i, u_buf.unsafe_get(i))
          }
        }
      }
      best_u
    }
    let cand_x = to_phys(cand_u)
    let y = f(cand_x)
    u_hist.push(cand_u)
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
/// Validate a mixed `SearchDim` space.
fn validate_space(space : Array[SearchDim]) -> Unit raise @numeric.NumericError {
  if space.is_empty() {
    raise @numeric.InvalidInput("tpe_optimize_mixed: empty search space")
  }
  for dim in space {
    match dim {
      Float(lo, hi, log_scale) => {
        if hi <= lo {
          raise @numeric.InvalidInput("tpe_optimize_mixed: Float high <= low")
        }
        if log_scale && lo <= 0.0 {
          raise @numeric.InvalidInput("tpe_optimize_mixed: log_scale requires low > 0")
        }
      }
      Int(lo, hi) =>
        if hi < lo {
          raise @numeric.InvalidInput("tpe_optimize_mixed: Int high < low")
        }
      Categorical(k) =>
        if k <= 0 {
          raise @numeric.InvalidInput("tpe_optimize_mixed: Categorical requires n_choices >= 1")
        }
    }
  }
}

///|
/// Decode normalized numeric coordinate `u` in `[0, 1]` to a `ParamValue` for Float/Int dims.
fn decode_numeric_dim(dim : SearchDim, u : Double) -> ParamValue {
  let uc = @numeric.clamp(u, 0.0, 1.0)
  match dim {
    Float(lo, hi, log_scale) =>
      if log_scale {
        let l0 = @math.ln(lo)
        let l1 = @math.ln(hi)
        FloatVal(@math.exp(l0 + uc * (l1 - l0)))
      } else {
        FloatVal(lo + uc * (hi - lo))
      }
    Int(lo, hi) => {
      let span = (hi - lo + 1).to_double()
      let idx = @cmp.minimum(hi - lo, (uc * span).to_int())
      IntVal(lo + idx)
    }
    Categorical(k) => {
      let idx = @cmp.minimum(k - 1, (uc * k.to_double()).to_int())
      CatVal(idx)
    }
  }
}

///|
/// Encode a Float/Int `ParamValue` to `[0, 1]`.
fn encode_numeric_dim(dim : SearchDim, val : ParamValue) -> Double {
  match (dim, val) {
    (Float(lo, hi, log_scale), FloatVal(v)) =>
      if log_scale {
        (@math.ln(v) - @math.ln(lo)) / (@math.ln(hi) - @math.ln(lo))
      } else {
        (v - lo) / (hi - lo)
      }
    (Int(lo, hi), IntVal(i)) =>
      ((i - lo).to_double() + 0.5) / (hi - lo + 1).to_double()
    _ => 0.5
  }
}

///|
/// Propose next mixed parameter vector from completed history `(hist_params, hist_y)`.
fn propose_mixed_tpe(
  space : Array[SearchDim],
  hist_params : Array[Array[ParamValue]],
  hist_y : Array[Double],
  gamma : Double,
  n_candidates : Int,
  multivariate : Bool,
  rng : @random.Rng,
) -> Array[ParamValue] raise @numeric.NumericError {
  let d = space.length()
  let n_obs = hist_y.length()
  if n_obs == 0 {
    return Array::makei(d, (j) => {
      match space[j] {
        Categorical(k) => CatVal(rng.int_range(0, k))
        dim => decode_numeric_dim(dim, rng.uniform())
      }
    })
  }
  let order = Array::makei(n_obs, fn(i) { i })
  order.sort_by(fn(a, b) {
    if hist_y[a] < hist_y[b] { -1 } else if hist_y[a] > hist_y[b] { 1 } else { 0 }
  })
  let n_good = @cmp.minimum(
    @cmp.maximum(2, (gamma * n_obs.to_double()).to_int()),
    @cmp.maximum(1, n_obs - 1),
  )
  let n_bad = n_obs - n_good
  // Partition indices into numeric dims and categorical dims
  let num_dims : Array[Int] = []
  let cat_dims : Array[(Int, Int)] = []
  for j = 0; j < d; j = j + 1 {
    match space[j] {
      Categorical(k) => cat_dims.push((j, k))
      _ => num_dims.push(j)
    }
  }
  let dn = num_dims.length()
  // Precompute good/bad normalized numeric vectors
  let good_u : Array[Array[Double]] = []
  let bad_u : Array[Array[Double]] = []
  if dn > 0 {
    for i = 0; i < n_good; i = i + 1 {
      let p = hist_params[order[i]]
      good_u.push(Array::makei(dn, fn(k) { encode_numeric_dim(space[num_dims[k]], p[num_dims[k]]) }))
    }
    for i = 0; i < n_bad; i = i + 1 {
      let p = hist_params[order[n_good + i]]
      bad_u.push(Array::makei(dn, fn(k) { encode_numeric_dim(space[num_dims[k]], p[num_dims[k]]) }))
    }
  }
  // Precompute categorical smoothed probability tables (Dirichlet alpha = 1.0)
  let cat_good_p : Array[Array[Double]] = []
  let cat_bad_p : Array[Array[Double]] = []
  for cd in cat_dims {
    let (dim_idx, k) = cd
    let gc = Array::make(k, 1.0)
    let bc = Array::make(k, 1.0)
    for i = 0; i < n_good; i = i + 1 {
      let c = hist_params[order[i]][dim_idx].as_cat()
      gc[c] += 1.0
    }
    for i = 0; i < n_bad; i = i + 1 {
      let c = hist_params[order[n_good + i]][dim_idx].as_cat()
      bc[c] += 1.0
    }
    let g_tot = (n_good + k).to_double()
    let b_tot = (n_bad + k).to_double()
    cat_good_p.push(gc.map(fn(v) { v / g_tot }))
    cat_bad_p.push(bc.map(fn(v) { v / b_tot }))
  }
  // Fit multivariate (or diagonal) Cholesky KDE for numeric dimensions
  let chol_opt = if dn > 0 {
    let good_floors = Array::makei(dn, fn(k) {
      match space[num_dims[k]] {
        Int(lo, hi) => {
          let step = 0.75 / (hi - lo + 1).to_double()
          step * step
        }
        _ => 4.0e-4
      }
    })
    let bad_floors = Array::makei(dn, fn(k) {
      match space[num_dims[k]] {
        Int(lo, hi) => {
          let step = 1.0 / (hi - lo + 1).to_double()
          step * step
        }
        _ => 1.5e-3
      }
    })
    if multivariate {
      let (lg, ldg) = fit_mv_kde_chol(good_u, dn, good_floors)
      let (lb, ldb) = fit_mv_kde_chol(bad_u, dn, bad_floors)
      Some((lg, WhitenedMvKde::new(good_u, lg, ldg), WhitenedMvKde::new(bad_u, lb, ldb)))
    } else {
      // Diagonal-only independent KDE
      let diag_chol = fn(cs : Array[Array[Double]], floors : Array[Double]) -> (@matrix.Matrix, Double) raise @numeric.NumericError {
        let l = @matrix.Matrix::zeros(dn, dn)
        let mut ld = 0.0
        let nf = @cmp.maximum(1, cs.length()).to_double()
        let h = @math.pow(nf, -0.2)
        for j = 0; j < dn; j = j + 1 {
          let mut m = 0.0
          for c in cs { m += c[j] }
          m /= nf
          let mut va = 0.0
          for c in cs { va += (c[j] - m) * (c[j] - m) }
          let std = (h * h * va / nf + floors[j]).sqrt()
          l.unsafe_set(j, j, std)
          ld += @math.ln(std)
        }
        (l, ld)
      }
      let (lg, ldg) = diag_chol(good_u, good_floors)
      let (lb, ldb) = diag_chol(bad_u, bad_floors)
      Some((lg, WhitenedMvKde::new(good_u, lg, ldg), WhitenedMvKde::new(bad_u, lb, ldb)))
    }
  } else {
    None
  }
  // Sample `n_candidates` joint proposals and pick maximum log(l(x) / g(x))
  let mut best_score = -1.0e300
  let mut best_params : Array[ParamValue] = []
  let eps_buf = FixedArray::make(dn, 0.0)
  let u_buf = Array::make(dn, 0.0)
  for _c = 0; _c < n_candidates; _c = _c + 1 {
    let cand = Array::make(d, ParamValue::FloatVal(0.0))
    let mut score = 0.0
    match chol_opt {
      Some((lg, kde_good, kde_bad)) => {
        let lg_raw = lg.raw_data()
        let p_prior = @cmp.maximum(0.15, 1.0 / (n_good + 1).to_double())
        if rng.uniform() < p_prior {
          for i = 0; i < dn; i = i + 1 {
            u_buf.unsafe_set(i, rng.uniform())
          }
        } else {
          let base = good_u.unsafe_get(rng.int_range(0, n_good))
          for i = 0; i < dn; i = i + 1 {
            eps_buf.unsafe_set(i, rng.normal())
          }
          for i = 0; i < dn; i = i + 1 {
            let ri = i * dn
            let mut delta = 0.0
            for j = 0; j <= i; j = j + 1 {
              delta += lg_raw.unsafe_get(ri + j) * eps_buf.unsafe_get(j)
            }
            u_buf.unsafe_set(i, @numeric.clamp(base.unsafe_get(i) + delta, 0.0, 1.0))
          }
        }
        score += kde_good.log_density(u_buf) - kde_bad.log_density(u_buf)
        for k = 0; k < dn; k = k + 1 {
          let dim_idx = num_dims.unsafe_get(k)
          cand.unsafe_set(dim_idx, decode_numeric_dim(space.unsafe_get(dim_idx), u_buf.unsafe_get(k)))
        }
      }
      None => ()
    }
    for ci = 0; ci < cat_dims.length(); ci = ci + 1 {
      let (dim_idx, k) = cat_dims[ci]
      let pg = cat_good_p[ci]
      let pb = cat_bad_p[ci]
      // Sample category from good distribution pg
      let r = rng.uniform()
      let mut acc = 0.0
      let mut chosen = k - 1
      for c = 0; c < k; c = c + 1 {
        acc += pg[c]
        if r <= acc {
          chosen = c
          break
        }
      }
      cand[dim_idx] = CatVal(chosen)
      score += @math.ln(pg[chosen] / pb[chosen])
    }
    if score > best_score || best_params.is_empty() {
      best_score = score
      best_params = cand
    }
  }
  best_params
}

///|
/// Mixed-type (Float linear/log, Int, Categorical) Multivariate TPE optimizer.
pub fn tpe_optimize_mixed(
  space : Array[SearchDim],
  objective : (Array[ParamValue]) -> Double,
  n_trials? : Int = 60,
  n_startup? : Int = 15,
  gamma? : Double = 0.25,
  n_candidates? : Int = 24,
  multivariate? : Bool = true,
  seed? : UInt64 = 42UL,
) -> MixedTpeResult raise @numeric.NumericError {
  validate_space(space)
  let rng = @random.Rng::new(seed)
  let hist_params : Array[Array[ParamValue]] = []
  let hist_y : Array[Double] = []
  let hist_pruned : Array[Bool] = []
  let mut best_idx = 0
  let n_init = @cmp.minimum(n_startup, n_trials)
  let init_lhs = if n_init > 0 {
    @random.latin_hypercube(n_init, space.length(), rng)
  } else {
    []
  }
  for trial = 0; trial < n_trials; trial = trial + 1 {
    let params = if trial < init_lhs.length() {
      let row = init_lhs[trial]
      Array::makei(space.length(), fn(j) {
        match space[j] {
          Categorical(k) => CatVal(@cmp.minimum(k - 1, (row[j] * k.to_double()).to_int()))
          dim => decode_numeric_dim(dim, row[j])
        }
      })
    } else {
      propose_mixed_tpe(
        space,
        hist_params,
        hist_y,
        gamma,
        n_candidates,
        multivariate,
        rng,
      )
    }
    let y = objective(params)
    hist_params.push(params)
    hist_y.push(y)
    hist_pruned.push(false)
    if y < hist_y[best_idx] {
      best_idx = trial
    }
  }
  {
    best_params: hist_params[best_idx],
    best_y: hist_y[best_idx],
    n_completed: n_trials,
    n_pruned: 0,
    total_step_evals: n_trials,
    history_params: hist_params,
    history_y: hist_y,
    history_pruned: hist_pruned,
  }
}

///|
/// O(N) expected-time in-place 3-way Quickselect for index `k` in `a`.
fn quickselect_tpe(a : FixedArray[Double], k : Int) -> Double {
  let mut left = 0
  let mut right = a.length() - 1
  while left < right {
    let mid = left + ((right - left) >> 1)
    let al = a.unsafe_get(left)
    let am = a.unsafe_get(mid)
    let ar = a.unsafe_get(right)
    let pivot = if al <= am {
      if am <= ar { am } else if al <= ar { ar } else { al }
    } else if al <= ar {
      al
    } else if am <= ar {
      ar
    } else {
      am
    }
    let mut lt = left
    let mut i = left
    let mut gt = right
    while i <= gt {
      let v = a.unsafe_get(i)
      if v < pivot {
        a.unsafe_set(i, a.unsafe_get(lt))
        a.unsafe_set(lt, v)
        lt += 1
        i += 1
      } else if v > pivot {
        a.unsafe_set(i, a.unsafe_get(gt))
        a.unsafe_set(gt, v)
        gt -= 1
      } else {
        i += 1
      }
    }
    if k < lt {
      right = lt - 1
    } else if k > gt {
      left = gt + 1
    } else {
      return pivot
    }
  }
  a.unsafe_get(k)
}

///|
/// Check whether an intermediate step value `val` at `step` should be pruned using O(T) Quickselect.
fn should_prune(
  pruner : Pruner,
  step : Int,
  val : Double,
  step_history : Array[Array[Double]],
) -> Bool {
  match pruner {
    NoPruner => false
    MedianPruner(n_startup_trials, n_warmup_steps) => {
      if step < n_warmup_steps {
        return false
      }
      let prev = step_history.unsafe_get(step)
      let m = prev.length()
      if m < n_startup_trials {
        return false
      }
      let buf = FixedArray::makei(m, fn(i) { prev.unsafe_get(i) })
      let mid = m >> 1
      let v_mid = quickselect_tpe(buf, mid)
      let med = if (m & 1) == 1 {
        v_mid
      } else {
        let mut v_lo = buf.unsafe_get(0)
        for i = 1; i < mid; i = i + 1 {
          let v = buf.unsafe_get(i)
          if v > v_lo {
            v_lo = v
          }
        }
        0.5 * (v_lo + v_mid)
      }
      val > med
    }
    SuccessiveHalvingPruner(min_resource, reduction_factor) => {
      let eta = @cmp.maximum(2, reduction_factor)
      let min_r = @cmp.maximum(1, min_resource)
      let resource = step + 1
      // Check if resource is a rung min_r * eta^k
      let mut rung = min_r
      while rung < resource {
        rung *= eta
      }
      if rung != resource {
        return false
      }
      let prev = step_history.unsafe_get(step)
      let m = prev.length()
      if m < eta {
        return false
      }
      let buf = FixedArray::makei(m, fn(i) { prev.unsafe_get(i) })
      let keep = @cmp.maximum(1, m / eta)
      val > quickselect_tpe(buf, keep - 1)
    }
  }
}

///|
/// Mixed-type Multivariate TPE with Optuna-style early-stopping Pruning
/// (`MedianPruner` or `SuccessiveHalvingPruner`).
/// `step_objective(params, step)` evaluates intermediate step `step in 0..max_steps-1`
/// and returns the intermediate loss (smaller is better).
pub fn tpe_optimize_pruned(
  space : Array[SearchDim],
  step_objective : (Array[ParamValue], Int) -> Double,
  max_steps : Int,
  pruner? : Pruner = MedianPruner(5, 2),
  n_trials? : Int = 60,
  n_startup? : Int = 10,
  gamma? : Double = 0.15,
  n_candidates? : Int = 24,
  multivariate? : Bool = true,
  seed? : UInt64 = 42UL,
) -> MixedTpeResult raise @numeric.NumericError {
  validate_space(space)
  if max_steps < 1 {
    raise @numeric.InvalidInput("tpe_optimize_pruned: max_steps must be >= 1")
  }
  let rng = @random.Rng::new(seed)
  let hist_params : Array[Array[ParamValue]] = []
  let hist_y : Array[Double] = []
  let hist_pruned : Array[Bool] = []
  let completed_params : Array[Array[ParamValue]] = []
  let completed_y : Array[Double] = []
  let step_history : Array[Array[Double]] = Array::makei(max_steps, fn(_) { [] })
  let mut best_y = 1.0e300
  let mut best_params : Array[ParamValue] = []
  let mut n_completed = 0
  let mut n_pruned = 0
  let mut total_step_evals = 0
  for trial = 0; trial < n_trials; trial = trial + 1 {
    let params = if completed_y.length() < n_startup {
      Array::makei(space.length(), (j) => {
        match space[j] {
          Categorical(k) => CatVal(rng.int_range(0, k))
          dim => decode_numeric_dim(dim, rng.uniform())
        }
      })
    } else {
      propose_mixed_tpe(
        space,
        completed_params,
        completed_y,
        gamma,
        n_candidates,
        multivariate,
        rng,
      )
    }
    let mut pruned = false
    let mut last_val = 1.0e300
    for step = 0; step < max_steps; step = step + 1 {
      let val = step_objective(params, step)
      total_step_evals += 1
      last_val = val
      if step < max_steps - 1 && should_prune(pruner, step, val, step_history) {
        step_history[step].push(val)
        pruned = true
        break
      }
      step_history[step].push(val)
    }
    hist_params.push(params)
    hist_y.push(last_val)
    hist_pruned.push(pruned)
    if pruned {
      n_pruned += 1
    } else {
      n_completed += 1
      completed_params.push(params)
      completed_y.push(last_val)
      if last_val < best_y || best_params.is_empty() {
        best_y = last_val
        best_params = params
      }
    }
  }
  // Fallback if all trials were pruned (should not happen with startup)
  if best_params.is_empty() && !hist_params.is_empty() {
    best_params = hist_params[0]
    best_y = hist_y[0]
  }
  {
    best_params,
    best_y,
    n_completed,
    n_pruned,
    total_step_evals,
    history_params: hist_params,
    history_y: hist_y,
    history_pruned: hist_pruned,
  }
}
