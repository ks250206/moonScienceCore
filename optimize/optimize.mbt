///|
/// Numerical optimization: 1D Brent, Nelder-Mead, BFGS, L-BFGS-B, Levenberg-Marquardt,
/// Trust-Region Reflective (with robust loss functions), LP (Two-Phase Simplex),
/// QP (Active-Set), and SQP (Sequential Quadratic Programming).

///|
/// Robust loss function for nonlinear least squares (`cost = 0.5 * sum rho(r_i^2)`).
#derive(Eq, Debug)
pub(all) enum LossFunction {
  Linear
  SoftL1(Double)
  Huber(Double)
  Cauchy(Double)
  Arctan(Double)
}

///|
/// Diagnostic termination reason for optimization solvers.
#derive(Eq, Debug)
pub(all) enum TerminationReason {
  GradientTolerance
  StepTolerance
  FunctionTolerance
  CostTolerance
  MaxIterations
  MaxEvaluations
  Optimal
  Infeasible
  Unbounded
  NumericalIssue(String)
}

///|
/// Box bounds `lower[i] <= x[i] <= upper[i]` (`None` means unbounded).
#derive(Debug)
pub(all) struct Bounds {
  lower : Array[Double?]
  upper : Array[Double?]
}

///|
pub fn Bounds::unbounded(n : Int) -> Bounds {
  { lower: Array::make(n, None), upper: Array::make(n, None) }
}

///|
pub fn Bounds::new(
  lower : Array[Double?],
  upper : Array[Double?],
) -> Bounds raise @numeric.NumericError {
  if lower.length() != upper.length() {
    raise @numeric.InvalidDimension("Bounds::new: lower and upper length mismatch")
  }
  for i = 0; i < lower.length(); i = i + 1 {
    match (lower[i], upper[i]) {
      (Some(lo), Some(hi)) =>
        if lo > hi {
          raise @numeric.InvalidInput(
            "Bounds::new: lower[\{i}] (\{lo}) > upper[\{i}] (\{hi})",
          )
        }
      _ => ()
    }
  }
  { lower, upper }
}

///|
fn validate_bounds(
  bounds : Bounds,
  n : Int,
  caller : String,
) -> Unit raise @numeric.NumericError {
  if bounds.lower.length() != n || bounds.upper.length() != n {
    raise @numeric.InvalidDimension(
      "\{caller}: bounds length (\{bounds.lower.length()}, \{bounds.upper.length()}) does not match parameter length \{n}",
    )
  }
  for i = 0; i < n; i = i + 1 {
    match (bounds.lower[i], bounds.upper[i]) {
      (Some(lo), Some(hi)) =>
        if lo > hi || lo.is_nan() || hi.is_nan() {
          raise @numeric.InvalidInput(
            "\{caller}: invalid bounds at index \{i} (lower=\{lo}, upper=\{hi})",
          )
        }
      (Some(lo), None) =>
        if lo.is_nan() {
          raise @numeric.InvalidInput("\{caller}: NaN lower bound at index \{i}")
        }
      (None, Some(hi)) =>
        if hi.is_nan() {
          raise @numeric.InvalidInput("\{caller}: NaN upper bound at index \{i}")
        }
      (None, None) => ()
    }
  }
}

///|
fn project_bounds(x : Array[Double], bounds : Bounds) -> Array[Double] {
  let n = x.length()
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut v = x[i]
    match bounds.lower[i] {
      Some(lo) => if v < lo { v = lo }
      None => ()
    }
    match bounds.upper[i] {
      Some(hi) => if v > hi { v = hi }
      None => ()
    }
    out[i] = v
  }
  out
}

///|
/// Result of general scalar minimization (BFGS, L-BFGS-B, Nelder-Mead, SQP, LP, QP).
#derive(Debug)
pub struct OptimizeResult {
  x : Array[Double]
  fun : Double
  grad : Array[Double]
  grad_norm : Double
  n_iter : Int
  n_fev : Int
  converged : Bool
  status : TerminationReason
}

///|
/// Result of nonlinear least squares (`levenberg_marquardt`, `trust_region_reflective`).
#derive(Debug)
pub struct LeastSquaresResult {
  x : Array[Double]
  residuals : Array[Double]
  cost : Double
  grad_norm : Double
  jacobian : @matrix.Matrix
  n_iter : Int
  n_fev : Int
  n_jev : Int
  converged : Bool
  status : TerminationReason
}

///|
/// Evaluates robust loss `(rho(z), rho'(z))` for `z = r^2`.
fn eval_loss(loss : LossFunction, r2 : Double) -> (Double, Double) {
  match loss {
    Linear => (r2, 1.0)
    SoftL1(f_scale) => {
      let c2 = f_scale * f_scale
      let z = r2 / c2
      let s = (1.0 + z).sqrt()
      (2.0 * c2 * (s - 1.0), 1.0 / s)
    }
    Huber(delta) => {
      let d2 = delta * delta
      if r2 <= d2 {
        (r2, 1.0)
      } else {
        let r = r2.sqrt()
        (2.0 * delta * r - d2, delta / r)
      }
    }
    Cauchy(f_scale) => {
      let c2 = f_scale * f_scale
      let z = r2 / c2
      (c2 * @math.ln_1p(z), 1.0 / (1.0 + z))
    }
    Arctan(f_scale) => {
      let c2 = f_scale * f_scale
      let z = r2 / c2
      (c2 * @math.atan(z), 1.0 / (1.0 + z * z))
    }
  }
}

///|
fn vec_dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
fn vec_norm(a : Array[Double]) -> Double {
  vec_dot(a, a).sqrt()
}

///|
fn vec_inf_norm(a : Array[Double]) -> Double {
  let mut m = 0.0
  for v in a {
    if v.abs() > m {
      m = v.abs()
    }
  }
  m
}

///|
/// Brent's method for 1D scalar minimization on bracket `[a, b]`.
/// Returns `(x_min, f_min, n_iter)`.
pub fn brent_minimize(
  f : (Double) -> Double,
  a_in : Double,
  b_in : Double,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> (Double, Double, Int) raise @numeric.NumericError {
  if a_in >= b_in {
    raise @numeric.InvalidInput("brent_minimize: requires a < b")
  }
  let cgold = 0.3819660112501051 // (3 - sqrt(5)) / 2
  let mut a = a_in
  let mut b = b_in
  let mut x = a + cgold * (b - a)
  let mut w = x
  let mut v = x
  let mut fx = f(x)
  let mut fw = fx
  let mut fv = fx
  let mut d = 0.0
  let mut e = 0.0
  let mut iter = 0
  while iter < max_iter {
    iter += 1
    let xm = 0.5 * (a + b)
    let tol1 = tol * x.abs() + 1.0e-14
    let tol2 = 2.0 * tol1
    if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
      return (x, fx, iter)
    }
    let mut use_golden = true
    if e.abs() > tol1 {
      // Trial parabolic fit
      let r = (x - w) * (fx - fv)
      let mut q = (x - v) * (fx - fw)
      let mut p = (x - v) * q - (x - w) * r
      q = 2.0 * (q - r)
      if q > 0.0 {
        p = -p
      }
      q = q.abs()
      let etemp = e
      e = d
      if p.abs() < (0.5 * q * etemp).abs() &&
        p > q * (a - x) &&
        p < q * (b - x) {
        d = p / q
        let u = x + d
        if u - a < tol2 || b - u < tol2 {
          d = if xm - x >= 0.0 { tol1 } else { -tol1 }
        }
        use_golden = false
      }
    }
    if use_golden {
      e = if x >= xm { a - x } else { b - x }
      d = cgold * e
    }
    let u = if d.abs() >= tol1 {
      x + d
    } else {
      x + (if d >= 0.0 { tol1 } else { -tol1 })
    }
    let fu = f(u)
    if fu <= fx {
      if u >= x {
        a = x
      } else {
        b = x
      }
      v = w
      fv = fw
      w = x
      fw = fx
      x = u
      fx = fu
    } else {
      if u < x {
        a = u
      } else {
        b = u
      }
      if fu <= fw || w == x {
        v = w
        fv = fw
        w = u
        fw = fu
      } else if fu <= fv || v == x || v == w {
        v = u
        fv = fu
      }
    }
  }
  (x, fx, iter)
}

///|
/// Derivative-free Nelder-Mead simplex minimization.
pub fn nelder_mead(
  f : (Array[Double]) -> Double,
  x0 : Array[Double],
  tol? : Double = 1.0e-8,
  max_iter? : Int = 2000,
) -> OptimizeResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("nelder_mead: empty initial guess")
  }
  let simplex : Array[Array[Double]] = [x0.copy()]
  for i = 0; i < n; i = i + 1 {
    let v = x0.copy()
    let step = if v[i].abs() > 1.0e-12 { 0.05 * v[i] } else { 0.00025 }
    v[i] += step
    simplex.push(v)
  }
  let fvals = Array::makei(n + 1, fn(i) { f(simplex[i]) })
  let mut n_fev = n + 1
  let alpha = 1.0
  let gamma = 2.0
  let rho = 0.5
  let sigma = 0.5
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  while iter < max_iter {
    iter += 1
    // Sort vertices ascending by fval
    for i = 1; i <= n; i = i + 1 {
      let kv = fvals[i]
      let kp = simplex[i]
      let mut j = i - 1
      while j >= 0 && fvals[j] > kv {
        fvals[j + 1] = fvals[j]
        simplex[j + 1] = simplex[j]
        j -= 1
      }
      fvals[j + 1] = kv
      simplex[j + 1] = kp
    }
    // Check convergence (simplex size & function spread)
    let f_spread = (fvals[n] - fvals[0]).abs()
    let mut max_dx = 0.0
    for i = 1; i <= n; i = i + 1 {
      for k = 0; k < n; k = k + 1 {
        let d = (simplex[i][k] - simplex[0][k]).abs()
        if d > max_dx {
          max_dx = d
        }
      }
    }
    if f_spread <= tol && max_dx <= tol {
      converged = true
      status = TerminationReason::FunctionTolerance
      break
    }
    // Centroid of best n points
    let centroid = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      for k = 0; k < n; k = k + 1 {
        centroid[k] += simplex[i][k]
      }
    }
    let inv_n = 1.0 / n.to_double()
    for k = 0; k < n; k = k + 1 {
      centroid[k] *= inv_n
    }
    // Reflection
    let xr = Array::makei(n, fn(k) { centroid[k] + alpha * (centroid[k] - simplex[n][k]) })
    let fr = f(xr)
    n_fev += 1
    if fr < fvals[0] {
      // Expansion
      let xe = Array::makei(n, fn(k) { centroid[k] + gamma * (xr[k] - centroid[k]) })
      let fe = f(xe)
      n_fev += 1
      if fe < fr {
        simplex[n] = xe
        fvals[n] = fe
      } else {
        simplex[n] = xr
        fvals[n] = fr
      }
    } else if fr < fvals[n - 1] {
      simplex[n] = xr
      fvals[n] = fr
    } else {
      // Contraction
      let xc = if fr < fvals[n] {
        Array::makei(n, fn(k) { centroid[k] + rho * (xr[k] - centroid[k]) })
      } else {
        Array::makei(n, fn(k) { centroid[k] + rho * (simplex[n][k] - centroid[k]) })
      }
      let fc = f(xc)
      n_fev += 1
      if fc < @cmp.minimum(fr, fvals[n]) {
        simplex[n] = xc
        fvals[n] = fc
      } else {
        // Shrink
        for i = 1; i <= n; i = i + 1 {
          for k = 0; k < n; k = k + 1 {
            simplex[i][k] = simplex[0][k] + sigma * (simplex[i][k] - simplex[0][k])
          }
          fvals[i] = f(simplex[i])
          n_fev += 1
        }
      }
    }
  }
  let best_x = simplex[0].copy()
  let g = @numeric.numerical_gradient(f, best_x)
  {
    x: best_x,
    fun: fvals[0],
    grad: g,
    grad_norm: vec_inf_norm(g),
    n_iter: iter,
    n_fev,
    converged,
    status,
  }
}

///|
/// Unconstrained BFGS quasi-Newton optimizer with Armijo backtracking line search.
pub fn bfgs(
  f : (Array[Double]) -> Double,
  x0 : Array[Double],
  grad? : (Array[Double]) -> Array[Double],
  gtol? : Double = 1.0e-7,
  max_iter? : Int = 500,
) -> OptimizeResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("bfgs: empty initial guess")
  }
  let grad_fn = match grad {
    Some(gf) => gf
    None => fn(v) { @numeric.numerical_gradient(f, v) }
  }
  let mut x = x0.copy()
  let mut fx = f(x)
  let mut g = grad_fn(x)
  let mut n_fev = 1
  // Inverse Hessian approximation H initialized to I
  let h = @matrix.Matrix::identity(n)
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  while iter < max_iter {
    let gnorm = vec_inf_norm(g)
    if gnorm <= gtol {
      converged = true
      status = TerminationReason::GradientTolerance
      break
    }
    iter += 1
    // Search direction p = -H * g
    let hg = h.mat_vec(g)
    let p = Array::makei(n, fn(i) { -hg[i] })
    let mut dg = vec_dot(g, p)
    if dg >= 0.0 {
      // Reset H to identity if not a descent direction
      for i = 0; i < n; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          h.unsafe_set(i, j, if i == j { 1.0 } else { 0.0 })
        }
        p[i] = -g[i]
      }
      dg = vec_dot(g, p)
    }
    // Backtracking Armijo line search
    let mut alpha = 1.0
    let c1 = 1.0e-4
    let x_next = x.copy()
    let mut fx_next = fx
    let mut accepted = false
    for _ls = 0; _ls < 40; _ls = _ls + 1 {
      for i = 0; i < n; i = i + 1 {
        x_next[i] = x[i] + alpha * p[i]
      }
      fx_next = f(x_next)
      n_fev += 1
      if @numeric.is_finite(fx_next) && fx_next <= fx + c1 * alpha * dg {
        accepted = true
        break
      }
      alpha *= 0.5
    }
    if !accepted {
      status = TerminationReason::StepTolerance
      converged = vec_inf_norm(g) <= gtol * 100.0
      break
    }
    let g_next = grad_fn(x_next)
    let s = Array::makei(n, fn(i) { x_next[i] - x[i] })
    let y = Array::makei(n, fn(i) { g_next[i] - g[i] })
    let sy = vec_dot(s, y)
    if sy > 1.0e-14 * vec_norm(s) * vec_norm(y) {
      let rho = 1.0 / sy
      let hy = h.mat_vec(y)
      let yhy = vec_dot(y, hy)
      // BFGS inverse Hessian update:
      // H <- H + (sy + y^T H y) / sy^2 * (s s^T) - (H y s^T + s y^T H) / sy
      let c_ss = (sy + yhy) * rho * rho
      for i = 0; i < n; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          let hij = h.unsafe_get(i, j) +
            c_ss * s[i] * s[j] -
            rho * (hy[i] * s[j] + s[i] * hy[j])
          h.unsafe_set(i, j, hij)
        }
      }
    }
    x = x_next
    fx = fx_next
    g = g_next
  }
  {
    x,
    fun: fx,
    grad: g,
    grad_norm: vec_inf_norm(g),
    n_iter: iter,
    n_fev,
    converged,
    status,
  }
}

///|
/// Projected gradient `x - proj(x - g)` for box-constrained optimality checking.
fn projected_gradient(
  x : Array[Double],
  g : Array[Double],
  bounds : Bounds,
) -> Array[Double] {
  let n = x.length()
  Array::makei(n, fn(i) {
    let xi = x[i]
    let gi = g[i]
    let blocked_lo = match bounds.lower[i] {
      Some(lo) => xi <= lo && gi > 0.0
      None => false
    }
    let blocked_hi = match bounds.upper[i] {
      Some(hi) => xi >= hi && gi < 0.0
      None => false
    }
    if blocked_lo || blocked_hi {
      0.0
    } else {
      gi
    }
  })
}

///|
/// Limited-memory BFGS with box constraints (L-BFGS-B).
pub fn l_bfgs_b(
  f : (Array[Double]) -> Double,
  x0 : Array[Double],
  bounds : Bounds,
  grad? : (Array[Double]) -> Array[Double],
  m? : Int = 10,
  gtol? : Double = 1.0e-7,
  max_iter? : Int = 500,
) -> OptimizeResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("l_bfgs_b: empty initial guess")
  }
  if bounds.lower.length() != n || bounds.upper.length() != n {
    raise @numeric.InvalidDimension("l_bfgs_b: bounds length mismatch")
  }
  let grad_fn = match grad {
    Some(gf) => gf
    None => fn(v) { @numeric.numerical_gradient(f, v) }
  }
  let mut x = project_bounds(x0, bounds)
  let mut fx = f(x)
  let mut g = grad_fn(x)
  let mut n_fev = 1
  let s_hist : Array[Array[Double]] = []
  let y_hist : Array[Array[Double]] = []
  let rho_hist : Array[Double] = []
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  while iter < max_iter {
    let pg = projected_gradient(x, g, bounds)
    let pgnorm = vec_inf_norm(pg)
    if pgnorm <= gtol {
      converged = true
      status = TerminationReason::GradientTolerance
      break
    }
    iter += 1
    // Identify active bound mask: variable is active if at bound and -g points outward
    let active = Array::make(n, false)
    for i = 0; i < n; i = i + 1 {
      let at_lo = match bounds.lower[i] {
        Some(lo) => x[i] <= lo + 1.0e-14 && g[i] > 0.0
        None => false
      }
      let at_hi = match bounds.upper[i] {
        Some(hi) => x[i] >= hi - 1.0e-14 && g[i] < 0.0
        None => false
      }
      active[i] = at_lo || at_hi
    }
    // Two-loop L-BFGS recursion on free subspace
    let q = Array::makei(n, fn(i) { if active[i] { 0.0 } else { g[i] } })
    let k = s_hist.length()
    let alphas = Array::make(k, 0.0)
    for idx = k - 1; idx >= 0; idx = idx - 1 {
      let a = rho_hist[idx] * vec_dot(s_hist[idx], q)
      alphas[idx] = a
      for i = 0; i < n; i = i + 1 {
        if !active[i] {
          q[i] -= a * y_hist[idx][i]
        }
      }
    }
    let gamma_scale = if k > 0 {
      let y_last = y_hist[k - 1]
      let yy = vec_dot(y_last, y_last)
      if yy > 1.0e-30 {
        vec_dot(s_hist[k - 1], y_last) / yy
      } else {
        1.0
      }
    } else {
      1.0
    }
    let r = Array::makei(n, fn(i) {
      if active[i] { 0.0 } else { gamma_scale * q[i] }
    })
    for idx = 0; idx < k; idx = idx + 1 {
      let b = rho_hist[idx] * vec_dot(y_hist[idx], r)
      let diff = alphas[idx] - b
      for i = 0; i < n; i = i + 1 {
        if !active[i] {
          r[i] += s_hist[idx][i] * diff
        }
      }
    }
    let p = Array::makei(n, fn(i) { if active[i] { 0.0 } else { -r[i] } })
    if vec_dot(g, p) >= 0.0 {
      for i = 0; i < n; i = i + 1 {
        p[i] = if active[i] { 0.0 } else { -g[i] }
      }
    }
    // Projected backtracking line search
    let mut step = 1.0
    let mut x_next = x.copy()
    let mut fx_next = fx
    let mut accepted = false
    for _ls = 0; _ls < 40; _ls = _ls + 1 {
      let trial = Array::makei(n, fn(i) { x[i] + step * p[i] })
      x_next = project_bounds(trial, bounds)
      let d_actual = Array::makei(n, fn(i) { x_next[i] - x[i] })
      let gd = vec_dot(g, d_actual)
      fx_next = f(x_next)
      n_fev += 1
      if @numeric.is_finite(fx_next) && fx_next <= fx + 1.0e-4 * gd {
        accepted = true
        break
      }
      step *= 0.5
    }
    if !accepted {
      status = TerminationReason::StepTolerance
      converged = pgnorm <= gtol * 100.0
      break
    }
    let g_next = grad_fn(x_next)
    let s = Array::makei(n, fn(i) { x_next[i] - x[i] })
    let y = Array::makei(n, fn(i) { g_next[i] - g[i] })
    let sy = vec_dot(s, y)
    if sy > 1.0e-14 * vec_norm(s) * vec_norm(y) {
      if s_hist.length() == m {
        ignore(s_hist.remove(0))
        ignore(y_hist.remove(0))
        ignore(rho_hist.remove(0))
      }
      s_hist.push(s)
      y_hist.push(y)
      rho_hist.push(1.0 / sy)
    }
    x = x_next
    fx = fx_next
    g = g_next
  }
  let pg = projected_gradient(x, g, bounds)
  {
    x,
    fun: fx,
    grad: g,
    grad_norm: vec_inf_norm(pg),
    n_iter: iter,
    n_fev,
    converged,
    status,
  }
}

///|
/// Computes effective positive per-coordinate scales for FD stepping and scaled step norms.
fn effective_scales(
  x : Array[Double],
  x_scale : Array[Double]?,
) -> Array[Double] {
  let n = x.length()
  Array::makei(n, fn(col) {
    match x_scale {
      Some(s) =>
        if col < s.length() && @numeric.is_finite(s[col]) && s[col].abs() > 0.0 {
          s[col].abs()
        } else {
          let ax = x[col].abs()
          if ax > 0.0 { ax } else { 1.0 }
        }
      None => {
        let ax = x[col].abs()
        if ax > 0.0 { ax } else { 1.0 }
      }
    }
  })
}

///|
/// Scaled Euclidean norm `||v / s||_2`.
fn scaled_vec_norm(v : Array[Double], s : Array[Double]) -> Double {
  let n = v.length()
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    let q = v.unsafe_get(i) / s.unsafe_get(i)
    sum += q * q
  }
  sum.sqrt()
}

///|
/// MINPACK scale-invariant cosine optimality criterion:
/// `max_k |pg_k| / (||sqrt(W) J_{:,k}||_2 * ||sqrt(W) r||_2)`.
fn compute_cosine_grad_norm(
  j_mat : @matrix.Matrix,
  weights : Array[Double],
  r : Array[Double],
  pg : Array[Double],
) -> Double {
  let m = r.length()
  let n = pg.length()
  let mut r_sq = 0.0
  for i = 0; i < m; i = i + 1 {
    let ri = r.unsafe_get(i)
    r_sq += weights.unsafe_get(i) * ri * ri
  }
  let r_norm = r_sq.sqrt()
  if r_norm <= 0.0 {
    return 0.0
  }
  let j_raw = j_mat.raw_data()
  let mut max_cos = 0.0
  for col = 0; col < n; col = col + 1 {
    let pgk = pg.unsafe_get(col).abs()
    if pgk == 0.0 {
      continue
    }
    let mut col_sq = 0.0
    for i = 0; i < m; i = i + 1 {
      let jic = j_raw.unsafe_get(i * n + col)
      col_sq += weights.unsafe_get(i) * jic * jic
    }
    let col_norm = col_sq.sqrt()
    if col_norm > 0.0 {
      let c = pgk / (col_norm * r_norm)
      if c > max_cos {
        max_cos = c
      }
    }
  }
  max_cos
}

///|
/// Evaluates the Jacobian analytically (if `jac` is provided) or via bounds-safe
/// finite differences that NEVER step outside `[bounds.lower, bounds.upper]`.
fn eval_jacobian_bounded(
  residual_fn : (Array[Double]) -> Array[Double],
  jac : ((Array[Double]) -> @matrix.Matrix)?,
  x : Array[Double],
  r0 : Array[Double],
  bounds : Bounds,
  x_scale : Array[Double]?,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.length()
  let m = r0.length()
  match jac {
    Some(jf) => {
      let jm = jf(x)
      if jm.rows() != m || jm.cols() != n {
        raise @numeric.InvalidDimension(
          "jacobian shape (\{jm.rows()}x\{jm.cols()}) does not match expected (\{m}x\{n})",
        )
      }
      let jraw = jm.raw_data()
      for i = 0; i < m * n; i = i + 1 {
        if !@numeric.is_finite(jraw.unsafe_get(i)) {
          raise @numeric.InvalidInput("jacobian contains NaN or Inf")
        }
      }
      jm
    }
    None => {
      let jmat = @matrix.Matrix::zeros(m, n)
      let jraw = jmat.raw_data()
      let xp = x.copy()
      let scales = effective_scales(x, x_scale)
      for col = 0; col < n; col = col + 1 {
        let xj = x.unsafe_get(col)
        let sc = scales.unsafe_get(col)
        let h_mag = @cmp.maximum(1.0e-7 * sc, 1.0e-300)
        let lo_ok = match bounds.lower[col] {
          Some(lo) => xj - h_mag >= lo
          None => true
        }
        let hi_ok = match bounds.upper[col] {
          Some(hi) => xj + h_mag <= hi
          None => true
        }
        if lo_ok && hi_ok {
          // Central difference strictly inside bounds
          xp.unsafe_set(col, xj + h_mag)
          let rp = residual_fn(xp)
          if rp.length() != m {
            raise @numeric.InvalidDimension(
              "residual_fn returned length \{rp.length()}, expected \{m}",
            )
          }
          xp.unsafe_set(col, xj - h_mag)
          let rm = residual_fn(xp)
          if rm.length() != m {
            raise @numeric.InvalidDimension(
              "residual_fn returned length \{rm.length()}, expected \{m}",
            )
          }
          xp.unsafe_set(col, xj)
          let inv_2h = 0.5 / h_mag
          for i = 0; i < m; i = i + 1 {
            jraw.unsafe_set(
              i * n + col,
              (rp.unsafe_get(i) - rm.unsafe_get(i)) * inv_2h,
            )
          }
        } else if hi_ok {
          // Forward difference (at lower bound)
          xp.unsafe_set(col, xj + h_mag)
          let rp = residual_fn(xp)
          if rp.length() != m {
            raise @numeric.InvalidDimension(
              "residual_fn returned length \{rp.length()}, expected \{m}",
            )
          }
          xp.unsafe_set(col, xj)
          let inv_h = 1.0 / h_mag
          for i = 0; i < m; i = i + 1 {
            jraw.unsafe_set(
              i * n + col,
              (rp.unsafe_get(i) - r0.unsafe_get(i)) * inv_h,
            )
          }
        } else if lo_ok {
          // Backward difference (at upper bound)
          xp.unsafe_set(col, xj - h_mag)
          let rm = residual_fn(xp)
          if rm.length() != m {
            raise @numeric.InvalidDimension(
              "residual_fn returned length \{rm.length()}, expected \{m}",
            )
          }
          xp.unsafe_set(col, xj)
          let inv_h = 1.0 / h_mag
          for i = 0; i < m; i = i + 1 {
            jraw.unsafe_set(
              i * n + col,
              (r0.unsafe_get(i) - rm.unsafe_get(i)) * inv_h,
            )
          }
        } else {
          // Very tight box: take half the available room toward the farther bound
          let room_hi = match bounds.upper[col] {
            Some(hi) => hi - xj
            None => h_mag
          }
          let room_lo = match bounds.lower[col] {
            Some(lo) => xj - lo
            None => h_mag
          }
          let min_room = @cmp.maximum(1.0e-15 * sc, 1.0e-300)
          if room_hi >= room_lo && room_hi > min_room {
            let h = 0.5 * room_hi
            xp.unsafe_set(col, xj + h)
            let rp = residual_fn(xp)
            if rp.length() != m {
              raise @numeric.InvalidDimension(
                "residual_fn returned length \{rp.length()}, expected \{m}",
              )
            }
            xp.unsafe_set(col, xj)
            let inv_h = 1.0 / h
            for i = 0; i < m; i = i + 1 {
              jraw.unsafe_set(
                i * n + col,
                (rp.unsafe_get(i) - r0.unsafe_get(i)) * inv_h,
              )
            }
          } else if room_lo > min_room {
            let h = 0.5 * room_lo
            xp.unsafe_set(col, xj - h)
            let rm = residual_fn(xp)
            if rm.length() != m {
              raise @numeric.InvalidDimension(
                "residual_fn returned length \{rm.length()}, expected \{m}",
              )
            }
            xp.unsafe_set(col, xj)
            let inv_h = 1.0 / h
            for i = 0; i < m; i = i + 1 {
              jraw.unsafe_set(
                i * n + col,
                (r0.unsafe_get(i) - rm.unsafe_get(i)) * inv_h,
              )
            }
          }
        }
      }
      jmat
    }
  }
}

///|
/// Computes robust least-squares cost `0.5 * sum rho(r_i^2)` and IRLS weights `w_i = rho'(r_i^2)`.
fn compute_cost_and_weights(
  r : Array[Double],
  loss : LossFunction,
) -> (Double, Array[Double]) {
  let m = r.length()
  let w = Array::make(m, 1.0)
  let mut cost = 0.0
  for i = 0; i < m; i = i + 1 {
    let (rho, d_rho) = eval_loss(loss, r[i] * r[i])
    cost += 0.5 * rho
    w[i] = d_rho
  }
  (cost, w)
}

///|
/// Levenberg-Marquardt nonlinear least squares with optional box bounds, parameter scaling, and robust loss.
/// Minimizes `0.5 * sum rho(r_i(x)^2)` with Marquardt diagonal scaling, active-bound freezing,
/// bounds-safe finite differences, scale-invariant convergence tests, and Nielsen damping.
pub fn levenberg_marquardt(
  residual_fn : (Array[Double]) -> Array[Double],
  x0 : Array[Double],
  jac? : (Array[Double]) -> @matrix.Matrix,
  bounds? : Bounds,
  x_scale? : Array[Double],
  loss? : LossFunction = LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> LeastSquaresResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("levenberg_marquardt: empty parameter vector")
  }
  for v in x0 {
    if !@numeric.is_finite(v) {
      raise @numeric.InvalidInput("levenberg_marquardt: initial x0 contains NaN or Inf")
    }
  }
  let bnd = match bounds {
    Some(b) => {
      validate_bounds(b, n, "levenberg_marquardt")
      b
    }
    None => Bounds::unbounded(n)
  }
  let mut x = project_bounds(x0, bnd)
  let mut r = residual_fn(x)
  let m = r.length()
  if m == 0 {
    raise @numeric.InvalidInput("levenberg_marquardt: empty residual vector")
  }
  for ri in r {
    if !@numeric.is_finite(ri) {
      raise @numeric.InvalidInput("levenberg_marquardt: initial residual contains NaN or Inf")
    }
  }
  let (init_cost, init_w) = compute_cost_and_weights(r, loss)
  let mut cost = init_cost
  let mut weights = init_w
  let mut j_mat = eval_jacobian_bounded(residual_fn, jac, x, r, bnd, x_scale)
  let mut n_fev = 1
  let mut n_jev = 1
  let mut lambda = 1.0e-3
  let mut nu = 2.0
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  let mut grad_norm = 0.0
  let mut cos_grad = 0.0

  // Reusable workspace buffers for normal equations & in-place Cholesky solve
  let a_raw = FixedArray::make(n * n, 0.0)
  let l_work = FixedArray::make(n * n, 0.0)
  let y_work = FixedArray::make(n, 0.0)
  let g = Array::make(n, 0.0)
  let diag_scale = FixedArray::make(n, 1.0)
  let solve_spd_in_place = fn(lam : Double) -> Array[Double]? {
    // Factor (A + lam * diag_scale) = L * L^T into l_work (zero Matrix allocations)
    // Pivot check is per-diagonal relative so mixed-scale variables (e.g. 1e-6 vs 1) never falsely fail.
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let di = a_raw.unsafe_get(ri + i) + lam * diag_scale.unsafe_get(i)
      if di <= 0.0 || !@numeric.is_finite(di) {
        return None
      }
      let piv_floor = @cmp.maximum(1.0e-14 * di, 1.0e-300)
      for j = 0; j <= i; j = j + 1 {
        let rj = j * n
        let mut s = a_raw.unsafe_get(ri + j)
        if i == j {
          s += lam * diag_scale.unsafe_get(i)
        }
        for k = 0; k < j; k = k + 1 {
          s -= l_work.unsafe_get(ri + k) * l_work.unsafe_get(rj + k)
        }
        if i == j {
          if s <= piv_floor || !@numeric.is_finite(s) {
            return None
          }
          l_work.unsafe_set(ri + i, s.sqrt())
        } else {
          l_work.unsafe_set(ri + j, s / l_work.unsafe_get(rj + j))
        }
      }
    }
    // Forward solve L * y = -g
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut s = -g.unsafe_get(i)
      for j = 0; j < i; j = j + 1 {
        s -= l_work.unsafe_get(ri + j) * y_work.unsafe_get(j)
      }
      y_work.unsafe_set(i, s / l_work.unsafe_get(ri + i))
    }
    // Backward solve L^T * step = y
    let step = Array::make(n, 0.0)
    for i = n - 1; i >= 0; i = i - 1 {
      let mut s = y_work.unsafe_get(i)
      for j = i + 1; j < n; j = j + 1 {
        s -= l_work.unsafe_get(j * n + i) * step.unsafe_get(j)
      }
      step.unsafe_set(i, s / l_work.unsafe_get(i * n + i))
    }
    Some(step)
  }

  while iter < max_iter {
    // Build normal equations A = J^T * W * J, g = J^T * W * r streaming row-by-row over J
    for idx = 0; idx < n * n; idx = idx + 1 {
      a_raw.unsafe_set(idx, 0.0)
    }
    for col = 0; col < n; col = col + 1 {
      g.unsafe_set(col, 0.0)
    }
    let j_raw = j_mat.raw_data()
    for i = 0; i < m; i = i + 1 {
      let wi = weights.unsafe_get(i)
      let wr = wi * r.unsafe_get(i)
      let row_off = i * n
      for col = 0; col < n; col = col + 1 {
        let jic = j_raw.unsafe_get(row_off + col)
        g.unsafe_set(col, g.unsafe_get(col) + jic * wr)
        let wj = wi * jic
        let a_row = col * n
        for col2 = col; col2 < n; col2 = col2 + 1 {
          a_raw.unsafe_set(
            a_row + col2,
            a_raw.unsafe_get(a_row + col2) + wj * j_raw.unsafe_get(row_off + col2),
          )
        }
      }
    }
    // Mirror upper triangle to lower triangle
    for col = 0; col < n; col = col + 1 {
      for col2 = col + 1; col2 < n; col2 = col2 + 1 {
        a_raw.unsafe_set(col2 * n + col, a_raw.unsafe_get(col * n + col2))
      }
    }
    let pg = projected_gradient(x, g, bnd)
    grad_norm = vec_inf_norm(pg)
    cos_grad = compute_cosine_grad_norm(j_mat, weights, r, pg)
    if cost == 0.0 || (init_cost > 0.0 && cost <= 1.0e-30 * init_cost) {
      converged = true
      status = TerminationReason::CostTolerance
      break
    }
    if cos_grad <= gtol {
      converged = true
      status = TerminationReason::GradientTolerance
      break
    }
    iter += 1
    // Freeze outward-facing active bound rows/columns so blocked variables cannot
    // steal step direction from free variables or create an ascent step upon projection.
    let mut max_a_diag = 0.0
    for k = 0; k < n; k = k + 1 {
      if pg.unsafe_get(k) != 0.0 || g.unsafe_get(k) == 0.0 {
        let d = a_raw.unsafe_get(k * n + k)
        if d > max_a_diag {
          max_a_diag = d
        }
      }
    }
    let frozen_diag = if max_a_diag > 0.0 { max_a_diag } else { 1.0 }
    for k = 0; k < n; k = k + 1 {
      if pg.unsafe_get(k) == 0.0 && g.unsafe_get(k) != 0.0 {
        for j = 0; j < n; j = j + 1 {
          a_raw.unsafe_set(k * n + j, 0.0)
          a_raw.unsafe_set(j * n + k, 0.0)
        }
        a_raw.unsafe_set(k * n + k, frozen_diag)
        g.unsafe_set(k, 0.0)
      }
    }
    let scales = effective_scales(x, x_scale)
    let x_scaled_norm = scaled_vec_norm(x, scales)
    for k = 0; k < n; k = k + 1 {
      let d = a_raw.unsafe_get(k * n + k)
      if d > 0.0 {
        diag_scale.unsafe_set(k, d)
      } else {
        let s = scales.unsafe_get(k)
        diag_scale.unsafe_set(k, 1.0 / (s * s))
      }
    }
    let mut step_accepted = false
    for inner = 0; inner < 25; inner = inner + 1 {
      let step_res = solve_spd_in_place(lambda)
      match step_res {
        None => {
          lambda *= 10.0
        }
        Some(raw_step) => {
          let cand = project_bounds(
            Array::makei(n, fn(k) { x[k] + raw_step[k] }),
            bnd,
          )
          let actual_step = Array::makei(n, fn(k) { cand[k] - x[k] })
          let step_norm = scaled_vec_norm(actual_step, scales)
          if step_norm <= xtol * (xtol + x_scaled_norm) {
            if inner == 0 {
              converged = true
              status = TerminationReason::StepTolerance
              step_accepted = true
            }
            break
          }
          let r_cand = residual_fn(cand)
          if r_cand.length() != m {
            raise @numeric.InvalidDimension(
              "levenberg_marquardt: residual_fn returned length \{r_cand.length()}, expected \{m}",
            )
          }
          n_fev += 1
          let (cost_cand, w_cand) = compute_cost_and_weights(r_cand, loss)
          // Predicted quadratic reduction: -(g^T p + 0.5 p^T A p)
          let mut gp = 0.0
          let mut pap = 0.0
          for row = 0; row < n; row = row + 1 {
            let pr = actual_step.unsafe_get(row)
            gp += g.unsafe_get(row) * pr
            let r_off = row * n
            let mut s = 0.0
            for col = 0; col < n; col = col + 1 {
              s += a_raw.unsafe_get(r_off + col) * actual_step.unsafe_get(col)
            }
            pap += pr * s
          }
          let pred_red = -(gp + 0.5 * pap)
          let act_red = cost - cost_cand
          if act_red > 0.0 && @numeric.is_finite(cost_cand) {
            let rho = if pred_red > 0.0 { act_red / pred_red } else { 1.0 }
            let rel_cost_change = if cost > 0.0 { act_red / cost } else { 0.0 }
            x = cand
            r = r_cand
            cost = cost_cand
            weights = w_cand
            j_mat = eval_jacobian_bounded(residual_fn, jac, x, r, bnd, x_scale)
            n_jev += 1
            // Nielsen smooth damping update
            let factor = 1.0 - @math.pow(2.0 * rho - 1.0, 3.0)
            lambda *= @cmp.maximum(1.0 / 3.0, factor)
            lambda = @numeric.clamp(lambda, 1.0e-14, 1.0e14)
            nu = 2.0
            step_accepted = true
            if rel_cost_change <= ftol {
              converged = true
              status = TerminationReason::FunctionTolerance
            }
            break
          } else {
            lambda *= nu
            nu *= 2.0
            if lambda > 1.0e16 {
              break
            }
          }
        }
      }
    }
    if converged || !step_accepted {
      if !converged {
        status = TerminationReason::StepTolerance
        converged = cos_grad <= gtol * 1.0e4
      }
      break
    }
  }
  {
    x,
    residuals: r,
    cost,
    grad_norm,
    jacobian: j_mat,
    n_iter: iter,
    n_fev,
    n_jev,
    converged,
    status,
  }
}

///|
/// Trust-Region Reflective (TRF) nonlinear least squares with explicit trust-region radius,
/// box bounds, parameter scaling, active-bound freezing, and bounds-safe finite differences.
pub fn trust_region_reflective(
  residual_fn : (Array[Double]) -> Array[Double],
  x0 : Array[Double],
  jac? : (Array[Double]) -> @matrix.Matrix,
  bounds? : Bounds,
  x_scale? : Array[Double],
  loss? : LossFunction = LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> LeastSquaresResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("trust_region_reflective: empty parameter vector")
  }
  for v in x0 {
    if !@numeric.is_finite(v) {
      raise @numeric.InvalidInput(
        "trust_region_reflective: initial x0 contains NaN or Inf",
      )
    }
  }
  let bnd = match bounds {
    Some(b) => {
      validate_bounds(b, n, "trust_region_reflective")
      b
    }
    None => Bounds::unbounded(n)
  }
  let mut x = project_bounds(x0, bnd)
  let mut r = residual_fn(x)
  let m = r.length()
  if m == 0 {
    raise @numeric.InvalidInput("trust_region_reflective: empty residual vector")
  }
  for ri in r {
    if !@numeric.is_finite(ri) {
      raise @numeric.InvalidInput(
        "trust_region_reflective: initial residual contains NaN or Inf",
      )
    }
  }
  let (init_cost, w0) = compute_cost_and_weights(r, loss)
  let mut cost = init_cost
  let mut weights = w0
  let mut j_mat = eval_jacobian_bounded(residual_fn, jac, x, r, bnd, x_scale)
  let mut n_fev = 1
  let mut n_jev = 1
  let init_scales = effective_scales(x, x_scale)
  let mut delta = @cmp.maximum(1.0, scaled_vec_norm(x, init_scales))
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  let mut grad_norm = 0.0
  let mut cos_grad = 0.0

  while iter < max_iter {
    let a = @matrix.Matrix::zeros(n, n)
    let g = Array::make(n, 0.0)
    for col = 0; col < n; col = col + 1 {
      let mut gv = 0.0
      for i = 0; i < m; i = i + 1 {
        gv += j_mat.unsafe_get(i, col) * weights[i] * r[i]
      }
      g[col] = gv
      for col2 = col; col2 < n; col2 = col2 + 1 {
        let mut s = 0.0
        for i = 0; i < m; i = i + 1 {
          s += j_mat.unsafe_get(i, col) * weights[i] * j_mat.unsafe_get(i, col2)
        }
        a.unsafe_set(col, col2, s)
        a.unsafe_set(col2, col, s)
      }
    }
    let pg = projected_gradient(x, g, bnd)
    grad_norm = vec_inf_norm(pg)
    cos_grad = compute_cosine_grad_norm(j_mat, weights, r, pg)
    if cost == 0.0 || (init_cost > 0.0 && cost <= 1.0e-30 * init_cost) {
      converged = true
      status = TerminationReason::CostTolerance
      break
    }
    if cos_grad <= gtol {
      converged = true
      status = TerminationReason::GradientTolerance
      break
    }
    iter += 1
    let scales = effective_scales(x, x_scale)
    let x_scaled_norm = scaled_vec_norm(x, scales)
    // Work in scaled coordinates u = x / scales so trust-region radius is scale-invariant:
    // g_s[k] = scales[k] * pg[k], A_s[i,j] = scales[i] * A[i,j] * scales[j]
    let g_s = Array::makei(n, fn(k) { scales[k] * pg[k] })
    let a_s_g = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let si = scales[i]
      let mut s = 0.0
      for j = 0; j < n; j = j + 1 {
        s += a.unsafe_get(i, j) * (scales[j] * g_s[j])
      }
      a_s_g[i] = si * s
    }
    let g_sq = vec_dot(g_s, g_s)
    let gag = vec_dot(g_s, a_s_g)
    let tau_c = if gag > 0.0 {
      g_sq / gag
    } else {
      delta / @cmp.maximum(1.0e-300, g_sq.sqrt())
    }
    let p_u_s = Array::makei(n, fn(k) { -tau_c * g_s[k] })
    // Gauss-Newton step in scaled coordinates: (sqrt(W)*J*diag(scales)) * p_s = -sqrt(W)*r
    let j_w = @matrix.Matrix::zeros(m, n)
    let r_w = Array::make(m, 0.0)
    for i = 0; i < m; i = i + 1 {
      let sw = weights[i].sqrt()
      r_w[i] = -sw * r[i]
      for col = 0; col < n; col = col + 1 {
        if pg[col] == 0.0 && g[col] != 0.0 {
          j_w.unsafe_set(i, col, 0.0)
        } else {
          j_w.unsafe_set(i, col, sw * j_mat.unsafe_get(i, col) * scales[col])
        }
      }
    }
    let p_gn_s = @linalg.lstsq(j_w, r_w).x
    // Dogleg combination inside trust region of radius delta (in scaled coordinates)
    let mut accepted = false
    for sub = 0; sub < 25; sub = sub + 1 {
      let p_s = if vec_norm(p_gn_s) <= delta {
        p_gn_s
      } else if vec_norm(p_u_s) >= delta {
        let sc = delta / @cmp.maximum(1.0e-300, vec_norm(p_u_s))
        Array::makei(n, fn(k) { sc * p_u_s[k] })
      } else {
        // Solve ||p_u_s + tau*(p_gn_s - p_u_s)||^2 = delta^2 for tau in [0, 1]
        let diff = Array::makei(n, fn(k) { p_gn_s[k] - p_u_s[k] })
        let qa = vec_dot(diff, diff)
        let qb = 2.0 * vec_dot(p_u_s, diff)
        let qc = vec_dot(p_u_s, p_u_s) - delta * delta
        let disc = @cmp.maximum(0.0, qb * qb - 4.0 * qa * qc)
        let tau = if qa > 0.0 {
          @numeric.clamp((-qb + disc.sqrt()) / (2.0 * qa), 0.0, 1.0)
        } else {
          0.0
        }
        Array::makei(n, fn(k) { p_u_s[k] + tau * diff[k] })
      }
      let cand = project_bounds(
        Array::makei(n, fn(k) { x[k] + p_s[k] * scales[k] }),
        bnd,
      )
      let p_act = Array::makei(n, fn(k) { cand[k] - x[k] })
      let p_norm = scaled_vec_norm(p_act, scales)
      if p_norm <= xtol * (xtol + x_scaled_norm) {
        if sub == 0 {
          converged = true
          status = TerminationReason::StepTolerance
          accepted = true
        }
        break
      }
      let r_cand = residual_fn(cand)
      if r_cand.length() != m {
        raise @numeric.InvalidDimension(
          "trust_region_reflective: residual_fn returned length \{r_cand.length()}, expected \{m}",
        )
      }
      n_fev += 1
      let (cost_cand, w_cand) = compute_cost_and_weights(r_cand, loss)
      let ap = a.mat_vec(p_act)
      let pred = -(vec_dot(g, p_act) + 0.5 * vec_dot(p_act, ap))
      let act = cost - cost_cand
      let rho = if pred > 0.0 { act / pred } else { -1.0 }
      if rho < 0.25 {
        delta *= 0.25
      } else if rho > 0.75 && p_norm >= 0.9 * delta {
        delta = @cmp.minimum(2.0 * delta, 1.0e10)
      }
      if rho > 0.0 && @numeric.is_finite(cost_cand) {
        let rel_change = if cost > 0.0 { act / cost } else { 0.0 }
        x = cand
        r = r_cand
        cost = cost_cand
        weights = w_cand
        j_mat = eval_jacobian_bounded(residual_fn, jac, x, r, bnd, x_scale)
        n_jev += 1
        accepted = true
        if rel_change <= ftol {
          converged = true
          status = TerminationReason::FunctionTolerance
        }
        break
      }
      if delta < 1.0e-15 * @cmp.maximum(1.0, x_scaled_norm) {
        break
      }
    }
    if converged || !accepted {
      if !converged {
        status = TerminationReason::StepTolerance
        converged = cos_grad <= gtol * 1.0e4
      }
      break
    }
  }
  {
    x,
    residuals: r,
    cost,
    grad_norm,
    jacobian: j_mat,
    n_iter: iter,
    n_fev,
    n_jev,
    converged,
    status,
  }
}

///|
/// Linear Programming (LP) via Two-Phase Simplex with Bland's anti-cycling rule.
/// Minimizes `c^T * x` subject to `A_ub * x <= b_ub`, `A_eq * x = b_eq`, and `x >= 0`.
pub fn linprog(
  c : Array[Double],
  a_ub : @matrix.Matrix,
  b_ub : Array[Double],
  a_eq? : @matrix.Matrix,
  b_eq? : Array[Double],
  max_iter? : Int = 2000,
) -> OptimizeResult raise @numeric.NumericError {
  let n = c.length()
  let m_ub = a_ub.rows()
  if m_ub > 0 && a_ub.cols() != n {
    raise @numeric.InvalidDimension("linprog: A_ub cols != c length")
  }
  if b_ub.length() != m_ub {
    raise @numeric.InvalidDimension("linprog: b_ub length != A_ub rows")
  }
  let (m_eq, eq_mat, eq_rhs) = match (a_eq, b_eq) {
    (Some(ae), Some(be)) => {
      if ae.rows() != be.length() || (ae.rows() > 0 && ae.cols() != n) {
        raise @numeric.InvalidDimension("linprog: A_eq / b_eq dimension mismatch")
      }
      (ae.rows(), ae, be)
    }
    (None, None) => (0, @matrix.Matrix::zeros(0, n), [])
    _ => raise @numeric.InvalidInput("linprog: a_eq and b_eq must both be provided")
  }
  let m = m_ub + m_eq
  if m == 0 {
    return {
      x: Array::make(n, 0.0),
      fun: 0.0,
      grad: c.copy(),
      grad_norm: vec_inf_norm(c),
      n_iter: 0,
      n_fev: 1,
      converged: true,
      status: TerminationReason::Optimal,
    }
  }
  // Build standard form: A_std * y = b_std >= 0 with slacks for inequalities and artificials where needed
  // Variables: [x_0..x_{n-1}, s_0..s_{m_ub-1}, art_0..art_{n_art-1}]
  let row_signs = Array::make(m, 1.0)
  let rhs = Array::make(m, 0.0)
  let art_for_row = Array::make(m, -1)
  let mut n_art = 0
  for i = 0; i < m_ub; i = i + 1 {
    if b_ub[i] < 0.0 {
      row_signs[i] = -1.0
      rhs[i] = -b_ub[i]
      art_for_row[i] = n_art
      n_art += 1
    } else {
      rhs[i] = b_ub[i]
    }
  }
  for i = 0; i < m_eq; i = i + 1 {
    let r = m_ub + i
    if eq_rhs[i] < 0.0 {
      row_signs[r] = -1.0
      rhs[r] = -eq_rhs[i]
    } else {
      rhs[r] = eq_rhs[i]
    }
    art_for_row[r] = n_art
    n_art += 1
  }
  let total_vars = n + m_ub + n_art
  let cols = total_vars + 1 // last col is RHS
  // Tableau has m + 1 rows (last row is objective)
  let tab = Array::makei(m + 1, fn(_) { Array::make(cols, 0.0) })
  let basis = Array::make(m, 0)
  for i = 0; i < m_ub; i = i + 1 {
    let sgn = row_signs[i]
    for j = 0; j < n; j = j + 1 {
      tab[i][j] = sgn * a_ub.unsafe_get(i, j)
    }
    tab[i][n + i] = sgn // slack
    if art_for_row[i] >= 0 {
      let acol = n + m_ub + art_for_row[i]
      tab[i][acol] = 1.0
      basis[i] = acol
    } else {
      basis[i] = n + i
    }
    tab[i][total_vars] = rhs[i]
  }
  for i = 0; i < m_eq; i = i + 1 {
    let r = m_ub + i
    let sgn = row_signs[r]
    for j = 0; j < n; j = j + 1 {
      tab[r][j] = sgn * eq_mat.unsafe_get(i, j)
    }
    let acol = n + m_ub + art_for_row[r]
    tab[r][acol] = 1.0
    basis[r] = acol
    tab[r][total_vars] = rhs[r]
  }

  let pivot_fn = fn(p_row : Int, p_col : Int) {
    let piv = tab[p_row][p_col]
    for j = 0; j < cols; j = j + 1 {
      tab[p_row][j] /= piv
    }
    for i = 0; i <= m; i = i + 1 {
      if i != p_row {
        let factor = tab[i][p_col]
        if factor != 0.0 {
          for j = 0; j < cols; j = j + 1 {
            tab[i][j] -= factor * tab[p_row][j]
          }
        }
      }
    }
    basis[p_row] = p_col
  }

  let run_simplex = fn(active_vars : Int, budget : Int) -> (Int, TerminationReason) {
    let mut it = 0
    while it < budget {
      // Bland's rule: choose smallest entering index with reduced cost < -eps
      let mut enter = -1
      for j = 0; j < active_vars; j = j + 1 {
        if tab[m][j] < -1.0e-11 {
          enter = j
          break
        }
      }
      if enter < 0 {
        return (it, TerminationReason::Optimal)
      }
      // Ratio test
      let mut leave = -1
      let mut best_ratio = 1.0e300
      for i = 0; i < m; i = i + 1 {
        let a_ie = tab[i][enter]
        if a_ie > 1.0e-12 {
          let ratio = tab[i][total_vars] / a_ie
          if ratio < best_ratio - 1.0e-12 ||
            ((ratio - best_ratio).abs() <= 1.0e-12 &&
              (leave < 0 || basis[i] < basis[leave])) {
            best_ratio = ratio
            leave = i
          }
        }
      }
      if leave < 0 {
        return (it, TerminationReason::Unbounded)
      }
      pivot_fn(leave, enter)
      it += 1
    }
    (it, TerminationReason::MaxIterations)
  }

  let mut total_iter = 0
  // Phase 1: minimize sum of artificial variables if any exist
  if n_art > 0 {
    for j = 0; j < cols; j = j + 1 {
      tab[m][j] = 0.0
    }
    for a_idx = 0; a_idx < n_art; a_idx = a_idx + 1 {
      tab[m][n + m_ub + a_idx] = 1.0
    }
    // Eliminate basic artificials from objective row
    for i = 0; i < m; i = i + 1 {
      if basis[i] >= n + m_ub {
        for j = 0; j < cols; j = j + 1 {
          tab[m][j] -= tab[i][j]
        }
      }
    }
    let (it1, st1) = run_simplex(total_vars, max_iter)
    total_iter += it1
    // Note: tab[m][total_vars] holds -obj_value
    let phase1_obj = -tab[m][total_vars]
    if st1 != TerminationReason::Optimal || phase1_obj > 1.0e-7 {
      return {
        x: Array::make(n, 0.0),
        fun: 0.0,
        grad: c.copy(),
        grad_norm: vec_inf_norm(c),
        n_iter: total_iter,
        n_fev: total_iter,
        converged: false,
        status: TerminationReason::Infeasible,
      }
    }
    // Drive any degenerate zero-valued artificials out of basis
    for i = 0; i < m; i = i + 1 {
      if basis[i] >= n + m_ub {
        for j = 0; j < n + m_ub; j = j + 1 {
          if tab[i][j].abs() > 1.0e-10 {
            pivot_fn(i, j)
            break
          }
        }
      }
    }
  }
  // Phase 2: original objective c^T * x
  for j = 0; j < cols; j = j + 1 {
    tab[m][j] = 0.0
  }
  for j = 0; j < n; j = j + 1 {
    tab[m][j] = c[j]
  }
  for i = 0; i < m; i = i + 1 {
    let bcol = basis[i]
    if bcol < n {
      let cb = tab[m][bcol]
      if cb != 0.0 {
        for j = 0; j < cols; j = j + 1 {
          tab[m][j] -= cb * tab[i][j]
        }
      }
    }
  }
  let (it2, st2) = run_simplex(n + m_ub, max_iter)
  total_iter += it2
  let x = Array::make(n, 0.0)
  for i = 0; i < m; i = i + 1 {
    if basis[i] < n {
      x[basis[i]] = @cmp.maximum(0.0, tab[i][total_vars])
    }
  }
  let fun = vec_dot(c, x)
  {
    x,
    fun,
    grad: c.copy(),
    grad_norm: vec_inf_norm(c),
    n_iter: total_iter,
    n_fev: total_iter,
    converged: st2 == TerminationReason::Optimal,
    status: st2,
  }
}

///|
/// Solves an equality-constrained QP `min 0.5*p^T*H*p + g^T*p` s.t. `A*p = b` via KKT system.
fn solve_eq_qp(
  h : @matrix.Matrix,
  g : Array[Double],
  a : Array[Array[Double]],
  b : Array[Double],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n = g.length()
  let m = a.length()
  let dim = n + m
  let kkt = @matrix.Matrix::zeros(dim, dim)
  let rhs = Array::make(dim, 0.0)
  for i = 0; i < n; i = i + 1 {
    rhs[i] = -g[i]
    for j = 0; j < n; j = j + 1 {
      kkt.unsafe_set(i, j, h.unsafe_get(i, j))
    }
  }
  for i = 0; i < m; i = i + 1 {
    rhs[n + i] = b[i]
    for j = 0; j < n; j = j + 1 {
      let aij = a[i][j]
      kkt.unsafe_set(n + i, j, aij)
      kkt.unsafe_set(j, n + i, aij)
    }
  }
  let sol = try {
    @linalg.solve(kkt, rhs)
  } catch {
    _ => @linalg.lstsq(kkt, rhs).x
  }
  let p = Array::makei(n, fn(i) { sol[i] })
  let lam = Array::makei(m, fn(i) { sol[n + i] })
  (p, lam)
}

///|
/// Convex Quadratic Programming (QP) via Primal Active-Set Method.
/// Minimizes `0.5 * x^T * H * x + c^T * x` subject to `A_eq * x = b_eq` and `A_ineq * x <= b_ineq`.
pub fn quadprog(
  h : @matrix.Matrix,
  c : Array[Double],
  a_eq? : @matrix.Matrix,
  b_eq? : Array[Double],
  a_ineq? : @matrix.Matrix,
  b_ineq? : Array[Double],
  x0? : Array[Double],
  max_iter? : Int = 200,
) -> OptimizeResult raise @numeric.NumericError {
  let n = c.length()
  if h.rows() != n || h.cols() != n {
    raise @numeric.InvalidDimension("quadprog: H must be n x n")
  }
  let eq_rows : Array[Array[Double]] = []
  let eq_vals : Array[Double] = []
  match (a_eq, b_eq) {
    (Some(ae), Some(be)) => {
      if ae.rows() != be.length() || (ae.rows() > 0 && ae.cols() != n) {
        raise @numeric.InvalidDimension("quadprog: A_eq / b_eq mismatch")
      }
      for i = 0; i < ae.rows(); i = i + 1 {
        eq_rows.push(ae.get_row(i))
        eq_vals.push(be[i])
      }
    }
    (None, None) => ()
    _ => raise @numeric.InvalidInput("quadprog: provide both a_eq and b_eq")
  }
  let ineq_rows : Array[Array[Double]] = []
  let ineq_vals : Array[Double] = []
  match (a_ineq, b_ineq) {
    (Some(ai), Some(bi)) => {
      if ai.rows() != bi.length() || (ai.rows() > 0 && ai.cols() != n) {
        raise @numeric.InvalidDimension("quadprog: A_ineq / b_ineq mismatch")
      }
      for i = 0; i < ai.rows(); i = i + 1 {
        ineq_rows.push(ai.get_row(i))
        ineq_vals.push(bi[i])
      }
    }
    (None, None) => ()
    _ => raise @numeric.InvalidInput("quadprog: provide both a_ineq and b_ineq")
  }
  let m_eq = eq_rows.length()
  let m_ineq = ineq_rows.length()
  // Obtain feasible starting point if not provided
  let x = match x0 {
    Some(v) => v.copy()
    None =>
      if m_eq == 0 && m_ineq == 0 {
        Array::make(n, 0.0)
      } else {
        // Solve equality-constrained unconstrained optimum as starting point, or Phase-1 LP if infeasible
        let (x_init, _) = solve_eq_qp(h, c, eq_rows, eq_vals)
        let mut feas = true
        for i = 0; i < m_ineq; i = i + 1 {
          if vec_dot(ineq_rows[i], x_init) > ineq_vals[i] + 1.0e-9 {
            feas = false
            break
          }
        }
        if feas {
          x_init
        } else {
          // Find a feasible point via LP with split variables x = x+ - x-
          let lp_c = Array::make(2 * n, 0.0)
          let lp_aub = @matrix.Matrix::zeros(m_ineq, 2 * n)
          for i = 0; i < m_ineq; i = i + 1 {
            for j = 0; j < n; j = j + 1 {
              lp_aub.unsafe_set(i, j, ineq_rows[i][j])
              lp_aub.unsafe_set(i, n + j, -ineq_rows[i][j])
            }
          }
          let lp_aeq = @matrix.Matrix::zeros(m_eq, 2 * n)
          for i = 0; i < m_eq; i = i + 1 {
            for j = 0; j < n; j = j + 1 {
              lp_aeq.unsafe_set(i, j, eq_rows[i][j])
              lp_aeq.unsafe_set(i, n + j, -eq_rows[i][j])
            }
          }
          let lp_res = linprog(
            lp_c,
            lp_aub,
            ineq_vals,
            a_eq=lp_aeq,
            b_eq=eq_vals,
          )
          if !lp_res.converged {
            return {
              x: Array::make(n, 0.0),
              fun: 0.0,
              grad: c.copy(),
              grad_norm: vec_inf_norm(c),
              n_iter: 0,
              n_fev: 0,
              converged: false,
              status: TerminationReason::Infeasible,
            }
          }
          Array::makei(n, fn(j) { lp_res.x[j] - lp_res.x[n + j] })
        }
      }
  }
  // Initialize working set with active inequalities at x
  let working : Array[Int] = []
  for i = 0; i < m_ineq; i = i + 1 {
    if (vec_dot(ineq_rows[i], x) - ineq_vals[i]).abs() <= 1.0e-9 {
      working.push(i)
    }
  }
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  while iter < max_iter {
    iter += 1
    // Gradient at x: g = H*x + c
    let hx = h.mat_vec(x)
    let g = Array::makei(n, fn(i) { hx[i] + c[i] })
    // Build active constraint matrix for subproblem: A_w * p = 0
    let w_rows : Array[Array[Double]] = []
    let w_rhs : Array[Double] = []
    for i = 0; i < m_eq; i = i + 1 {
      w_rows.push(eq_rows[i])
      w_rhs.push(eq_vals[i] - vec_dot(eq_rows[i], x))
    }
    for idx in working {
      w_rows.push(ineq_rows[idx])
      w_rhs.push(ineq_vals[idx] - vec_dot(ineq_rows[idx], x))
    }
    let (p, lam) = solve_eq_qp(h, g, w_rows, w_rhs)
    if vec_norm(p) <= 1.0e-11 {
      // Check Lagrange multipliers of inequality constraints (must be >= 0 for A_ineq*x <= b_ineq)
      let mut min_lam = 0.0
      let mut drop_pos = -1
      for k = 0; k < working.length(); k = k + 1 {
        let lk = lam[m_eq + k]
        if lk < min_lam - 1.0e-10 {
          min_lam = lk
          drop_pos = k
        }
      }
      if drop_pos < 0 {
        converged = true
        status = TerminationReason::Optimal
        break
      } else {
        ignore(working.remove(drop_pos))
      }
    } else {
      // Line search to nearest blocking inequality constraint
      let mut alpha = 1.0
      let mut block_idx = -1
      for i = 0; i < m_ineq; i = i + 1 {
        let mut in_w = false
        for w in working {
          if w == i {
            in_w = true
            break
          }
        }
        if in_w {
          continue
        }
        let ap = vec_dot(ineq_rows[i], p)
        if ap > 1.0e-12 {
          let dist = (ineq_vals[i] - vec_dot(ineq_rows[i], x)) / ap
          if dist < alpha {
            alpha = @cmp.maximum(0.0, dist)
            block_idx = i
          }
        }
      }
      for j = 0; j < n; j = j + 1 {
        x[j] += alpha * p[j]
      }
      if block_idx >= 0 {
        working.push(block_idx)
      }
    }
  }
  let hx = h.mat_vec(x)
  let fun = 0.5 * vec_dot(x, hx) + vec_dot(c, x)
  let grad = Array::makei(n, fn(i) { hx[i] + c[i] })
  {
    x,
    fun,
    grad,
    grad_norm: vec_inf_norm(grad),
    n_iter: iter,
    n_fev: iter,
    converged,
    status,
  }
}

///|
/// Sequential Quadratic Programming (SQP) for nonlinear constrained optimization:
/// minimizes `f(x)` subject to `eq_cons(x) = 0` and `ineq_cons(x) <= 0`.
pub fn sqp(
  f : (Array[Double]) -> Double,
  x0 : Array[Double],
  eq_cons? : (Array[Double]) -> Array[Double],
  ineq_cons? : (Array[Double]) -> Array[Double],
  grad? : (Array[Double]) -> Array[Double],
  tol? : Double = 1.0e-7,
  max_iter? : Int = 100,
) -> OptimizeResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("sqp: empty initial guess")
  }
  let grad_fn = match grad {
    Some(gf) => gf
    None => fn(v) { @numeric.numerical_gradient(f, v) }
  }
  let eq_fn = match eq_cons {
    Some(ef) => ef
    None => fn(_) { [] }
  }
  let ineq_fn = match ineq_cons {
    Some(inf) => inf
    None => fn(_) { [] }
  }
  let mut x = x0.copy()
  let mut fx = f(x)
  let mut g = grad_fn(x)
  let mut n_fev = 1
  // BFGS Hessian approximation B of Lagrangian (positive definite, initialized to I)
  let b_mat = @matrix.Matrix::identity(n)
  let mut mu = 10.0
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations

  let merit = fn(v : Array[Double]) -> (Double, Double) {
    let fv = f(v)
    let hv = eq_fn(v)
    let gv = ineq_fn(v)
    let mut viol = 0.0
    for h_i in hv {
      viol += h_i.abs()
    }
    for g_i in gv {
      if g_i > 0.0 {
        viol += g_i
      }
    }
    (fv + mu * viol, viol)
  }

  while iter < max_iter {
    let hv = eq_fn(x)
    let gv = ineq_fn(x)
    let m_eq = hv.length()
    let m_ineq = gv.length()
    let mut viol = 0.0
    for h_i in hv {
      viol += h_i.abs()
    }
    for g_i in gv {
      if g_i > 0.0 {
        viol += g_i
      }
    }
    iter += 1
    // Linearize constraints at x: J_eq * p = -h(x), J_ineq * p <= -g(x)
    let a_eq_qp = if m_eq > 0 {
      Some(@matrix.Matrix::from_rows(@numeric.numerical_jacobian(eq_fn, x)))
    } else {
      None
    }
    let b_eq_qp = if m_eq > 0 {
      Some(Array::makei(m_eq, fn(i) { -hv[i] }))
    } else {
      None
    }
    let a_ineq_qp = if m_ineq > 0 {
      Some(@matrix.Matrix::from_rows(@numeric.numerical_jacobian(ineq_fn, x)))
    } else {
      None
    }
    let b_ineq_qp = if m_ineq > 0 {
      Some(Array::makei(m_ineq, fn(i) { -gv[i] }))
    } else {
      None
    }
    let qp_res = match (a_eq_qp, b_eq_qp, a_ineq_qp, b_ineq_qp) {
      (Some(ae), Some(be), Some(ai), Some(bi)) =>
        quadprog(b_mat, g, a_eq=ae, b_eq=be, a_ineq=ai, b_ineq=bi)
      (Some(ae), Some(be), None, None) =>
        quadprog(b_mat, g, a_eq=ae, b_eq=be)
      (None, None, Some(ai), Some(bi)) =>
        quadprog(b_mat, g, a_ineq=ai, b_ineq=bi)
      _ => quadprog(b_mat, g)
    }
    let p = qp_res.x
    let p_norm = vec_norm(p)
    if p_norm <= tol && viol <= tol {
      converged = true
      status = TerminationReason::Optimal
      break
    }
    // Estimate equality multipliers for Lagrangian BFGS update & penalty adaptation
    let bp = b_mat.mat_vec(p)
    let gp = vec_dot(g, p)
    let pbp = vec_dot(p, bp)
    let lam_eq = match a_eq_qp {
      Some(ae) => {
        let rhs_l = Array::makei(n, fn(i) { -(g[i] + bp[i]) })
        @linalg.lstsq(ae.transpose(), rhs_l).x
      }
      None => []
    }
    let mut max_lam = 0.0
    for lv in lam_eq {
      if lv.abs() > max_lam {
        max_lam = lv.abs()
      }
    }
    if max_lam + 1.0 > mu {
      mu = @cmp.minimum(max_lam + 1.0, 1.0e4)
    }
    if viol > 1.0e-10 && gp + 0.5 * pbp > 0.0 {
      let req_mu = (gp + 0.5 * pbp) / (0.5 * viol) + 1.0
      if req_mu > mu {
        mu = @cmp.minimum(req_mu, 1.0e4)
      }
    }
    // Backtracking line search on L1 merit function
    let phi0 = fx + mu * viol
    let d_phi = gp - mu * viol
    let mut alpha = 1.0
    let x_next = x.copy()
    let mut accepted = false
    for _ls = 0; _ls < 30; _ls = _ls + 1 {
      for i = 0; i < n; i = i + 1 {
        x_next[i] = x[i] + alpha * p[i]
      }
      let (phi_cand, _) = merit(x_next)
      n_fev += 1
      if @numeric.is_finite(phi_cand) &&
        phi_cand <= phi0 + 1.0e-4 * alpha * @cmp.minimum(d_phi, -1.0e-12) {
        accepted = true
        break
      }
      alpha *= 0.5
    }
    if !accepted {
      alpha = 1.0
      for i = 0; i < n; i = i + 1 {
        x_next[i] = x[i] + alpha * p[i]
      }
    }
    let fx_next = f(x_next)
    n_fev += 1
    let g_next = grad_fn(x_next)
    let s = Array::makei(n, fn(i) { x_next[i] - x[i] })
    // Lagrangian gradient difference y = grad_L(x_next, lam) - grad_L(x, lam)
    let y = Array::makei(n, fn(i) { g_next[i] - g[i] })
    match a_eq_qp {
      Some(ae_old) => {
        let ae_new = @matrix.Matrix::from_rows(
          @numeric.numerical_jacobian(eq_fn, x_next),
        )
        let jt_new = ae_new.transpose().mat_vec(lam_eq)
        let jt_old = ae_old.transpose().mat_vec(lam_eq)
        for i = 0; i < n; i = i + 1 {
          y[i] += jt_new[i] - jt_old[i]
        }
      }
      None => ()
    }
    // Powell's damped BFGS update to preserve positive definiteness of B
    let bs = b_mat.mat_vec(s)
    let sbs = vec_dot(s, bs)
    let sy = vec_dot(s, y)
    if sbs > 1.0e-14 {
      let theta = if sy >= 0.2 * sbs {
        1.0
      } else {
        0.8 * sbs / (sbs - sy)
      }
      let r_vec = Array::makei(n, fn(i) { theta * y[i] + (1.0 - theta) * bs[i] })
      let sr = vec_dot(s, r_vec)
      if sr > 1.0e-14 {
        for i = 0; i < n; i = i + 1 {
          for j = 0; j < n; j = j + 1 {
            let bij = b_mat.unsafe_get(i, j) -
              bs[i] * bs[j] / sbs +
              r_vec[i] * r_vec[j] / sr
            b_mat.unsafe_set(i, j, bij)
          }
        }
      }
    }
    x = x_next
    fx = fx_next
    g = g_next
  }
  {
    x,
    fun: fx,
    grad: g,
    grad_norm: vec_inf_norm(g),
    n_iter: iter,
    n_fev,
    converged,
    status,
  }
}
