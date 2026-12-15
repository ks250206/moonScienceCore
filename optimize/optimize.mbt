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
  let simplex : Array[Array[Double]] = Array(capacity=n + 1)
  simplex.push(x0.copy())
  for i = 0; i < n; i = i + 1 {
    let v = x0.copy()
    let step = if v[i].abs() > 1.0e-12 { 0.05 * v[i] } else { 0.00025 }
    v[i] += step
    simplex.push(v)
  }
  let fvals = FixedArray::makei(n + 1, fn(i) { f(simplex[i]) })
  let mut n_fev = n + 1
  // Initial full sort of simplex ascending by fval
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
  // Maintain incremental sum of the best n vertices in O(n) per iteration
  let best_sum = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let si = simplex[i]
    for k = 0; k < n; k = k + 1 {
      best_sum[k] += si[k]
    }
  }
  let centroid = FixedArray::make(n, 0.0)
  let mut xr = Array::make(n, 0.0)
  let mut xe = Array::make(n, 0.0)
  let mut xc = Array::make(n, 0.0)
  let inv_n = 1.0 / n.to_double()
  let alpha = 1.0
  let gamma = 2.0
  let rho = 0.5
  let sigma = 0.5
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  // Helper: replace simplex[n] with new vertex (already evaluated at fv), re-insert in O(n), and update best_sum in O(n)
  let replace_worst = fn(v_new : Array[Double], fv : Double) -> Array[Double] {
    let old_worst = simplex[n]
    if fv >= fvals[n - 1] {
      // Still worst: best_sum unchanged
      simplex[n] = v_new
      fvals[n] = fv
      return old_worst
    }
    // Former simplex[n - 1] drops out of best-n set, v_new enters best-n set
    let dropped = simplex[n - 1]
    for k = 0; k < n; k = k + 1 {
      best_sum[k] = best_sum[k] - dropped[k] + v_new[k]
    }
    // Single O(n) insertion pass from index n downward
    let mut j = n - 1
    while j >= 0 && fvals[j] > fv {
      fvals[j + 1] = fvals[j]
      simplex[j + 1] = simplex[j]
      j -= 1
    }
    fvals[j + 1] = fv
    simplex[j + 1] = v_new
    old_worst
  }
  while iter < max_iter {
    iter += 1
    // Check convergence (simplex size & function spread)
    let f_spread = (fvals[n] - fvals[0]).abs()
    if f_spread <= tol {
      let mut max_dx = 0.0
      let s0 = simplex[0]
      for i = 1; i <= n; i = i + 1 {
        let si = simplex[i]
        for k = 0; k < n; k = k + 1 {
          let d = (si[k] - s0[k]).abs()
          if d > max_dx {
            max_dx = d
          }
        }
      }
      if max_dx <= tol {
        converged = true
        status = TerminationReason::FunctionTolerance
        break
      }
    }
    // Centroid from incremental best_sum in O(n)
    for k = 0; k < n; k = k + 1 {
      centroid[k] = best_sum[k] * inv_n
    }
    let worst = simplex[n]
    // Reflection
    for k = 0; k < n; k = k + 1 {
      let ck = centroid[k]
      xr[k] = ck + alpha * (ck - worst[k])
    }
    let fr = f(xr)
    n_fev += 1
    if fr < fvals[0] {
      // Expansion
      for k = 0; k < n; k = k + 1 {
        let ck = centroid[k]
        xe[k] = ck + gamma * (xr[k] - ck)
      }
      let fe = f(xe)
      n_fev += 1
      if fe < fr {
        xe = replace_worst(xe, fe)
      } else {
        xr = replace_worst(xr, fr)
      }
    } else if fr < fvals[n - 1] {
      xr = replace_worst(xr, fr)
    } else {
      // Contraction
      if fr < fvals[n] {
        for k = 0; k < n; k = k + 1 {
          let ck = centroid[k]
          xc[k] = ck + rho * (xr[k] - ck)
        }
      } else {
        for k = 0; k < n; k = k + 1 {
          let ck = centroid[k]
          xc[k] = ck + rho * (worst[k] - ck)
        }
      }
      let fc = f(xc)
      n_fev += 1
      if fc < @cmp.minimum(fr, fvals[n]) {
        xc = replace_worst(xc, fc)
      } else {
        // Shrink
        let s0 = simplex[0]
        for i = 1; i <= n; i = i + 1 {
          let si = simplex[i]
          for k = 0; k < n; k = k + 1 {
            si[k] = s0[k] + sigma * (si[k] - s0[k])
          }
          fvals[i] = f(si)
          n_fev += 1
        }
        // Full re-sort and recompute best_sum after shrink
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
        for k = 0; k < n; k = k + 1 {
          best_sum[k] = 0.0
        }
        for i = 0; i < n; i = i + 1 {
          let si = simplex[i]
          for k = 0; k < n; k = k + 1 {
            best_sum[k] += si[k]
          }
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
  // Inverse Hessian approximation H initialized to I (flat raw array)
  let h = @matrix.Matrix::identity(n)
  let h_raw = h.raw_data()
  let p = FixedArray::make(n, 0.0)
  let s = FixedArray::make(n, 0.0)
  let y = FixedArray::make(n, 0.0)
  let hy = FixedArray::make(n, 0.0)
  let mut x_next = Array::make(n, 0.0)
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
    let mut dg = 0.0
    for i = 0; i < n; i = i + 1 {
      let row = i * n
      let mut acc = 0.0
      for j = 0; j < n; j = j + 1 {
        acc += h_raw.unsafe_get(row + j) * g[j]
      }
      let pi = -acc
      p[i] = pi
      dg += g[i] * pi
    }
    if dg >= 0.0 {
      // Reset H to identity if not a descent direction
      dg = 0.0
      for i = 0; i < n; i = i + 1 {
        let row = i * n
        for j = 0; j < n; j = j + 1 {
          h_raw.unsafe_set(row + j, if i == j { 1.0 } else { 0.0 })
        }
        let gi = g[i]
        p[i] = -gi
        dg -= gi * gi
      }
    }
    // Backtracking Armijo line search
    let mut alpha = 1.0
    let c1 = 1.0e-4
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
    let mut sy = 0.0
    let mut ss = 0.0
    let mut yy = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = x_next[i] - x[i]
      let yi = g_next[i] - g[i]
      s[i] = si
      y[i] = yi
      sy += si * yi
      ss += si * si
      yy += yi * yi
    }
    if sy > 1.0e-14 * (ss * yy).sqrt() {
      let rho = 1.0 / sy
      let mut yhy = 0.0
      for i = 0; i < n; i = i + 1 {
        let row = i * n
        let mut acc = 0.0
        for j = 0; j < n; j = j + 1 {
          acc += h_raw.unsafe_get(row + j) * y[j]
        }
        hy[i] = acc
        yhy += y[i] * acc
      }
      // Symmetric BFGS inverse Hessian update
      let c_ss = (sy + yhy) * rho * rho
      for i = 0; i < n; i = i + 1 {
        let row = i * n
        let si = s[i]
        let hyi = hy[i]
        for j = i; j < n; j = j + 1 {
          let hij = h_raw.unsafe_get(row + j) +
            c_ss * si * s[j] -
            rho * (hyi * s[j] + si * hy[j])
          h_raw.unsafe_set(row + j, hij)
          h_raw.unsafe_set(j * n + i, hij)
        }
      }
    }
    // Swap x and x_next to reuse buffers with zero allocations
    let tmp = x
    x = x_next
    x_next = tmp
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
  // Pre-extract box bounds into flat FixedArrays
  let has_lo = FixedArray::make(n, false)
  let lo_val = FixedArray::make(n, 0.0)
  let has_hi = FixedArray::make(n, false)
  let hi_val = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    match bounds.lower[i] {
      Some(lo) => {
        has_lo[i] = true
        lo_val[i] = lo
      }
      None => ()
    }
    match bounds.upper[i] {
      Some(hi) => {
        has_hi[i] = true
        hi_val[i] = hi
      }
      None => ()
    }
  }
  let mut x = project_bounds(x0, bounds)
  let mut fx = f(x)
  let mut g = grad_fn(x)
  let mut n_fev = 1
  // Ring buffer of m history slots stored in flat FixedArrays
  let m_cap = @cmp.maximum(1, m)
  let s_ring = FixedArray::make(m_cap * n, 0.0)
  let y_ring = FixedArray::make(m_cap * n, 0.0)
  let rho_ring = FixedArray::make(m_cap, 0.0)
  let mut head = 0 // index of oldest entry when count == m_cap
  let mut count = 0
  // Reusable scratch buffers
  let active = FixedArray::make(n, false)
  let q = FixedArray::make(n, 0.0)
  let r = FixedArray::make(n, 0.0)
  let p = FixedArray::make(n, 0.0)
  let alphas = FixedArray::make(m_cap, 0.0)
  let mut x_next = Array::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  while iter < max_iter {
    // Compute projected gradient infinity norm & active set in a single pass
    let mut pgnorm = 0.0
    for i = 0; i < n; i = i + 1 {
      let xi = x[i]
      let gi = g[i]
      let blo = has_lo[i] && xi <= lo_val[i] && gi > 0.0
      let bhi = has_hi[i] && xi >= hi_val[i] && gi < 0.0
      if !(blo || bhi) {
        let ag = gi.abs()
        if ag > pgnorm {
          pgnorm = ag
        }
      }
      let at_lo = has_lo[i] && xi <= lo_val[i] + 1.0e-14 && gi > 0.0
      let at_hi = has_hi[i] && xi >= hi_val[i] - 1.0e-14 && gi < 0.0
      active[i] = at_lo || at_hi
      q[i] = if at_lo || at_hi { 0.0 } else { gi }
    }
    if pgnorm <= gtol {
      converged = true
      status = TerminationReason::GradientTolerance
      break
    }
    iter += 1
    // Two-loop L-BFGS recursion on free subspace using ring buffer
    for idx = count - 1; idx >= 0; idx = idx - 1 {
      let slot = (head + idx) % m_cap
      let off = slot * n
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        sq += s_ring.unsafe_get(off + i) * q[i]
      }
      let a = rho_ring[slot] * sq
      alphas[idx] = a
      for i = 0; i < n; i = i + 1 {
        if !active[i] {
          q[i] -= a * y_ring.unsafe_get(off + i)
        }
      }
    }
    let gamma_scale = if count > 0 {
      let last_slot = (head + count - 1) % m_cap
      let off = last_slot * n
      let mut yy = 0.0
      let mut sy = 0.0
      for i = 0; i < n; i = i + 1 {
        let yi = y_ring.unsafe_get(off + i)
        yy += yi * yi
        sy += s_ring.unsafe_get(off + i) * yi
      }
      if yy > 1.0e-30 { sy / yy } else { 1.0 }
    } else {
      1.0
    }
    for i = 0; i < n; i = i + 1 {
      r[i] = if active[i] { 0.0 } else { gamma_scale * q[i] }
    }
    for idx = 0; idx < count; idx = idx + 1 {
      let slot = (head + idx) % m_cap
      let off = slot * n
      let mut yr = 0.0
      for i = 0; i < n; i = i + 1 {
        yr += y_ring.unsafe_get(off + i) * r[i]
      }
      let diff = alphas[idx] - rho_ring[slot] * yr
      for i = 0; i < n; i = i + 1 {
        if !active[i] {
          r[i] += s_ring.unsafe_get(off + i) * diff
        }
      }
    }
    let mut gp = 0.0
    for i = 0; i < n; i = i + 1 {
      let pi = if active[i] { 0.0 } else { -r[i] }
      p[i] = pi
      gp += g[i] * pi
    }
    if gp >= 0.0 {
      for i = 0; i < n; i = i + 1 {
        p[i] = if active[i] { 0.0 } else { -g[i] }
      }
    }
    // Projected backtracking line search
    let mut step = 1.0
    let mut fx_next = fx
    let mut accepted = false
    for _ls = 0; _ls < 40; _ls = _ls + 1 {
      let mut gd = 0.0
      for i = 0; i < n; i = i + 1 {
        let mut v = x[i] + step * p[i]
        if has_lo[i] && v < lo_val[i] {
          v = lo_val[i]
        }
        if has_hi[i] && v > hi_val[i] {
          v = hi_val[i]
        }
        x_next[i] = v
        gd += g[i] * (v - x[i])
      }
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
    let mut sy = 0.0
    let mut ss = 0.0
    let mut yy = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = x_next[i] - x[i]
      let yi = g_next[i] - g[i]
      sy += si * yi
      ss += si * si
      yy += yi * yi
    }
    if sy > 1.0e-14 * (ss * yy).sqrt() {
      let write_slot = if count < m_cap {
        let sl = (head + count) % m_cap
        count += 1
        sl
      } else {
        let sl = head
        head = (head + 1) % m_cap
        sl
      }
      let off = write_slot * n
      for i = 0; i < n; i = i + 1 {
        s_ring.unsafe_set(off + i, x_next[i] - x[i])
        y_ring.unsafe_set(off + i, g_next[i] - g[i])
      }
      rho_ring[write_slot] = 1.0 / sy
    }
    let tmp = x
    x = x_next
    x_next = tmp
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
/// Writes effective positive per-coordinate scales into `out` (zero allocation).
fn effective_scales_into(
  x : Array[Double],
  x_scale : Array[Double]?,
  out : Array[Double],
) -> Unit {
  let n = x.length()
  match x_scale {
    Some(s) => {
      let slen = s.length()
      for col = 0; col < n; col = col + 1 {
        let v = if col < slen {
          let sc = s.unsafe_get(col)
          if @numeric.is_finite(sc) && sc.abs() > 0.0 {
            sc.abs()
          } else {
            let ax = x.unsafe_get(col).abs()
            if ax > 0.0 { ax } else { 1.0 }
          }
        } else {
          let ax = x.unsafe_get(col).abs()
          if ax > 0.0 { ax } else { 1.0 }
        }
        out.unsafe_set(col, v)
      }
    }
    None =>
      for col = 0; col < n; col = col + 1 {
        let ax = x.unsafe_get(col).abs()
        out.unsafe_set(col, if ax > 0.0 { ax } else { 1.0 })
      }
  }
}

///|
/// Computes effective positive per-coordinate scales for FD stepping and scaled step norms.
fn effective_scales(
  x : Array[Double],
  x_scale : Array[Double]?,
) -> Array[Double] {
  let out = Array::make(x.length(), 1.0)
  effective_scales_into(x, x_scale, out)
  out
}

///|
/// Writes projected gradient into `pg` using pre-extracted flat bounds (zero allocation).
fn projected_gradient_flat_into(
  x : Array[Double],
  g : Array[Double],
  has_bounds : Bool,
  lo_has : FixedArray[Bool],
  lo_val : FixedArray[Double],
  hi_has : FixedArray[Bool],
  hi_val : FixedArray[Double],
  pg : Array[Double],
) -> Unit {
  let n = x.length()
  if !has_bounds {
    for i = 0; i < n; i = i + 1 {
      pg.unsafe_set(i, g.unsafe_get(i))
    }
    return
  }
  for i = 0; i < n; i = i + 1 {
    let xi = x.unsafe_get(i)
    let gi = g.unsafe_get(i)
    let blocked_lo = lo_has.unsafe_get(i) && xi <= lo_val.unsafe_get(i) && gi > 0.0
    let blocked_hi = hi_has.unsafe_get(i) && xi >= hi_val.unsafe_get(i) && gi < 0.0
    pg.unsafe_set(i, if blocked_lo || blocked_hi { 0.0 } else { gi })
  }
}

///|
/// Extracts flat bound arrays `(has_bounds, lo_has, lo_val, hi_has, hi_val)` once outside solver loops.
fn extract_flat_bounds(
  bnd : Bounds,
  n : Int,
) -> (Bool, FixedArray[Bool], FixedArray[Double], FixedArray[Bool], FixedArray[Double]) {
  let lo_has = FixedArray::make(n, false)
  let lo_val = FixedArray::make(n, 0.0)
  let hi_has = FixedArray::make(n, false)
  let hi_val = FixedArray::make(n, 0.0)
  let mut has_bounds = false
  for i = 0; i < n; i = i + 1 {
    match bnd.lower[i] {
      Some(lo) => {
        lo_has.unsafe_set(i, true)
        lo_val.unsafe_set(i, lo)
        has_bounds = true
      }
      None => ()
    }
    match bnd.upper[i] {
      Some(hi) => {
        hi_has.unsafe_set(i, true)
        hi_val.unsafe_set(i, hi)
        has_bounds = true
      }
      None => ()
    }
  }
  (has_bounds, lo_has, lo_val, hi_has, hi_val)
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
/// MINPACK scale-invariant cosine optimality criterion in O(m + n) time by reading
/// `||sqrt(W) J_{:,k}||_2^2 = A[k, k]` directly from the already-assembled normal matrix `a_raw`.
fn compute_cosine_grad_norm(
  a_raw : FixedArray[Double],
  weights : Array[Double],
  r : Array[Double],
  pg : Array[Double],
  is_linear : Bool,
) -> Double {
  let m = r.length()
  let n = pg.length()
  let mut r_sq = 0.0
  if is_linear {
    for i = 0; i < m; i = i + 1 {
      let ri = r.unsafe_get(i)
      r_sq += ri * ri
    }
  } else {
    for i = 0; i < m; i = i + 1 {
      let ri = r.unsafe_get(i)
      r_sq += weights.unsafe_get(i) * ri * ri
    }
  }
  let r_norm = r_sq.sqrt()
  if r_norm <= 0.0 {
    return 0.0
  }
  let mut max_cos = 0.0
  for col = 0; col < n; col = col + 1 {
    let pgk = pg.unsafe_get(col).abs()
    if pgk == 0.0 {
      continue
    }
    let col_sq = a_raw.unsafe_get(col * n + col)
    if col_sq > 0.0 {
      let c = pgk / (col_sq.sqrt() * r_norm)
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
          let rp = residual_fn(xp.copy())
          if rp.length() != m {
            raise @numeric.InvalidDimension(
              "residual_fn returned length \{rp.length()}, expected \{m}",
            )
          }
          xp.unsafe_set(col, xj - h_mag)
          let rm = residual_fn(xp.copy())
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
          let rp = residual_fn(xp.copy())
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
          let rm = residual_fn(xp.copy())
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
/// Computes robust least-squares cost `0.5 * sum rho(r_i^2)` and writes IRLS weights into `w`
/// (with fast path for `LossFunction::Linear` where `w_i == 1.0` identically).
fn compute_cost_and_weights_into(
  r : Array[Double],
  loss : LossFunction,
  w : Array[Double],
) -> Double {
  let m = r.length()
  let mut cost = 0.0
  match loss {
    Linear => {
      for i = 0; i < m; i = i + 1 {
        let ri = r.unsafe_get(i)
        cost += ri * ri
      }
      0.5 * cost
    }
    _ => {
      for i = 0; i < m; i = i + 1 {
        let ri = r.unsafe_get(i)
        let (rho, d_rho) = eval_loss(loss, ri * ri)
        cost += 0.5 * rho
        w.unsafe_set(i, d_rho)
      }
      cost
    }
  }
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
  let (has_bounds, lo_has, lo_val, hi_has, hi_val) = extract_flat_bounds(bnd, n)
  let is_linear = match loss {
    Linear => true
    _ => false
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
  let mut weights = Array::make(m, 1.0)
  let mut w_cand = if is_linear { weights } else { Array::make(m, 1.0) }
  let init_cost = compute_cost_and_weights_into(r, loss, weights)
  let mut cost = init_cost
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

  // Reusable workspace buffers hoisted outside the LM while loop
  let a_raw = FixedArray::make(n * n, 0.0)
  let l_work = FixedArray::make(n * n, 0.0)
  let y_work = FixedArray::make(n, 0.0)
  let g = Array::make(n, 0.0)
  let pg = Array::make(n, 0.0)
  let scales = Array::make(n, 1.0)
  let raw_step = Array::make(n, 0.0)
  let mut cand = Array::make(n, 0.0)
  let actual_step = Array::make(n, 0.0)
  let diag_scale = FixedArray::make(n, 1.0)
  let solve_spd_in_place = fn(lam : Double) -> Bool {
    // Factor (A + lam * diag_scale) = L * L^T into l_work (zero allocations)
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let di = a_raw.unsafe_get(ri + i) + lam * diag_scale.unsafe_get(i)
      if di <= 0.0 || !@numeric.is_finite(di) {
        return false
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
            return false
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
    // Backward solve L^T * raw_step = y
    for i = n - 1; i >= 0; i = i - 1 {
      let mut s = y_work.unsafe_get(i)
      for j = i + 1; j < n; j = j + 1 {
        s -= l_work.unsafe_get(j * n + i) * raw_step.unsafe_get(j)
      }
      raw_step.unsafe_set(i, s / l_work.unsafe_get(i * n + i))
    }
    true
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
    if is_linear {
      for i = 0; i < m; i = i + 1 {
        let ri = r.unsafe_get(i)
        let row_off = i * n
        for col = 0; col < n; col = col + 1 {
          let jic = j_raw.unsafe_get(row_off + col)
          g.unsafe_set(col, g.unsafe_get(col) + jic * ri)
          let a_row = col * n
          for col2 = col; col2 < n; col2 = col2 + 1 {
            a_raw.unsafe_set(
              a_row + col2,
              a_raw.unsafe_get(a_row + col2) + jic * j_raw.unsafe_get(row_off + col2),
            )
          }
        }
      }
    } else {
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
    }
    // Mirror upper triangle to lower triangle
    for col = 0; col < n; col = col + 1 {
      for col2 = col + 1; col2 < n; col2 = col2 + 1 {
        a_raw.unsafe_set(col2 * n + col, a_raw.unsafe_get(col * n + col2))
      }
    }
    projected_gradient_flat_into(x, g, has_bounds, lo_has, lo_val, hi_has, hi_val, pg)
    grad_norm = vec_inf_norm(pg)
    cos_grad = compute_cosine_grad_norm(a_raw, weights, r, pg, is_linear)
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
    if has_bounds {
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
    }
    effective_scales_into(x, x_scale, scales)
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
      if !solve_spd_in_place(lambda) {
        lambda *= 10.0
        continue
      }
      if has_bounds {
        for k = 0; k < n; k = k + 1 {
          let xk = x.unsafe_get(k)
          let mut v = xk + raw_step.unsafe_get(k)
          if lo_has.unsafe_get(k) && v < lo_val.unsafe_get(k) {
            v = lo_val.unsafe_get(k)
          }
          if hi_has.unsafe_get(k) && v > hi_val.unsafe_get(k) {
            v = hi_val.unsafe_get(k)
          }
          cand.unsafe_set(k, v)
          actual_step.unsafe_set(k, v - xk)
        }
      } else {
        for k = 0; k < n; k = k + 1 {
          let xk = x.unsafe_get(k)
          let sk = raw_step.unsafe_get(k)
          cand.unsafe_set(k, xk + sk)
          actual_step.unsafe_set(k, sk)
        }
      }
      let step_norm = scaled_vec_norm(actual_step, scales)
      if step_norm <= xtol * (xtol + x_scaled_norm) {
        if inner == 0 {
          converged = true
          status = TerminationReason::StepTolerance
          step_accepted = true
        }
        break
      }
      let r_cand = residual_fn(cand.copy())
      if r_cand.length() != m {
        raise @numeric.InvalidDimension(
          "levenberg_marquardt: residual_fn returned length \{r_cand.length()}, expected \{m}",
        )
      }
      n_fev += 1
      let cost_cand = compute_cost_and_weights_into(r_cand, loss, w_cand)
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
        let tmp_x = x
        x = cand
        cand = tmp_x
        r = r_cand
        cost = cost_cand
        if !is_linear {
          let tmp_w = weights
          weights = w_cand
          w_cand = tmp_w
        }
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
  let (has_bounds, lo_has, lo_val, hi_has, hi_val) = extract_flat_bounds(bnd, n)
  let is_linear = match loss {
    Linear => true
    _ => false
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
  let mut weights = Array::make(m, 1.0)
  let mut w_cand = if is_linear { weights } else { Array::make(m, 1.0) }
  let init_cost = compute_cost_and_weights_into(r, loss, weights)
  let mut cost = init_cost
  let mut j_mat = eval_jacobian_bounded(residual_fn, jac, x, r, bnd, x_scale)
  let mut n_fev = 1
  let mut n_jev = 1
  let scales = Array::make(n, 1.0)
  effective_scales_into(x, x_scale, scales)
  let mut delta = @cmp.maximum(1.0, scaled_vec_norm(x, scales))
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  let mut grad_norm = 0.0
  let mut cos_grad = 0.0

  // Reusable flat workspace buffers hoisted outside the TRF while loop
  let a_raw = FixedArray::make(n * n, 0.0)
  let l_work = FixedArray::make(n * n, 0.0)
  let y_work = FixedArray::make(n, 0.0)
  let g = Array::make(n, 0.0)
  let pg = Array::make(n, 0.0)
  let g_s = FixedArray::make(n, 0.0)
  let a_s_g = FixedArray::make(n, 0.0)
  let p_u_s = FixedArray::make(n, 0.0)
  let p_gn_s = FixedArray::make(n, 0.0)
  let p_s = FixedArray::make(n, 0.0)
  let mut cand = Array::make(n, 0.0)
  let p_act = Array::make(n, 0.0)
  let free_idx = FixedArray::make(n, 0)

  while iter < max_iter {
    // Row-streamed accumulation of A = J^T W J and g = J^T W r
    for idx = 0; idx < n * n; idx = idx + 1 {
      a_raw.unsafe_set(idx, 0.0)
    }
    for col = 0; col < n; col = col + 1 {
      g.unsafe_set(col, 0.0)
    }
    let j_raw = j_mat.raw_data()
    if is_linear {
      for i = 0; i < m; i = i + 1 {
        let ri = r.unsafe_get(i)
        let row_off = i * n
        for col = 0; col < n; col = col + 1 {
          let jic = j_raw.unsafe_get(row_off + col)
          g.unsafe_set(col, g.unsafe_get(col) + jic * ri)
          let a_row = col * n
          for col2 = col; col2 < n; col2 = col2 + 1 {
            a_raw.unsafe_set(
              a_row + col2,
              a_raw.unsafe_get(a_row + col2) + jic * j_raw.unsafe_get(row_off + col2),
            )
          }
        }
      }
    } else {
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
    }
    for col = 0; col < n; col = col + 1 {
      for col2 = col + 1; col2 < n; col2 = col2 + 1 {
        a_raw.unsafe_set(col2 * n + col, a_raw.unsafe_get(col * n + col2))
      }
    }
    projected_gradient_flat_into(x, g, has_bounds, lo_has, lo_val, hi_has, hi_val, pg)
    grad_norm = vec_inf_norm(pg)
    cos_grad = compute_cosine_grad_norm(a_raw, weights, r, pg, is_linear)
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
    effective_scales_into(x, x_scale, scales)
    let x_scaled_norm = scaled_vec_norm(x, scales)
    // Work in scaled coordinates u = x / scales so trust-region radius is scale-invariant:
    // g_s[k] = scales[k] * pg[k], A_s[i,j] = scales[i] * A[i,j] * scales[j]
    let mut g_sq = 0.0
    for k = 0; k < n; k = k + 1 {
      let gsk = scales.unsafe_get(k) * pg.unsafe_get(k)
      g_s.unsafe_set(k, gsk)
      g_sq += gsk * gsk
    }
    let mut gag = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = scales.unsafe_get(i)
      let row = i * n
      let mut s = 0.0
      for j = 0; j < n; j = j + 1 {
        s += a_raw.unsafe_get(row + j) * (scales.unsafe_get(j) * g_s.unsafe_get(j))
      }
      let asgi = si * s
      a_s_g.unsafe_set(i, asgi)
      gag += g_s.unsafe_get(i) * asgi
    }
    let tau_c = if gag > 0.0 {
      g_sq / gag
    } else {
      delta / @cmp.maximum(1.0e-300, g_sq.sqrt())
    }
    let mut pu_sq = 0.0
    for k = 0; k < n; k = k + 1 {
      let puk = -tau_c * g_s.unsafe_get(k)
      p_u_s.unsafe_set(k, puk)
      pu_sq += puk * puk
    }
    let pu_norm = pu_sq.sqrt()
    // Fast O(n^3 / 6) in-place Cholesky Gauss-Newton solve on D * A_free * D * p_gn_s = -g_s
    let mut n_free = 0
    for col = 0; col < n; col = col + 1 {
      p_gn_s.unsafe_set(col, 0.0)
      if !(pg.unsafe_get(col) == 0.0 && g.unsafe_get(col) != 0.0) {
        free_idx.unsafe_set(n_free, col)
        n_free += 1
      }
    }
    let mut chol_ok = n_free > 0
    if chol_ok {
      let mut max_diag = 0.0
      for ii = 0; ii < n_free; ii = ii + 1 {
        let ci = free_idx.unsafe_get(ii)
        let si = scales.unsafe_get(ci)
        let d = si * si * a_raw.unsafe_get(ci * n + ci)
        if d > max_diag {
          max_diag = d
        }
      }
      if max_diag <= 0.0 || !@numeric.is_finite(max_diag) {
        chol_ok = false
      } else {
        let piv_floor = @cmp.maximum(1.0e-12 * max_diag, 1.0e-300)
        for ii = 0; ii < n_free; ii = ii + 1 {
          let ci = free_idx.unsafe_get(ii)
          let si = scales.unsafe_get(ci)
          let ri = ii * n_free
          for jj = 0; jj <= ii; jj = jj + 1 {
            let cj = free_idx.unsafe_get(jj)
            let rj = jj * n_free
            let mut s = si * scales.unsafe_get(cj) * a_raw.unsafe_get(ci * n + cj)
            for kk = 0; kk < jj; kk = kk + 1 {
              s -= l_work.unsafe_get(ri + kk) * l_work.unsafe_get(rj + kk)
            }
            if ii == jj {
              if s <= piv_floor || !@numeric.is_finite(s) {
                chol_ok = false
                break
              }
              l_work.unsafe_set(ri + ii, s.sqrt())
            } else {
              l_work.unsafe_set(ri + jj, s / l_work.unsafe_get(rj + jj))
            }
          }
          if !chol_ok {
            break
          }
        }
      }
      if chol_ok {
        for ii = 0; ii < n_free; ii = ii + 1 {
          let ci = free_idx.unsafe_get(ii)
          let ri = ii * n_free
          let mut s = -g_s.unsafe_get(ci)
          for jj = 0; jj < ii; jj = jj + 1 {
            s -= l_work.unsafe_get(ri + jj) * y_work.unsafe_get(jj)
          }
          y_work.unsafe_set(ii, s / l_work.unsafe_get(ri + ii))
        }
        for ii = n_free - 1; ii >= 0; ii = ii - 1 {
          let mut s = y_work.unsafe_get(ii)
          for jj = ii + 1; jj < n_free; jj = jj + 1 {
            s -= l_work.unsafe_get(jj * n_free + ii) * y_work.unsafe_get(jj)
          }
          let sol_i = s / l_work.unsafe_get(ii * n_free + ii)
          y_work.unsafe_set(ii, sol_i)
          p_gn_s.unsafe_set(free_idx.unsafe_get(ii), sol_i)
        }
      }
    }
    if !chol_ok && n_free > 0 {
      // Fallback to SVD least squares only if scaled normal equations are singular/ill-conditioned
      let j_w = @matrix.Matrix::zeros(m, n)
      let jw_raw = j_w.raw_data()
      let r_w = Array::make(m, 0.0)
      for i = 0; i < m; i = i + 1 {
        let sw = if is_linear { 1.0 } else { weights.unsafe_get(i).sqrt() }
        r_w[i] = -sw * r.unsafe_get(i)
        let roff = i * n
        for col = 0; col < n; col = col + 1 {
          if pg.unsafe_get(col) == 0.0 && g.unsafe_get(col) != 0.0 {
            jw_raw.unsafe_set(roff + col, 0.0)
          } else {
            jw_raw.unsafe_set(
              roff + col,
              sw * j_raw.unsafe_get(roff + col) * scales.unsafe_get(col),
            )
          }
        }
      }
      let svd_sol = @linalg.lstsq(j_w, r_w).x
      for col = 0; col < n; col = col + 1 {
        p_gn_s.unsafe_set(col, svd_sol.unsafe_get(col))
      }
    }
    let mut pgn_sq = 0.0
    for k = 0; k < n; k = k + 1 {
      let v = p_gn_s.unsafe_get(k)
      pgn_sq += v * v
    }
    let pgn_norm = pgn_sq.sqrt()
    // Dogleg combination inside trust region of radius delta (in scaled coordinates)
    let mut accepted = false
    for sub = 0; sub < 25; sub = sub + 1 {
      if pgn_norm <= delta {
        for k = 0; k < n; k = k + 1 {
          p_s.unsafe_set(k, p_gn_s.unsafe_get(k))
        }
      } else if pu_norm >= delta {
        let sc = delta / @cmp.maximum(1.0e-300, pu_norm)
        for k = 0; k < n; k = k + 1 {
          p_s.unsafe_set(k, sc * p_u_s.unsafe_get(k))
        }
      } else {
        // Solve ||p_u_s + tau*(p_gn_s - p_u_s)||^2 = delta^2 for tau in [0, 1]
        let mut qa = 0.0
        let mut qb = 0.0
        for k = 0; k < n; k = k + 1 {
          let puk = p_u_s.unsafe_get(k)
          let dk = p_gn_s.unsafe_get(k) - puk
          qa += dk * dk
          qb += 2.0 * puk * dk
        }
        let qc = pu_sq - delta * delta
        let disc = @cmp.maximum(0.0, qb * qb - 4.0 * qa * qc)
        let tau = if qa > 0.0 {
          @numeric.clamp((-qb + disc.sqrt()) / (2.0 * qa), 0.0, 1.0)
        } else {
          0.0
        }
        for k = 0; k < n; k = k + 1 {
          let puk = p_u_s.unsafe_get(k)
          p_s.unsafe_set(k, puk + tau * (p_gn_s.unsafe_get(k) - puk))
        }
      }
      if has_bounds {
        for k = 0; k < n; k = k + 1 {
          let xk = x.unsafe_get(k)
          let mut v = xk + p_s.unsafe_get(k) * scales.unsafe_get(k)
          if lo_has.unsafe_get(k) && v < lo_val.unsafe_get(k) {
            v = lo_val.unsafe_get(k)
          }
          if hi_has.unsafe_get(k) && v > hi_val.unsafe_get(k) {
            v = hi_val.unsafe_get(k)
          }
          cand.unsafe_set(k, v)
          p_act.unsafe_set(k, v - xk)
        }
      } else {
        for k = 0; k < n; k = k + 1 {
          let xk = x.unsafe_get(k)
          let sk = p_s.unsafe_get(k) * scales.unsafe_get(k)
          cand.unsafe_set(k, xk + sk)
          p_act.unsafe_set(k, sk)
        }
      }
      let p_norm = scaled_vec_norm(p_act, scales)
      if p_norm <= xtol * (xtol + x_scaled_norm) {
        if sub == 0 {
          converged = true
          status = TerminationReason::StepTolerance
          accepted = true
        }
        break
      }
      let r_cand = residual_fn(cand.copy())
      if r_cand.length() != m {
        raise @numeric.InvalidDimension(
          "trust_region_reflective: residual_fn returned length \{r_cand.length()}, expected \{m}",
        )
      }
      n_fev += 1
      let cost_cand = compute_cost_and_weights_into(r_cand, loss, w_cand)
      let mut gp = 0.0
      let mut pap = 0.0
      for row = 0; row < n; row = row + 1 {
        let pr = p_act.unsafe_get(row)
        gp += g.unsafe_get(row) * pr
        let r_off = row * n
        let mut s = 0.0
        for col = 0; col < n; col = col + 1 {
          s += a_raw.unsafe_get(r_off + col) * p_act.unsafe_get(col)
        }
        pap += pr * s
      }
      let pred = -(gp + 0.5 * pap)
      let act = cost - cost_cand
      let rho = if pred > 0.0 { act / pred } else { -1.0 }
      if rho < 0.25 {
        delta *= 0.25
      } else if rho > 0.75 && p_norm >= 0.9 * delta {
        delta = @cmp.minimum(2.0 * delta, 1.0e10)
      }
      if rho > 0.0 && @numeric.is_finite(cost_cand) {
        let rel_change = if cost > 0.0 { act / cost } else { 0.0 }
        let tmp_x = x
        x = cand
        cand = tmp_x
        r = r_cand
        cost = cost_cand
        if !is_linear {
          let tmp_w = weights
          weights = w_cand
          w_cand = tmp_w
        }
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
  // Flat contiguous tableau: (m + 1) * cols (last row m is objective)
  let tab = FixedArray::make((m + 1) * cols, 0.0)
  let basis = FixedArray::make(m, 0)
  let nz_cols = FixedArray::make(cols, 0)
  for i = 0; i < m_ub; i = i + 1 {
    let sgn = row_signs[i]
    let roff = i * cols
    for j = 0; j < n; j = j + 1 {
      tab.unsafe_set(roff + j, sgn * a_ub.unsafe_get(i, j))
    }
    tab.unsafe_set(roff + n + i, sgn) // slack
    if art_for_row[i] >= 0 {
      let acol = n + m_ub + art_for_row[i]
      tab.unsafe_set(roff + acol, 1.0)
      basis.unsafe_set(i, acol)
    } else {
      basis.unsafe_set(i, n + i)
    }
    tab.unsafe_set(roff + total_vars, rhs[i])
  }
  for i = 0; i < m_eq; i = i + 1 {
    let r = m_ub + i
    let sgn = row_signs[r]
    let roff = r * cols
    for j = 0; j < n; j = j + 1 {
      tab.unsafe_set(roff + j, sgn * eq_mat.unsafe_get(i, j))
    }
    let acol = n + m_ub + art_for_row[r]
    tab.unsafe_set(roff + acol, 1.0)
    basis.unsafe_set(r, acol)
    tab.unsafe_set(roff + total_vars, rhs[r])
  }

  let pivot_fn = fn(p_row : Int, p_col : Int) {
    let prow_off = p_row * cols
    let inv_piv = 1.0 / tab.unsafe_get(prow_off + p_col)
    let mut n_nz = 0
    for j = 0; j < cols; j = j + 1 {
      let v = tab.unsafe_get(prow_off + j)
      if v != 0.0 {
        let scaled = v * inv_piv
        tab.unsafe_set(prow_off + j, scaled)
        nz_cols.unsafe_set(n_nz, j)
        n_nz += 1
      }
    }
    tab.unsafe_set(prow_off + p_col, 1.0)
    for i = 0; i <= m; i = i + 1 {
      if i != p_row {
        let i_off = i * cols
        let factor = tab.unsafe_get(i_off + p_col)
        if factor != 0.0 {
          for k = 0; k < n_nz; k = k + 1 {
            let j = nz_cols.unsafe_get(k)
            tab.unsafe_set(
              i_off + j,
              tab.unsafe_get(i_off + j) - factor * tab.unsafe_get(prow_off + j),
            )
          }
          tab.unsafe_set(i_off + p_col, 0.0)
        }
      }
    }
    basis.unsafe_set(p_row, p_col)
  }

  let obj_off = m * cols
  let run_simplex = fn(active_vars : Int, budget : Int) -> (Int, TerminationReason) {
    let mut it = 0
    let mut degen_streak = 0
    while it < budget {
      // Dantzig's most-negative reduced-cost pricing; switch to Bland's rule after 10 degenerate pivots
      let mut enter = -1
      if degen_streak >= 10 {
        for j = 0; j < active_vars; j = j + 1 {
          if tab.unsafe_get(obj_off + j) < -1.0e-11 {
            enter = j
            break
          }
        }
      } else {
        let mut best_rc = -1.0e-11
        for j = 0; j < active_vars; j = j + 1 {
          let rc = tab.unsafe_get(obj_off + j)
          if rc < best_rc {
            best_rc = rc
            enter = j
          }
        }
      }
      if enter < 0 {
        return (it, TerminationReason::Optimal)
      }
      // Ratio test
      let mut leave = -1
      let mut best_ratio = 1.0e300
      for i = 0; i < m; i = i + 1 {
        let i_off = i * cols
        let a_ie = tab.unsafe_get(i_off + enter)
        if a_ie > 1.0e-12 {
          let ratio = tab.unsafe_get(i_off + total_vars) / a_ie
          if ratio < best_ratio - 1.0e-12 ||
            ((ratio - best_ratio).abs() <= 1.0e-12 &&
              (leave < 0 || basis.unsafe_get(i) < basis.unsafe_get(leave))) {
            best_ratio = ratio
            leave = i
          }
        }
      }
      if leave < 0 {
        return (it, TerminationReason::Unbounded)
      }
      if best_ratio <= 1.0e-12 {
        degen_streak += 1
      } else {
        degen_streak = 0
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
      tab.unsafe_set(obj_off + j, 0.0)
    }
    for a_idx = 0; a_idx < n_art; a_idx = a_idx + 1 {
      tab.unsafe_set(obj_off + n + m_ub + a_idx, 1.0)
    }
    // Eliminate basic artificials from objective row
    for i = 0; i < m; i = i + 1 {
      if basis.unsafe_get(i) >= n + m_ub {
        let i_off = i * cols
        for j = 0; j < cols; j = j + 1 {
          tab.unsafe_set(
            obj_off + j,
            tab.unsafe_get(obj_off + j) - tab.unsafe_get(i_off + j),
          )
        }
      }
    }
    let (it1, st1) = run_simplex(total_vars, max_iter)
    total_iter += it1
    // Note: tab[m][total_vars] holds -obj_value
    let phase1_obj = -tab.unsafe_get(obj_off + total_vars)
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
      if basis.unsafe_get(i) >= n + m_ub {
        let i_off = i * cols
        for j = 0; j < n + m_ub; j = j + 1 {
          if tab.unsafe_get(i_off + j).abs() > 1.0e-10 {
            pivot_fn(i, j)
            break
          }
        }
      }
    }
  }
  // Phase 2: original objective c^T * x
  for j = 0; j < cols; j = j + 1 {
    tab.unsafe_set(obj_off + j, 0.0)
  }
  for j = 0; j < n; j = j + 1 {
    tab.unsafe_set(obj_off + j, c[j])
  }
  for i = 0; i < m; i = i + 1 {
    let bcol = basis.unsafe_get(i)
    if bcol < n {
      let cb = tab.unsafe_get(obj_off + bcol)
      if cb != 0.0 {
        let i_off = i * cols
        for j = 0; j < cols; j = j + 1 {
          tab.unsafe_set(
            obj_off + j,
            tab.unsafe_get(obj_off + j) - cb * tab.unsafe_get(i_off + j),
          )
        }
      }
    }
  }
  let (it2, st2) = run_simplex(n + m_ub, max_iter)
  total_iter += it2
  let x = Array::make(n, 0.0)
  for i = 0; i < m; i = i + 1 {
    let bcol = basis.unsafe_get(i)
    if bcol < n {
      x[bcol] = @cmp.maximum(0.0, tab.unsafe_get(i * cols + total_vars))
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
  // Pre-factor H = L * L^T once for fast Schur-complement equality-QP solves (fallback to KKT if indefinite)
  let h_raw = h.raw_data()
  let h_chol = FixedArray::make(n * n, 0.0)
  let mut h_spd = n > 0
  if h_spd {
    let mut max_diag = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = h_raw.unsafe_get(i * n + i)
      if d > max_diag {
        max_diag = d
      }
    }
    if max_diag <= 0.0 || !@numeric.is_finite(max_diag) {
      h_spd = false
    } else {
      let piv_floor = @cmp.maximum(1.0e-12 * max_diag, 1.0e-300)
      for i = 0; i < n; i = i + 1 {
        let ri = i * n
        for j = 0; j <= i; j = j + 1 {
          let rj = j * n
          let mut s = 0.5 * (h_raw.unsafe_get(ri + j) + h_raw.unsafe_get(rj + i))
          for k = 0; k < j; k = k + 1 {
            s -= h_chol.unsafe_get(ri + k) * h_chol.unsafe_get(rj + k)
          }
          if i == j {
            if s <= piv_floor || !@numeric.is_finite(s) {
              h_spd = false
              break
            }
            h_chol.unsafe_set(ri + i, s.sqrt())
          } else {
            h_chol.unsafe_set(ri + j, s / h_chol.unsafe_get(rj + j))
          }
        }
        if !h_spd {
          break
        }
      }
    }
  }
  let chol_solve_h = fn(rhs_v : Array[Double]) -> FixedArray[Double] {
    let y = FixedArray::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut s = rhs_v[i]
      for j = 0; j < i; j = j + 1 {
        s -= h_chol.unsafe_get(ri + j) * y.unsafe_get(j)
      }
      y.unsafe_set(i, s / h_chol.unsafe_get(ri + i))
    }
    let sol = FixedArray::make(n, 0.0)
    for i = n - 1; i >= 0; i = i - 1 {
      let mut s = y.unsafe_get(i)
      for j = i + 1; j < n; j = j + 1 {
        s -= h_chol.unsafe_get(j * n + i) * sol.unsafe_get(j)
      }
      sol.unsafe_set(i, s / h_chol.unsafe_get(i * n + i))
    }
    sol
  }
  // Precompute H^{-1} * a_i for every equality and inequality row when H is SPD
  let hinv_eq : Array[FixedArray[Double]] = if h_spd {
    Array::makei(m_eq, fn(i) { chol_solve_h(eq_rows[i]) })
  } else {
    []
  }
  let hinv_ineq : Array[FixedArray[Double]] = if h_spd {
    Array::makei(m_ineq, fn(i) { chol_solve_h(ineq_rows[i]) })
  } else {
    []
  }
  // Initialize working set with active inequalities at x + O(1) boolean mask
  let working : Array[Int] = []
  let in_working = FixedArray::make(m_ineq, false)
  for i = 0; i < m_ineq; i = i + 1 {
    if (vec_dot(ineq_rows[i], x) - ineq_vals[i]).abs() <= 1.0e-9 {
      working.push(i)
      in_working.unsafe_set(i, true)
    }
  }
  let mut iter = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  let g = Array::make(n, 0.0)
  while iter < max_iter {
    iter += 1
    // Gradient at x: g = H*x + c
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut s = c[i]
      for j = 0; j < n; j = j + 1 {
        s += h_raw.unsafe_get(ri + j) * x[j]
      }
      g[i] = s
    }
    let mw = m_eq + working.length()
    // Try fast Schur-complement solve using pre-factored H = L L^T
    let mut solved_fast = false
    let mut p : Array[Double] = []
    let mut lam : Array[Double] = []
    if h_spd {
      let neg_g = Array::makei(n, fn(i) { -g[i] })
      let p0 = chol_solve_h(neg_g)
      if mw == 0 {
        p = Array::makei(n, fn(i) { p0.unsafe_get(i) })
        lam = []
        solved_fast = true
      } else {
        // Schur complement S = A_w * H^{-1} * A_w^T (mw x mw SPD when active rows independent)
        let s_mat = FixedArray::make(mw * mw, 0.0)
        let s_rhs = FixedArray::make(mw, 0.0)
        let s_chol = FixedArray::make(mw * mw, 0.0)
        for r = 0; r < mw; r = r + 1 {
          let a_r = if r < m_eq { eq_rows[r] } else { ineq_rows[working[r - m_eq]] }
          let b_r = if r < m_eq {
            eq_vals[r] - vec_dot(a_r, x)
          } else {
            ineq_vals[working[r - m_eq]] - vec_dot(a_r, x)
          }
          let mut ap0 = 0.0
          for j = 0; j < n; j = j + 1 {
            ap0 += a_r[j] * p0.unsafe_get(j)
          }
          // A_w (p0 - H^{-1} A_w^T lam) = b => S lam = A_w p0 - b
          s_rhs.unsafe_set(r, ap0 - b_r)
          for cc = 0; cc <= r; cc = cc + 1 {
            let v_c = if cc < m_eq {
              hinv_eq[cc]
            } else {
              hinv_ineq[working[cc - m_eq]]
            }
            let mut dot_rc = 0.0
            for j = 0; j < n; j = j + 1 {
              dot_rc += a_r[j] * v_c.unsafe_get(j)
            }
            s_mat.unsafe_set(r * mw + cc, dot_rc)
            s_mat.unsafe_set(cc * mw + r, dot_rc)
          }
        }
        let mut s_ok = true
        let mut s_max_d = 0.0
        for r = 0; r < mw; r = r + 1 {
          let d = s_mat.unsafe_get(r * mw + r)
          if d > s_max_d { s_max_d = d }
        }
        if s_max_d <= 0.0 || !@numeric.is_finite(s_max_d) {
          s_ok = false
        } else {
          let s_floor = @cmp.maximum(1.0e-12 * s_max_d, 1.0e-300)
          for r = 0; r < mw; r = r + 1 {
            let rr = r * mw
            for cc = 0; cc <= r; cc = cc + 1 {
              let rc = cc * mw
              let mut s = s_mat.unsafe_get(rr + cc)
              for k = 0; k < cc; k = k + 1 {
                s -= s_chol.unsafe_get(rr + k) * s_chol.unsafe_get(rc + k)
              }
              if r == cc {
                if s <= s_floor || !@numeric.is_finite(s) {
                  s_ok = false
                  break
                }
                s_chol.unsafe_set(rr + r, s.sqrt())
              } else {
                s_chol.unsafe_set(rr + cc, s / s_chol.unsafe_get(rc + cc))
              }
            }
            if !s_ok { break }
          }
        }
        if s_ok {
          let sy = FixedArray::make(mw, 0.0)
          for r = 0; r < mw; r = r + 1 {
            let rr = r * mw
            let mut s = s_rhs.unsafe_get(r)
            for k = 0; k < r; k = k + 1 {
              s -= s_chol.unsafe_get(rr + k) * sy.unsafe_get(k)
            }
            sy.unsafe_set(r, s / s_chol.unsafe_get(rr + r))
          }
          lam = Array::make(mw, 0.0)
          for r = mw - 1; r >= 0; r = r - 1 {
            let mut s = sy.unsafe_get(r)
            for k = r + 1; k < mw; k = k + 1 {
              s -= s_chol.unsafe_get(k * mw + r) * lam[k]
            }
            lam[r] = s / s_chol.unsafe_get(r * mw + r)
          }
          p = Array::makei(n, fn(j) { p0.unsafe_get(j) })
          for r = 0; r < mw; r = r + 1 {
            let lr = lam[r]
            if lr != 0.0 {
              let v_r = if r < m_eq {
                hinv_eq[r]
              } else {
                hinv_ineq[working[r - m_eq]]
              }
              for j = 0; j < n; j = j + 1 {
                p[j] -= lr * v_r.unsafe_get(j)
              }
            }
          }
          solved_fast = true
        }
      }
    }
    if !solved_fast {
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
      let (p_kkt, lam_kkt) = solve_eq_qp(h, g, w_rows, w_rhs)
      p = p_kkt
      lam = lam_kkt
    }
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
        let dropped_i = working.remove(drop_pos)
        in_working.unsafe_set(dropped_i, false)
      }
    } else {
      // Line search to nearest blocking inequality constraint with O(1) working-mask check
      let mut alpha = 1.0
      let mut block_idx = -1
      for i = 0; i < m_ineq; i = i + 1 {
        if in_working.unsafe_get(i) {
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
        in_working.unsafe_set(block_idx, true)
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
