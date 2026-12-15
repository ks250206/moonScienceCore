///|
/// Scalar and multivariate root-finding: Bisection, Brent's method (brentq),
/// Newton-Raphson, Secant, damped multivariate Newton, and Good Broyden quasi-Newton.

///|
/// Result of 1D scalar root finding `f(root) = 0`.
#derive(Debug)
pub struct RootResult {
  root : Double
  fval : Double
  n_iter : Int
  converged : Bool
}

///|
/// Result of multivariate root finding `F(x) = 0`.
#derive(Debug)
pub struct MultiRootResult {
  x : Array[Double]
  fval : Array[Double]
  residual_norm : Double
  n_iter : Int
  converged : Bool
}

///|
/// Guaranteed bracketing bisection method on `[a, b]` where `f(a) * f(b) <= 0`.
pub fn bisect(
  f : (Double) -> Double,
  a_in : Double,
  b_in : Double,
  tol? : Double = 1.0e-12,
  max_iter? : Int = 200,
) -> RootResult raise @numeric.NumericError {
  let mut a = a_in
  let mut b = b_in
  let mut fa = f(a)
  let fb = f(b)
  if fa == 0.0 {
    return { root: a, fval: 0.0, n_iter: 0, converged: true }
  }
  if fb == 0.0 {
    return { root: b, fval: 0.0, n_iter: 0, converged: true }
  }
  if fa * fb > 0.0 {
    raise @numeric.InvalidInput("bisect: f(a) and f(b) must have opposite signs")
  }
  let mut iter = 0
  let mut mid = 0.5 * (a + b)
  let mut fm = f(mid)
  while iter < max_iter {
    iter += 1
    mid = 0.5 * (a + b)
    fm = f(mid)
    if fm.abs() <= tol || 0.5 * (b - a).abs() <= tol {
      return { root: mid, fval: fm, n_iter: iter, converged: true }
    }
    if fa * fm <= 0.0 {
      b = mid
    } else {
      a = mid
      fa = fm
    }
  }
  { root: mid, fval: fm, n_iter: iter, converged: false }
}

///|
/// Brent's method (`brentq`) combining inverse quadratic interpolation, secant, and bisection.
pub fn brentq(
  f : (Double) -> Double,
  a_in : Double,
  b_in : Double,
  tol? : Double = 1.0e-12,
  max_iter? : Int = 200,
) -> RootResult raise @numeric.NumericError {
  let mut a = a_in
  let mut b = b_in
  let mut fa = f(a)
  let mut fb = f(b)
  if fa == 0.0 {
    return { root: a, fval: 0.0, n_iter: 0, converged: true }
  }
  if fb == 0.0 {
    return { root: b, fval: 0.0, n_iter: 0, converged: true }
  }
  if fa * fb > 0.0 {
    raise @numeric.InvalidInput("brentq: f(a) and f(b) must have opposite signs")
  }
  let mut c = b
  let mut fc = fb
  let mut d = b - a
  let mut e = d
  let mut iter = 0
  while iter < max_iter {
    iter += 1
    if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
      c = a
      fc = fa
      d = b - a
      e = d
    }
    if fc.abs() < fb.abs() {
      a = b
      b = c
      c = a
      fa = fb
      fb = fc
      fc = fa
    }
    let tol1 = 2.0 * @numeric.EPSILON * b.abs() + 0.5 * tol
    let xm = 0.5 * (c - b)
    if xm.abs() <= tol1 || fb == 0.0 {
      return { root: b, fval: fb, n_iter: iter, converged: true }
    }
    if e.abs() >= tol1 && fa.abs() > fb.abs() {
      let s = fb / fa
      let (p_raw, q_raw) = if a == c {
        (2.0 * xm * s, 1.0 - s)
      } else {
        let q0 = fa / fc
        let r = fb / fc
        (
          s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
          (q0 - 1.0) * (r - 1.0) * (s - 1.0),
        )
      }
      let p = if p_raw > 0.0 { p_raw } else { -p_raw }
      let q = if p_raw > 0.0 { -q_raw } else { q_raw }
      if 2.0 * p < @cmp.minimum(3.0 * xm * q.abs() - (tol1 * q).abs(), (e * q).abs()) {
        e = d
        d = p / q.abs() * (if p_raw > 0.0 { -1.0 } else { 1.0 })
        // Signed step: -p_raw / q_raw
        d = -p_raw / q_raw
      } else {
        d = xm
        e = d
      }
    } else {
      d = xm
      e = d
    }
    a = b
    fa = fb
    if d.abs() > tol1 {
      b += d
    } else {
      b += if xm >= 0.0 { tol1 } else { -tol1 }
    }
    fb = f(b)
  }
  { root: b, fval: fb, n_iter: iter, converged: false }
}

///|
/// Newton-Raphson 1D root finder with optional analytic derivative `df`.
pub fn newton(
  f : (Double) -> Double,
  x0 : Double,
  df? : (Double) -> Double,
  tol? : Double = 1.0e-12,
  max_iter? : Int = 100,
) -> RootResult {
  let df_fn = match df {
    Some(g) => g
    None => fn(x) { @numeric.central_diff(f, x) }
  }
  let mut x = x0
  let mut fx = f(x)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    if fx.abs() <= tol {
      return { root: x, fval: fx, n_iter: iter - 1, converged: true }
    }
    let d = df_fn(x)
    if d.abs() <= 1.0e-30 {
      return { root: x, fval: fx, n_iter: iter, converged: false }
    }
    let step = fx / d
    x -= step
    fx = f(x)
    if step.abs() <= tol * (1.0 + x.abs()) && fx.abs() <= tol * 10.0 {
      return { root: x, fval: fx, n_iter: iter, converged: true }
    }
  }
  { root: x, fval: fx, n_iter: max_iter, converged: fx.abs() <= tol }
}

///|
/// Secant method for 1D root finding without derivatives.
pub fn secant(
  f : (Double) -> Double,
  x0 : Double,
  x1 : Double,
  tol? : Double = 1.0e-12,
  max_iter? : Int = 100,
) -> RootResult {
  let mut a = x0
  let mut b = x1
  let mut fa = f(a)
  let mut fb = f(b)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    if fb.abs() <= tol {
      return { root: b, fval: fb, n_iter: iter - 1, converged: true }
    }
    let denom = fb - fa
    if denom.abs() <= 1.0e-30 {
      return { root: b, fval: fb, n_iter: iter, converged: false }
    }
    let next = b - fb * (b - a) / denom
    a = b
    fa = fb
    b = next
    fb = f(b)
    if (b - a).abs() <= tol * (1.0 + b.abs()) && fb.abs() <= tol * 10.0 {
      return { root: b, fval: fb, n_iter: iter, converged: true }
    }
  }
  { root: b, fval: fb, n_iter: max_iter, converged: fb.abs() <= tol }
}

///|
fn l2_norm(v : Array[Double]) -> Double {
  let mut s = 0.0
  for x in v {
    s += x * x
  }
  s.sqrt()
}

///|
/// Multivariate damped Newton solver for nonlinear systems `F(x) = 0` in R^n.
pub fn newton_system(
  f : (Array[Double]) -> Array[Double],
  x0 : Array[Double],
  jac? : (Array[Double]) -> @matrix.Matrix,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 100,
) -> MultiRootResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("newton_system: empty initial guess")
  }
  let mut x = x0.copy()
  let mut fx = f(x)
  let mut rnorm = l2_norm(fx)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    if rnorm <= tol {
      return { x, fval: fx, residual_norm: rnorm, n_iter: iter - 1, converged: true }
    }
    let jmat = match jac {
      Some(jf) => jf(x)
      None => @matrix.Matrix::from_rows(@numeric.numerical_jacobian(f, x))
    }
    let neg_f = fx.map(fn(v) { -v })
    let step = try {
      @linalg.solve(jmat, neg_f)
    } catch {
      _ => @linalg.lstsq(jmat, neg_f).x
    }
    // Armijo backtracking on merit ||F(x)||_2^2
    let mut alpha = 1.0
    let mut best_x = x.copy()
    let mut best_f = fx
    let mut best_r = rnorm
    for _ls = 0; _ls < 20; _ls = _ls + 1 {
      let cand = Array::makei(n, fn(i) { x[i] + alpha * step[i] })
      let fc = f(cand)
      let rc = l2_norm(fc)
      if rc < (1.0 - 1.0e-4 * alpha) * rnorm || rc <= tol {
        best_x = cand
        best_f = fc
        best_r = rc
        break
      }
      alpha *= 0.5
    }
    x = best_x
    fx = best_f
    rnorm = best_r
    if rnorm <= tol {
      return { x, fval: fx, residual_norm: rnorm, n_iter: iter, converged: true }
    }
  }
  { x, fval: fx, residual_norm: rnorm, n_iter: max_iter, converged: rnorm <= tol }
}

///|
/// Good Broyden quasi-Newton solver for multivariate systems `F(x) = 0`.
pub fn broyden(
  f : (Array[Double]) -> Array[Double],
  x0 : Array[Double],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 200,
) -> MultiRootResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidInput("broyden: empty initial guess")
  }
  let mut x = x0.copy()
  let mut fx = f(x)
  let mut rnorm = l2_norm(fx)
  let j0 = @matrix.Matrix::from_rows(@numeric.numerical_jacobian(f, x))
  let mut b_inv = try {
    @linalg.inv(j0)
  } catch {
    _ => @linalg.pinv(j0)
  }
  let u = FixedArray::make(n, 0.0)
  let st_b = FixedArray::make(n, 0.0)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    if rnorm <= tol {
      return { x, fval: fx, residual_norm: rnorm, n_iter: iter - 1, converged: true }
    }
    let bf = b_inv.mat_vec(fx)
    let s = bf.map(fn(v) { -v })
    let x_next = Array::makei(n, fn(i) { x[i] + s[i] })
    let fx_next = f(x_next)
    let y = Array::makei(n, fn(i) { fx_next[i] - fx[i] })
    // Sherman-Morrison Broyden update for B^-1:
    // B_inv <- B_inv + (s - B_inv * y) * (s^T * B_inv) / (s^T * B_inv * y)
    let by = b_inv.mat_vec(y)
    let mut denom = 0.0
    for i = 0; i < n; i = i + 1 {
      denom += s[i] * by[i]
    }
    if denom.abs() > 1.0e-18 {
      for i = 0; i < n; i = i + 1 {
        u[i] = (s[i] - by[i]) / denom
        st_b[i] = 0.0
      }
      // Row-major accumulation of st_b = s^T * B^{-1}
      for i = 0; i < n; i = i + 1 {
        let si = s[i]
        if si != 0.0 {
          for j = 0; j < n; j = j + 1 {
            st_b[j] = st_b[j] + si * b_inv.unsafe_get(i, j)
          }
        }
      }
      for i = 0; i < n; i = i + 1 {
        let ui = u[i]
        if ui != 0.0 {
          for j = 0; j < n; j = j + 1 {
            b_inv.unsafe_set(i, j, b_inv.unsafe_get(i, j) + ui * st_b[j])
          }
        }
      }
    } else {
      let j_re = @matrix.Matrix::from_rows(@numeric.numerical_jacobian(f, x_next))
      b_inv = @linalg.pinv(j_re)
    }
    x = x_next
    fx = fx_next
    rnorm = l2_norm(fx)
    if rnorm <= tol {
      return { x, fval: fx, residual_norm: rnorm, n_iter: iter, converged: true }
    }
  }
  { x, fval: fx, residual_norm: rnorm, n_iter: max_iter, converged: rnorm <= tol }
}
