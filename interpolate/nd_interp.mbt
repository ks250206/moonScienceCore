///|
/// Multidimensional regular-grid interpolation (`RegularGridInterpolator`),
/// Akima 1D shape-preserving interpolation (`Akima1DInterpolator`),
/// and penalized smoothing cubic splines (`UnivariateSpline`).

///|
/// Interpolation kernel for `RegularGridInterpolator`.
#derive(Eq, Debug)
pub(all) enum GridInterpMethod {
  Linear
  Cubic
}

///|
/// N-dimensional rectilinear grid interpolator supporting `Linear` (multilinear) and
/// `Cubic` (local 4-point tensor-product cubic Lagrange / NotAKnot stencil, `O(4^D)` per query)
/// evaluation in arbitrary dimension `D >= 1`.
#derive(Debug)
pub struct RegularGridInterpolator {
  grids : Array[Array[Double]]
  values : FixedArray[Double]
  shape : Array[Int]
  strides : Array[Int]
  kind : GridInterpMethod
  bounds_error : Bool
  fill_value : Double
}

///|
/// Constructs a `RegularGridInterpolator` over `grids = [x0_axis, x1_axis, ..., x_{D-1}_axis]`
/// and C-contiguous flattened `values` of length `prod_d grids[d].length()`.
pub fn RegularGridInterpolator::new(
  grids : Array[Array[Double]],
  values : Array[Double],
  kind? : GridInterpMethod = GridInterpMethod::Linear,
  bounds_error? : Bool = true,
  fill_value? : Double = 0.0 / 0.0,
) -> RegularGridInterpolator raise @numeric.NumericError {
  let ndim = grids.length()
  if ndim == 0 {
    raise @numeric.InvalidDimension("RegularGridInterpolator::new: empty grids")
  }
  let shape : Array[Int] = []
  let mut total = 1
  for d = 0; d < ndim; d = d + 1 {
    let g = grids[d]
    let m = g.length()
    if m < 2 {
      raise @numeric.InvalidInput(
        "RegularGridInterpolator::new: each axis must have at least 2 points",
      )
    }
    for i = 0; i + 1 < m; i = i + 1 {
      if g[i + 1] <= g[i] {
        raise @numeric.InvalidInput(
          "RegularGridInterpolator::new: axis coordinates must be strictly increasing",
        )
      }
    }
    shape.push(m)
    total *= m
  }
  if values.length() != total {
    raise @numeric.InvalidDimension(
      "RegularGridInterpolator::new: values length (\{values.length()}) != grid product (\{total})",
    )
  }
  let strides = Array::make(ndim, 1)
  for d = ndim - 2; d >= 0; d = d - 1 {
    strides[d] = strides[d + 1] * shape[d + 1]
  }
  let vals_fixed = FixedArray::makei(total, fn(i) { values[i] })
  let grids_copy = Array::makei(ndim, fn(d) { grids[d].copy() })
  {
    grids: grids_copy,
    values: vals_fixed,
    shape,
    strides,
    kind,
    bounds_error,
    fill_value,
  }
}

///|
fn find_grid_interval(axis : Array[Double], x : Double) -> Int {
  let n = axis.length()
  if x <= axis[0] {
    return 0
  }
  if x >= axis[n - 1] {
    return n - 2
  }
  let mut lo = 0
  let mut hi = n - 2
  while lo < hi {
    let mid = (lo + hi + 1) / 2
    if axis[mid] <= x {
      lo = mid
    } else {
      hi = mid - 1
    }
  }
  lo
}

///|
/// Exact local 1D Lagrange interpolation on `k <= 4` points (exact for all polynomials of degree `<= k - 1`).
fn lagrange_eval_local(xs : Array[Double], ys : Array[Double], x : Double) -> Double {
  let k = xs.length()
  let mut acc = 0.0
  for i = 0; i < k; i = i + 1 {
    let mut num = 1.0
    let mut den = 1.0
    let xi = xs[i]
    for j = 0; j < k; j = j + 1 {
      if i != j {
        num *= x - xs[j]
        den *= xi - xs[j]
      }
    }
    acc += ys[i] * (num / den)
  }
  acc
}

///|
/// Local `O(4^D)` tensor-product cubic interpolation around the enclosing cell.
fn eval_recursive_cubic(
  self : RegularGridInterpolator,
  point : Array[Double],
  dim : Int,
  base_offset : Int,
) -> Double raise @numeric.NumericError {
  let axis = self.grids[dim]
  let m = self.shape[dim]
  let stride = self.strides[dim]
  let ndim = self.grids.length()
  let x = point[dim]
  // Select local stencil of up to 4 grid nodes centered around the enclosing interval
  let idx = find_grid_interval(axis, x)
  let win = @cmp.minimum(4, m)
  let mut start = idx - 1
  if start < 0 { start = 0 }
  if start + win > m { start = m - win }
  let sub_x = Array::makei(win, fn(i) { axis[start + i] })
  let sub_y = Array::make(win, 0.0)
  if dim == ndim - 1 {
    for i = 0; i < win; i = i + 1 {
      sub_y[i] = self.values.unsafe_get(base_offset + (start + i) * stride)
    }
  } else {
    for i = 0; i < win; i = i + 1 {
      sub_y[i] = eval_recursive_cubic(self, point, dim + 1, base_offset + (start + i) * stride)
    }
  }
  lagrange_eval_local(sub_x, sub_y, x)
}

///|
/// Evaluates the N-dimensional interpolator at a single query `point` of length `D`.
pub fn RegularGridInterpolator::eval(
  self : RegularGridInterpolator,
  point : Array[Double],
) -> Double raise @numeric.NumericError {
  let ndim = self.grids.length()
  if point.length() != ndim {
    raise @numeric.InvalidDimension("RegularGridInterpolator::eval: point dimension mismatch")
  }
  for d = 0; d < ndim; d = d + 1 {
    let g = self.grids[d]
    let x = point[d]
    if x < g[0] || x > g[g.length() - 1] {
      if self.bounds_error {
        raise @numeric.OutOfRange("RegularGridInterpolator::eval: point out of grid bounds")
      } else {
        return self.fill_value
      }
    }
  }
  match self.kind {
    Linear => {
      let idxs = Array::make(ndim, 0)
      let fracs = Array::make(ndim, 0.0)
      for d = 0; d < ndim; d = d + 1 {
        let g = self.grids[d]
        let idx = find_grid_interval(g, point[d])
        idxs[d] = idx
        fracs[d] = (point[d] - g[idx]) / (g[idx + 1] - g[idx])
      }
      // Sum over 2^D corners of the enclosing hypercube
      let n_corners = 1 << ndim
      let mut acc = 0.0
      for mask = 0; mask < n_corners; mask = mask + 1 {
        let mut w = 1.0
        let mut off = 0
        for d = 0; d < ndim; d = d + 1 {
          let bit = (mask >> d) & 1
          let t = fracs[d]
          if bit == 0 {
            w *= 1.0 - t
            off += idxs[d] * self.strides[d]
          } else {
            w *= t
            off += (idxs[d] + 1) * self.strides[d]
          }
        }
        acc += w * self.values.unsafe_get(off)
      }
      acc
    }
    Cubic => eval_recursive_cubic(self, point, 0, 0)
  }
}

///|
/// Batch evaluation at an array of query points.
pub fn RegularGridInterpolator::eval_batch(
  self : RegularGridInterpolator,
  points : Array[Array[Double]],
) -> Array[Double] raise @numeric.NumericError {
  let out : Array[Double] = []
  for p in points {
    out.push(self.eval(p))
  }
  out
}

///|
/// Akima (1970) 1D local piecewise-cubic interpolator (`scipy.interpolate.Akima1DInterpolator`).
/// Produces smooth `C^1` curves without Gibbs overshoot near sharp steps or peaks.
#derive(Debug)
pub struct Akima1DInterpolator {
  xs : Array[Double]
  ys : Array[Double]
  slopes : Array[Double]
}

///|
pub fn Akima1DInterpolator::new(
  xs : Array[Double],
  ys : Array[Double],
) -> Akima1DInterpolator raise @numeric.NumericError {
  let n = xs.length()
  if n != ys.length() || n < 2 {
    raise @numeric.InvalidDimension("Akima1DInterpolator::new: need >= 2 matching points")
  }
  for i = 0; i + 1 < n; i = i + 1 {
    if xs[i + 1] <= xs[i] {
      raise @numeric.InvalidInput("Akima1DInterpolator::new: xs must be strictly increasing")
    }
  }
  if n == 2 {
    let m = (ys[1] - ys[0]) / (xs[1] - xs[0])
    return { xs: xs.copy(), ys: ys.copy(), slopes: [m, m] }
  }
  // Secant slopes m[k] for k = 0..n-2 padded with 2 extrapolated slopes at each end -> length n + 3
  // m_ext[i + 2] = (y[i+1] - y[i]) / (x[i+1] - x[i])
  let m_ext = Array::make(n + 3, 0.0)
  for i = 0; i < n - 1; i = i + 1 {
    m_ext[i + 2] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
  }
  // Akima boundary slope extrapolation
  m_ext[1] = 2.0 * m_ext[2] - m_ext[3]
  m_ext[0] = 2.0 * m_ext[1] - m_ext[2]
  m_ext[n + 1] = 2.0 * m_ext[n] - m_ext[n - 1]
  m_ext[n + 2] = 2.0 * m_ext[n + 1] - m_ext[n]
  let slopes = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let dm1 = (m_ext[i + 3] - m_ext[i + 2]).abs()
    let dm2 = (m_ext[i + 1] - m_ext[i]).abs()
    let denom = dm1 + dm2
    if denom > 0.0 {
      slopes[i] = (dm1 * m_ext[i + 1] + dm2 * m_ext[i + 2]) / denom
    } else {
      slopes[i] = 0.5 * (m_ext[i + 1] + m_ext[i + 2])
    }
  }
  { xs: xs.copy(), ys: ys.copy(), slopes }
}

///|
pub fn Akima1DInterpolator::eval(self : Akima1DInterpolator, x : Double) -> Double {
  let i = find_grid_interval(self.xs, x)
  let h = self.xs[i + 1] - self.xs[i]
  let t = (x - self.xs[i]) / h
  let t2 = t * t
  let t3 = t2 * t
  let h00 = 2.0 * t3 - 3.0 * t2 + 1.0
  let h10 = t3 - 2.0 * t2 + t
  let h01 = -2.0 * t3 + 3.0 * t2
  let h11 = t3 - t2
  h00 * self.ys[i] + h10 * h * self.slopes[i] + h01 * self.ys[i + 1] + h11 * h * self.slopes[i + 1]
}

///|
pub fn Akima1DInterpolator::deriv(self : Akima1DInterpolator, x : Double) -> Double {
  let i = find_grid_interval(self.xs, x)
  let h = self.xs[i + 1] - self.xs[i]
  let t = (x - self.xs[i]) / h
  let t2 = t * t
  let dh00 = (6.0 * t2 - 6.0 * t) / h
  let dh10 = 3.0 * t2 - 4.0 * t + 1.0
  let dh01 = (-6.0 * t2 + 6.0 * t) / h
  let dh11 = 3.0 * t2 - 2.0 * t
  dh00 * self.ys[i] + dh10 * self.slopes[i] + dh01 * self.ys[i + 1] + dh11 * self.slopes[i + 1]
}

///|
pub fn Akima1DInterpolator::eval_array(
  self : Akima1DInterpolator,
  xs : Array[Double],
) -> Array[Double] {
  Array::makei(xs.length(), fn(i) { self.eval(xs[i]) })
}

///|
/// Penalized natural cubic smoothing spline (`UnivariateSpline`) minimizing:
/// `sum_{i=0}^{n-1} w_i^2 * (y_i - s(x_i))^2 + lam * int_{x_0}^{x_{n-1}} (s''(x))^2 dx`.
/// Uses the exact Reinsch banded linear system, supporting either direct smoothing penalty `lam`
/// or a SciPy-style target weighted residual sum `s` (automatic bisection on `log(lam)`).
#derive(Debug)
pub struct UnivariateSpline {
  spline : CubicSpline
  lam : Double
  residual_sum : Double
}

///|
/// Solves the Reinsch smoothing spline system for a fixed regularization parameter `lam >= 0`,
/// returning `(smoothed_y, weighted_rss)`.
fn solve_reinsch(
  xs : Array[Double],
  ys : Array[Double],
  ws : Array[Double],
  lam : Double,
) -> (Array[Double], Double) raise @numeric.NumericError {
  let n = xs.length()
  if lam <= 0.0 || n <= 2 {
    return (ys.copy(), 0.0)
  }
  // Natural cubic spline relation: Q^T g = R m, where m = s'' at interior knots (size n - 2)
  // Reinsch system: (R + lam * Q^T W^{-2} Q) m = Q^T y, then g = y - lam * W^{-2} Q m
  let m = n - 2
  let h = Array::makei(n - 1, fn(i) { xs[i + 1] - xs[i] })
  let inv_w2 = Array::makei(n, fn(i) { 1.0 / (ws[i] * ws[i]) })
  // Q is n x m tridiagonal: column j has entries at rows j, j+1, j+2:
  // q_{j, j} = 1/h[j], q_{j+1, j} = -(1/h[j] + 1/h[j+1]), q_{j+2, j} = 1/h[j+1]
  let q_a = Array::makei(m, fn(j) { 1.0 / h[j] })
  let q_b = Array::makei(m, fn(j) { -(1.0 / h[j] + 1.0 / h[j + 1]) })
  let q_c = Array::makei(m, fn(j) { 1.0 / h[j + 1] })
  // Symmetric pentadiagonal matrix A = R + lam * Q^T diag(inv_w2) Q
  let d0 = Array::make(m, 0.0)
  let d1 = Array::make(if m > 1 { m - 1 } else { 0 }, 0.0)
  let d2 = Array::make(if m > 2 { m - 2 } else { 0 }, 0.0)
  let rhs = Array::make(m, 0.0)
  for j = 0; j < m; j = j + 1 {
    let r_jj = (h[j] + h[j + 1]) / 3.0
    let qtq_jj = q_a[j] * q_a[j] * inv_w2[j] +
      q_b[j] * q_b[j] * inv_w2[j + 1] +
      q_c[j] * q_c[j] * inv_w2[j + 2]
    d0[j] = r_jj + lam * qtq_jj
    rhs[j] = q_a[j] * ys[j] + q_b[j] * ys[j + 1] + q_c[j] * ys[j + 2]
    if j + 1 < m {
      let r_j1 = h[j + 1] / 6.0
      let qtq_j1 = q_b[j] * q_a[j + 1] * inv_w2[j + 1] + q_c[j] * q_b[j + 1] * inv_w2[j + 2]
      d1[j] = r_j1 + lam * qtq_j1
    }
    if j + 2 < m {
      let qtq_j2 = q_c[j] * q_a[j + 2] * inv_w2[j + 2]
      d2[j] = lam * qtq_j2
    }
  }
  let m_vec = @linalg.solve_symmetric_pentadiagonal(d0, d1, d2, rhs)
  // g = y - lam * W^{-2} Q m
  let qm = Array::make(n, 0.0)
  for j = 0; j < m; j = j + 1 {
    let mj = m_vec[j]
    qm[j] += q_a[j] * mj
    qm[j + 1] += q_b[j] * mj
    qm[j + 2] += q_c[j] * mj
  }
  let g = Array::make(n, 0.0)
  let mut rss = 0.0
  for i = 0; i < n; i = i + 1 {
    let diff = lam * inv_w2[i] * qm[i]
    g[i] = ys[i] - diff
    let wr = ws[i] * diff
    rss += wr * wr
  }
  (g, rss)
}

///|
/// Fits a penalized smoothing cubic spline to `(xs, ys)` with optional weights `weights?`.
/// - If `lam` is provided, uses that smoothing penalty directly.
/// - Else if `s` (target weighted residual sum `sum w_i^2 (y_i - f(x_i))^2`) is provided,
///   solves for `lam` by monotonic bisection so `RSS(lam) ≈ s`.
/// - Default (`lam=None, s=None`): uses `s = n` (standard SciPy smoothing default for unit-variance noise).
pub fn UnivariateSpline::new(
  xs : Array[Double],
  ys : Array[Double],
  weights? : Array[Double],
  lam? : Double,
  s? : Double,
) -> UnivariateSpline raise @numeric.NumericError {
  let n = xs.length()
  if n != ys.length() || n < 3 {
    raise @numeric.InvalidDimension("UnivariateSpline::new: requires >= 3 matching points")
  }
  for i = 0; i + 1 < n; i = i + 1 {
    if xs[i + 1] <= xs[i] {
      raise @numeric.InvalidInput("UnivariateSpline::new: xs must be strictly increasing")
    }
  }
  let ws = match weights {
    Some(w) => {
      if w.length() != n {
        raise @numeric.InvalidDimension("UnivariateSpline::new: weights length mismatch")
      }
      for wi in w {
        if wi <= 0.0 {
          raise @numeric.InvalidInput("UnivariateSpline::new: weights must be > 0")
        }
      }
      w.copy()
    }
    None => Array::make(n, 1.0)
  }
  let (chosen_lam, smooth_y, rss) = match lam {
    Some(l) => {
      if l < 0.0 {
        raise @numeric.InvalidInput("UnivariateSpline::new: lam must be >= 0")
      }
      let (gy, r) = solve_reinsch(xs, ys, ws, l)
      (l, gy, r)
    }
    None => {
      let target = match s {
        Some(sv) =>
          if sv < 0.0 {
            raise @numeric.InvalidInput("UnivariateSpline::new: s must be >= 0")
          } else {
            sv
          }
        None => n.to_double()
      }
      if target == 0.0 {
        (0.0, ys.copy(), 0.0)
      } else {
        // Scale-invariant initial guess: lambda scales like h^3 * w^2
        let h_avg = (xs[n - 1] - xs[0]) / (n - 1).to_double()
        let mut w_avg = 0.0
        for wi in ws { w_avg += wi }
        w_avg /= n.to_double()
        let lam0 = @cmp.maximum(1.0e-300, h_avg * h_avg * h_avg * w_avg * w_avg)
        // Bidirectional bracketing: RSS(lam) is strictly monotonically increasing with lam
        let mut lo = lam0
        let mut hi = lam0
        let (_, r0) = solve_reinsch(xs, ys, ws, lam0)
        if r0 < target {
          for _step = 0; _step < 40; _step = _step + 1 {
            hi *= 10.0
            let (_, r_hi) = solve_reinsch(xs, ys, ws, hi)
            if r_hi >= target {
              break
            }
            lo = hi
          }
        } else {
          for _step = 0; _step < 40; _step = _step + 1 {
            lo *= 0.1
            let (_, r_lo) = solve_reinsch(xs, ys, ws, lo)
            if r_lo <= target {
              break
            }
            hi = lo
          }
        }
        let (_, r_max) = solve_reinsch(xs, ys, ws, hi)
        if r_max <= target {
          let (gy, r) = solve_reinsch(xs, ys, ws, hi)
          (hi, gy, r)
        } else {
          let mut log_lo = @math.ln(lo)
          let mut log_hi = @math.ln(hi)
          for _it = 0; _it < 55; _it = _it + 1 {
            let log_mid = 0.5 * (log_lo + log_hi)
            let mid = @math.exp(log_mid)
            let (_, r_mid) = solve_reinsch(xs, ys, ws, mid)
            if r_mid < target {
              log_lo = log_mid
            } else {
              log_hi = log_mid
            }
          }
          let best_lam = @math.exp(0.5 * (log_lo + log_hi))
          let (gy, r) = solve_reinsch(xs, ys, ws, best_lam)
          (best_lam, gy, r)
        }
      }
    }
  }
  let sp = CubicSpline::new(xs, smooth_y, bc=SplineBoundary::Natural)
  { spline: sp, lam: chosen_lam, residual_sum: rss }
}

///|
pub fn UnivariateSpline::eval(self : UnivariateSpline, x : Double) -> Double {
  self.spline.eval(x)
}

///|
pub fn UnivariateSpline::deriv(self : UnivariateSpline, x : Double) -> Double {
  self.spline.deriv(x)
}

///|
pub fn UnivariateSpline::eval_array(
  self : UnivariateSpline,
  xs : Array[Double],
) -> Array[Double] {
  self.spline.eval_array(xs)
}
