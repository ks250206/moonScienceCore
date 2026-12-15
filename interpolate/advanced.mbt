///|
/// Advanced 2D & scattered-data interpolation: 2D Bicubic spline interpolation on rectilinear grids
/// and N-dimensional Radial Basis Function (RBF) scattered interpolation.

///|
/// Pre-factored Not-a-Knot cubic spline Thomas LU solver for a fixed 1D grid `xs`.
/// Enables O(N) zero-division, zero-allocation solves across many right-hand sides.
priv struct NotAKnotSolver {
  n : Int
  m : Int
  h : FixedArray[Double]
  inv_h : FixedArray[Double]
  inv_6h : FixedArray[Double]
  r0 : Double
  rn : Double
  mult : FixedArray[Double]
  u : FixedArray[Double]
  inv_d : FixedArray[Double]
  ok : Bool
  // Reusable scratch buffers
  slope : FixedArray[Double]
  rhs : FixedArray[Double]
  m_vec : FixedArray[Double]
}

///|
fn NotAKnotSolver::new(xs : Array[Double]) -> NotAKnotSolver {
  let n = xs.length()
  let m = n - 1
  let h = FixedArray::make(m, 0.0)
  let inv_h = FixedArray::make(m, 0.0)
  let inv_6h = FixedArray::make(m, 0.0)
  for i = 0; i < m; i = i + 1 {
    let hi = xs.unsafe_get(i + 1) - xs.unsafe_get(i)
    h.unsafe_set(i, hi)
    inv_h.unsafe_set(i, 1.0 / hi)
    inv_6h.unsafe_set(i, 1.0 / (6.0 * hi))
  }
  if n < 4 {
    return {
      n,
      m,
      h,
      inv_h,
      inv_6h,
      r0: 0.0,
      rn: 0.0,
      mult: FixedArray::make(0, 0.0),
      u: FixedArray::make(0, 0.0),
      inv_d: FixedArray::make(0, 0.0),
      ok: true,
      slope: FixedArray::make(m, 0.0),
      rhs: FixedArray::make(0, 0.0),
      m_vec: FixedArray::make(n, 0.0),
    }
  }
  let k = n - 2
  let r0 = h.unsafe_get(0) * inv_h.unsafe_get(1)
  let rn = h.unsafe_get(m - 1) * inv_h.unsafe_get(m - 2)
  let mult = FixedArray::make(k, 0.0)
  let u = FixedArray::make(k, 0.0)
  let inv_d = FixedArray::make(k, 0.0)
  let mut d_prev = 2.0 * (h.unsafe_get(0) + h.unsafe_get(1)) +
    h.unsafe_get(0) * (1.0 + r0)
  let mut u_prev = h.unsafe_get(1) - h.unsafe_get(0) * r0
  u.unsafe_set(0, u_prev)
  let mut ok = d_prev.abs() > 1.0e-300 && @numeric.is_finite(d_prev)
  if ok {
    inv_d.unsafe_set(0, 1.0 / d_prev)
    for j = 1; j < k; j = j + 1 {
      let i = j + 1
      let lo_j = if j == k - 1 {
        h.unsafe_get(i - 1) - h.unsafe_get(m - 1) * rn
      } else {
        h.unsafe_get(i - 1)
      }
      let dj_raw = if j == k - 1 {
        2.0 * (h.unsafe_get(i - 1) + h.unsafe_get(i)) +
        h.unsafe_get(m - 1) * (1.0 + rn)
      } else {
        2.0 * (h.unsafe_get(i - 1) + h.unsafe_get(i))
      }
      let mj = lo_j * inv_d.unsafe_get(j - 1)
      mult.unsafe_set(j, mj)
      let dj = dj_raw - mj * u_prev
      if dj.abs() <= 1.0e-300 || !@numeric.is_finite(dj) {
        ok = false
        break
      }
      inv_d.unsafe_set(j, 1.0 / dj)
      d_prev = dj
      if j < k - 1 {
        u_prev = h.unsafe_get(i)
        u.unsafe_set(j, u_prev)
      }
    }
  }
  {
    n,
    m,
    h,
    inv_h,
    inv_6h,
    r0,
    rn,
    mult,
    u,
    inv_d,
    ok,
    slope: FixedArray::make(m, 0.0),
    rhs: FixedArray::make(k, 0.0),
    m_vec: FixedArray::make(n, 0.0),
  }
}

///|
/// Solves Not-a-Knot second derivatives `m_vec[0..n-1]` and secant `slope[0..m-1]` in-place.
fn NotAKnotSolver::solve_m(self : NotAKnotSolver, ys : Array[Double]) -> Unit {
  let n = self.n
  let m = self.m
  let slope = self.slope
  let inv_h = self.inv_h
  let m_vec = self.m_vec
  for i = 0; i < m; i = i + 1 {
    slope.unsafe_set(
      i,
      (ys.unsafe_get(i + 1) - ys.unsafe_get(i)) * inv_h.unsafe_get(i),
    )
  }
  if n == 2 {
    m_vec.unsafe_set(0, 0.0)
    m_vec.unsafe_set(1, 0.0)
    return
  }
  if n == 3 {
    let mc = 2.0 *
      (slope.unsafe_get(1) - slope.unsafe_get(0)) /
      (self.h.unsafe_get(0) + self.h.unsafe_get(1))
    m_vec.unsafe_set(0, mc)
    m_vec.unsafe_set(1, mc)
    m_vec.unsafe_set(2, mc)
    return
  }
  let k = n - 2
  let rhs = self.rhs
  let mult = self.mult
  let u = self.u
  let inv_d = self.inv_d
  rhs.unsafe_set(0, 6.0 * (slope.unsafe_get(1) - slope.unsafe_get(0)))
  for j = 1; j < k; j = j + 1 {
    rhs.unsafe_set(
      j,
      6.0 * (slope.unsafe_get(j + 1) - slope.unsafe_get(j)) -
      mult.unsafe_get(j) * rhs.unsafe_get(j - 1),
    )
  }
  m_vec.unsafe_set(k, rhs.unsafe_get(k - 1) * inv_d.unsafe_get(k - 1))
  for j = k - 2; j >= 0; j = j - 1 {
    m_vec.unsafe_set(
      j + 1,
      (rhs.unsafe_get(j) - u.unsafe_get(j) * m_vec.unsafe_get(j + 2)) *
      inv_d.unsafe_get(j),
    )
  }
  m_vec.unsafe_set(
    0,
    (1.0 + self.r0) * m_vec.unsafe_get(1) - self.r0 * m_vec.unsafe_get(2),
  )
  m_vec.unsafe_set(
    n - 1,
    (1.0 + self.rn) * m_vec.unsafe_get(n - 2) - self.rn * m_vec.unsafe_get(n - 3),
  )
}

///|
fn NotAKnotSolver::build_spline(
  self : NotAKnotSolver,
  xs : Array[Double],
  ys : Array[Double],
) -> CubicSpline raise @numeric.NumericError {
  if ys.length() != self.n {
    raise @numeric.InvalidDimension("CubicSpline::new: xs and ys length mismatch")
  }
  if !self.ok {
    return CubicSpline::new(xs, ys, bc=SplineBoundary::NotAKnot)
  }
  self.solve_m(ys)
  let m = self.m
  let a = Array::make(m, 0.0)
  let b = Array::make(m, 0.0)
  let c = Array::make(m, 0.0)
  let d = Array::make(m, 0.0)
  let h = self.h
  let inv_6h = self.inv_6h
  let slope = self.slope
  let mv = self.m_vec
  for i = 0; i < m; i = i + 1 {
    let m0 = mv.unsafe_get(i)
    let m1 = mv.unsafe_get(i + 1)
    a.unsafe_set(i, ys.unsafe_get(i))
    b.unsafe_set(i, slope.unsafe_get(i) - h.unsafe_get(i) * (2.0 * m0 + m1) / 6.0)
    c.unsafe_set(i, 0.5 * m0)
    d.unsafe_set(i, (m1 - m0) * inv_6h.unsafe_get(i))
  }
  { xs: xs.copy(), a, b, c, d }
}

///|
fn NotAKnotSolver::write_col_coeffs(
  self : NotAKnotSolver,
  ys : Array[Double],
  vals : Array[Double],
  coeffs : FixedArray[Double],
  nx_cells : Int,
  ix : Int,
  slot_offset : Int,
) -> Unit raise @numeric.NumericError {
  let ny_cells = self.m
  if !self.ok {
    let sp = CubicSpline::new(ys, vals, bc=SplineBoundary::NotAKnot)
    for iy = 0; iy < ny_cells; iy = iy + 1 {
      let base = (iy * nx_cells + ix) * 16 + slot_offset
      coeffs.unsafe_set(base, sp.a.unsafe_get(iy))
      coeffs.unsafe_set(base + 1, sp.b.unsafe_get(iy))
      coeffs.unsafe_set(base + 2, sp.c.unsafe_get(iy))
      coeffs.unsafe_set(base + 3, sp.d.unsafe_get(iy))
    }
    return
  }
  self.solve_m(vals)
  let h = self.h
  let inv_6h = self.inv_6h
  let slope = self.slope
  let mv = self.m_vec
  for iy = 0; iy < ny_cells; iy = iy + 1 {
    let m0 = mv.unsafe_get(iy)
    let m1 = mv.unsafe_get(iy + 1)
    let base = (iy * nx_cells + ix) * 16 + slot_offset
    coeffs.unsafe_set(base, vals.unsafe_get(iy))
    coeffs.unsafe_set(
      base + 1,
      slope.unsafe_get(iy) - h.unsafe_get(iy) * (2.0 * m0 + m1) / 6.0,
    )
    coeffs.unsafe_set(base + 2, 0.5 * m0)
    coeffs.unsafe_set(base + 3, (m1 - m0) * inv_6h.unsafe_get(iy))
  }
}

///|
/// 2D Bicubic interpolator on a rectilinear grid `(xs, ys, z[iy][ix])` using separable Not-a-Knot cubic splines.
/// Precomputes exact tensor-product bicubic polynomial coefficients `C[iy][ix][16]` once in `new()`
/// using pre-factored X and Y tridiagonal systems so `eval(x, y)` executes in O(log nx + log ny) with 15 FMAs.
#derive(Debug)
pub struct BicubicInterpolator {
  ys : Array[Double]
  row_splines : Array[CubicSpline]
  priv xs_f : FixedArray[Double]
  priv ys_f : FixedArray[Double]
  priv coeffs : FixedArray[Double]
  priv nx_cells : Int
}

///|
pub fn BicubicInterpolator::new(
  xs : Array[Double],
  ys : Array[Double],
  z : Array[Array[Double]],
) -> BicubicInterpolator raise @numeric.NumericError {
  validate_sorted_xs(xs)
  validate_sorted_xs(ys)
  let ny = ys.length()
  let nx = xs.length()
  if z.length() != ny {
    raise @numeric.InvalidDimension("BicubicInterpolator: z rows must equal ys length")
  }
  let x_solver = NotAKnotSolver::new(xs)
  let row_splines : Array[CubicSpline] = Array(capacity=ny)
  for r = 0; r < ny; r = r + 1 {
    row_splines.push(x_solver.build_spline(xs, z[r]))
  }
  let y_solver = NotAKnotSolver::new(ys)
  let nx_cells = nx - 1
  let ny_cells = ny - 1
  let coeffs = FixedArray::make(ny_cells * nx_cells * 16, 0.0)
  let col_a_vals = Array::make(ny, 0.0)
  let col_b_vals = Array::make(ny, 0.0)
  let col_c_vals = Array::make(ny, 0.0)
  let col_d_vals = Array::make(ny, 0.0)
  for ix = 0; ix < nx_cells; ix = ix + 1 {
    for r = 0; r < ny; r = r + 1 {
      let sp = row_splines.unsafe_get(r)
      col_a_vals.unsafe_set(r, sp.a.unsafe_get(ix))
      col_b_vals.unsafe_set(r, sp.b.unsafe_get(ix))
      col_c_vals.unsafe_set(r, sp.c.unsafe_get(ix))
      col_d_vals.unsafe_set(r, sp.d.unsafe_get(ix))
    }
    y_solver.write_col_coeffs(ys, col_a_vals, coeffs, nx_cells, ix, 0)
    y_solver.write_col_coeffs(ys, col_b_vals, coeffs, nx_cells, ix, 4)
    y_solver.write_col_coeffs(ys, col_c_vals, coeffs, nx_cells, ix, 8)
    y_solver.write_col_coeffs(ys, col_d_vals, coeffs, nx_cells, ix, 12)
  }
  let xs_f = FixedArray::makei(nx, fn(i) { xs[i] })
  let ys_f = FixedArray::makei(ny, fn(i) { ys[i] })
  { ys: ys.copy(), row_splines, xs_f, ys_f, coeffs, nx_cells }
}

///|
pub fn BicubicInterpolator::eval(
  self : BicubicInterpolator,
  x : Double,
  y : Double,
) -> Double raise @numeric.NumericError {
  if self.nx_cells <= 0 {
    raise @numeric.InvalidDimension("BicubicInterpolator::eval: empty grid")
  }
  let ix = find_interval_fixed(self.xs_f, x)
  let iy = find_interval_fixed(self.ys_f, y)
  let dx = x - self.xs_f.unsafe_get(ix)
  let dy = y - self.ys_f.unsafe_get(iy)
  let base = (iy * self.nx_cells + ix) * 16
  let c = self.coeffs
  let p0 = ((c.unsafe_get(base + 3) * dy + c.unsafe_get(base + 2)) * dy +
    c.unsafe_get(base + 1)) *
    dy +
    c.unsafe_get(base)
  let p1 = ((c.unsafe_get(base + 7) * dy + c.unsafe_get(base + 6)) * dy +
    c.unsafe_get(base + 5)) *
    dy +
    c.unsafe_get(base + 4)
  let p2 = ((c.unsafe_get(base + 11) * dy + c.unsafe_get(base + 10)) * dy +
    c.unsafe_get(base + 9)) *
    dy +
    c.unsafe_get(base + 8)
  let p3 = ((c.unsafe_get(base + 15) * dy + c.unsafe_get(base + 14)) * dy +
    c.unsafe_get(base + 13)) *
    dy +
    c.unsafe_get(base + 12)
  ((p3 * dx + p2) * dx + p1) * dx + p0
}

///|
/// Radial Basis Function kernel family for scattered N-D interpolation.
#derive(Eq, Debug)
pub(all) enum RbfKernel {
  ThinPlateSpline // r^2 * ln(r)
  Multiquadric(Double) // sqrt(1 + (r / eps)^2)
  Gaussian(Double) // exp(-(r / eps)^2)
  Cubic // r^3
}

///|
/// Evaluates RBF kernel directly from squared distance `d2 = r^2` (skipping `sqrt` for
/// ThinPlateSpline, Multiquadric, and Gaussian).
fn eval_rbf_d2(kernel : RbfKernel, d2 : Double) -> Double {
  match kernel {
    ThinPlateSpline => if d2 <= 1.0e-30 { 0.0 } else { 0.5 * d2 * @math.ln(d2) }
    Multiquadric(eps) => (1.0 + d2 / (eps * eps)).sqrt()
    Gaussian(eps) => @math.exp(-d2 / (eps * eps))
    Cubic => d2 * d2.sqrt()
  }
}

///|
/// Scattered N-dimensional Radial Basis Function interpolator with linear polynomial trend
/// `[Phi, P; P^T, 0] [w; c] = [y; 0]` (unconditionally well-posed for ThinPlateSpline & Cubic)
/// and optional ridge smoothing.
#derive(Debug)
pub struct RbfInterpolator {
  centers : Array[Array[Double]]
  weights : Array[Double]
  poly_coeffs : Array[Double] // [c0, c1, ..., cd]
  kernel : RbfKernel
}

///|
pub fn RbfInterpolator::new(
  points : Array[Array[Double]],
  values : Array[Double],
  kernel? : RbfKernel = RbfKernel::ThinPlateSpline,
  smoothing? : Double = 0.0,
) -> RbfInterpolator raise @numeric.NumericError {
  let n = points.length()
  if n == 0 || n != values.length() {
    raise @numeric.InvalidDimension("RbfInterpolator::new: points/values length mismatch")
  }
  let dim = points[0].length()
  let centers_flat = FixedArray::make(n * dim, 0.0)
  for i = 0; i < n; i = i + 1 {
    let pi = points[i]
    if pi.length() != dim {
      raise @numeric.InvalidDimension("RbfInterpolator::new: ragged point at \{i}")
    }
    let off = i * dim
    for k = 0; k < dim; k = k + 1 {
      centers_flat.unsafe_set(off + k, pi.unsafe_get(k))
    }
  }
  let p_dim = dim + 1
  let total = n + p_dim
  let sys = @matrix.Matrix::zeros(total, total)
  let rhs = Array::make(total, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ioff = i * dim
    rhs[i] = values[i]
    sys.unsafe_set(i, n, 1.0)
    sys.unsafe_set(n, i, 1.0)
    for k = 0; k < dim; k = k + 1 {
      let pk = centers_flat.unsafe_get(ioff + k)
      sys.unsafe_set(i, n + 1 + k, pk)
      sys.unsafe_set(n + 1 + k, i, pk)
    }
    for j = i; j < n; j = j + 1 {
      let joff = j * dim
      let mut d2 = 0.0
      for k = 0; k < dim; k = k + 1 {
        let diff = centers_flat.unsafe_get(ioff + k) -
          centers_flat.unsafe_get(joff + k)
        d2 += diff * diff
      }
      let v = eval_rbf_d2(kernel, d2)
      let val = if i == j { v + smoothing } else { v }
      sys.unsafe_set(i, j, val)
      sys.unsafe_set(j, i, val)
    }
  }
  let sol = try {
    @linalg.solve(sys, rhs)
  } catch {
    _ => @linalg.lstsq(sys, rhs).x
  }
  let weights = Array::makei(n, fn(i) { sol[i] })
  let poly_coeffs = Array::makei(p_dim, fn(i) { sol[n + i] })
  {
    centers: points.map(fn(p) { p.copy() }),
    weights,
    poly_coeffs,
    kernel,
  }
}

///|
pub fn RbfInterpolator::eval(
  self : RbfInterpolator,
  query : Array[Double],
) -> Double raise @numeric.NumericError {
  let dim = self.centers[0].length()
  if query.length() != dim {
    raise @numeric.InvalidDimension("RbfInterpolator::eval: query dimension mismatch")
  }
  let mut sum = self.poly_coeffs.unsafe_get(0)
  for k = 0; k < dim; k = k + 1 {
    sum += self.poly_coeffs.unsafe_get(k + 1) * query.unsafe_get(k)
  }
  let centers = self.centers
  let wf = self.weights
  let n = centers.length()
  match self.kernel {
    ThinPlateSpline =>
      for i = 0; i < n; i = i + 1 {
        let ci = centers.unsafe_get(i)
        let mut d2 = 0.0
        for k = 0; k < dim; k = k + 1 {
          let diff = query.unsafe_get(k) - ci.unsafe_get(k)
          d2 += diff * diff
        }
        if d2 > 1.0e-30 {
          sum += wf.unsafe_get(i) * (0.5 * d2 * @math.ln(d2))
        }
      }
    Multiquadric(eps) => {
      let inv_eps2 = 1.0 / (eps * eps)
      for i = 0; i < n; i = i + 1 {
        let ci = centers.unsafe_get(i)
        let mut d2 = 0.0
        for k = 0; k < dim; k = k + 1 {
          let diff = query.unsafe_get(k) - ci.unsafe_get(k)
          d2 += diff * diff
        }
        sum += wf.unsafe_get(i) * (1.0 + d2 * inv_eps2).sqrt()
      }
    }
    Gaussian(eps) => {
      let neg_inv_eps2 = -1.0 / (eps * eps)
      for i = 0; i < n; i = i + 1 {
        let ci = centers.unsafe_get(i)
        let mut d2 = 0.0
        for k = 0; k < dim; k = k + 1 {
          let diff = query.unsafe_get(k) - ci.unsafe_get(k)
          d2 += diff * diff
        }
        sum += wf.unsafe_get(i) * @math.exp(d2 * neg_inv_eps2)
      }
    }
    Cubic =>
      for i = 0; i < n; i = i + 1 {
        let ci = centers.unsafe_get(i)
        let mut d2 = 0.0
        for k = 0; k < dim; k = k + 1 {
          let diff = query.unsafe_get(k) - ci.unsafe_get(k)
          d2 += diff * diff
        }
        sum += wf.unsafe_get(i) * (d2 * d2.sqrt())
      }
  }
  sum
}
