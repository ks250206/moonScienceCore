///|
/// Advanced 2D & scattered-data interpolation: 2D Bicubic spline interpolation on rectilinear grids
/// and N-dimensional Radial Basis Function (RBF) scattered interpolation.

///|
/// 2D Bicubic interpolator on a rectilinear grid `(xs, ys, z[iy][ix])` using separable Not-a-Knot cubic splines.
/// Precomputes exact tensor-product bicubic polynomial coefficients `C[iy][ix][16]` once in `new()`
/// so `eval(x, y)` executes in O(log nx + log ny) with 15 FMAs and zero allocations.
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
  let row_splines : Array[CubicSpline] = []
  for r = 0; r < ny; r = r + 1 {
    row_splines.push(CubicSpline::new(xs, z[r], bc=SplineBoundary::NotAKnot))
  }
  let nx_cells = nx - 1
  let ny_cells = ny - 1
  let coeffs = FixedArray::make(ny_cells * nx_cells * 16, 0.0)
  let col_a_vals = Array::make(ny, 0.0)
  let col_b_vals = Array::make(ny, 0.0)
  let col_c_vals = Array::make(ny, 0.0)
  let col_d_vals = Array::make(ny, 0.0)
  for ix = 0; ix < nx_cells; ix = ix + 1 {
    for r = 0; r < ny; r = r + 1 {
      let sp = row_splines[r]
      col_a_vals[r] = sp.a[ix]
      col_b_vals[r] = sp.b[ix]
      col_c_vals[r] = sp.c[ix]
      col_d_vals[r] = sp.d[ix]
    }
    let ca = CubicSpline::new(ys, col_a_vals, bc=SplineBoundary::NotAKnot)
    let cb = CubicSpline::new(ys, col_b_vals, bc=SplineBoundary::NotAKnot)
    let cc = CubicSpline::new(ys, col_c_vals, bc=SplineBoundary::NotAKnot)
    let cd = CubicSpline::new(ys, col_d_vals, bc=SplineBoundary::NotAKnot)
    for iy = 0; iy < ny_cells; iy = iy + 1 {
      let base = (iy * nx_cells + ix) * 16
      coeffs.unsafe_set(base, ca.a[iy])
      coeffs.unsafe_set(base + 1, ca.b[iy])
      coeffs.unsafe_set(base + 2, ca.c[iy])
      coeffs.unsafe_set(base + 3, ca.d[iy])
      coeffs.unsafe_set(base + 4, cb.a[iy])
      coeffs.unsafe_set(base + 5, cb.b[iy])
      coeffs.unsafe_set(base + 6, cb.c[iy])
      coeffs.unsafe_set(base + 7, cb.d[iy])
      coeffs.unsafe_set(base + 8, cc.a[iy])
      coeffs.unsafe_set(base + 9, cc.b[iy])
      coeffs.unsafe_set(base + 10, cc.c[iy])
      coeffs.unsafe_set(base + 11, cc.d[iy])
      coeffs.unsafe_set(base + 12, cd.a[iy])
      coeffs.unsafe_set(base + 13, cd.b[iy])
      coeffs.unsafe_set(base + 14, cd.c[iy])
      coeffs.unsafe_set(base + 15, cd.d[iy])
    }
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
fn eval_rbf(kernel : RbfKernel, r : Double) -> Double {
  match kernel {
    ThinPlateSpline => if r <= 1.0e-15 { 0.0 } else { r * r * @math.ln(r) }
    Multiquadric(eps) => (1.0 + (r / eps) * (r / eps)).sqrt()
    Gaussian(eps) => @math.exp(-(r / eps) * (r / eps))
    Cubic => r * r * r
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
  let p_dim = dim + 1
  let total = n + p_dim
  let sys = @matrix.Matrix::zeros(total, total)
  let rhs = Array::make(total, 0.0)
  for i = 0; i < n; i = i + 1 {
    if points[i].length() != dim {
      raise @numeric.InvalidDimension("RbfInterpolator::new: ragged point at \{i}")
    }
    rhs[i] = values[i]
    sys.unsafe_set(i, n, 1.0)
    sys.unsafe_set(n, i, 1.0)
    for k = 0; k < dim; k = k + 1 {
      sys.unsafe_set(i, n + 1 + k, points[i][k])
      sys.unsafe_set(n + 1 + k, i, points[i][k])
    }
    for j = i; j < n; j = j + 1 {
      let mut d2 = 0.0
      for k = 0; k < dim; k = k + 1 {
        let diff = points[i][k] - points[j][k]
        d2 += diff * diff
      }
      let v = eval_rbf(kernel, d2.sqrt())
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
  { centers: points.map(fn(p) { p.copy() }), weights, poly_coeffs, kernel }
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
  let mut sum = self.poly_coeffs[0]
  for k = 0; k < dim; k = k + 1 {
    sum += self.poly_coeffs[k + 1] * query[k]
  }
  for i = 0; i < self.centers.length(); i = i + 1 {
    let mut d2 = 0.0
    for k = 0; k < dim; k = k + 1 {
      let diff = query[k] - self.centers[i][k]
      d2 += diff * diff
    }
    sum += self.weights[i] * eval_rbf(self.kernel, d2.sqrt())
  }
  sum
}
