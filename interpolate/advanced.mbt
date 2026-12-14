///|
/// Advanced 2D & scattered-data interpolation: 2D Bicubic spline interpolation on rectilinear grids
/// and N-dimensional Radial Basis Function (RBF) scattered interpolation.

///|
/// 2D Bicubic interpolator on a rectilinear grid `(xs, ys, z[iy][ix])` using separable Not-a-Knot cubic splines.
#derive(Debug)
pub struct BicubicInterpolator {
  ys : Array[Double]
  row_splines : Array[CubicSpline]
}

///|
pub fn BicubicInterpolator::new(
  xs : Array[Double],
  ys : Array[Double],
  z : Array[Array[Double]],
) -> BicubicInterpolator raise @numeric.NumericError {
  validate_sorted_xs(xs)
  validate_sorted_xs(ys)
  if z.length() != ys.length() {
    raise @numeric.InvalidDimension("BicubicInterpolator: z rows must equal ys length")
  }
  let row_splines : Array[CubicSpline] = []
  for r = 0; r < ys.length(); r = r + 1 {
    row_splines.push(CubicSpline::new(xs, z[r], bc=SplineBoundary::NotAKnot))
  }
  { ys: ys.copy(), row_splines }
}

///|
pub fn BicubicInterpolator::eval(
  self : BicubicInterpolator,
  x : Double,
  y : Double,
) -> Double raise @numeric.NumericError {
  let col_vals = Array::makei(self.row_splines.length(), fn(r) {
    self.row_splines[r].eval(x)
  })
  let col_spline = CubicSpline::new(self.ys, col_vals, bc=SplineBoundary::NotAKnot)
  col_spline.eval(y)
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
