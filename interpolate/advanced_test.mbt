///|
test "interpolate: 2D Bicubic and N-D scattered RBF interpolation + error paths" {
  // Bicubic reproduces exact bicubic polynomial f(x, y) = x^3 + 2*x*y^2 - y^3 + 1
  let xs = [0.0, 1.0, 2.0, 3.0, 4.0]
  let ys = [0.0, 1.0, 2.0, 3.0, 4.0]
  let f = fn(x : Double, y : Double) { x * x * x + 2.0 * x * y * y - y * y * y + 1.0 }
  let z = ys.map(fn(y) { xs.map(fn(x) { f(x, y) }) })
  let bic = @interpolate.BicubicInterpolator::new(xs, ys, z)
  assert_true(@numeric.approx_eq(bic.eval(1.4, 2.7), f(1.4, 2.7), atol=1.0e-10))

  // Scattered 2D RBF ThinPlateSpline with linear trend: exact on affine planes & smooth surfaces
  let pts = [
    [0.0, 0.0], [1.0, 0.0], [2.0, 0.0],
    [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
    [0.0, 2.0], [1.0, 2.0], [2.0, 2.0],
  ]
  let lin_vals = pts.map(fn(p) { 2.0 * p[0] + 3.0 * p[1] + 1.0 })
  let rbf_lin = @interpolate.RbfInterpolator::new(pts, lin_vals, kernel=@interpolate.RbfKernel::ThinPlateSpline)
  assert_true(@numeric.approx_eq(rbf_lin.eval([0.5, 1.3]), 2.0 * 0.5 + 3.0 * 1.3 + 1.0, atol=1.0e-11))
  let pts5 : Array[Array[Double]] = []
  for ix = 0; ix < 5; ix = ix + 1 {
    for iy = 0; iy < 5; iy = iy + 1 {
      pts5.push([ix.to_double() * 0.5, iy.to_double() * 0.5])
    }
  }
  let vals5 = pts5.map(fn(p) { p[0] * p[0] + p[1] * p[1] })
  let rbf = @interpolate.RbfInterpolator::new(pts5, vals5, kernel=@interpolate.RbfKernel::Multiquadric(1.5))
  assert_true(@numeric.approx_eq(rbf.eval([1.0, 1.0]), 2.0, atol=1.0e-9))
  assert_true((rbf.eval([0.75, 0.75]) - 1.125).abs() < 0.02)

  // Error path: unsorted x raises InvalidInput
  let bad = try {
    ignore(@interpolate.CubicSpline::new([0.0, 2.0, 1.0], [0.0, 1.0, 2.0]))
    false
  } catch {
    @numeric.InvalidInput(_) => true
    _ => false
  }
  assert_true(bad)
}
