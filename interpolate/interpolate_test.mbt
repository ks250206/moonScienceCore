///|
test "CubicSpline NotAKnot reproduces exact cubic polynomial + derivative + integral" {
  let xs = [0.0, 1.0, 2.5, 4.0, 5.0]
  // Exact cubic f(x) = x^3 - 2*x^2 + 3*x - 1
  let f = fn(x : Double) { x * x * x - 2.0 * x * x + 3.0 * x - 1.0 }
  let df = fn(x : Double) { 3.0 * x * x - 4.0 * x + 3.0 }
  let ys = xs.map(f)
  let sp = @interpolate.CubicSpline::new(xs, ys, bc=@interpolate.SplineBoundary::NotAKnot)
  for q in [0.3, 1.7, 3.2, 4.8] {
    assert_true(@numeric.approx_eq(sp.eval(q), f(q), atol=1.0e-11))
    assert_true(@numeric.approx_eq(sp.deriv(q), df(q), atol=1.0e-11))
  }
  // Exact integral from 0 to 4: [x^4/4 - 2x^3/3 + 3x^2/2 - x]_0^4 = 64 - 128/3 + 24 - 4 = 124/3
  assert_true(@numeric.approx_eq(sp.integrate(0.0, 4.0), 124.0 / 3.0, atol=1.0e-11))
}

///|
test "PCHIP preserves monotonicity without overshoot on step data & Bilinear 2D" {
  let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  let ys = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
  let pchip = @interpolate.PchipInterpolator::new(xs, ys)
  let qs = @numeric.linspace(0.0, 5.0, 51)
  let vals = pchip.eval_array(qs)
  for i = 0; i < vals.length(); i = i + 1 {
    assert_true(vals[i] >= -1.0e-12 && vals[i] <= 1.0 + 1.0e-12)
    if i > 0 {
      assert_true(vals[i] >= vals[i - 1] - 1.0e-12)
    }
  }
  // Bilinear on z(x, y) = 2*x + 3*y + x*y (exact!)
  let bx = [0.0, 2.0, 4.0]
  let by = [0.0, 1.0, 3.0]
  let bz = by.map(fn(y) { bx.map(fn(x) { 2.0 * x + 3.0 * y + x * y }) })
  let bi = @interpolate.BilinearInterpolator::new(bx, by, bz)
  assert_true(@numeric.approx_eq(bi.eval(1.5, 2.2), 2.0 * 1.5 + 3.0 * 2.2 + 1.5 * 2.2, atol=1.0e-12))
}

///|
test "interpolate: bspline_basis_row partition of unity & bspline_basis_matrix" {
  let us = [0.0, 0.1, 0.25, 0.5, 0.73, 1.0]
  let mat = @interpolate.bspline_basis_matrix(us, 8, degree=3)
  assert_eq(mat.rows(), us.length())
  assert_eq(mat.cols(), 8)
  for i = 0; i < us.length(); i = i + 1 {
    let mut sum = 0.0
    for j = 0; j < 8; j = j + 1 {
      let v = mat.get(i, j)
      assert_true(v >= -1.0e-14)
      sum += v
    }
    assert_true(@numeric.approx_eq(sum, 1.0, atol=1.0e-12))
  }
  // Clamped endpoints: B_0(0) == 1, B_{m-1}(1) == 1
  assert_true(@numeric.approx_eq(mat.get(0, 0), 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(mat.get(us.length() - 1, 7), 1.0, atol=1.0e-12))
}
