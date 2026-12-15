///|
test "Forward-mode Dual, Jacobian, Hessian, and Reverse-mode Tape exact agreement" {
  // f(x, y) = exp(x * y) + sin(x) * y^2
  let (fv, fg) = @autodiff.forward_gradient(
    fn(v) { (v[0] * v[1]).exp() + v[0].sin() * (v[1] * v[1]) },
    [1.2, -0.7],
  )
  let (rv, rg) = @autodiff.reverse_gradient(
    fn(t, v) {
      let xy = t.mul(v[0], v[1])
      let y2 = t.mul(v[1], v[1])
      t.add(t.exp(xy), t.mul(t.sin(v[0]), y2))
    },
    [1.2, -0.7],
  )
  assert_true(@numeric.approx_eq(fv, rv, rtol=1.0e-14))
  assert_true(@numeric.all_close(fg, rg, rtol=1.0e-13, atol=1.0e-13))

  // Exact analytical derivatives at (x, y) = (1.2, -0.7):
  // df/dx = y*exp(xy) + cos(x)*y^2
  // df/dy = x*exp(xy) + 2*y*sin(x)
  let x = 1.2
  let y = -0.7
  let dfdx = y * @math.exp(x * y) + @math.cos(x) * y * y
  let dfdy = x * @math.exp(x * y) + 2.0 * y * @math.sin(x)
  assert_true(@numeric.approx_eq(rg[0], dfdx, rtol=1.0e-13))
  assert_true(@numeric.approx_eq(rg[1], dfdy, rtol=1.0e-13))

  // Hessian of quadratic x^2 + 3*x*y + 4*y^2 is [[2, 3], [3, 8]]
  let h = @autodiff.hessian(
    fn(v) { v[0] * v[0] + (v[0] * v[1]).scale(3.0) + (v[1] * v[1]).scale(4.0) },
    [1.0, 2.0],
  )
  assert_true(@numeric.approx_eq(h.get(0, 0), 2.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(h.get(0, 1), 3.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(h.get(1, 0), 3.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(h.get(1, 1), 8.0, atol=1.0e-6))

  // Non-quadratic 3D Hessian check: f(x, y, z) = exp(x*y) + x*z^2
  let h3 = @autodiff.hessian(
    fn(v) { (v[0] * v[1]).exp() + v[0] * (v[2] * v[2]) },
    [0.5, -0.4, 1.3],
  )
  let e_xy = @math.exp(0.5 * -0.4)
  assert_true(@numeric.approx_eq(h3.get(0, 0), (-0.4) * (-0.4) * e_xy, atol=1.0e-5))
  assert_true(@numeric.approx_eq(h3.get(0, 1), (1.0 + 0.5 * -0.4) * e_xy, atol=1.0e-5))
  assert_true(@numeric.approx_eq(h3.get(1, 0), h3.get(0, 1), atol=1.0e-12))
  assert_true(@numeric.approx_eq(h3.get(0, 2), 2.0 * 1.3, atol=1.0e-5))
  assert_true(@numeric.approx_eq(h3.get(2, 0), 2.0 * 1.3, atol=1.0e-5))
  assert_true(@numeric.approx_eq(h3.get(2, 2), 2.0 * 0.5, atol=1.0e-5))
}
