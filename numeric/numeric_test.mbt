///|
test "compensated summation vs naive summation" {
  let xs : Array[Double] = [1.0e16]
  for _i = 0; _i < 10000; _i = _i + 1 {
    xs.push(1.0)
  }
  xs.push(-1.0e16)
  let s = @numeric.neumaier_sum(xs)
  assert_true(@numeric.approx_eq(s, 10000.0, rtol=1.0e-12, atol=1.0e-12))
  assert_true(@numeric.approx_eq(@numeric.kahan_sum([0.1, 0.2, 0.3]), 0.6))
}

///|
test "log_sum_exp stability" {
  let xs = [1000.0, 1000.0, 1000.0]
  let v = @numeric.log_sum_exp(xs)
  assert_true(@numeric.approx_eq(v, 1000.0 + @math.ln(3.0), rtol=1.0e-12))
}

///|
test "linspace, trapz, gradient_1d" {
  let x = @numeric.linspace(0.0, @numeric.PI, 1001)
  let y = x.map(fn(t) { @math.sin(t) })
  let integral = @numeric.trapz(y, x)
  assert_true(@numeric.approx_eq(integral, 2.0, rtol=1.0e-5, atol=1.0e-5))
  let dy = @numeric.gradient_1d(y, x)
  assert_true(@numeric.approx_eq(dy[0], 1.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(dy[500], 0.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(dy[1000], -1.0, atol=1.0e-4))
}

///|
test "numerical_gradient and numerical_jacobian" {
  let g = @numeric.numerical_gradient(
    fn(v) { v[0] * v[0] + 3.0 * v[0] * v[1] + 2.0 * v[1] * v[1] },
    [2.0, -1.0],
  )
  assert_true(@numeric.approx_eq(g[0], 1.0, atol=1.0e-7))
  assert_true(@numeric.approx_eq(g[1], 2.0, atol=1.0e-7))
  let j = @numeric.numerical_jacobian(
    fn(v) { [v[0] * v[1], v[0] + 2.0 * v[1]] },
    [3.0, 4.0],
  )
  assert_true(@numeric.approx_eq(j[0][0], 4.0, atol=1.0e-7))
  assert_true(@numeric.approx_eq(j[0][1], 3.0, atol=1.0e-7))
  assert_true(@numeric.approx_eq(j[1][0], 1.0, atol=1.0e-7))
  assert_true(@numeric.approx_eq(j[1][1], 2.0, atol=1.0e-7))
}
