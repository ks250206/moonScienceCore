///|
test "Simpson, Gauss-Legendre, adaptive Gauss-Kronrod quad, and dblquad" {
  // Integral of sin(x) on [0, pi] = 2.0
  let xs = @numeric.linspace(0.0, @numeric.PI, 101)
  let ys = xs.map(fn(t) { @math.sin(t) })
  assert_true(@numeric.approx_eq(@integrate.simpson(ys, xs), 2.0, atol=1.0e-6))
  assert_true(
    @numeric.approx_eq(
      @integrate.gauss_legendre(fn(x) { @math.sin(x) }, 0.0, @numeric.PI, n=10),
      2.0,
      atol=1.0e-13,
    ),
  )
  // Singular-like integrand: int_0^1 sqrt(x) dx = 2/3 via adaptive Gauss-Kronrod
  let q = @integrate.quad(fn(x) { x.sqrt() }, 0.0, 1.0, epsabs=1.0e-10, epsrel=1.0e-10)
  assert_true(q.converged)
  assert_true(@numeric.approx_eq(q.value, 2.0 / 3.0, atol=1.0e-9))

  // 2D integral int_0^1 int_0^2 x*y^2 dy dx = (1/2) * (8/3) = 4/3
  let q2 = @integrate.dblquad(fn(x, y) { x * y * y }, 0.0, 1.0, 0.0, 2.0, n=6)
  assert_true(@numeric.approx_eq(q2, 4.0 / 3.0, atol=1.0e-13))
}
