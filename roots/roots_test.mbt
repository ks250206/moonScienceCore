///|
test "Scalar root finders: bisect, brentq, newton, secant" {
  // Root of cos(x) - x = 0 (Dottie number ~= 0.7390851332151607)
  let f = fn(x : Double) { @math.cos(x) - x }
  let df = fn(x : Double) { -@math.sin(x) - 1.0 }
  let expected = 0.7390851332151607
  let r_bi = @roots.bisect(f, 0.0, 1.0)
  let r_br = @roots.brentq(f, 0.0, 1.0)
  let r_nw = @roots.newton(f, 0.5, df~)
  let r_sc = @roots.secant(f, 0.0, 1.0)
  assert_true(r_bi.converged && @numeric.approx_eq(r_bi.root, expected, atol=1.0e-11))
  assert_true(r_br.converged && @numeric.approx_eq(r_br.root, expected, atol=1.0e-11))
  assert_true(r_nw.converged && @numeric.approx_eq(r_nw.root, expected, atol=1.0e-12))
  assert_true(r_sc.converged && @numeric.approx_eq(r_sc.root, expected, atol=1.0e-11))
}

///|
test "Multivariate root finders: newton_system and broyden" {
  // Circle & hyperbola intersection: x^2 + y^2 - 4 = 0, x*y - 1 = 0
  // Exact positive solution near (1.9318516525781366, 0.5176380902050415)
  let sys = fn(v : Array[Double]) -> Array[Double] {
    [v[0] * v[0] + v[1] * v[1] - 4.0, v[0] * v[1] - 1.0]
  }
  let rn = @roots.newton_system(sys, [2.0, 0.5])
  assert_true(rn.converged)
  assert_true(rn.residual_norm < 1.0e-10)
  let rb = @roots.broyden(sys, [1.8, 0.6])
  assert_true(rb.converged)
  assert_true(rb.residual_norm < 1.0e-10)
  assert_true(@numeric.approx_eq(rn.x[0], rb.x[0], atol=1.0e-9))
}
