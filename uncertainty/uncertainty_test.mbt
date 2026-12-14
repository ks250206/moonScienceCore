///|
test "UFloat, correlated propagation, Monte Carlo, and Sobol sensitivity" {
  // Ohm's law R = V / I with V = 10 +/- 0.1, I = 2 +/- 0.05
  let v = @uncertainty.UFloat::new(10.0, 0.1)
  let curr = @uncertainty.UFloat::new(2.0, 0.05)
  let r = v / curr
  assert_true(@numeric.approx_eq(r.nominal, 5.0))
  // Relative std: sqrt((0.1/10)^2 + (0.05/2)^2) * 5 = sqrt(0.0001 + 0.000625) * 5 ~= 0.134629
  assert_true(@numeric.approx_eq(r.std_dev, 0.1346291201783626, rtol=1.0e-6))

  // Monte Carlo matches analytical propagation closely
  let mc = @uncertainty.monte_carlo_propagate(
    fn(p) { p[0] / p[1] },
    [10.0, 2.0],
    [0.1, 0.05],
    n_samples=3000,
    seed=7UL,
  )
  assert_true((mc.mean - 5.0).abs() < 0.02)
  assert_true((mc.std_dev - r.std_dev).abs() < 0.015)

  // Sobol sensitivity on additive model f(x, y) = 3*x + 1*y on [0, 1]^2
  // Exact variances: Var(3x) = 9/12, Var(y) = 1/12 => S_x = 0.9, S_y = 0.1
  let sob = @uncertainty.sobol_sensitivity(
    fn(p) { 3.0 * p[0] + p[1] },
    [0.0, 0.0],
    [1.0, 1.0],
    n_base=512,
    seed=11UL,
  )
  assert_true((sob.first_order[0] - 0.9).abs() < 0.08)
  assert_true((sob.first_order[1] - 0.1).abs() < 0.08)
  assert_true((sob.total_order[0] - 0.9).abs() < 0.08)
}
