///|
test "stats: Spearman, Multiple OLS, Mann-Whitney U, KS 2-sample, F-CDF, and KDE" {
  // Monotone nonlinear relation has Spearman rho == 1.0
  let xs = [1.0, 2.0, 3.0, 4.0, 5.0]
  let ys = [1.0, 8.0, 27.0, 64.0, 125.0]
  assert_true(@numeric.approx_eq(@stats.spearman_r(xs, ys), 1.0, atol=1.0e-12))

  // Multiple OLS: y = 1.0 + 2.0*x1 - 3.0*x2
  let xmat = @matrix.Matrix::from_rows([
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 2.0, 1.0],
    [1.0, 1.0, 2.0],
  ])
  let yvec = [1.0, 3.0, -2.0, 0.0, 2.0, -3.0]
  let res = @stats.ols(xmat, yvec)
  assert_true(
    @numeric.all_close(res.coefficients, [1.0, 2.0, -3.0], atol=1.0e-11),
  )
  assert_true(@numeric.approx_eq(res.r_squared, 1.0, atol=1.0e-11))

  // Mann-Whitney U & KS 2-sample detect separated distributions
  let a = [1.0, 1.2, 1.5, 1.8, 2.0, 2.1, 2.3, 2.5]
  let b = [10.0, 10.5, 11.0, 11.2, 11.5, 12.0, 12.2, 12.8]
  assert_true(@stats.mann_whitney_u(a, b).p_value < 0.005)
  let ks = @stats.ks_2samp(a, b)
  assert_true(@numeric.approx_eq(ks.statistic, 1.0, atol=1.0e-12))
  assert_true(ks.p_value < 0.005)

  // F-distribution CDF reference: F(1.0; d, d) == 0.5 by symmetry
  assert_true(
    @numeric.approx_eq(@stats.f_cdf(1.0, 5.0, 5.0), 0.5, atol=1.0e-12),
  )

  // KDE integrates to ~1.0 over wide range and matches direct Gaussian sum to < 1e-13
  let grid = @numeric.linspace(-5.0, 10.0, 301)
  let dens = @stats.kde_1d(a, grid, bandwidth=0.4)
  assert_true(@numeric.approx_eq(@numeric.trapz(dens, grid), 1.0, atol=0.02))
  let inv_bw = 1.0 / 0.4
  let norm = inv_bw /
    (a.length().to_double() * @numeric.SQRT_2 * @numeric.SQRT_PI)
  for gi = 0; gi < grid.length(); gi = gi + 1 {
    let x = grid[gi]
    let mut exact = 0.0
    for s in a {
      let z = (x - s) * inv_bw
      exact += @math.exp(-0.5 * z * z)
    }
    assert_true((dens[gi] - exact * norm).abs() < 1.0e-13)
  }
}

///|
test "kde_1d propagates NaN safely without corrupting grid bounds" {
  let d1 = @stats.kde_1d([0.0, 0.0 / 0.0, 1.0], [0.0, 0.5, 1.0], bandwidth=0.5)
  assert_eq(d1.length(), 3)
  assert_true(d1[0] != d1[0])
  let d2 = @stats.kde_1d([0.0, 1.0, 2.0], [0.0, 0.0 / 0.0, 2.0], bandwidth=0.5)
  assert_true(@numeric.is_finite(d2[0]))
  assert_true(d2[1] != d2[1])
  assert_true(@numeric.is_finite(d2[2]))
}

///|
test "kde_1d does not misclassify small-scale nonuniform grid as uniform" {
  let d = @stats.kde_1d([0.0, 0.0], [0.0, 1.0e-12, 4.0e-12], bandwidth=2.0e-12)
  // Exact density at x = 1e-12 with bw = 2e-12: exp(-0.125) / (2e-12 * sqrt(2*pi))
  let expected = @math.exp(-0.125) /
    (2.0e-12 * @numeric.SQRT_2 * @numeric.SQRT_PI)
  assert_true((d[1] - expected).abs() <= 1.0e-11 * expected)
}
