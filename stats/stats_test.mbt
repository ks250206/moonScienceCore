///|
test "Descriptive stats, distributions, linregress, PCA, and hypothesis tests" {
  // Normal CDF/PPF roundtrip: P(Z <= 1.959964) ~= 0.975
  assert_true(@numeric.approx_eq(@stats.normal_cdf(1.959963984540054), 0.975, atol=1.0e-7))
  assert_true(@numeric.approx_eq(@stats.normal_ppf(0.975), 1.959963984540054, atol=1.0e-7))

  // Linear regression y = 3*x + 2
  let xs = [1.0, 2.0, 3.0, 4.0, 5.0]
  let ys = xs.map(fn(t) { 3.0 * t + 2.0 })
  let lr = @stats.linregress(xs, ys)
  assert_true(@numeric.approx_eq(lr.slope, 3.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(lr.intercept, 2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(lr.r_value, 1.0, atol=1.0e-12))

  // PCA on collinear 2D points along y = 2x: 1st component explains 100% variance
  let data = @matrix.Matrix::from_rows([
    [-2.0, -4.0],
    [-1.0, -2.0],
    [0.0, 0.0],
    [1.0, 2.0],
    [2.0, 4.0],
  ])
  let p = @stats.pca(data, n_components=2)
  assert_true(@numeric.approx_eq(p.explained_variance_ratio[0], 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(p.explained_variance_ratio[1], 0.0, atol=1.0e-12))

  // Welch t-test detects clear difference between shifted groups
  let g1 = [1.0, 1.1, 0.9, 1.05, 0.95]
  let g2 = [5.0, 5.1, 4.9, 5.05, 4.95]
  let tt = @stats.ttest_ind(g1, g2)
  assert_true(tt.p_value < 1.0e-5)
}
