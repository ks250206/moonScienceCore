///|
test "probability distributions: gamma, beta, weibull, lognormal, poisson, binomial" {
  // Gamma(k=2, theta=1): CDF(x) = 1 - (1 + x) * exp(-x)
  let gc = @stats.gamma_cdf(2.0, 2.0, scale=1.0)
  let exp_gc = 1.0 - 3.0 * @math.exp(-2.0)
  assert_true((gc - exp_gc).abs() < 1.0e-12)
  assert_true((@stats.gamma_ppf(gc, 2.0, scale=1.0) - 2.0).abs() < 1.0e-10)

  // Beta(2, 3): CDF(x) = 6x^2 - 8x^3 + 3x^4
  let bc = @stats.beta_cdf(0.4, 2.0, 3.0)
  let exp_bc = 6.0 * 0.16 - 8.0 * 0.064 + 3.0 * 0.0256
  assert_true((bc - exp_bc).abs() < 1.0e-12)
  assert_true((@stats.beta_ppf(bc, 2.0, 3.0) - 0.4).abs() < 1.0e-10)

  // Weibull(c=2, scale=3)
  let wc = @stats.weibull_cdf(3.0, 2.0, scale=3.0)
  assert_true((wc - (1.0 - @math.exp(-1.0))).abs() < 1.0e-12)
  assert_true((@stats.weibull_ppf(wc, 2.0, scale=3.0) - 3.0).abs() < 1.0e-12)

  // LogNormal(mu=0, sigma=0.5)
  let lc = @stats.lognormal_cdf(1.5, mu=0.0, sigma=0.5)
  assert_true(
    (@stats.lognormal_ppf(lc, mu=0.0, sigma=0.5) - 1.5).abs() < 1.0e-10,
  )

  // Poisson(lam=3.0): sum_{k=0}^2 PMF(k) == CDF(2)
  let psum = @stats.poisson_pmf(0, 3.0) +
    @stats.poisson_pmf(1, 3.0) +
    @stats.poisson_pmf(2, 3.0)
  assert_true((psum - @stats.poisson_cdf(2, 3.0)).abs() < 1.0e-12)

  // Binomial(n=5, p=0.3): sum_{k=0}^2 PMF(k) == CDF(2)
  let bsum = @stats.binomial_pmf(0, 5, 0.3) +
    @stats.binomial_pmf(1, 5, 0.3) +
    @stats.binomial_pmf(2, 5, 0.3)
  assert_true((bsum - @stats.binomial_cdf(2, 5, 0.3)).abs() < 1.0e-12)
}

///|
test "ridge, lasso, elastic_net, pls_regression, kmeans, dbscan, gmm" {
  // Linear regression with 3 features where feature 2 is irrelevant: y = 1 + 2*x0 - 3*x1
  let rows : Array[Array[Double]] = []
  let ys : Array[Double] = []
  for i = 0; i < 30; i = i + 1 {
    let x0 = i.to_double() * 0.2 - 3.0
    let x1 = @math.sin(i.to_double() * 0.7)
    let x2 = @math.cos(i.to_double() * 1.3)
    rows.push([x0, x1, x2])
    ys.push(1.0 + 2.0 * x0 - 3.0 * x1)
  }
  let xmat = @matrix.Matrix::from_rows(rows)
  let r_res = @stats.ridge(xmat, ys, 1.0e-6)
  assert_true(r_res.r_squared > 0.9999)
  assert_true((r_res.coefficients[0] - 2.0).abs() < 1.0e-3)
  assert_true((r_res.coefficients[1] + 3.0).abs() < 1.0e-3)
  assert_true(r_res.coefficients[2].abs() < 1.0e-3)

  let l_res = @stats.lasso(xmat, ys, 0.05)
  assert_true(l_res.r_squared > 0.99)
  assert_true(l_res.coefficients[2].abs() < 1.0e-3)

  let en_res = @stats.elastic_net(xmat, ys, 0.02, l1_ratio=0.5)
  assert_true(en_res.r_squared > 0.99)

  let pls = @stats.pls_regression(xmat, ys, 2)
  assert_true(pls.r_squared > 0.999)

  // Clustering on two well-separated 2D Gaussian-like clusters + 1 outlier
  let pts : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.2, 0.1],
    [-0.1, 0.2],
    [0.1, -0.2],
    [-0.2, -0.1],
    [10.0, 10.0],
    [10.2, 9.9],
    [9.8, 10.1],
    [10.1, 10.2],
    [9.9, 9.8],
  ]
  let km = @stats.kmeans(pts, 2, seed=7UL)
  assert_true(km.labels[0] == km.labels[1] && km.labels[0] != km.labels[5])
  assert_true(km.inertia < 1.0)

  let pts_noisy = pts.copy()
  pts_noisy.push([50.0, -50.0])
  let db = @stats.dbscan(pts_noisy, 0.6, min_samples=3)
  assert_true(db[0] >= 0 && db[5] >= 0 && db[0] != db[5])
  assert_eq(db[10], -1)

  let gmm = @stats.gmm_fit(pts, 2, seed=7UL)
  assert_true(gmm.converged)
  assert_true(gmm.labels[0] == gmm.labels[1] && gmm.labels[0] != gmm.labels[5])

  // Verify predict / score_samples helpers across Ridge, PLS, KMeans, GMM
  let pred_r = r_res.predict(xmat)
  let pred_pls = pls.predict(xmat)
  assert_true((pred_r[0] - ys[0]).abs() < 1.0e-3)
  assert_true((pred_pls[0] - ys[0]).abs() < 0.2)
  let km_p = km.predict([[0.05, 0.05], [10.05, 9.95]])
  assert_true(km_p[0] != km_p[1])
  let gmm_p = gmm.predict([[0.05, 0.05], [10.05, 9.95]])
  assert_true(gmm_p[0] != gmm_p[1])
  let gmm_sc = gmm.score_samples([[0.05, 0.05], [50.0, 50.0]])
  assert_true(gmm_sc[0] > gmm_sc[1])

  // Verify Hamerly KMeans exactness on 4 clusters in 3D (n = 80, k = 4) + k = 1 edge case
  let pts3d : Array[Array[Double]] = []
  let centers = [
    [0.0, 0.0, 0.0],
    [8.0, 0.0, 0.0],
    [0.0, 8.0, 0.0],
    [0.0, 0.0, 8.0],
  ]
  for c = 0; c < 4; c = c + 1 {
    for i = 0; i < 20; i = i + 1 {
      let fi = i.to_double() * 0.05
      pts3d.push([
        centers[c][0] + @math.sin(fi) * 0.3,
        centers[c][1] + @math.cos(fi) * 0.3,
        centers[c][2] + (fi - 0.5) * 0.2,
      ])
    }
  }
  let km4 = @stats.kmeans(pts3d, 4, seed=11UL)
  assert_true(km4.inertia < 15.0)
  for c = 0; c < 4; c = c + 1 {
    let lbl = km4.labels[c * 20]
    for i = 1; i < 20; i = i + 1 {
      assert_eq(km4.labels[c * 20 + i], lbl)
    }
  }
  let km1 = @stats.kmeans(pts3d, 1, seed=11UL)
  assert_eq(km1.centroids.length(), 1)
  assert_eq(km1.labels[0], 0)
}
