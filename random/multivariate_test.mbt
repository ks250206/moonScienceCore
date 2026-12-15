///|
test "random::Rng::mvnormal and mvnormal_from_chol recover mean and covariance" {
  let mean = [1.5, -2.0, 0.5]
  let cov = @matrix.Matrix::from_rows([
    [2.0, 0.8, -0.4],
    [0.8, 1.5, 0.3],
    [-0.4, 0.3, 1.0],
  ])
  let chol = @linalg.cholesky(cov)
  let rng1 = @random.Rng::new(101UL)
  let rng2 = @random.Rng::new(101UL)
  // Exact parity between mvnormal and mvnormal_from_chol
  let s1 = rng1.mvnormal(mean, cov)
  let s2 = rng2.mvnormal_from_chol(mean, chol.l)
  for i = 0; i < 3; i = i + 1 {
    assert_true(@numeric.approx_eq(s1[i], s2[i], atol=1.0e-12))
  }
  // Monte Carlo mean & covariance check
  let n = 8000
  let sum = [0.0, 0.0, 0.0]
  let samples : Array[Array[Double]] = []
  for _i = 0; _i < n; _i = _i + 1 {
    let x = rng2.mvnormal_from_chol(mean, chol.l)
    samples.push(x)
    for k = 0; k < 3; k = k + 1 {
      sum[k] = sum[k] + x[k]
    }
  }
  let est_mean = [
    sum[0] / n.to_double(),
    sum[1] / n.to_double(),
    sum[2] / n.to_double(),
  ]
  for k = 0; k < 3; k = k + 1 {
    assert_true((est_mean[k] - mean[k]).abs() < 0.08)
  }
  let est_cov = @matrix.Matrix::zeros(3, 3)
  for x in samples {
    for i = 0; i < 3; i = i + 1 {
      for j = 0; j < 3; j = j + 1 {
        let prev = est_cov.get(i, j)
        est_cov.set_in_place(i, j, prev + (x[i] - est_mean[i]) * (x[j] - est_mean[j]))
      }
    }
  }
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      let c_ij = est_cov.get(i, j) / (n - 1).to_double()
      assert_true((c_ij - cov.get(i, j)).abs() < 0.12)
    }
  }
}

///|
test "random::Rng::dirichlet simplex constraint and moments" {
  let rng = @random.Rng::new(202UL)
  let alpha = [2.0, 5.0, 3.0]
  let alpha_sum = 10.0
  let n = 6000
  let sums = [0.0, 0.0, 0.0]
  for _i = 0; _i < n; _i = _i + 1 {
    let x = rng.dirichlet(alpha)
    assert_eq(x.length(), 3)
    let mut s = 0.0
    for k = 0; k < 3; k = k + 1 {
      assert_true(x[k] >= 0.0 && x[k] <= 1.0)
      s += x[k]
      sums[k] = sums[k] + x[k]
    }
    assert_true(@numeric.approx_eq(s, 1.0, atol=1.0e-12))
  }
  for k = 0; k < 3; k = k + 1 {
    let expected = alpha[k] / alpha_sum
    assert_true((sums[k] / n.to_double() - expected).abs() < 0.02)
  }
}

///|
test "random::Rng::wishart Bartlett decomposition moments and SPD" {
  let rng = @random.Rng::new(303UL)
  let scale = @matrix.Matrix::from_rows([
    [1.5, 0.4],
    [0.4, 2.0],
  ])
  let df = 7.0
  let n = 4000
  let acc = @matrix.Matrix::zeros(2, 2)
  for _i = 0; _i < n; _i = _i + 1 {
    let w = rng.wishart(df, scale)
    assert_true(w.is_symmetric(atol=1.0e-12))
    // Every Wishart draw must be positive definite
    let det = w.get(0, 0) * w.get(1, 1) - w.get(0, 1) * w.get(1, 0)
    assert_true(w.get(0, 0) > 0.0 && det > 0.0)
    for r = 0; r < 2; r = r + 1 {
      for c = 0; c < 2; c = c + 1 {
        acc.set_in_place(r, c, acc.get(r, c) + w.get(r, c))
      }
    }
  }
  // E[W] = df * scale
  for r = 0; r < 2; r = r + 1 {
    for c = 0; c < 2; c = c + 1 {
      let est = acc.get(r, c) / n.to_double()
      let expected = df * scale.get(r, c)
      assert_true((est - expected).abs() < 0.4)
    }
  }
}
