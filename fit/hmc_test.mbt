///|
fn sample_mean_and_cov(
  samples : Array[Array[Double]],
) -> (Array[Double], @matrix.Matrix) raise @numeric.NumericError {
  let n = samples.length()
  let d = samples[0].length()
  let mean = Array::make(d, 0.0)
  for s in samples {
    for i = 0; i < d; i = i + 1 {
      mean[i] = mean[i] + s[i]
    }
  }
  for i = 0; i < d; i = i + 1 {
    mean[i] = mean[i] / n.to_double()
  }
  let cov = @matrix.Matrix::zeros(d, d)
  for s in samples {
    for i = 0; i < d; i = i + 1 {
      for j = 0; j < d; j = j + 1 {
        cov.set_in_place(
          i,
          j,
          cov.get(i, j) + (s[i] - mean[i]) * (s[j] - mean[j]),
        )
      }
    }
  }
  for i = 0; i < d; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      cov.set_in_place(i, j, cov.get(i, j) / (n - 1).to_double())
    }
  }
  (mean, cov)
}

///|
test "fit::hmc_sample and nuts_sample recover correlated 3D multivariate Gaussian" {
  let true_mean = [1.0, -2.0, 0.5]
  let true_cov = @matrix.Matrix::from_rows([
    [1.5, 0.6, -0.3],
    [0.6, 1.2, 0.4],
    [-0.3, 0.4, 0.9],
  ])
  let precision = @linalg.inv(true_cov)
  let log_prob_and_grad = fn(
    x : Array[Double],
  ) -> (Double, Array[Double]) raise @numeric.NumericError {
    let diff = [
      x[0] - true_mean[0],
      x[1] - true_mean[1],
      x[2] - true_mean[2],
    ]
    let p_diff = precision.mat_vec(diff)
    let mut quad = 0.0
    for i = 0; i < 3; i = i + 1 {
      quad += diff[i] * p_diff[i]
    }
    let lp = -0.5 * quad
    let grad = [-p_diff[0], -p_diff[1], -p_diff[2]]
    (lp, grad)
  }

  // Test HMC with dual-averaging step-size adaptation
  let hmc = @fit.hmc_sample(
    log_prob_and_grad,
    [0.0, 0.0, 0.0],
    n_samples=2000,
    n_warmup=400,
    step_size=0.1,
    n_leapfrog=12,
    adapt_step_size=true,
    seed=42UL,
  )
  assert_eq(hmc.samples.length(), 2000)
  assert_eq(hmc.log_probs.length(), 2000)
  assert_eq(hmc.n_divergences, 0)
  assert_true(hmc.accept_rate > 0.45 && hmc.accept_rate <= 1.0)
  assert_true(hmc.step_size > 0.0)
  let (hmc_mean, hmc_cov) = sample_mean_and_cov(hmc.samples)
  for i = 0; i < 3; i = i + 1 {
    assert_true((hmc_mean[i] - true_mean[i]).abs() < 0.15)
    for j = 0; j < 3; j = j + 1 {
      assert_true((hmc_cov.get(i, j) - true_cov.get(i, j)).abs() < 0.25)
    }
  }

  // Test NUTS (Hoffman-Gelman Algorithm 6) with dual averaging
  let nuts = @fit.nuts_sample(
    log_prob_and_grad,
    [0.0, 0.0, 0.0],
    n_samples=1200,
    n_warmup=400,
    init_step_size=0.1,
    max_tree_depth=8,
    target_accept=0.8,
    seed=99UL,
  )
  assert_eq(nuts.samples.length(), 1200)
  assert_eq(nuts.log_probs.length(), 1200)
  assert_eq(nuts.n_divergences, 0)
  assert_true(nuts.accept_rate > 0.65 && nuts.accept_rate < 0.95)
  assert_true(nuts.step_size > 0.0)
  let (nuts_mean, nuts_cov) = sample_mean_and_cov(nuts.samples)
  for i = 0; i < 3; i = i + 1 {
    assert_true((nuts_mean[i] - true_mean[i]).abs() < 0.12)
    for j = 0; j < 3; j = j + 1 {
      assert_true((nuts_cov.get(i, j) - true_cov.get(i, j)).abs() < 0.22)
    }
  }
}
