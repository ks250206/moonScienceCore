///|
test "SparseGaussianProcess matches full GaussianProcess when inducing_x == x" {
  let x_tr = [[0.0, 0.0], [0.5, 0.2], [1.0, 0.8], [1.5, 0.3], [2.0, 1.2], [2.5, 0.7]]
  let y_tr = x_tr.map(fn(p) { @math.sin(p[0]) + 0.5 * @math.cos(p[1]) })
  let x_test = [[0.25, 0.1], [1.2, 0.5], [2.1, 1.0], [3.0, 0.0]]
  let noise = 1.0e-3
  let kernels = [
    @bayes.Kernel::Rbf(1.1, 1.5),
    @bayes.Kernel::Matern32(0.9, 1.2),
    @bayes.Kernel::Matern52(1.0, 0.8),
  ]
  for kernel in kernels {
    let full_gp = @bayes.GaussianProcess::fit(
      x_tr,
      y_tr,
      kernel~,
      noise_var=noise,
    )
    let sparse_gp = @bayes.SparseGaussianProcess::fit(
      x_tr,
      y_tr,
      x_tr,
      kernel~,
      noise~,
    )
    let (full_mu, full_sd) = full_gp.predict(x_test)
    let (sp_mu, sp_sd) = sparse_gp.predict(x_test)
    for i = 0; i < x_test.length(); i = i + 1 {
      assert_true((full_mu[i] - sp_mu[i]).abs() < 1.0e-6)
      assert_true((full_sd[i] - sp_sd[i]).abs() < 1.0e-6)
      assert_true(sp_sd[i] >= 0.0)
    }
  }
}

///|
test "SparseGaussianProcess scales cleanly on N=600, M=30 via fit_kmeans" {
  let rng = @random.Rng::new(77UL)
  let n = 600
  let x_tr : Array[Array[Double]] = Array::makei(n, fn(_) {
    [rng.uniform() * 6.0 - 3.0, rng.uniform() * 4.0 - 2.0]
  })
  let f_true = fn(p : Array[Double]) -> Double {
    @math.sin(p[0]) + 0.5 * @math.cos(p[1])
  }
  let y_tr : Array[Double] = Array::makei(n, fn(i) {
    f_true(x_tr[i]) + rng.normal(std=0.02)
  })
  let sgp = @bayes.SparseGaussianProcess::fit_kmeans(
    x_tr,
    y_tr,
    30,
    kernel=@bayes.Kernel::Matern52(1.2, 1.0),
    noise=1.0e-3,
    seed=42UL,
  )
  assert_eq(sgp.n_train, 600)
  assert_eq(sgp.n_inducing, 30)
  assert_true(Show::to_string(sgp).contains("SparseGaussianProcess"))

  // Deterministic check for same seed
  let sgp2 = @bayes.SparseGaussianProcess::fit_kmeans(
    x_tr,
    y_tr,
    30,
    kernel=@bayes.Kernel::Matern52(1.2, 1.0),
    noise=1.0e-3,
    seed=42UL,
  )

  let test_pts = [[-2.0, -1.0], [-0.5, 0.5], [0.0, 0.0], [1.2, -0.8], [2.2, 1.1]]
  let mut rmse_acc = 0.0
  for pt in test_pts {
    let (mu, sd) = sgp.predict_one(pt)
    let (mu2, sd2) = sgp2.predict_one(pt)
    assert_true((mu - mu2).abs() < 1.0e-12)
    assert_true((sd - sd2).abs() < 1.0e-12)
    assert_true(sd >= 0.0 && sd < 0.3)
    let err = mu - f_true(pt)
    rmse_acc += err * err
  }
  let rmse = (rmse_acc / test_pts.length().to_double()).sqrt()
  assert_true(rmse < 0.08)
}

///|
test "SparseGaussianProcess validates invalid inputs" {
  let mut caught = false
  try {
    let _ = @bayes.SparseGaussianProcess::fit(
      [[0.0]],
      [1.0],
      [[0.0]],
      noise=0.0,
    )
  } catch {
    @numeric.OutOfRange(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    let _ = @bayes.SparseGaussianProcess::fit([[0.0]], [1.0], [])
  } catch {
    @numeric.InvalidDimension(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    let _ = @bayes.SparseGaussianProcess::fit_kmeans([[0.0]], [1.0], 0)
  } catch {
    @numeric.OutOfRange(_) => caught = true
    _ => ()
  }
  assert_true(caught)
}

///|
test "constrained_bo solves constrained quadratic subject to x0 + x1 <= 0.5" {
  // Unconstrained minimum is (1.0, 1.0) with value 0.0 (infeasible).
  // Constrained minimum on x0 + x1 <= 0.5 is (0.25, 0.25) with value 1.125.
  let obj = fn(x : Array[Double]) -> Double {
    (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 1.0) * (x[1] - 1.0)
  }
  let con = fn(x : Array[Double]) -> Double { x[0] + x[1] - 0.5 }
  let res = @bayes.constrained_bo(
    obj,
    [con],
    [(-1.0, 2.0), (-1.0, 2.0)],
    n_init=8,
    n_iter=25,
    minimize=true,
    seed=42UL,
  )
  assert_eq(res.xs.length(), 33)
  assert_eq(res.ys.length(), 33)
  assert_eq(res.constraints.length(), 33)
  assert_true(res.best_feasible)
  assert_true(con(res.best_x) <= 0.0)
  assert_true((res.best_y - 1.125).abs() < 0.15)
  assert_true(Show::to_string(res).contains("ConstrainedBoResult"))
}

///|
test "constrained_bo handles initially infeasible region and maximization" {
  // Small feasible disk around (0.2, 0.2) of radius 0.35 inside [-2, 2]^2
  let obj = fn(x : Array[Double]) -> Double {
    -((x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.2) * (x[1] - 0.2))
  }
  let con = fn(x : Array[Double]) -> Double {
    (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.2) * (x[1] - 0.2) - 0.35 * 0.35
  }
  let res = @bayes.constrained_bo(
    obj,
    [con],
    [(-2.0, 2.0), (-2.0, 2.0)],
    n_init=5,
    n_iter=25,
    minimize=false,
    seed=7UL,
  )
  assert_true(res.best_feasible)
  assert_true(con(res.best_x) <= 0.0)
  assert_true(res.best_y > -0.1)
}

///|
test "suggest_batch_kriging_believer proposes 4 distinct well-spread candidates" {
  let xs = [
    [-1.5, -1.5],
    [-1.0, 1.2],
    [0.0, 0.0],
    [1.2, -1.0],
    [1.5, 1.5],
    [0.5, 0.4],
  ]
  let ys = xs.map(fn(p) {
    (p[0] - 0.4) * (p[0] - 0.4) + (p[1] + 0.6) * (p[1] + 0.6)
  })
  let bounds = [(-2.0, 2.0), (-2.0, 2.0)]
  let batch = @bayes.suggest_batch_kriging_believer(
    xs,
    ys,
    bounds,
    4,
    minimize=true,
    xi=0.01,
    seed=42UL,
  )
  assert_eq(batch.length(), 4)
  for pt in batch {
    assert_eq(pt.length(), 2)
    assert_true(pt[0] >= -2.0 && pt[0] <= 2.0)
    assert_true(pt[1] >= -2.0 && pt[1] <= 2.0)
  }
  // Verify candidates are pairwise distinct and well-spread
  let mut min_pair_dist = 1.0 / 0.0
  for i = 0; i < batch.length(); i = i + 1 {
    for j = i + 1; j < batch.length(); j = j + 1 {
      let dx = batch[i][0] - batch[j][0]
      let dy = batch[i][1] - batch[j][1]
      let dist = (dx * dx + dy * dy).sqrt()
      if dist < min_pair_dist {
        min_pair_dist = dist
      }
    }
  }
  assert_true(min_pair_dist > 0.15)

  // Verify maximize mode works and respects bounds
  let batch_max = @bayes.suggest_batch_kriging_believer(
    xs,
    ys,
    bounds,
    3,
    minimize=false,
    seed=99UL,
  )
  assert_eq(batch_max.length(), 3)
  for pt in batch_max {
    assert_true(pt[0] >= -2.0 && pt[0] <= 2.0)
    assert_true(pt[1] >= -2.0 && pt[1] <= 2.0)
  }
}
