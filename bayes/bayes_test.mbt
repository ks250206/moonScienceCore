///|
test "Gaussian Process interpolation, Bayesian Optimization, TPE, and MCMC" {
  // GP regression on sin(x)
  let x_tr = [[0.0], [1.0], [2.0], [3.0], [4.0]]
  let y_tr = x_tr.map(fn(p) { @math.sin(p[0]) })
  let gp = @bayes.GaussianProcess::fit(x_tr, y_tr, kernel=@bayes.Kernel::Rbf(1.2, 1.0))
  let (mu, sd) = gp.predict_one([1.5])
  assert_true((mu - @math.sin(1.5)).abs() < 0.05)
  assert_true(sd >= 0.0 && sd < 0.2)

  // Bayesian Optimization finds minimum of (x - 0.7)^2 + (y + 0.3)^2
  let obj = fn(p : Array[Double]) {
    (p[0] - 0.7) * (p[0] - 0.7) + (p[1] + 0.3) * (p[1] + 0.3)
  }
  let bo = @bayes.bayesian_optimize(obj, [-2.0, -2.0], [2.0, 2.0], n_init=8, n_iter=20, seed=1UL)
  assert_true(bo.best_y < 0.05)

  // TPE finds minimum of same quadratic
  let tpe = @bayes.tpe_optimize(obj, [-2.0, -2.0], [2.0, 2.0], n_trials=80, seed=2UL)
  assert_true(tpe.best_y < 0.05)

  // MCMC samples N(3.0, 0.5^2)
  let chain = @bayes.metropolis_hastings(
    fn(v) { -0.5 * ((v[0] - 3.0) / 0.5) * ((v[0] - 3.0) / 0.5) },
    [0.0],
    [0.6],
    n_steps=2000,
    burn_in=400,
    seed=3UL,
  )
  assert_true((chain.means[0] - 3.0).abs() < 0.1)
  assert_true((chain.stds[0] - 0.5).abs() < 0.1)
}

///|
test "metropolis_hastings handles negative burn_in safely" {
  let chain = @bayes.metropolis_hastings(
    fn(x) { -0.5 * x[0] * x[0] },
    [0.0],
    [0.5],
    n_steps=20,
    burn_in=-5,
    seed=7UL,
  )
  assert_eq(chain.samples.length(), 20)
  for s in chain.samples {
    assert_eq(s.length(), 1)
  }
}
