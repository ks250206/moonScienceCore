///|
test "bayes: GaussianProcess::fit_auto automatic LML hyperparameter optimization" {
  let x_tr = Array::makei(12, fn(i) { [i.to_double() * 0.5] })
  let y_tr = x_tr.map(fn(p) { 2.5 * @math.sin(p[0]) })
  let gp_bad = @bayes.GaussianProcess::fit(
    x_tr,
    y_tr,
    kernel=@bayes.Kernel::Matern52(0.05, 0.1),
    noise_var=1.0e-3,
  )
  let gp_auto = @bayes.GaussianProcess::fit_auto(
    x_tr,
    y_tr,
    family=@bayes.KernelFamily::Matern52Family,
    optimize_noise=true,
  )
  assert_true(gp_auto.log_marginal_likelihood > gp_bad.log_marginal_likelihood)
  let (mu, _) = gp_auto.predict_one([1.25])
  assert_true((mu - 2.5 * @math.sin(1.25)).abs() < 0.05)
}
