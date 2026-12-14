///|
test "fit: Doniach-Sunjic, Step, PowerLaw models + Autodiff exact Jacobian fit" {
  // Fit exponential decay y = a * exp(-b * x) + c with exact forward-mode @autodiff Jacobian
  let xs = @numeric.linspace(0.0, 4.0, 25)
  let ys = xs.map(fn(t) { 3.0 * @math.exp(-1.5 * t) + 0.4 })
  let params = @fit.Parameters::new()
  params.add("a", 1.5, min=0.0)
  params.add("b", 0.5, min=0.0)
  params.add("c", 0.0)
  let res_ad = @fit.fit_with_autodiff(
    fn(x_arr, p) {
      x_arr.map(fn(xi) { p[0] * (-p[1].scale(xi)).exp() + p[2] })
    },
    xs,
    ys,
    params,
  )
  assert_true(res_ad.converged)
  assert_true(@numeric.approx_eq(res_ad.best_values["a"], 3.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(res_ad.best_values["b"], 1.5, atol=1.0e-6))
  assert_true(@numeric.approx_eq(res_ad.best_values["c"], 0.4, atol=1.0e-6))

  // Doniach-Sunjic asymmetric peak + Step model composition
  let e_grid = @numeric.linspace(-5.0, 5.0, 81)
  let ds_mod = @fit.doniach_sunjic_model(prefix="ds_") + @fit.step_model(prefix="st_")
  let p_ds = @fit.Parameters::new()
  p_ds.add("ds_amplitude", 10.0, min=0.0)
  p_ds.add("ds_center", 0.0)
  p_ds.add("ds_gamma", 0.6, min=0.05)
  p_ds.add("ds_alpha", 0.2, min=0.0, max=0.8)
  p_ds.add("st_amplitude", 2.0)
  p_ds.add("st_center", 0.0)
  p_ds.add("st_sigma", 0.5, min=0.05)
  let vals_ds = p_ds.resolve([], [])
  let y_ds = ds_mod.eval(e_grid, vals_ds)
  assert_eq(y_ds.length(), 81)
}

///|
test "fit: Profile-likelihood CIs and Goodman-Weare Ensemble MCMC" {
  let x = @numeric.linspace(0.0, 10.0, 21)
  let y = Array::makei(21, fn(i) {
    let noise = if i % 2 == 0 { 0.15 } else { -0.15 }
    2.0 * x[i] + 1.0 + noise
  })
  let params = @fit.Parameters::new()
  params.add("slope", 1.5)
  params.add("intercept", 0.5)
  let prof_ci = @fit.profile_confidence_intervals(@fit.linear_model(), x, y, params, level=0.95)
  let (slo, shi) = prof_ci["slope"]
  assert_true(slo < 2.0 && 2.0 < shi)

  let emcee = @fit.ensemble_mcmc(
    @fit.linear_model(),
    x,
    y,
    params,
    n_walkers=10,
    n_steps=200,
    burn_in=60,
    seed=99UL,
  )
  assert_true(emcee.acceptance_rate > 0.1)
  assert_true((emcee.stats["slope"].mean - 2.0).abs() < 0.08)
  assert_true(emcee.stats["slope"].std_dev > 0.0)
}
