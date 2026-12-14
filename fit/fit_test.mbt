///|
test "Composable Gaussian + Lorentzian + Linear fit with tied expr parameters" {
  // Simulate an XPS spin-orbit doublet (Gaussian + Lorentzian) + linear background
  // where l_amplitude = 0.5 * g_amplitude and l_center = g_center + 3.0
  let x = @numeric.linspace(0.0, 20.0, 121)
  let y = x.map(fn(t) {
    @signal.gaussian(t, 40.0, 8.0, 1.0) +
    @signal.lorentzian(t, 20.0, 11.0, 0.8) +
    0.2 * t +
    1.5
  })
  let model = @fit.gaussian_model(prefix="g_") +
    @fit.lorentzian_model(prefix="l_") +
    @fit.linear_model(prefix="bg_")
  let params = @fit.Parameters::new()
  params.add("g_amplitude", 30.0, min=0.0)
  params.add("g_center", 7.6, min=5.0, max=10.0)
  params.add("g_sigma", 1.3, min=0.1)
  params.add("l_amplitude", 15.0, expr="0.5 * g_amplitude")
  params.add("l_center", 10.6, expr="g_center + 3.0")
  params.add("l_gamma", 1.0, min=0.1)
  params.add("bg_slope", 0.0)
  params.add("bg_intercept", 1.0)

  let res = @fit.fit(model, x, y, params, solver=@fit.FitMethod::LevenbergMarquardt)
  assert_true(res.converged)
  assert_eq(res.n_vary, 6) // 8 params - 2 expr-constrained = 6 free
  assert_true(@numeric.approx_eq(res.best_values["g_amplitude"], 40.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(res.best_values["g_center"], 8.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(res.best_values["l_amplitude"], 20.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(res.best_values["l_center"], 11.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(res.best_values["bg_slope"], 0.2, atol=1.0e-4))
  assert_true(@numeric.approx_eq(res.best_values["bg_intercept"], 1.5, atol=1.0e-4))
  assert_true(res.r_squared > 0.999999)

  // Component separation sums back to full model
  let comps = model.eval_components(x, res.best_values)
  assert_eq(comps.length(), 3)
  let reconstructed = Array::makei(x.length(), fn(i) {
    comps["g_gaussian"][i] + comps["l_lorentzian"][i] + comps["bg_linear"][i]
  })
  assert_true(@numeric.all_close(reconstructed, y, atol=1.0e-4))
}

///|
test "Complex EIS Randles circuit fitting and confidence intervals" {
  // Randles circuit: Z(w) = R_s + R_ct / (1 + i * w * R_ct * C_dl)
  // True: R_s = 12.0 Ohm, R_ct = 100.0 Ohm, C_dl = 1.0e-4 F
  let omegas = @numeric.logspace(0.0, 4.0, 30)
  let eval_randles = fn(
    ws : Array[Double],
    vals : Map[String, Double],
  ) -> Array[@complex.Complex] {
    let rs = vals["rs"]
    let rct = vals["rct"]
    let cdl = vals["cdl"]
    Array::makei(ws.length(), fn(i) {
      let denom = @complex.Complex::new(1.0, ws[i] * rct * cdl)
      @complex.Complex::from_real(rs) + @complex.Complex::from_real(rct) / denom
    })
  }
  let true_map : Map[String, Double] = { "rs": 12.0, "rct": 100.0, "cdl": 1.0e-4 }
  let z_clean = eval_randles(omegas, true_map)
  let params = @fit.Parameters::new()
  params.add("rs", 8.0, min=0.0)
  params.add("rct", 75.0, min=1.0)
  params.add("cdl", 5.0e-5, min=1.0e-9)

  let res = @fit.fit_complex(
    (ws, vals) => eval_randles(ws, vals),
    omegas,
    z_clean,
    params,
  )
  assert_true(res.converged)
  assert_true(@numeric.approx_eq(res.best_values["rs"], 12.0, rtol=1.0e-5))
  assert_true(@numeric.approx_eq(res.best_values["rct"], 100.0, rtol=1.0e-5))
  assert_true(@numeric.approx_eq(res.best_values["cdl"], 1.0e-4, rtol=1.0e-5))

  // With realistic impedance noise (+/- 0.2 Ohm), 95% CI brackets true R_ct = 100.0
  let z_noisy = Array::makei(z_clean.length(), fn(i) {
    let d = if i % 2 == 0 { 0.2 } else { -0.2 }
    z_clean[i] + @complex.Complex::new(d, -d)
  })
  let res_noisy = @fit.fit_complex(
    (ws, vals) => eval_randles(ws, vals),
    omegas,
    z_noisy,
    params,
  )
  assert_true(res_noisy.converged)
  let cis = @fit.confidence_intervals(res_noisy, level=0.95)
  let (lo, hi) = cis["rct"]
  assert_true(lo < 100.0 && 100.0 < hi)
}

///|
test "Multi-dataset simultaneous fit with shared decay constant and bootstrap" {
  let x = @numeric.linspace(0.0, 5.0, 26)
  // Two datasets sharing decay tau = 2.0, with different amplitudes a1 = 5.0, a2 = 12.0
  let y1 = x.map(fn(t) { 5.0 * @math.exp(-t / 2.0) })
  let y2 = x.map(fn(t) { 12.0 * @math.exp(-t / 2.0) })
  let m1 = @fit.custom_model("exp1", ["a1", "tau"], fn(xs, vals) {
    let a = vals["a1"]
    let tau = vals["tau"]
    xs.map(fn(t) { a * @math.exp(-t / tau) })
  })
  let m2 = @fit.custom_model("exp2", ["a2", "tau"], fn(xs, vals) {
    let a = vals["a2"]
    let tau = vals["tau"]
    xs.map(fn(t) { a * @math.exp(-t / tau) })
  })
  let params = @fit.Parameters::new()
  params.add("a1", 3.0, min=0.0)
  params.add("a2", 8.0, min=0.0)
  params.add("tau", 1.2, min=0.1)

  let res = @fit.fit_multi(
    [@fit.Dataset::new(m1, x, y1), @fit.Dataset::new(m2, x, y2)],
    params,
  )
  assert_true(res.converged)
  assert_true(@numeric.approx_eq(res.best_values["a1"], 5.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(res.best_values["a2"], 12.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(res.best_values["tau"], 2.0, atol=1.0e-5))

  // Bootstrap uncertainty on noisy linear data
  let xl = @numeric.linspace(0.0, 10.0, 21)
  let yl = Array::makei(21, fn(i) {
    let noise = if i % 2 == 0 { 0.1 } else { -0.1 }
    2.5 * xl[i] + 1.0 + noise
  })
  let lp = @fit.Parameters::new()
  lp.add("slope", 1.0)
  lp.add("intercept", 0.0)
  let bstats = @fit.bootstrap_uncertainty(
    @fit.linear_model(),
    xl,
    yl,
    lp,
    n_samples=30,
    seed=123UL,
  )
  assert_true((bstats["slope"].mean - 2.5).abs() < 0.05)
  assert_true(bstats["slope"].std_dev > 0.0)

  // MCMC posterior uncertainty on noisy linear data
  let mcmc = @fit.mcmc_uncertainty(
    @fit.linear_model(),
    xl,
    yl,
    lp,
    n_steps=800,
    burn_in=200,
    seed=77UL,
  )
  assert_true(mcmc.acceptance_rate > 0.1 && mcmc.acceptance_rate < 0.9)
  assert_true((mcmc.stats["slope"].mean - 2.5).abs() < 0.05)
  assert_true(mcmc.stats["slope"].std_dev > 0.0)
}

///|
test "fit: weighted r_squared is invariant to uniform weight scale & upper-bound FD safe" {
  let x = @numeric.linspace(0.0, 10.0, 41)
  let y = x.map(fn(t) { 2.5 * t + 1.0 + 0.01 * @math.sin(t) })
  let model = @fit.linear_model()
  let params = @fit.Parameters::new()
  params.add("slope", 1.0, min=0.0, max=5.0)
  params.add("intercept", 1.0, min=-5.0, max=1.0) // starts right on upper bound!
  let weights = Array::make(x.length(), 100.0)
  let res = @fit.fit(model, x, y, params, weights~)
  assert_true(res.converged)
  assert_true(res.r_squared > 0.999 && res.r_squared <= 1.0)
}

///|
test "fit: fit_residuals with weights and parameter scale" {
  let x = [0.0, 1.0, 2.0, 3.0, 4.0]
  let y = x.map(fn(t) { 100.0 + 0.005 * t })
  let params = @fit.Parameters::new()
  params.add("a", 80.0, scale=10.0)
  params.add("b", 0.001, scale=0.001)
  let weights = Array::make(x.length(), 10.0)
  let res = @fit.fit_residuals(
    fn(vals) {
      let a = vals.get("a").unwrap_or(0.0)
      let b = vals.get("b").unwrap_or(0.0)
      Array::makei(x.length(), fn(i) { a + b * x[i] - y[i] })
    },
    params,
    weights~,
    y_ref=y,
  )
  assert_true(res.converged)
  assert_true(@numeric.approx_eq(res.best_values["a"], 100.0, rtol=1.0e-6, atol=1.0e-6))
  assert_true(@numeric.approx_eq(res.best_values["b"], 0.005, rtol=1.0e-5, atol=1.0e-7))
  assert_true(res.r_squared > 0.9999)
}
