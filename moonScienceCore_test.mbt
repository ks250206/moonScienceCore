///|
test "end-to-end scientific workflow: baseline -> smooth -> peak detect -> Voigt doublet fit" {
  // Simulate a 2-peak experimental spectrum on a smooth background
  let x = @numeric.linspace(280.0, 294.0, 141)
  let raw = Array::make(x.length(), 0.0)
  for i = 0; i < x.length(); i = i + 1 {
    let e = x[i]
    let bg = 12.0 + 0.4 * (e - 280.0)
    let p1 = @signal.voigt(e, 120.0, 284.8, 0.45, 0.25)
    let p2 = @signal.voigt(e, 60.0, 288.4, 0.45, 0.25)
    raw[i] = bg + p1 + p2
  }
  // 1. Estimate & subtract smooth baseline with ALS
  let bl = @signal.baseline_als(raw, lam=1.0e5, p=0.005)
  assert_true(bl.converged)
  // 2. Smooth with Savitzky-Golay
  let smooth = @signal.savgol_filter(bl.corrected, 7, 2)
  // 3. Automatically detect the two peaks
  let peaks = @signal.find_peaks(smooth, prominence=5.0, distance=15)
  assert_eq(peaks.length(), 2)
  let c1_guess = x[peaks[0].index]
  let c2_guess = x[peaks[1].index]
  assert_true((c1_guess - 284.8).abs() < 0.25)
  assert_true((c2_guess - 288.4).abs() < 0.25)
  // 4. Fit raw spectrum with composite Voigt + Voigt + Linear model
  let model = @fit.voigt_model(prefix="p1_") +
    @fit.voigt_model(prefix="p2_") +
    @fit.linear_model(prefix="bg_")
  let params = @fit.Parameters::new()
  params.add("p1_amplitude", 100.0, min=0.0)
  params.add("p1_center", c1_guess, min=282.0, max=287.0)
  params.add("p1_sigma", 0.5, min=0.05)
  params.add("p1_gamma", 0.3, min=0.05)
  params.add("p2_amplitude", 50.0, min=0.0)
  params.add("p2_center", c2_guess, min=286.0, max=291.0)
  params.add("p2_sigma", 0.5, expr="p1_sigma")
  params.add("p2_gamma", 0.3, expr="p1_gamma")
  params.add("bg_slope", 0.0)
  params.add("bg_intercept", 0.0)
  let res = @fit.fit(model, x, raw, params)
  assert_true(res.converged)
  assert_true(@numeric.approx_eq(res.best_values["p1_center"], 284.8, atol=1.0e-3))
  assert_true(@numeric.approx_eq(res.best_values["p2_center"], 288.4, atol=1.0e-3))
  assert_true(@numeric.approx_eq(res.best_values["p1_amplitude"], 120.0, atol=0.1))
  assert_true(@numeric.approx_eq(res.best_values["p2_amplitude"], 60.0, atol=0.1))
  assert_true(res.r_squared > 0.99999)
}

///|
test "cross-package smoke test: Layer 1 + Layer 2 integration" {
  assert_eq(@moonScienceCore.version(), "0.2.0")
  // Quaternion rotation preserves vector norm & matches Mat3
  let q = @geometry.Quaternion::from_axis_angle(
    @vector.Vec3::new(1.0, 1.0, 1.0),
    @numeric.PI / 3.0,
  )
  let r3 = q.to_rotation_matrix()
  let det_r = @linalg.det(r3.to_matrix())
  assert_true(@numeric.approx_eq(det_r, 1.0, atol=1.0e-12))
  // Special + Complex + FFT consistency
  let z = @complex.Complex::new(0.5, 0.5)
  assert_true(@special.wofz(z).is_finite())
  let sig = [@complex.Complex::one(), @complex.Complex::zero(), @complex.Complex::zero(), @complex.Complex::zero()]
  let spec = @fft.fft(sig)
  assert_eq(spec.length(), 4)
  assert_true(spec[2].approx_eq(@complex.Complex::one()))
  // Optimize smoke
  let opt = @optimize.bfgs(
    fn(v) { (v[0] - 3.0) * (v[0] - 3.0) + (v[1] + 2.0) * (v[1] + 2.0) },
    [0.0, 0.0],
  )
  assert_true(opt.converged)
  assert_true(@numeric.approx_eq(opt.x[0], 3.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(opt.x[1], -2.0, atol=1.0e-6))
  // Matrix shape check
  let m = @matrix.Matrix::identity(3)
  assert_eq(m.shape(), (3, 3))
}

///|
test "full-stack Phases 3-6 smoke test across all 26 packages" {
  // Phase 3: units, random, interpolate, roots, integrate, spatial
  assert_true(@numeric.approx_eq(@units.angstroms(10.0).in_unit(@units.nanometers(1.0)), 1.0))
  let rng = @random.Rng::new(7UL)
  assert_true(rng.uniform() >= 0.0)
  let sp = @interpolate.PchipInterpolator::new([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
  assert_true(sp.eval(1.5) > 1.0 && sp.eval(1.5) < 4.0)
  assert_true(@roots.brentq(fn(x) { x * x - 2.0 }, 0.0, 2.0).converged)
  assert_true(@numeric.approx_eq(@integrate.quad(fn(x) { x * x }, 0.0, 1.0).value, 1.0 / 3.0, atol=1.0e-9))
  let kd = @spatial.KdTree::new([[0.1, 0.1], [0.9, 0.1]], boxsize=@spatial.BoxSize::Uniform(1.0))
  assert_true(@numeric.approx_eq(kd.knn([0.1, 0.1], 2)[1].distance, 0.2, atol=1.0e-12))

  // Phase 4: stats, autodiff, uncertainty, bayes
  assert_true(@numeric.approx_eq(@stats.mean([1.0, 2.0, 3.0]), 2.0))
  let (_, dg) = @autodiff.forward_diff(fn(x) { x * x * x }, 2.0)
  assert_true(@numeric.approx_eq(dg, 12.0))
  let uf = @uncertainty.UFloat::new(4.0, 0.1).sqrt()
  assert_true(@numeric.approx_eq(uf.nominal, 2.0))
  let gp = @bayes.GaussianProcess::fit([[0.0], [1.0]], [0.0, 1.0])
  assert_true(@numeric.is_finite(gp.log_marginal_likelihood))

  // Phase 5: sparse, ode, mesh, pde
  let coo = @sparse.CooMatrix::new(2, 2)
  coo.push(0, 0, 2.0)
  coo.push(1, 1, 2.0)
  assert_true(@sparse.cg(coo.to_csr(), [4.0, 6.0]).converged)
  let sol = @ode.rk45(fn(_t, y) { [-y[0]] }, [1.0], 0.0, 1.0)
  assert_true(sol.success)
  let g1 = @mesh.Grid1D::uniform(0.0, 1.0, 11)
  let u1 = @pde.solve_poisson_1d_fdm(
    g1,
    Array::make(11, 2.0),
    @pde.BoundaryCond::Dirichlet(0.0),
    @pde.BoundaryCond::Dirichlet(0.0),
  )
  assert_true(@numeric.approx_eq(u1[5], 0.25, atol=1.0e-3))

  // Phase 6: tensor NDArray broadcasting + graph + io (.npy / CSV)
  let t = @tensor.Tensor::ones([2, 3]).add(@tensor.Tensor::full([1, 3], 2.0))
  assert_true(@numeric.approx_eq(t.sum(), 18.0))
  let g = @graph.Graph::new(3)
  g.add_edge(0, 1, weight=1.5)
  g.add_edge(1, 2, weight=2.5)
  assert_true(@numeric.approx_eq(@graph.dijkstra(g, 0).distances[2], 4.0, atol=1.0e-12))
  let npy = @io.encode_npy_tensor(t)
  assert_true(@io.decode_npy_tensor(npy).approx_eq(t, rtol=0.0, atol=0.0))
}
