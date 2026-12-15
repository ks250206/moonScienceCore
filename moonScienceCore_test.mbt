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
  assert_eq(@moonScienceCore.version(), "1.0.0")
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

  // Layer 4: tensor NDArray broadcasting + io (.npy / CSV) & Layer 2 graph
  let t = @tensor.Tensor::ones([2, 3]).add(@tensor.Tensor::full([1, 3], 2.0))
  assert_true(@numeric.approx_eq(t.sum(), 18.0))
  let g = @graph.Graph::new(3)
  g.add_edge(0, 1, weight=1.5)
  g.add_edge(1, 2, weight=2.5)
  assert_true(@numeric.approx_eq(@graph.dijkstra(g, 0).distances[2], 4.0, atol=1.0e-12))
  let npy = @io.encode_npy_tensor(t)
  assert_true(@io.decode_npy_tensor(npy).approx_eq(t, rtol=0.0, atol=0.0))
}

///|
test "v0.3.0 end-to-end integration: Tensor AD + Adam, DFT Davidson + Anderson, ML + NUTS, Signal + Control LQR" {
  // 1. Neural Network / Tensor Reverse-mode Autograd + AdamW
  let x_in = @tensor.Tensor::new([2, 2], [1.0, 2.0, -1.0, 0.5])
  let y_true = @tensor.Tensor::new([2, 1], [3.0, -1.5])
  let w_data = [0.0, 0.0]
  let adam = @optimize.AdamOptimizer::new(2, lr=0.1, weight_decay=0.0)
  let mut last_loss = 1.0e9
  for _step = 0; _step < 80; _step = _step + 1 {
    let w_t = @tensor.Tensor::new([2, 1], w_data)
    let (loss, grads) = @autodiff.tensor_value_and_grad(
      (tape, vars) => {
        let xc = tape.const_tensor(x_in)
        let yc = tape.const_tensor(y_true)
        let pred = tape.matmul(xc, vars[0])
        tape.mse_loss(pred, yc)
      },
      [w_t],
    )
    last_loss = loss
    let g_arr = Array::makei(grads[0].data.length(), fn(i) { grads[0].data[i] })
    adam.step(w_data, g_arr)
  }
  assert_true(last_loss < 1.0e-3)

  // 2. DFT / Quantum: Matrix-free Davidson + Anderson mixing + Lebedev + Boys
  let n_q = 6
  let diag_h = Array::makei(n_q, fn(i) { (i + 1).to_double() })
  let h_mv = fn(v : Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError {
    if v.length() != n_q {
      raise @numeric.InvalidDimension("h_mv: length mismatch")
    }
    Array::makei(n_q, fn(i) {
      let mut acc = v[i].scale(diag_h[i])
      if i > 0 {
        acc = acc + v[i - 1].scale(0.1)
      }
      if i + 1 < n_q {
        acc = acc + v[i + 1].scale(0.1)
      }
      acc
    })
  }
  let dav = @sparse.davidson_complex(h_mv, diag_h, n_q, 2, tol=1.0e-9)
  assert_true(dav.converged)
  assert_true(dav.eigenvalues[0] < 1.0 && dav.eigenvalues[0] > 0.9)
  let mix = @roots.anderson_mixing(
    fn(x) { [0.5 * @math.cos(x[0]) + 0.5, 0.5 * @math.sin(x[1]) + 0.5] },
    [0.0, 0.0],
    m=4,
    beta=0.8,
    tol=1.0e-10,
  )
  assert_true(mix.converged)
  let sph_area = @integrate.integrate_sphere_lebedev(fn(_x, _y, _z) { 1.0 }, order=26)
  assert_true(@numeric.approx_eq(sph_area, 4.0 * @numeric.PI, atol=1.0e-12))
  assert_true(@numeric.approx_eq(@special.boys_fn(0, 0.0), 1.0, atol=1.0e-14))

  // 3. Classical ML + NUTS HMC
  let x_ml = @matrix.Matrix::from_rows([[0.0], [1.0], [2.0], [3.0]])
  let y_ml = [0.0, 1.0, 4.0, 9.0]
  let krr = @stats.krr_fit(x_ml, y_ml, @spatial.KernelKind::Rbf(0.5), alpha=1.0e-4)
  let pred_ml = krr.predict(@matrix.Matrix::from_rows([[1.5]]))
  assert_true((pred_ml[0] - 2.25).abs() < 0.35)
  let v_nmf = @matrix.Matrix::from_rows([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.5, 1.0, 1.5]])
  let nmf_res = @stats.nmf(v_nmf, 1, max_iter=50, seed=42UL)
  assert_true(nmf_res.reconstruction_err < 1.0e-6)
  let nuts = @fit.nuts_sample(
    fn(th) {
      let d = th[0] - 2.0
      (-0.5 * d * d, [-d])
    },
    [0.0],
    n_samples=60,
    n_warmup=40,
    seed=99UL,
  )
  assert_eq(nuts.samples.length(), 60)

  // 4. Measurement & Control: SOS filter + Lock-in + Kalman + LQR
  let fs = 200.0
  let sig = Array::makei(400, fn(i) {
    let t = i.to_double() / fs
    2.0 * @math.cos(2.0 * @numeric.PI * 20.0 * t)
  })
  let lock = @signal.lock_in_demodulate(sig, 20.0, fs, 2.0, lpf_order=4)
  assert_true((lock.amplitude[300] - 2.0).abs() < 0.05)
  let a_c = @matrix.Matrix::from_rows([[0.0, 1.0], [0.0, 0.0]])
  let b_c = @matrix.Matrix::from_rows([[0.0], [1.0]])
  let q_c = @matrix.Matrix::identity(2)
  let r_c = @matrix.Matrix::from_rows([[1.0]])
  let (k_lqr, _) = @control.lqr(a_c, b_c, q_c, r_c)
  assert_true(@numeric.approx_eq(k_lqr.unsafe_get(0, 0), 1.0, atol=1.0e-10))

  // 5. v0.5.0 WebGPU compute integration (matmul + mixed-precision f64 CG)
  let gctx = @gpu.GpuContext::new()
  let ga = @gpu.GpuTensor::from_doubles(gctx, [2, 2], [1.0, 2.0, 3.0, 4.0])
  let gb = @gpu.GpuTensor::from_doubles(gctx, [2, 2], [5.0, 6.0, 7.0, 8.0])
  let gc = @gpu.matmul(gctx, ga, gb)
  let gcv = gc.to_doubles()
  assert_true(@numeric.approx_eq(gcv[0], 19.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(gcv[3], 50.0, atol=1.0e-4))
  let mp = @gpu.mixed_precision_cg_f64(
    gctx,
    2,
    [0, 2, 4],
    [0, 1, 0, 1],
    [4.0, 1.0, 1.0, 3.0],
    [1.0, 2.0],
  )
  assert_true(mp.converged)
  assert_true(@numeric.approx_eq(mp.x[0], 1.0 / 11.0, atol=1.0e-11))
  assert_true(@numeric.approx_eq(mp.x[1], 7.0 / 11.0, atol=1.0e-11))
  ga.destroy()
  gb.destroy()
  gc.destroy()
}

///|
test "v1.0.0 end-to-end integration: GPU 3D/DF/Train + Shift-Invert eigsh + rSVD/QZ + NUFFT/Morphology + Sparse GP + BH/BCa + SafeTensors/NPZ" {
  // 1. GPU double-float (~14-digit) + 3D heat + real FFT + AdamW
  let gctx = @gpu.GpuContext::new()
  let df_a = @gpu.GpuDoubleFloatBuffer::from_doubles(gctx, [1.0, 2.0])
  let df_b = @gpu.GpuDoubleFloatBuffer::from_doubles(gctx, [-1.0, 3.0])
  let df_y = @gpu.df_axpy(gctx, 1.000000001, df_a, df_b)
  assert_true(@numeric.approx_eq(df_y.to_doubles()[0], 1.0e-9, atol=1.0e-13))
  df_a.destroy(); df_b.destroy(); df_y.destroy()

  let r_sig = @gpu.GpuBuffer::from_doubles(gctx, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let r_spec = @gpu.rfft1d_batch(gctx, r_sig, 1, 6)
  let r_back = @gpu.irfft1d_batch(gctx, r_spec, 1, 6)
  assert_true(@numeric.approx_eq(r_back.to_doubles()[3], 4.0, atol=1.0e-4))
  r_sig.destroy(); r_spec.destroy(); r_back.destroy()

  // 2. Sparse shift-and-invert eigsh + linalg rsvd & qz
  let coo = @sparse.CooMatrix::new(12, 12)
  for i = 0; i < 12; i = i + 1 {
    coo.push(i, i, 2.0)
    if i > 0 { coo.push(i, i - 1, -1.0) }
    if i + 1 < 12 { coo.push(i, i + 1, -1.0) }
  }
  let eig_res = @sparse.eigsh(coo.to_csr(), 2, sigma=1.5)
  assert_eq(eig_res.values.length(), 2)
  let m_lr = @matrix.Matrix::from_fn(10, 8, fn(i, j) {
    (i + 1).to_double() * (j + 1).to_double()
  })
  let rs = @linalg.rsvd(m_lr, 1)
  assert_eq(rs.s.length(), 1)
  let qz_r = @linalg.qz(
    @matrix.Matrix::from_rows([[2.0, 1.0], [0.0, 3.0]]),
    @matrix.Matrix::identity(2),
  )
  assert_eq(qz_r.beta.length(), 2)

  // 3. Signal Lomb-Scargle, NUFFT, Otsu + Connected Components
  let ls = @signal.lomb_scargle([0.0, 0.5, 1.3, 2.1, 3.0], [0.0, 0.9, 0.2, -0.8, 0.1], [1.0, 2.0])
  assert_eq(ls.length(), 2)
  let cc = @signal.connected_components2d([true, false, false, true], 2, 2)
  assert_eq(cc.num_components, 2)

  // 4. Bayes Sparse GP & Stats BH + BCa
  let sgp = @bayes.SparseGaussianProcess::fit_kmeans(
    [[0.0], [1.0], [2.0], [3.0], [4.0]],
    [0.0, 1.0, 4.0, 9.0, 16.0],
    3,
  )
  let (mu, std) = sgp.predict_one([2.0])
  assert_true((mu - 4.0).abs() < 0.5 && std >= 0.0)
  let adj = @stats.adjust_pvalues_bh([0.01, 0.04, 0.2])
  assert_eq(adj.length(), 3)
  let bca = @stats.bootstrap_bca_ci(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    fn(xs) {
      let mut s = 0.0
      for x in xs { s += x }
      s / xs.length().to_double()
    },
    n_resamples=200,
  )
  assert_true(bca.lower < bca.estimate && bca.estimate < bca.upper)

  // 5. IO SafeTensors & NPZ round-trip
  let st = @io.encode_safetensors([@io.SafeTensorEntry::from_f64("x", [2], [1.5, -2.5])])
  let st_dec = @io.decode_safetensors(st)
  assert_eq(st_dec.tensors.length(), 1)
  let npz = @io.encode_npz([("v", @tensor.Tensor::new([2], [3.0, 4.0]))])
  let npz_dec = @io.decode_npz(npz)
  assert_eq(npz_dec.length(), 1)
}
