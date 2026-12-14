///|
/// Regression & scale-invariance tests verifying fixes for physical-unit scaling,
/// covariance conditioning, input validation, and edge cases.

///|
test "scale-invariance: LM and TRF converge on small-magnitude data (1e-6)" {
  let ts = @numeric.linspace(0.0, 2.0, 21)
  let ys = ts.map(fn(t) { 1.0e-6 * @math.exp(-3.0 * t) })
  let res_fn = fn(p : Array[Double]) -> Array[Double] {
    Array::makei(ts.length(), fn(i) { p[0] * @math.exp(-p[1] * ts[i]) - ys[i] })
  }
  let lm = @optimize.levenberg_marquardt(res_fn, [5.0e-7, 1.0])
  assert_true(lm.converged)
  assert_true(@numeric.approx_eq(lm.x[0], 1.0e-6, rtol=1.0e-5, atol=1.0e-12))
  assert_true(@numeric.approx_eq(lm.x[1], 3.0, rtol=1.0e-5, atol=1.0e-8))
  let trf = @optimize.trust_region_reflective(res_fn, [5.0e-7, 1.0])
    assert_true(trf.converged)
  assert_true(@numeric.approx_eq(trf.x[0], 1.0e-6, rtol=1.0e-5, atol=1.0e-12))
  assert_true(@numeric.approx_eq(trf.x[1], 3.0, rtol=1.0e-5, atol=1.0e-8))
}

///|
test "scale-invariance: nnls solves small-norm and ill-scaled problems accurately" {
  let a1 = @matrix.Matrix::from_rows([[1.0e-9, 0.0], [0.0, 1.0e-9]])
  let r1 = @optimize.nnls(a1, [1.0e-9, 2.0e-9])
  assert_true(r1.converged)
  assert_true(@numeric.approx_eq(r1.x[0], 1.0, rtol=1.0e-9, atol=1.0e-12))
  assert_true(@numeric.approx_eq(r1.x[1], 2.0, rtol=1.0e-9, atol=1.0e-12))

  let a2 = @matrix.Matrix::from_rows([[1.0e-7, 0.0], [0.0, 1.0e-7]])
  let r2 = @optimize.nnls(a2, [1.0e-3, 2.0e-3])
  assert_true(r2.converged)
  assert_true(@numeric.approx_eq(r2.x[0], 1.0e4, rtol=1.0e-9, atol=1.0e-6))
  assert_true(@numeric.approx_eq(r2.x[1], 2.0e4, rtol=1.0e-9, atol=1.0e-6))
}

///|
test "fit: small-scale Gaussian honors Parameter.scale and large-amplitude ESDs stay accurate" {
  // Small-scale Gaussian: center = 5e-9, sigma = 1e-9
  let x_small = @numeric.linspace(0.0, 1.0e-8, 41)
  let y_small = x_small.map(fn(t) {
    let d = (t - 5.0e-9) / 1.0e-9
    10.0 * @math.exp(-0.5 * d * d)
  })
  let m = @fit.gaussian_model()
  let ps = @fit.Parameters::new()
  let true_area = 10.0 * 1.0e-9 * (2.0 * @numeric.PI).sqrt()
  ps.add("amplitude", true_area * 0.7, min=0.0, scale=true_area)
  ps.add("center", 4.3e-9, min=0.0, max=1.0e-8, scale=1.0e-9)
  ps.add("sigma", 1.4e-9, min=1.0e-12, scale=1.0e-9)
  let res_small = @fit.fit(m, x_small, y_small, ps)
  assert_true(res_small.converged)
  assert_true(res_small.r_squared > 0.9999)
  assert_true(
    @numeric.approx_eq(
      res_small.best_values["center"],
      5.0e-9,
      rtol=1.0e-5,
      atol=1.0e-14,
    ),
  )

  // Large-amplitude Gaussian fit_array ESD must not collapse via J^T J conditioning
  let x_big = @numeric.linspace(0.0, 20.0, 101)
  let a_true = 1.0e7
  let c_true = 10.0
  let s_true = 1.5
  let y_big = Array::makei(x_big.length(), fn(i) {
    let d = (x_big[i] - c_true) / s_true
    let noise = if i % 2 == 0 { 1.0 } else { -1.0 }
    a_true * @math.exp(-0.5 * d * d) + noise
  })
  let p_big = [
    @fit.Parameter::new("A", a_true * 0.99, min=0.0, scale=a_true),
    @fit.Parameter::new("c", c_true + 0.05, min=0.0, max=20.0, scale=1.0),
    @fit.Parameter::new("s", s_true * 1.02, min=0.1, max=10.0, scale=1.0),
  ]
  let res_big = @fit.fit_array(p_big, fn(p) {
    Array::makei(x_big.length(), fn(i) {
      let d = (x_big[i] - p[1]) / p[2]
      p[0] * @math.exp(-0.5 * d * d) - y_big[i]
    })
  })
  assert_true(res_big.converged)
  assert_true(res_big.covariance is Some(_))
  // Analytic ESD(A) ~ O(0.1 .. 5.0), definitely NOT ~1e-14!
  assert_true(res_big.std_errors[0] > 0.05 && res_big.std_errors[0] < 10.0)
}

///|
test "validation: fit_array rejects bad weights length and optimize rejects bad bounds/jac" {
  let p = [@fit.Parameter::new("a", 1.0)]
  let mut caught_w = false
  let _ = try {
    let _ = @fit.fit_array(p, fn(v) { [v[0] - 1.0, v[0] - 2.0] }, weights=[1.0])
    ()
  } catch {
    @numeric.InvalidDimension(_) => caught_w = true
    _ => ()
  }
  assert_true(caught_w)

  let bad_b = @optimize.Bounds::unbounded(3)
  let mut caught_b = false
  let _ = try {
    let _ = @optimize.levenberg_marquardt(
      fn(v) { [v[0] - 1.0] },
      [0.0],
      bounds=bad_b,
    )
    ()
  } catch {
    @numeric.InvalidDimension(_) => caught_b = true
    _ => ()
  }
  assert_true(caught_b)
}

///|
test "scale-invariance: linalg svd, eigh, eig, schur, det, and thin qr" {
  // Small-norm SVD (1e-20)
  let base = @matrix.Matrix::from_rows([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 10.0],
    [2.0, 1.0, 4.0],
  ])
  let s_ref = @linalg.svd(base).s
  let s_tiny = @linalg.svd(base.scale(1.0e-20)).s
  for i = 0; i < 3; i = i + 1 {
    assert_true(
      @numeric.approx_eq(s_tiny[i], s_ref[i] * 1.0e-20, rtol=1.0e-10, atol=1.0e-32),
    )
  }

  // Small-norm symmetric eigh
  let sym = @matrix.Matrix::from_rows([[0.0, 1.0e-20], [1.0e-20, 0.0]])
  let eh = @linalg.eigh(sym)
  assert_true(
    @numeric.approx_eq(eh.eigenvalues[0], -1.0e-20, rtol=1.0e-10, atol=1.0e-32),
  )
  assert_true(
    @numeric.approx_eq(eh.eigenvalues[1], 1.0e-20, rtol=1.0e-10, atol=1.0e-32),
  )

  // Small-norm non-symmetric complex eig / schur
  let rot = @matrix.Matrix::from_rows([[1.0e-14, 2.0e-14], [-3.0e-14, 1.0e-14]])
  let eg = @linalg.eig(rot)
  let im_abs = eg.eigenvalues[0].im.abs()
  assert_true(
    @numeric.approx_eq(im_abs, (6.0).sqrt() * 1.0e-14, rtol=1.0e-10, atol=1.0e-26),
  )

  // Extreme-scale diagonal det
  let d_ext = @matrix.Matrix::from_rows([[1.0e-16, 0.0], [0.0, 1.0e16]])
  assert_true(@numeric.approx_eq(@linalg.det(d_ext), 1.0, rtol=1.0e-12, atol=1.0e-12))

  // Tall thin QR (200 x 3)
  let tall = @matrix.Matrix::from_fn(200, 3, fn(i, j) {
    @math.pow((i + 1).to_double() * 0.01, j.to_double())
  })
  let qr_res = @linalg.qr(tall)
  assert_eq(qr_res.q.rows(), 200)
  assert_eq(qr_res.q.cols(), 3)
  assert_true(qr_res.q.mat_mul(qr_res.r).approx_eq(tall, rtol=1.0e-11, atol=1.0e-11))
}

///|
test "signal, spatial & complex: large-window savgol, small-scale shirley, KdTree leaf_size, asin" {
  // Large-window high-order savgol coefficients must still sum to 1.0
  let c101 = @signal.savgol_coeffs(101, 10)
  let mut sum_c = 0.0
  for v in c101 {
    sum_c += v
  }
  assert_true(@numeric.approx_eq(sum_c, 1.0, rtol=1.0e-10, atol=1.0e-10))

  // Small-scale Shirley matches unit-scale Shirley * 1e-9
  let x = @numeric.linspace(280.0, 290.0, 51)
  let y_unit = x.map(fn(e) {
    let g = @signal.gaussian(e, 10.0, 285.0, 0.8)
    1.0 + g + (if e > 285.0 { 2.0 } else { 0.0 })
  })
  let y_tiny = y_unit.map(fn(v) { v * 1.0e-9 })
  let b_unit = @signal.baseline_shirley(x, y_unit)
  let b_tiny = @signal.baseline_shirley(x, y_tiny)
  assert_true(b_tiny.converged)
  for i = 0; i < x.length(); i = i + 1 {
    assert_true(
      @numeric.approx_eq(
        b_tiny.baseline[i],
        b_unit.baseline[i] * 1.0e-9,
        rtol=1.0e-5,
        atol=1.0e-15,
      ),
    )
  }

  // KdTree rejects leaf_size <= 0
  let mut caught_ls = false
  let _ = try {
    let _ = @spatial.KdTree::from_flat([0.0, 0.0, 1.0, 1.0], 2, leaf_size=0)
    ()
  } catch {
    @numeric.InvalidInput(_) => caught_ls = true
    _ => ()
  }
  assert_true(caught_ls)

  // Complex::asin matches C99 / NumPy at large negative real and real > 1
  let a_neg = @complex.Complex::from_real(-1.0e10).asin()
  assert_true(
    @numeric.approx_eq(a_neg.re, -0.5 * @numeric.PI, rtol=1.0e-12, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(a_neg.im, @math.ln(2.0e10), rtol=1.0e-12, atol=1.0e-12),
  )
  let a_two = @complex.Complex::from_real(2.0).asin()
  assert_true(
    @numeric.approx_eq(a_two.re, 0.5 * @numeric.PI, rtol=1.0e-12, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(a_two.im, @math.ln(2.0 + (3.0).sqrt()), rtol=1.0e-12, atol=1.0e-12),
  )
}

///|
test "ode, mesh & stats: Codex PR review regression tests" {
  // 1. Bulirsch-Stoer / dop853 advances time using accepted step (no overshoot)
  let sol_bs = @ode.dop853(fn(_t, _y) { [1.0] }, [0.0], 0.0, 1.0)
  assert_true(sol_bs.success)
  let last_t = sol_bs.t[sol_bs.t.length() - 1]
  let last_y = sol_bs.y[sol_bs.y.length() - 1][0]
  assert_true(@numeric.approx_eq(last_t, 1.0, rtol=1.0e-12, atol=1.0e-12))
  assert_true(@numeric.approx_eq(last_y, 1.0, rtol=1.0e-10, atol=1.0e-10))

  // 2. BDF reports success = false when max_steps is exhausted before t1
  let sol_bdf = @ode.bdf(fn(_t, y) { [-y[0]] }, [1.0], 0.0, 1.0, dt=0.01, max_steps=1)
  assert_false(sol_bdf.success)

  // 3. TriMesh2D::refine_uniform keeps interior diagonal midpoint as an interior node
  let coarse = @mesh.TriMesh2D::rectangle(0.0, 1.0, 1, 0.0, 1.0, 1)
  let fine = coarse.refine_uniform()
  assert_eq(fine.vertices.length(), 9)
  assert_eq(fine.boundary_nodes.length(), 8)

  // 4. ks_2samp handles tied values properly (identical samples -> D = 0, p = 1)
  let zeros = Array::make(8, 0.0)
  let ks = @stats.ks_2samp(zeros, zeros)
  assert_true(@numeric.approx_eq(ks.statistic, 0.0, rtol=1.0e-12, atol=1.0e-12))
  assert_true(@numeric.approx_eq(ks.p_value, 1.0, rtol=1.0e-12, atol=1.0e-12))
}
