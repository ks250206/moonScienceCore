///|
test "Brent 1D, Nelder-Mead, BFGS, and L-BFGS-B on Rosenbrock" {
  // 1D Brent: minimize (x - 2.3)^2 + 1 on [0, 5]
  let (xm, fm, _) = @optimize.brent_minimize(
    fn(x) { (x - 2.3) * (x - 2.3) + 1.0 },
    0.0,
    5.0,
  )
  assert_true(@numeric.approx_eq(xm, 2.3, atol=1.0e-8))
  assert_true(@numeric.approx_eq(fm, 1.0, atol=1.0e-12))

  // Rosenbrock: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2, min at (1, 1)
  let rosen = fn(v : Array[Double]) -> Double {
    let a = 1.0 - v[0]
    let b = v[1] - v[0] * v[0]
    a * a + 100.0 * b * b
  }
  let res_nm = @optimize.nelder_mead(rosen, [-1.2, 1.0])
  assert_true(res_nm.converged)
  assert_true(@numeric.approx_eq(res_nm.x[0], 1.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(res_nm.x[1], 1.0, atol=1.0e-4))

  let res_bfgs = @optimize.bfgs(rosen, [-1.2, 1.0])
  assert_true(res_bfgs.converged)
  assert_true(@numeric.approx_eq(res_bfgs.x[0], 1.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(res_bfgs.x[1], 1.0, atol=1.0e-5))

  // L-BFGS-B with box bound x <= 0.5 forces active upper bound
  let bnd = @optimize.Bounds::new([Some(-2.0), Some(-2.0)], [Some(0.5), Some(2.0)])
  let res_box = @optimize.l_bfgs_b(rosen, [-0.5, 0.0], bnd)
  assert_true(res_box.converged)
  assert_true(@numeric.approx_eq(res_box.x[0], 0.5, atol=1.0e-5))
  assert_true(@numeric.approx_eq(res_box.x[1], 0.25, atol=1.0e-4))
}

///|
test "Levenberg-Marquardt and Trust-Region Reflective on exponential decay + outlier" {
  // Fit y = a * exp(-b * t) + c with true params (2.5, 1.3, 0.5)
  let ts = @numeric.linspace(0.0, 4.0, 25)
  let ys = ts.map(fn(t) { 2.5 * @math.exp(-1.3 * t) + 0.5 })
  let res_fn = fn(p : Array[Double]) -> Array[Double] {
    Array::makei(ts.length(), fn(i) {
      p[0] * @math.exp(-p[1] * ts[i]) + p[2] - ys[i]
    })
  }
  let lm = @optimize.levenberg_marquardt(res_fn, [1.0, 0.5, 0.0])
  assert_true(lm.converged)
  assert_true(@numeric.approx_eq(lm.x[0], 2.5, atol=1.0e-6))
  assert_true(@numeric.approx_eq(lm.x[1], 1.3, atol=1.0e-6))
  assert_true(@numeric.approx_eq(lm.x[2], 0.5, atol=1.0e-6))

  let trf = @optimize.trust_region_reflective(res_fn, [1.0, 0.5, 0.0])
  assert_true(trf.converged)
  assert_true(@numeric.approx_eq(trf.x[0], 2.5, atol=1.0e-6))
  assert_true(@numeric.approx_eq(trf.x[1], 1.3, atol=1.0e-6))
  assert_true(@numeric.approx_eq(trf.x[2], 0.5, atol=1.0e-6))

  // Robust Cauchy loss resists a huge outlier
  let ys_out = ys.copy()
  ys_out[10] += 50.0
  let res_out = fn(p : Array[Double]) -> Array[Double] {
    Array::makei(ts.length(), fn(i) {
      p[0] * @math.exp(-p[1] * ts[i]) + p[2] - ys_out[i]
    })
  }
  let lm_robust = @optimize.levenberg_marquardt(
    res_out,
    [1.0, 0.5, 0.0],
    loss=@optimize.LossFunction::Cauchy(0.1),
  )
  assert_true(@numeric.approx_eq(lm_robust.x[0], 2.5, atol=1.0e-2))
  assert_true(@numeric.approx_eq(lm_robust.x[1], 1.3, atol=1.0e-2))
  assert_true(@numeric.approx_eq(lm_robust.x[2], 0.5, atol=1.0e-2))
}

///|
test "LP (Simplex), QP (Active-Set), and SQP" {
  // LP: minimize -3*x0 - 2*x1 s.t. x0 + x1 <= 4, 2*x0 + x1 <= 6, x >= 0
  // Optimal at (2, 2) with objective -10
  let a_ub = @matrix.Matrix::from_rows([[1.0, 1.0], [2.0, 1.0]])
  let lp = @optimize.linprog([-3.0, -2.0], a_ub, [4.0, 6.0])
  assert_true(lp.converged)
  assert_true(@numeric.approx_eq(lp.x[0], 2.0, atol=1.0e-9))
  assert_true(@numeric.approx_eq(lp.x[1], 2.0, atol=1.0e-9))
  assert_true(@numeric.approx_eq(lp.fun, -10.0, atol=1.0e-9))

  // QP: min 0.5*(2*x0^2 + 2*x1^2) - 4*x0 - 6*x1 s.t. x0 + x1 <= 3
  // Unconstrained min is (2, 3); projected onto x0 + x1 = 3 gives (1, 2)
  let h = @matrix.Matrix::from_rows([[2.0, 0.0], [0.0, 2.0]])
  let a_in = @matrix.Matrix::from_rows([[1.0, 1.0]])
  let qp = @optimize.quadprog(h, [-4.0, -6.0], a_ineq=a_in, b_ineq=[3.0])
  assert_true(qp.converged)
  assert_true(@numeric.approx_eq(qp.x[0], 1.0, atol=1.0e-8))
  assert_true(@numeric.approx_eq(qp.x[1], 2.0, atol=1.0e-8))

  // SQP: min (x0 - 2)^2 + (x1 - 2)^2 s.t. x0^2 + x1^2 - 2 = 0
  // Optimal on circle of radius sqrt(2) closest to (2, 2) is (1, 1)
  let sqp_res = @optimize.sqp(
    fn(v) { (v[0] - 2.0) * (v[0] - 2.0) + (v[1] - 2.0) * (v[1] - 2.0) },
    [2.0, 0.5],
    eq_cons=fn(v) { [v[0] * v[0] + v[1] * v[1] - 2.0] },
  )
  assert_true(sqp_res.converged)
  assert_true(@numeric.approx_eq(sqp_res.x[0], 1.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(sqp_res.x[1], 1.0, atol=1.0e-5))
}

///|
test "optimize: bounded LM/TRF never violates bounds in FD and freezes active bounds" {
  // Coupled problem: r0 = sqrt(x0) + x1 - 1.0, r1 = x0 + 2*x1 - 3.0, r2 = x1 - 1.5
  // True unconstrained minimum has x0 < 0, so constrained optimum sits at active bound x0 = 0.0,
  // while sqrt(x0) returns NaN if FD ever probes x0 < 0.0!
  let res_fn = fn(x : Array[Double]) -> Array[Double] {
    if x[0] < 0.0 {
      return [0.0 / 0.0, 0.0 / 0.0, 0.0 / 0.0]
    }
    [x[0].sqrt() + x[1] - 1.0, x[0] + 2.0 * x[1] - 3.0, x[1] - 1.5]
  }
  let bounds = @optimize.Bounds::new([Some(0.0), Some(-10.0)], [Some(5.0), Some(10.0)])
  let lm = @optimize.levenberg_marquardt(res_fn, [0.0, 0.2], bounds~, x_scale=[0.1, 1.0])
  assert_true(lm.converged)
  assert_true(@numeric.approx_eq(lm.x[0], 0.0, atol=1.0e-8))
  // At x0 = 0: min (x1 - 1)^2 + (2*x1 - 3)^2 + (x1 - 1.5)^2 => 6*x1 = 8.5 => x1 = 17/12
  assert_true(@numeric.approx_eq(lm.x[1], 17.0 / 12.0, rtol=1.0e-5, atol=1.0e-5))

  let trf = @optimize.trust_region_reflective(res_fn, [0.0, 0.2], bounds~, x_scale=[0.1, 1.0])
  assert_true(trf.converged)
  assert_true(@numeric.approx_eq(trf.x[0], 0.0, atol=1.0e-8))
  assert_true(@numeric.approx_eq(trf.x[1], 17.0 / 12.0, rtol=1.0e-5, atol=1.0e-5))
}

///|
test "optimize: Lawson-Hanson nnls with and without free_cols" {
  // Pure non-negative: true x = [2.0, 0.0, 1.5]
  let a = @matrix.Matrix::from_rows([
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 1.0],
    [1.0, -2.0, 1.0],
    [2.0, 1.0, -1.0],
  ])
  let b = [1.5, 1.0, 4.0, 2.0]
  let res = @optimize.nnls(a, b)
  assert_true(res.converged)
  for v in res.x {
    assert_true(v >= -1.0e-12)
  }
  // KKT check: A^T(Ax - b) >= 0 and x_i * grad_i == 0
  let ax = a.mat_vec(res.x)
  let r = Array::makei(4, fn(i) { ax[i] - b[i] })
  let g = a.transpose().mat_vec(r)
  for j = 0; j < 3; j = j + 1 {
    assert_true(g[j] >= -1.0e-8)
    assert_true((res.x[j] * g[j]).abs() <= 1.0e-8)
  }
  // With free_cols=[0]: allow negative intercept x[0] = -3.0, x[1] = 2.0, x[2] = 0.0
  let a2 = @matrix.Matrix::from_rows([
    [1.0, 1.0, 1.0],
    [1.0, 2.0, 0.5],
    [1.0, 3.0, 0.2],
    [1.0, 4.0, 0.1],
  ])
  let b2 = [-1.0, 1.0, 3.0, 5.0]
  let res2 = @optimize.nnls(a2, b2, free_cols=[0])
  assert_true(res2.converged)
  assert_true(@numeric.approx_eq(res2.x[0], -3.0, rtol=1.0e-8, atol=1.0e-8))
  assert_true(@numeric.approx_eq(res2.x[1], 2.0, rtol=1.0e-8, atol=1.0e-8))
  assert_true(res2.x[2] >= -1.0e-12 && res2.x[2] <= 1.0e-8)
}
