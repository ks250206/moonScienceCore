///|
test "ode: adaptive stiff BDF and multi-event directional RK45" {
  // Stiff two-timescale decay: y0' = -1000*y0, y1' = -y1 + 1000*y0
  // Exact: y0(t) = exp(-1000*t), y1(t) = (1000/999)*(exp(-t) - exp(-1000*t))
  let stiff_sys = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [-1000.0 * y[0], -y[1] + 1000.0 * y[0]]
  }
  let sol = @ode.bdf_adaptive(stiff_sys, [1.0, 0.0], 0.0, 2.0, rtol=1.0e-4, atol=1.0e-7)
  assert_true(sol.success)
  let last = sol.y[sol.y.length() - 1]
  let exact_y1 = (1000.0 / 999.0) * (@math.exp(-2.0) - @math.exp(-2000.0))
  assert_true(last[0].abs() < 1.0e-5)
  assert_true((last[1] - exact_y1).abs() < 2.0e-3)

  // Multi-event directional RK45 on harmonic oscillator cos(t) over [0, 2*pi]:
  let osc = fn(_t : Double, y : Array[Double]) -> Array[Double] { [y[1], -y[0]] }
  let ev_fall = @ode.EventSpec::new(fn(_t, y) { y[0] }, direction=-1)
  let ev_rise = @ode.EventSpec::new(fn(_t, y) { y[0] }, direction=1)
  let (_, hits) = @ode.rk45_events(osc, [1.0, 0.0], 0.0, @numeric.TAU, [ev_fall, ev_rise])
  assert_eq(hits.length(), 2)
  assert_eq(hits[0].event_index, 0)
  assert_true(@numeric.approx_eq(hits[0].t, 0.5 * @numeric.PI, atol=1.0e-6))
  assert_eq(hits[1].event_index, 1)
  assert_true(@numeric.approx_eq(hits[1].t, 1.5 * @numeric.PI, atol=1.0e-6))
}

///|
test "ode: adaptive-order BDF5 tight accuracy and efficiency vs BDF2" {
  let stiff = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [-1000.0 * y[0], -y[1] + 1000.0 * y[0]]
  }
  let sol5 = @ode.bdf_adaptive(
    stiff,
    [1.0, 0.0],
    0.0,
    3.0,
    rtol=1.0e-8,
    atol=1.0e-11,
    max_order=5,
  )
  let sol2 = @ode.bdf_adaptive(
    stiff,
    [1.0, 0.0],
    0.0,
    3.0,
    rtol=1.0e-8,
    atol=1.0e-11,
    max_order=2,
  )
  assert_true(sol5.success)
  assert_true(sol2.success)
  let exact_y1 = (1000.0 / 999.0) * (@math.exp(-3.0) - @math.exp(-3000.0))
  let y5 = sol5.y[sol5.y.length() - 1]
  assert_true((y5[1] - exact_y1).abs() < 1.0e-6)
  assert_true(sol5.n_steps < sol2.n_steps)

  let robertson = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [
      -0.04 * y[0] + 1.0e4 * y[1] * y[2],
      0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
      3.0e7 * y[1] * y[1],
    ]
  }
  let rsol = @ode.bdf_adaptive(
    robertson,
    [1.0, 0.0, 0.0],
    0.0,
    1.0,
    rtol=1.0e-6,
    atol=1.0e-10,
    h_init=1.0e-6,
    max_order=5,
  )
  assert_true(rsol.success)
  let rl = rsol.y[rsol.y.length() - 1]
  assert_true(@numeric.approx_eq(rl[0] + rl[1] + rl[2], 1.0, atol=1.0e-9))
  assert_true(@numeric.approx_eq(rl[0], 0.9664597, atol=1.0e-4))
}

///|
test "radau stiff ODE, sparse solve_bvp, and solve_dae" {
  // 1. Stiff chemical decay system: y0' = -1000*y0 + y1, y1' = -y1, y(0) = [1, 1]
  let stiff_f = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [-1000.0 * y[0] + y[1], -y[1]]
  }
  let sol = @ode.radau(stiff_f, [1.0, 1.0], 0.0, 1.0, rtol=1.0e-7, atol=1.0e-10)
  assert_true(sol.success)
  let y_end = sol.y[sol.y.length() - 1]
  let exp_m1 = @math.exp(-1.0)
  let exact_y0 = (998.0 / 999.0) * @math.exp(-1000.0) + (1.0 / 999.0) * exp_m1
  assert_true((y_end[0] - exact_y0).abs() < 1.0e-7)
  assert_true((y_end[1] - exp_m1).abs() < 1.0e-7)

  // 2. Two-point BVP with sparse block-bidiagonal Newton solver: y'' + y = 0, y(0) = 0, y(pi/2) = 1
  let bvp_f = fn(_x : Double, y : Array[Double]) -> Array[Double] { [y[1], -y[0]] }
  let bvp_bc = fn(ya : Array[Double], yb : Array[Double]) -> Array[Double] {
    [ya[0], yb[0] - 1.0]
  }
  let x_mesh = [0.0, 0.4, 0.8, 1.2, @numeric.PI * 0.5]
  let y_init = Array::makei(x_mesh.length(), fn(_) { [0.5, 0.5] })
  let bsol = @ode.solve_bvp(bvp_f, bvp_bc, x_mesh, y_init, tol=1.0e-7)
  assert_true(bsol.success)
  for k = 0; k < bsol.x.length(); k = k + 1 {
    let xk = bsol.x[k]
    assert_true((bsol.y[k][0] - @math.sin(xk)).abs() < 1.0e-5)
    assert_true((bsol.y[k][1] - @math.cos(xk)).abs() < 1.0e-5)
  }

  // 3. Index-1 DAE: y0' = -y0 + y1, 0 = y0 + y1 - 1
  let dae_res = fn(
    _t : Double,
    y : Array[Double],
    yp : Array[Double],
  ) -> Array[Double] {
    [yp[0] + y[0] - y[1], y[0] + y[1] - 1.0]
  }
  let dsol = @ode.solve_dae(dae_res, [1.0, 0.0], [-1.0, 1.0], 0.0, 1.0, rtol=1.0e-6, atol=1.0e-9)
  assert_true(dsol.success)
  let dy_end = dsol.y[dsol.y.length() - 1]
  let exact_d0 = 0.5 + 0.5 * @math.exp(-2.0)
  assert_true((dy_end[0] - exact_d0).abs() < 1.0e-4)
  assert_true((dy_end[0] + dy_end[1] - 1.0).abs() < 1.0e-8)
}

///|
test "ode: radau on stiff nonlinear Robertson, nonlinear BVP, and terminal rk45_events" {
  // Stiff nonlinear Robertson chemical kinetics with Radau IIA5
  let robertson = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [
      -0.04 * y[0] + 1.0e4 * y[1] * y[2],
      0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
      3.0e7 * y[1] * y[1],
    ]
  }
  let rsol = @ode.radau(robertson, [1.0, 0.0, 0.0], 0.0, 1.0, rtol=1.0e-6, atol=1.0e-10, h_init=1.0e-6)
  assert_true(rsol.success)
  let rl = rsol.y[rsol.y.length() - 1]
  assert_true(@numeric.approx_eq(rl[0] + rl[1] + rl[2], 1.0, atol=1.0e-9))
  assert_true(@numeric.approx_eq(rl[0], 0.9664597, atol=1.0e-4))

  // Online terminal event in rk45_events stops early well before t1=100
  let osc = fn(_t : Double, y : Array[Double]) -> Array[Double] { [y[1], -y[0]] }
  let ev_term = @ode.EventSpec::new(fn(_t, y) { y[0] }, direction=-1, terminal=true)
  let (esol, ehits) = @ode.rk45_events(osc, [1.0, 0.0], 0.0, 100.0, [ev_term], rtol=1.0e-8, atol=1.0e-11)
  assert_true(esol.success)
  assert_eq(ehits.length(), 1)
  assert_true(@numeric.approx_eq(ehits[0].t, 0.5 * @numeric.PI, atol=1.0e-7))
  assert_true(esol.t[esol.t.length() - 1] < 2.0)

  // Nonlinear BVP: Bratu problem y'' + exp(y) = 0, y(0) = 0, y(1) = 0
  let bratu_f = fn(_x : Double, y : Array[Double]) -> Array[Double] {
    [y[1], -@math.exp(y[0])]
  }
  let bratu_bc = fn(ya : Array[Double], yb : Array[Double]) -> Array[Double] {
    [ya[0], yb[0]]
  }
  let xm = [0.0, 0.25, 0.5, 0.75, 1.0]
  let yi = Array::makei(xm.length(), fn(_) { [0.1, 0.0] })
  let bsol = @ode.solve_bvp(bratu_f, bratu_bc, xm, yi, tol=1.0e-7)
  assert_true(bsol.success)
  assert_true(bsol.max_residual < 1.0e-6)
}
