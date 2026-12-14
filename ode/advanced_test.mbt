///|
test "ode: adaptive stiff BDF and multi-event directional RK45" {
  // Stiff two-timescale decay: y0' = -1000*y0, y1' = -y1 + 1000*y0 (mass conserved: y0 + y1 = exp(-t)...)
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
  // Falling zero crossing at pi/2, rising zero crossing at 3*pi/2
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
  // Stiff two-timescale linear system: y0' = -1000*y0, y1' = -y1 + 1000*y0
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
  // Higher-order BDF5 should require substantially fewer steps than BDF2 at tight tolerances
  assert_true(sol5.n_steps < sol2.n_steps)

  // Stiff nonlinear Robertson chemical kinetics on [0, 1.0] (mass conservation y0+y1+y2 = 1)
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
  // Mass conservation and known Robertson solution at t=1.0 (y0 ~= 0.96646, y2 ~= 0.03351)
  assert_true(@numeric.approx_eq(rl[0] + rl[1] + rl[2], 1.0, atol=1.0e-9))
  assert_true(@numeric.approx_eq(rl[0], 0.9664597, atol=1.0e-4))
}
