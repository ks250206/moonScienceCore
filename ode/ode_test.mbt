///|
test "RK4, adaptive RK45 with event detection, high-order DOP853, and stiff BDF" {
  // Harmonic oscillator y'' = -y => y0(t) = cos(t), y1(t) = -sin(t)
  let osc = fn(_t : Double, y : Array[Double]) -> Array[Double] { [y[1], -y[0]] }
  let sol4 = @ode.rk4(osc, [1.0, 0.0], 0.0, @numeric.PI, 0.01)
  let last4 = sol4.y[sol4.y.length() - 1]
  assert_true(@numeric.approx_eq(last4[0], -1.0, atol=1.0e-7))

  // RK45 with terminal event detecting first zero of cos(t) at t = pi/2
  let sol45 = @ode.rk45(
    osc,
    [1.0, 0.0],
    0.0,
    @numeric.PI,
    rtol=1.0e-9,
    atol=1.0e-12,
    event=fn(_t, y) { y[0] },
    terminal_event=true,
  )
  assert_true(sol45.success)
  match sol45.event_t {
    Some(te) => assert_true(@numeric.approx_eq(te, @numeric.PI * 0.5, atol=1.0e-7))
    None => assert_true(false)
  }

  // DOP853 reaches ~1e-11 accuracy over full period 2*pi
  let sol8 = @ode.dop853(osc, [1.0, 0.0], 0.0, @numeric.TAU, rtol=1.0e-11, atol=1.0e-13)
  assert_true(sol8.success)
  let last8 = sol8.y[sol8.y.length() - 1]
  assert_true(@numeric.approx_eq(last8[0], 1.0, atol=1.0e-10))
  assert_true(@numeric.approx_eq(last8[1], 0.0, atol=1.0e-10))

  // Stiff decay y' = -1000*(y - cos(t)) - sin(t), y(0) = 1 => exact y(t) = cos(t)
  // Explicit RK4 with dt=0.02 would blow up; implicit BDF is unconditionally stable!
  let stiff = fn(t : Double, y : Array[Double]) -> Array[Double] {
    [-1000.0 * (y[0] - @math.cos(t)) - @math.sin(t)]
  }
  let sol_bdf = @ode.bdf(stiff, [1.0], 0.0, 1.0, dt=0.02)
  let last_bdf = sol_bdf.y[sol_bdf.y.length() - 1][0]
  assert_true(@numeric.approx_eq(last_bdf, @math.cos(1.0), atol=1.0e-3))
}
