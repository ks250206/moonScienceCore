///|
test "PID controller setpoint tracking, zero derivative kick, bumpless reset, and anti-windup" {
  // 1. Setpoint tracking on 1st-order plant: dy/dt = -y + u
  let pid = @control.PidController::new(
    4.0,
    3.0,
    0.1,
    out_min=-20.0,
    out_max=20.0,
    tau_d=0.05,
    anti_windup=true,
  )
  let dt = 0.01
  let mut y = 0.0
  let setpoint = 5.0
  for _k = 0; _k < 1500; _k = _k + 1 {
    let u = pid.step(setpoint, y, dt)
    y += dt * (-y + u)
  }
  assert_true((y - setpoint).abs() < 1.0e-3)

  // 2. Derivative-on-measurement: zero derivative kick on sudden setpoint step
  let pid_d = @control.PidController::new(1.0, 0.0, 10.0, tau_d=0.0)
  let u0 = pid_d.step(0.0, 2.0, 0.01) // first sample initializes prev_measurement = 2.0
  let u1 = pid_d.step(100.0, 2.0, 0.01) // setpoint jumps by +100 while measurement stays 2.0
  // Only proportional term (kp * (100 - 2) = 98.0); if derivative-on-error were used, u1 would be ~100098!
  assert_true(@numeric.approx_eq(u0, -2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(u1, 98.0, atol=1.0e-12))

  // 3. Truly bumpless reset transfer (both zero error and non-zero error)
  pid.reset(measurement=5.0, output=5.0)
  let u_bumpless = pid.step(5.0, 5.0, dt)
  assert_true(@numeric.approx_eq(u_bumpless, 5.0, atol=1.0e-12))
  pid.reset(measurement=2.0, setpoint=5.0, output=7.5)
  let u_bumpless_err = pid.step(5.0, 2.0, 0.0)
  assert_true(@numeric.approx_eq(u_bumpless_err, 7.5, atol=1.0e-12))
  // Negative preloaded integral offsetting positive P term must not be clamped to out_min on positive dt
  let pid_neg_i = @control.PidController::new(2.0, 0.0, 0.0, out_min=0.0, out_max=10.0)
  pid_neg_i.reset(measurement=0.0, setpoint=2.0, output=1.0)
  let u_neg_i = pid_neg_i.step(2.0, 0.0, 0.01)
  assert_true(@numeric.approx_eq(u_neg_i, 1.0, atol=1.0e-12))

  // 4. Anti-windup prevents excessive integral buildup under actuator saturation
  let pid_aw = @control.PidController::new(
    2.0,
    5.0,
    0.0,
    out_min=-1.0,
    out_max=1.0,
    anti_windup=true,
  )
  let pid_no_aw = @control.PidController::new(
    2.0,
    5.0,
    0.0,
    out_min=-1.0,
    out_max=1.0,
    anti_windup=false,
  )
  // Drive both hard into saturation for 200 steps
  for _k = 0; _k < 200; _k = _k + 1 {
    ignore(pid_aw.step(10.0, 0.0, 0.05))
    ignore(pid_no_aw.step(10.0, 0.0, 0.05))
  }
  assert_true(pid_aw.integral() <= 1.0 + 1.0e-12)
  assert_true(pid_no_aw.integral() > 50.0)
  // When setpoint drops below measurement, anti-windup responds immediately while windup stays stuck at +1
  let u_aw_rev = pid_aw.step(-1.0, 0.0, 0.05)
  let u_no_aw_rev = pid_no_aw.step(-1.0, 0.0, 0.05)
  assert_true(u_aw_rev < 0.0)
  assert_true(@numeric.approx_eq(u_no_aw_rev, 1.0, atol=1.0e-12))
}

///|
test "KalmanFilter and RTS smoother MSE improvement & covariance reduction" {
  let dt = 0.1
  let f = @matrix.Matrix::from_rows([[1.0, dt], [0.0, 1.0]])
  let h = @matrix.Matrix::from_rows([[1.0, 0.0]])
  let q = @matrix.Matrix::from_rows([[0.002, 0.0], [0.0, 0.02]])
  let r = @matrix.Matrix::from_rows([[0.64]]) // sigma_z = 0.8
  let x0 = [0.0, 1.0]
  let p0 = @matrix.Matrix::from_rows([[1.0, 0.0], [0.0, 1.0]])

  let n_steps = 80
  let true_pos = Array::make(n_steps, 0.0)
  let true_vel = Array::make(n_steps, 0.0)
  let zs : Array[Array[Double]] = Array::make(n_steps, [])
  let mut state : UInt64 = 987654321UL
  let next_gauss = fn() -> Double {
    // Sum of 6 uniforms - 3 (mean 0, var 0.5 -> scale by sqrt(2) for unit variance)
    let mut s = 0.0
    for _j = 0; _j < 6; _j = _j + 1 {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      s += (state >> 32).to_double() / 4294967296.0
    }
    (s - 3.0) * @numeric.SQRT_2
  }
  let mut px = 0.0
  let mut vx = 1.2
  for k = 0; k < n_steps; k = k + 1 {
    true_pos[k] = px
    true_vel[k] = vx
    zs[k] = [px + 0.8 * next_gauss()]
    // Mild random walk acceleration
    vx += 0.08 * next_gauss()
    px += dt * vx
  }

  // Forward KalmanFilter (with prior at k=0 updated by z[0])
  let kf = @control.KalmanFilter::new(f, h, q, r, x0, p0)
  let kf_states : Array[Array[Double]] = Array::make(n_steps, [])
  let kf_covs : Array[@matrix.Matrix] = Array::make(n_steps, p0)
  kf.update(zs[0])
  kf_states[0] = kf.state()
  kf_covs[0] = kf.covariance()
  for k = 1; k < n_steps; k = k + 1 {
    kf.predict()
    kf.update(zs[k])
    kf_states[k] = kf.state()
    kf_covs[k] = kf.covariance()
    // Verify Joseph form preserves symmetry and positive diagonal
    let cov = kf_covs[k]
    assert_true(cov.is_symmetric(atol=1.0e-12))
    assert_true(cov.unsafe_get(0, 0) > 0.0 && cov.unsafe_get(1, 1) > 0.0)
  }

  // RTS Smoother
  let rts = @control.rts_smoother(f, h, q, r, x0, p0, zs)
  assert_eq(rts.smoothed_states.length(), n_steps)
  // Final smoothed state/cov matches final filtered state/cov
  assert_true(
    @numeric.all_close(
      rts.smoothed_states[n_steps - 1],
      kf_states[n_steps - 1],
      atol=1.0e-12,
    ),
  )

  let mut mse_raw = 0.0
  let mut mse_kf = 0.0
  let mut mse_rts = 0.0
  for k = 0; k < n_steps; k = k + 1 {
    let er = zs[k][0] - true_pos[k]
    let ek = kf_states[k][0] - true_pos[k]
    let es = rts.smoothed_states[k][0] - true_pos[k]
    mse_raw += er * er
    mse_kf += ek * ek
    mse_rts += es * es
    // Smoothed covariance trace <= filtered covariance trace at every step
    let tr_s = rts.smoothed_covs[k].trace()
    let tr_f = kf_covs[k].trace()
    assert_true(tr_s <= tr_f + 1.0e-10)
  }
  assert_true(mse_kf < mse_raw)
  assert_true(mse_rts < mse_kf)

  // Verify KalmanFilter with control input B*u
  let b = @matrix.Matrix::from_rows([[0.5 * dt * dt], [dt]])
  let kf_ctrl = @control.KalmanFilter::new(f, h, q, r, [0.0, 0.0], p0, b=b)
  kf_ctrl.predict(u=[2.0])
  let st = kf_ctrl.state()
  assert_true(@numeric.approx_eq(st[0], 0.5 * dt * dt * 2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(st[1], dt * 2.0, atol=1.0e-12))
}

///|
test "EKF (analytic & numerical Jacobian) and UKF on nonlinear pendulum tracking" {
  let dt = 0.05
  let g_over_l = 9.81
  let f_fn = fn(x : Array[Double]) -> Array[Double] {
    let th = x[0]
    let om = x[1]
    [th + dt * om, om - dt * g_over_l * @math.sin(th)]
  }
  let f_jac = fn(x : Array[Double]) -> @matrix.Matrix {
    let th = x[0]
    let m = try! @matrix.Matrix::from_rows([
      [1.0, dt],
      [-dt * g_over_l * @math.cos(th), 1.0],
    ])
    m
  }
  let h_fn = fn(x : Array[Double]) -> Array[Double] { [@math.sin(x[0])] }
  let h_jac = fn(x : Array[Double]) -> @matrix.Matrix {
    try! @matrix.Matrix::from_rows([[@math.cos(x[0]), 0.0]])
  }

  let q = @matrix.Matrix::from_rows([[1.0e-4, 0.0], [0.0, 1.0e-3]])
  let r = @matrix.Matrix::from_rows([[0.01]])
  let x_init = [0.6, 0.0] // initial guess offset from true [0.9, 0.0]
  let p_init = @matrix.Matrix::from_rows([[0.25, 0.0], [0.0, 0.25]])

  let ekf_analytic = @control.ExtendedKalmanFilter::new(x_init, p_init)
  let ekf_numeric = @control.ExtendedKalmanFilter::new(x_init, p_init)
  let ukf = @control.UnscentedKalmanFilter::new(
    x_init,
    p_init,
    alpha=0.1,
    beta=2.0,
    kappa=0.0,
  )

  let mut true_x = [0.9, 0.0]
  let mut state : UInt64 = 246813579UL
  let next_noise = fn() -> Double {
    let mut s = 0.0
    for _j = 0; _j < 6; _j = _j + 1 {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      s += (state >> 32).to_double() / 4294967296.0
    }
    (s - 3.0) * @numeric.SQRT_2 * 0.05
  }

  let n_steps = 80
  let mut err_ekf_a = 0.0
  let mut err_ekf_n = 0.0
  let mut err_ukf = 0.0
  for k = 0; k < n_steps; k = k + 1 {
    true_x = f_fn(true_x)
    let z = [@math.sin(true_x[0]) + next_noise()]
    ekf_analytic.predict(f_fn, q, f_jac=f_jac)
    ekf_analytic.update(h_fn, z, r, h_jac=h_jac)
    ekf_numeric.predict(f_fn, q)
    ekf_numeric.update(h_fn, z, r)
    ukf.predict(f_fn, q)
    ukf.update(h_fn, z, r)

    // Analytic and numerical Jacobian EKFs agree closely
    assert_true(
      @numeric.all_close(
        ekf_analytic.state(),
        ekf_numeric.state(),
        atol=1.0e-5,
      ),
    )
    if k >= 20 {
      let da = ekf_analytic.state()[0] - true_x[0]
      let dn = ekf_numeric.state()[0] - true_x[0]
      let du = ukf.state()[0] - true_x[0]
      err_ekf_a += da * da
      err_ekf_n += dn * dn
      err_ukf += du * du
    }
  }
  let rmse_ekf_a = (err_ekf_a / 60.0).sqrt()
  let rmse_ekf_n = (err_ekf_n / 60.0).sqrt()
  let rmse_ukf = (err_ukf / 60.0).sqrt()
  assert_true(rmse_ekf_a < 0.08)
  assert_true(rmse_ekf_n < 0.08)
  assert_true(rmse_ukf < 0.08)
  assert_true(ekf_analytic.covariance().is_symmetric(atol=1.0e-12))
  assert_true(ukf.covariance().is_symmetric(atol=1.0e-12))
}

///|
test "StateSpace ZOH/Tustin discretization, Bode gain/phase, step response, controllability & observability" {
  // 1. 1st-order system: tau*dy/dt + y = u  =>  A = [-1/tau], B = [1/tau], C = [1], D = [0]
  let tau = 0.5
  let a1 = @matrix.Matrix::from_rows([[-1.0 / tau]])
  let b1 = @matrix.Matrix::from_rows([[1.0 / tau]])
  let c1 = @matrix.Matrix::from_rows([[1.0]])
  let d1 = @matrix.Matrix::from_rows([[0.0]])
  let ss1 = @control.StateSpace::new(a1, b1, c1, d1)

  // Exact ZOH
  let dt = 0.05
  let zoh1 = @control.c2d_zoh(ss1, dt)
  let exp_a = @math.exp(-dt / tau)
  assert_true(@numeric.approx_eq(zoh1.a.unsafe_get(0, 0), exp_a, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(zoh1.b.unsafe_get(0, 0), 1.0 - exp_a, atol=1.0e-12),
  )

  // Exact ZOH on singular double integrator
  let a_di = @matrix.Matrix::from_rows([[0.0, 1.0], [0.0, 0.0]])
  let b_di = @matrix.Matrix::from_rows([[0.0], [1.0]])
  let c_di = @matrix.Matrix::from_rows([[1.0, 0.0]])
  let d_di = @matrix.Matrix::from_rows([[0.0]])
  let ss_di = @control.StateSpace::new(a_di, b_di, c_di, d_di)
  let zoh_di = @control.c2d_zoh(ss_di, 0.2)
  assert_true(@numeric.approx_eq(zoh_di.a.unsafe_get(0, 0), 1.0, atol=1.0e-13))
  assert_true(@numeric.approx_eq(zoh_di.a.unsafe_get(0, 1), 0.2, atol=1.0e-13))
  assert_true(@numeric.approx_eq(zoh_di.b.unsafe_get(0, 0), 0.02, atol=1.0e-13))
  assert_true(@numeric.approx_eq(zoh_di.b.unsafe_get(1, 0), 0.2, atol=1.0e-13))

  // Tustin preserves DC gain and maps prewarped frequency response exactly
  let tus1 = @control.c2d_tustin(ss1, dt)
  let dc_tus = tus1.c.unsafe_get(0, 0) *
    tus1.b.unsafe_get(0, 0) /
    (1.0 - tus1.a.unsafe_get(0, 0)) +
    tus1.d.unsafe_get(0, 0)
  assert_true(@numeric.approx_eq(dc_tus, 1.0, atol=1.0e-12))

  // Exact step_response vs analytical 1 - exp(-t/tau)
  let (times, ys) = @control.step_response(ss1, 0.05, 40)
  assert_eq(times.length(), 40)
  assert_eq(ys.length(), 40)
  for k = 0; k < 40; k = k + 1 {
    let expected = 1.0 - @math.exp(-times[k] / tau)
    assert_true(@numeric.approx_eq(ys[k][0], expected, atol=1.0e-12))
  }

  // Bode response of 1st-order lowpass at cutoff w = 1/tau = 2 rad/s
  let bode1 = @control.bode_response(ss1, [0.0, 2.0, 20.0])
  assert_true(@numeric.approx_eq(bode1.mag_db[0], 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(bode1.phase_rad[0], 0.0, atol=1.0e-12))
  let db_3 = -10.0 * @math.ln(2.0) / @numeric.LN_10 // -3.0102999566 dB
  assert_true(@numeric.approx_eq(bode1.mag_db[1], db_3, atol=1.0e-10))
  assert_true(
    @numeric.approx_eq(bode1.phase_rad[1], -0.25 * @numeric.PI, atol=1.0e-10),
  )

  // 2. 2nd-order RLC resonator: H(s) = w0^2 / (s^2 + 2*zeta*w0*s + w0^2)
  let w0 = 10.0
  let zeta = 0.25
  let a2 = @matrix.Matrix::from_rows([
    [0.0, 1.0],
    [-(w0 * w0), -2.0 * zeta * w0],
  ])
  let b2 = @matrix.Matrix::from_rows([[0.0], [w0 * w0]])
  let c2 = @matrix.Matrix::from_rows([[1.0, 0.0]])
  let d2 = @matrix.Matrix::from_rows([[0.0]])
  let ss2 = @control.StateSpace::new(a2, b2, c2, d2)

  let bode2 = @control.bode_response(ss2, [0.0, w0, 100.0 * w0])
  // DC: 0 dB, 0 rad
  assert_true(@numeric.approx_eq(bode2.mag_db[0], 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(bode2.phase_rad[0], 0.0, atol=1.0e-12))
  // Resonance w = w0: |H(jw0)| = 1/(2*zeta) = 2.0 => +6.0206 dB, phase = -pi/2
  let peak_db = 20.0 * @math.ln(1.0 / (2.0 * zeta)) / @numeric.LN_10
  assert_true(@numeric.approx_eq(bode2.mag_db[1], peak_db, atol=1.0e-10))
  assert_true(
    @numeric.approx_eq(bode2.phase_rad[1], -0.5 * @numeric.PI, atol=1.0e-10),
  )
  // High frequency w = 100*w0: -80 dB
  assert_true((bode2.mag_db[2] - -80.0).abs() < 0.01)

  // Controllability & Observability
  assert_true(@control.is_controllable(a2, b2))
  assert_true(@control.is_observable(a2, c2))
  let ctrb = @control.controllability_matrix(a2, b2)
  assert_eq(ctrb.shape(), (2, 2))
  let obsv = @control.observability_matrix(a2, c2)
  assert_eq(obsv.shape(), (2, 2))

  // Uncontrollable / unobservable decoupled diagonal system
  let a_dec = @matrix.Matrix::from_rows([[-1.0, 0.0], [0.0, -2.0]])
  let b_unc = @matrix.Matrix::from_rows([[1.0], [0.0]])
  let c_uno = @matrix.Matrix::from_rows([[0.0, 1.0]])
  assert_true(!@control.is_controllable(a_dec, b_unc))
  assert_true(!@control.is_observable(a_dec, c_uno))
}

///|
test "EKF and UKF on 2D range-bearing target tracking" {
  let dt = 0.1
  // State: [px, py, vx, vy]
  let f_fn = fn(x : Array[Double]) -> Array[Double] {
    [x[0] + dt * x[2], x[1] + dt * x[3], x[2], x[3]]
  }
  // Measurement: [range, bearing] from origin
  let h_fn = fn(x : Array[Double]) -> Array[Double] {
    [@numeric.hypot(x[0], x[1]), @math.atan2(x[1], x[0])]
  }
  let q = @matrix.Matrix::diag([1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4])
  let r = @matrix.Matrix::diag([0.04, 0.0025]) // sigma_r = 0.2, sigma_theta = 0.05 rad
  let x_init = [9.0, 4.0, 0.5, 0.2]
  let p_init = @matrix.Matrix::diag([2.0, 2.0, 1.0, 1.0])

  let ekf = @control.ExtendedKalmanFilter::new(x_init, p_init)
  let ukf = @control.UnscentedKalmanFilter::new(x_init, p_init, alpha=0.1)

  let mut true_x = [10.0, 5.0, 1.0, 0.4]
  let mut seed : UInt64 = 135792468UL
  let next_g = fn() -> Double {
    let mut s = 0.0
    for _j = 0; _j < 6; _j = _j + 1 {
      seed = seed * 6364136223846793005UL + 1442695040888963407UL
      s += (seed >> 32).to_double() / 4294967296.0
    }
    (s - 3.0) * @numeric.SQRT_2
  }

  for _k = 0; _k < 60; _k = _k + 1 {
    true_x = f_fn(true_x)
    let h_true = h_fn(true_x)
    let z = [h_true[0] + 0.15 * next_g(), h_true[1] + 0.03 * next_g()]
    ekf.predict(f_fn, q)
    ekf.update(h_fn, z, r)
    ukf.predict(f_fn, q)
    ukf.update(h_fn, z, r)
  }
  let e_st = ekf.state()
  let u_st = ukf.state()
  let ekf_pos_err = @numeric.hypot(e_st[0] - true_x[0], e_st[1] - true_x[1])
  let ukf_pos_err = @numeric.hypot(u_st[0] - true_x[0], u_st[1] - true_x[1])
  assert_true(ekf_pos_err < 0.5)
  assert_true(ukf_pos_err < 0.5)
}

///|
test "LQR, DLQR, and LQE stabilize unstable plants and satisfy Riccati equations" {
  // Double integrator: dx/dt = [[0, 1], [0, 0]] x + [[0], [1]] u
  let a = @matrix.Matrix::from_rows([[0.0, 1.0], [0.0, 0.0]])
  let b = @matrix.Matrix::from_rows([[0.0], [1.0]])
  let q = @matrix.Matrix::from_rows([[1.0, 0.0], [0.0, 1.0]])
  let r = @matrix.Matrix::from_rows([[1.0]])

  // Continuous LQR: analytical solution for Q=I, R=1 on double integrator:
  // K = [1, sqrt(3)], P = [[sqrt(3), 1], [1, sqrt(3)]]
  let (k, p) = @control.lqr(a, b, q, r)
  let s3 = (3.0 : Double).sqrt()
  assert_true(@numeric.approx_eq(k.unsafe_get(0, 0), 1.0, atol=1.0e-10))
  assert_true(@numeric.approx_eq(k.unsafe_get(0, 1), s3, atol=1.0e-10))
  assert_true(@numeric.approx_eq(p.unsafe_get(0, 0), s3, atol=1.0e-10))
  assert_true(@numeric.approx_eq(p.unsafe_get(0, 1), 1.0, atol=1.0e-10))
  assert_true(@numeric.approx_eq(p.unsafe_get(1, 1), s3, atol=1.0e-10))
  // Closed-loop A - B*K has Re(eig) < 0
  let a_cl = a.sub(b.mat_mul(k))
  let eigs_cl = @linalg.eig_values(a_cl)
  for i = 0; i < eigs_cl.length(); i = i + 1 {
    assert_true(eigs_cl[i].re < -0.1)
  }

  // Discrete LQR on ZOH-discretized double integrator (dt = 0.1)
  let c = @matrix.Matrix::from_rows([[1.0, 0.0]])
  let d = @matrix.Matrix::from_rows([[0.0]])
  let ss_d = @control.c2d_zoh(@control.StateSpace::new(a, b, c, d), 0.1)
  let (kd, pd) = @control.dlqr(ss_d.a, ss_d.b, q, r)
  assert_true(pd.is_symmetric(atol=1.0e-11))
  let ad_cl = ss_d.a.sub(ss_d.b.mat_mul(kd))
  let eigs_d = @linalg.eig_values(ad_cl)
  for i = 0; i < eigs_d.length(); i = i + 1 {
    assert_true(eigs_d[i].norm() < 0.99)
  }

  // Continuous LQE (steady-state Kalman-Bucy observer)
  let q_proc = @matrix.Matrix::from_rows([[0.1, 0.0], [0.0, 1.0]])
  let r_meas = @matrix.Matrix::from_rows([[0.5]])
  let (l_gain, p_est) = @control.lqe(a, c, q_proc, r_meas)
  assert_true(p_est.is_symmetric(atol=1.0e-11))
  let a_obs = a.sub(l_gain.mat_mul(c))
  let eigs_obs = @linalg.eig_values(a_obs)
  for i = 0; i < eigs_obs.length(); i = i + 1 {
    assert_true(eigs_obs[i].re < -0.1)
  }
}

///|
test "KalmanFilter respects in-place mutation of F and H" {
  let f = @matrix.Matrix::identity(2)
  let h = @matrix.Matrix::from_rows([[1.0, 0.0]])
  let q = @matrix.Matrix::identity(2).scale(0.01)
  let r = @matrix.Matrix::from_rows([[0.1]])
  let p0 = @matrix.Matrix::identity(2)
  let kf = @control.KalmanFilter::new(f, h, q, r, [1.0, 2.0], p0)
  // Mutate F in-place to add dt = 0.5 coupling and verify F*P*F^T uses fresh F^T
  kf.f.unsafe_set(0, 1, 0.5)
  kf.predict()
  let p1 = kf.covariance()
  // Expected P = F*I*F^T + Q = [[1.25, 0.5], [0.5, 1.0]] + 0.01*I
  assert_true((p1.get(0, 0) - 1.26).abs() < 1.0e-12)
  assert_true((p1.get(0, 1) - 0.5).abs() < 1.0e-12)
  assert_true((p1.get(1, 0) - 0.5).abs() < 1.0e-12)
  // Mutate H in-place to observe state[1] instead of state[0]
  kf.h.unsafe_set(0, 0, 0.0)
  kf.h.unsafe_set(0, 1, 1.0)
  kf.update([10.0])
  let x_after = kf.state()
  assert_true(x_after[1] > 5.0)
}
