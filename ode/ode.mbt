///|
/// Ordinary Differential Equation (ODE) initial-value problem solvers:
/// - Classic fixed-step RK4
/// - Adaptive Dormand-Prince RK45 (5(4) pair with event zero-crossing detection)
/// - High-order adaptive Bulirsch-Stoer / Gragg extrapolation (`dop853`-grade 1e-13 accuracy)
/// - Implicit stiff BDF1/BDF2 solver with Newton iteration.

///|
/// Solution trajectory and diagnostics of an ODE initial value problem `dy/dt = f(t, y)`.
#derive(Debug)
pub struct OdeSolution {
  t : Array[Double]
  y : Array[Array[Double]]
  n_fev : Int
  n_steps : Int
  event_t : Double?
  event_y : Array[Double]?
  success : Bool
}

///|
/// Classic fixed-step 4th-order Runge-Kutta (`RK4`) on `[t0, t1]` with step `dt`.
pub fn rk4(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  dt : Double,
) -> OdeSolution raise @numeric.NumericError {
  if dt <= 0.0 || t1 < t0 {
    raise @numeric.InvalidInput("ode::rk4: requires dt > 0 and t1 >= t0")
  }
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [y0.copy()]
  let mut t = t0
  let mut y = y0.copy()
  let mut n_fev = 0
  let mut steps = 0
  while t < t1 - 1.0e-14 {
    let h = @cmp.minimum(dt, t1 - t)
    let k1 = f(t, y)
    let y2 = Array::makei(n, fn(i) { y[i] + 0.5 * h * k1[i] })
    let k2 = f(t + 0.5 * h, y2)
    let y3 = Array::makei(n, fn(i) { y[i] + 0.5 * h * k2[i] })
    let k3 = f(t + 0.5 * h, y3)
    let y4 = Array::makei(n, fn(i) { y[i] + h * k3[i] })
    let k4 = f(t + h, y4)
    n_fev += 4
    y = Array::makei(n, fn(i) {
      y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
    })
    t += h
    steps += 1
    ts.push(t)
    ys.push(y.copy())
  }
  { t: ts, y: ys, n_fev, n_steps: steps, event_t: None, event_y: None, success: true }
}

///|
/// Adaptive Dormand-Prince 5(4) Runge-Kutta (`RK45`) with optional terminal event detection
/// (triggers when `event(t, y)` changes sign and refines the crossing via bisection).
pub fn rk45(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-7,
  atol? : Double = 1.0e-10,
  max_steps? : Int = 10000,
  event? : (Double, Array[Double]) -> Double,
  terminal_event? : Bool = true,
) -> OdeSolution raise @numeric.NumericError {
  if t1 < t0 || rtol <= 0.0 || atol <= 0.0 {
    raise @numeric.InvalidInput("ode::rk45: invalid time span or tolerances")
  }
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [y0.copy()]
  let mut t = t0
  let mut y = y0.copy()
  let mut h = @cmp.minimum(0.05 * (t1 - t0), 0.1)
  if h <= 0.0 {
    return { t: ts, y: ys, n_fev: 0, n_steps: 0, event_t: None, event_y: None, success: true }
  }
  let mut k1 = f(t, y)
  let mut n_fev = 1
  let mut n_steps = 0
  let mut ev_prev = match event {
    Some(ef) => Some(ef(t, y))
    None => None
  }
  let mut found_ev_t : Double? = None
  let mut found_ev_y : Array[Double]? = None
  // Pre-allocated reusable stage buffer eliminating 5 array allocations per RK45 step
  let y_stage = Array::make(n, 0.0)
  let mut y_next = Array::make(n, 0.0)

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    if t + h > t1 {
      h = t1 - t
    }
    // Dormand-Prince 5(4) stages using pre-allocated y_stage
    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(i, y.unsafe_get(i) + h * (1.0 / 5.0) * k1.unsafe_get(i))
    }
    let k2 = f(t + h / 5.0, y_stage)

    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(
        i,
        y.unsafe_get(i) +
        h * (3.0 / 40.0 * k1.unsafe_get(i) + 9.0 / 40.0 * k2.unsafe_get(i)),
      )
    }
    let k3 = f(t + 3.0 * h / 10.0, y_stage)

    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(
        i,
        y.unsafe_get(i) +
        h * (
          44.0 / 45.0 * k1.unsafe_get(i) -
          56.0 / 15.0 * k2.unsafe_get(i) +
          32.0 / 9.0 * k3.unsafe_get(i)
        ),
      )
    }
    let k4 = f(t + 4.0 * h / 5.0, y_stage)

    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(
        i,
        y.unsafe_get(i) +
        h * (
          19372.0 / 6561.0 * k1.unsafe_get(i) -
          25360.0 / 2187.0 * k2.unsafe_get(i) +
          64448.0 / 6561.0 * k3.unsafe_get(i) -
          212.0 / 729.0 * k4.unsafe_get(i)
        ),
      )
    }
    let k5 = f(t + 8.0 * h / 9.0, y_stage)

    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(
        i,
        y.unsafe_get(i) +
        h * (
          9017.0 / 3168.0 * k1.unsafe_get(i) -
          355.0 / 33.0 * k2.unsafe_get(i) +
          46732.0 / 5247.0 * k3.unsafe_get(i) +
          49.0 / 176.0 * k4.unsafe_get(i) -
          5103.0 / 18656.0 * k5.unsafe_get(i)
        ),
      )
    }
    let k6 = f(t + h, y_stage)

    // 5th-order solution into reusable y_next
    for i = 0; i < n; i = i + 1 {
      y_next.unsafe_set(
        i,
        y.unsafe_get(i) +
        h * (
          35.0 / 384.0 * k1.unsafe_get(i) +
          500.0 / 1113.0 * k3.unsafe_get(i) +
          125.0 / 192.0 * k4.unsafe_get(i) -
          2187.0 / 6784.0 * k5.unsafe_get(i) +
          11.0 / 84.0 * k6.unsafe_get(i)
        ),
      )
    }
    let k7 = f(t + h, y_next)
    n_fev += 6

    // Error estimate (difference between 5th and 4th order)
    let mut err_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let e = h * (
          71.0 / 57600.0 * k1.unsafe_get(i) -
          71.0 / 16695.0 * k3.unsafe_get(i) +
          71.0 / 1920.0 * k4.unsafe_get(i) -
          17253.0 / 339200.0 * k5.unsafe_get(i) +
          22.0 / 525.0 * k6.unsafe_get(i) -
          1.0 / 40.0 * k7.unsafe_get(i)
        )
      let sc = atol + rtol * @cmp.maximum(y.unsafe_get(i).abs(), y_next.unsafe_get(i).abs())
      let r = e / sc
      err_sq += r * r
    }
    let err_norm = (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
    if err_norm <= 1.0 {
      // Check event crossing on [t, t + h] using cubic Hermite interpolation
      let mut stop_now = false
      match (event, ev_prev) {
        (Some(ef), Some(g0)) => {
          let g1 = ef(t + h, y_next)
          if g0 * g1 <= 0.0 && found_ev_t is None {
            // Bisect on cubic Hermite interpolant between (t, y, k1) and (t+h, y_next, k7)
            let mut s_lo = 0.0
            let mut s_hi = 1.0
            let mut gl = g0
            let interp_y = fn(s : Double) -> Array[Double] {
              let s2 = s * s
              let s3 = s2 * s
              let h00 = 2.0 * s3 - 3.0 * s2 + 1.0
              let h10 = s3 - 2.0 * s2 + s
              let h01 = -2.0 * s3 + 3.0 * s2
              let h11 = s3 - s2
              Array::makei(n, fn(i) {
                h00 * y[i] + h10 * h * k1[i] + h01 * y_next[i] + h11 * h * k7[i]
              })
            }
            for _bi = 0; _bi < 40; _bi = _bi + 1 {
              let sm = 0.5 * (s_lo + s_hi)
              let gm = ef(t + sm * h, interp_y(sm))
              if gl * gm <= 0.0 {
                s_hi = sm
              } else {
                s_lo = sm
                gl = gm
              }
            }
            let s_star = 0.5 * (s_lo + s_hi)
            let te = t + s_star * h
            let ye = interp_y(s_star)
            found_ev_t = Some(te)
            found_ev_y = Some(ye)
            if terminal_event {
              ts.push(te)
              ys.push(ye)
              n_steps += 1
              stop_now = true
            }
          }
          ev_prev = Some(g1)
        }
        _ => ()
      }
      if stop_now {
        return {
          t: ts,
          y: ys,
          n_fev,
          n_steps,
          event_t: found_ev_t,
          event_y: found_ev_y,
          success: true,
        }
      }
      t += h
      let prev_y = y
      y = y_next
      y_next = prev_y
      k1 = k7 // FSAL
      n_steps += 1
      ts.push(t)
      ys.push(y.copy())
      let factor = if err_norm == 0.0 {
        5.0
      } else {
        @numeric.clamp(0.9 * @math.pow(err_norm, -0.2), 0.2, 5.0)
      }
      h *= factor
    } else {
      let factor = @numeric.clamp(0.9 * @math.pow(err_norm, -0.25), 0.1, 0.5)
      h *= factor
      if h < 1.0e-15 {
        return {
          t: ts,
          y: ys,
          n_fev,
          n_steps,
          event_t: found_ev_t,
          event_y: found_ev_y,
          success: false,
        }
      }
    }
  }
  {
    t: ts,
    y: ys,
    n_fev,
    n_steps,
    event_t: found_ev_t,
    event_y: found_ev_y,
    success: t >= t1 - 1.0e-12,
  }
}

///|
/// High-order adaptive Gragg-Bulirsch-Stoer Richardson extrapolation ODE solver (`dop853`-grade accuracy).
/// Automatically adapts polynomial extrapolation order up to 12 for tight tolerances (e.g. `1e-12`).
pub fn dop853(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-11,
  atol? : Double = 1.0e-13,
  max_steps? : Int = 5000,
) -> OdeSolution raise @numeric.NumericError {
  if t1 < t0 || rtol <= 0.0 || atol <= 0.0 {
    raise @numeric.InvalidInput("ode::dop853: invalid time span or tolerances")
  }
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [y0.copy()]
  let mut t = t0
  let mut y = y0.copy()
  let mut h = @cmp.minimum(0.1 * (t1 - t0), 0.2)
  let mut n_fev = 0
  let mut n_steps = 0
  let n_seq : FixedArray[Int] = [2, 4, 6, 8, 10, 12, 14]

  // Modified midpoint rule with `m` substeps over interval `[t, t + h]`
  let mod_midpoint = fn(
    y_start : Array[Double],
    t_start : Double,
    h_tot : Double,
    m : Int,
  ) -> Array[Double] {
    let sub = h_tot / m.to_double()
    let mut z0 = y_start.copy()
    let f0 = f(t_start, z0)
    n_fev += 1
    let mut z1 = Array::makei(n, fn(i) { z0[i] + sub * f0[i] })
    for k = 1; k < m; k = k + 1 {
      let fk = f(t_start + k.to_double() * sub, z1)
      n_fev += 1
      let z2 = Array::makei(n, fn(i) { z0[i] + 2.0 * sub * fk[i] })
      z0 = z1
      z1 = z2
    }
    let fn_end = f(t_start + h_tot, z1)
    n_fev += 1
    Array::makei(n, fn(i) { 0.5 * (z1[i] + z0[i] + sub * fn_end[i]) })
  }

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    if t + h > t1 {
      h = t1 - t
    }
    // Bulirsch-Stoer Neville polynomial extrapolation tableau
    let tab : Array[Array[Array[Double]]] = []
    let mut accepted = false
    let mut next_h = h
    let mut best_y = y.copy()
    for k = 0; k < 7; k = k + 1 {
      let mk = n_seq[k]
      let row : Array[Array[Double]] = [mod_midpoint(y, t, h, mk)]
      for j = 1; j <= k; j = j + 1 {
        let ratio = (mk.to_double() / n_seq[k - j].to_double())
        let fac = ratio * ratio - 1.0
        let prev_k = row[j - 1]
        let prev_km1 = tab[k - 1][j - 1]
        row.push(
          Array::makei(n, fn(i) { prev_k[i] + (prev_k[i] - prev_km1[i]) / fac }),
        )
      }
      tab.push(row)
      if k >= 2 {
        let cur = row[k]
        let prev = row[k - 1]
        let mut err_sq = 0.0
        for i = 0; i < n; i = i + 1 {
          let sc = atol + rtol * @cmp.maximum(y[i].abs(), cur[i].abs())
          let r = (cur[i] - prev[i]) / sc
          err_sq += r * r
        }
        let err = (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
        if err <= 1.0 {
          best_y = cur
          accepted = true
          if k <= 3 {
            next_h = h * 1.4
          }
          break
        }
      }
    }
    if accepted {
      t += h
      h = next_h
      y = best_y
      n_steps += 1
      ts.push(t)
      ys.push(y.copy())
    } else {
      h *= 0.5
      if h < 1.0e-15 {
        return { t: ts, y: ys, n_fev, n_steps, event_t: None, event_y: None, success: false }
      }
    }
  }
  {
    t: ts,
    y: ys,
    n_fev,
    n_steps,
    event_t: None,
    event_y: None,
    success: t >= t1 - 1.0e-12,
  }
}

///|
/// Implicit stiff BDF (Backward Differentiation Formula, BDF1 startup + BDF2) solver
/// with Newton iteration for stiff chemical kinetics, diffusion, and electrochemical ODEs.
pub fn bdf(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  dt? : Double,
  tol? : Double = 1.0e-9,
  max_steps? : Int = 20000,
) -> OdeSolution raise @numeric.NumericError {
  if t1 < t0 {
    raise @numeric.InvalidInput("ode::bdf: requires t1 >= t0")
  }
  let n = y0.length()
  let h_step = match dt {
    Some(v) => v
    None => (t1 - t0) / 200.0
  }
  if h_step <= 0.0 {
    raise @numeric.InvalidInput("ode::bdf: step size must be > 0")
  }
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [y0.copy()]
  let mut t = t0
  let mut y_curr = y0.copy()
  let mut y_prev = y0.copy()
  let mut h_prev = h_step
  let mut n_fev = 0
  let mut n_steps = 0

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    let h = @cmp.minimum(h_step, t1 - t)
    let t_next = t + h
    let use_bdf2 = n_steps >= 1
    // BDF1: y_{n+1} - h * f(t_{n+1}, y_{n+1}) = y_n
    // Variable-step BDF2: y_{n+1} - alpha0*y_n - alpha1*y_{n-1} - beta*h*f(t_{n+1}, y_{n+1}) = 0
    let (rhs_const, beta_h) = if !use_bdf2 {
      (y_curr.copy(), h)
    } else {
      let r = h / h_prev
      let denom = 1.0 + 2.0 * r
      let a0 = (1.0 + r) * (1.0 + r) / denom
      let a1 = -(r * r) / denom
      let bh = h * (1.0 + r) / denom
      (Array::makei(n, fn(i) { a0 * y_curr[i] + a1 * y_prev[i] }), bh)
    }
    // Solve nonlinear implicit equation G(z) = z - rhs_const - beta_h * f(t_next, z) = 0
    let z = y_curr.copy()
    for _nw = 0; _nw < 12; _nw = _nw + 1 {
      let fz = f(t_next, z)
      n_fev += 1
      let g = Array::makei(n, fn(i) { z[i] - rhs_const[i] - beta_h * fz[i] })
      let mut gnorm = 0.0
      for v in g {
        gnorm += v * v
      }
      if gnorm.sqrt() <= tol {
        break
      }
      // Build Jacobian I - beta_h * df/dy via finite differences
      let j_f = @numeric.numerical_jacobian(fn(v) { f(t_next, v) }, z)
      n_fev += 2 * n
      let jmat = @matrix.Matrix::zeros(n, n)
      for i = 0; i < n; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          let diag = if i == j { 1.0 } else { 0.0 }
          jmat.unsafe_set(i, j, diag - beta_h * j_f[i][j])
        }
      }
      let neg_g = g.map(fn(v) { -v })
      let dz = @linalg.solve(jmat, neg_g)
      let mut snorm = 0.0
      for i = 0; i < n; i = i + 1 {
        z[i] += dz[i]
        snorm += dz[i] * dz[i]
      }
      if snorm.sqrt() <= tol {
        break
      }
    }
    y_prev = y_curr
    y_curr = z
    h_prev = h
    t = t_next
    n_steps += 1
    ts.push(t)
    ys.push(y_curr.copy())
  }
  let reached = (t1 - t).abs() <= 1.0e-12 * @cmp.maximum(1.0, t1.abs())
  { t: ts, y: ys, n_fev, n_steps, event_t: None, event_y: None, success: reached }
}
