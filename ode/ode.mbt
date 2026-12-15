///|
/// Ordinary Differential Equation (ODE) initial-value problem solvers:
/// - Classic fixed-step RK4
/// - Adaptive Dormand-Prince RK45 (5(4) pair with event zero-crossing detection)
/// - High-order adaptive Bulirsch-Stoer / Gragg extrapolation (`dop853`-grade 1e-13 accuracy)
/// - Implicit stiff BDF1/BDF2 solver with modified Newton iteration & cached LU.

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
  let y = y0.copy()
  let y_stage = Array::make(n, 0.0)
  let mut n_fev = 0
  let mut steps = 0
  while t < t1 - 1.0e-14 {
    let h = @cmp.minimum(dt, t1 - t)
    let half_h = 0.5 * h
    let k1 = f(t, y)
    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(i, y.unsafe_get(i) + half_h * k1.unsafe_get(i))
    }
    let k2 = f(t + half_h, y_stage)
    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(i, y.unsafe_get(i) + half_h * k2.unsafe_get(i))
    }
    let k3 = f(t + half_h, y_stage)
    for i = 0; i < n; i = i + 1 {
      y_stage.unsafe_set(i, y.unsafe_get(i) + h * k3.unsafe_get(i))
    }
    let k4 = f(t + h, y_stage)
    n_fev += 4
    let h6 = h / 6.0
    for i = 0; i < n; i = i + 1 {
      y.unsafe_set(
        i,
        y.unsafe_get(i) +
        h6 * (
          k1.unsafe_get(i) +
          2.0 * k2.unsafe_get(i) +
          2.0 * k3.unsafe_get(i) +
          k4.unsafe_get(i)
        ),
      )
    }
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
  // Pre-allocated reusable stage buffers eliminating per-step & per-bisection allocations
  let y_stage = Array::make(n, 0.0)
  let mut y_next = Array::make(n, 0.0)
  let y_ev = Array::make(n, 0.0)
  let inv_n = 1.0 / @cmp.maximum(1, n).to_double()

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
    let err_norm = (err_sq * inv_n).sqrt()
    if err_norm <= 1.0 {
      // Check event crossing on [t, t + h] using cubic Hermite interpolation in y_ev
      let mut stop_now = false
      match (event, ev_prev) {
        (Some(ef), Some(g0)) => {
          let g1 = ef(t + h, y_next)
          if g0 * g1 <= 0.0 && found_ev_t is None {
            let mut s_lo = 0.0
            let mut s_hi = 1.0
            let mut gl = g0
            let fill_interp = fn(s : Double) -> Unit {
              let s2 = s * s
              let s3 = s2 * s
              let h00 = 2.0 * s3 - 3.0 * s2 + 1.0
              let h10 = (s3 - 2.0 * s2 + s) * h
              let h01 = -2.0 * s3 + 3.0 * s2
              let h11 = (s3 - s2) * h
              for i = 0; i < n; i = i + 1 {
                y_ev.unsafe_set(
                  i,
                  h00 * y.unsafe_get(i) +
                  h10 * k1.unsafe_get(i) +
                  h01 * y_next.unsafe_get(i) +
                  h11 * k7.unsafe_get(i),
                )
              }
            }
            for _bi = 0; _bi < 40; _bi = _bi + 1 {
              let sm = 0.5 * (s_lo + s_hi)
              fill_interp(sm)
              let gm = ef(t + sm * h, y_ev)
              if gl * gm <= 0.0 {
                s_hi = sm
              } else {
                s_lo = sm
                gl = gm
              }
            }
            let s_star = 0.5 * (s_lo + s_hi)
            let te = t + s_star * h
            fill_interp(s_star)
            let ye = y_ev.copy()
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
/// Automatically adapts polynomial extrapolation order up to 12 for tight tolerances (e.g. `1e-12`),
/// using preallocated flat Neville tableau and midpoint scratch buffers (zero per-step tableau allocs).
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
  let y = y0.copy()
  let mut h = @cmp.minimum(0.1 * (t1 - t0), 0.2)
  let mut n_fev = 0
  let mut n_steps = 0
  let n_seq : FixedArray[Int] = [2, 4, 6, 8, 10, 12, 14]
  let inv_n = 1.0 / @cmp.maximum(1, n).to_double()

  // Precompute Neville extrapolation inverse factors 1 / ((n_k / n_{k-j})^2 - 1)
  let inv_fac = FixedArray::make(49, 0.0)
  for k = 1; k < 7; k = k + 1 {
    let mk = n_seq.unsafe_get(k).to_double()
    for j = 1; j <= k; j = j + 1 {
      let ratio = mk / n_seq.unsafe_get(k - j).to_double()
      inv_fac.unsafe_set(k * 7 + j, 1.0 / (ratio * ratio - 1.0))
    }
  }

  // Preallocated scratch buffers for modified midpoint & 2-row flat Neville tableau
  let mut z0 = Array::make(n, 0.0)
  let mut z1 = Array::make(n, 0.0)
  let mut z2 = Array::make(n, 0.0)
  let mut row_prev = FixedArray::make(7 * n, 0.0)
  let mut row_cur = FixedArray::make(7 * n, 0.0)

  let mod_midpoint_into = fn(
    y_start : Array[Double],
    t_start : Double,
    h_tot : Double,
    m : Int,
    dst : FixedArray[Double],
  ) -> Unit {
    let sub = h_tot / m.to_double()
    let sub2 = 2.0 * sub
    for i = 0; i < n; i = i + 1 {
      z0.unsafe_set(i, y_start.unsafe_get(i))
    }
    let f0 = f(t_start, z0)
    n_fev += 1
    for i = 0; i < n; i = i + 1 {
      z1.unsafe_set(i, z0.unsafe_get(i) + sub * f0.unsafe_get(i))
    }
    for k = 1; k < m; k = k + 1 {
      let fk = f(t_start + k.to_double() * sub, z1)
      n_fev += 1
      for i = 0; i < n; i = i + 1 {
        z2.unsafe_set(i, z0.unsafe_get(i) + sub2 * fk.unsafe_get(i))
      }
      let tmp = z0
      z0 = z1
      z1 = z2
      z2 = tmp
    }
    let fn_end = f(t_start + h_tot, z1)
    n_fev += 1
    for i = 0; i < n; i = i + 1 {
      dst.unsafe_set(
        i,
        0.5 * (z1.unsafe_get(i) + z0.unsafe_get(i) + sub * fn_end.unsafe_get(i)),
      )
    }
  }

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    if t + h > t1 {
      h = t1 - t
    }
    let mut accepted = false
    let mut next_h = h
    let mut best_col = 0
    for k = 0; k < 7; k = k + 1 {
      let mk = n_seq.unsafe_get(k)
      mod_midpoint_into(y, t, h, mk, row_cur)
      for j = 1; j <= k; j = j + 1 {
        let f_inv = inv_fac.unsafe_get(k * 7 + j)
        let prev_off = (j - 1) * n
        let cur_off = j * n
        for i = 0; i < n; i = i + 1 {
          let pk = row_cur.unsafe_get(prev_off + i)
          let pkm1 = row_prev.unsafe_get(prev_off + i)
          row_cur.unsafe_set(cur_off + i, pk + (pk - pkm1) * f_inv)
        }
      }
      if k >= 2 {
        let cur_off = k * n
        let prev_off = (k - 1) * n
        let mut err_sq = 0.0
        for i = 0; i < n; i = i + 1 {
          let ci = row_cur.unsafe_get(cur_off + i)
          let pi = row_cur.unsafe_get(prev_off + i)
          let sc = atol + rtol * @cmp.maximum(y.unsafe_get(i).abs(), ci.abs())
          let r = (ci - pi) / sc
          err_sq += r * r
        }
        let err = (err_sq * inv_n).sqrt()
        if err <= 1.0 {
          best_col = k
          accepted = true
          if k <= 3 {
            next_h = h * 1.4
          }
          break
        }
      }
      let tmp_row = row_prev
      row_prev = row_cur
      row_cur = tmp_row
    }
    if accepted {
      let off = best_col * n
      for i = 0; i < n; i = i + 1 {
        y.unsafe_set(i, row_cur.unsafe_get(off + i))
      }
      t += h
      h = next_h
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
/// Forward-difference `n`-eval Jacobian reusing baseline `f0 = f(t, z)` into flat `j_out` (`n * n`).
fn forward_jac_into(
  f : (Double, Array[Double]) -> Array[Double],
  t : Double,
  z : Array[Double],
  f0 : Array[Double],
  z_pert : Array[Double],
  j_out : FixedArray[Double],
  n : Int,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    z_pert.unsafe_set(i, z.unsafe_get(i))
  }
  for col = 0; col < n; col = col + 1 {
    let zc = z.unsafe_get(col)
    let eps = @numeric.SQRT_EPS * @cmp.maximum(1.0, zc.abs())
    z_pert.unsafe_set(col, zc + eps)
    let fp = f(t, z_pert)
    z_pert.unsafe_set(col, zc)
    let inv_eps = 1.0 / eps
    for row = 0; row < n; row = row + 1 {
      j_out.unsafe_set(row * n + col, (fp.unsafe_get(row) - f0.unsafe_get(row)) * inv_eps)
    }
  }
}

///|
/// Implicit stiff BDF (Backward Differentiation Formula, BDF1 startup + BDF2) solver
/// with modified Newton iteration, forward-diff Jacobian, and cached LU across iterations/steps.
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

  // Reusable scratch buffers and cached Jacobian/LU
  let rhs_const = FixedArray::make(n, 0.0)
  let z_pert = Array::make(n, 0.0)
  let neg_g = Array::make(n, 0.0)
  let j_f = FixedArray::make(n * n, 0.0)
  let mut has_jac = false
  let mut cached_lu : @linalg.LuResult? = None
  let mut lu_beta_h = 0.0
  let mut jac_age = 0

  let build_lu_mat = fn(bh : Double) -> @linalg.LuResult raise @numeric.NumericError {
    let jmat = @matrix.Matrix::zeros(n, n)
    for i = 0; i < n; i = i + 1 {
      let row_off = i * n
      for j = 0; j < n; j = j + 1 {
        let d = if i == j { 1.0 } else { 0.0 }
        jmat.unsafe_set(i, j, d - bh * j_f.unsafe_get(row_off + j))
      }
    }
    @linalg.lu(jmat)
  }

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    let h = @cmp.minimum(h_step, t1 - t)
    let t_next = t + h
    let use_bdf2 = n_steps >= 1
    let beta_h = if !use_bdf2 {
      for i = 0; i < n; i = i + 1 {
        rhs_const.unsafe_set(i, y_curr.unsafe_get(i))
      }
      h
    } else {
      let r = h / h_prev
      let denom = 1.0 + 2.0 * r
      let a0 = (1.0 + r) * (1.0 + r) / denom
      let a1 = -(r * r) / denom
      for i = 0; i < n; i = i + 1 {
        rhs_const.unsafe_set(i, a0 * y_curr.unsafe_get(i) + a1 * y_prev.unsafe_get(i))
      }
      h * (1.0 + r) / denom
    }
    // Solve nonlinear implicit equation G(z) = z - rhs_const - beta_h * f(t_next, z) = 0
    let z = y_curr.copy()
    let mut refreshed_this_step = false
    let mut prev_gnorm = 1.0e300
    for nw = 0; nw < 12; nw = nw + 1 {
      let fz = f(t_next, z)
      n_fev += 1
      let mut gnorm_sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let gi = z.unsafe_get(i) - rhs_const.unsafe_get(i) - beta_h * fz.unsafe_get(i)
        neg_g.unsafe_set(i, -gi)
        gnorm_sq += gi * gi
      }
      let gnorm = gnorm_sq.sqrt()
      if gnorm <= tol {
        break
      }
      let slow = nw > 0 && gnorm > 0.5 * prev_gnorm
      prev_gnorm = gnorm
      let need_jac = !has_jac || jac_age >= 10 || (slow && !refreshed_this_step)
      if need_jac {
        forward_jac_into(f, t_next, z, fz, z_pert, j_f, n)
        n_fev += n
        has_jac = true
        jac_age = 0
        refreshed_this_step = true
        cached_lu = Some(build_lu_mat(beta_h))
        lu_beta_h = beta_h
      } else {
        let ratio = if lu_beta_h > 0.0 { beta_h / lu_beta_h } else { 0.0 }
        let need_lu = match cached_lu {
          None => true
          Some(_) => ratio < 0.7 || ratio > 1.3 || (slow && (ratio - 1.0).abs() > 1.0e-12)
        }
        if need_lu {
          cached_lu = Some(build_lu_mat(beta_h))
          lu_beta_h = beta_h
        }
      }
      let fac = match cached_lu {
        Some(lu_f) => lu_f
        None => {
          let lu_f = build_lu_mat(beta_h)
          cached_lu = Some(lu_f)
          lu_beta_h = beta_h
          lu_f
        }
      }
      let dz = @linalg.lu_solve(fac, neg_g)
      let mut snorm_sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let d = dz.unsafe_get(i)
        z.unsafe_set(i, z.unsafe_get(i) + d)
        snorm_sq += d * d
      }
      if snorm_sq.sqrt() <= tol {
        break
      }
    }
    jac_age += 1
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
