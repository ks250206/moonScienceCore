///|
/// Variable-step, variable-order adaptive stiff BDF solver (BDF1–BDF5)
/// with exact variable-step Lagrange differentiation weights, forward-diff Jacobian,
/// cached LU across steps, divided-difference error/order control,
/// and online multi-event directional `rk45_events`.

///|
/// Compute variable-step BDF(k) weights `(alpha_0, alphas[0..k])` into `alphas` scratch
/// for candidate time `t_next` and history times `hist_t` (newest-first).
fn bdf_variable_weights_into(
  t_next : Double,
  hist_t : Array[Double],
  k : Int,
  tau : FixedArray[Double],
  alphas : FixedArray[Double],
) -> Double {
  let h = t_next - hist_t.unsafe_get(0)
  let inv_h = 1.0 / h
  let mut alpha0 = 0.0
  for j = 0; j < k; j = j + 1 {
    let tj = (t_next - hist_t.unsafe_get(j)) * inv_h
    tau.unsafe_set(j, tj)
    alpha0 += 1.0 / tj
  }
  for j = 0; j < k; j = j + 1 {
    let tj = tau.unsafe_get(j)
    let mut prod = 1.0
    for m = 0; m < k; m = m + 1 {
      if m != j {
        let tm = tau.unsafe_get(m)
        prod *= tm / (tm - tj)
      }
    }
    alphas.unsafe_set(j, -prod / tj)
  }
  alpha0
}

///|
/// Lagrange extrapolation to `t_next` using the `m` most recent history points into `out`.
fn lagrange_extrapolate_into(
  t_next : Double,
  hist_t : Array[Double],
  hist_y : Array[Array[Double]],
  m : Int,
  n : Int,
  out : Array[Double],
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, 0.0)
  }
  for j = 0; j < m; j = j + 1 {
    let tj = hist_t.unsafe_get(j)
    let mut w = 1.0
    for r = 0; r < m; r = r + 1 {
      if r != j {
        let tr = hist_t.unsafe_get(r)
        w *= (t_next - tr) / (tj - tr)
      }
    }
    let yj = hist_y.unsafe_get(j)
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, out.unsafe_get(i) + w * yj.unsafe_get(i))
    }
  }
}

///|
/// Estimate the local truncation error norm of order `q` using the `(q+1)`-th
/// Newton divided difference evaluated over `[t_next, hist_t[0..q]]` using scratch buffers.
fn divided_diff_lte_norm(
  t_next : Double,
  y_next : Array[Double],
  hist_t : Array[Double],
  hist_y : Array[Array[Double]],
  q : Int,
  rtol : Double,
  atol : Double,
  ts_dd : FixedArray[Double],
  dd : FixedArray[Double],
  tau_scratch : FixedArray[Double],
  alpha_scratch : FixedArray[Double],
) -> Double {
  let m = q + 2
  let n = y_next.length()
  ts_dd.unsafe_set(0, t_next)
  for j = 1; j < m; j = j + 1 {
    ts_dd.unsafe_set(j, hist_t.unsafe_get(j - 1))
  }
  let h = t_next - hist_t.unsafe_get(0)
  let alpha0 = bdf_variable_weights_into(t_next, hist_t, q, tau_scratch, alpha_scratch)
  let mut time_prod = h / alpha0
  for j = 1; j <= q; j = j + 1 {
    time_prod *= (t_next - ts_dd.unsafe_get(j)).abs()
  }
  let y0 = hist_y.unsafe_get(0)
  let mut err_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let yni = y_next.unsafe_get(i)
    dd.unsafe_set(0, yni)
    for j = 1; j < m; j = j + 1 {
      dd.unsafe_set(j, hist_y.unsafe_get(j - 1).unsafe_get(i))
    }
    for level = 1; level < m; level = level + 1 {
      for j = m - 1; j >= level; j = j - 1 {
        dd.unsafe_set(
          j,
          (dd.unsafe_get(j) - dd.unsafe_get(j - 1)) /
          (ts_dd.unsafe_get(j) - ts_dd.unsafe_get(j - level)),
        )
      }
    }
    let lte_i = time_prod * dd.unsafe_get(m - 1).abs()
    let sc = atol + rtol * @cmp.maximum(yni.abs(), y0.unsafe_get(i).abs())
    let r = lte_i / sc
    err_sq += r * r
  }
  (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
}

///|
/// Variable-step, variable-order adaptive implicit BDF solver (BDF1 through BDF5,
/// configurable via `max_order` in `1..=5`, default `5`).
/// Uses exact variable-step Lagrange differentiation weights, forward-difference Jacobian,
/// modified Newton iteration with cached LU reuse across steps, and divided-difference
/// local error & order control.
pub fn bdf_adaptive(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-5,
  atol? : Double = 1.0e-8,
  h_init? : Double,
  max_order? : Int = 5,
  max_steps? : Int = 10000,
) -> OdeSolution raise @numeric.NumericError {
  if t1 < t0 || rtol <= 0.0 || atol <= 0.0 || max_order < 1 || max_order > 5 {
    raise @numeric.InvalidInput(
      "ode::bdf_adaptive: invalid time span, tolerances, or max_order (must be 1..5)",
    )
  }
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [y0.copy()]
  if t1 == t0 {
    return {
      t: ts,
      y: ys,
      n_fev: 0,
      n_steps: 0,
      event_t: None,
      event_y: None,
      success: true,
    }
  }
  let mut t = t0
  let hist_t : Array[Double] = [t0]
  let hist_y : Array[Array[Double]] = [y0.copy()]
  let max_hist = max_order + 2
  let mut order = 1
  let mut steps_at_order = 0
  let mut h = match h_init {
    Some(v) => v
    None => @cmp.minimum(1.0e-4 * (t1 - t0), 1.0e-3)
  }
  if h <= 0.0 {
    return {
      t: ts,
      y: ys,
      n_fev: 0,
      n_steps: 0,
      event_t: None,
      event_y: None,
      success: true,
    }
  }
  let mut n_fev = 0
  let mut n_steps = 0
  let inv_n = 1.0 / @cmp.maximum(1, n).to_double()

  // Reusable scratch buffers and cached Jacobian + LU across steps
  let j_f = FixedArray::make(n * n, 0.0)
  let mut has_jac = false
  let mut jac_age = 0
  let mut cached_lu : @linalg.LuResult? = None
  let mut lu_beta_h = 0.0
  let z_pert = Array::make(n, 0.0)
  let neg_g = Array::make(n, 0.0)
  let rhs_c = FixedArray::make(n, 0.0)
  let y_pred = Array::make(n, 0.0)
  let tau_buf = FixedArray::make(8, 0.0)
  let alpha_buf = FixedArray::make(8, 0.0)
  let ts_dd = FixedArray::make(8, 0.0)
  let dd_buf = FixedArray::make(8, 0.0)

  let build_lu = fn(beta_h : Double) -> @linalg.LuResult? raise @numeric.NumericError {
    let jmat = @matrix.Matrix::zeros(n, n)
    for i = 0; i < n; i = i + 1 {
      let row_off = i * n
      for j = 0; j < n; j = j + 1 {
        let d = if i == j { 1.0 } else { 0.0 }
        jmat.unsafe_set(i, j, d - beta_h * j_f.unsafe_get(row_off + j))
      }
    }
    try { Some(@linalg.lu(jmat)) } catch { _ => None }
  }

  let solve_bdf_step = fn(
    t_next : Double,
    rhs_const : FixedArray[Double],
    beta_h : Double,
    y_guess : Array[Double],
  ) -> (Array[Double], Bool) raise @numeric.NumericError {
    let mut refreshed = false
    for _attempt = 0; _attempt < 2; _attempt = _attempt + 1 {
      let mut f_first : Array[Double]? = None
      if !has_jac || jac_age >= 8 || refreshed {
        let f0 = f(t_next, y_guess)
        n_fev += 1
        forward_jac_into(f, t_next, y_guess, f0, z_pert, j_f, n)
        n_fev += n
        has_jac = true
        jac_age = 0
        refreshed = true
        f_first = Some(f0)
        cached_lu = build_lu(beta_h)
        lu_beta_h = beta_h
      } else {
        let ratio = if lu_beta_h > 0.0 { beta_h / lu_beta_h } else { 0.0 }
        let need_lu = match cached_lu {
          None => true
          Some(_) => ratio < 0.7 || ratio > 1.3
        }
        if need_lu {
          cached_lu = build_lu(beta_h)
          lu_beta_h = beta_h
        }
      }
      match cached_lu {
        None => {
          if refreshed {
            return (y_guess.copy(), false)
          }
          refreshed = true
        }
        Some(fac) => {
          let z = y_guess.copy()
          let mut prev_norm = 1.0e30
          let mut diverged = false
          for nw = 0; nw < 8; nw = nw + 1 {
            let fz = if nw == 0 {
              match f_first {
                Some(f0) => f0
                None => {
                  n_fev += 1
                  f(t_next, z)
                }
              }
            } else {
              n_fev += 1
              f(t_next, z)
            }
            for i = 0; i < n; i = i + 1 {
              neg_g.unsafe_set(
                i,
                -(z.unsafe_get(i) - rhs_const.unsafe_get(i) - beta_h * fz.unsafe_get(i)),
              )
            }
            let dz = @linalg.lu_solve(fac, neg_g)
            let mut snorm_sq = 0.0
            for i = 0; i < n; i = i + 1 {
              let zi = z.unsafe_get(i) + dz.unsafe_get(i)
              z.unsafe_set(i, zi)
              let sc = atol + rtol * zi.abs()
              let r = dz.unsafe_get(i) / sc
              snorm_sq += r * r
            }
            let snorm = (snorm_sq * inv_n).sqrt()
            if snorm <= 0.05 {
              jac_age += 1
              return (z, true)
            }
            if nw > 0 && snorm > 0.9 * prev_norm {
              diverged = true
              break
            }
            prev_norm = snorm
          }
          if refreshed || !diverged {
            return (z, false)
          }
          refreshed = true
        }
      }
    }
    (y_guess.copy(), false)
  }

  let rhs_half = FixedArray::make(n, 0.0)
  while t < t1 - 1.0e-14 && n_steps < max_steps {
    if t + h > t1 {
      h = t1 - t
    }
    let t_next = t + h
    if n_steps == 0 {
      // BDF1 startup step with step-doubling error check
      let y0_cur = hist_y.unsafe_get(0)
      for i = 0; i < n; i = i + 1 {
        rhs_c.unsafe_set(i, y0_cur.unsafe_get(i))
      }
      let (z_full, ok1) = solve_bdf_step(t_next, rhs_c, h, y0_cur)
      let (z_half, ok2) = solve_bdf_step(t + 0.5 * h, rhs_c, 0.5 * h, y0_cur)
      for i = 0; i < n; i = i + 1 {
        rhs_half.unsafe_set(i, z_half.unsafe_get(i))
      }
      let (z_two, ok3) = solve_bdf_step(t_next, rhs_half, 0.5 * h, z_half)
      if ok1 && ok2 && ok3 {
        let mut err_sq = 0.0
        for i = 0; i < n; i = i + 1 {
          let sc = atol +
            rtol * @cmp.maximum(y0_cur.unsafe_get(i).abs(), z_two.unsafe_get(i).abs())
          let r = (z_two.unsafe_get(i) - z_full.unsafe_get(i)) / sc
          err_sq += r * r
        }
        let err = (err_sq * inv_n).sqrt()
        if err <= 1.0 {
          t = t_next
          hist_t.insert(0, t)
          hist_y.insert(0, z_two.copy())
          n_steps += 1
          steps_at_order += 1
          ts.push(t)
          ys.push(z_two)
          h *= @numeric.clamp(0.9 / @cmp.maximum(0.1, err.sqrt()), 0.5, 2.0)
        } else {
          h *= 0.5
          has_jac = false
          cached_lu = None
        }
      } else {
        h *= 0.5
        has_jac = false
        cached_lu = None
      }
    } else {
      let k = @cmp.minimum(order, hist_t.length())
      let alpha0 = bdf_variable_weights_into(t_next, hist_t, k, tau_buf, alpha_buf)
      let beta_h = h / alpha0
      for i = 0; i < n; i = i + 1 {
        rhs_c.unsafe_set(i, 0.0)
      }
      for j = 0; j < k; j = j + 1 {
        let cj = -alpha_buf.unsafe_get(j) / alpha0
        let yj = hist_y.unsafe_get(j)
        for i = 0; i < n; i = i + 1 {
          rhs_c.unsafe_set(i, rhs_c.unsafe_get(i) + cj * yj.unsafe_get(i))
        }
      }
      let pred_pts = @cmp.minimum(k + 1, hist_t.length())
      lagrange_extrapolate_into(t_next, hist_t, hist_y, pred_pts, n, y_pred)
      let (z, ok) = solve_bdf_step(t_next, rhs_c, beta_h, y_pred)
      if ok {
        let y0_cur = hist_y.unsafe_get(0)
        let c_lte = if hist_t.length() >= k + 1 {
          let tau_kp1 = (t_next - hist_t.unsafe_get(k)) / h
          1.0 / (alpha0 * tau_kp1)
        } else {
          0.5
        }
        let mut err_sq = 0.0
        for i = 0; i < n; i = i + 1 {
          let sc = atol +
            rtol * @cmp.maximum(y0_cur.unsafe_get(i).abs(), z.unsafe_get(i).abs())
          let e = c_lte * (z.unsafe_get(i) - y_pred.unsafe_get(i)) / sc
          err_sq += e * e
        }
        let err = (err_sq * inv_n).sqrt()
        if err <= 1.0 {
          let mut best_order = k
          let mut best_fac = if err <= 1.0e-15 {
            2.0
          } else {
            @numeric.clamp(
              0.9 * @math.pow(err, -1.0 / (k + 1).to_double()),
              0.5,
              2.0,
            )
          }
          if steps_at_order >= k + 1 {
            if k > 1 && hist_t.length() >= k {
              let e_down = divided_diff_lte_norm(
                t_next, z, hist_t, hist_y, k - 1, rtol, atol, ts_dd, dd_buf,
                tau_buf, alpha_buf,
              )
              let fac_down = if e_down <= 1.0e-15 {
                2.0
              } else {
                @numeric.clamp(
                  0.9 * @math.pow(e_down, -1.0 / k.to_double()),
                  0.5,
                  2.0,
                )
              }
              if fac_down > 1.15 * best_fac {
                best_fac = fac_down
                best_order = k - 1
              }
            }
            if k < max_order && hist_t.length() >= k + 2 {
              let e_up = divided_diff_lte_norm(
                t_next, z, hist_t, hist_y, k + 1, rtol, atol, ts_dd, dd_buf,
                tau_buf, alpha_buf,
              )
              let fac_up = if e_up <= 1.0e-15 {
                2.0
              } else {
                @numeric.clamp(
                  0.9 * @math.pow(e_up, -1.0 / (k + 2).to_double()),
                  0.5,
                  2.0,
                )
              }
              if fac_up > 1.15 * best_fac {
                best_fac = fac_up
                best_order = k + 1
              }
            }
          }
          t = t_next
          hist_t.insert(0, t)
          hist_y.insert(0, z.copy())
          if hist_t.length() > max_hist {
            let _ = hist_t.pop()
            let _ = hist_y.pop()
          }
          n_steps += 1
          if best_order != order {
            order = best_order
            steps_at_order = 0
          } else {
            steps_at_order += 1
          }
          ts.push(t)
          ys.push(z)
          h *= best_fac
        } else {
          let fac = @numeric.clamp(
            0.9 * @math.pow(err, -1.0 / (k + 1).to_double()),
            0.2,
            0.5,
          )
          h *= fac
          if order > 1 && fac <= 0.25 {
            order -= 1
            steps_at_order = 0
          }
        }
      } else {
        h *= 0.5
        has_jac = false
        cached_lu = None
        if order > 1 {
          order -= 1
          steps_at_order = 0
        }
      }
    }
    if h < 1.0e-15 {
      return {
        t: ts,
        y: ys,
        n_fev,
        n_steps,
        event_t: None,
        event_y: None,
        success: false,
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
/// Directional event specification for `rk45_events`.
/// `direction`: `-1` (falling zero crossing), `+1` (rising zero crossing), `0` (either).
pub struct EventSpec {
  func : (Double, Array[Double]) -> Double
  direction : Int
  terminal : Bool
}

///|
pub fn EventSpec::new(
  func : (Double, Array[Double]) -> Double,
  direction? : Int = 0,
  terminal? : Bool = false,
) -> EventSpec {
  { func, direction, terminal }
}

///|
/// Recorded event crossing `(event_index, time, state)`.
#derive(Debug)
pub struct EventHit {
  event_index : Int
  t : Double
  y : Array[Double]
}

///|
/// Adaptive Dormand-Prince RK45 supporting multiple directional events checked ONLINE
/// inside the integration loop (reusing FSAL derivatives and stopping immediately on terminal events).
pub fn rk45_events(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  events : Array[EventSpec],
  rtol? : Double = 1.0e-7,
  atol? : Double = 1.0e-10,
  max_steps? : Int = 10000,
) -> (OdeSolution, Array[EventHit]) raise @numeric.NumericError {
  if t1 < t0 || rtol <= 0.0 || atol <= 0.0 {
    raise @numeric.InvalidInput("ode::rk45_events: invalid time span or tolerances")
  }
  let n_ev = events.length()
  if n_ev == 0 {
    return (rk45(f, y0, t0, t1, rtol~, atol~, max_steps~), [])
  }
  let n = y0.length()
  let ts : Array[Double] = [t0]
  let ys : Array[Array[Double]] = [y0.copy()]
  let hits : Array[EventHit] = []
  let mut t = t0
  let mut y = y0.copy()
  let mut h = @cmp.minimum(0.05 * (t1 - t0), 0.1)
  if h <= 0.0 {
    return (
      { t: ts, y: ys, n_fev: 0, n_steps: 0, event_t: None, event_y: None, success: true },
      hits,
    )
  }
  let mut k1 = f(t, y)
  let mut n_fev = 1
  let mut n_steps = 0
  let g_prev = FixedArray::make(n_ev, 0.0)
  for ei = 0; ei < n_ev; ei = ei + 1 {
    g_prev.unsafe_set(ei, (events.unsafe_get(ei).func)(t, y))
  }
  let y_stage = Array::make(n, 0.0)
  let mut y_next = Array::make(n, 0.0)
  let y_ev = Array::make(n, 0.0)
  let inv_n = 1.0 / @cmp.maximum(1, n).to_double()
  let mut found_ev_t : Double? = None
  let mut found_ev_y : Array[Double]? = None

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    if t + h > t1 {
      h = t1 - t
    }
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
      // Online directional event check reusing FSAL k1 and k7
      let step_hits : Array[(Double, Int, Array[Double], Bool)] = []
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
      for ei = 0; ei < n_ev; ei = ei + 1 {
        let ev = events.unsafe_get(ei)
        let g0 = g_prev.unsafe_get(ei)
        let g1 = (ev.func)(t + h, y_next)
        g_prev.unsafe_set(ei, g1)
        let crossed = (g0 < 0.0 && g1 >= 0.0 && ev.direction >= 0) ||
          (g0 > 0.0 && g1 <= 0.0 && ev.direction <= 0)
        if crossed {
          let mut lo = 0.0
          let mut hi = 1.0
          let mut gl = g0
          for _bi = 0; _bi < 40; _bi = _bi + 1 {
            let mid = 0.5 * (lo + hi)
            fill_interp(mid)
            let gm = (ev.func)(t + mid * h, y_ev)
            if gl * gm <= 0.0 {
              hi = mid
            } else {
              lo = mid
              gl = gm
            }
          }
          let s_star = 0.5 * (lo + hi)
          fill_interp(s_star)
          step_hits.push((s_star, ei, y_ev.copy(), ev.terminal))
        }
      }
      if step_hits.length() > 1 {
        step_hits.sort_by(fn(a, b) {
          if a.0 < b.0 { -1 } else if a.0 > b.0 { 1 } else { a.1 - b.1 }
        })
      }
      let mut stop_now = false
      for sh in step_hits {
        let te = t + sh.0 * h
        hits.push({ event_index: sh.1, t: te, y: sh.2 })
        if sh.3 {
          found_ev_t = Some(te)
          found_ev_y = Some(sh.2)
          ts.push(te)
          ys.push(sh.2)
          n_steps += 1
          stop_now = true
          break
        }
      }
      if stop_now {
        return (
          {
            t: ts,
            y: ys,
            n_fev,
            n_steps,
            event_t: found_ev_t,
            event_y: found_ev_y,
            success: true,
          },
          hits,
        )
      }
      t += h
      let prev_y = y
      y = y_next
      y_next = prev_y
      k1 = k7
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
        return (
          {
            t: ts,
            y: ys,
            n_fev,
            n_steps,
            event_t: found_ev_t,
            event_y: found_ev_y,
            success: false,
          },
          hits,
        )
      }
    }
  }
  (
    {
      t: ts,
      y: ys,
      n_fev,
      n_steps,
      event_t: found_ev_t,
      event_y: found_ev_y,
      success: t >= t1 - 1.0e-12,
    },
    hits,
  )
}
