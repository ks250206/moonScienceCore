///|
/// Variable-step, variable-order adaptive stiff BDF solver (BDF1–BDF5)
/// with exact variable-step Lagrange differentiation weights, divided-difference
/// error/order control, and multi-event directional `rk45_events`.

///|
/// Compute variable-step BDF(k) weights `(alpha_0, alpha[1..k])` for candidate
/// time `t_next` and history times `hist_t` (ordered newest-first: `hist_t[0] = t_n`,
/// `hist_t[1] = t_{n-1}`, ...), with `h = t_next - hist_t[0]`.
fn bdf_variable_weights(
  t_next : Double,
  hist_t : Array[Double],
  k : Int,
) -> (Double, Array[Double]) {
  let h = t_next - hist_t[0]
  let tau = Array::makei(k, fn(j) { (t_next - hist_t[j]) / h })
  let mut alpha0 = 0.0
  for j = 0; j < k; j = j + 1 {
    alpha0 += 1.0 / tau[j]
  }
  let alphas = Array::make(k, 0.0)
  for j = 0; j < k; j = j + 1 {
    let mut prod = 1.0
    for m = 0; m < k; m = m + 1 {
      if m != j {
        prod *= tau[m] / (tau[m] - tau[j])
      }
    }
    alphas[j] = -prod / tau[j]
  }
  (alpha0, alphas)
}

///|
/// Lagrange extrapolation to `t_next` using the `m` most recent history points.
fn lagrange_extrapolate(
  t_next : Double,
  hist_t : Array[Double],
  hist_y : Array[Array[Double]],
  m : Int,
) -> Array[Double] {
  let n = hist_y[0].length()
  let out = Array::make(n, 0.0)
  for j = 0; j < m; j = j + 1 {
    let mut w = 1.0
    for r = 0; r < m; r = r + 1 {
      if r != j {
        w *= (t_next - hist_t[r]) / (hist_t[j] - hist_t[r])
      }
    }
    let yj = hist_y[j]
    for i = 0; i < n; i = i + 1 {
      out[i] += w * yj[i]
    }
  }
  out
}

///|
/// Estimate the local truncation error norm of order `q` using the `(q+1)`-th
/// Newton divided difference evaluated over `[t_next, hist_t[0..q]]`.
fn divided_diff_lte_norm(
  t_next : Double,
  y_next : Array[Double],
  hist_t : Array[Double],
  hist_y : Array[Array[Double]],
  q : Int,
  rtol : Double,
  atol : Double,
) -> Double {
  let m = q + 2
  let n = y_next.length()
  let ts = Array::makei(m, fn(j) { if j == 0 { t_next } else { hist_t[j - 1] } })
  let h = t_next - hist_t[0]
  // Exact leading error coefficient for variable-step BDF(q):
  // |LTE_q| = (1 / alpha0(q)) * h * prod_{j=1..q} (t_next - t_{n+1-j}) * |y[t_next, ..., t_{n-q}]|
  // Note: ts[0] = t_next, ts[1] = t_n, ..., ts[q+1] = t_{n-q}
  let (alpha0, _) = bdf_variable_weights(t_next, hist_t, q)
  let mut time_prod = h / alpha0
  for j = 1; j <= q; j = j + 1 {
    time_prod *= (t_next - ts[j]).abs()
  }
  let mut err_sq = 0.0
  let dd = Array::make(m, 0.0)
  for i = 0; i < n; i = i + 1 {
    dd[0] = y_next[i]
    for j = 1; j < m; j = j + 1 {
      dd[j] = hist_y[j - 1][i]
    }
    for level = 1; level < m; level = level + 1 {
      for j = m - 1; j >= level; j = j - 1 {
        dd[j] = (dd[j] - dd[j - 1]) / (ts[j] - ts[j - level])
      }
    }
    let lte_i = time_prod * dd[m - 1].abs()
    let sc = atol + rtol * @cmp.maximum(y_next[i].abs(), hist_y[0][i].abs())
    let r = lte_i / sc
    err_sq += r * r
  }
  (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
}

///|
/// Variable-step, variable-order adaptive implicit BDF solver (BDF1 through BDF5,
/// configurable via `max_order` in `1..=5`, default `5`).
/// Uses exact variable-step Lagrange differentiation weights, modified Newton iteration
/// with Jacobian reuse, and divided-difference local error & order control.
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
  // History stored newest-first: hist_t[0] = current t, hist_y[0] = current y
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
  // Cached Jacobian J = df/dy for modified Newton reuse
  let mut cached_j : Array[Array[Double]]? = None
  let mut jac_age = 0

  let build_lu = fn(
    j_f : Array[Array[Double]],
    beta_h : Double,
  ) -> @linalg.LuResult? raise @numeric.NumericError {
    let jmat = @matrix.Matrix::zeros(n, n)
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        let d = if i == j { 1.0 } else { 0.0 }
        jmat.unsafe_set(i, j, d - beta_h * j_f[i][j])
      }
    }
    try { Some(@linalg.lu(jmat)) } catch { _ => None }
  }

  let solve_bdf_step = fn(
    t_next : Double,
    rhs_const : Array[Double],
    beta_h : Double,
    y_guess : Array[Double],
  ) -> (Array[Double], Bool) raise @numeric.NumericError {
    let mut refreshed = false
    for _attempt = 0; _attempt < 2; _attempt = _attempt + 1 {
      let j_f = match cached_j {
        Some(jf) if jac_age < 8 && !refreshed => jf
        _ => {
          let jf = @numeric.numerical_jacobian(fn(v) { f(t_next, v) }, y_guess)
          n_fev += 2 * n
          cached_j = Some(jf)
          jac_age = 0
          refreshed = true
          jf
        }
      }
      match build_lu(j_f, beta_h) {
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
            let fz = f(t_next, z)
            n_fev += 1
            let neg_g = Array::makei(n, fn(i) {
              -(z[i] - rhs_const[i] - beta_h * fz[i])
            })
            let dz = @linalg.lu_solve(fac, neg_g)
            let mut snorm_sq = 0.0
            for i = 0; i < n; i = i + 1 {
              z[i] += dz[i]
              let sc = atol + rtol * z[i].abs()
              let r = dz[i] / sc
              snorm_sq += r * r
            }
            let snorm = (snorm_sq / @cmp.maximum(1, n).to_double()).sqrt()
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

  while t < t1 - 1.0e-14 && n_steps < max_steps {
    if t + h > t1 {
      h = t1 - t
    }
    let t_next = t + h
    if n_steps == 0 {
      // BDF1 startup step with step-doubling error check
      let (z_full, ok1) = solve_bdf_step(t_next, hist_y[0], h, hist_y[0])
      let (z_half, ok2) = solve_bdf_step(
        t + 0.5 * h,
        hist_y[0],
        0.5 * h,
        hist_y[0],
      )
      let (z_two, ok3) = solve_bdf_step(t_next, z_half, 0.5 * h, z_half)
      if ok1 && ok2 && ok3 {
        let mut err_sq = 0.0
        for i = 0; i < n; i = i + 1 {
          let sc = atol + rtol * @cmp.maximum(hist_y[0][i].abs(), z_two[i].abs())
          let r = (z_two[i] - z_full[i]) / sc
          err_sq += r * r
        }
        let err = (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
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
          cached_j = None
        }
      } else {
        h *= 0.5
        cached_j = None
      }
    } else {
      let k = @cmp.minimum(order, hist_t.length())
      let (alpha0, alphas) = bdf_variable_weights(t_next, hist_t, k)
      let beta_h = h / alpha0
      let rhs_c = Array::make(n, 0.0)
      for j = 0; j < k; j = j + 1 {
        let cj = -alphas[j] / alpha0
        let yj = hist_y[j]
        for i = 0; i < n; i = i + 1 {
          rhs_c[i] += cj * yj[i]
        }
      }
      let pred_pts = @cmp.minimum(k + 1, hist_t.length())
      let y_pred = lagrange_extrapolate(t_next, hist_t, hist_y, pred_pts)
      let (z, ok) = solve_bdf_step(t_next, rhs_c, beta_h, y_pred)
      if ok {
        // Exact variable-step LTE estimate
        let err = if hist_t.length() >= k + 1 {
          let tau_kp1 = (t_next - hist_t[k]) / h
          let c_lte = 1.0 / (alpha0 * tau_kp1)
          let mut err_sq = 0.0
          for i = 0; i < n; i = i + 1 {
            let sc = atol + rtol * @cmp.maximum(hist_y[0][i].abs(), z[i].abs())
            let e = c_lte * (z[i] - y_pred[i]) / sc
            err_sq += e * e
          }
          (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
        } else {
          let mut err_sq = 0.0
          for i = 0; i < n; i = i + 1 {
            let sc = atol + rtol * @cmp.maximum(hist_y[0][i].abs(), z[i].abs())
            let e = (z[i] - y_pred[i]) / (2.0 * sc)
            err_sq += e * e
          }
          (err_sq / @cmp.maximum(1, n).to_double()).sqrt()
        }
        if err <= 1.0 {
          // Accept step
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
          // Order selection after enough steps at current order (CVODE / SciPy strategy)
          if steps_at_order >= k + 1 {
            // Consider decreasing order to k - 1
            if k > 1 && hist_t.length() >= k {
              let e_down = divided_diff_lte_norm(
                t_next,
                z,
                hist_t,
                hist_y,
                k - 1,
                rtol,
                atol,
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
            // Consider increasing order to k + 1 (up to max_order)
            if k < max_order && hist_t.length() >= k + 2 {
              let e_up = divided_diff_lte_norm(
                t_next,
                z,
                hist_t,
                hist_y,
                k + 1,
                rtol,
                atol,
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
          // Record accepted step into history (newest-first)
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
          // Reject step, shrink h; drop order if repeatedly failing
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
        cached_j = None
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
/// Adaptive Dormand-Prince RK45 supporting multiple directional events.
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
  let sol = rk45(f, y0, t0, t1, rtol~, atol~, max_steps~)
  let hits : Array[EventHit] = []
  let n_ev = events.length()
  if n_ev == 0 || sol.t.length() < 2 {
    return (sol, hits)
  }
  let n = y0.length()
  let mut stop_idx = sol.t.length()
  for step = 0; step < sol.t.length() - 1; step = step + 1 {
    if step >= stop_idx {
      break
    }
    let ta = sol.t[step]
    let tb = sol.t[step + 1]
    let ya = sol.y[step]
    let yb = sol.y[step + 1]
    let h = tb - ta
    let fa = f(ta, ya)
    let fb = f(tb, yb)
    let interp = fn(s : Double) -> Array[Double] {
      let s2 = s * s
      let s3 = s2 * s
      let h00 = 2.0 * s3 - 3.0 * s2 + 1.0
      let h10 = s3 - 2.0 * s2 + s
      let h01 = -2.0 * s3 + 3.0 * s2
      let h11 = s3 - s2
      Array::makei(n, fn(i) {
        h00 * ya[i] + h10 * h * fa[i] + h01 * yb[i] + h11 * h * fb[i]
      })
    }
    for ei = 0; ei < n_ev; ei = ei + 1 {
      let ev = events[ei]
      let g0 = (ev.func)(ta, ya)
      let g1 = (ev.func)(tb, yb)
      let crossed = (g0 < 0.0 && g1 >= 0.0 && ev.direction >= 0) ||
        (g0 > 0.0 && g1 <= 0.0 && ev.direction <= 0)
      if crossed {
        let mut lo = 0.0
        let mut hi = 1.0
        let mut gl = g0
        for _bi = 0; _bi < 40; _bi = _bi + 1 {
          let mid = 0.5 * (lo + hi)
          let gm = (ev.func)(ta + mid * h, interp(mid))
          if gl * gm <= 0.0 {
            hi = mid
          } else {
            lo = mid
            gl = gm
          }
        }
        let s_star = 0.5 * (lo + hi)
        hits.push({ event_index: ei, t: ta + s_star * h, y: interp(s_star) })
        if ev.terminal {
          stop_idx = step + 1
        }
      }
    }
  }
  (sol, hits)
}
