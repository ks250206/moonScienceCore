///|
/// Advanced differential equation solvers:
/// - `radau`: 3-stage, 5th-order L-stable Radau IIA implicit Runge-Kutta for stiff ODEs
/// - `solve_bvp`: 4th-order Lobatto IIIA collocation solver for two-point boundary value problems
/// - `solve_dae`: Variable-step implicit BDF1/BDF2 solver for index-1 DAEs `F(t, y, y') = 0`

///|
fn numerical_jac_ode(
  f : (Double, Array[Double]) -> Array[Double],
  t : Double,
  y : Array[Double],
  f0 : Array[Double],
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = y.length()
  let jmat = @matrix.Matrix::zeros(n, n)
  let yp = y.copy()
  for col = 0; col < n; col = col + 1 {
    let h = @numeric.SQRT_EPS * @cmp.maximum(1.0, y[col].abs())
    yp[col] = y[col] + h
    let fp = f(t, yp)
    yp[col] = y[col]
    let inv_h = 1.0 / h
    for row = 0; row < n; row = row + 1 {
      jmat.unsafe_set(row, col, (fp[row] - f0[row]) * inv_h)
    }
  }
  jmat
}

///|
/// 3-stage, 5th-order L-stable Radau IIA implicit Runge-Kutta solver for stiff ODEs `y' = f(t, y)`.
/// Matches `scipy.integrate.solve_ivp(..., method='Radau')` with adaptive step control via
/// Hairer-Wanner's L-stable embedded error estimator.
pub fn radau(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-6,
  atol? : Double = 1.0e-9,
  h_init? : Double,
  max_steps? : Int = 5000,
) -> OdeSolution raise @numeric.NumericError {
  let n = y0.length()
  if n == 0 {
    raise @numeric.InvalidDimension("radau: y0 must be non-empty")
  }
  if rtol <= 0.0 || atol <= 0.0 {
    raise @numeric.OutOfRange("radau: rtol and atol must be > 0")
  }
  if t1 == t0 {
    return {
      t: [t0],
      y: [y0.copy()],
      n_fev: 0,
      n_steps: 0,
      event_t: None,
      event_y: None,
      success: true,
    }
  }
  // Exact 3-stage Radau IIA Butcher tableau
  let sq6 = (6.0 : Double).sqrt()
  let c1 = (4.0 - sq6) / 10.0
  let c2 = (4.0 + sq6) / 10.0
  let c3 = 1.0
  let a11 = (88.0 - 7.0 * sq6) / 360.0
  let a12 = (296.0 - 169.0 * sq6) / 1800.0
  let a13 = (-2.0 + 3.0 * sq6) / 225.0
  let a21 = (296.0 + 169.0 * sq6) / 1800.0
  let a22 = (88.0 + 7.0 * sq6) / 360.0
  let a23 = (-2.0 - 3.0 * sq6) / 225.0
  let a31 = (16.0 - sq6) / 36.0
  let a32 = (16.0 + sq6) / 36.0
  let a33 = 1.0 / 9.0
  let a_tab : FixedArray[Double] = [a11, a12, a13, a21, a22, a23, a31, a32, a33]
  // Hairer-Wanner L-stable embedded error estimator coefficients
  let gamma_e = 0.27488882959567762
  let e1 = -2.7623054547486019
  let e2 = 0.37993559825272932
  let e3 = -0.091629609865225864

  let dir = if t1 >= t0 { 1.0 } else { -1.0 }
  let span = (t1 - t0).abs()
  let mut t = t0
  let y = y0.copy()
  let mut f0 = f(t, y)
  let mut n_fev = 1
  let mut h = match h_init {
    Some(hi) => dir * @cmp.minimum(hi.abs(), span)
    None => {
      let mut y_sc = 0.0
      let mut f_sc = 0.0
      for i = 0; i < n; i = i + 1 {
        let sc = atol + rtol * y[i].abs()
        y_sc += (y[i] / sc) * (y[i] / sc)
        f_sc += (f0[i] / sc) * (f0[i] / sc)
      }
      let d0 = (y_sc / n.to_double()).sqrt()
      let d1 = (f_sc / n.to_double()).sqrt()
      let h0 = if d0 < 1.0e-5 || d1 < 1.0e-5 { 1.0e-6 } else { 0.01 * (d0 / d1) }
      dir * @cmp.minimum(span, @cmp.maximum(1.0e-9 * span, h0))
    }
  }

  let ts : Array[Double] = [t]
  let ys : Array[Array[Double]] = [y.copy()]
  let mut n_steps = 0
  let mut success = false
  let n3 = 3 * n
  let mut jac = numerical_jac_ode(f, t, y, f0)
  n_fev += n
  let mut jac_fresh = true

  while n_steps < max_steps {
    let rem = t1 - t
    if rem.abs() <= 1.0e-14 * @cmp.maximum(1.0, span) {
      success = true
      break
    }
    if dir * (t + h - t1) > 0.0 {
      h = rem
    }
    if h.abs() < 1.0e-15 * @cmp.maximum(1.0, span) {
      break
    }
    if !jac_fresh {
      jac = numerical_jac_ode(f, t, y, f0)
      n_fev += n
      jac_fresh = true
    }
    // Build (3n x 3n) Newton matrix M = I - h * (A \otimes J)
    let m_mat = @matrix.Matrix::zeros(n3, n3)
    for bi = 0; bi < 3; bi = bi + 1 {
      for bj = 0; bj < 3; bj = bj + 1 {
        let aij = -h * a_tab[bi * 3 + bj]
        let r0 = bi * n
        let c0 = bj * n
        for i = 0; i < n; i = i + 1 {
          for j = 0; j < n; j = j + 1 {
            let mut v = aij * jac.unsafe_get(i, j)
            if bi == bj && i == j {
              v += 1.0
            }
            m_mat.unsafe_set(r0 + i, c0 + j, v)
          }
        }
      }
    }
    let lu_m = try {
      Some(@linalg.lu(m_mat))
    } catch {
      _ => None
    }
    match lu_m {
      None => {
        h *= 0.5
        continue
      }
      Some(lu_fac) => {
        // Initial guess for stage increments Z_k = c_k * h * f0
        let z = Array::make(n3, 0.0)
        for i = 0; i < n; i = i + 1 {
          z[i] = c1 * h * f0[i]
          z[n + i] = c2 * h * f0[i]
          z[2 * n + i] = c3 * h * f0[i]
        }
        let mut newton_ok = false
        let y1 = Array::make(n, 0.0)
        let y2 = Array::make(n, 0.0)
        let y3 = Array::make(n, 0.0)
        let rhs = Array::make(n3, 0.0)
        for _it = 0; _it < 8; _it = _it + 1 {
          for i = 0; i < n; i = i + 1 {
            y1[i] = y[i] + z[i]
            y2[i] = y[i] + z[n + i]
            y3[i] = y[i] + z[2 * n + i]
          }
          let f1 = f(t + c1 * h, y1)
          let f2 = f(t + c2 * h, y2)
          let f3 = f(t + c3 * h, y3)
          n_fev += 3
          for i = 0; i < n; i = i + 1 {
            rhs[i] = -(z[i] - h * (a11 * f1[i] + a12 * f2[i] + a13 * f3[i]))
            rhs[n + i] = -(z[n + i] - h * (a21 * f1[i] + a22 * f2[i] + a23 * f3[i]))
            rhs[2 * n + i] = -(z[2 * n + i] - h * (a31 * f1[i] + a32 * f2[i] + a33 * f3[i]))
          }
          let dz = @linalg.lu_solve(lu_fac, rhs)
          let mut step_norm = 0.0
          for k = 0; k < n3; k = k + 1 {
            z[k] = z[k] + dz[k]
            let sc = atol + rtol * @cmp.maximum(y[k % n].abs(), (y[k % n] + z[k]).abs())
            let r = dz[k] / sc
            step_norm += r * r
          }
          let norm = (step_norm / n3.to_double()).sqrt()
          if !@numeric.is_finite(norm) {
            break
          }
          if norm < 0.01 {
            newton_ok = true
            break
          }
        }
        if !newton_ok {
          h *= 0.5
          continue
        }
        // Compute L-stable embedded error: err = (I - h * gamma_e * J)^{-1} * (gamma_e * h * f0 + e1*Z1 + e2*Z2 + e3*Z3)
        let e_mat = @matrix.Matrix::zeros(n, n)
        for i = 0; i < n; i = i + 1 {
          for j = 0; j < n; j = j + 1 {
            let mut v = -h * gamma_e * jac.unsafe_get(i, j)
            if i == j { v += 1.0 }
            e_mat.unsafe_set(i, j, v)
          }
        }
        let err_raw = Array::makei(n, fn(i) {
          gamma_e * h * f0[i] + e1 * z[i] + e2 * z[n + i] + e3 * z[2 * n + i]
        })
        let err_vec = try {
          @linalg.solve(e_mat, err_raw)
        } catch {
          _ => err_raw
        }
        let mut err_sq = 0.0
        for i = 0; i < n; i = i + 1 {
          let yn_i = y[i] + z[2 * n + i]
          let sc = atol + rtol * @cmp.maximum(y[i].abs(), yn_i.abs())
          let r = err_vec[i] / sc
          err_sq += r * r
        }
        let err_norm = (err_sq / n.to_double()).sqrt()
        if err_norm <= 1.0 || h.abs() <= 1.0e-14 * @cmp.maximum(1.0, span) {
          t += h
          for i = 0; i < n; i = i + 1 {
            y[i] = y[i] + z[2 * n + i]
          }
          f0 = f(t, y)
          n_fev += 1
          jac_fresh = false
          ts.push(t)
          ys.push(y.copy())
          n_steps += 1
          let factor = if err_norm == 0.0 {
            4.0
          } else {
            @numeric.clamp(0.9 * @math.pow(err_norm, -0.25), 0.2, 4.0)
          }
          h *= factor
        } else {
          let factor = @numeric.clamp(0.9 * @math.pow(err_norm, -0.25), 0.1, 0.5)
          h *= factor
        }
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
    success,
  }
}

///|
/// Result of two-point boundary value problem solver `solve_bvp`.
#derive(Debug)
pub struct BvpSolution {
  x : Array[Double]
  y : Array[Array[Double]]
  max_residual : Double
  n_iter : Int
  success : Bool
}

///|
/// Solves a two-point boundary value problem `y'(x) = f(x, y)` on `[x_0, x_{m-1}]`
/// subject to boundary conditions `bc(y(x_0), y(x_{m-1})) = 0` using 4th-order
/// Lobatto IIIA (Simpson-Hermite) collocation with damped Newton iteration and adaptive mesh refinement.
pub fn solve_bvp(
  f : (Double, Array[Double]) -> Array[Double],
  bc : (Array[Double], Array[Double]) -> Array[Double],
  x_mesh : Array[Double],
  y_init : Array[Array[Double]],
  tol? : Double = 1.0e-6,
  max_nodes? : Int = 400,
  max_iter? : Int = 30,
) -> BvpSolution raise @numeric.NumericError {
  let mut x = x_mesh.copy()
  let mut m = x.length()
  if m < 2 || y_init.length() != m || y_init[0].is_empty() {
    raise @numeric.InvalidDimension("solve_bvp: invalid initial mesh or y_init")
  }
  let n = y_init[0].length()
  if bc(y_init[0], y_init[m - 1]).length() != n {
    raise @numeric.InvalidDimension("solve_bvp: bc residual length must equal state dimension")
  }
  for k = 0; k + 1 < m; k = k + 1 {
    if x[k + 1] <= x[k] {
      raise @numeric.InvalidInput("solve_bvp: x_mesh must be strictly increasing")
    }
  }
  let mut y = Array::makei(m, fn(k) { y_init[k].copy() })
  let mut total_iter = 0
  let mut final_res = 0.0
  let mut success = false

  // Up to 4 mesh-refinement rounds
  for _round = 0; _round < 4; _round = _round + 1 {
    let total_vars = m * n
    let eval_residual = fn(flat : Array[Double]) -> Array[Double] {
      let res = Array::make(total_vars, 0.0)
      let y_nodes : Array[Array[Double]] = Array::makei(m, fn(k) {
        Array::makei(n, fn(i) { flat[k * n + i] })
      })
      let f_nodes : Array[Array[Double]] = Array::makei(m, fn(k) { f(x[k], y_nodes[k]) })
      // Collocation equations on each subinterval k = 0..m-2
      for k = 0; k < m - 1; k = k + 1 {
        let hk = x[k + 1] - x[k]
        let xm = 0.5 * (x[k] + x[k + 1])
        let y_mid = Array::makei(n, fn(i) {
          0.5 * (y_nodes[k][i] + y_nodes[k + 1][i]) -
          0.125 * hk * (f_nodes[k + 1][i] - f_nodes[k][i])
        })
        let f_mid = f(xm, y_mid)
        for i = 0; i < n; i = i + 1 {
          res[k * n + i] = y_nodes[k + 1][i] - y_nodes[k][i] -
            (hk / 6.0) * (f_nodes[k][i] + 4.0 * f_mid[i] + f_nodes[k + 1][i])
        }
      }
      // Boundary conditions occupy last n equations
      let bc_val = bc(y_nodes[0], y_nodes[m - 1])
      for i = 0; i < n; i = i + 1 {
        res[(m - 1) * n + i] = bc_val[i]
      }
      res
    }
    let flat = Array::make(total_vars, 0.0)
    for k = 0; k < m; k = k + 1 {
      for i = 0; i < n; i = i + 1 {
        flat[k * n + i] = y[k][i]
      }
    }
    let mut r = eval_residual(flat)
    let mut r_norm = 0.0
    for ri in r {
      if ri.abs() > r_norm { r_norm = ri.abs() }
    }
    // Damped Newton iterations
    for _it = 0; _it < max_iter; _it = _it + 1 {
      if r_norm <= tol * 0.1 {
        break
      }
      total_iter += 1
      // Exploit exact block-bidiagonal + BC sparsity of Lobatto IIIA collocation Jacobian:
      // Collocation block k depends ONLY on nodes k and k+1; BC block depends ONLY on nodes 0 and m-1.
      let coo = @sparse.CooMatrix::new(total_vars, total_vars)
      let y_nodes : Array[Array[Double]] = Array::makei(m, fn(k) {
        Array::makei(n, fn(i) { flat[k * n + i] })
      })
      let f_nodes : Array[Array[Double]] = Array::makei(m, fn(k) { f(x[k], y_nodes[k]) })
      let eval_colloc_k = fn(
        k : Int,
        yk : Array[Double],
        fk : Array[Double],
        yk1 : Array[Double],
        fk1 : Array[Double],
      ) -> Array[Double] {
        let hk = x[k + 1] - x[k]
        let xm = 0.5 * (x[k] + x[k + 1])
        let y_mid = Array::makei(n, fn(i) {
          0.5 * (yk[i] + yk1[i]) - 0.125 * hk * (fk1[i] - fk[i])
        })
        let f_mid = f(xm, y_mid)
        Array::makei(n, fn(i) {
          yk1[i] - yk[i] - (hk / 6.0) * (fk[i] + 4.0 * f_mid[i] + fk1[i])
        })
      }
      for k = 0; k < m - 1; k = k + 1 {
        let yk = y_nodes[k]
        let yk1 = y_nodes[k + 1]
        let fk = f_nodes[k]
        let fk1 = f_nodes[k + 1]
        // Perturb node k (columns k*n .. k*n+n-1)
        let yk_p = yk.copy()
        for j = 0; j < n; j = j + 1 {
          let h = @numeric.SQRT_EPS * @cmp.maximum(1.0, yk[j].abs())
          yk_p[j] = yk[j] + h
          let fk_p = f(x[k], yk_p)
          let rp = eval_colloc_k(k, yk_p, fk_p, yk1, fk1)
          yk_p[j] = yk[j]
          let inv_h = 1.0 / h
          for row = 0; row < n; row = row + 1 {
            coo.push(k * n + row, k * n + j, (rp[row] - r[k * n + row]) * inv_h)
          }
        }
        // Perturb node k+1 (columns (k+1)*n .. (k+1)*n+n-1)
        let yk1_p = yk1.copy()
        for j = 0; j < n; j = j + 1 {
          let h = @numeric.SQRT_EPS * @cmp.maximum(1.0, yk1[j].abs())
          yk1_p[j] = yk1[j] + h
          let fk1_p = f(x[k + 1], yk1_p)
          let rp = eval_colloc_k(k, yk, fk, yk1_p, fk1_p)
          yk1_p[j] = yk1[j]
          let inv_h = 1.0 / h
          for row = 0; row < n; row = row + 1 {
            coo.push(k * n + row, (k + 1) * n + j, (rp[row] - r[k * n + row]) * inv_h)
          }
        }
      }
      // Boundary condition block (rows (m-1)*n .. m*n-1) wrt node 0 and node m-1
      let y0_p = y_nodes[0].copy()
      for j = 0; j < n; j = j + 1 {
        let h = @numeric.SQRT_EPS * @cmp.maximum(1.0, y_nodes[0][j].abs())
        y0_p[j] = y_nodes[0][j] + h
        let bcp = bc(y0_p, y_nodes[m - 1])
        y0_p[j] = y_nodes[0][j]
        let inv_h = 1.0 / h
        for row = 0; row < n; row = row + 1 {
          coo.push((m - 1) * n + row, j, (bcp[row] - r[(m - 1) * n + row]) * inv_h)
        }
      }
      let ym_p = y_nodes[m - 1].copy()
      for j = 0; j < n; j = j + 1 {
        let h = @numeric.SQRT_EPS * @cmp.maximum(1.0, y_nodes[m - 1][j].abs())
        ym_p[j] = y_nodes[m - 1][j] + h
        let bcp = bc(y_nodes[0], ym_p)
        ym_p[j] = y_nodes[m - 1][j]
        let inv_h = 1.0 / h
        for row = 0; row < n; row = row + 1 {
          coo.push((m - 1) * n + row, (m - 1) * n + j, (bcp[row] - r[(m - 1) * n + row]) * inv_h)
        }
      }
      let neg_r = Array::makei(total_vars, fn(i) { -r[i] })
      let delta = @sparse.sparse_lu_solve(coo.to_csr(), neg_r)
      // Backtracking line search
      let mut alpha = 1.0
      let mut accepted = false
      let cand = Array::make(total_vars, 0.0)
      for _ls = 0; _ls < 10; _ls = _ls + 1 {
        for i = 0; i < total_vars; i = i + 1 {
          cand[i] = flat[i] + alpha * delta[i]
        }
        let rc = eval_residual(cand)
        let mut rc_norm = 0.0
        for ri in rc {
          if ri.abs() > rc_norm { rc_norm = ri.abs() }
        }
        if rc_norm < r_norm || alpha < 1.0e-3 {
          for i = 0; i < total_vars; i = i + 1 {
            flat[i] = cand[i]
          }
          r = rc
          r_norm = rc_norm
          accepted = true
          break
        }
        alpha *= 0.5
      }
      if !accepted {
        break
      }
    }
    // Unpack solution
    for k = 0; k < m; k = k + 1 {
      for i = 0; i < n; i = i + 1 {
        y[k][i] = flat[k * n + i]
      }
    }
    // Check 4th-order cubic Hermite collocation residual at quarter points
    let mut max_colloc = r_norm
    let refine : Array[Bool] = Array::make(m - 1, false)
    let mut n_refine = 0
    for k = 0; k < m - 1; k = k + 1 {
      let hk = x[k + 1] - x[k]
      let fk = f(x[k], y[k])
      let fk1 = f(x[k + 1], y[k + 1])
      // Evaluate cubic Hermite interpolant and its derivative at s = 0.25
      let xq = x[k] + 0.25 * hk
      let yq = Array::make(n, 0.0)
      let ypq = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let a0 = y[k][i]
        let a1 = y[k + 1][i]
        let d0 = hk * fk[i]
        let d1 = hk * fk1[i]
        // s = 0.25: h00=27/32, h10=9/64, h01=5/32, h11=-3/64
        yq[i] = (27.0 / 32.0) * a0 + (9.0 / 64.0) * d0 + (5.0 / 32.0) * a1 - (3.0 / 64.0) * d1
        // dh00=-9/8, dh10=3/16, dh01=9/8, dh11=-5/16
        ypq[i] = ((-9.0 / 8.0) * a0 + (3.0 / 16.0) * d0 + (9.0 / 8.0) * a1 - (5.0 / 16.0) * d1) / hk
      }
      let fq = f(xq, yq)
      let mut seg_err = 0.0
      for i = 0; i < n; i = i + 1 {
        let e = hk * (ypq[i] - fq[i]).abs() / @cmp.maximum(1.0, yq[i].abs())
        if e > seg_err { seg_err = e }
      }
      if seg_err > max_colloc { max_colloc = seg_err }
      if seg_err > tol {
        refine[k] = true
        n_refine += 1
      }
    }
    final_res = max_colloc
    if max_colloc <= tol {
      success = true
      break
    }
    if n_refine == 0 || m + n_refine > max_nodes {
      break
    }
    // Insert midpoints into intervals exceeding tolerance using Hermite interpolation
    let new_x : Array[Double] = []
    let new_y : Array[Array[Double]] = []
    for k = 0; k < m - 1; k = k + 1 {
      new_x.push(x[k])
      new_y.push(y[k].copy())
      if refine[k] {
        let hk = x[k + 1] - x[k]
        let fk = f(x[k], y[k])
        let fk1 = f(x[k + 1], y[k + 1])
        new_x.push(0.5 * (x[k] + x[k + 1]))
        new_y.push(
          Array::makei(n, fn(i) {
            0.5 * (y[k][i] + y[k + 1][i]) - 0.125 * hk * (fk1[i] - fk[i])
          }),
        )
      }
    }
    new_x.push(x[m - 1])
    new_y.push(y[m - 1].copy())
    x = new_x
    y = new_y
    m = x.length()
  }
  { x, y, max_residual: final_res, n_iter: total_iter, success }
}

///|
/// Result of index-1 Differential-Algebraic Equation (DAE) solver `solve_dae`.
#derive(Debug)
pub struct DaeSolution {
  t : Array[Double]
  y : Array[Array[Double]]
  yp : Array[Array[Double]]
  n_steps : Int
  success : Bool
}

///|
/// Solves an implicit index-1 DAE system `F(t, y, y') = 0` from `t0` to `t1` given consistent
/// initial conditions `(y0, yp0)` satisfying `F(t0, y0, yp0) ≈ 0`, using variable-step BDF1/BDF2
/// with full Newton iteration on `dF/dy + alpha * dF/dy'`.
pub fn solve_dae(
  residual_fn : (Double, Array[Double], Array[Double]) -> Array[Double],
  y0 : Array[Double],
  yp0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-6,
  atol? : Double = 1.0e-9,
  h_init? : Double,
  max_steps? : Int = 5000,
) -> DaeSolution raise @numeric.NumericError {
  let n = y0.length()
  if n == 0 || yp0.length() != n {
    raise @numeric.InvalidDimension("solve_dae: y0 and yp0 must have equal non-zero length")
  }
  if t1 == t0 {
    return { t: [t0], y: [y0.copy()], yp: [yp0.copy()], n_steps: 0, success: true }
  }
  let dir = if t1 >= t0 { 1.0 } else { -1.0 }
  let span = (t1 - t0).abs()
  let mut h = match h_init {
    Some(hi) => dir * @cmp.minimum(hi.abs(), span)
    None => dir * @cmp.minimum(span * 0.01, 1.0e-3)
  }
  let mut t = t0
  let mut y = y0.copy()
  let mut yp = yp0.copy()
  let mut y_prev = y0.copy()
  let mut h_prev = 0.0
  let mut has_prev = false

  let ts : Array[Double] = [t]
  let ys : Array[Array[Double]] = [y.copy()]
  let yps : Array[Array[Double]] = [yp.copy()]
  let mut n_steps = 0
  let mut success = false

  let solve_bdf_step = fn(
    t_next : Double,
    alpha : Double,
    beta : Array[Double],
    y_guess : Array[Double],
  ) -> (Bool, Array[Double], Array[Double]) raise @numeric.NumericError {
    let yn = y_guess.copy()
    let ypn = Array::makei(n, fn(i) { alpha * yn[i] + beta[i] })
    let mut converged = false
    for _it = 0; _it < 10; _it = _it + 1 {
      let r = residual_fn(t_next, yn, ypn)
      let mut res_max = 0.0
      for i = 0; i < n; i = i + 1 {
        let e = r[i].abs() / (atol + rtol * @cmp.maximum(1.0, yn[i].abs()))
        if e > res_max { res_max = e }
      }
      if res_max < 1.0e-3 {
        converged = true
        break
      }
      // Numerical Jacobian G = dF/dy + alpha * dF/dy'
      let g = @matrix.Matrix::zeros(n, n)
      let y_work = yn.copy()
      let yp_work = ypn.copy()
      for col = 0; col < n; col = col + 1 {
        let eps = @numeric.SQRT_EPS * @cmp.maximum(1.0, yn[col].abs())
        y_work[col] = yn[col] + eps
        yp_work[col] = ypn[col] + alpha * eps
        let rp = residual_fn(t_next, y_work, yp_work)
        y_work[col] = yn[col]
        yp_work[col] = ypn[col]
        let inv_e = 1.0 / eps
        for row = 0; row < n; row = row + 1 {
          g.unsafe_set(row, col, (rp[row] - r[row]) * inv_e)
        }
      }
      let neg_r = Array::makei(n, fn(i) { -r[i] })
      let dy = try {
        @linalg.solve(g, neg_r)
      } catch {
        _ => return (false, yn, ypn)
      }
      let mut step_err = 0.0
      for i = 0; i < n; i = i + 1 {
        yn[i] = yn[i] + dy[i]
        ypn[i] = alpha * yn[i] + beta[i]
        let sc = atol + rtol * @cmp.maximum(1.0, yn[i].abs())
        let e = dy[i].abs() / sc
        if e > step_err { step_err = e }
      }
      if !@numeric.is_finite(step_err) {
        return (false, yn, ypn)
      }
      if step_err < 0.05 {
        converged = true
        break
      }
    }
    (converged, yn, ypn)
  }

  while n_steps < max_steps {
    let rem = t1 - t
    if rem.abs() <= 1.0e-14 * @cmp.maximum(1.0, span) {
      success = true
      break
    }
    if dir * (t + h - t1) > 0.0 {
      h = rem
    }
    if h.abs() < 1.0e-15 * @cmp.maximum(1.0, span) {
      break
    }
    let t_next = t + h
    // Predictor
    let y_pred = Array::makei(n, fn(i) { y[i] + h * yp[i] })
    // Variable-step BDF2 when previous step available, else BDF1
    let (alpha, beta) = if has_prev {
      let r_step = h / h_prev
      let a = (1.0 + 2.0 * r_step) / (h * (1.0 + r_step))
      let c1 = -(1.0 + r_step) / h
      let c2 = (r_step * r_step) / (h * (1.0 + r_step))
      (a, Array::makei(n, fn(i) { c1 * y[i] + c2 * y_prev[i] }))
    } else {
      (1.0 / h, Array::makei(n, fn(i) { -y[i] / h }))
    }
    let (ok, yn, ypn) = solve_bdf_step(t_next, alpha, beta, y_pred)
    if !ok {
      h *= 0.5
      continue
    }
    // Estimate local truncation error via BDF2 vs BDF1 (or predictor difference)
    let mut err_sq = 0.0
    if has_prev {
      let (ok1, y1, _) = solve_bdf_step(
        t_next,
        1.0 / h,
        Array::makei(n, fn(i) { -y[i] / h }),
        yn,
      )
      for i = 0; i < n; i = i + 1 {
        let diff = if ok1 { yn[i] - y1[i] } else { yn[i] - y_pred[i] }
        let sc = atol + rtol * @cmp.maximum(y[i].abs(), yn[i].abs())
        let ratio = diff / sc
        err_sq += ratio * ratio
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        let diff = 0.5 * (yn[i] - y_pred[i])
        let sc = atol + rtol * @cmp.maximum(y[i].abs(), yn[i].abs())
        let ratio = diff / sc
        err_sq += ratio * ratio
      }
    }
    let err_norm = (err_sq / n.to_double()).sqrt()
    if err_norm <= 1.0 || h.abs() <= 1.0e-13 * @cmp.maximum(1.0, span) {
      y_prev = y
      h_prev = h
      has_prev = true
      t = t_next
      y = yn
      yp = ypn
      ts.push(t)
      ys.push(y.copy())
      yps.push(yp.copy())
      n_steps += 1
      let factor = if err_norm == 0.0 {
        2.0
      } else {
        @numeric.clamp(0.9 * @math.pow(err_norm, -1.0 / 3.0), 0.3, 2.0)
      }
      h *= factor
    } else {
      let factor = @numeric.clamp(0.9 * @math.pow(err_norm, -1.0 / 3.0), 0.1, 0.5)
      h *= factor
    }
  }
  { t: ts, y: ys, yp: yps, n_steps, success }
}
