///|
/// Linear Time-Invariant (LTI) State-Space analysis, discretization, and frequency response:
/// - `StateSpace` model `(A, B, C, D)` with shape validation
/// - Exact Zero-Order Hold discretization `c2d_zoh` via Van Loan block matrix exponential
/// - Exact bilinear (Tustin) discretization `c2d_tustin`
/// - Frequency response `bode_response` via `@linalg.solve_complex` on `j*w*I - A`
/// - Exact ZOH unit-step time response `step_response`
/// - Controllability and observability matrices & SVD rank tests

///|
/// Linear Time-Invariant (LTI) state-space representation:
/// - Continuous: `dx/dt = A*x + B*u`, `y = C*x + D*u`
/// - Discrete: `x[k+1] = A*x[k] + B*u[k]`, `y[k] = C*x[k] + D*u[k]`
#derive(Debug)
pub struct StateSpace {
  a : @matrix.Matrix
  b : @matrix.Matrix
  c : @matrix.Matrix
  d : @matrix.Matrix
}

///|
/// Constructs a `StateSpace` model after validating all four matrix shapes:
/// `A` (`n x n`), `B` (`n x m`), `C` (`p x n`), `D` (`p x m`) with `n, m, p >= 1`.
pub fn StateSpace::new(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  c : @matrix.Matrix,
  d : @matrix.Matrix,
) -> StateSpace raise @numeric.NumericError {
  let n = a.rows()
  if n == 0 || !a.is_square() {
    raise @numeric.InvalidDimension(
      "StateSpace::new: A must be non-empty and square (n x n)",
    )
  }
  let m = b.cols()
  if b.rows() != n || m == 0 {
    raise @numeric.InvalidDimension(
      "StateSpace::new: B must be n x m with m >= 1",
    )
  }
  let p = c.rows()
  if p == 0 || c.cols() != n {
    raise @numeric.InvalidDimension(
      "StateSpace::new: C must be p x n with p >= 1",
    )
  }
  if d.rows() != p || d.cols() != m {
    raise @numeric.InvalidDimension("StateSpace::new: D must be p x m")
  }
  { a: a.copy(), b: b.copy(), c: c.copy(), d: d.copy() }
}

///|
/// Exact Zero-Order Hold (ZOH) continuous-to-discrete conversion using the Van Loan (1978)
/// augmented block-matrix exponential `expm([[A, B], [0, 0]] * dt)`.
/// Works accurately even when `A` is singular (e.g., pure integrators).
pub fn c2d_zoh(
  ss : StateSpace,
  dt : Double,
) -> StateSpace raise @numeric.NumericError {
  if dt <= 0.0 || !@numeric.is_finite(dt) {
    raise @numeric.InvalidInput("c2d_zoh: dt must be finite and > 0")
  }
  let n = ss.a.rows()
  let m = ss.b.cols()
  let dim = n + m
  let aug = @matrix.Matrix::zeros(dim, dim)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      aug.unsafe_set(i, j, ss.a.unsafe_get(i, j) * dt)
    }
    for j = 0; j < m; j = j + 1 {
      aug.unsafe_set(i, n + j, ss.b.unsafe_get(i, j) * dt)
    }
  }
  let exp_aug = @linalg.expm(aug)
  let ad = @matrix.Matrix::zeros(n, n)
  let bd = @matrix.Matrix::zeros(n, m)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      ad.unsafe_set(i, j, exp_aug.unsafe_get(i, j))
    }
    for j = 0; j < m; j = j + 1 {
      bd.unsafe_set(i, j, exp_aug.unsafe_get(i, n + j))
    }
  }
  { a: ad, b: bd, c: ss.c.copy(), d: ss.d.copy() }
}

///|
/// Exact bilinear (Tustin / trapezoidal) continuous-to-discrete state-space conversion:
/// `M = I - (dt/2) * A`,
/// `Ad = M^{-1} * (I + (dt/2) * A)`,
/// `Bd = dt * M^{-1} * B`,
/// `Cd = C * M^{-1}`,
/// `Dd = D + (dt/2) * C * M^{-1} * B`.
pub fn c2d_tustin(
  ss : StateSpace,
  dt : Double,
) -> StateSpace raise @numeric.NumericError {
  if dt <= 0.0 || !@numeric.is_finite(dt) {
    raise @numeric.InvalidInput("c2d_tustin: dt must be finite and > 0")
  }
  let n = ss.a.rows()
  let half = 0.5 * dt
  let eye = @matrix.Matrix::identity(n)
  let ha = ss.a.scale(half)
  let m_mat = eye.sub(ha)
  let i_plus_ha = eye.add(ha)
  let ad = @linalg.solve_matrix(m_mat, i_plus_ha)
  let m_inv_b = @linalg.solve_matrix(m_mat, ss.b)
  let bd = m_inv_b.scale(dt)
  let cd = @linalg.solve_matrix(m_mat.transpose(), ss.c.transpose()).transpose()
  let dd = ss.d.add(ss.c.mat_mul(m_inv_b).scale(half))
  { a: ad, b: bd, c: cd, d: dd }
}

///|
/// Frequency response evaluated across angular frequencies `omegas` (rad/s).
#derive(Debug)
pub struct BodeResult {
  omegas : Array[Double]
  mag_db : Array[Double]
  phase_rad : Array[Double]
  response : Array[@complex.Complex]
}

///|
/// Evaluates the continuous-time frequency response `H(j*w) = C * (j*w*I - A)^{-1} * B + D`
/// for the SISO channel `(input_idx -> output_idx)` across angular frequencies `omegas` (rad/s)
/// using `@linalg.solve_complex`.
pub fn bode_response(
  ss : StateSpace,
  omegas : Array[Double],
  input_idx? : Int = 0,
  output_idx? : Int = 0,
) -> BodeResult raise @numeric.NumericError {
  let n = ss.a.rows()
  let m = ss.b.cols()
  let p = ss.c.rows()
  if input_idx < 0 || input_idx >= m {
    raise @numeric.BoundsError("bode_response: input_idx out of range")
  }
  if output_idx < 0 || output_idx >= p {
    raise @numeric.BoundsError("bode_response: output_idx out of range")
  }
  let b_vec = Array::makei(n, fn(i) {
    @complex.Complex::from_real(ss.b.unsafe_get(i, input_idx))
  })
  let c_row = Array::makei(n, fn(j) { ss.c.unsafe_get(output_idx, j) })
  let d_val = ss.d.unsafe_get(output_idx, input_idx)
  let n_w = omegas.length()
  let mag_db = Array::make(n_w, 0.0)
  let phase_rad = Array::make(n_w, 0.0)
  let response = Array::make(n_w, @complex.Complex::zero())
  // Hoist (j*w*I - A) outside the frequency loop; only diagonal imaginary entries vary with w
  let jwi_minus_a = @matrix.ComplexMatrix::zeros(n, n)
  let a_raw = ss.a.raw_data()
  let jm_re = jwi_minus_a.raw_re()
  let jm_im = jwi_minus_a.raw_im()
  let nn = n * n
  for idx = 0; idx < nn; idx = idx + 1 {
    jm_re.unsafe_set(idx, -a_raw.unsafe_get(idx))
  }
  for k = 0; k < n_w; k = k + 1 {
    let w = omegas.unsafe_get(k)
    for i = 0; i < n; i = i + 1 {
      jm_im.unsafe_set(i * n + i, w)
    }
    let sol = @linalg.solve_complex(jwi_minus_a, b_vec)
    let mut h_re = d_val
    let mut h_im = 0.0
    for i = 0; i < n; i = i + 1 {
      let ci = c_row.unsafe_get(i)
      let si = sol.unsafe_get(i)
      h_re += ci * si.re
      h_im += ci * si.im
    }
    let h = @complex.Complex::new(h_re, h_im)
    response.unsafe_set(k, h)
    let mag = h.norm()
    mag_db.unsafe_set(k, 20.0 * @math.ln(mag) / @numeric.LN_10)
    phase_rad.unsafe_set(k, h.arg())
  }
  { omegas: omegas.copy(), mag_db, phase_rad, response }
}

///|
/// Computes the exact continuous-time unit-step response at `t_k = k * dt` (`k = 0..n_steps-1`)
/// for a unit step applied to channel `input_idx` starting from `x(0) = 0`, via exact ZOH
/// discretization.
/// Returns `(times, outputs)` where `outputs[k]` is the output vector `y(t_k)` of length `p`.
pub fn step_response(
  ss : StateSpace,
  dt : Double,
  n_steps : Int,
  input_idx? : Int = 0,
) -> (Array[Double], Array[Array[Double]]) raise @numeric.NumericError {
  if n_steps < 1 {
    raise @numeric.InvalidInput("step_response: n_steps must be >= 1")
  }
  let m = ss.b.cols()
  if input_idx < 0 || input_idx >= m {
    raise @numeric.BoundsError("step_response: input_idx out of range")
  }
  let disc = c2d_zoh(ss, dt)
  let n = disc.a.rows()
  let p = disc.c.rows()
  let bd_col = Array::makei(n, fn(i) { disc.b.unsafe_get(i, input_idx) })
  let dd_col = Array::makei(p, fn(i) { disc.d.unsafe_get(i, input_idx) })
  let times = Array::make(n_steps, 0.0)
  let outputs : Array[Array[Double]] = Array::make(n_steps, [])
  let mut x = Array::make(n, 0.0)
  for k = 0; k < n_steps; k = k + 1 {
    times[k] = k.to_double() * dt
    let cx = disc.c.mat_vec(x)
    outputs[k] = Array::makei(p, fn(i) { cx[i] + dd_col[i] })
    let ax = disc.a.mat_vec(x)
    x = Array::makei(n, fn(i) { ax[i] + bd_col[i] })
  }
  (times, outputs)
}

///|
/// Constructs the controllability matrix `C_trb = [B, A*B, A^2*B, ..., A^{n-1}*B]` (`n x (n*m)`).
pub fn controllability_matrix(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = a.rows()
  if n == 0 || !a.is_square() {
    raise @numeric.InvalidDimension(
      "controllability_matrix: A must be non-empty and square",
    )
  }
  let m = b.cols()
  if b.rows() != n || m == 0 {
    raise @numeric.InvalidDimension(
      "controllability_matrix: B must be n x m with m >= 1",
    )
  }
  let out = @matrix.Matrix::zeros(n, n * m)
  let mut cur = b.copy()
  for blk = 0; blk < n; blk = blk + 1 {
    let col_off = blk * m
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < m; j = j + 1 {
        out.unsafe_set(i, col_off + j, cur.unsafe_get(i, j))
      }
    }
    if blk + 1 < n {
      cur = a.mat_mul(cur)
    }
  }
  out
}

///|
/// Constructs the observability matrix `O_bsv = [C; C*A; C*A^2; ...; C*A^{n-1}]` (`(n*p) x n`).
pub fn observability_matrix(
  a : @matrix.Matrix,
  c : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = a.rows()
  if n == 0 || !a.is_square() {
    raise @numeric.InvalidDimension(
      "observability_matrix: A must be non-empty and square",
    )
  }
  let p = c.rows()
  if p == 0 || c.cols() != n {
    raise @numeric.InvalidDimension(
      "observability_matrix: C must be p x n with p >= 1",
    )
  }
  let out = @matrix.Matrix::zeros(n * p, n)
  let mut cur = c.copy()
  for blk = 0; blk < n; blk = blk + 1 {
    let row_off = blk * p
    for i = 0; i < p; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        out.unsafe_set(row_off + i, j, cur.unsafe_get(i, j))
      }
    }
    if blk + 1 < n {
      cur = cur.mat_mul(a)
    }
  }
  out
}

///|
/// Tests whether `(A, B)` is controllable (`rank([B, A*B, ..., A^{n-1}*B]) == n`)
/// using SVD singular-value rank threshold `tol`.
pub fn is_controllable(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  tol? : Double = 1.0e-10,
) -> Bool raise @numeric.NumericError {
  let ctrb = controllability_matrix(a, b)
  @linalg.rank(ctrb, rcond=tol) == a.rows()
}

///|
/// Tests whether `(A, C)` is observable (`rank([C; C*A; ...; C*A^{n-1}]) == n`)
/// using SVD singular-value rank threshold `tol`.
pub fn is_observable(
  a : @matrix.Matrix,
  c : @matrix.Matrix,
  tol? : Double = 1.0e-10,
) -> Bool raise @numeric.NumericError {
  let obsv = observability_matrix(a, c)
  @linalg.rank(obsv, rcond=tol) == a.rows()
}

///|
/// Continuous-time Linear-Quadratic Regulator (LQR).
///
/// Minimizes `J = integral_0^inf (x^T Q x + u^T R u) dt` subject to `dx/dt = A*x + B*u`.
/// Solves the Continuous Algebraic Riccati Equation via `@linalg.solve_care` and returns
/// `(K, P)` where `u = -K*x` (`K = R^{-1} B^T P`) stabilizes `A - B*K`.
pub fn lqr(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  q : @matrix.Matrix,
  r : @matrix.Matrix,
) -> (@matrix.Matrix, @matrix.Matrix) raise @numeric.NumericError {
  let p = @linalg.solve_care(a, b, q, r)
  let k = @linalg.solve_matrix(r, b.transpose().mat_mul(p))
  (k, p)
}

///|
/// Discrete-time Linear-Quadratic Regulator (DLQR).
///
/// Minimizes `J = sum_{k=0}^inf (x_k^T Q x_k + u_k^T R u_k)` subject to `x_{k+1} = A*x_k + B*u_k`.
/// Solves the Discrete Algebraic Riccati Equation via `@linalg.solve_dare` and returns
/// `(K, P)` where `u_k = -K*x_k` (`K = (R + B^T P B)^{-1} B^T P A`) stabilizes `A - B*K`.
pub fn dlqr(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  q : @matrix.Matrix,
  r : @matrix.Matrix,
) -> (@matrix.Matrix, @matrix.Matrix) raise @numeric.NumericError {
  let p = @linalg.solve_dare(a, b, q, r)
  let bt = b.transpose()
  let s = r.add(bt.mat_mul(p).mat_mul(b))
  let k = @linalg.solve_matrix(s, bt.mat_mul(p).mat_mul(a))
  (k, p)
}

///|
/// Continuous-time Linear-Quadratic Estimator (LQE / steady-state Kalman-Bucy filter).
///
/// For `dx/dt = A*x + w` (`E[w w^T] = q_proc`) and `y = C*x + v` (`E[v v^T] = r_meas`),
/// solves the dual CARE `A*P + P*A^T - P*C^T*R^{-1}*C*P + Q = 0` and returns `(L, P)`
/// where `L = P*C^T*R^{-1}` is the optimal observer gain stabilizing `A - L*C`.
pub fn lqe(
  a : @matrix.Matrix,
  c : @matrix.Matrix,
  q_proc : @matrix.Matrix,
  r_meas : @matrix.Matrix,
) -> (@matrix.Matrix, @matrix.Matrix) raise @numeric.NumericError {
  let p = @linalg.solve_care(a.transpose(), c.transpose(), q_proc, r_meas)
  let lt = @linalg.solve_matrix(r_meas.transpose(), c.mat_mul(p))
  (lt.transpose(), p)
}
