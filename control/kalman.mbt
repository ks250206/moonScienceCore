///|
/// State estimation & Bayesian filtering:
/// - Linear `KalmanFilter` with Joseph-form covariance update
/// - Rauch-Tung-Striebel (`rts_smoother`) fixed-interval optimal smoother
/// - `ExtendedKalmanFilter` (EKF) with optional automatic central-difference Jacobians
/// - `UnscentedKalmanFilter` (UKF) with Merwe-scaled sigma points via `@linalg.cholesky`

///|
/// Symmetrizes a square flat row-major buffer `0.5 * (P + P^T)` in-place (zero allocations).
fn symmetrize_raw_in_place(data : FixedArray[Double], n : Int) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = i + 1; j < n; j = j + 1 {
      let avg = 0.5 * (data.unsafe_get(ri + j) + data.unsafe_get(j * n + i))
      data.unsafe_set(ri + j, avg)
      data.unsafe_set(j * n + i, avg)
    }
  }
}

///|
/// Symmetrizes a square `@matrix.Matrix` in-place (zero allocations).
fn symmetrize_in_place(m : @matrix.Matrix) -> Unit {
  symmetrize_raw_in_place(m.raw_data(), m.rows())
}

///|
/// Symmetrizes a square matrix `0.5 * (P + P^T)` returning a new matrix.
fn symmetrize(m : @matrix.Matrix) -> @matrix.Matrix {
  let out = m.copy()
  symmetrize_in_place(out)
  out
}

///|
/// Transposes a square `n x n` flat row-major buffer in-place.
fn transpose_square_in_place(data : FixedArray[Double], n : Int) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = i + 1; j < n; j = j + 1 {
      let tmp = data.unsafe_get(ri + j)
      data.unsafe_set(ri + j, data.unsafe_get(j * n + i))
      data.unsafe_set(j * n + i, tmp)
    }
  }
}

///|
/// Transposes an `r x c` flat row-major buffer `src` into `dst` (`c x r`).
fn transpose_raw_into(
  src : FixedArray[Double],
  dst : FixedArray[Double],
  r : Int,
  c : Int,
) -> Unit {
  for i = 0; i < r; i = i + 1 {
    let ri = i * c
    for j = 0; j < c; j = j + 1 {
      dst.unsafe_set(j * r + i, src.unsafe_get(ri + j))
    }
  }
}

///|
/// Zero-allocation solver for `K * S = P_xz` (`K`, `P_xz` are `n x m`, `S` is `m x m` symmetric).
/// Uses a scalar fast path when `m == 1`, in-place Cholesky factorization when `m > 1`,
/// and automatic LU fallback (`@linalg.solve_matrix`) if `S` is numerically indefinite.
fn solve_right_gain_raw(
  pxz : FixedArray[Double],
  s_raw : FixedArray[Double],
  n : Int,
  m : Int,
  k_out : FixedArray[Double],
  chol_l : FixedArray[Double],
  inv_d : FixedArray[Double],
  tmp_m : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  if m == 1 {
    let s00 = s_raw.unsafe_get(0)
    if !@numeric.is_finite(s00) || s00.abs() <= 1.0e-30 {
      raise @numeric.SingularMatrix("control: singular scalar covariance")
    }
    let inv_s = 1.0 / s00
    for r = 0; r < n; r = r + 1 {
      k_out.unsafe_set(r, pxz.unsafe_get(r) * inv_s)
    }
    return
  }
  let mut chol_ok = true
  for i = 0; i < m; i = i + 1 {
    let ri = i * m
    for j = 0; j < i; j = j + 1 {
      let rj = j * m
      let mut sum = s_raw.unsafe_get(ri + j)
      for k = 0; k < j; k = k + 1 {
        sum -= chol_l.unsafe_get(ri + k) * chol_l.unsafe_get(rj + k)
      }
      chol_l.unsafe_set(ri + j, sum * inv_d.unsafe_get(j))
    }
    let mut diag = s_raw.unsafe_get(ri + i)
    for k = 0; k < i; k = k + 1 {
      let lik = chol_l.unsafe_get(ri + k)
      diag -= lik * lik
    }
    if diag <= 0.0 || !@numeric.is_finite(diag) {
      chol_ok = false
      break
    }
    let lii = diag.sqrt()
    chol_l.unsafe_set(ri + i, lii)
    inv_d.unsafe_set(i, 1.0 / lii)
  }
  if chol_ok {
    for r = 0; r < n; r = r + 1 {
      let ro = r * m
      for i = 0; i < m; i = i + 1 {
        let ri = i * m
        let mut sum = pxz.unsafe_get(ro + i)
        for j = 0; j < i; j = j + 1 {
          sum -= chol_l.unsafe_get(ri + j) * tmp_m.unsafe_get(j)
        }
        tmp_m.unsafe_set(i, sum * inv_d.unsafe_get(i))
      }
      for i = m - 1; i >= 0; i = i - 1 {
        let mut sum = tmp_m.unsafe_get(i)
        for j = i + 1; j < m; j = j + 1 {
          sum -= chol_l.unsafe_get(j * m + i) * k_out.unsafe_get(ro + j)
        }
        k_out.unsafe_set(ro + i, sum * inv_d.unsafe_get(i))
      }
    }
    return
  }
  // LU fallback when S is not strictly positive definite
  let st_mat = @matrix.Matrix::zeros(m, m)
  transpose_raw_into(s_raw, st_mat.raw_data(), m, m)
  let pxzt_mat = @matrix.Matrix::zeros(m, n)
  transpose_raw_into(pxz, pxzt_mat.raw_data(), n, m)
  let kt = @linalg.solve_matrix(st_mat, pxzt_mat)
  transpose_raw_into(kt.raw_data(), k_out, m, n)
}

///|
/// Solves `K * S = P_xz` (equivalently `S^T * K^T = P_xz^T`) without explicit matrix inversion.
fn solve_right_gain(
  pxz : @matrix.Matrix,
  s : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = pxz.rows()
  let m = pxz.cols()
  let out = @matrix.Matrix::zeros(n, m)
  let chol_l = FixedArray::make(m * m, 0.0)
  let inv_d = FixedArray::make(m, 0.0)
  let tmp_m = FixedArray::make(m, 0.0)
  solve_right_gain_raw(
    pxz.raw_data(),
    s.raw_data(),
    n,
    m,
    out.raw_data(),
    chol_l,
    inv_d,
    tmp_m,
  )
  out
}

///|
/// Joseph-form covariance update: `P_new = (I - K*H) * P * (I - K*H)^T + K * R * K^T`,
/// symmetrized to guarantee symmetry and positive semi-definiteness.
fn joseph_update(
  p : @matrix.Matrix,
  k : @matrix.Matrix,
  h : @matrix.Matrix,
  r : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = p.rows()
  let m = r.rows()
  let i_kh = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    i_kh.unsafe_set(i * n + i, 1.0)
  }
  @matrix.dgemm_raw(n, n, m, -1.0, k.raw_data(), h.raw_data(), 1.0, i_kh)
  let tmp_nn = FixedArray::make(n * n, 0.0)
  @matrix.dgemm_raw(n, n, n, 1.0, i_kh, p.raw_data(), 0.0, tmp_nn)
  transpose_square_in_place(i_kh, n)
  let out = @matrix.Matrix::zeros(n, n)
  let out_raw = out.raw_data()
  @matrix.dgemm_raw(n, n, n, 1.0, tmp_nn, i_kh, 0.0, out_raw)
  let kr = FixedArray::make(n * m, 0.0)
  @matrix.dgemm_raw(n, m, m, 1.0, k.raw_data(), r.raw_data(), 0.0, kr)
  let kt = FixedArray::make(m * n, 0.0)
  transpose_raw_into(k.raw_data(), kt, n, m)
  @matrix.dgemm_raw(n, n, m, 1.0, kr, kt, 1.0, out_raw)
  symmetrize_raw_in_place(out_raw, n)
  out
}

///|
/// Discrete-time Linear Kalman Filter:
/// - State model: `x_{k} = F * x_{k-1} + B * u_{k-1} + w_k`, `w_k ~ N(0, Q)`
/// - Measurement model: `z_k = H * x_k + v_k`, `v_k ~ N(0, R)`
pub struct KalmanFilter {
  f : @matrix.Matrix
  h : @matrix.Matrix
  q : @matrix.Matrix
  r : @matrix.Matrix
  b : @matrix.Matrix?
  x : Array[Double]
  p : @matrix.Matrix
  priv n : Int
  priv m : Int
  priv ft : FixedArray[Double]
  priv ht : FixedArray[Double]
  priv tmp_nn1 : FixedArray[Double]
  priv tmp_nn2 : FixedArray[Double]
  priv tmp_nm : FixedArray[Double]
  priv k_mat : FixedArray[Double]
  priv kt_mat : FixedArray[Double]
  priv s_mat : FixedArray[Double]
  priv chol_l : FixedArray[Double]
  priv inv_d : FixedArray[Double]
  priv x_buf : FixedArray[Double]
  priv innov : FixedArray[Double]
  priv tmp_m : FixedArray[Double]
}

///|
/// Creates a linear `KalmanFilter` after validating all matrix and vector dimensions.
pub fn KalmanFilter::new(
  f : @matrix.Matrix,
  h : @matrix.Matrix,
  q : @matrix.Matrix,
  r : @matrix.Matrix,
  x0 : Array[Double],
  p0 : @matrix.Matrix,
  b? : @matrix.Matrix,
) -> KalmanFilter raise @numeric.NumericError {
  let n = f.rows()
  if n == 0 || !f.is_square() {
    raise @numeric.InvalidDimension(
      "KalmanFilter::new: F must be non-empty and square",
    )
  }
  if x0.length() != n {
    raise @numeric.InvalidDimension(
      "KalmanFilter::new: x0 length must match F dimension",
    )
  }
  if p0.rows() != n || p0.cols() != n {
    raise @numeric.InvalidDimension("KalmanFilter::new: P0 must be n x n")
  }
  if q.rows() != n || q.cols() != n {
    raise @numeric.InvalidDimension("KalmanFilter::new: Q must be n x n")
  }
  let m = h.rows()
  if m == 0 || h.cols() != n {
    raise @numeric.InvalidDimension(
      "KalmanFilter::new: H must be m x n with m >= 1",
    )
  }
  if r.rows() != m || r.cols() != m {
    raise @numeric.InvalidDimension("KalmanFilter::new: R must be m x m")
  }
  let b_copy = match b {
    Some(bm) => {
      if bm.rows() != n || bm.cols() == 0 {
        raise @numeric.InvalidDimension(
          "KalmanFilter::new: B must have n rows and >= 1 column",
        )
      }
      Some(bm.copy())
    }
    None => None
  }
  let f_copy = f.copy()
  let h_copy = h.copy()
  let ft = FixedArray::make(n * n, 0.0)
  transpose_raw_into(f_copy.raw_data(), ft, n, n)
  let ht = FixedArray::make(n * m, 0.0)
  transpose_raw_into(h_copy.raw_data(), ht, m, n)
  {
    f: f_copy,
    h: h_copy,
    q: q.copy(),
    r: r.copy(),
    b: b_copy,
    x: x0.copy(),
    p: symmetrize(p0),
    n,
    m,
    ft,
    ht,
    tmp_nn1: FixedArray::make(n * n, 0.0),
    tmp_nn2: FixedArray::make(n * n, 0.0),
    tmp_nm: FixedArray::make(n * m, 0.0),
    k_mat: FixedArray::make(n * m, 0.0),
    kt_mat: FixedArray::make(m * n, 0.0),
    s_mat: FixedArray::make(m * m, 0.0),
    chol_l: FixedArray::make(m * m, 0.0),
    inv_d: FixedArray::make(m, 0.0),
    x_buf: FixedArray::make(n, 0.0),
    innov: FixedArray::make(m, 0.0),
    tmp_m: FixedArray::make(m, 0.0),
  }
}

///|
/// Prediction step: `x = F * x (+ B * u)` and `P = F * P * F^T + Q` (zero heap allocations).
pub fn KalmanFilter::predict(
  self : KalmanFilter,
  u? : Array[Double],
) -> Unit raise @numeric.NumericError {
  let n = self.n
  let f_raw = self.f.raw_data()
  let x = self.x
  let x_buf = self.x_buf
  match u {
    Some(uv) =>
      match self.b {
        Some(bm) => {
          let b_cols = bm.cols()
          if uv.length() != b_cols {
            raise @numeric.InvalidDimension(
              "KalmanFilter::predict: control vector length must match B.cols()",
            )
          }
          let b_raw = bm.raw_data()
          for i = 0; i < n; i = i + 1 {
            let fi = i * n
            let bi = i * b_cols
            let mut s = 0.0
            for j = 0; j < n; j = j + 1 {
              s += f_raw.unsafe_get(fi + j) * x.unsafe_get(j)
            }
            for j = 0; j < b_cols; j = j + 1 {
              s += b_raw.unsafe_get(bi + j) * uv.unsafe_get(j)
            }
            x_buf.unsafe_set(i, s)
          }
        }
        None =>
          raise @numeric.InvalidInput(
            "KalmanFilter::predict: control vector u provided without B matrix",
          )
      }
    None =>
      for i = 0; i < n; i = i + 1 {
        let fi = i * n
        let mut s = 0.0
        for j = 0; j < n; j = j + 1 {
          s += f_raw.unsafe_get(fi + j) * x.unsafe_get(j)
        }
        x_buf.unsafe_set(i, s)
      }
  }
  for i = 0; i < n; i = i + 1 {
    x.unsafe_set(i, x_buf.unsafe_get(i))
  }
  let p_raw = self.p.raw_data()
  let q_raw = self.q.raw_data()
  transpose_raw_into(f_raw, self.ft, n, n)
  @matrix.dgemm_raw(n, n, n, 1.0, f_raw, p_raw, 0.0, self.tmp_nn1)
  let nn = n * n
  for idx = 0; idx < nn; idx = idx + 1 {
    p_raw.unsafe_set(idx, q_raw.unsafe_get(idx))
  }
  @matrix.dgemm_raw(n, n, n, 1.0, self.tmp_nn1, self.ft, 1.0, p_raw)
  symmetrize_raw_in_place(p_raw, n)
}

///|
/// Measurement update step using the numerically stable Joseph-form covariance update
/// (zero heap allocations in the SPD / scalar fast paths).
pub fn KalmanFilter::update(
  self : KalmanFilter,
  z : Array[Double],
) -> Unit raise @numeric.NumericError {
  let n = self.n
  let m = self.m
  if z.length() != m {
    raise @numeric.InvalidDimension(
      "KalmanFilter::update: measurement length must match H.rows()",
    )
  }
  let h_raw = self.h.raw_data()
  let r_raw = self.r.raw_data()
  let p_raw = self.p.raw_data()
  let x = self.x
  let innov = self.innov
  for i = 0; i < m; i = i + 1 {
    let hi = i * n
    let mut hx = 0.0
    for j = 0; j < n; j = j + 1 {
      hx += h_raw.unsafe_get(hi + j) * x.unsafe_get(j)
    }
    innov.unsafe_set(i, z.unsafe_get(i) - hx)
  }
  // tmp_nm = P * H^T (n x m)
  transpose_raw_into(h_raw, self.ht, m, n)
  @matrix.dgemm_raw(n, m, n, 1.0, p_raw, self.ht, 0.0, self.tmp_nm)
  // s_mat = H * (P * H^T) + R (m x m)
  let mm = m * m
  for idx = 0; idx < mm; idx = idx + 1 {
    self.s_mat.unsafe_set(idx, r_raw.unsafe_get(idx))
  }
  @matrix.dgemm_raw(m, m, n, 1.0, h_raw, self.tmp_nm, 1.0, self.s_mat)
  symmetrize_raw_in_place(self.s_mat, m)
  // Solve K * S = P * H^T into k_mat
  solve_right_gain_raw(
    self.tmp_nm,
    self.s_mat,
    n,
    m,
    self.k_mat,
    self.chol_l,
    self.inv_d,
    self.tmp_m,
  )
  // x += K * innov
  let k_mat = self.k_mat
  for i = 0; i < n; i = i + 1 {
    let ki = i * m
    let mut dx = 0.0
    for j = 0; j < m; j = j + 1 {
      dx += k_mat.unsafe_get(ki + j) * innov.unsafe_get(j)
    }
    x.unsafe_set(i, x.unsafe_get(i) + dx)
  }
  // In-place Joseph update: P = (I - K*H) * P * (I - K*H)^T + K * R * K^T
  let nn = n * n
  let tmp_nn1 = self.tmp_nn1
  for idx = 0; idx < nn; idx = idx + 1 {
    tmp_nn1.unsafe_set(idx, 0.0)
  }
  for i = 0; i < n; i = i + 1 {
    tmp_nn1.unsafe_set(i * n + i, 1.0)
  }
  @matrix.dgemm_raw(n, n, m, -1.0, k_mat, h_raw, 1.0, tmp_nn1)
  @matrix.dgemm_raw(n, n, n, 1.0, tmp_nn1, p_raw, 0.0, self.tmp_nn2)
  transpose_square_in_place(tmp_nn1, n)
  @matrix.dgemm_raw(n, n, n, 1.0, self.tmp_nn2, tmp_nn1, 0.0, p_raw)
  @matrix.dgemm_raw(n, m, m, 1.0, k_mat, r_raw, 0.0, self.tmp_nm)
  transpose_raw_into(k_mat, self.kt_mat, n, m)
  @matrix.dgemm_raw(n, n, m, 1.0, self.tmp_nm, self.kt_mat, 1.0, p_raw)
  symmetrize_raw_in_place(p_raw, n)
}

///|
/// Returns a copy of the current estimated state vector.
pub fn KalmanFilter::state(self : KalmanFilter) -> Array[Double] {
  self.x.copy()
}

///|
/// Returns a copy of the current state error covariance matrix.
pub fn KalmanFilter::covariance(self : KalmanFilter) -> @matrix.Matrix {
  self.p.copy()
}

///|
/// Result of fixed-interval Rauch-Tung-Striebel (RTS) smoothing.
#derive(Debug)
pub struct RtsResult {
  smoothed_states : Array[Array[Double]]
  smoothed_covs : Array[@matrix.Matrix]
}

///|
/// Fixed-interval Rauch-Tung-Striebel (RTS) optimal smoother.
///
/// Runs a forward Kalman filter over `measurements[0..T-1]` (treating `(x0, P0)` as the
/// prior at step `k = 0` before `measurements[0]`, then predicting & updating for `k = 1..T-1`),
/// followed by the backward RTS pass:
/// `G_k = P_{k|k} * F^T * P_{k+1|k}^{-1}`
/// `x_{k|T-1} = x_{k|k} + G_k * (x_{k+1|T-1} - x_{k+1|k})`
/// `P_{k|T-1} = P_{k|k} + G_k * (P_{k+1|T-1} - P_{k+1|k}) * G_k^T`.
pub fn rts_smoother(
  f : @matrix.Matrix,
  h : @matrix.Matrix,
  q : @matrix.Matrix,
  r : @matrix.Matrix,
  x0 : Array[Double],
  p0 : @matrix.Matrix,
  measurements : Array[Array[Double]],
  b? : @matrix.Matrix,
  controls? : Array[Array[Double]],
) -> RtsResult raise @numeric.NumericError {
  let kf = match b {
    Some(bm) => KalmanFilter::new(f, h, q, r, x0, p0, b=bm)
    None => KalmanFilter::new(f, h, q, r, x0, p0)
  }
  let t_len = measurements.length()
  if t_len == 0 {
    return { smoothed_states: [], smoothed_covs: [] }
  }
  match controls {
    Some(us) =>
      if us.length() < t_len - 1 || us.length() > t_len {
        raise @numeric.InvalidDimension(
          "rts_smoother: controls length must be T - 1 or T",
        )
      }
    None => ()
  }
  let x_filt : Array[Array[Double]] = Array::make(t_len, [])
  let p_filt : Array[@matrix.Matrix] = Array::make(t_len, p0)
  let x_pred : Array[Array[Double]] = Array::make(t_len, [])
  let p_pred : Array[@matrix.Matrix] = Array::make(t_len, p0)
  // Step 0: prior (x0, p0) updated by measurements[0]
  x_pred[0] = kf.state()
  p_pred[0] = kf.covariance()
  kf.update(measurements[0])
  x_filt[0] = kf.state()
  p_filt[0] = kf.covariance()
  // Steps 1 .. T-1: predict then update
  for k = 1; k < t_len; k = k + 1 {
    match controls {
      Some(us) => kf.predict(u=us[k - 1])
      None => kf.predict()
    }
    x_pred[k] = kf.state()
    p_pred[k] = kf.covariance()
    kf.update(measurements[k])
    x_filt[k] = kf.state()
    p_filt[k] = kf.covariance()
  }
  // Backward RTS pass with hoisted scratch buffers, dgemm_raw, and Cholesky solve
  let n = x0.length()
  let nn = n * n
  let smoothed_states : Array[Array[Double]] = Array::make(t_len, [])
  let smoothed_covs : Array[@matrix.Matrix] = Array::make(t_len, p0)
  smoothed_states[t_len - 1] = x_filt[t_len - 1].copy()
  smoothed_covs[t_len - 1] = p_filt[t_len - 1].copy()
  let ft = kf.ft
  let pf_ft = FixedArray::make(nn, 0.0)
  let g_k = FixedArray::make(nn, 0.0)
  let dp_next = FixedArray::make(nn, 0.0)
  let tmp_nn = FixedArray::make(nn, 0.0)
  let chol_l = FixedArray::make(nn, 0.0)
  let inv_d = FixedArray::make(n, 0.0)
  let tmp_n = FixedArray::make(n, 0.0)
  let dx_next = FixedArray::make(n, 0.0)
  for k = t_len - 2; k >= 0; k = k - 1 {
    let pf_raw = p_filt[k].raw_data()
    let pp_next_raw = p_pred[k + 1].raw_data()
    @matrix.dgemm_raw(n, n, n, 1.0, pf_raw, ft, 0.0, pf_ft)
    solve_right_gain_raw(pf_ft, pp_next_raw, n, n, g_k, chol_l, inv_d, tmp_n)
    let sm_next = smoothed_states[k + 1]
    let xp_next = x_pred[k + 1]
    let xf_k = x_filt[k]
    for i = 0; i < n; i = i + 1 {
      dx_next.unsafe_set(i, sm_next.unsafe_get(i) - xp_next.unsafe_get(i))
    }
    let sm_x = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut corr = 0.0
      for j = 0; j < n; j = j + 1 {
        corr += g_k.unsafe_get(ri + j) * dx_next.unsafe_get(j)
      }
      sm_x.unsafe_set(i, xf_k.unsafe_get(i) + corr)
    }
    smoothed_states[k] = sm_x
    let sm_cov_next_raw = smoothed_covs[k + 1].raw_data()
    for idx = 0; idx < nn; idx = idx + 1 {
      dp_next.unsafe_set(idx, sm_cov_next_raw.unsafe_get(idx) - pp_next_raw.unsafe_get(idx))
    }
    @matrix.dgemm_raw(n, n, n, 1.0, g_k, dp_next, 0.0, tmp_nn)
    transpose_square_in_place(g_k, n)
    let p_sm = p_filt[k].copy()
    let p_sm_raw = p_sm.raw_data()
    @matrix.dgemm_raw(n, n, n, 1.0, tmp_nn, g_k, 1.0, p_sm_raw)
    symmetrize_raw_in_place(p_sm_raw, n)
    smoothed_covs[k] = p_sm
  }
  { smoothed_states, smoothed_covs }
}

///|
/// Extended Kalman Filter (EKF) for nonlinear state-space models with Joseph-form
/// covariance updates and automatic numerical Jacobian fallback.
pub struct ExtendedKalmanFilter {
  mut x : Array[Double]
  mut p : @matrix.Matrix
}

///|
/// Creates an `ExtendedKalmanFilter` initialized with state `x0` and covariance `p0`.
pub fn ExtendedKalmanFilter::new(
  x0 : Array[Double],
  p0 : @matrix.Matrix,
) -> ExtendedKalmanFilter raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::new: x0 must be non-empty",
    )
  }
  if p0.rows() != n || p0.cols() != n {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::new: P0 must be n x n",
    )
  }
  { x: x0.copy(), p: symmetrize(p0) }
}

///|
/// EKF prediction step through nonlinear transition `f_fn` and process noise covariance `q`.
/// If analytic Jacobian `f_jac` is omitted, computes a central-difference numerical Jacobian.
pub fn ExtendedKalmanFilter::predict(
  self : ExtendedKalmanFilter,
  f_fn : (Array[Double]) -> Array[Double],
  q : @matrix.Matrix,
  f_jac? : (Array[Double]) -> @matrix.Matrix,
) -> Unit raise @numeric.NumericError {
  let n = self.x.length()
  if q.rows() != n || q.cols() != n {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::predict: Q must be n x n",
    )
  }
  let x_cur = self.x.copy()
  let f_mat = match f_jac {
    Some(jfn) => jfn(x_cur)
    None => @matrix.Matrix::from_rows(@numeric.numerical_jacobian(f_fn, x_cur))
  }
  if f_mat.rows() != n || f_mat.cols() != n {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::predict: Jacobian F must be n x n",
    )
  }
  let x_pred = f_fn(x_cur)
  if x_pred.length() != n {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::predict: f_fn output length must equal state dimension",
    )
  }
  let fpft = f_mat.mat_mul(self.p).mat_mul(f_mat.transpose())
  self.x = x_pred
  self.p = symmetrize(fpft.add(q))
}

///|
/// EKF measurement update step through nonlinear measurement model `h_fn`, observation `z`,
/// and measurement noise covariance `r`, using the Joseph-form covariance update.
/// If analytic Jacobian `h_jac` is omitted, computes a central-difference numerical Jacobian.
pub fn ExtendedKalmanFilter::update(
  self : ExtendedKalmanFilter,
  h_fn : (Array[Double]) -> Array[Double],
  z : Array[Double],
  r : @matrix.Matrix,
  h_jac? : (Array[Double]) -> @matrix.Matrix,
) -> Unit raise @numeric.NumericError {
  let n = self.x.length()
  let m = z.length()
  if m == 0 {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::update: measurement z must be non-empty",
    )
  }
  if r.rows() != m || r.cols() != m {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::update: R must be m x m",
    )
  }
  let x_cur = self.x.copy()
  let z_pred = h_fn(x_cur)
  if z_pred.length() != m {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::update: h_fn output length must match z length",
    )
  }
  let h_mat = match h_jac {
    Some(jfn) => jfn(x_cur)
    None => @matrix.Matrix::from_rows(@numeric.numerical_jacobian(h_fn, x_cur))
  }
  if h_mat.rows() != m || h_mat.cols() != n {
    raise @numeric.InvalidDimension(
      "ExtendedKalmanFilter::update: Jacobian H must be m x n",
    )
  }
  let innov = Array::makei(m, fn(i) { z[i] - z_pred[i] })
  let pht = self.p.mat_mul(h_mat.transpose())
  let s = symmetrize(h_mat.mat_mul(pht).add(r))
  let k = solve_right_gain(pht, s)
  let dx = k.mat_vec(innov)
  for i = 0; i < n; i = i + 1 {
    self.x[i] += dx[i]
  }
  self.p = joseph_update(self.p, k, h_mat, r)
}

///|
/// Returns a copy of the current EKF state estimate.
pub fn ExtendedKalmanFilter::state(self : ExtendedKalmanFilter) -> Array[Double] {
  self.x.copy()
}

///|
/// Returns a copy of the current EKF error covariance matrix.
pub fn ExtendedKalmanFilter::covariance(
  self : ExtendedKalmanFilter,
) -> @matrix.Matrix {
  self.p.copy()
}

///|
/// Unscented Kalman Filter (UKF) using Merwe-scaled sigma points propagated via
/// Cholesky square-root factorization (`@linalg.cholesky`).
pub struct UnscentedKalmanFilter {
  x : Array[Double]
  p : @matrix.Matrix
  n : Int
  lambda : Double
  wm : FixedArray[Double]
  wc : FixedArray[Double]
  priv n_sig : Int
  priv scaled_p : @matrix.Matrix
  priv sigmas : Array[Array[Double]]
  priv prop_sigmas : Array[Array[Double]]
  priv dx_buf : FixedArray[Double]
}

///|
/// Creates a Merwe-scaled `UnscentedKalmanFilter`.
/// Default parameters: `alpha = 0.1` (well-conditioned Merwe scaling avoiding extreme negative
/// central covariance weight), `beta = 2.0` (optimal for Gaussian priors), `kappa = 0.0`.
pub fn UnscentedKalmanFilter::new(
  x0 : Array[Double],
  p0 : @matrix.Matrix,
  alpha? : Double = 0.1,
  beta? : Double = 2.0,
  kappa? : Double = 0.0,
) -> UnscentedKalmanFilter raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidDimension(
      "UnscentedKalmanFilter::new: x0 must be non-empty",
    )
  }
  if p0.rows() != n || p0.cols() != n {
    raise @numeric.InvalidDimension(
      "UnscentedKalmanFilter::new: P0 must be n x n",
    )
  }
  if alpha <= 0.0 || !@numeric.is_finite(alpha) {
    raise @numeric.InvalidInput(
      "UnscentedKalmanFilter::new: alpha must be finite and > 0",
    )
  }
  let nf = n.to_double()
  let lambda = alpha * alpha * (nf + kappa) - nf
  let denom = nf + lambda
  if denom <= 0.0 || !@numeric.is_finite(denom) {
    raise @numeric.InvalidInput(
      "UnscentedKalmanFilter::new: n + lambda must be > 0",
    )
  }
  let n_sig = 2 * n + 1
  let w_rest = 0.5 / denom
  let wm = FixedArray::make(n_sig, w_rest)
  let wc = FixedArray::make(n_sig, w_rest)
  wm.unsafe_set(0, lambda / denom)
  wc.unsafe_set(0, lambda / denom + (1.0 - alpha * alpha + beta))
  let sigmas = Array::makei(n_sig, fn(_) { Array::make(n, 0.0) })
  let prop_sigmas : Array[Array[Double]] = Array::make(n_sig, [])
  {
    x: x0.copy(),
    p: symmetrize(p0),
    n,
    lambda,
    wm,
    wc,
    n_sig,
    scaled_p: @matrix.Matrix::zeros(n, n),
    sigmas,
    prop_sigmas,
    dx_buf: FixedArray::make(n, 0.0),
  }
}

///|
/// Generates the `2*n + 1` Merwe-scaled sigma points into `self.sigmas` in-place.
/// Includes a tiny relative diagonal jitter fallback if nonlinear updates leave `P`
/// barely indefinite at machine roundoff.
fn UnscentedKalmanFilter::fill_sigma_points(
  self : UnscentedKalmanFilter,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  let scale = n.to_double() + self.lambda
  let p_raw = self.p.raw_data()
  let sp_raw = self.scaled_p.raw_data()
  let nn = n * n
  for idx = 0; idx < nn; idx = idx + 1 {
    sp_raw.unsafe_set(idx, scale * p_raw.unsafe_get(idx))
  }
  symmetrize_raw_in_place(sp_raw, n)
  let mut chol_opt : @linalg.CholeskyResult? = Some(@linalg.cholesky(self.scaled_p)) catch {
    _ => None
  }
  if chol_opt is None {
    let mut max_diag = 1.0
    for i = 0; i < n; i = i + 1 {
      let d = sp_raw.unsafe_get(i * n + i).abs()
      if d > max_diag {
        max_diag = d
      }
    }
    let jitters = [1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6]
    for jit in jitters {
      let reg = self.scaled_p.copy()
      let reg_raw = reg.raw_data()
      let eps = jit * max_diag
      for i = 0; i < n; i = i + 1 {
        let diag_v = reg_raw.unsafe_get(i * n + i)
        reg_raw.unsafe_set(i * n + i, (if diag_v > 0.0 { diag_v } else { 0.0 }) + eps)
      }
      let attempt : @linalg.CholeskyResult? = Some(@linalg.cholesky(reg)) catch {
        _ => None
      }
      if attempt is Some(_) {
        chol_opt = attempt
        break
      }
    }
  }
  let chol = match chol_opt {
    Some(c) => c
    None =>
      raise @numeric.NotPositiveDefinite(
        "UnscentedKalmanFilter: covariance matrix is not positive definite",
      )
  }
  let l_raw = chol.l.raw_data()
  let sigmas = self.sigmas
  let x = self.x
  let s0 = sigmas.unsafe_get(0)
  for r = 0; r < n; r = r + 1 {
    s0.unsafe_set(r, x.unsafe_get(r))
  }
  for col = 0; col < n; col = col + 1 {
    let p_plus = sigmas.unsafe_get(1 + col)
    let p_minus = sigmas.unsafe_get(1 + n + col)
    for row = 0; row < n; row = row + 1 {
      let delta = l_raw.unsafe_get(row * n + col)
      let x_r = x.unsafe_get(row)
      p_plus.unsafe_set(row, x_r + delta)
      p_minus.unsafe_set(row, x_r - delta)
    }
  }
}

///|
/// UKF prediction step propagating sigma points through `f_fn` and adding process noise `q`.
pub fn UnscentedKalmanFilter::predict(
  self : UnscentedKalmanFilter,
  f_fn : (Array[Double]) -> Array[Double],
  q : @matrix.Matrix,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  if q.rows() != n || q.cols() != n {
    raise @numeric.InvalidDimension(
      "UnscentedKalmanFilter::predict: Q must be n x n",
    )
  }
  self.fill_sigma_points()
  let n_sig = self.n_sig
  let sigmas = self.sigmas
  let y_sigmas = self.prop_sigmas
  for i = 0; i < n_sig; i = i + 1 {
    let yi = f_fn(sigmas.unsafe_get(i).copy())
    if yi.length() != n {
      raise @numeric.InvalidDimension(
        "UnscentedKalmanFilter::predict: f_fn output length must equal state dimension",
      )
    }
    y_sigmas.unsafe_set(i, yi)
  }
  // Cancellation-free weighted mean anchored at propagated central sigma point y0
  let y0 = y_sigmas.unsafe_get(0)
  let x = self.x
  for r = 0; r < n; r = r + 1 {
    x.unsafe_set(r, y0.unsafe_get(r))
  }
  for i = 1; i < n_sig; i = i + 1 {
    let w = self.wm.unsafe_get(i)
    let yi = y_sigmas.unsafe_get(i)
    for r = 0; r < n; r = r + 1 {
      x.unsafe_set(r, x.unsafe_get(r) + w * (yi.unsafe_get(r) - y0.unsafe_get(r)))
    }
  }
  // Weighted covariance + Q: compute upper triangle c >= r and mirror symmetrically
  let p_raw = self.p.raw_data()
  let q_raw = q.raw_data()
  let nn = n * n
  for idx = 0; idx < nn; idx = idx + 1 {
    p_raw.unsafe_set(idx, q_raw.unsafe_get(idx))
  }
  symmetrize_raw_in_place(p_raw, n)
  let dx = self.dx_buf
  for i = 0; i < n_sig; i = i + 1 {
    let w = self.wc.unsafe_get(i)
    let yi = y_sigmas.unsafe_get(i)
    for r = 0; r < n; r = r + 1 {
      dx.unsafe_set(r, yi.unsafe_get(r) - x.unsafe_get(r))
    }
    for r = 0; r < n; r = r + 1 {
      let wdr = w * dx.unsafe_get(r)
      let row_off = r * n
      for c = r; c < n; c = c + 1 {
        p_raw.unsafe_set(row_off + c, p_raw.unsafe_get(row_off + c) + wdr * dx.unsafe_get(c))
      }
    }
  }
  for r = 0; r < n; r = r + 1 {
    let row_off = r * n
    for c = r + 1; c < n; c = c + 1 {
      p_raw.unsafe_set(c * n + r, p_raw.unsafe_get(row_off + c))
    }
  }
}

///|
/// UKF measurement update step transforming sigma points through `h_fn` with observation `z`
/// and measurement noise covariance `r`.
pub fn UnscentedKalmanFilter::update(
  self : UnscentedKalmanFilter,
  h_fn : (Array[Double]) -> Array[Double],
  z : Array[Double],
  r : @matrix.Matrix,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  let m = z.length()
  if m == 0 {
    raise @numeric.InvalidDimension(
      "UnscentedKalmanFilter::update: measurement z must be non-empty",
    )
  }
  if r.rows() != m || r.cols() != m {
    raise @numeric.InvalidDimension(
      "UnscentedKalmanFilter::update: R must be m x m",
    )
  }
  self.fill_sigma_points()
  let n_sig = self.n_sig
  let sigmas = self.sigmas
  let z_sigmas = self.prop_sigmas
  for i = 0; i < n_sig; i = i + 1 {
    let zi = h_fn(sigmas.unsafe_get(i).copy())
    if zi.length() != m {
      raise @numeric.InvalidDimension(
        "UnscentedKalmanFilter::update: h_fn output length must match z length",
      )
    }
    z_sigmas.unsafe_set(i, zi)
  }
  // Cancellation-free predicted measurement mean anchored at z0
  let z0 = z_sigmas.unsafe_get(0)
  let z_mean = FixedArray::makei(m, fn(i) { z0.unsafe_get(i) })
  for i = 1; i < n_sig; i = i + 1 {
    let w = self.wm.unsafe_get(i)
    let zi = z_sigmas.unsafe_get(i)
    for row = 0; row < m; row = row + 1 {
      z_mean.unsafe_set(
        row,
        z_mean.unsafe_get(row) + w * (zi.unsafe_get(row) - z0.unsafe_get(row)),
      )
    }
  }
  // Innovation covariance S (upper triangle + mirror) and cross-covariance P_xz
  let r_raw = r.raw_data()
  let s_raw = FixedArray::makei(m * m, fn(i) { r_raw.unsafe_get(i) })
  symmetrize_raw_in_place(s_raw, m)
  let pxz_raw = FixedArray::make(n * m, 0.0)
  let dx = self.dx_buf
  let dz = FixedArray::make(m, 0.0)
  let x = self.x
  for i = 0; i < n_sig; i = i + 1 {
    let w = self.wc.unsafe_get(i)
    let xi = sigmas.unsafe_get(i)
    let zi = z_sigmas.unsafe_get(i)
    for row = 0; row < m; row = row + 1 {
      dz.unsafe_set(row, zi.unsafe_get(row) - z_mean.unsafe_get(row))
    }
    for row = 0; row < n; row = row + 1 {
      dx.unsafe_set(row, xi.unsafe_get(row) - x.unsafe_get(row))
    }
    for row = 0; row < m; row = row + 1 {
      let wdzr = w * dz.unsafe_get(row)
      let s_off = row * m
      for col = row; col < m; col = col + 1 {
        s_raw.unsafe_set(s_off + col, s_raw.unsafe_get(s_off + col) + wdzr * dz.unsafe_get(col))
      }
    }
    for row = 0; row < n; row = row + 1 {
      let wdxr = w * dx.unsafe_get(row)
      let p_off = row * m
      for col = 0; col < m; col = col + 1 {
        pxz_raw.unsafe_set(
          p_off + col,
          pxz_raw.unsafe_get(p_off + col) + wdxr * dz.unsafe_get(col),
        )
      }
    }
  }
  for row = 0; row < m; row = row + 1 {
    let s_off = row * m
    for col = row + 1; col < m; col = col + 1 {
      s_raw.unsafe_set(col * m + row, s_raw.unsafe_get(s_off + col))
    }
  }
  let k_raw = FixedArray::make(n * m, 0.0)
  let chol_l = FixedArray::make(m * m, 0.0)
  let inv_d = FixedArray::make(m, 0.0)
  let tmp_m = FixedArray::make(m, 0.0)
  solve_right_gain_raw(pxz_raw, s_raw, n, m, k_raw, chol_l, inv_d, tmp_m)
  for i = 0; i < m; i = i + 1 {
    dz.unsafe_set(i, z.unsafe_get(i) - z_mean.unsafe_get(i))
  }
  for i = 0; i < n; i = i + 1 {
    let ki = i * m
    let mut sum = 0.0
    for j = 0; j < m; j = j + 1 {
      sum += k_raw.unsafe_get(ki + j) * dz.unsafe_get(j)
    }
    x.unsafe_set(i, x.unsafe_get(i) + sum)
  }
  // P = P - K * S * K^T in-place
  let ks_raw = FixedArray::make(n * m, 0.0)
  @matrix.dgemm_raw(n, m, m, 1.0, k_raw, s_raw, 0.0, ks_raw)
  let kt_raw = FixedArray::make(m * n, 0.0)
  transpose_raw_into(k_raw, kt_raw, n, m)
  let p_raw = self.p.raw_data()
  @matrix.dgemm_raw(n, n, m, -1.0, ks_raw, kt_raw, 1.0, p_raw)
  symmetrize_raw_in_place(p_raw, n)
}

///|
/// Returns a copy of the current UKF state estimate.
pub fn UnscentedKalmanFilter::state(
  self : UnscentedKalmanFilter,
) -> Array[Double] {
  self.x.copy()
}

///|
/// Returns a copy of the current UKF error covariance matrix.
pub fn UnscentedKalmanFilter::covariance(
  self : UnscentedKalmanFilter,
) -> @matrix.Matrix {
  self.p.copy()
}
