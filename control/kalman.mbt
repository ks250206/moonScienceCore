///|
/// State estimation & Bayesian filtering:
/// - Linear `KalmanFilter` with Joseph-form covariance update
/// - Rauch-Tung-Striebel (`rts_smoother`) fixed-interval optimal smoother
/// - `ExtendedKalmanFilter` (EKF) with optional automatic central-difference Jacobians
/// - `UnscentedKalmanFilter` (UKF) with Merwe-scaled sigma points via `@linalg.cholesky`

///|
/// Symmetrizes a square matrix `0.5 * (P + P^T)` to suppress floating-point asymmetry.
fn symmetrize(m : @matrix.Matrix) -> @matrix.Matrix {
  let n = m.rows()
  let out = m.copy()
  for i = 0; i < n; i = i + 1 {
    for j = i + 1; j < n; j = j + 1 {
      let avg = 0.5 * (m.unsafe_get(i, j) + m.unsafe_get(j, i))
      out.unsafe_set(i, j, avg)
      out.unsafe_set(j, i, avg)
    }
  }
  out
}

///|
/// Solves `K * S = P_xz` (equivalently `S^T * K^T = P_xz^T`) without explicit matrix inversion.
fn solve_right_gain(
  pxz : @matrix.Matrix,
  s : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let kt = @linalg.solve_matrix(s.transpose(), pxz.transpose())
  kt.transpose()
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
  let eye = @matrix.Matrix::identity(n)
  let kh = k.mat_mul(h)
  let i_kh = eye.sub(kh)
  let term1 = i_kh.mat_mul(p).mat_mul(i_kh.transpose())
  let term2 = k.mat_mul(r).mat_mul(k.transpose())
  symmetrize(term1.add(term2))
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
  mut x : Array[Double]
  mut p : @matrix.Matrix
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
  {
    f: f.copy(),
    h: h.copy(),
    q: q.copy(),
    r: r.copy(),
    b: b_copy,
    x: x0.copy(),
    p: symmetrize(p0),
  }
}

///|
/// Prediction step: `x = F * x (+ B * u)` and `P = F * P * F^T + Q`.
pub fn KalmanFilter::predict(
  self : KalmanFilter,
  u? : Array[Double],
) -> Unit raise @numeric.NumericError {
  let x_pred = self.f.mat_vec(self.x)
  match u {
    Some(uv) =>
      match self.b {
        Some(bm) => {
          if uv.length() != bm.cols() {
            raise @numeric.InvalidDimension(
              "KalmanFilter::predict: control vector length must match B.cols()",
            )
          }
          let bu = bm.mat_vec(uv)
          for i = 0; i < x_pred.length(); i = i + 1 {
            x_pred[i] += bu[i]
          }
        }
        None =>
          raise @numeric.InvalidInput(
            "KalmanFilter::predict: control vector u provided without B matrix",
          )
      }
    None => ()
  }
  let fpft = self.f.mat_mul(self.p).mat_mul(self.f.transpose())
  self.x = x_pred
  self.p = symmetrize(fpft.add(self.q))
}

///|
/// Measurement update step using the numerically stable Joseph-form covariance update.
pub fn KalmanFilter::update(
  self : KalmanFilter,
  z : Array[Double],
) -> Unit raise @numeric.NumericError {
  let m = self.h.rows()
  if z.length() != m {
    raise @numeric.InvalidDimension(
      "KalmanFilter::update: measurement length must match H.rows()",
    )
  }
  let hx = self.h.mat_vec(self.x)
  let innov = Array::makei(m, fn(i) { z[i] - hx[i] })
  let ht = self.h.transpose()
  let pht = self.p.mat_mul(ht)
  let s = symmetrize(self.h.mat_mul(pht).add(self.r))
  let k = solve_right_gain(pht, s)
  let dx = k.mat_vec(innov)
  for i = 0; i < self.x.length(); i = i + 1 {
    self.x[i] += dx[i]
  }
  self.p = joseph_update(self.p, k, self.h, self.r)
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
  // Backward RTS pass
  let n = x0.length()
  let smoothed_states : Array[Array[Double]] = Array::make(t_len, [])
  let smoothed_covs : Array[@matrix.Matrix] = Array::make(t_len, p0)
  smoothed_states[t_len - 1] = x_filt[t_len - 1].copy()
  smoothed_covs[t_len - 1] = p_filt[t_len - 1].copy()
  let ft = f.transpose()
  for k = t_len - 2; k >= 0; k = k - 1 {
    let pf_ft = p_filt[k].mat_mul(ft)
    let g_k = solve_right_gain(pf_ft, p_pred[k + 1])
    let dx_next = Array::makei(n, fn(i) {
      smoothed_states[k + 1][i] - x_pred[k + 1][i]
    })
    let corr = g_k.mat_vec(dx_next)
    smoothed_states[k] = Array::makei(n, fn(i) { x_filt[k][i] + corr[i] })
    let dp_next = smoothed_covs[k + 1].sub(p_pred[k + 1])
    let p_sm = p_filt[k].add(g_k.mat_mul(dp_next).mat_mul(g_k.transpose()))
    smoothed_covs[k] = symmetrize(p_sm)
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
  mut x : Array[Double]
  mut p : @matrix.Matrix
  n : Int
  lambda : Double
  wm : FixedArray[Double]
  wc : FixedArray[Double]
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
  { x: x0.copy(), p: symmetrize(p0), n, lambda, wm, wc }
}

///|
/// Generates the `2*n + 1` Merwe-scaled sigma points from `(self.x, self.p)`.
/// Includes a tiny relative diagonal jitter fallback if nonlinear updates leave `P`
/// barely indefinite at machine roundoff.
fn UnscentedKalmanFilter::sigma_points(
  self : UnscentedKalmanFilter,
) -> Array[Array[Double]] raise @numeric.NumericError {
  let n = self.n
  let scale = self.n.to_double() + self.lambda
  let scaled_p = symmetrize(self.p.scale(scale))
  let mut chol_opt : @linalg.CholeskyResult? = Some(@linalg.cholesky(scaled_p)) catch {
    _ => None
  }
  if chol_opt is None {
    let mut max_diag = 1.0
    for i = 0; i < n; i = i + 1 {
      let d = scaled_p.unsafe_get(i, i).abs()
      if d > max_diag {
        max_diag = d
      }
    }
    let jitters = [1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6]
    for jit in jitters {
      let reg = scaled_p.copy()
      let eps = jit * max_diag
      for i = 0; i < n; i = i + 1 {
        let diag_v = reg.unsafe_get(i, i)
        reg.unsafe_set(i, i, (if diag_v > 0.0 { diag_v } else { 0.0 }) + eps)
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
  let l = chol.l
  let pts : Array[Array[Double]] = Array::make(2 * n + 1, [])
  pts[0] = self.x.copy()
  for col = 0; col < n; col = col + 1 {
    let p_plus = Array::make(n, 0.0)
    let p_minus = Array::make(n, 0.0)
    for row = 0; row < n; row = row + 1 {
      let delta = l.unsafe_get(row, col)
      let x_r = self.x[row]
      p_plus[row] = x_r + delta
      p_minus[row] = x_r - delta
    }
    pts[1 + col] = p_plus
    pts[1 + n + col] = p_minus
  }
  pts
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
  let sigmas = self.sigma_points()
  let n_sig = sigmas.length()
  let y_sigmas : Array[Array[Double]] = Array::make(n_sig, [])
  for i = 0; i < n_sig; i = i + 1 {
    let yi = f_fn(sigmas[i])
    if yi.length() != n {
      raise @numeric.InvalidDimension(
        "UnscentedKalmanFilter::predict: f_fn output length must equal state dimension",
      )
    }
    y_sigmas[i] = yi
  }
  // Cancellation-free weighted mean anchored at the propagated central sigma point y0:
  // sum_i w_m[i] * y_i = y0 + sum_{i=1}^{2n} w_m[i] * (y_i - y0)
  let y0 = y_sigmas[0]
  let x_mean = y0.copy()
  for i = 1; i < n_sig; i = i + 1 {
    let w = self.wm.unsafe_get(i)
    let yi = y_sigmas[i]
    for r = 0; r < n; r = r + 1 {
      x_mean[r] += w * (yi[r] - y0[r])
    }
  }
  // Weighted covariance + Q
  let p_new = q.copy()
  for i = 0; i < n_sig; i = i + 1 {
    let w = self.wc.unsafe_get(i)
    let yi = y_sigmas[i]
    for r = 0; r < n; r = r + 1 {
      let dr = yi[r] - x_mean[r]
      for c = 0; c < n; c = c + 1 {
        let dc = yi[c] - x_mean[c]
        p_new.unsafe_set(r, c, p_new.unsafe_get(r, c) + w * dr * dc)
      }
    }
  }
  self.x = x_mean
  self.p = symmetrize(p_new)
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
  let sigmas = self.sigma_points()
  let n_sig = sigmas.length()
  let z_sigmas : Array[Array[Double]] = Array::make(n_sig, [])
  for i = 0; i < n_sig; i = i + 1 {
    let zi = h_fn(sigmas[i])
    if zi.length() != m {
      raise @numeric.InvalidDimension(
        "UnscentedKalmanFilter::update: h_fn output length must match z length",
      )
    }
    z_sigmas[i] = zi
  }
  // Cancellation-free predicted measurement mean anchored at z0
  let z0 = z_sigmas[0]
  let z_mean = z0.copy()
  for i = 1; i < n_sig; i = i + 1 {
    let w = self.wm.unsafe_get(i)
    let zi = z_sigmas[i]
    for row = 0; row < m; row = row + 1 {
      z_mean[row] += w * (zi[row] - z0[row])
    }
  }
  // Innovation covariance S and cross-covariance P_xz
  let s_mat = r.copy()
  let pxz = @matrix.Matrix::zeros(n, m)
  for i = 0; i < n_sig; i = i + 1 {
    let w = self.wc.unsafe_get(i)
    let xi = sigmas[i]
    let zi = z_sigmas[i]
    for row = 0; row < m; row = row + 1 {
      let dzr = zi[row] - z_mean[row]
      for col = 0; col < m; col = col + 1 {
        let dzc = zi[col] - z_mean[col]
        s_mat.unsafe_set(row, col, s_mat.unsafe_get(row, col) + w * dzr * dzc)
      }
    }
    for row = 0; row < n; row = row + 1 {
      let dxr = xi[row] - self.x[row]
      for col = 0; col < m; col = col + 1 {
        let dzc = zi[col] - z_mean[col]
        pxz.unsafe_set(row, col, pxz.unsafe_get(row, col) + w * dxr * dzc)
      }
    }
  }
  let s_sym = symmetrize(s_mat)
  let k = solve_right_gain(pxz, s_sym)
  let innov = Array::makei(m, fn(i) { z[i] - z_mean[i] })
  let dx = k.mat_vec(innov)
  for i = 0; i < n; i = i + 1 {
    self.x[i] += dx[i]
  }
  let kskt = k.mat_mul(s_sym).mat_mul(k.transpose())
  self.p = symmetrize(self.p.sub(kskt))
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
