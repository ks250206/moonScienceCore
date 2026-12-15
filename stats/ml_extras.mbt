///|
/// Classical ML, Spectral Unmixing, Supervised Learning, Preprocessing, Cross-Validation,
/// Evaluation Metrics, Multivariate Log-Densities, and Streaming Online Statistics.

// ============================================================================
// 1. Numerically Stable Math Primitives
// ============================================================================

///|
/// Numerically stable `log(sum_i exp(xs[i]))`. Returns `-infinity` for an empty array.
pub fn logsumexp(xs : Array[Double]) -> Double {
  let n = xs.length()
  if n == 0 {
    return -1.0 / 0.0
  }
  let mut max_v = xs.unsafe_get(0)
  for i = 1; i < n; i = i + 1 {
    let v = xs.unsafe_get(i)
    if v > max_v {
      max_v = v
    }
  }
  if !@numeric.is_finite(max_v) {
    return max_v
  }
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += @math.exp(xs.unsafe_get(i) - max_v)
  }
  max_v + @math.ln(sum)
}

///|
/// Numerically stable softmax probabilities `exp(x_i) / sum_j exp(x_j)`.
pub fn softmax(xs : Array[Double]) -> Array[Double] {
  let n = xs.length()
  if n == 0 {
    return []
  }
  let mut max_v = xs.unsafe_get(0)
  for i = 1; i < n; i = i + 1 {
    let v = xs.unsafe_get(i)
    if v > max_v {
      max_v = v
    }
  }
  let out = Array::make(n, 0.0)
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    let e = @math.exp(xs.unsafe_get(i) - max_v)
    out.unsafe_set(i, e)
    sum += e
  }
  let inv = 1.0 / sum
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, out.unsafe_get(i) * inv)
  }
  out
}

///|
/// Numerically stable log-softmax `x_i - logsumexp(x)`.
pub fn log_softmax(xs : Array[Double]) -> Array[Double] {
  let n = xs.length()
  if n == 0 {
    return []
  }
  let lse = logsumexp(xs)
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, xs.unsafe_get(i) - lse)
  }
  out
}

///|
/// Overflow-safe logistic sigmoid `1 / (1 + exp(-x))`.
pub fn sigmoid(x : Double) -> Double {
  if x >= 0.0 {
    1.0 / (1.0 + @math.exp(-x))
  } else {
    let e = @math.exp(x)
    e / (1.0 + e)
  }
}

///|
/// Overflow-safe softplus `log(1 + exp(x))`.
pub fn softplus(x : Double) -> Double {
  if x > 35.0 {
    x
  } else if x < -35.0 {
    @math.exp(x)
  } else if x > 0.0 {
    x + @math.ln(1.0 + @math.exp(-x))
  } else {
    @math.ln(1.0 + @math.exp(x))
  }
}

///|
/// Cross-entropy loss `-sum_i target_probs[i] * log_softmax(logits)[i]`.
pub fn cross_entropy(
  logits : Array[Double],
  target_probs : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = logits.length()
  if n == 0 || target_probs.length() != n {
    raise @numeric.InvalidDimension(
      "stats::cross_entropy: logits and target_probs must have equal non-zero length",
    )
  }
  for i = 0; i < n; i = i + 1 {
    if target_probs.unsafe_get(i) < 0.0 {
      raise @numeric.OutOfRange(
        "stats::cross_entropy: target_probs entries must be >= 0",
      )
    }
  }
  let lp = log_softmax(logits)
  let mut loss = 0.0
  for i = 0; i < n; i = i + 1 {
    let t = target_probs.unsafe_get(i)
    if t > 0.0 {
      loss -= t * lp.unsafe_get(i)
    }
  }
  loss
}

///|
/// Kullback-Leibler divergence `D_KL(p || q) = sum_i p[i] * ln(p[i] / q[i])`.
pub fn kl_divergence(
  p : Array[Double],
  q : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = p.length()
  if n == 0 || q.length() != n {
    raise @numeric.InvalidDimension(
      "stats::kl_divergence: p and q must have equal non-zero length",
    )
  }
  let mut kl = 0.0
  for i = 0; i < n; i = i + 1 {
    let pi = p.unsafe_get(i)
    let qi = q.unsafe_get(i)
    if pi < 0.0 || qi < 0.0 {
      raise @numeric.OutOfRange(
        "stats::kl_divergence: probability entries must be >= 0",
      )
    }
    if pi > 0.0 {
      if qi == 0.0 {
        return 1.0 / 0.0
      }
      kl += pi * @math.ln(pi / qi)
    }
  }
  kl
}

// ============================================================================
// 2. Spectral Unmixing & Factor Analysis (NMF, FastICA)
// ============================================================================

///|
/// Result of Non-Negative Matrix Factorization `V ~= W * H` with `W >= 0, H >= 0`.
#derive(Debug)
pub struct NmfResult {
  w : @matrix.Matrix
  h : @matrix.Matrix
  reconstruction_err : Double
  iterations : Int
}

///|
/// Non-Negative Matrix Factorization (NMF) via Hierarchical Alternating Least Squares (HALS)
/// accelerated with `Matrix::mat_mul`. Ideal for spectral unmixing (XRD, XPS, EELS, Raman).
/// Rejects negative entries in `v`.
pub fn nmf(
  v : @matrix.Matrix,
  n_components : Int,
  max_iter? : Int = 300,
  tol? : Double = 1.0e-6,
  seed? : UInt64 = 42UL,
) -> NmfResult raise @numeric.NumericError {
  let m = v.rows()
  let n = v.cols()
  if m == 0 || n == 0 {
    raise @numeric.InvalidDimension("stats::nmf: input matrix must be non-empty")
  }
  if n_components < 1 {
    raise @numeric.OutOfRange("stats::nmf: n_components must be >= 1")
  }
  if max_iter < 1 || tol < 0.0 {
    raise @numeric.OutOfRange("stats::nmf: requires max_iter >= 1 and tol >= 0")
  }
  let v_raw = v.raw_data()
  let total_v = m * n
  let mut v_sum = 0.0
  let mut v_sq = 0.0
  for idx = 0; idx < total_v; idx = idx + 1 {
    let val = v_raw.unsafe_get(idx)
    if val < 0.0 || !@numeric.is_finite(val) {
      raise @numeric.InvalidInput(
        "stats::nmf: input matrix must contain finite non-negative entries",
      )
    }
    v_sum += val
    v_sq += val * val
  }
  let v_norm = v_sq.sqrt()
  let k = n_components
  if v_norm == 0.0 {
    return {
      w: @matrix.Matrix::zeros(m, k),
      h: @matrix.Matrix::zeros(k, n),
      reconstruction_err: 0.0,
      iterations: 0,
    }
  }
  let rng = @random.Rng::new(seed)
  let scale = (v_sum / (total_v.to_double() * k.to_double())).sqrt()
  let init_scale = if scale > 1.0e-12 { scale } else { 1.0 }
  let w = @matrix.Matrix::zeros(m, k)
  let h = @matrix.Matrix::zeros(k, n)
  let w_data = w.raw_data()
  let h_data = h.raw_data()
  for idx = 0; idx < m * k; idx = idx + 1 {
    w_data.unsafe_set(idx, init_scale * (0.1 + 0.9 * rng.uniform()))
  }
  for idx = 0; idx < k * n; idx = idx + 1 {
    h_data.unsafe_set(idx, init_scale * (0.1 + 0.9 * rng.uniform()))
  }
  let mut prev_err = v_norm
  let mut err = v_norm
  let mut iters = 0
  let eps = 1.0e-15
  for it = 1; it <= max_iter; it = it + 1 {
    iters = it
    // Update H (k x n) via HALS using A = W^T * V (k x n) and B = W^T * W (k x k)
    let wt = w.transpose()
    let a = wt.mat_mul(v)
    let b = wt.mat_mul(w)
    let a_raw = a.raw_data()
    let b_raw = b.raw_data()
    for j = 0; j < k; j = j + 1 {
      let denom = b_raw.unsafe_get(j * k + j)
      if denom > eps {
        let inv_denom = 1.0 / denom
        let j_n = j * n
        let j_k = j * k
        for c = 0; c < n; c = c + 1 {
          let mut dot = 0.0
          for l = 0; l < k; l = l + 1 {
            if l != j {
              dot += b_raw.unsafe_get(j_k + l) * h_data.unsafe_get(l * n + c)
            }
          }
          let val = (a_raw.unsafe_get(j_n + c) - dot) * inv_denom
          h_data.unsafe_set(j_n + c, if val > 0.0 { val } else { 0.0 })
        }
      }
    }
    // Update W (m x k) via HALS using C = V * H^T (m x k) and D = H * H^T (k x k)
    let ht = h.transpose()
    let c_mat = v.mat_mul(ht)
    let d_mat = h.mat_mul(ht)
    let c_raw = c_mat.raw_data()
    let d_raw = d_mat.raw_data()
    for j = 0; j < k; j = j + 1 {
      let denom = d_raw.unsafe_get(j * k + j)
      if denom > eps {
        let inv_denom = 1.0 / denom
        for r = 0; r < m; r = r + 1 {
          let r_k = r * k
          let mut dot = 0.0
          for l = 0; l < k; l = l + 1 {
            if l != j {
              dot += w_data.unsafe_get(r_k + l) * d_raw.unsafe_get(l * k + j)
            }
          }
          let val = (c_raw.unsafe_get(r_k + j) - dot) * inv_denom
          w_data.unsafe_set(r_k + j, if val > 0.0 { val } else { 0.0 })
        }
      }
    }
    // Check reconstruction error ||V - W * H||_F
    let wh = w.mat_mul(h)
    let wh_raw = wh.raw_data()
    let mut diff_sq = 0.0
    for idx = 0; idx < total_v; idx = idx + 1 {
      let d = v_raw.unsafe_get(idx) - wh_raw.unsafe_get(idx)
      diff_sq += d * d
    }
    err = diff_sq.sqrt()
    if it > 1 && (prev_err - err).abs() <= tol * @cmp.maximum(1.0, v_norm) {
      break
    }
    prev_err = err
  }
  { w, h, reconstruction_err: err, iterations: iters }
}

///|
/// Result of Independent Component Analysis (FastICA).
/// - `sources`: `(n_samples, n_components)` estimated independent sources `S = (X - mean) * unmixing^T`
/// - `mixing`: `(n_features, n_components)` mixing matrix `A` such that `X - mean ~= S * A^T`
/// - `unmixing`: `(n_components, n_features)` unmixing matrix `W`
/// - `mean`: feature means subtracted before whitening
#derive(Debug)
pub struct IcaResult {
  sources : @matrix.Matrix
  mixing : @matrix.Matrix
  unmixing : @matrix.Matrix
  mean : Array[Double]
  iterations : Int
}

///|
/// Symmetric decorrelation `W <- (W W^T)^{-1/2} W` via symmetric eigendecomposition.
fn sym_decorrelate(w : @matrix.Matrix) -> @matrix.Matrix raise @numeric.NumericError {
  let k = w.rows()
  let wwt = w.mat_mul(w.transpose())
  let eig = @linalg.eigh(wwt)
  let vals = eig.eigenvalues
  let vecs = eig.eigenvectors
  let v_raw = vecs.raw_data()
  // Build E * diag(1/sqrt(lambda))
  let scaled = FixedArray::make(k * k, 0.0)
  for r = 0; r < k; r = r + 1 {
    let r_k = r * k
    for c = 0; c < k; c = c + 1 {
      let ev = vals.unsafe_get(c)
      let inv_s = if ev > 1.0e-15 { 1.0 / ev.sqrt() } else { 0.0 }
      scaled.unsafe_set(r_k + c, v_raw.unsafe_get(r_k + c) * inv_s)
    }
  }
  let inv_sqrt = @matrix.Matrix::from_fixed(k, k, scaled).mat_mul(vecs.transpose())
  inv_sqrt.mat_mul(w)
}

///|
/// FastICA with centering, SVD whitening, and symmetric `logcosh` (`g(u) = tanh(u)`) updates.
/// Input `x` has shape `(n_samples, n_features)`.
pub fn fast_ica(
  x : @matrix.Matrix,
  n_components : Int,
  max_iter? : Int = 200,
  tol? : Double = 1.0e-6,
  seed? : UInt64 = 42UL,
) -> IcaResult raise @numeric.NumericError {
  let n_samples = x.rows()
  let n_features = x.cols()
  if n_samples < 2 || n_features < 1 {
    raise @numeric.InvalidDimension(
      "stats::fast_ica: requires at least 2 samples and 1 feature",
    )
  }
  let max_k = @cmp.minimum(n_samples, n_features)
  if n_components < 1 || n_components > max_k {
    raise @numeric.OutOfRange(
      "stats::fast_ica: n_components must be in [1, min(n_samples, n_features)]",
    )
  }
  if max_iter < 1 || tol <= 0.0 {
    raise @numeric.OutOfRange("stats::fast_ica: requires max_iter >= 1 and tol > 0")
  }
  // 1. Center columns
  let x_raw = x.raw_data()
  let col_mean = Array::make(n_features, 0.0)
  for i = 0; i < n_samples; i = i + 1 {
    let off = i * n_features
    for j = 0; j < n_features; j = j + 1 {
      col_mean.unsafe_set(j, col_mean.unsafe_get(j) + x_raw.unsafe_get(off + j))
    }
  }
  let inv_n = 1.0 / n_samples.to_double()
  for j = 0; j < n_features; j = j + 1 {
    col_mean.unsafe_set(j, col_mean.unsafe_get(j) * inv_n)
  }
  let xc_data = FixedArray::make(n_samples * n_features, 0.0)
  for i = 0; i < n_samples; i = i + 1 {
    let off = i * n_features
    for j = 0; j < n_features; j = j + 1 {
      xc_data.unsafe_set(off + j, x_raw.unsafe_get(off + j) - col_mean.unsafe_get(j))
    }
  }
  let xc = @matrix.Matrix::from_fixed(n_samples, n_features, xc_data)
  // 2. SVD whitening: Xc = U * diag(s) * Vt
  let dec = @linalg.svd(xc)
  let k = n_components
  let sqrt_n = n_samples.to_double().sqrt()
  let vt_raw = dec.vt.raw_data()
  let vt_cols = dec.vt.cols()
  let k_mat_data = FixedArray::make(k * n_features, 0.0)
  let k_pinv_data = FixedArray::make(n_features * k, 0.0)
  for i = 0; i < k; i = i + 1 {
    let si = dec.s.unsafe_get(i)
    if si <= 1.0e-12 {
      raise @numeric.SingularMatrix(
        "stats::fast_ica: data matrix is rank-deficient for requested n_components",
      )
    }
    let scale_w = sqrt_n / si
    let scale_p = si / sqrt_n
    let vt_off = i * vt_cols
    let k_off = i * n_features
    for j = 0; j < n_features; j = j + 1 {
      let v_ij = vt_raw.unsafe_get(vt_off + j)
      k_mat_data.unsafe_set(k_off + j, scale_w * v_ij)
      k_pinv_data.unsafe_set(j * k + i, scale_p * v_ij)
    }
  }
  let whitening = @matrix.Matrix::from_fixed(k, n_features, k_mat_data)
  let dewhitening = @matrix.Matrix::from_fixed(n_features, k, k_pinv_data)
  // X1 = K * Xc^T (k x n_samples), cov(X1) = I_k
  let x1 = whitening.mat_mul(xc.transpose())
  let x1t = x1.transpose()
  // 3. Initialize orthogonal W (k x k)
  let rng = @random.Rng::new(seed)
  let w0_data = FixedArray::make(k * k, 0.0)
  for idx = 0; idx < k * k; idx = idx + 1 {
    w0_data.unsafe_set(idx, rng.normal())
  }
  let mut w = sym_decorrelate(@matrix.Matrix::from_fixed(k, k, w0_data))
  let mut iters = 0
  // 4. Symmetric FastICA iterations with logcosh g(u) = tanh(u), g'(u) = 1 - tanh(u)^2
  for it = 1; it <= max_iter; it = it + 1 {
    iters = it
    let wx = w.mat_mul(x1)
    let wx_raw = wx.raw_data()
    let g_data = FixedArray::make(k * n_samples, 0.0)
    let gp_mean = FixedArray::make(k, 0.0)
    for i = 0; i < k; i = i + 1 {
      let off = i * n_samples
      let mut gp_sum = 0.0
      for t = 0; t < n_samples; t = t + 1 {
        let th = @math.tanh(wx_raw.unsafe_get(off + t))
        g_data.unsafe_set(off + t, th)
        gp_sum += 1.0 - th * th
      }
      gp_mean.unsafe_set(i, gp_sum * inv_n)
    }
    let gx1t = @matrix.Matrix::from_fixed(k, n_samples, g_data).mat_mul(x1t)
    let gx_raw = gx1t.raw_data()
    let w_raw = w.raw_data()
    let w_next_data = FixedArray::make(k * k, 0.0)
    for i = 0; i < k; i = i + 1 {
      let gp = gp_mean.unsafe_get(i)
      let off = i * k
      for j = 0; j < k; j = j + 1 {
        w_next_data.unsafe_set(
          off + j,
          gx_raw.unsafe_get(off + j) * inv_n - gp * w_raw.unsafe_get(off + j),
        )
      }
    }
    let w_new = sym_decorrelate(@matrix.Matrix::from_fixed(k, k, w_next_data))
    // Convergence criterion: max_i | |diag(W_new * W^T)[i]| - 1 |
    let w_new_raw = w_new.raw_data()
    let mut lim = 0.0
    for i = 0; i < k; i = i + 1 {
      let off = i * k
      let mut dot = 0.0
      for j = 0; j < k; j = j + 1 {
        dot += w_new_raw.unsafe_get(off + j) * w_raw.unsafe_get(off + j)
      }
      let diff = (dot.abs() - 1.0).abs()
      if diff > lim {
        lim = diff
      }
    }
    w = w_new
    if lim < tol {
      break
    }
  }
  let unmixing = w.mat_mul(whitening)
  let sources = xc.mat_mul(unmixing.transpose())
  let mixing = dewhitening.mat_mul(w.transpose())
  { sources, mixing, unmixing, mean: col_mean, iterations: iters }
}

// ============================================================================
// 3. Supervised ML Primitives (Kernel Ridge Regression, Logistic Regression)
// ============================================================================

///|
/// Fitted Kernel Ridge Regression model solving `(K + alpha * I) dual_coef = y`.
#derive(Debug)
pub struct KrrModel {
  x_train : @matrix.Matrix
  dual_coef : Array[Double]
  kernel : @spatial.KernelKind
  alpha : Double
}

///|
/// Fits Kernel Ridge Regression on training matrix `x` (`n x d`) and targets `y` (`n`)
/// with kernel `kernel` and L2 regularization `alpha >= 0`.
/// Solves `(K + alpha * I) dual_coef = y` via Cholesky with automatic LU fallback.
pub fn krr_fit(
  x : @matrix.Matrix,
  y : Array[Double],
  kernel : @spatial.KernelKind,
  alpha? : Double = 1.0,
) -> KrrModel raise @numeric.NumericError {
  let n = x.rows()
  if n == 0 || x.cols() == 0 || y.length() != n {
    raise @numeric.InvalidDimension(
      "stats::krr_fit: x must be non-empty and y.length() must equal x.rows()",
    )
  }
  if alpha < 0.0 || !@numeric.is_finite(alpha) {
    raise @numeric.OutOfRange("stats::krr_fit: alpha must be finite and >= 0")
  }
  let k_mat = @spatial.kernel_matrix(x, x, kernel)
  let k_raw = k_mat.raw_data()
  for i = 0; i < n; i = i + 1 {
    k_raw.unsafe_set(i * n + i, k_raw.unsafe_get(i * n + i) + alpha)
  }
  let dual_coef = try {
    let chol = @linalg.cholesky(k_mat)
    @linalg.cholesky_solve(chol, y)
  } catch {
    _ => @linalg.solve(k_mat, y)
  }
  { x_train: x.copy(), dual_coef, kernel, alpha }
}

///|
/// Predicts target values for test samples `x_test` (`m x d`).
pub fn KrrModel::predict(
  self : KrrModel,
  x_test : @matrix.Matrix,
) -> Array[Double] raise @numeric.NumericError {
  if x_test.rows() == 0 || x_test.cols() != self.x_train.cols() {
    raise @numeric.InvalidDimension(
      "KrrModel::predict: x_test must be non-empty with matching feature count",
    )
  }
  let k_test = @spatial.kernel_matrix(x_test, self.x_train, self.kernel)
  k_test.mat_vec(self.dual_coef)
}

///|
/// Fitted L2-regularized Logistic Regression model (binary and multinomial softmax).
/// For binary classification (`n_classes == 2`), `weights` has shape `(1, n_features)` and
/// `intercepts` has length `1` representing the class-1 log-odds `w . x + b`.
/// For multinomial (`n_classes >= 3`), `weights` has shape `(n_classes, n_features)` and
/// `intercepts` has length `n_classes`.
#derive(Debug)
pub struct LogisticModel {
  weights : @matrix.Matrix
  intercepts : Array[Double]
  n_classes : Int
  n_features : Int
  fit_intercept : Bool
  n_iter : Int
  converged : Bool
}

///|
/// Fits L2-regularized binary or multinomial Logistic Regression using `@optimize.l_bfgs_b`
/// with exact analytic gradients. Class labels in `y` must be integers in `0 ..< n_classes`.
pub fn logistic_regression_fit(
  x : @matrix.Matrix,
  y : Array[Int],
  alpha? : Double = 1.0,
  fit_intercept? : Bool = true,
  max_iter? : Int = 200,
  tol? : Double = 1.0e-6,
) -> LogisticModel raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d == 0 || y.length() != n {
    raise @numeric.InvalidDimension(
      "stats::logistic_regression_fit: x must be non-empty and y.length() == x.rows()",
    )
  }
  if alpha < 0.0 || !@numeric.is_finite(alpha) || max_iter < 1 || tol <= 0.0 {
    raise @numeric.OutOfRange(
      "stats::logistic_regression_fit: invalid alpha, max_iter, or tol",
    )
  }
  let mut max_label = -1
  for i = 0; i < n; i = i + 1 {
    let c = y.unsafe_get(i)
    if c < 0 {
      raise @numeric.OutOfRange(
        "stats::logistic_regression_fit: class labels must be >= 0",
      )
    }
    if c > max_label {
      max_label = c
    }
  }
  let n_classes = max_label + 1
  if n_classes < 2 {
    raise @numeric.InvalidInput(
      "stats::logistic_regression_fit: at least 2 distinct classes (labels >= 0..1) required",
    )
  }
  let x_raw = x.raw_data()
  let inv_n = 1.0 / n.to_double()
  let reg_scale = alpha * inv_n
  if n_classes == 2 {
    let n_params = if fit_intercept { d + 1 } else { d }
    let x0 = Array::make(n_params, 0.0)
    let f = fn(params : Array[Double]) -> Double {
      let b = if fit_intercept { params.unsafe_get(d) } else { 0.0 }
      let mut loss = 0.0
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        let mut z = b
        for j = 0; j < d; j = j + 1 {
          z += x_raw.unsafe_get(off + j) * params.unsafe_get(j)
        }
        let yi = y.unsafe_get(i).to_double()
        loss += softplus(z) - yi * z
      }
      let mut reg = 0.0
      for j = 0; j < d; j = j + 1 {
        let wj = params.unsafe_get(j)
        reg += wj * wj
      }
      loss * inv_n + 0.5 * reg_scale * reg
    }
    let g = fn(params : Array[Double]) -> Array[Double] {
      let b = if fit_intercept { params.unsafe_get(d) } else { 0.0 }
      let grad = Array::make(n_params, 0.0)
      let mut db = 0.0
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        let mut z = b
        for j = 0; j < d; j = j + 1 {
          z += x_raw.unsafe_get(off + j) * params.unsafe_get(j)
        }
        let diff = sigmoid(z) - y.unsafe_get(i).to_double()
        db += diff
        for j = 0; j < d; j = j + 1 {
          grad.unsafe_set(j, grad.unsafe_get(j) + diff * x_raw.unsafe_get(off + j))
        }
      }
      for j = 0; j < d; j = j + 1 {
        grad.unsafe_set(
          j,
          grad.unsafe_get(j) * inv_n + reg_scale * params.unsafe_get(j),
        )
      }
      if fit_intercept {
        grad.unsafe_set(d, db * inv_n)
      }
      grad
    }
    let res = @optimize.l_bfgs_b(
      f,
      x0,
      @optimize.Bounds::unbounded(n_params),
      grad=g,
      gtol=tol,
      max_iter~,
    )
    let w_data = FixedArray::make(d, 0.0)
    for j = 0; j < d; j = j + 1 {
      w_data.unsafe_set(j, res.x.unsafe_get(j))
    }
    let b_val = if fit_intercept { res.x.unsafe_get(d) } else { 0.0 }
    {
      weights: @matrix.Matrix::from_fixed(1, d, w_data),
      intercepts: [b_val],
      n_classes: 2,
      n_features: d,
      fit_intercept,
      n_iter: res.n_iter,
      converged: res.converged,
    }
  } else {
    let stride = if fit_intercept { d + 1 } else { d }
    let n_params = n_classes * stride
    let x0 = Array::make(n_params, 0.0)
    let f = fn(params : Array[Double]) -> Double {
      let logits = FixedArray::make(n_classes, 0.0)
      let mut loss = 0.0
      for i = 0; i < n; i = i + 1 {
        let x_off = i * d
        let mut max_z = -1.0 / 0.0
        for c = 0; c < n_classes; c = c + 1 {
          let p_off = c * stride
          let mut z = if fit_intercept {
            params.unsafe_get(p_off + d)
          } else {
            0.0
          }
          for j = 0; j < d; j = j + 1 {
            z += x_raw.unsafe_get(x_off + j) * params.unsafe_get(p_off + j)
          }
          logits.unsafe_set(c, z)
          if z > max_z {
            max_z = z
          }
        }
        let mut sum_exp = 0.0
        for c = 0; c < n_classes; c = c + 1 {
          sum_exp += @math.exp(logits.unsafe_get(c) - max_z)
        }
        let lse = max_z + @math.ln(sum_exp)
        loss += lse - logits.unsafe_get(y.unsafe_get(i))
      }
      let mut reg = 0.0
      for c = 0; c < n_classes; c = c + 1 {
        let p_off = c * stride
        for j = 0; j < d; j = j + 1 {
          let w = params.unsafe_get(p_off + j)
          reg += w * w
        }
      }
      loss * inv_n + 0.5 * reg_scale * reg
    }
    let g = fn(params : Array[Double]) -> Array[Double] {
      let grad = Array::make(n_params, 0.0)
      let logits = FixedArray::make(n_classes, 0.0)
      let probs = FixedArray::make(n_classes, 0.0)
      for i = 0; i < n; i = i + 1 {
        let x_off = i * d
        let mut max_z = -1.0 / 0.0
        for c = 0; c < n_classes; c = c + 1 {
          let p_off = c * stride
          let mut z = if fit_intercept {
            params.unsafe_get(p_off + d)
          } else {
            0.0
          }
          for j = 0; j < d; j = j + 1 {
            z += x_raw.unsafe_get(x_off + j) * params.unsafe_get(p_off + j)
          }
          logits.unsafe_set(c, z)
          if z > max_z {
            max_z = z
          }
        }
        let mut sum_exp = 0.0
        for c = 0; c < n_classes; c = c + 1 {
          let e = @math.exp(logits.unsafe_get(c) - max_z)
          probs.unsafe_set(c, e)
          sum_exp += e
        }
        let inv_s = 1.0 / sum_exp
        let yi = y.unsafe_get(i)
        for c = 0; c < n_classes; c = c + 1 {
          let p_off = c * stride
          let diff = probs.unsafe_get(c) * inv_s - (if c == yi { 1.0 } else { 0.0 })
          for j = 0; j < d; j = j + 1 {
            grad.unsafe_set(
              p_off + j,
              grad.unsafe_get(p_off + j) + diff * x_raw.unsafe_get(x_off + j),
            )
          }
          if fit_intercept {
            grad.unsafe_set(p_off + d, grad.unsafe_get(p_off + d) + diff)
          }
        }
      }
      for c = 0; c < n_classes; c = c + 1 {
        let p_off = c * stride
        for j = 0; j < d; j = j + 1 {
          grad.unsafe_set(
            p_off + j,
            grad.unsafe_get(p_off + j) * inv_n + reg_scale * params.unsafe_get(p_off + j),
          )
        }
        if fit_intercept {
          grad.unsafe_set(p_off + d, grad.unsafe_get(p_off + d) * inv_n)
        }
      }
      grad
    }
    let res = @optimize.l_bfgs_b(
      f,
      x0,
      @optimize.Bounds::unbounded(n_params),
      grad=g,
      gtol=tol,
      max_iter~,
    )
    let w_data = FixedArray::make(n_classes * d, 0.0)
    let intercepts = Array::make(n_classes, 0.0)
    for c = 0; c < n_classes; c = c + 1 {
      let p_off = c * stride
      let w_off = c * d
      for j = 0; j < d; j = j + 1 {
        w_data.unsafe_set(w_off + j, res.x.unsafe_get(p_off + j))
      }
      if fit_intercept {
        intercepts.unsafe_set(c, res.x.unsafe_get(p_off + d))
      }
    }
    {
      weights: @matrix.Matrix::from_fixed(n_classes, d, w_data),
      intercepts,
      n_classes,
      n_features: d,
      fit_intercept,
      n_iter: res.n_iter,
      converged: res.converged,
    }
  }
}

///|
/// Predicts class probabilities as an `(n_samples, n_classes)` matrix (rows sum to 1).
pub fn LogisticModel::predict_proba(
  self : LogisticModel,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.n_features {
    raise @numeric.InvalidDimension(
      "LogisticModel::predict_proba: feature count mismatch or empty input",
    )
  }
  let x_raw = x.raw_data()
  let w_raw = self.weights.raw_data()
  let c_num = self.n_classes
  let out = FixedArray::make(n * c_num, 0.0)
  if c_num == 2 && self.weights.rows() == 1 {
    let b = self.intercepts.unsafe_get(0)
    for i = 0; i < n; i = i + 1 {
      let x_off = i * d
      let mut z = b
      for j = 0; j < d; j = j + 1 {
        z += x_raw.unsafe_get(x_off + j) * w_raw.unsafe_get(j)
      }
      let p1 = sigmoid(z)
      out.unsafe_set(i * 2, 1.0 - p1)
      out.unsafe_set(i * 2 + 1, p1)
    }
  } else {
    let logits = Array::make(c_num, 0.0)
    for i = 0; i < n; i = i + 1 {
      let x_off = i * d
      for c = 0; c < c_num; c = c + 1 {
        let w_off = c * d
        let mut z = self.intercepts.unsafe_get(c)
        for j = 0; j < d; j = j + 1 {
          z += x_raw.unsafe_get(x_off + j) * w_raw.unsafe_get(w_off + j)
        }
        logits.unsafe_set(c, z)
      }
      let probs = softmax(logits)
      let o_off = i * c_num
      for c = 0; c < c_num; c = c + 1 {
        out.unsafe_set(o_off + c, probs.unsafe_get(c))
      }
    }
  }
  @matrix.Matrix::from_fixed(n, c_num, out)
}

///|
/// Predicts integer class labels in `0 ..< n_classes` via argmax of `predict_proba`.
pub fn LogisticModel::predict(
  self : LogisticModel,
  x : @matrix.Matrix,
) -> Array[Int] raise @numeric.NumericError {
  let probs = self.predict_proba(x)
  let n = probs.rows()
  let c_num = self.n_classes
  let p_raw = probs.raw_data()
  let preds = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let off = i * c_num
    let mut best_c = 0
    let mut best_p = p_raw.unsafe_get(off)
    for c = 1; c < c_num; c = c + 1 {
      let p = p_raw.unsafe_get(off + c)
      if p > best_p {
        best_p = p
        best_c = c
      }
    }
    preds.unsafe_set(i, best_c)
  }
  preds
}

// ============================================================================
// 4. Preprocessing Scalers (StandardScaler, MinMaxScaler, RobustScaler)
// ============================================================================

///|
/// Z-score feature standardization (`(x - mean) / std`) with zero-variance guard.
#derive(Debug)
pub struct StandardScaler {
  mean : Array[Double]
  scale : Array[Double]
}

///|
pub fn StandardScaler::fit(
  x : @matrix.Matrix,
) -> StandardScaler raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d == 0 {
    raise @numeric.InvalidDimension("StandardScaler::fit: input must be non-empty")
  }
  let raw = x.raw_data()
  let m = Array::make(d, 0.0)
  let s = Array::make(d, 1.0)
  let inv_n = 1.0 / n.to_double()
  for j = 0; j < d; j = j + 1 {
    let mut sum = 0.0
    for i = 0; i < n; i = i + 1 {
      sum += raw.unsafe_get(i * d + j)
    }
    let mu = sum * inv_n
    m.unsafe_set(j, mu)
    let mut sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let diff = raw.unsafe_get(i * d + j) - mu
      sq += diff * diff
    }
    let sd = (sq * inv_n).sqrt()
    s.unsafe_set(j, if sd > 0.0 { sd } else { 1.0 })
  }
  { mean: m, scale: s }
}

///|
pub fn StandardScaler::transform(
  self : StandardScaler,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.mean.length() {
    raise @numeric.InvalidDimension("StandardScaler::transform: feature count mismatch")
  }
  let raw = x.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let off = i * d
    for j = 0; j < d; j = j + 1 {
      out.unsafe_set(
        off + j,
        (raw.unsafe_get(off + j) - self.mean.unsafe_get(j)) /
        self.scale.unsafe_get(j),
      )
    }
  }
  @matrix.Matrix::from_fixed(n, d, out)
}

///|
pub fn StandardScaler::inverse_transform(
  self : StandardScaler,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.mean.length() {
    raise @numeric.InvalidDimension(
      "StandardScaler::inverse_transform: feature count mismatch",
    )
  }
  let raw = x.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let off = i * d
    for j = 0; j < d; j = j + 1 {
      out.unsafe_set(
        off + j,
        raw.unsafe_get(off + j) * self.scale.unsafe_get(j) +
        self.mean.unsafe_get(j),
      )
    }
  }
  @matrix.Matrix::from_fixed(n, d, out)
}

///|
/// Min-max feature scaling mapping each column linearly into `[feature_min, feature_max]`.
#derive(Debug)
pub struct MinMaxScaler {
  data_min : Array[Double]
  data_max : Array[Double]
  feature_min : Double
  feature_max : Double
}

///|
pub fn MinMaxScaler::fit(
  x : @matrix.Matrix,
  feature_min? : Double = 0.0,
  feature_max? : Double = 1.0,
) -> MinMaxScaler raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d == 0 {
    raise @numeric.InvalidDimension("MinMaxScaler::fit: input must be non-empty")
  }
  if feature_min >= feature_max {
    raise @numeric.OutOfRange(
      "MinMaxScaler::fit: feature_min must be < feature_max",
    )
  }
  let raw = x.raw_data()
  let dmin = Array::make(d, 0.0)
  let dmax = Array::make(d, 0.0)
  for j = 0; j < d; j = j + 1 {
    let mut lo = raw.unsafe_get(j)
    let mut hi = lo
    for i = 1; i < n; i = i + 1 {
      let v = raw.unsafe_get(i * d + j)
      if v < lo { lo = v }
      if v > hi { hi = v }
    }
    dmin.unsafe_set(j, lo)
    dmax.unsafe_set(j, hi)
  }
  { data_min: dmin, data_max: dmax, feature_min, feature_max }
}

///|
pub fn MinMaxScaler::transform(
  self : MinMaxScaler,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.data_min.length() {
    raise @numeric.InvalidDimension("MinMaxScaler::transform: feature count mismatch")
  }
  let raw = x.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  let fspan = self.feature_max - self.feature_min
  for j = 0; j < d; j = j + 1 {
    let lo = self.data_min.unsafe_get(j)
    let span = self.data_max.unsafe_get(j) - lo
    let scale = if span > 0.0 { fspan / span } else { 0.0 }
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(
        i * d + j,
        (raw.unsafe_get(i * d + j) - lo) * scale + self.feature_min,
      )
    }
  }
  @matrix.Matrix::from_fixed(n, d, out)
}

///|
pub fn MinMaxScaler::inverse_transform(
  self : MinMaxScaler,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.data_min.length() {
    raise @numeric.InvalidDimension(
      "MinMaxScaler::inverse_transform: feature count mismatch",
    )
  }
  let raw = x.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  let inv_fspan = 1.0 / (self.feature_max - self.feature_min)
  for j = 0; j < d; j = j + 1 {
    let lo = self.data_min.unsafe_get(j)
    let span = self.data_max.unsafe_get(j) - lo
    for i = 0; i < n; i = i + 1 {
      let u = (raw.unsafe_get(i * d + j) - self.feature_min) * inv_fspan
      out.unsafe_set(i * d + j, lo + u * span)
    }
  }
  @matrix.Matrix::from_fixed(n, d, out)
}

///|
/// Outlier-resistant feature scaling using column median and interquartile range (`Q75 - Q25`).
#derive(Debug)
pub struct RobustScaler {
  center : Array[Double]
  scale : Array[Double]
}

///|
pub fn RobustScaler::fit(
  x : @matrix.Matrix,
) -> RobustScaler raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d == 0 {
    raise @numeric.InvalidDimension("RobustScaler::fit: input must be non-empty")
  }
  let center = Array::make(d, 0.0)
  let scale = Array::make(d, 1.0)
  for j = 0; j < d; j = j + 1 {
    let col = x.get_col(j)
    let med = quantile(col, 0.5)
    let iqr = quantile(col, 0.75) - quantile(col, 0.25)
    center.unsafe_set(j, med)
    scale.unsafe_set(j, if iqr > 0.0 { iqr } else { 1.0 })
  }
  { center, scale }
}

///|
pub fn RobustScaler::transform(
  self : RobustScaler,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.center.length() {
    raise @numeric.InvalidDimension("RobustScaler::transform: feature count mismatch")
  }
  let raw = x.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let off = i * d
    for j = 0; j < d; j = j + 1 {
      out.unsafe_set(
        off + j,
        (raw.unsafe_get(off + j) - self.center.unsafe_get(j)) /
        self.scale.unsafe_get(j),
      )
    }
  }
  @matrix.Matrix::from_fixed(n, d, out)
}

///|
pub fn RobustScaler::inverse_transform(
  self : RobustScaler,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let d = x.cols()
  if n == 0 || d != self.center.length() {
    raise @numeric.InvalidDimension(
      "RobustScaler::inverse_transform: feature count mismatch",
    )
  }
  let raw = x.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let off = i * d
    for j = 0; j < d; j = j + 1 {
      out.unsafe_set(
        off + j,
        raw.unsafe_get(off + j) * self.scale.unsafe_get(j) +
        self.center.unsafe_get(j),
      )
    }
  }
  @matrix.Matrix::from_fixed(n, d, out)
}

// ============================================================================
// 5. Cross-Validation Splits & Evaluation Metrics
// ============================================================================

///|
/// K-Fold cross-validation index splits returning `k` pairs `(train_indices, test_indices)`.
pub fn kfold_split(
  n : Int,
  k : Int,
  shuffle? : Bool = false,
  seed? : UInt64 = 42UL,
) -> Array[(Array[Int], Array[Int])] raise @numeric.NumericError {
  if k < 2 || n < k {
    raise @numeric.OutOfRange(
      "stats::kfold_split: requires k >= 2 and n >= k",
    )
  }
  let indices = Array::makei(n, fn(i) { i })
  if shuffle {
    let rng = @random.Rng::new(seed)
    rng.shuffle(indices)
  }
  let base = n / k
  let rem = n % k
  let folds : Array[(Array[Int], Array[Int])] = []
  let mut start = 0
  for f = 0; f < k; f = f + 1 {
    let sz = base + (if f < rem { 1 } else { 0 })
    let end = start + sz
    let test_idx : Array[Int] = []
    let train_idx : Array[Int] = []
    for i = 0; i < n; i = i + 1 {
      if i >= start && i < end {
        test_idx.push(indices.unsafe_get(i))
      } else {
        train_idx.push(indices.unsafe_get(i))
      }
    }
    folds.push((train_idx, test_idx))
    start = end
  }
  folds
}

///|
/// Stratified K-Fold cross-validation preserving class proportions in every fold.
pub fn stratified_kfold_split(
  labels : Array[Int],
  k : Int,
  seed? : UInt64 = 42UL,
) -> Array[(Array[Int], Array[Int])] raise @numeric.NumericError {
  let n = labels.length()
  if k < 2 || n < k {
    raise @numeric.OutOfRange(
      "stats::stratified_kfold_split: requires k >= 2 and labels.length() >= k",
    )
  }
  // Collect unique sorted class labels and group sample indices by class
  let groups : Map[Int, Array[Int]] = Map([])
  let unique_classes : Array[Int] = []
  for i = 0; i < n; i = i + 1 {
    let lbl = labels.unsafe_get(i)
    match groups.get(lbl) {
      Some(arr) => arr.push(i)
      None => {
        groups[lbl] = [i]
        unique_classes.push(lbl)
      }
    }
  }
  unique_classes.sort()
  let rng = @random.Rng::new(seed)
  let fold_buckets : Array[Array[Int]] = Array::makei(k, fn(_) { [] })
  let mut fold_cursor = 0
  for cls in unique_classes {
    match groups.get(cls) {
      Some(arr) => {
        rng.shuffle(arr)
        for idx in arr {
          fold_buckets.unsafe_get(fold_cursor).push(idx)
          fold_cursor = (fold_cursor + 1) % k
        }
      }
      None => ()
    }
  }
  let folds : Array[(Array[Int], Array[Int])] = []
  for f = 0; f < k; f = f + 1 {
    let test_idx = fold_buckets.unsafe_get(f).copy()
    let train_idx : Array[Int] = []
    for other = 0; other < k; other = other + 1 {
      if other != f {
        for idx in fold_buckets.unsafe_get(other) {
          train_idx.push(idx)
        }
      }
    }
    folds.push((train_idx, test_idx))
  }
  folds
}

///|
/// Coefficient of determination `R^2 = 1 - SS_res / SS_tot`.
pub fn r2_score(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n {
    raise @numeric.InvalidDimension(
      "stats::r2_score: y_true and y_pred must have equal non-zero length",
    )
  }
  let ym = mean(y_true)
  let mut ss_res = 0.0
  let mut ss_tot = 0.0
  for i = 0; i < n; i = i + 1 {
    let r = y_true.unsafe_get(i) - y_pred.unsafe_get(i)
    let t = y_true.unsafe_get(i) - ym
    ss_res += r * r
    ss_tot += t * t
  }
  if ss_tot == 0.0 {
    if ss_res == 0.0 { 1.0 } else { 0.0 }
  } else {
    1.0 - ss_res / ss_tot
  }
}

///|
/// Mean Absolute Error `(1/n) sum_i |y_true[i] - y_pred[i]|`.
pub fn mae_score(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n {
    raise @numeric.InvalidDimension(
      "stats::mae_score: y_true and y_pred must have equal non-zero length",
    )
  }
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += (y_true.unsafe_get(i) - y_pred.unsafe_get(i)).abs()
  }
  sum / n.to_double()
}

///|
/// Root Mean Squared Error `sqrt((1/n) sum_i (y_true[i] - y_pred[i])^2)`.
pub fn rmse_score(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n {
    raise @numeric.InvalidDimension(
      "stats::rmse_score: y_true and y_pred must have equal non-zero length",
    )
  }
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = y_true.unsafe_get(i) - y_pred.unsafe_get(i)
    sum += d * d
  }
  (sum / n.to_double()).sqrt()
}

///|
/// Classification accuracy: fraction of exact label matches.
pub fn accuracy_score(
  y_true : Array[Int],
  y_pred : Array[Int],
) -> Double raise @numeric.NumericError {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n {
    raise @numeric.InvalidDimension(
      "stats::accuracy_score: y_true and y_pred must have equal non-zero length",
    )
  }
  let mut hits = 0
  for i = 0; i < n; i = i + 1 {
    if y_true.unsafe_get(i) == y_pred.unsafe_get(i) {
      hits += 1
    }
  }
  hits.to_double() / n.to_double()
}

///|
/// Binary F1 score `2 * TP / (2 * TP + FP + FN)` for `positive_label`.
pub fn f1_score(
  y_true : Array[Int],
  y_pred : Array[Int],
  positive_label? : Int = 1,
) -> Double raise @numeric.NumericError {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n {
    raise @numeric.InvalidDimension(
      "stats::f1_score: y_true and y_pred must have equal non-zero length",
    )
  }
  let mut tp = 0
  let mut fp = 0
  let mut fn_cnt = 0
  for i = 0; i < n; i = i + 1 {
    let t_pos = y_true.unsafe_get(i) == positive_label
    let p_pos = y_pred.unsafe_get(i) == positive_label
    if t_pos && p_pos {
      tp += 1
    } else if !t_pos && p_pos {
      fp += 1
    } else if t_pos && !p_pos {
      fn_cnt += 1
    }
  }
  let denom = 2 * tp + fp + fn_cnt
  if denom == 0 {
    0.0
  } else {
    (2 * tp).to_double() / denom.to_double()
  }
}

///|
/// Multi-class confusion matrix `cm[true_class][pred_class]` of shape `n_classes x n_classes`.
pub fn confusion_matrix(
  y_true : Array[Int],
  y_pred : Array[Int],
  n_classes : Int,
) -> Array[Array[Int]] raise @numeric.NumericError {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n {
    raise @numeric.InvalidDimension(
      "stats::confusion_matrix: y_true and y_pred must have equal non-zero length",
    )
  }
  if n_classes < 1 {
    raise @numeric.OutOfRange("stats::confusion_matrix: n_classes must be >= 1")
  }
  let cm = Array::makei(n_classes, fn(_) { Array::make(n_classes, 0) })
  for i = 0; i < n; i = i + 1 {
    let t = y_true.unsafe_get(i)
    let p = y_pred.unsafe_get(i)
    if t < 0 || t >= n_classes || p < 0 || p >= n_classes {
      raise @numeric.BoundsError(
        "stats::confusion_matrix: label out of range [0, n_classes)",
      )
    }
    let row = cm.unsafe_get(t)
    row.unsafe_set(p, row.unsafe_get(p) + 1)
  }
  cm
}

///|
/// Area Under the Receiver Operating Characteristic Curve (ROC-AUC) for binary labels (`0` / `1`),
/// computed exactly via average-rank Mann-Whitney U statistic with proper tie handling.
pub fn roc_auc_score(
  y_true : Array[Int],
  y_scores : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = y_true.length()
  if n < 2 || y_scores.length() != n {
    raise @numeric.InvalidDimension(
      "stats::roc_auc_score: y_true and y_scores must have equal length >= 2",
    )
  }
  let mut n_pos = 0
  let mut n_neg = 0
  for i = 0; i < n; i = i + 1 {
    let y = y_true.unsafe_get(i)
    if y == 1 {
      n_pos += 1
    } else if y == 0 {
      n_neg += 1
    } else {
      raise @numeric.InvalidInput(
        "stats::roc_auc_score: binary labels 0 and 1 required",
      )
    }
  }
  if n_pos == 0 || n_neg == 0 {
    raise @numeric.InvalidInput(
      "stats::roc_auc_score: both positive (1) and negative (0) samples required",
    )
  }
  let ranks = average_ranks(y_scores)
  let mut sum_pos_ranks = 0.0
  for i = 0; i < n; i = i + 1 {
    if y_true.unsafe_get(i) == 1 {
      sum_pos_ranks += ranks.unsafe_get(i)
    }
  }
  let np = n_pos.to_double()
  let nn = n_neg.to_double()
  (sum_pos_ranks - 0.5 * np * (np + 1.0)) / (np * nn)
}

// ============================================================================
// 6. Multivariate Distributions (Log-PDF)
// ============================================================================

///|
/// Forward substitution solving lower-triangular `L * z = b`.
fn forward_solve_lower(
  l : @matrix.Matrix,
  b : FixedArray[Double],
) -> FixedArray[Double] {
  let d = l.rows()
  let l_raw = l.raw_data()
  let z = FixedArray::make(d, 0.0)
  for i = 0; i < d; i = i + 1 {
    let off = i * d
    let mut s = b.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      s -= l_raw.unsafe_get(off + j) * z.unsafe_get(j)
    }
    z.unsafe_set(i, s / l_raw.unsafe_get(off + i))
  }
  z
}

///|
/// Log probability density function of the multivariate Gaussian `N(mean, cov)` via Cholesky.
pub fn mvnormal_logpdf(
  x : Array[Double],
  mean : Array[Double],
  cov : @matrix.Matrix,
) -> Double raise @numeric.NumericError {
  let d = x.length()
  if d == 0 || mean.length() != d || cov.rows() != d || cov.cols() != d {
    raise @numeric.InvalidDimension(
      "stats::mvnormal_logpdf: x, mean, and square cov dimensions must match (> 0)",
    )
  }
  let chol = @linalg.cholesky(cov)
  let l = chol.l
  let diff = FixedArray::make(d, 0.0)
  for i = 0; i < d; i = i + 1 {
    diff.unsafe_set(i, x.unsafe_get(i) - mean.unsafe_get(i))
  }
  let z = forward_solve_lower(l, diff)
  let l_raw = l.raw_data()
  let mut log_det = 0.0
  let mut quad = 0.0
  for i = 0; i < d; i = i + 1 {
    log_det += 2.0 * @math.ln(l_raw.unsafe_get(i * d + i))
    let zi = z.unsafe_get(i)
    quad += zi * zi
  }
  -0.5 * (d.to_double() * @math.ln(2.0 * @numeric.PI) + log_det + quad)
}

///|
/// Log probability density function of the Dirichlet distribution `Dir(alpha)` on the probability simplex.
pub fn dirichlet_logpdf(
  x : Array[Double],
  alpha : Array[Double],
) -> Double raise @numeric.NumericError {
  let k = x.length()
  if k < 2 || alpha.length() != k {
    raise @numeric.InvalidDimension(
      "stats::dirichlet_logpdf: x and alpha must have equal length >= 2",
    )
  }
  let mut x_sum = 0.0
  let mut a_sum = 0.0
  let mut sum_lgamma = 0.0
  for i = 0; i < k; i = i + 1 {
    let xi = x.unsafe_get(i)
    let ai = alpha.unsafe_get(i)
    if ai <= 0.0 || !@numeric.is_finite(ai) {
      raise @numeric.OutOfRange("stats::dirichlet_logpdf: all alpha[i] must be > 0")
    }
    if xi < 0.0 || xi > 1.0 || !@numeric.is_finite(xi) {
      raise @numeric.OutOfRange("stats::dirichlet_logpdf: all x[i] must be in [0, 1]")
    }
    x_sum += xi
    a_sum += ai
    sum_lgamma += @special.lgamma(ai)
  }
  if (x_sum - 1.0).abs() > 1.0e-5 {
    raise @numeric.InvalidInput(
      "stats::dirichlet_logpdf: x must lie on the unit simplex (sum == 1)",
    )
  }
  let log_b = sum_lgamma - @special.lgamma(a_sum)
  let mut term = 0.0
  for i = 0; i < k; i = i + 1 {
    let xi = x.unsafe_get(i)
    let am1 = alpha.unsafe_get(i) - 1.0
    if xi == 0.0 {
      if am1 > 0.0 {
        return -1.0 / 0.0
      } else if am1 < 0.0 {
        return 1.0 / 0.0
      }
    } else if am1 != 0.0 {
      term += am1 * @math.ln(xi)
    }
  }
  term - log_b
}

///|
/// Log probability density function of the Wishart distribution `W_p(df, scale)` evaluated at SPD matrix `x`.
pub fn wishart_logpdf(
  x : @matrix.Matrix,
  df : Double,
  scale : @matrix.Matrix,
) -> Double raise @numeric.NumericError {
  let p = x.rows()
  if p == 0 || x.cols() != p || scale.rows() != p || scale.cols() != p {
    raise @numeric.InvalidDimension(
      "stats::wishart_logpdf: x and scale must be non-empty square matrices of equal size",
    )
  }
  if df <= (p - 1).to_double() || !@numeric.is_finite(df) {
    raise @numeric.OutOfRange("stats::wishart_logpdf: requires df > p - 1")
  }
  let lx = @linalg.cholesky(x).l
  let ls = @linalg.cholesky(scale).l
  let lx_raw = lx.raw_data()
  let ls_raw = ls.raw_data()
  let mut log_det_x = 0.0
  let mut log_det_s = 0.0
  for i = 0; i < p; i = i + 1 {
    log_det_x += 2.0 * @math.ln(lx_raw.unsafe_get(i * p + i))
    log_det_s += 2.0 * @math.ln(ls_raw.unsafe_get(i * p + i))
  }
  // tr(scale^{-1} * x) = ||L_s^{-1} * L_x||_F^2 via forward substitution column by column
  let mut trace_s_inv_x = 0.0
  let col_b = FixedArray::make(p, 0.0)
  for col = 0; col < p; col = col + 1 {
    for row = 0; row < p; row = row + 1 {
      col_b.unsafe_set(row, if row >= col { lx_raw.unsafe_get(row * p + col) } else { 0.0 })
    }
    let y = forward_solve_lower(ls, col_b)
    for row = 0; row < p; row = row + 1 {
      let yv = y.unsafe_get(row)
      trace_s_inv_x += yv * yv
    }
  }
  // Multivariate log-gamma: ln Gamma_p(df / 2)
  let pf = p.to_double()
  let mut log_gamma_p = 0.25 * pf * (pf - 1.0) * @math.ln(@numeric.PI)
  for j = 1; j <= p; j = j + 1 {
    log_gamma_p += @special.lgamma(0.5 * (df + 1.0 - j.to_double()))
  }
  0.5 * (df - pf - 1.0) * log_det_x - 0.5 * trace_s_inv_x -
  0.5 * df * pf * @numeric.LN_2 - 0.5 * df * log_det_s - log_gamma_p
}

///|
/// Log probability density function of the multivariate Student-t distribution `t_df(mean, scale)`.
pub fn mvstudent_t_logpdf(
  x : Array[Double],
  mean : Array[Double],
  scale : @matrix.Matrix,
  df : Double,
) -> Double raise @numeric.NumericError {
  let d = x.length()
  if d == 0 || mean.length() != d || scale.rows() != d || scale.cols() != d {
    raise @numeric.InvalidDimension(
      "stats::mvstudent_t_logpdf: x, mean, and square scale dimensions must match (> 0)",
    )
  }
  if df <= 0.0 || !@numeric.is_finite(df) {
    raise @numeric.OutOfRange("stats::mvstudent_t_logpdf: df must be > 0")
  }
  let l = @linalg.cholesky(scale).l
  let diff = FixedArray::make(d, 0.0)
  for i = 0; i < d; i = i + 1 {
    diff.unsafe_set(i, x.unsafe_get(i) - mean.unsafe_get(i))
  }
  let z = forward_solve_lower(l, diff)
  let l_raw = l.raw_data()
  let mut log_det = 0.0
  let mut quad = 0.0
  for i = 0; i < d; i = i + 1 {
    log_det += 2.0 * @math.ln(l_raw.unsafe_get(i * d + i))
    let zi = z.unsafe_get(i)
    quad += zi * zi
  }
  let df_d = d.to_double()
  @special.lgamma(0.5 * (df + df_d)) - @special.lgamma(0.5 * df) -
  0.5 * df_d * @math.ln(df * @numeric.PI) - 0.5 * log_det -
  0.5 * (df + df_d) * @math.ln(1.0 + quad / df)
}

// ============================================================================
// 7. Streaming / Online Statistics (Welford + Chan Merge, EMA Tracker)
// ============================================================================

///|
/// Single-pass streaming statistics tracker using Welford's numerically stable algorithm
/// with Chan's parallel merge formula.
#derive(Debug)
pub struct OnlineStats {
  mut n : Int
  mut mean_val : Double
  mut m2 : Double
  mut min_val : Double
  mut max_val : Double
}

///|
pub fn OnlineStats::new() -> OnlineStats {
  {
    n: 0,
    mean_val: 0.0,
    m2: 0.0,
    min_val: 1.0 / 0.0,
    max_val: -1.0 / 0.0,
  }
}

///|
pub fn OnlineStats::update(self : OnlineStats, x : Double) -> Unit {
  self.n += 1
  if self.n == 1 {
    self.mean_val = x
    self.m2 = 0.0
    self.min_val = x
    self.max_val = x
  } else {
    let delta = x - self.mean_val
    self.mean_val += delta / self.n.to_double()
    let delta2 = x - self.mean_val
    self.m2 += delta * delta2
    if x < self.min_val {
      self.min_val = x
    }
    if x > self.max_val {
      self.max_val = x
    }
  }
}

///|
pub fn OnlineStats::count(self : OnlineStats) -> Int {
  self.n
}

///|
pub fn OnlineStats::mean(
  self : OnlineStats,
) -> Double raise @numeric.NumericError {
  if self.n == 0 {
    raise @numeric.InvalidInput("OnlineStats::mean: no observations recorded")
  }
  self.mean_val
}

///|
pub fn OnlineStats::variance(
  self : OnlineStats,
  ddof? : Int = 1,
) -> Double raise @numeric.NumericError {
  if self.n <= ddof || ddof < 0 {
    raise @numeric.InvalidInput(
      "OnlineStats::variance: observation count must exceed ddof >= 0",
    )
  }
  self.m2 / (self.n - ddof).to_double()
}

///|
pub fn OnlineStats::std(
  self : OnlineStats,
  ddof? : Int = 1,
) -> Double raise @numeric.NumericError {
  self.variance(ddof~).sqrt()
}

///|
pub fn OnlineStats::min(
  self : OnlineStats,
) -> Double raise @numeric.NumericError {
  if self.n == 0 {
    raise @numeric.InvalidInput("OnlineStats::min: no observations recorded")
  }
  self.min_val
}

///|
pub fn OnlineStats::max(
  self : OnlineStats,
) -> Double raise @numeric.NumericError {
  if self.n == 0 {
    raise @numeric.InvalidInput("OnlineStats::max: no observations recorded")
  }
  self.max_val
}

///|
/// Merges two `OnlineStats` accumulators via Chan's parallel variance formula.
pub fn OnlineStats::merge(self : OnlineStats, other : OnlineStats) -> OnlineStats {
  if self.n == 0 {
    return {
      n: other.n,
      mean_val: other.mean_val,
      m2: other.m2,
      min_val: other.min_val,
      max_val: other.max_val,
    }
  }
  if other.n == 0 {
    return {
      n: self.n,
      mean_val: self.mean_val,
      m2: self.m2,
      min_val: self.min_val,
      max_val: self.max_val,
    }
  }
  let na = self.n.to_double()
  let nb = other.n.to_double()
  let nab = na + nb
  let delta = other.mean_val - self.mean_val
  let mean_ab = self.mean_val + delta * (nb / nab)
  let m2_ab = self.m2 + other.m2 + delta * delta * (na * nb / nab)
  {
    n: self.n + other.n,
    mean_val: mean_ab,
    m2: m2_ab,
    min_val: @cmp.minimum(self.min_val, other.min_val),
    max_val: @cmp.maximum(self.max_val, other.max_val),
  }
}

///|
/// Exponential Moving Average (EMA) mean and incremental variance tracker.
#derive(Debug)
pub struct EmaTracker {
  alpha : Double
  mut initialized : Bool
  mut mean_val : Double
  mut var_val : Double
}

///|
pub fn EmaTracker::new(alpha : Double) -> EmaTracker raise @numeric.NumericError {
  if alpha <= 0.0 || alpha > 1.0 || !@numeric.is_finite(alpha) {
    raise @numeric.OutOfRange("EmaTracker::new: alpha must be in (0, 1]")
  }
  { alpha, initialized: false, mean_val: 0.0, var_val: 0.0 }
}

///|
pub fn EmaTracker::update(self : EmaTracker, x : Double) -> Unit {
  if !self.initialized {
    self.mean_val = x
    self.var_val = 0.0
    self.initialized = true
  } else {
    let diff = x - self.mean_val
    let incr = self.alpha * diff
    self.mean_val += incr
    self.var_val = (1.0 - self.alpha) * (self.var_val + diff * incr)
  }
}

///|
pub fn EmaTracker::mean(
  self : EmaTracker,
) -> Double raise @numeric.NumericError {
  if !self.initialized {
    raise @numeric.InvalidInput("EmaTracker::mean: no observations recorded")
  }
  self.mean_val
}

///|
pub fn EmaTracker::variance(
  self : EmaTracker,
) -> Double raise @numeric.NumericError {
  if !self.initialized {
    raise @numeric.InvalidInput("EmaTracker::variance: no observations recorded")
  }
  self.var_val
}

///|
pub fn EmaTracker::std(
  self : EmaTracker,
) -> Double raise @numeric.NumericError {
  self.variance().sqrt()
}
