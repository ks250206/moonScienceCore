///|
/// Multivariate probability distribution samplers:
/// - Multivariate Normal (`Rng::mvnormal`, `Rng::mvnormal_from_chol`)
/// - Dirichlet (`Rng::dirichlet`)
/// - Wishart via Bartlett decomposition (`Rng::wishart`)

///|
/// Samples a `d`-dimensional vector from `N(mean, L L^T)` given the lower-triangular
/// Cholesky factor `chol_l` (`d x d`) of the covariance matrix.
/// Ideal for fast repeated sampling without recomputing Cholesky.
pub fn Rng::mvnormal_from_chol(
  self : Rng,
  mean : Array[Double],
  chol_l : @matrix.Matrix,
) -> Array[Double] raise @numeric.NumericError {
  let d = mean.length()
  if d == 0 || chol_l.rows() != d || chol_l.cols() != d {
    raise @numeric.InvalidDimension(
      "Rng::mvnormal_from_chol: mean length must match square chol_l dimensions (> 0)",
    )
  }
  let z = FixedArray::make(d, 0.0)
  for i = 0; i < d; i = i + 1 {
    z.unsafe_set(i, self.normal())
  }
  let l_raw = chol_l.raw_data()
  let out = Array::make(d, 0.0)
  for i = 0; i < d; i = i + 1 {
    let row_off = i * d
    let mut s = mean.unsafe_get(i)
    for j = 0; j <= i; j = j + 1 {
      s += l_raw.unsafe_get(row_off + j) * z.unsafe_get(j)
    }
    out.unsafe_set(i, s)
  }
  out
}

///|
/// Samples a `d`-dimensional vector from the multivariate Gaussian `N(mean, cov)`
/// using the Cholesky factorization of the symmetric positive-definite matrix `cov`.
pub fn Rng::mvnormal(
  self : Rng,
  mean : Array[Double],
  cov : @matrix.Matrix,
) -> Array[Double] raise @numeric.NumericError {
  let d = mean.length()
  if d == 0 || cov.rows() != d || cov.cols() != d {
    raise @numeric.InvalidDimension(
      "Rng::mvnormal: mean length must match square covariance dimensions (> 0)",
    )
  }
  let chol = @linalg.cholesky(cov)
  self.mvnormal_from_chol(mean, chol.l)
}

///|
/// Samples from the `K`-dimensional Dirichlet distribution `Dir(alpha)` (`alpha[i] > 0`)
/// via normalized independent `Gamma(alpha[i], 1)` variates.
pub fn Rng::dirichlet(
  self : Rng,
  alpha : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let k = alpha.length()
  if k == 0 {
    raise @numeric.InvalidDimension("Rng::dirichlet: alpha must be non-empty")
  }
  for i = 0; i < k; i = i + 1 {
    if alpha.unsafe_get(i) <= 0.0 || !@numeric.is_finite(alpha.unsafe_get(i)) {
      raise @numeric.OutOfRange(
        "Rng::dirichlet: all concentration parameters alpha must be > 0",
      )
    }
  }
  let out = Array::make(k, 0.0)
  let mut sum = 0.0
  for i = 0; i < k; i = i + 1 {
    let g = self.gamma(alpha.unsafe_get(i), scale=1.0)
    out.unsafe_set(i, g)
    sum += g
  }
  if sum <= 0.0 {
    // Exact log-space sampling for tiny alpha using G(alpha) = G(alpha + 1) * U^(1/alpha),
    // i.e. ln(G_i) = ln(Gamma(alpha_i + 1)) + ln(U_i) / alpha_i, then log-sum-exp normalized.
    let log_y = FixedArray::make(k, 0.0)
    let mut max_l = -1.0 / 0.0
    for i = 0; i < k; i = i + 1 {
      let ai = alpha.unsafe_get(i)
      let mut g_plus1 = self.gamma(ai + 1.0, scale=1.0)
      while g_plus1 <= 0.0 {
        g_plus1 = self.gamma(ai + 1.0, scale=1.0)
      }
      let mut u = self.uniform()
      while u <= 0.0 {
        u = self.uniform()
      }
      let l = @math.ln(g_plus1) + @math.ln(u) / ai
      log_y.unsafe_set(i, l)
      if l > max_l {
        max_l = l
      }
    }
    let mut s2 = 0.0
    for i = 0; i < k; i = i + 1 {
      let v = @math.exp(log_y.unsafe_get(i) - max_l)
      out.unsafe_set(i, v)
      s2 += v
    }
    let inv = 1.0 / s2
    for i = 0; i < k; i = i + 1 {
      out.unsafe_set(i, out.unsafe_get(i) * inv)
    }
    return out
  }
  let inv = 1.0 / sum
  for i = 0; i < k; i = i + 1 {
    out.unsafe_set(i, out.unsafe_get(i) * inv)
  }
  out
}

///|
/// Samples a `p x p` symmetric positive-definite matrix from the Wishart distribution `W_p(df, scale)`
/// with degrees of freedom `df > p - 1` and SPD scale matrix `scale` via the Bartlett decomposition:
/// `W = L A A^T L^T`, where `scale = L L^T`, `A[i, i] ~ sqrt(chi2(df - i))`, and `A[i, j] ~ N(0, 1)` for `i > j`.
pub fn Rng::wishart(
  self : Rng,
  df : Double,
  scale : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let p = scale.rows()
  if p == 0 || scale.cols() != p {
    raise @numeric.InvalidDimension("Rng::wishart: scale must be non-empty square matrix")
  }
  if df <= (p - 1).to_double() || !@numeric.is_finite(df) {
    raise @numeric.OutOfRange("Rng::wishart: degrees of freedom must satisfy df > p - 1")
  }
  let chol = @linalg.cholesky(scale)
  let l_raw = chol.l.raw_data()
  let a_data = FixedArray::make(p * p, 0.0)
  for i = 0; i < p; i = i + 1 {
    let row_off = i * p
    let chi2 = self.gamma(0.5 * (df - i.to_double()), scale=2.0)
    a_data.unsafe_set(row_off + i, chi2.sqrt())
    for j = 0; j < i; j = j + 1 {
      a_data.unsafe_set(row_off + j, self.normal())
    }
  }
  // Both L and A are lower-triangular => LA = L * A is lower-triangular (1/6 p^3 FLOPs)
  let la = FixedArray::make(p * p, 0.0)
  for i = 0; i < p; i = i + 1 {
    let ri = i * p
    for j = 0; j <= i; j = j + 1 {
      let mut s = 0.0
      for k = j; k <= i; k = k + 1 {
        s += l_raw.unsafe_get(ri + k) * a_data.unsafe_get(k * p + j)
      }
      la.unsafe_set(ri + j, s)
    }
  }
  // W = LA * LA^T computed directly into Matrix::zeros symmetrically (1/6 p^3 FLOPs, zero copies)
  let w_mat = @matrix.Matrix::zeros(p, p)
  let w_raw = w_mat.raw_data()
  for i = 0; i < p; i = i + 1 {
    let ri = i * p
    for j = 0; j <= i; j = j + 1 {
      let rj = j * p
      let mut s = 0.0
      for k = 0; k <= j; k = k + 1 {
        s += la.unsafe_get(ri + k) * la.unsafe_get(rj + k)
      }
      w_raw.unsafe_set(ri + j, s)
      if i != j {
        w_raw.unsafe_set(rj + i, s)
      }
    }
  }
  w_mat
}
