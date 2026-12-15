///|
/// Pairwise / cross distance matrices (`pdist`, `cdist`) and positive-definite kernel matrices
/// (`kernel_matrix`) accelerated via `Matrix::mat_mul` BLAS-style kernels.

///|
/// Distance metrics for `pdist` and `cdist`.
/// `Mahalanobis(vi)` takes the `d x d` inverse covariance (precision) matrix `VI` such that
/// `d(u, v) = sqrt((u - v)^T VI (u - v))`.
#derive(Eq, Debug)
pub(all) enum DistanceMetric {
  Euclidean
  SqEuclidean
  Manhattan
  Chebyshev
  Cosine
  Mahalanobis(@matrix.Matrix)
}

///|
/// Positive-definite kernel functions for kernel machines, Gaussian Processes, and Kernel Ridge Regression.
/// - `Rbf(length_scale)`: `exp(-||x - y||_2^2 / (2 * l^2))`
/// - `Matern32(length_scale)`: `(1 + sqrt(3)*r/l) * exp(-sqrt(3)*r/l)`
/// - `Matern52(length_scale)`: `(1 + sqrt(5)*r/l + 5*r^2/(3*l^2)) * exp(-sqrt(5)*r/l)`
/// - `Linear`: `x . y`
/// - `Polynomial(degree, coef0)`: `(x . y + coef0)^degree`
/// - `Laplacian(length_scale)`: `exp(-||x - y||_1 / l)`
#derive(Eq, Debug)
pub(all) enum KernelKind {
  Rbf(Double)
  Matern32(Double)
  Matern52(Double)
  Linear
  Polynomial(Int32, Double)
  Laplacian(Double)
}

///|
fn normalize_rows_raw(
  m : @matrix.Matrix,
) -> (FixedArray[Double], FixedArray[Bool]) {
  let n = m.rows()
  let d = m.cols()
  let raw = m.raw_data()
  let out = FixedArray::make(n * d, 0.0)
  let is_zero = FixedArray::make(n, false)
  for i = 0; i < n; i = i + 1 {
    let off = i * d
    let mut s = 0.0
    for k = 0; k < d; k = k + 1 {
      let v = raw.unsafe_get(off + k)
      s += v * v
    }
    if s <= 0.0 {
      is_zero.unsafe_set(i, true)
    } else {
      let inv_norm = 1.0 / s.sqrt()
      for k = 0; k < d; k = k + 1 {
        out.unsafe_set(off + k, raw.unsafe_get(off + k) * inv_norm)
      }
    }
  }
  (out, is_zero)
}

///|
fn symmetrize_metric_raw(
  vi : @matrix.Matrix,
  d : Int32,
) -> FixedArray[Double] raise @numeric.NumericError {
  if vi.rows() != d || vi.cols() != d {
    raise @numeric.InvalidDimension(
      "spatial::distances: Mahalanobis precision matrix must be d x d",
    )
  }
  let raw = vi.raw_data()
  let sym = FixedArray::make(d * d, 0.0)
  for i = 0; i < d; i = i + 1 {
    sym.unsafe_set(i * d + i, raw.unsafe_get(i * d + i))
    for j = i + 1; j < d; j = j + 1 {
      let avg = 0.5 * (raw.unsafe_get(i * d + j) + raw.unsafe_get(j * d + i))
      sym.unsafe_set(i * d + j, avg)
      sym.unsafe_set(j * d + i, avg)
    }
  }
  sym
}

///|
/// Direct cancellation-free squared Euclidean distance between row `i` of `a` and row `j` of `b`.
fn direct_sq_euclidean(
  a_raw : FixedArray[Double],
  b_raw : FixedArray[Double],
  i : Int32,
  j : Int32,
  d : Int32,
) -> Double {
  let oi = i * d
  let oj = j * d
  let mut s = 0.0
  for k = 0; k < d; k = k + 1 {
    let diff = a_raw.unsafe_get(oi + k) - b_raw.unsafe_get(oj + k)
    s += diff * diff
  }
  s
}

///|
/// Direct cancellation-free Mahalanobis quadratic form `(a_i - b_j)^T * M * (a_i - b_j)`.
fn direct_mahalanobis_sq(
  a_raw : FixedArray[Double],
  b_raw : FixedArray[Double],
  m_raw : FixedArray[Double],
  i : Int32,
  j : Int32,
  d : Int32,
) -> Double {
  let oi = i * d
  let oj = j * d
  let mut s = 0.0
  for p = 0; p < d; p = p + 1 {
    let dp = a_raw.unsafe_get(oi + p) - b_raw.unsafe_get(oj + p)
    let m_off = p * d
    let mut row_dot = 0.0
    for q = 0; q < d; q = q + 1 {
      row_dot += m_raw.unsafe_get(m_off + q) *
        (a_raw.unsafe_get(oi + q) - b_raw.unsafe_get(oj + q))
    }
    s += dp * row_dot
  }
  s
}

///|
/// Computes the symmetric `n x n` pairwise distance matrix between rows of `points` (`n x d`).
/// Uses a direct cancellation-free fast path for small inputs and BLAS-style `-2 * ca * ca^T`
/// directly into the output buffer via `@matrix.dgemm_raw` for larger inputs, with automatic
/// exact direct-difference refinement whenever catastrophic cancellation is detected
/// (`d^2 <= 1e-6 * (||a||^2 + ||b||^2)`).
pub fn pdist(
  points : @matrix.Matrix,
  metric~ : DistanceMetric = Euclidean,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = points.rows()
  let d = points.cols()
  if n == 0 || d == 0 {
    raise @numeric.InvalidDimension("spatial::pdist: points must be non-empty")
  }
  let res = @matrix.Matrix::zeros(n, n)
  let out = res.raw_data()
  match metric {
    Euclidean | SqEuclidean => {
      let take_sqrt = match metric {
        Euclidean => true
        _ => false
      }
      let p_raw = points.raw_data()
      if n.to_int64() * n.to_int64() * d.to_int64() < 4096L {
        for i = 0; i < n; i = i + 1 {
          let row_i = i * n
          out.unsafe_set(row_i + i, 0.0)
          for j = i + 1; j < n; j = j + 1 {
            let d2 = direct_sq_euclidean(p_raw, p_raw, i, j, d)
            let val = if take_sqrt { d2.sqrt() } else { d2 }
            out.unsafe_set(row_i + j, val)
            out.unsafe_set(j * n + i, val)
          }
        }
        return res
      }
      // Mean-center + transpose + row squared norms in fused passes
      let mean = FixedArray::make(d, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          mean.unsafe_set(k, mean.unsafe_get(k) + p_raw.unsafe_get(off + k))
        }
      }
      let inv_n = 1.0 / n.to_double()
      for k = 0; k < d; k = k + 1 {
        mean.unsafe_set(k, mean.unsafe_get(k) * inv_n)
      }
      let ca = FixedArray::make(n * d, 0.0)
      let cat = FixedArray::make(d * n, 0.0)
      let norms = FixedArray::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          let v = p_raw.unsafe_get(off + k) - mean.unsafe_get(k)
          ca.unsafe_set(off + k, v)
          cat.unsafe_set(k * n + i, v)
          s += v * v
        }
        norms.unsafe_set(i, s)
      }
      // Write -2 * ca * ca^T directly into out (zero intermediate gram matrix!)
      @matrix.dgemm_raw(n, n, d, -2.0, ca, cat, 0.0, out)
      for i = 0; i < n; i = i + 1 {
        let ni = norms.unsafe_get(i)
        let row_i = i * n
        out.unsafe_set(row_i + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let nj = norms.unsafe_get(j)
          let mut d2 = ni + nj + out.unsafe_get(row_i + j)
          if d2 <= 1.0e-6 * (ni + nj) {
            d2 = direct_sq_euclidean(p_raw, p_raw, i, j, d)
          }
          if d2 < 0.0 {
            d2 = 0.0
          }
          let val = if take_sqrt { d2.sqrt() } else { d2 }
          out.unsafe_set(row_i + j, val)
          out.unsafe_set(j * n + i, val)
        }
      }
      res
    }
    Cosine => {
      let (u, is_zero) = normalize_rows_raw(points)
      let ut = FixedArray::make(d * n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          ut.unsafe_set(k * n + i, u.unsafe_get(off + k))
        }
      }
      @matrix.dgemm_raw(n, n, d, 1.0, u, ut, 0.0, out)
      for i = 0; i < n; i = i + 1 {
        let zi = is_zero.unsafe_get(i)
        let row_i = i * n
        out.unsafe_set(row_i + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let val = if zi || is_zero.unsafe_get(j) {
            if zi && is_zero.unsafe_get(j) {
              0.0
            } else {
              1.0
            }
          } else {
            let v = 1.0 - out.unsafe_get(row_i + j)
            if v < 0.0 {
              0.0
            } else if v > 2.0 {
              2.0
            } else {
              v
            }
          }
          out.unsafe_set(row_i + j, val)
          out.unsafe_set(j * n + i, val)
        }
      }
      res
    }
    Manhattan => {
      let raw = points.raw_data()
      for i = 0; i < n; i = i + 1 {
        let oi = i * d
        let row_i = i * n
        out.unsafe_set(row_i + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let oj = j * d
          let mut s = 0.0
          for k = 0; k < d; k = k + 1 {
            s += (raw.unsafe_get(oi + k) - raw.unsafe_get(oj + k)).abs()
          }
          out.unsafe_set(row_i + j, s)
          out.unsafe_set(j * n + i, s)
        }
      }
      res
    }
    Chebyshev => {
      let raw = points.raw_data()
      for i = 0; i < n; i = i + 1 {
        let oi = i * d
        let row_i = i * n
        out.unsafe_set(row_i + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let oj = j * d
          let mut m = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = (raw.unsafe_get(oi + k) - raw.unsafe_get(oj + k)).abs()
            if diff > m {
              m = diff
            }
          }
          out.unsafe_set(row_i + j, m)
          out.unsafe_set(j * n + i, m)
        }
      }
      res
    }
    Mahalanobis(vi) => {
      let m_raw = symmetrize_metric_raw(vi, d)
      let p_raw = points.raw_data()
      let mean = FixedArray::make(d, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          mean.unsafe_set(k, mean.unsafe_get(k) + p_raw.unsafe_get(off + k))
        }
      }
      let inv_n = 1.0 / n.to_double()
      for k = 0; k < d; k = k + 1 {
        mean.unsafe_set(k, mean.unsafe_get(k) * inv_n)
      }
      let xc_raw = FixedArray::make(n * d, 0.0)
      let xct_raw = FixedArray::make(d * n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          let v = p_raw.unsafe_get(off + k) - mean.unsafe_get(k)
          xc_raw.unsafe_set(off + k, v)
          xct_raw.unsafe_set(k * n + i, v)
        }
      }
      let xm_raw = FixedArray::make(n * d, 0.0)
      @matrix.dgemm_raw(n, d, d, 1.0, xc_raw, m_raw, 0.0, xm_raw)
      let q_norms = FixedArray::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          s += xm_raw.unsafe_get(off + k) * xc_raw.unsafe_get(off + k)
        }
        q_norms.unsafe_set(i, s)
      }
      @matrix.dgemm_raw(n, n, d, -2.0, xm_raw, xct_raw, 0.0, out)
      for i = 0; i < n; i = i + 1 {
        let ni = q_norms.unsafe_get(i)
        let row_i = i * n
        out.unsafe_set(row_i + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let nj = q_norms.unsafe_get(j)
          let mut d2 = ni + nj + out.unsafe_get(row_i + j)
          if d2 <= 1.0e-6 * (ni.abs() + nj.abs()) {
            d2 = direct_mahalanobis_sq(p_raw, p_raw, m_raw, i, j, d)
          }
          if d2 < -1.0e-7 * (1.0 + ni.abs() + nj.abs()) {
            raise @numeric.NotPositiveDefinite(
              "spatial::pdist: Mahalanobis precision matrix is not positive semidefinite",
            )
          }
          let val = if d2 <= 0.0 { 0.0 } else { d2.sqrt() }
          out.unsafe_set(row_i + j, val)
          out.unsafe_set(j * n + i, val)
        }
      }
      res
    }
  }
}

///|
/// Computes the `na x nb` cross-distance matrix between rows of `xa` (`na x d`) and `xb` (`nb x d`).
pub fn cdist(
  xa : @matrix.Matrix,
  xb : @matrix.Matrix,
  metric~ : DistanceMetric = Euclidean,
) -> @matrix.Matrix raise @numeric.NumericError {
  let na = xa.rows()
  let nb = xb.rows()
  let d = xa.cols()
  if na == 0 || nb == 0 || d == 0 {
    raise @numeric.InvalidDimension("spatial::cdist: inputs must be non-empty")
  }
  if xb.cols() != d {
    raise @numeric.InvalidDimension(
      "spatial::cdist: xa and xb must have the same number of columns",
    )
  }
  let res = @matrix.Matrix::zeros(na, nb)
  let out = res.raw_data()
  match metric {
    Euclidean | SqEuclidean => {
      let take_sqrt = match metric {
        Euclidean => true
        _ => false
      }
      let ra = xa.raw_data()
      let rb = xb.raw_data()
      if na.to_int64() * nb.to_int64() * d.to_int64() < 4096L {
        for i = 0; i < na; i = i + 1 {
          let row_off = i * nb
          for j = 0; j < nb; j = j + 1 {
            let d2 = direct_sq_euclidean(ra, rb, i, j, d)
            out.unsafe_set(row_off + j, if take_sqrt { d2.sqrt() } else { d2 })
          }
        }
        return res
      }
      let mean = FixedArray::make(d, 0.0)
      for i = 0; i < na; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          mean.unsafe_set(k, mean.unsafe_get(k) + ra.unsafe_get(off + k))
        }
      }
      let inv_na = 1.0 / na.to_double()
      for k = 0; k < d; k = k + 1 {
        mean.unsafe_set(k, mean.unsafe_get(k) * inv_na)
      }
      let ca = FixedArray::make(na * d, 0.0)
      let na_sq = FixedArray::make(na, 0.0)
      for i = 0; i < na; i = i + 1 {
        let off = i * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          let v = ra.unsafe_get(off + k) - mean.unsafe_get(k)
          ca.unsafe_set(off + k, v)
          s += v * v
        }
        na_sq.unsafe_set(i, s)
      }
      let cbt = FixedArray::make(d * nb, 0.0)
      let nb_sq = FixedArray::make(nb, 0.0)
      for j = 0; j < nb; j = j + 1 {
        let off = j * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          let v = rb.unsafe_get(off + k) - mean.unsafe_get(k)
          cbt.unsafe_set(k * nb + j, v)
          s += v * v
        }
        nb_sq.unsafe_set(j, s)
      }
      // Write -2 * ca * cb^T directly into out (zero intermediate gram matrix!)
      @matrix.dgemm_raw(na, nb, d, -2.0, ca, cbt, 0.0, out)
      for i = 0; i < na; i = i + 1 {
        let ni = na_sq.unsafe_get(i)
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let nj = nb_sq.unsafe_get(j)
          let mut d2 = ni + nj + out.unsafe_get(row_off + j)
          if d2 <= 1.0e-6 * (ni + nj) {
            d2 = direct_sq_euclidean(ra, rb, i, j, d)
          }
          if d2 < 0.0 {
            d2 = 0.0
          }
          out.unsafe_set(row_off + j, if take_sqrt { d2.sqrt() } else { d2 })
        }
      }
      res
    }
    Cosine => {
      let (ua, za) = normalize_rows_raw(xa)
      let (ub, zb) = normalize_rows_raw(xb)
      let ubt = FixedArray::make(d * nb, 0.0)
      for j = 0; j < nb; j = j + 1 {
        let off = j * d
        for k = 0; k < d; k = k + 1 {
          ubt.unsafe_set(k * nb + j, ub.unsafe_get(off + k))
        }
      }
      @matrix.dgemm_raw(na, nb, d, 1.0, ua, ubt, 0.0, out)
      for i = 0; i < na; i = i + 1 {
        let zai = za.unsafe_get(i)
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let val = if zai || zb.unsafe_get(j) {
            if zai && zb.unsafe_get(j) {
              0.0
            } else {
              1.0
            }
          } else {
            let v = 1.0 - out.unsafe_get(row_off + j)
            if v < 0.0 {
              0.0
            } else if v > 2.0 {
              2.0
            } else {
              v
            }
          }
          out.unsafe_set(row_off + j, val)
        }
      }
      res
    }
    Manhattan => {
      let ra = xa.raw_data()
      let rb = xb.raw_data()
      for i = 0; i < na; i = i + 1 {
        let oi = i * d
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let oj = j * d
          let mut s = 0.0
          for k = 0; k < d; k = k + 1 {
            s += (ra.unsafe_get(oi + k) - rb.unsafe_get(oj + k)).abs()
          }
          out.unsafe_set(row_off + j, s)
        }
      }
      res
    }
    Chebyshev => {
      let ra = xa.raw_data()
      let rb = xb.raw_data()
      for i = 0; i < na; i = i + 1 {
        let oi = i * d
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let oj = j * d
          let mut m = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = (ra.unsafe_get(oi + k) - rb.unsafe_get(oj + k)).abs()
            if diff > m {
              m = diff
            }
          }
          out.unsafe_set(row_off + j, m)
        }
      }
      res
    }
    Mahalanobis(vi) => {
      let m_raw = symmetrize_metric_raw(vi, d)
      let ra = xa.raw_data()
      let rb = xb.raw_data()
      let mean = FixedArray::make(d, 0.0)
      for i = 0; i < na; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          mean.unsafe_set(k, mean.unsafe_get(k) + ra.unsafe_get(off + k))
        }
      }
      let inv_na = 1.0 / na.to_double()
      for k = 0; k < d; k = k + 1 {
        mean.unsafe_set(k, mean.unsafe_get(k) * inv_na)
      }
      let ca_raw = FixedArray::make(na * d, 0.0)
      for i = 0; i < na; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          ca_raw.unsafe_set(
            off + k,
            ra.unsafe_get(off + k) - mean.unsafe_get(k),
          )
        }
      }
      let cb_raw = FixedArray::make(nb * d, 0.0)
      let cbt_raw = FixedArray::make(d * nb, 0.0)
      for j = 0; j < nb; j = j + 1 {
        let off = j * d
        for k = 0; k < d; k = k + 1 {
          let v = rb.unsafe_get(off + k) - mean.unsafe_get(k)
          cb_raw.unsafe_set(off + k, v)
          cbt_raw.unsafe_set(k * nb + j, v)
        }
      }
      let cam_raw = FixedArray::make(na * d, 0.0)
      let cbm_raw = FixedArray::make(nb * d, 0.0)
      @matrix.dgemm_raw(na, d, d, 1.0, ca_raw, m_raw, 0.0, cam_raw)
      @matrix.dgemm_raw(nb, d, d, 1.0, cb_raw, m_raw, 0.0, cbm_raw)
      let qa = FixedArray::make(na, 0.0)
      for i = 0; i < na; i = i + 1 {
        let off = i * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          s += cam_raw.unsafe_get(off + k) * ca_raw.unsafe_get(off + k)
        }
        qa.unsafe_set(i, s)
      }
      let qb = FixedArray::make(nb, 0.0)
      for j = 0; j < nb; j = j + 1 {
        let off = j * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          s += cbm_raw.unsafe_get(off + k) * cb_raw.unsafe_get(off + k)
        }
        qb.unsafe_set(j, s)
      }
      @matrix.dgemm_raw(na, nb, d, -2.0, cam_raw, cbt_raw, 0.0, out)
      for i = 0; i < na; i = i + 1 {
        let ni = qa.unsafe_get(i)
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let nj = qb.unsafe_get(j)
          let mut d2 = ni + nj + out.unsafe_get(row_off + j)
          if d2 <= 1.0e-6 * (ni.abs() + nj.abs()) {
            d2 = direct_mahalanobis_sq(ra, rb, m_raw, i, j, d)
          }
          if d2 < -1.0e-7 * (1.0 + ni.abs() + nj.abs()) {
            raise @numeric.NotPositiveDefinite(
              "spatial::cdist: Mahalanobis precision matrix is not positive semidefinite",
            )
          }
          out.unsafe_set(row_off + j, if d2 <= 0.0 { 0.0 } else { d2.sqrt() })
        }
      }
      res
    }
  }
}

///|
fn row_all_finite(raw : FixedArray[Double], row : Int32, d : Int32) -> Bool {
  let off = row * d
  for k = 0; k < d; k = k + 1 {
    if !@numeric.is_finite(raw.unsafe_get(off + k)) {
      return false
    }
  }
  true
}

///|
/// Evaluates the `na x nb` Gram / kernel matrix `K[i, j] = k(xa[i], xb[j])`.
pub fn kernel_matrix(
  xa : @matrix.Matrix,
  xb : @matrix.Matrix,
  kernel : KernelKind,
) -> @matrix.Matrix raise @numeric.NumericError {
  let na = xa.rows()
  let nb = xb.rows()
  let d = xa.cols()
  if na == 0 || nb == 0 || d == 0 {
    raise @numeric.InvalidDimension(
      "spatial::kernel_matrix: inputs must be non-empty",
    )
  }
  if xb.cols() != d {
    raise @numeric.InvalidDimension(
      "spatial::kernel_matrix: xa and xb must have the same number of columns",
    )
  }
  let total = na * nb
  let is_self = physical_equal(xa, xb)
  let xa_raw = xa.raw_data()
  match kernel {
    Rbf(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Rbf length_scale must be finite and > 0",
        )
      }
      let inv_2l2 = -0.5 / (length_scale * length_scale)
      if is_self {
        let res = pdist(xa, metric=SqEuclidean)
        let out = res.raw_data()
        for i = 0; i < na; i = i + 1 {
          let row_i = i * na
          out.unsafe_set(
            row_i + i,
            if row_all_finite(xa_raw, i, d) {
              1.0
            } else {
              0.0 / 0.0
            },
          )
          for j = i + 1; j < na; j = j + 1 {
            let v = @math.exp(out.unsafe_get(row_i + j) * inv_2l2)
            out.unsafe_set(row_i + j, v)
            out.unsafe_set(j * na + i, v)
          }
        }
        res
      } else {
        let res = cdist(xa, xb, metric=SqEuclidean)
        let out = res.raw_data()
        for idx = 0; idx < total; idx = idx + 1 {
          out.unsafe_set(idx, @math.exp(out.unsafe_get(idx) * inv_2l2))
        }
        res
      }
    }
    Matern32(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Matern32 length_scale must be finite and > 0",
        )
      }
      let scale = 3.0.sqrt() / length_scale
      if is_self {
        let res = pdist(xa, metric=Euclidean)
        let out = res.raw_data()
        for i = 0; i < na; i = i + 1 {
          let row_i = i * na
          out.unsafe_set(
            row_i + i,
            if row_all_finite(xa_raw, i, d) {
              1.0
            } else {
              0.0 / 0.0
            },
          )
          for j = i + 1; j < na; j = j + 1 {
            let s = out.unsafe_get(row_i + j) * scale
            let v = (1.0 + s) * @math.exp(-s)
            out.unsafe_set(row_i + j, v)
            out.unsafe_set(j * na + i, v)
          }
        }
        res
      } else {
        let res = cdist(xa, xb, metric=Euclidean)
        let out = res.raw_data()
        for idx = 0; idx < total; idx = idx + 1 {
          let s = out.unsafe_get(idx) * scale
          out.unsafe_set(idx, (1.0 + s) * @math.exp(-s))
        }
        res
      }
    }
    Matern52(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Matern52 length_scale must be finite and > 0",
        )
      }
      let scale = 5.0.sqrt() / length_scale
      if is_self {
        let res = pdist(xa, metric=Euclidean)
        let out = res.raw_data()
        for i = 0; i < na; i = i + 1 {
          let row_i = i * na
          out.unsafe_set(
            row_i + i,
            if row_all_finite(xa_raw, i, d) {
              1.0
            } else {
              0.0 / 0.0
            },
          )
          for j = i + 1; j < na; j = j + 1 {
            let s = out.unsafe_get(row_i + j) * scale
            let v = (1.0 + s + s * s / 3.0) * @math.exp(-s)
            out.unsafe_set(row_i + j, v)
            out.unsafe_set(j * na + i, v)
          }
        }
        res
      } else {
        let res = cdist(xa, xb, metric=Euclidean)
        let out = res.raw_data()
        for idx = 0; idx < total; idx = idx + 1 {
          let s = out.unsafe_get(idx) * scale
          out.unsafe_set(idx, (1.0 + s + s * s / 3.0) * @math.exp(-s))
        }
        res
      }
    }
    Linear => xa.mat_mul(xb.transpose())
    Polynomial(degree, coef0) => {
      if degree < 0 || !@numeric.is_finite(coef0) {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Polynomial degree must be >= 0 and coef0 must be finite",
        )
      }
      let gram = xa.mat_mul(xb.transpose())
      let out = gram.raw_data()
      if is_self {
        for i = 0; i < na; i = i + 1 {
          let row_i = i * na
          for j = i; j < na; j = j + 1 {
            let base = out.unsafe_get(row_i + j) + coef0
            let mut p = 1.0
            for _k = 0; _k < degree; _k = _k + 1 {
              p *= base
            }
            out.unsafe_set(row_i + j, p)
            if j != i {
              out.unsafe_set(j * na + i, p)
            }
          }
        }
      } else {
        for idx = 0; idx < total; idx = idx + 1 {
          let base = out.unsafe_get(idx) + coef0
          let mut p = 1.0
          for _k = 0; _k < degree; _k = _k + 1 {
            p *= base
          }
          out.unsafe_set(idx, p)
        }
      }
      gram
    }
    Laplacian(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Laplacian length_scale must be finite and > 0",
        )
      }
      let inv_l = -1.0 / length_scale
      if is_self {
        let res = pdist(xa, metric=Manhattan)
        let out = res.raw_data()
        for i = 0; i < na; i = i + 1 {
          let row_i = i * na
          out.unsafe_set(
            row_i + i,
            if row_all_finite(xa_raw, i, d) {
              1.0
            } else {
              0.0 / 0.0
            },
          )
          for j = i + 1; j < na; j = j + 1 {
            let v = @math.exp(out.unsafe_get(row_i + j) * inv_l)
            out.unsafe_set(row_i + j, v)
            out.unsafe_set(j * na + i, v)
          }
        }
        res
      } else {
        let res = cdist(xa, xb, metric=Manhattan)
        let out = res.raw_data()
        for idx = 0; idx < total; idx = idx + 1 {
          out.unsafe_set(idx, @math.exp(out.unsafe_get(idx) * inv_l))
        }
        res
      }
    }
  }
}
