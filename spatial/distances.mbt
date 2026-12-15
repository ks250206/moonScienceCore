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
  Polynomial(Int, Double)
  Laplacian(Double)
}

///|
fn center_by_mean(
  xa : @matrix.Matrix,
  xb : @matrix.Matrix?,
) -> (@matrix.Matrix, @matrix.Matrix?) raise @numeric.NumericError {
  let na = xa.rows()
  let d = xa.cols()
  let xa_raw = xa.raw_data()
  let mean = FixedArray::make(d, 0.0)
  for i = 0; i < na; i = i + 1 {
    let off = i * d
    for k = 0; k < d; k = k + 1 {
      mean.unsafe_set(k, mean.unsafe_get(k) + xa_raw.unsafe_get(off + k))
    }
  }
  let inv_na = 1.0 / na.to_double()
  for k = 0; k < d; k = k + 1 {
    mean.unsafe_set(k, mean.unsafe_get(k) * inv_na)
  }
  let ca_data = FixedArray::make(na * d, 0.0)
  for i = 0; i < na; i = i + 1 {
    let off = i * d
    for k = 0; k < d; k = k + 1 {
      ca_data.unsafe_set(off + k, xa_raw.unsafe_get(off + k) - mean.unsafe_get(k))
    }
  }
  let ca = @matrix.Matrix::from_fixed(na, d, ca_data)
  match xb {
    None => (ca, None)
    Some(b) => {
      let nb = b.rows()
      let xb_raw = b.raw_data()
      let cb_data = FixedArray::make(nb * d, 0.0)
      for i = 0; i < nb; i = i + 1 {
        let off = i * d
        for k = 0; k < d; k = k + 1 {
          cb_data.unsafe_set(
            off + k,
            xb_raw.unsafe_get(off + k) - mean.unsafe_get(k),
          )
        }
      }
      (ca, Some(@matrix.Matrix::from_fixed(nb, d, cb_data)))
    }
  }
}

///|
fn row_sq_norms(m : @matrix.Matrix) -> FixedArray[Double] {
  let n = m.rows()
  let d = m.cols()
  let raw = m.raw_data()
  let norms = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let off = i * d
    let mut s = 0.0
    for k = 0; k < d; k = k + 1 {
      let v = raw.unsafe_get(off + k)
      s += v * v
    }
    norms.unsafe_set(i, s)
  }
  norms
}

///|
fn normalize_rows(
  m : @matrix.Matrix,
) -> (@matrix.Matrix, FixedArray[Bool]) raise @numeric.NumericError {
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
  (@matrix.Matrix::from_fixed(n, d, out), is_zero)
}

///|
fn symmetrize_metric(
  vi : @matrix.Matrix,
  d : Int,
) -> @matrix.Matrix raise @numeric.NumericError {
  if vi.rows() != d || vi.cols() != d {
    raise @numeric.InvalidDimension(
      "spatial::distances: Mahalanobis precision matrix must be d x d",
    )
  }
  let raw = vi.raw_data()
  let sym = FixedArray::make(d * d, 0.0)
  for i = 0; i < d; i = i + 1 {
    for j = i; j < d; j = j + 1 {
      let avg = 0.5 * (raw.unsafe_get(i * d + j) + raw.unsafe_get(j * d + i))
      sym.unsafe_set(i * d + j, avg)
      sym.unsafe_set(j * d + i, avg)
    }
  }
  @matrix.Matrix::from_fixed(d, d, sym)
}

///|
/// Direct cancellation-free squared Euclidean distance between row `i` of `a` and row `j` of `b`.
fn direct_sq_euclidean(
  a_raw : FixedArray[Double],
  b_raw : FixedArray[Double],
  i : Int,
  j : Int,
  d : Int,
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
  i : Int,
  j : Int,
  d : Int,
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
/// Uses fast `||a||^2 + ||b||^2 - 2 a.b` via `mat_mul` with automatic exact direct-difference
/// refinement whenever catastrophic cancellation is detected (`d^2 <= 1e-6 * (||a||^2 + ||b||^2)`),
/// giving full double precision even for nearly coincident points far from the origin.
pub fn pdist(
  points : @matrix.Matrix,
  metric? : DistanceMetric = Euclidean,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = points.rows()
  let d = points.cols()
  if n == 0 || d == 0 {
    raise @numeric.InvalidDimension("spatial::pdist: points must be non-empty")
  }
  let out = FixedArray::make(n * n, 0.0)
  match metric {
    Euclidean | SqEuclidean => {
      let take_sqrt = match metric {
        Euclidean => true
        _ => false
      }
      let p_raw = points.raw_data()
      let (xc, _) = center_by_mean(points, None)
      let norms = row_sq_norms(xc)
      let gram = xc.mat_mul(xc.transpose())
      let g_raw = gram.raw_data()
      for i = 0; i < n; i = i + 1 {
        let ni = norms.unsafe_get(i)
        out.unsafe_set(i * n + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let nj = norms.unsafe_get(j)
          let mut d2 = ni + nj - 2.0 * g_raw.unsafe_get(i * n + j)
          if d2 <= 1.0e-6 * (ni + nj) {
            d2 = direct_sq_euclidean(p_raw, p_raw, i, j, d)
          }
          if d2 < 0.0 {
            d2 = 0.0
          }
          let val = if take_sqrt { d2.sqrt() } else { d2 }
          out.unsafe_set(i * n + j, val)
          out.unsafe_set(j * n + i, val)
        }
      }
      @matrix.Matrix::from_fixed(n, n, out)
    }
    Cosine => {
      let (u, is_zero) = normalize_rows(points)
      let sim = u.mat_mul(u.transpose())
      let s_raw = sim.raw_data()
      for i = 0; i < n; i = i + 1 {
        let zi = is_zero.unsafe_get(i)
        out.unsafe_set(i * n + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let val = if zi || is_zero.unsafe_get(j) {
            if zi && is_zero.unsafe_get(j) { 0.0 } else { 1.0 }
          } else {
            let v = 1.0 - s_raw.unsafe_get(i * n + j)
            if v < 0.0 { 0.0 } else if v > 2.0 { 2.0 } else { v }
          }
          out.unsafe_set(i * n + j, val)
          out.unsafe_set(j * n + i, val)
        }
      }
      @matrix.Matrix::from_fixed(n, n, out)
    }
    Manhattan => {
      let raw = points.raw_data()
      for i = 0; i < n; i = i + 1 {
        let oi = i * d
        out.unsafe_set(i * n + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let oj = j * d
          let mut s = 0.0
          for k = 0; k < d; k = k + 1 {
            s += (raw.unsafe_get(oi + k) - raw.unsafe_get(oj + k)).abs()
          }
          out.unsafe_set(i * n + j, s)
          out.unsafe_set(j * n + i, s)
        }
      }
      @matrix.Matrix::from_fixed(n, n, out)
    }
    Chebyshev => {
      let raw = points.raw_data()
      for i = 0; i < n; i = i + 1 {
        let oi = i * d
        out.unsafe_set(i * n + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let oj = j * d
          let mut m = 0.0
          for k = 0; k < d; k = k + 1 {
            let diff = (raw.unsafe_get(oi + k) - raw.unsafe_get(oj + k)).abs()
            if diff > m {
              m = diff
            }
          }
          out.unsafe_set(i * n + j, m)
          out.unsafe_set(j * n + i, m)
        }
      }
      @matrix.Matrix::from_fixed(n, n, out)
    }
    Mahalanobis(vi) => {
      let m = symmetrize_metric(vi, d)
      let (xc, _) = center_by_mean(points, None)
      let xm = xc.mat_mul(m)
      let xc_raw = xc.raw_data()
      let xm_raw = xm.raw_data()
      let q_norms = FixedArray::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let off = i * d
        let mut s = 0.0
        for k = 0; k < d; k = k + 1 {
          s += xm_raw.unsafe_get(off + k) * xc_raw.unsafe_get(off + k)
        }
        q_norms.unsafe_set(i, s)
      }
      let gram = xm.mat_mul(xc.transpose())
      let g_raw = gram.raw_data()
      let p_raw = points.raw_data()
      let m_raw = m.raw_data()
      for i = 0; i < n; i = i + 1 {
        let ni = q_norms.unsafe_get(i)
        out.unsafe_set(i * n + i, 0.0)
        for j = i + 1; j < n; j = j + 1 {
          let nj = q_norms.unsafe_get(j)
          let mut d2 = ni + nj - 2.0 * g_raw.unsafe_get(i * n + j)
          if d2 <= 1.0e-6 * (ni.abs() + nj.abs()) {
            d2 = direct_mahalanobis_sq(p_raw, p_raw, m_raw, i, j, d)
          }
          if d2 < -1.0e-7 * (1.0 + ni.abs() + nj.abs()) {
            raise @numeric.NotPositiveDefinite(
              "spatial::pdist: Mahalanobis precision matrix is not positive semidefinite",
            )
          }
          let val = if d2 <= 0.0 { 0.0 } else { d2.sqrt() }
          out.unsafe_set(i * n + j, val)
          out.unsafe_set(j * n + i, val)
        }
      }
      @matrix.Matrix::from_fixed(n, n, out)
    }
  }
}

///|
/// Computes the `na x nb` cross-distance matrix between rows of `xa` (`na x d`) and `xb` (`nb x d`).
pub fn cdist(
  xa : @matrix.Matrix,
  xb : @matrix.Matrix,
  metric? : DistanceMetric = Euclidean,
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
  let out = FixedArray::make(na * nb, 0.0)
  match metric {
    Euclidean | SqEuclidean => {
      let take_sqrt = match metric {
        Euclidean => true
        _ => false
      }
      let ra = xa.raw_data()
      let rb = xb.raw_data()
      let (ca, cb_opt) = center_by_mean(xa, Some(xb))
      let cb = match cb_opt {
        Some(v) => v
        None => xb
      }
      let na_sq = row_sq_norms(ca)
      let nb_sq = row_sq_norms(cb)
      let gram = ca.mat_mul(cb.transpose())
      let g_raw = gram.raw_data()
      for i = 0; i < na; i = i + 1 {
        let ni = na_sq.unsafe_get(i)
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let nj = nb_sq.unsafe_get(j)
          let mut d2 = ni + nj - 2.0 * g_raw.unsafe_get(row_off + j)
          if d2 <= 1.0e-6 * (ni + nj) {
            d2 = direct_sq_euclidean(ra, rb, i, j, d)
          }
          if d2 < 0.0 {
            d2 = 0.0
          }
          out.unsafe_set(row_off + j, if take_sqrt { d2.sqrt() } else { d2 })
        }
      }
      @matrix.Matrix::from_fixed(na, nb, out)
    }
    Cosine => {
      let (ua, za) = normalize_rows(xa)
      let (ub, zb) = normalize_rows(xb)
      let sim = ua.mat_mul(ub.transpose())
      let s_raw = sim.raw_data()
      for i = 0; i < na; i = i + 1 {
        let zai = za.unsafe_get(i)
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let val = if zai || zb.unsafe_get(j) {
            if zai && zb.unsafe_get(j) { 0.0 } else { 1.0 }
          } else {
            let v = 1.0 - s_raw.unsafe_get(row_off + j)
            if v < 0.0 { 0.0 } else if v > 2.0 { 2.0 } else { v }
          }
          out.unsafe_set(row_off + j, val)
        }
      }
      @matrix.Matrix::from_fixed(na, nb, out)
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
      @matrix.Matrix::from_fixed(na, nb, out)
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
      @matrix.Matrix::from_fixed(na, nb, out)
    }
    Mahalanobis(vi) => {
      let m = symmetrize_metric(vi, d)
      let (ca, cb_opt) = center_by_mean(xa, Some(xb))
      let cb = match cb_opt {
        Some(v) => v
        None => xb
      }
      let cam = ca.mat_mul(m)
      let cbm = cb.mat_mul(m)
      let ca_raw = ca.raw_data()
      let cam_raw = cam.raw_data()
      let cb_raw = cb.raw_data()
      let cbm_raw = cbm.raw_data()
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
      let gram = cam.mat_mul(cb.transpose())
      let g_raw = gram.raw_data()
      let ra = xa.raw_data()
      let rb = xb.raw_data()
      let m_raw = m.raw_data()
      for i = 0; i < na; i = i + 1 {
        let ni = qa.unsafe_get(i)
        let row_off = i * nb
        for j = 0; j < nb; j = j + 1 {
          let nj = qb.unsafe_get(j)
          let mut d2 = ni + nj - 2.0 * g_raw.unsafe_get(row_off + j)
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
      @matrix.Matrix::from_fixed(na, nb, out)
    }
  }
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
    raise @numeric.InvalidDimension("spatial::kernel_matrix: inputs must be non-empty")
  }
  if xb.cols() != d {
    raise @numeric.InvalidDimension(
      "spatial::kernel_matrix: xa and xb must have the same number of columns",
    )
  }
  let total = na * nb
  match kernel {
    Rbf(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange("spatial::kernel_matrix: Rbf length_scale must be finite and > 0")
      }
      let d2 = cdist(xa, xb, metric=SqEuclidean)
      let d2_raw = d2.raw_data()
      let inv_2l2 = -0.5 / (length_scale * length_scale)
      let out = FixedArray::make(total, 0.0)
      for idx = 0; idx < total; idx = idx + 1 {
        out.unsafe_set(idx, @math.exp(d2_raw.unsafe_get(idx) * inv_2l2))
      }
      @matrix.Matrix::from_fixed(na, nb, out)
    }
    Matern32(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Matern32 length_scale must be finite and > 0",
        )
      }
      let dist = cdist(xa, xb, metric=Euclidean)
      let r_raw = dist.raw_data()
      let scale = 3.0.sqrt() / length_scale
      let out = FixedArray::make(total, 0.0)
      for idx = 0; idx < total; idx = idx + 1 {
        let s = r_raw.unsafe_get(idx) * scale
        out.unsafe_set(idx, (1.0 + s) * @math.exp(-s))
      }
      @matrix.Matrix::from_fixed(na, nb, out)
    }
    Matern52(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Matern52 length_scale must be finite and > 0",
        )
      }
      let dist = cdist(xa, xb, metric=Euclidean)
      let r_raw = dist.raw_data()
      let scale = 5.0.sqrt() / length_scale
      let out = FixedArray::make(total, 0.0)
      for idx = 0; idx < total; idx = idx + 1 {
        let s = r_raw.unsafe_get(idx) * scale
        out.unsafe_set(idx, (1.0 + s + s * s / 3.0) * @math.exp(-s))
      }
      @matrix.Matrix::from_fixed(na, nb, out)
    }
    Linear => xa.mat_mul(xb.transpose())
    Polynomial(degree, coef0) => {
      if degree < 0 || !@numeric.is_finite(coef0) {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Polynomial degree must be >= 0 and coef0 must be finite",
        )
      }
      let gram = xa.mat_mul(xb.transpose())
      let g_raw = gram.raw_data()
      let out = FixedArray::make(total, 0.0)
      for idx = 0; idx < total; idx = idx + 1 {
        let base = g_raw.unsafe_get(idx) + coef0
        let mut p = 1.0
        for _k = 0; _k < degree; _k = _k + 1 {
          p *= base
        }
        out.unsafe_set(idx, p)
      }
      @matrix.Matrix::from_fixed(na, nb, out)
    }
    Laplacian(length_scale) => {
      if !@numeric.is_finite(length_scale) || length_scale <= 0.0 {
        raise @numeric.OutOfRange(
          "spatial::kernel_matrix: Laplacian length_scale must be finite and > 0",
        )
      }
      let l1 = cdist(xa, xb, metric=Manhattan)
      let l1_raw = l1.raw_data()
      let inv_l = -1.0 / length_scale
      let out = FixedArray::make(total, 0.0)
      for idx = 0; idx < total; idx = idx + 1 {
        out.unsafe_set(idx, @math.exp(l1_raw.unsafe_get(idx) * inv_l))
      }
      @matrix.Matrix::from_fixed(na, nb, out)
    }
  }
}
