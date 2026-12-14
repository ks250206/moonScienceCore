///|
/// Dense and banded linear algebra: LU, Cholesky, QR, SVD, symmetric/general eigenvalues,
/// Moore-Penrose pseudoinverse, linear least squares, rank, condition number, and O(N) banded solvers.

///|
/// Result of LU factorization with partial pivoting: `P * A = L * U`.
#derive(Debug)
pub struct LuResult {
  l : @matrix.Matrix
  u : @matrix.Matrix
  perm : Array[Int]
  sign : Double
}

///|
/// Result of Cholesky factorization: `A = L * L^T`.
#derive(Debug)
pub struct CholeskyResult {
  l : @matrix.Matrix
}

///|
pub fn CholeskyResult::new(l : @matrix.Matrix) -> CholeskyResult {
  { l, }
}

///|
/// Result of reduced QR factorization: `A = Q * R`.
#derive(Debug)
pub struct QrResult {
  q : @matrix.Matrix
  r : @matrix.Matrix
}

///|
pub fn QrResult::new(q : @matrix.Matrix, r : @matrix.Matrix) -> QrResult {
  { q, r }
}

///|
/// Result of symmetric eigendecomposition: `A * V = V * diag(eigenvalues)`, sorted ascending.
#derive(Debug)
pub struct EighResult {
  eigenvalues : Array[Double]
  eigenvectors : @matrix.Matrix
}

///|
pub fn EighResult::new(
  eigenvalues : Array[Double],
  eigenvectors : @matrix.Matrix,
) -> EighResult {
  { eigenvalues, eigenvectors }
}

///|
/// Result of thin Singular Value Decomposition: `A = U * diag(s) * Vt`, sorted descending.
#derive(Debug)
pub struct SvdResult {
  u : @matrix.Matrix
  s : Array[Double]
  vt : @matrix.Matrix
}

///|
pub fn SvdResult::new(
  u : @matrix.Matrix,
  s : Array[Double],
  vt : @matrix.Matrix,
) -> SvdResult {
  { u, s, vt }
}

///|
/// Result of linear least-squares `min ||A*x - b||_2`.
#derive(Debug)
pub struct LstsqResult {
  x : Array[Double]
  residual_norm : Double
  rank : Int
  singular_values : Array[Double]
}

///|
/// LU decomposition with partial pivoting for a square matrix `a`.
pub fn lu(a : @matrix.Matrix) -> LuResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("lu: matrix must be square")
  }
  let n = a.rows()
  let work = a.copy()
  let perm = Array::makei(n, fn(i) { i })
  let mut sign = 1.0
  let init_col_max = FixedArray::makei(n, fn(j) {
    let mut cm = 0.0
    for i = 0; i < n; i = i + 1 {
      let v = work.unsafe_get(i, j).abs()
      if v > cm {
        cm = v
      }
    }
    cm
  })
  for k = 0; k < n; k = k + 1 {
    // Find pivot in column k
    let mut piv = k
    let mut max_val = work.unsafe_get(k, k).abs()
    for i = k + 1; i < n; i = i + 1 {
      let v = work.unsafe_get(i, k).abs()
      if v > max_val {
        max_val = v
        piv = i
      }
    }
    let piv_tol = @cmp.maximum(1.0e-15 * init_col_max.unsafe_get(k), 1.0e-300)
    if max_val <= piv_tol {
      raise @numeric.SingularMatrix("lu: matrix is singular at column \{k}")
    }
    if piv != k {
      for j = 0; j < n; j = j + 1 {
        let tmp = work.unsafe_get(k, j)
        work.unsafe_set(k, j, work.unsafe_get(piv, j))
        work.unsafe_set(piv, j, tmp)
      }
      let ptmp = perm[k]
      perm[k] = perm[piv]
      perm[piv] = ptmp
      sign = -sign
    }
    let diag = work.unsafe_get(k, k)
    for i = k + 1; i < n; i = i + 1 {
      let factor = work.unsafe_get(i, k) / diag
      work.unsafe_set(i, k, factor)
      for j = k + 1; j < n; j = j + 1 {
        work.unsafe_set(i, j, work.unsafe_get(i, j) - factor * work.unsafe_get(k, j))
      }
    }
  }
  let l = @matrix.Matrix::identity(n)
  let u = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      if i > j {
        l.unsafe_set(i, j, work.unsafe_get(i, j))
      } else {
        u.unsafe_set(i, j, work.unsafe_get(i, j))
      }
    }
  }
  { l, u, perm, sign }
}

///|
/// Solves `A * x = b` using a precomputed LU factorization.
pub fn lu_solve(
  fac : LuResult,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = fac.l.rows()
  if b.length() != n {
    raise @numeric.InvalidDimension(
      "lu_solve: RHS length \{b.length()} != matrix size \{n}",
    )
  }
  // Forward substitution: L * y = P * b
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut sum = b[fac.perm[i]]
    for j = 0; j < i; j = j + 1 {
      sum -= fac.l.unsafe_get(i, j) * y[j]
    }
    y[i] = sum
  }
  // Backward substitution: U * x = y
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut sum = y[i]
    for j = i + 1; j < n; j = j + 1 {
      sum -= fac.u.unsafe_get(i, j) * x[j]
    }
    let diag = fac.u.unsafe_get(i, i)
    if diag.abs() <= 1.0e-300 {
      raise @numeric.SingularMatrix("lu_solve: zero diagonal in U")
    }
    x[i] = sum / diag
  }
  x
}

///|
/// Solves the square linear system `A * x = b` via single-buffer in-place LU with partial pivoting.
pub fn solve(
  a : @matrix.Matrix,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("solve: matrix must be square")
  }
  let n = a.rows()
  if b.length() != n {
    raise @numeric.InvalidDimension(
      "solve: RHS length \{b.length()} != matrix size \{n}",
    )
  }
  if n == 0 {
    return []
  }
  let w = a.raw_data().copy()
  let rhs = FixedArray::makei(n, fn(i) { b.unsafe_get(i) })
  let init_col_max = FixedArray::makei(n, fn(j) {
    let mut cm = 0.0
    for i = 0; i < n; i = i + 1 {
      let v = w.unsafe_get(i * n + j).abs()
      if v > cm {
        cm = v
      }
    }
    cm
  })
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let mut max_val = w.unsafe_get(k * n + k).abs()
    for i = k + 1; i < n; i = i + 1 {
      let v = w.unsafe_get(i * n + k).abs()
      if v > max_val {
        max_val = v
        piv = i
      }
    }
    let piv_tol = @cmp.maximum(1.0e-15 * init_col_max.unsafe_get(k), 1.0e-300)
    if max_val <= piv_tol {
      raise @numeric.SingularMatrix("solve: matrix is singular at column \{k}")
    }
    let rk = k * n
    if piv != k {
      let rp = piv * n
      for j = k; j < n; j = j + 1 {
        let tmp = w.unsafe_get(rk + j)
        w.unsafe_set(rk + j, w.unsafe_get(rp + j))
        w.unsafe_set(rp + j, tmp)
      }
      let bt = rhs.unsafe_get(k)
      rhs.unsafe_set(k, rhs.unsafe_get(piv))
      rhs.unsafe_set(piv, bt)
    }
    let inv_diag = 1.0 / w.unsafe_get(rk + k)
    let rhs_k = rhs.unsafe_get(k)
    for i = k + 1; i < n; i = i + 1 {
      let ri = i * n
      let factor = w.unsafe_get(ri + k) * inv_diag
      if factor != 0.0 {
        let mut j = k + 1
        while j + 3 < n {
          w.unsafe_set(ri + j, w.unsafe_get(ri + j) - factor * w.unsafe_get(rk + j))
          w.unsafe_set(ri + j + 1, w.unsafe_get(ri + j + 1) - factor * w.unsafe_get(rk + j + 1))
          w.unsafe_set(ri + j + 2, w.unsafe_get(ri + j + 2) - factor * w.unsafe_get(rk + j + 2))
          w.unsafe_set(ri + j + 3, w.unsafe_get(ri + j + 3) - factor * w.unsafe_get(rk + j + 3))
          j += 4
        }
        while j < n {
          w.unsafe_set(ri + j, w.unsafe_get(ri + j) - factor * w.unsafe_get(rk + j))
          j += 1
        }
        rhs.unsafe_set(i, rhs.unsafe_get(i) - factor * rhs_k)
      }
    }
  }
  // Back substitution directly on upper triangle of w
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let mut s = rhs.unsafe_get(i)
    let mut j = i + 1
    while j + 3 < n {
      s -= w.unsafe_get(ri + j) * x.unsafe_get(j) +
        w.unsafe_get(ri + j + 1) * x.unsafe_get(j + 1) +
        w.unsafe_get(ri + j + 2) * x.unsafe_get(j + 2) +
        w.unsafe_get(ri + j + 3) * x.unsafe_get(j + 3)
      j += 4
    }
    while j < n {
      s -= w.unsafe_get(ri + j) * x.unsafe_get(j)
      j += 1
    }
    x.unsafe_set(i, s / w.unsafe_get(ri + i))
  }
  x
}

///|
/// Solves `A * x = b` returning a `@vector.Vector`.
pub fn solve_vector(
  a : @matrix.Matrix,
  b : @vector.Vector,
) -> @vector.Vector raise @numeric.NumericError {
  @vector.Vector::new(solve(a, b.to_array()))
}

///|
/// Determinant of a square matrix via LU decomposition.
pub fn det(a : @matrix.Matrix) -> Double raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("det: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return 1.0
  }
  try {
    let fac = lu(a)
    let mut prod = fac.sign
    for i = 0; i < n; i = i + 1 {
      prod *= fac.u.unsafe_get(i, i)
    }
    prod
  } catch {
    @numeric.SingularMatrix(_) => 0.0
    e => raise e
  }
}

///|
/// Inverse of a square non-singular matrix via LU decomposition.
pub fn inv(a : @matrix.Matrix) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("inv: matrix must be square")
  }
  let n = a.rows()
  let fac = lu(a)
  let out = @matrix.Matrix::zeros(n, n)
  let e = Array::make(n, 0.0)
  for col = 0; col < n; col = col + 1 {
    if col > 0 {
      e[col - 1] = 0.0
    }
    e[col] = 1.0
    let x = lu_solve(fac, e)
    for row = 0; row < n; row = row + 1 {
      out.unsafe_set(row, col, x[row])
    }
  }
  out
}

///|
/// Cholesky decomposition `A = L * L^T` for symmetric positive definite matrices.
pub fn cholesky(
  a : @matrix.Matrix,
) -> CholeskyResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("cholesky: matrix must be square")
  }
  let n = a.rows()
  let l = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j <= i; j = j + 1 {
      let mut sum = a.unsafe_get(i, j)
      for k = 0; k < j; k = k + 1 {
        sum -= l.unsafe_get(i, k) * l.unsafe_get(j, k)
      }
      if i == j {
        if sum <= 0.0 {
          raise @numeric.NotPositiveDefinite(
            "cholesky: non-positive pivot \{sum} at index \{i}",
          )
        }
        l.unsafe_set(i, j, sum.sqrt())
      } else {
        l.unsafe_set(i, j, sum / l.unsafe_get(j, j))
      }
    }
  }
  { l, }
}

///|
/// Solves `A * x = b` using a precomputed Cholesky factorization `A = L * L^T`.
pub fn cholesky_solve(
  fac : CholeskyResult,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = fac.l.rows()
  if b.length() != n {
    raise @numeric.InvalidDimension("cholesky_solve: dimension mismatch")
  }
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut sum = b[i]
    for j = 0; j < i; j = j + 1 {
      sum -= fac.l.unsafe_get(i, j) * y[j]
    }
    y[i] = sum / fac.l.unsafe_get(i, i)
  }
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut sum = y[i]
    for j = i + 1; j < n; j = j + 1 {
      sum -= fac.l.unsafe_get(j, i) * x[j]
    }
    x[i] = sum / fac.l.unsafe_get(i, i)
  }
  x
}

///|
/// Reduced Householder QR decomposition `A = Q * R` for `m x n` matrix (`m >= n`).
/// Returns `Q` (`m x n` with orthonormal columns) and `R` (`n x n` upper triangular).
pub fn qr(a : @matrix.Matrix) -> QrResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  let k_min = @cmp.minimum(m, n)
  let r_work = a.copy()
  // Store Householder vectors & betas (O(m * k_min) memory, avoids O(m^2) Q allocation)
  let vs : Array[FixedArray[Double]] = Array::make(k_min, FixedArray::make(0, 0.0))
  let betas = FixedArray::make(k_min, 0.0)
  for k = 0; k < k_min; k = k + 1 {
    let mut norm_sq = 0.0
    for i = k; i < m; i = i + 1 {
      let v = r_work.unsafe_get(i, k)
      norm_sq += v * v
    }
    let norm = norm_sq.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0 = r_work.unsafe_get(k, k)
    let sign = if x0 >= 0.0 { 1.0 } else { -1.0 }
    let u0 = x0 + sign * norm
    let v_len = m - k
    let v = FixedArray::make(v_len, 0.0)
    v.unsafe_set(0, 1.0)
    let mut v_norm_sq = 1.0
    for i = 1; i < v_len; i = i + 1 {
      let vi = r_work.unsafe_get(k + i, k) / u0
      v.unsafe_set(i, vi)
      v_norm_sq += vi * vi
    }
    let beta = 2.0 / v_norm_sq
    vs[k] = v
    betas.unsafe_set(k, beta)
    // Apply Householder reflector to R from the left: R[k:, k:] -= beta * v * (v^T * R[k:, k:])
    for j = k; j < n; j = j + 1 {
      let mut dot = 0.0
      for i = 0; i < v_len; i = i + 1 {
        dot += v.unsafe_get(i) * r_work.unsafe_get(k + i, j)
      }
      let scale = beta * dot
      for i = 0; i < v_len; i = i + 1 {
        r_work.unsafe_set(
          k + i,
          j,
          r_work.unsafe_get(k + i, j) - scale * v.unsafe_get(i),
        )
      }
    }
  }
  // Backward accumulation of thin Q (m x k_min) in O(m * k_min^2) flops and O(m * k_min) memory
  let q = @matrix.Matrix::zeros(m, k_min)
  for k = 0; k < k_min; k = k + 1 {
    q.unsafe_set(k, k, 1.0)
  }
  for k = k_min - 1; k >= 0; k = k - 1 {
    let beta = betas.unsafe_get(k)
    if beta == 0.0 {
      continue
    }
    let v = vs[k]
    let v_len = m - k
    for j = k; j < k_min; j = j + 1 {
      let mut dot = 0.0
      for i = 0; i < v_len; i = i + 1 {
        dot += v.unsafe_get(i) * q.unsafe_get(k + i, j)
      }
      let scale = beta * dot
      for i = 0; i < v_len; i = i + 1 {
        q.unsafe_set(k + i, j, q.unsafe_get(k + i, j) - scale * v.unsafe_get(i))
      }
    }
  }
  let r = @matrix.Matrix::zeros(k_min, n)
  for i = 0; i < k_min; i = i + 1 {
    for j = i; j < n; j = j + 1 {
      r.unsafe_set(i, j, r_work.unsafe_get(i, j))
    }
  }
  { q, r }
}

///|
/// Solves overdetermined or square `A * x ~= b` using a precomputed QR factorization.
pub fn qr_solve(
  fac : QrResult,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let m = fac.q.rows()
  let n = fac.r.cols()
  if b.length() != m {
    raise @numeric.InvalidDimension("qr_solve: RHS length mismatch")
  }
  if fac.r.rows() < n {
    raise @numeric.InvalidDimension("qr_solve: underdetermined system (use lstsq)")
  }
  // y = Q^T * b
  let y = Array::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < m; i = i + 1 {
      s += fac.q.unsafe_get(i, j) * b[i]
    }
    y[j] = s
  }
  // Back-substitute R * x = y
  let mut max_r_diag = 0.0
  for i = 0; i < n; i = i + 1 {
    let ad = fac.r.unsafe_get(i, i).abs()
    if ad > max_r_diag {
      max_r_diag = ad
    }
  }
  let r_tol = @cmp.maximum(1.0e-15 * max_r_diag, 1.0e-300)
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y[i]
    for j = i + 1; j < n; j = j + 1 {
      s -= fac.r.unsafe_get(i, j) * x[j]
    }
    let diag = fac.r.unsafe_get(i, i)
    if diag.abs() <= r_tol {
      raise @numeric.SingularMatrix("qr_solve: rank-deficient R")
    }
    x[i] = s / diag
  }
  x
}

///|
/// Symmetric eigenvalue decomposition `A = V * diag(w) * V^T` via Householder
/// tridiagonalization + implicit-shift QL (LAPACK `dsyev` algorithm).
/// Eigenvalues are returned in ascending order; columns of `eigenvectors` are unit eigenvectors.
pub fn eigh(
  a : @matrix.Matrix,
  max_sweeps? : Int = 100,
) -> EighResult raise @numeric.NumericError {
  eigh_tridiag(a, max_sweeps)
}

///|
/// General (possibly non-symmetric) eigenvalues of a real square matrix as `Array[Complex]`.
/// Uses Householder reduction to upper Hessenberg form followed by implicit double-shift Francis QR.
pub fn eig_values(
  a : @matrix.Matrix,
  max_iter? : Int = 1000,
) -> Array[@complex.Complex] raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("eig_values: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return []
  }
  if n == 1 {
    return [@complex.Complex::from_real(a.unsafe_get(0, 0))]
  }
  // Step 1: Reduce to upper Hessenberg form via Householder similarity transforms
  let h = a.copy()
  for k = 0; k < n - 2; k = k + 1 {
    let m = n - k - 1
    let mut norm_sq = 0.0
    for i = 0; i < m; i = i + 1 {
      let v = h.unsafe_get(k + 1 + i, k)
      norm_sq += v * v
    }
    let norm = norm_sq.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0 = h.unsafe_get(k + 1, k)
    let sign = if x0 >= 0.0 { 1.0 } else { -1.0 }
    let u0 = x0 + sign * norm
    let v = Array::make(m, 0.0)
    v[0] = 1.0
    let mut v_sq = 1.0
    for i = 1; i < m; i = i + 1 {
      let vi = h.unsafe_get(k + 1 + i, k) / u0
      v[i] = vi
      v_sq += vi * vi
    }
    let beta = 2.0 / v_sq
    // Left apply to H[k+1:, k:]
    for j = k; j < n; j = j + 1 {
      let mut dot = 0.0
      for i = 0; i < m; i = i + 1 {
        dot += v[i] * h.unsafe_get(k + 1 + i, j)
      }
      let sc = beta * dot
      for i = 0; i < m; i = i + 1 {
        h.unsafe_set(k + 1 + i, j, h.unsafe_get(k + 1 + i, j) - sc * v[i])
      }
    }
    // Right apply to H[:, k+1:]
    for i = 0; i < n; i = i + 1 {
      let mut dot = 0.0
      for j = 0; j < m; j = j + 1 {
        dot += h.unsafe_get(i, k + 1 + j) * v[j]
      }
      let sc = beta * dot
      for j = 0; j < m; j = j + 1 {
        h.unsafe_set(i, k + 1 + j, h.unsafe_get(i, k + 1 + j) - sc * v[j])
      }
    }
    for i = k + 2; i < n; i = i + 1 {
      h.unsafe_set(i, k, 0.0)
    }
  }
  // Step 2: Shifted Francis double-shift QR iteration
  let h_norm = h.frobenius_norm()
  let h_tiny = @cmp.maximum(@numeric.EPSILON * h_norm, 1.0e-300)
  let out : Array[@complex.Complex] = []
  let mut nn = n - 1
  let mut iter = 0
  let mut total_iter = 0
  while nn >= 0 {
    total_iter += 1
    if total_iter > max_iter * n {
      raise @numeric.NonConvergence("eig_values: QR iteration did not converge")
    }
    // Look for small subdiagonal element
    let mut l = nn
    while l > 0 {
      let s = h.unsafe_get(l - 1, l - 1).abs() + h.unsafe_get(l, l).abs()
      let thresh = if s > 0.0 { @numeric.EPSILON * s } else { h_tiny }
      if h.unsafe_get(l, l - 1).abs() <= thresh {
        h.unsafe_set(l, l - 1, 0.0)
        break
      }
      l -= 1
    }
    if l == nn {
      // Single real eigenvalue
      out.push(@complex.Complex::from_real(h.unsafe_get(nn, nn)))
      nn -= 1
      iter = 0
    } else if l == nn - 1 {
      // 2x2 block eigenvalues
      let a11 = h.unsafe_get(nn - 1, nn - 1)
      let a12 = h.unsafe_get(nn - 1, nn)
      let a21 = h.unsafe_get(nn, nn - 1)
      let a22 = h.unsafe_get(nn, nn)
      let tr = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      if disc >= 0.0 {
        let sd = disc.sqrt()
        out.push(@complex.Complex::from_real(tr + sd))
        out.push(@complex.Complex::from_real(tr - sd))
      } else {
        let sd = (-disc).sqrt()
        out.push(@complex.Complex::new(tr, sd))
        out.push(@complex.Complex::new(tr, -sd))
      }
      nn -= 2
      iter = 0
    } else {
      // Francis double shift on active block [l..nn]
      iter += 1
      let a11 = h.unsafe_get(nn - 1, nn - 1)
      let a12 = h.unsafe_get(nn - 1, nn)
      let a21 = h.unsafe_get(nn, nn - 1)
      let a22 = h.unsafe_get(nn, nn)
      let (s_shift, t_shift) = if iter == 10 || iter == 20 {
        let w = h.unsafe_get(nn, nn - 1).abs() +
          h.unsafe_get(nn - 1, nn - 2).abs()
        (1.5 * w, 0.5625 * w * w)
      } else {
        (a11 + a22, a11 * a22 - a12 * a21)
      }
      // First column of M = H^2 - s*H + t*I
      let h00 = h.unsafe_get(l, l)
      let h01 = h.unsafe_get(l, l + 1)
      let h10 = h.unsafe_get(l + 1, l)
      let h11 = h.unsafe_get(l + 1, l + 1)
      let h21 = h.unsafe_get(l + 2, l + 1)
      let mut x = h00 * h00 + h01 * h10 - s_shift * h00 + t_shift
      let mut y = h10 * (h00 + h11 - s_shift)
      let mut z = h10 * h21
      // Bulge chasing with 3x3 (and final 2x2) Householder reflectors
      for k = l; k <= nn - 1; k = k + 1 {
        let last = k == nn - 1
        let (v0, v1, v2, beta) = if last {
          let nrm = @math.hypot(x, y)
          if nrm == 0.0 {
            (0.0, 0.0, 0.0, 0.0)
          } else {
            let sgn = if x >= 0.0 { 1.0 } else { -1.0 }
            let u0 = x + sgn * nrm
            let r1 = y / u0
            (1.0, r1, 0.0, 2.0 / (1.0 + r1 * r1))
          }
        } else {
          let nrm = @math.hypot(@math.hypot(x, y), z)
          if nrm == 0.0 {
            (0.0, 0.0, 0.0, 0.0)
          } else {
            let sgn = if x >= 0.0 { 1.0 } else { -1.0 }
            let u0 = x + sgn * nrm
            let r1 = y / u0
            let r2 = z / u0
            (1.0, r1, r2, 2.0 / (1.0 + r1 * r1 + r2 * r2))
          }
        }
        if beta != 0.0 {
          let col_start = if k > l { k - 1 } else { l }
          // Left apply
          for j = col_start; j <= nn; j = j + 1 {
            let mut dot = v0 * h.unsafe_get(k, j) + v1 * h.unsafe_get(k + 1, j)
            if !last {
              dot += v2 * h.unsafe_get(k + 2, j)
            }
            let sc = beta * dot
            h.unsafe_set(k, j, h.unsafe_get(k, j) - sc * v0)
            h.unsafe_set(k + 1, j, h.unsafe_get(k + 1, j) - sc * v1)
            if !last {
              h.unsafe_set(k + 2, j, h.unsafe_get(k + 2, j) - sc * v2)
            }
          }
          // Right apply
          let row_end = @cmp.minimum(nn, k + 3)
          for i = l; i <= row_end; i = i + 1 {
            let mut dot = v0 * h.unsafe_get(i, k) + v1 * h.unsafe_get(i, k + 1)
            if !last {
              dot += v2 * h.unsafe_get(i, k + 2)
            }
            let sc = beta * dot
            h.unsafe_set(i, k, h.unsafe_get(i, k) - sc * v0)
            h.unsafe_set(i, k + 1, h.unsafe_get(i, k + 1) - sc * v1)
            if !last {
              h.unsafe_set(i, k + 2, h.unsafe_get(i, k + 2) - sc * v2)
            }
          }
        }
        if k < nn - 1 {
          x = h.unsafe_get(k + 1, k)
          y = h.unsafe_get(k + 2, k)
          z = if k + 3 <= nn { h.unsafe_get(k + 3, k) } else { 0.0 }
        }
      }
    }
  }
  out
}

///|
/// Thin Singular Value Decomposition `A = U * diag(s) * Vt` for any `m x n` matrix.
/// Uses Householder Bidiagonalization + Golub-Kahan Implicit-Shift QR (Golub-Reinsch).
/// Singular values `s` are non-negative and sorted in descending order.
pub fn svd(
  a : @matrix.Matrix,
  max_sweeps? : Int = 100,
) -> SvdResult raise @numeric.NumericError {
  if a.rows() >= a.cols() {
    svd_bidiag_tall(a, max_sweeps)
  } else {
    // Compute SVD of A^T = U_t * diag(s) * Vt_t => A = (Vt_t)^T * diag(s) * (U_t)^T
    let res = svd_bidiag_tall(a.transpose(), max_sweeps)
    { u: res.vt.transpose(), s: res.s, vt: res.u.transpose() }
  }
}

///|
/// Moore-Penrose pseudoinverse `A^+` computed via SVD.
pub fn pinv(
  a : @matrix.Matrix,
  rcond? : Double = 1.0e-12,
) -> @matrix.Matrix raise @numeric.NumericError {
  let dec = svd(a)
  let m = a.rows()
  let n = a.cols()
  let k = dec.s.length()
  let cutoff = if k > 0 { rcond * dec.s[0] } else { 0.0 }
  // A^+ = V * diag(s^+) * U^T
  // Compute out[i, j] = sum_p V[i, p] * inv_s[p] * U[j, p]
  let out = @matrix.Matrix::zeros(n, m)
  for p = 0; p < k; p = p + 1 {
    if dec.s[p] > cutoff {
      let inv_s = 1.0 / dec.s[p]
      for i = 0; i < n; i = i + 1 {
        let vip = dec.vt.unsafe_get(p, i) * inv_s
        for j = 0; j < m; j = j + 1 {
          out.unsafe_set(i, j, out.unsafe_get(i, j) + vip * dec.u.unsafe_get(j, p))
        }
      }
    }
  }
  out
}

///|
/// Minimum-norm linear least-squares solver `min ||A*x - b||_2` via SVD.
pub fn lstsq(
  a : @matrix.Matrix,
  b : Array[Double],
  rcond? : Double = 1.0e-12,
) -> LstsqResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if b.length() != m {
    raise @numeric.InvalidDimension(
      "lstsq: RHS length \{b.length()} != matrix rows \{m}",
    )
  }
  let dec = svd(a)
  let k = dec.s.length()
  let cutoff = if k > 0 { rcond * dec.s[0] } else { 0.0 }
  let mut r = 0
  let utb = Array::make(k, 0.0)
  for p = 0; p < k; p = p + 1 {
    let mut dot = 0.0
    for i = 0; i < m; i = i + 1 {
      dot += dec.u.unsafe_get(i, p) * b[i]
    }
    utb[p] = dot
    if dec.s[p] > cutoff {
      r += 1
    }
  }
  let x = Array::make(n, 0.0)
  for p = 0; p < k; p = p + 1 {
    if dec.s[p] > cutoff {
      let coeff = utb[p] / dec.s[p]
      for j = 0; j < n; j = j + 1 {
        x[j] += coeff * dec.vt.unsafe_get(p, j)
      }
    }
  }
  // Residual norm ||A*x - b||_2
  let ax = a.mat_vec(x)
  let mut res_sq = 0.0
  for i = 0; i < m; i = i + 1 {
    let diff = ax[i] - b[i]
    res_sq += diff * diff
  }
  { x, residual_norm: res_sq.sqrt(), rank: r, singular_values: dec.s }
}

///|
/// Numerical rank of a matrix via SVD singular values.
pub fn rank(
  a : @matrix.Matrix,
  rcond? : Double = 1.0e-12,
) -> Int raise @numeric.NumericError {
  let dec = svd(a)
  if dec.s.is_empty() || dec.s[0] == 0.0 {
    return 0
  }
  let cutoff = rcond * dec.s[0]
  let mut r = 0
  for sv in dec.s {
    if sv > cutoff {
      r += 1
    }
  }
  r
}

///|
/// 2-norm condition number `sigma_max / sigma_min` via SVD.
pub fn cond(a : @matrix.Matrix) -> Double raise @numeric.NumericError {
  let dec = svd(a)
  let k = dec.s.length()
  if k == 0 {
    return 0.0
  }
  let s_min = dec.s[k - 1]
  if s_min <= 0.0 {
    return 1.0 / 0.0
  }
  dec.s[0] / s_min
}

///|
/// Orthonormal basis for the right null space `{ x : A * x = 0 }` as columns of a Matrix.
pub fn null_space(
  a : @matrix.Matrix,
  rcond? : Double = 1.0e-12,
) -> @matrix.Matrix raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  // Use full V by computing SVD of padded square/tall matrix if m < n
  let work = if m >= n {
    a
  } else {
    let pad = @matrix.Matrix::zeros(n, n)
    for i = 0; i < m; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        pad.unsafe_set(i, j, a.unsafe_get(i, j))
      }
    }
    pad
  }
  let dec = svd(work)
  let s_max = if dec.s.is_empty() { 0.0 } else { dec.s[0] }
  let cutoff = rcond * @cmp.maximum(1.0, s_max)
  let null_cols : Array[Int] = []
  for j = 0; j < n; j = j + 1 {
    if dec.s[j] <= cutoff {
      null_cols.push(j)
    }
  }
  let k = null_cols.length()
  let out = @matrix.Matrix::zeros(n, k)
  for col = 0; col < k; col = col + 1 {
    let row_in_vt = null_cols[col]
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, col, dec.vt.unsafe_get(row_in_vt, i))
    }
  }
  out
}

///|
/// O(N) Thomas algorithm for a tridiagonal system:
/// `lower[i-1]*x[i-1] + diag[i]*x[i] + upper[i]*x[i+1] = rhs[i]`.
pub fn solve_tridiagonal(
  lower : Array[Double],
  diag : Array[Double],
  upper : Array[Double],
  rhs : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = diag.length()
  if rhs.length() != n || (n > 1 && (lower.length() != n - 1 || upper.length() != n - 1)) {
    raise @numeric.InvalidDimension("solve_tridiagonal: inconsistent band lengths")
  }
  if n == 0 {
    return []
  }
  if n == 1 {
    if diag[0].abs() <= 1.0e-30 {
      raise @numeric.SingularMatrix("solve_tridiagonal: zero pivot")
    }
    return [rhs[0] / diag[0]]
  }
  let c_prime = Array::make(n - 1, 0.0)
  let d_prime = Array::make(n, 0.0)
  if diag[0].abs() <= 1.0e-30 {
    raise @numeric.SingularMatrix("solve_tridiagonal: zero pivot at 0")
  }
  c_prime[0] = upper[0] / diag[0]
  d_prime[0] = rhs[0] / diag[0]
  for i = 1; i < n; i = i + 1 {
    let denom = diag[i] - lower[i - 1] * c_prime[i - 1]
    if denom.abs() <= 1.0e-30 {
      raise @numeric.SingularMatrix("solve_tridiagonal: zero pivot at \{i}")
    }
    if i < n - 1 {
      c_prime[i] = upper[i] / denom
    }
    d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom
  }
  let x = Array::make(n, 0.0)
  x[n - 1] = d_prime[n - 1]
  for i = n - 2; i >= 0; i = i - 1 {
    x[i] = d_prime[i] - c_prime[i] * x[i + 1]
  }
  x
}

///|
/// O(N) Banded LDL^T solver for symmetric positive definite pentadiagonal systems:
/// `A[i, i] = d0[i]`, `A[i, i+1] = A[i+1, i] = d1[i]` (len n-1),
/// `A[i, i+2] = A[i+2, i] = d2[i]` (len n-2).
/// Used for fast O(N) Whittaker smoothing and ALS/arPLS/airPLS baseline correction.
pub fn solve_symmetric_pentadiagonal(
  d0 : Array[Double],
  d1 : Array[Double],
  d2 : Array[Double],
  rhs : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = d0.length()
  if rhs.length() != n {
    raise @numeric.InvalidDimension("solve_symmetric_pentadiagonal: rhs mismatch")
  }
  if n == 0 {
    return []
  }
  if n == 1 {
    return [rhs[0] / d0[0]]
  }
  if n == 2 {
    return solve_tridiagonal([d1[0]], d0, [d1[0]], rhs)
  }
  if d1.length() != n - 1 || d2.length() != n - 2 {
    raise @numeric.InvalidDimension("solve_symmetric_pentadiagonal: band length mismatch")
  }
  // Factor A = L * D * L^T where L has unit diagonal and subdiagonals l1 (len n-1), l2 (len n-2)
  let dd = Array::make(n, 0.0)
  let l1 = Array::make(n - 1, 0.0)
  let l2 = Array::make(n - 2, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut v = d0[i]
    if i >= 1 {
      v -= l1[i - 1] * l1[i - 1] * dd[i - 1]
    }
    if i >= 2 {
      v -= l2[i - 2] * l2[i - 2] * dd[i - 2]
    }
    if v <= 0.0 {
      raise @numeric.NotPositiveDefinite(
        "solve_symmetric_pentadiagonal: non-positive pivot at \{i}",
      )
    }
    dd[i] = v
    if i < n - 1 {
      let mut s1 = d1[i]
      if i >= 1 {
        s1 -= l2[i - 1] * l1[i - 1] * dd[i - 1]
      }
      l1[i] = s1 / dd[i]
    }
    if i < n - 2 {
      l2[i] = d2[i] / dd[i]
    }
  }
  // Forward substitution: L * y = rhs
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = rhs[i]
    if i >= 1 {
      s -= l1[i - 1] * y[i - 1]
    }
    if i >= 2 {
      s -= l2[i - 2] * y[i - 2]
    }
    y[i] = s
  }
  // Diagonal scaling: z = D^-1 * y
  let z = Array::makei(n, fn(i) { y[i] / dd[i] })
  // Backward substitution: L^T * x = z
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = z[i]
    if i < n - 1 {
      s -= l1[i] * x[i + 1]
    }
    if i < n - 2 {
      s -= l2[i] * x[i + 2]
    }
    x[i] = s
  }
  x
}
