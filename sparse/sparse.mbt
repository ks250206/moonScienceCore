///|
/// Sparse matrix formats (COO, CSR, CSC) and Krylov iterative linear solvers
/// (Preconditioned Conjugate Gradient, BiCGSTAB, and Restarted GMRES).

///|
/// Coordinate-list (triplet) sparse matrix format for convenient incremental assembly.
#derive(Debug)
pub struct CooMatrix {
  rows : Int
  cols : Int
  row_idx : Array[Int]
  col_idx : Array[Int]
  values : Array[Double]
}

///|
pub fn CooMatrix::new(rows : Int, cols : Int) -> CooMatrix raise @numeric.NumericError {
  if rows < 0 || cols < 0 {
    raise @numeric.InvalidDimension("CooMatrix::new: negative dimensions")
  }
  { rows, cols, row_idx: [], col_idx: [], values: [] }
}

///|
pub fn CooMatrix::push(
  self : CooMatrix,
  r : Int,
  c : Int,
  v : Double,
) -> Unit raise @numeric.NumericError {
  if r < 0 || r >= self.rows || c < 0 || c >= self.cols {
    raise @numeric.BoundsError("CooMatrix::push: (\{r}, \{c}) out of bounds")
  }
  if v != 0.0 {
    self.row_idx.push(r)
    self.col_idx.push(c)
    self.values.push(v)
  }
}

///|
pub fn CooMatrix::nnz(self : CooMatrix) -> Int {
  self.values.length()
}

///|
/// Compressed Sparse Row (CSR) matrix format.
#derive(Debug)
pub struct CsrMatrix {
  rows : Int
  cols : Int
  indptr : Array[Int]
  indices : Array[Int]
  values : Array[Double]
}

///|
/// In-place insertion sort of paired `(idx, val)` slices `[lo .. hi)` (fast for sparse row degrees).
fn sort_slice_pairs(
  idxs : FixedArray[Int],
  vals : FixedArray[Double],
  lo : Int,
  hi : Int,
) -> Unit {
  for i = lo + 1; i < hi; i = i + 1 {
    let ki = idxs.unsafe_get(i)
    let kv = vals.unsafe_get(i)
    let mut j = i - 1
    while j >= lo && idxs.unsafe_get(j) > ki {
      idxs.unsafe_set(j + 1, idxs.unsafe_get(j))
      vals.unsafe_set(j + 1, vals.unsafe_get(j))
      j -= 1
    }
    idxs.unsafe_set(j + 1, ki)
    vals.unsafe_set(j + 1, kv)
  }
}

///|
/// Converts COO to CSR via 2-pass counting sort (zero per-row heap allocations),
/// summing duplicate `(row, col)` entries and sorting column indices per row.
pub fn CooMatrix::to_csr(self : CooMatrix) -> CsrMatrix {
  let m = self.rows
  let nnz = self.values.length()
  let counts = FixedArray::make(m + 1, 0)
  for k = 0; k < nnz; k = k + 1 {
    let r = self.row_idx.unsafe_get(k)
    counts.unsafe_set(r + 1, counts.unsafe_get(r + 1) + 1)
  }
  for r = 0; r < m; r = r + 1 {
    counts.unsafe_set(r + 1, counts.unsafe_get(r + 1) + counts.unsafe_get(r))
  }
  let raw_cols = FixedArray::make(nnz, 0)
  let raw_vals = FixedArray::make(nnz, 0.0)
  let cursor = counts.copy()
  for k = 0; k < nnz; k = k + 1 {
    let r = self.row_idx.unsafe_get(k)
    let pos = cursor.unsafe_get(r)
    cursor.unsafe_set(r, pos + 1)
    raw_cols.unsafe_set(pos, self.col_idx.unsafe_get(k))
    raw_vals.unsafe_set(pos, self.values.unsafe_get(k))
  }
  let indptr = Array::make(m + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  for r = 0; r < m; r = r + 1 {
    let lo = counts.unsafe_get(r)
    let hi = counts.unsafe_get(r + 1)
    if hi - lo > 1 {
      sort_slice_pairs(raw_cols, raw_vals, lo, hi)
    }
    let mut k = lo
    while k < hi {
      let col = raw_cols.unsafe_get(k)
      let mut sum = raw_vals.unsafe_get(k)
      k += 1
      while k < hi && raw_cols.unsafe_get(k) == col {
        sum += raw_vals.unsafe_get(k)
        k += 1
      }
      if sum != 0.0 {
        indices.push(col)
        values.push(sum)
      }
    }
    indptr.unsafe_set(r + 1, indices.length())
  }
  { rows: self.rows, cols: self.cols, indptr, indices, values }
}

///|
/// Compressed Sparse Column (CSC) matrix format.
#derive(Debug)
pub struct CscMatrix {
  rows : Int
  cols : Int
  indptr : Array[Int]
  indices : Array[Int]
  values : Array[Double]
}

///|
/// Converts COO to CSC via 2-pass counting sort (zero per-column heap allocations).
pub fn CooMatrix::to_csc(self : CooMatrix) -> CscMatrix {
  let n = self.cols
  let nnz = self.values.length()
  let counts = FixedArray::make(n + 1, 0)
  for k = 0; k < nnz; k = k + 1 {
    let c = self.col_idx.unsafe_get(k)
    counts.unsafe_set(c + 1, counts.unsafe_get(c + 1) + 1)
  }
  for c = 0; c < n; c = c + 1 {
    counts.unsafe_set(c + 1, counts.unsafe_get(c + 1) + counts.unsafe_get(c))
  }
  let raw_rows = FixedArray::make(nnz, 0)
  let raw_vals = FixedArray::make(nnz, 0.0)
  let cursor = counts.copy()
  for k = 0; k < nnz; k = k + 1 {
    let c = self.col_idx.unsafe_get(k)
    let pos = cursor.unsafe_get(c)
    cursor.unsafe_set(c, pos + 1)
    raw_rows.unsafe_set(pos, self.row_idx.unsafe_get(k))
    raw_vals.unsafe_set(pos, self.values.unsafe_get(k))
  }
  let indptr = Array::make(n + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  for c = 0; c < n; c = c + 1 {
    let lo = counts.unsafe_get(c)
    let hi = counts.unsafe_get(c + 1)
    if hi - lo > 1 {
      sort_slice_pairs(raw_rows, raw_vals, lo, hi)
    }
    let mut k = lo
    while k < hi {
      let row = raw_rows.unsafe_get(k)
      let mut sum = raw_vals.unsafe_get(k)
      k += 1
      while k < hi && raw_rows.unsafe_get(k) == row {
        sum += raw_vals.unsafe_get(k)
        k += 1
      }
      if sum != 0.0 {
        indices.push(row)
        values.push(sum)
      }
    }
    indptr.unsafe_set(c + 1, indices.length())
  }
  { rows: self.rows, cols: self.cols, indptr, indices, values }
}

///|
pub fn CsrMatrix::from_dense(
  a : @matrix.Matrix,
  drop_tol? : Double = 0.0,
) -> CsrMatrix {
  let m = a.rows()
  let n = a.cols()
  let indptr = Array::make(m + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let v = a.unsafe_get(i, j)
      if v.abs() > drop_tol {
        indices.push(j)
        values.push(v)
      }
    }
    indptr[i + 1] = indices.length()
  }
  { rows: m, cols: n, indptr, indices, values }
}

///|
pub fn CsrMatrix::nnz(self : CsrMatrix) -> Int {
  self.values.length()
}

///|
pub fn CsrMatrix::to_dense(
  self : CsrMatrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let out = @matrix.Matrix::zeros(self.rows, self.cols)
  for i = 0; i < self.rows; i = i + 1 {
    for k = self.indptr[i]; k < self.indptr[i + 1]; k = k + 1 {
      out.unsafe_set(i, self.indices[k], self.values[k])
    }
  }
  out
}

///|
/// Sparse matrix-vector product `y = A * x`.
pub fn CsrMatrix::mat_vec(
  self : CsrMatrix,
  x : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if x.length() != self.cols {
    raise @numeric.InvalidDimension("CsrMatrix::mat_vec: dimension mismatch")
  }
  let m = self.rows
  let indptr = self.indptr
  let indices = self.indices
  let values = self.values
  let y = Array::make(m, 0.0)
  for i = 0; i < m; i = i + 1 {
    let mut k = indptr.unsafe_get(i)
    let end = indptr.unsafe_get(i + 1)
    let mut s = 0.0
    while k + 3 < end {
      s += values.unsafe_get(k) * x.unsafe_get(indices.unsafe_get(k)) +
        values.unsafe_get(k + 1) * x.unsafe_get(indices.unsafe_get(k + 1)) +
        values.unsafe_get(k + 2) * x.unsafe_get(indices.unsafe_get(k + 2)) +
        values.unsafe_get(k + 3) * x.unsafe_get(indices.unsafe_get(k + 3))
      k += 4
    }
    while k < end {
      s += values.unsafe_get(k) * x.unsafe_get(indices.unsafe_get(k))
      k += 1
    }
    y.unsafe_set(i, s)
  }
  y
}

///|
pub fn CscMatrix::mat_vec(
  self : CscMatrix,
  x : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if x.length() != self.cols {
    raise @numeric.InvalidDimension("CscMatrix::mat_vec: dimension mismatch")
  }
  let y = Array::make(self.rows, 0.0)
  for j = 0; j < self.cols; j = j + 1 {
    let xj = x[j]
    if xj != 0.0 {
      for k = self.indptr[j]; k < self.indptr[j + 1]; k = k + 1 {
        y[self.indices[k]] += self.values[k] * xj
      }
    }
  }
  y
}

///|
/// Extracts diagonal entries of a square CSR matrix.
pub fn CsrMatrix::diag(self : CsrMatrix) -> Array[Double] {
  let n = @cmp.minimum(self.rows, self.cols)
  let d = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for k = self.indptr[i]; k < self.indptr[i + 1]; k = k + 1 {
      if self.indices[k] == i {
        d[i] = self.values[k]
        break
      }
    }
  }
  d
}

///|
/// Diagnostic result of iterative Krylov linear solvers.
#derive(Debug)
pub struct IterativeResult {
  x : Array[Double]
  residual_norm : Double
  n_iter : Int
  converged : Bool
}

///|
fn dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
fn norm2(a : Array[Double]) -> Double {
  dot(a, a).sqrt()
}

///|
/// Jacobi-preconditioned Conjugate Gradient (PCG) for symmetric positive definite `A * x = b`.
pub fn cg(
  a : CsrMatrix,
  b : Array[Double],
  x0? : Array[Double],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 2000,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n {
    raise @numeric.InvalidDimension("sparse::cg: dimension mismatch")
  }
  let x = match x0 {
    Some(v) => v.copy()
    None => Array::make(n, 0.0)
  }
  let diag = a.diag()
  let inv_m = Array::makei(n, fn(i) {
    if diag[i].abs() > 1.0e-15 { 1.0 / diag[i] } else { 1.0 }
  })
  let ax = a.mat_vec(x)
  let r = Array::makei(n, fn(i) { b[i] - ax[i] })
  let b_norm = @cmp.maximum(1.0e-30, norm2(b))
  let mut r_norm = norm2(r)
  if r_norm <= tol * b_norm {
    return { x, residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let z = Array::makei(n, fn(i) { inv_m[i] * r[i] })
  let p = z.copy()
  let mut rz = dot(r, z)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    let ap = a.mat_vec(p)
    let pap = dot(p, ap)
    if pap.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    let alpha = rz / pap
    for i = 0; i < n; i = i + 1 {
      x[i] += alpha * p[i]
      r[i] -= alpha * ap[i]
    }
    r_norm = norm2(r)
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: iter, converged: true }
    }
    for i = 0; i < n; i = i + 1 {
      z[i] = inv_m[i] * r[i]
    }
    let rz_new = dot(r, z)
    let beta = rz_new / rz
    for i = 0; i < n; i = i + 1 {
      p[i] = z[i] + beta * p[i]
    }
    rz = rz_new
  }
  { x, residual_norm: r_norm, n_iter: max_iter, converged: false }
}

///|
/// Bi-Conjugate Gradient Stabilized (BiCGSTAB) for general non-symmetric `A * x = b`.
pub fn bicgstab(
  a : CsrMatrix,
  b : Array[Double],
  x0? : Array[Double],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 2000,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n {
    raise @numeric.InvalidDimension("sparse::bicgstab: dimension mismatch")
  }
  let x = match x0 {
    Some(v) => v.copy()
    None => Array::make(n, 0.0)
  }
  let ax = a.mat_vec(x)
  let r = Array::makei(n, fn(i) { b[i] - ax[i] })
  let r_hat = r.copy()
  let b_norm = @cmp.maximum(1.0e-30, norm2(b))
  let mut r_norm = norm2(r)
  if r_norm <= tol * b_norm {
    return { x, residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let p = Array::make(n, 0.0)
  let mut v = Array::make(n, 0.0)
  let mut rho_old = 1.0
  let mut alpha = 1.0
  let mut omega = 1.0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    let rho = dot(r_hat, r)
    if rho.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    if iter == 1 {
      for i = 0; i < n; i = i + 1 {
        p[i] = r[i]
      }
    } else {
      let beta = (rho / rho_old) * (alpha / omega)
      for i = 0; i < n; i = i + 1 {
        p[i] = r[i] + beta * (p[i] - omega * v[i])
      }
    }
    v = a.mat_vec(p)
    let denom = dot(r_hat, v)
    if denom.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    alpha = rho / denom
    let s = Array::makei(n, fn(i) { r[i] - alpha * v[i] })
    let s_norm = norm2(s)
    if s_norm <= tol * b_norm {
      for i = 0; i < n; i = i + 1 {
        x[i] += alpha * p[i]
      }
      return { x, residual_norm: s_norm, n_iter: iter, converged: true }
    }
    let t = a.mat_vec(s)
    let tt = dot(t, t)
    omega = if tt > 1.0e-30 { dot(t, s) / tt } else { 0.0 }
    for i = 0; i < n; i = i + 1 {
      x[i] += alpha * p[i] + omega * s[i]
      r[i] = s[i] - omega * t[i]
    }
    r_norm = norm2(r)
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: iter, converged: true }
    }
    if omega.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    rho_old = rho
  }
  { x, residual_norm: r_norm, n_iter: max_iter, converged: false }
}

///|
/// Restarted GMRES(m) with Modified Gram-Schmidt Arnoldi and Givens least-squares rotations.
pub fn gmres(
  a : CsrMatrix,
  b : Array[Double],
  x0? : Array[Double],
  restart? : Int = 30,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n {
    raise @numeric.InvalidDimension("sparse::gmres: dimension mismatch")
  }
  let m = @cmp.minimum(restart, n)
  let x = match x0 {
    Some(v) => v.copy()
    None => Array::make(n, 0.0)
  }
  let b_norm = @cmp.maximum(1.0e-30, norm2(b))
  let mut total_iter = 0
  let mut r_norm = 0.0
  while total_iter < max_iter {
    let ax = a.mat_vec(x)
    let r = Array::makei(n, fn(i) { b[i] - ax[i] })
    r_norm = norm2(r)
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
    // Arnoldi basis V[0..m], upper Hessenberg H[(m+1) x m], Givens cs/sn, RHS g
    let v_basis : Array[Array[Double]] = [r.map(fn(v) { v / r_norm })]
    let h = Array::makei(m + 1, fn(_) { Array::make(m, 0.0) })
    let cs = Array::make(m, 0.0)
    let sn = Array::make(m, 0.0)
    let g = Array::make(m + 1, 0.0)
    g[0] = r_norm
    let mut k_done = 0
    for j = 0; j < m; j = j + 1 {
      total_iter += 1
      let w = a.mat_vec(v_basis[j])
      for i = 0; i <= j; i = i + 1 {
        let hij = dot(w, v_basis[i])
        h[i][j] = hij
        for idx = 0; idx < n; idx = idx + 1 {
          w[idx] -= hij * v_basis[i][idx]
        }
      }
      let h_next = norm2(w)
      h[j + 1][j] = h_next
      if h_next > 1.0e-15 {
        v_basis.push(w.map(fn(v) { v / h_next }))
      } else {
        v_basis.push(Array::make(n, 0.0))
      }
      // Apply previous Givens rotations to column j of H
      for i = 0; i < j; i = i + 1 {
        let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j]
        h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j]
        h[i][j] = tmp
      }
      // New Givens rotation to eliminate h[j+1][j]
      let denom = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt()
      if denom > 1.0e-30 {
        cs[j] = h[j][j] / denom
        sn[j] = h[j + 1][j] / denom
      } else {
        cs[j] = 1.0
        sn[j] = 0.0
      }
      h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j]
      h[j + 1][j] = 0.0
      let g_next = -sn[j] * g[j]
      g[j] = cs[j] * g[j]
      g[j + 1] = g_next
      k_done = j + 1
      r_norm = g[j + 1].abs()
      if r_norm <= tol * b_norm || total_iter >= max_iter {
        break
      }
    }
    // Back-substitute upper triangular H[0..k_done, 0..k_done] * y = g[0..k_done]
    let y = Array::make(k_done, 0.0)
    for i = k_done - 1; i >= 0; i = i - 1 {
      let mut s = g[i]
      for j = i + 1; j < k_done; j = j + 1 {
        s -= h[i][j] * y[j]
      }
      y[i] = if h[i][i].abs() > 1.0e-30 { s / h[i][i] } else { 0.0 }
    }
    for j = 0; j < k_done; j = j + 1 {
      for idx = 0; idx < n; idx = idx + 1 {
        x[idx] += y[j] * v_basis[j][idx]
      }
    }
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
  }
  { x, residual_norm: r_norm, n_iter: total_iter, converged: false }
}

///|
/// Sparse transpose of a CSR matrix returning a new CSR matrix.
pub fn CsrMatrix::transpose(self : CsrMatrix) -> CsrMatrix raise @numeric.NumericError {
  let coo = CooMatrix::new(self.cols, self.rows)
  for r = 0; r < self.rows; r = r + 1 {
    for k = self.indptr[r]; k < self.indptr[r + 1]; k = k + 1 {
      coo.push(self.indices[k], r, self.values[k])
    }
  }
  coo.to_csr()
}

///|
/// Sparse linear combination `alpha * self + beta * other` in CSR format.
pub fn CsrMatrix::add_scaled(
  self : CsrMatrix,
  other : CsrMatrix,
  alpha? : Double = 1.0,
  beta? : Double = 1.0,
) -> CsrMatrix raise @numeric.NumericError {
  if self.rows != other.rows || self.cols != other.cols {
    raise @numeric.InvalidDimension("CsrMatrix::add_scaled: shape mismatch")
  }
  let coo = CooMatrix::new(self.rows, self.cols)
  for r = 0; r < self.rows; r = r + 1 {
    for k = self.indptr[r]; k < self.indptr[r + 1]; k = k + 1 {
      coo.push(r, self.indices[k], alpha * self.values[k])
    }
    for k = other.indptr[r]; k < other.indptr[r + 1]; k = k + 1 {
      coo.push(r, other.indices[k], beta * other.values[k])
    }
  }
  coo.to_csr()
}

///|
/// Sparse matrix-matrix product (SpGEMM) `self * other` in CSR format.
pub fn CsrMatrix::mat_mul(
  self : CsrMatrix,
  other : CsrMatrix,
) -> CsrMatrix raise @numeric.NumericError {
  if self.cols != other.rows {
    raise @numeric.InvalidDimension("CsrMatrix::mat_mul: inner dimension mismatch")
  }
  let coo = CooMatrix::new(self.rows, other.cols)
  for i = 0; i < self.rows; i = i + 1 {
    for ka = self.indptr[i]; ka < self.indptr[i + 1]; ka = ka + 1 {
      let k = self.indices[ka]
      let aik = self.values[ka]
      for kb = other.indptr[k]; kb < other.indptr[k + 1]; kb = kb + 1 {
        coo.push(i, other.indices[kb], aik * other.values[kb])
      }
    }
  }
  coo.to_csr()
}

///|
/// Zero-fill Incomplete LU factorization `ILU(0)` preconditioner preserving the sparsity pattern of `A`.
#derive(Debug)
pub struct Ilu0Preconditioner {
  n : Int
  indptr : Array[Int]
  indices : Array[Int]
  lu_vals : Array[Double]
  diag_pos : Array[Int]
}

///|
/// Computes the `ILU(0)` incomplete LU factorization of a square CSR matrix `a`.
pub fn ilu0(a : CsrMatrix) -> Ilu0Preconditioner raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse::ilu0: matrix must be square")
  }
  let lu_vals = a.values.copy()
  let diag_pos = Array::make(n, -1)
  for i = 0; i < n; i = i + 1 {
    for p = a.indptr[i]; p < a.indptr[i + 1]; p = p + 1 {
      if a.indices[p] == i {
        diag_pos[i] = p
        break
      }
    }
    if diag_pos[i] < 0 {
      raise @numeric.SingularMatrix("sparse::ilu0: missing diagonal entry at row \{i}")
    }
  }
  // IKJ variant of ILU(0)
  for i = 1; i < n; i = i + 1 {
    let row_start = a.indptr[i]
    let row_end = a.indptr[i + 1]
    for p = row_start; p < row_end; p = p + 1 {
      let k = a.indices[p]
      if k >= i {
        break
      }
      let u_kk = lu_vals[diag_pos[k]]
      if u_kk.abs() <= 1.0e-15 {
        raise @numeric.SingularMatrix("sparse::ilu0: zero pivot at row \{k}")
      }
      let l_ik = lu_vals[p] / u_kk
      lu_vals[p] = l_ik
      // Update entries j > k in row i that also exist in row k (sorted indices -> two-pointer merge)
      let mut pi = p + 1
      let mut pk = diag_pos[k] + 1
      let k_end = a.indptr[k + 1]
      while pi < row_end && pk < k_end {
        let ji = a.indices[pi]
        let jk = a.indices[pk]
        if ji == jk {
          lu_vals[pi] -= l_ik * lu_vals[pk]
          pi += 1
          pk += 1
        } else if ji < jk {
          pi += 1
        } else {
          pk += 1
        }
      }
    }
  }
  { n, indptr: a.indptr.copy(), indices: a.indices.copy(), lu_vals, diag_pos }
}

///|
/// Applies the ILU(0) preconditioner `M^-1 * r = U^-1 * L^-1 * r`.
pub fn Ilu0Preconditioner::apply(
  self : Ilu0Preconditioner,
  r : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if r.length() != self.n {
    raise @numeric.InvalidDimension("Ilu0Preconditioner::apply: length mismatch")
  }
  let n = self.n
  let y = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = r[i]
    for p = self.indptr[i]; p < self.diag_pos[i]; p = p + 1 {
      s -= self.lu_vals[p] * y[self.indices[p]]
    }
    y[i] = s
  }
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y[i]
    for p = self.diag_pos[i] + 1; p < self.indptr[i + 1]; p = p + 1 {
      s -= self.lu_vals[p] * x[self.indices[p]]
    }
    x[i] = s / self.lu_vals[self.diag_pos[i]]
  }
  x
}

///|
/// Right-preconditioned ILU(0)-BiCGSTAB for ill-conditioned non-symmetric sparse systems.
pub fn bicgstab_ilu(
  a : CsrMatrix,
  b : Array[Double],
  x0? : Array[Double],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 1000,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n {
    raise @numeric.InvalidDimension("sparse::bicgstab_ilu: dimension mismatch")
  }
  let precond = ilu0(a)
  let x = match x0 {
    Some(v) => v.copy()
    None => Array::make(n, 0.0)
  }
  let ax = a.mat_vec(x)
  let r = Array::makei(n, fn(i) { b[i] - ax[i] })
  let r_hat = r.copy()
  let b_norm = @cmp.maximum(1.0e-30, norm2(b))
  let mut r_norm = norm2(r)
  if r_norm <= tol * b_norm {
    return { x, residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let p = Array::make(n, 0.0)
  let mut v = Array::make(n, 0.0)
  let mut rho_old = 1.0
  let mut alpha = 1.0
  let mut omega = 1.0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    let rho = dot(r_hat, r)
    if rho.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    if iter == 1 {
      for i = 0; i < n; i = i + 1 {
        p[i] = r[i]
      }
    } else {
      let beta = (rho / rho_old) * (alpha / omega)
      for i = 0; i < n; i = i + 1 {
        p[i] = r[i] + beta * (p[i] - omega * v[i])
      }
    }
    let y = precond.apply(p)
    v = a.mat_vec(y)
    let denom = dot(r_hat, v)
    if denom.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    alpha = rho / denom
    let s = Array::makei(n, fn(i) { r[i] - alpha * v[i] })
    let s_norm = norm2(s)
    if s_norm <= tol * b_norm {
      for i = 0; i < n; i = i + 1 {
        x[i] += alpha * y[i]
      }
      return { x, residual_norm: s_norm, n_iter: iter, converged: true }
    }
    let z = precond.apply(s)
    let t = a.mat_vec(z)
    let tt = dot(t, t)
    omega = if tt > 1.0e-30 { dot(t, s) / tt } else { 0.0 }
    for i = 0; i < n; i = i + 1 {
      x[i] += alpha * y[i] + omega * z[i]
      r[i] = s[i] - omega * t[i]
    }
    r_norm = norm2(r)
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: iter, converged: true }
    }
    if omega.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    rho_old = rho
  }
  { x, residual_norm: r_norm, n_iter: max_iter, converged: false }
}
