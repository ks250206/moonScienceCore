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
/// Hybrid quicksort / insertion sort of paired `(idx, val)` slices `[lo .. hi)`.
/// Uses insertion sort for `hi - lo <= 32` and median-of-three quicksort otherwise.
fn sort_slice_pairs(
  idxs : FixedArray[Int],
  vals : FixedArray[Double],
  lo_init : Int,
  hi_init : Int,
) -> Unit {
  let mut lo = lo_init
  let mut hi = hi_init
  while hi - lo > 32 {
    let mid = lo + ((hi - lo) >> 1)
    let last = hi - 1
    // Median-of-three pivot selection
    if idxs.unsafe_get(mid) < idxs.unsafe_get(lo) {
      let ti = idxs.unsafe_get(lo)
      idxs.unsafe_set(lo, idxs.unsafe_get(mid))
      idxs.unsafe_set(mid, ti)
      let tv = vals.unsafe_get(lo)
      vals.unsafe_set(lo, vals.unsafe_get(mid))
      vals.unsafe_set(mid, tv)
    }
    if idxs.unsafe_get(last) < idxs.unsafe_get(lo) {
      let ti = idxs.unsafe_get(lo)
      idxs.unsafe_set(lo, idxs.unsafe_get(last))
      idxs.unsafe_set(last, ti)
      let tv = vals.unsafe_get(lo)
      vals.unsafe_set(lo, vals.unsafe_get(last))
      vals.unsafe_set(last, tv)
    }
    if idxs.unsafe_get(last) < idxs.unsafe_get(mid) {
      let ti = idxs.unsafe_get(mid)
      idxs.unsafe_set(mid, idxs.unsafe_get(last))
      idxs.unsafe_set(last, ti)
      let tv = vals.unsafe_get(mid)
      vals.unsafe_set(mid, vals.unsafe_get(last))
      vals.unsafe_set(last, tv)
    }
    let pivot = idxs.unsafe_get(mid)
    let mut i = lo
    let mut j = last
    while true {
      while idxs.unsafe_get(i) < pivot {
        i += 1
      }
      while idxs.unsafe_get(j) > pivot {
        j -= 1
      }
      if i >= j {
        break
      }
      let ti = idxs.unsafe_get(i)
      idxs.unsafe_set(i, idxs.unsafe_get(j))
      idxs.unsafe_set(j, ti)
      let tv = vals.unsafe_get(i)
      vals.unsafe_set(i, vals.unsafe_get(j))
      vals.unsafe_set(j, tv)
      i += 1
      j -= 1
    }
    // Recurse on smaller partition, loop on larger for O(log n) stack depth
    let left_len = j + 1 - lo
    let right_len = hi - (j + 1)
    if left_len < right_len {
      if left_len > 1 {
        sort_slice_pairs(idxs, vals, lo, j + 1)
      }
      lo = j + 1
    } else {
      if right_len > 1 {
        sort_slice_pairs(idxs, vals, j + 1, hi)
      }
      hi = j + 1
    }
  }
  // Insertion sort for small subarrays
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
/// Hybrid quicksort / insertion sort of `FixedArray[Int]` slice `[lo .. hi)`.
fn sort_slice_ints(
  idxs : FixedArray[Int],
  lo_init : Int,
  hi_init : Int,
) -> Unit {
  let mut lo = lo_init
  let mut hi = hi_init
  while hi - lo > 32 {
    let mid = lo + ((hi - lo) >> 1)
    let last = hi - 1
    if idxs.unsafe_get(mid) < idxs.unsafe_get(lo) {
      let t = idxs.unsafe_get(lo)
      idxs.unsafe_set(lo, idxs.unsafe_get(mid))
      idxs.unsafe_set(mid, t)
    }
    if idxs.unsafe_get(last) < idxs.unsafe_get(lo) {
      let t = idxs.unsafe_get(lo)
      idxs.unsafe_set(lo, idxs.unsafe_get(last))
      idxs.unsafe_set(last, t)
    }
    if idxs.unsafe_get(last) < idxs.unsafe_get(mid) {
      let t = idxs.unsafe_get(mid)
      idxs.unsafe_set(mid, idxs.unsafe_get(last))
      idxs.unsafe_set(last, t)
    }
    let pivot = idxs.unsafe_get(mid)
    let mut i = lo
    let mut j = last
    while true {
      while idxs.unsafe_get(i) < pivot {
        i += 1
      }
      while idxs.unsafe_get(j) > pivot {
        j -= 1
      }
      if i >= j {
        break
      }
      let t = idxs.unsafe_get(i)
      idxs.unsafe_set(i, idxs.unsafe_get(j))
      idxs.unsafe_set(j, t)
      i += 1
      j -= 1
    }
    let left_len = j + 1 - lo
    let right_len = hi - (j + 1)
    if left_len < right_len {
      if left_len > 1 {
        sort_slice_ints(idxs, lo, j + 1)
      }
      lo = j + 1
    } else {
      if right_len > 1 {
        sort_slice_ints(idxs, j + 1, hi)
      }
      hi = j + 1
    }
  }
  for i = lo + 1; i < hi; i = i + 1 {
    let ki = idxs.unsafe_get(i)
    let mut j = i - 1
    while j >= lo && idxs.unsafe_get(j) > ki {
      idxs.unsafe_set(j + 1, idxs.unsafe_get(j))
      j -= 1
    }
    idxs.unsafe_set(j + 1, ki)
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
    indptr.unsafe_set(i + 1, indices.length())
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
    for k = self.indptr.unsafe_get(i); k < self.indptr.unsafe_get(i + 1); k = k + 1 {
      out.unsafe_set(i, self.indices.unsafe_get(k), self.values.unsafe_get(k))
    }
  }
  out
}

///|
/// Zero-allocation sparse matrix-vector product `y = A * x` on `FixedArray[Double]` workspaces.
pub fn CsrMatrix::mat_vec_into(
  self : CsrMatrix,
  x : FixedArray[Double],
  y : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let m = self.rows
  if x.length() < self.cols || y.length() < m {
    raise @numeric.InvalidDimension("CsrMatrix::mat_vec_into: workspace buffer too small")
  }
  let indptr = self.indptr
  let indices = self.indices
  let values = self.values
  for i = 0; i < m; i = i + 1 {
    let start = indptr.unsafe_get(i)
    let end = indptr.unsafe_get(i + 1)
    let mut s = 0.0
    for k = start; k < end; k = k + 1 {
      s += values.unsafe_get(k) * x.unsafe_get(indices.unsafe_get(k))
    }
    y.unsafe_set(i, s)
  }
}

///|
/// Zero-allocation sparse matrix-vector product `y = A * x[x_off .. x_off + cols]`
/// on flat `FixedArray[Double]` workspaces.
fn csr_mat_vec_slice_into(
  a : CsrMatrix,
  x : FixedArray[Double],
  x_off : Int,
  y : FixedArray[Double],
) -> Unit {
  let m = a.rows
  let indptr = a.indptr
  let indices = a.indices
  let values = a.values
  for i = 0; i < m; i = i + 1 {
    let mut k = indptr.unsafe_get(i)
    let end = indptr.unsafe_get(i + 1)
    let mut s = 0.0
    while k + 3 < end {
      s += values.unsafe_get(k) * x.unsafe_get(x_off + indices.unsafe_get(k)) +
        values.unsafe_get(k + 1) * x.unsafe_get(x_off + indices.unsafe_get(k + 1)) +
        values.unsafe_get(k + 2) * x.unsafe_get(x_off + indices.unsafe_get(k + 2)) +
        values.unsafe_get(k + 3) * x.unsafe_get(x_off + indices.unsafe_get(k + 3))
      k += 4
    }
    while k < end {
      s += values.unsafe_get(k) * x.unsafe_get(x_off + indices.unsafe_get(k))
      k += 1
    }
    y.unsafe_set(i, s)
  }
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
    let start = indptr.unsafe_get(i)
    let end = indptr.unsafe_get(i + 1)
    let mut s = 0.0
    for k = start; k < end; k = k + 1 {
      s += values.unsafe_get(k) * x.unsafe_get(indices.unsafe_get(k))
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
  let indptr = self.indptr
  let indices = self.indices
  let values = self.values
  for j = 0; j < self.cols; j = j + 1 {
    let xj = x.unsafe_get(j)
    if xj != 0.0 {
      let mut k = indptr.unsafe_get(j)
      let end = indptr.unsafe_get(j + 1)
      while k < end {
        let r = indices.unsafe_get(k)
        y.unsafe_set(r, y.unsafe_get(r) + values.unsafe_get(k) * xj)
        k += 1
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
  let indptr = self.indptr
  let indices = self.indices
  let values = self.values
  for i = 0; i < n; i = i + 1 {
    let end = indptr.unsafe_get(i + 1)
    for k = indptr.unsafe_get(i); k < end; k = k + 1 {
      let c = indices.unsafe_get(k)
      if c >= i {
        if c == i {
          d.unsafe_set(i, values.unsafe_get(k))
        }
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
fn to_fixed_double(a : Array[Double]) -> FixedArray[Double] {
  let n = a.length()
  let out = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, a.unsafe_get(i))
  }
  out
}

///|
fn from_fixed_double(a : FixedArray[Double], n : Int) -> Array[Double] {
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, a.unsafe_get(i))
  }
  out
}

///|
/// 4-way unrolled inner product on `FixedArray[Double]`.
fn dot_fixed(a : FixedArray[Double], b : FixedArray[Double], n : Int) -> Double {
  let mut s0 = 0.0
  let mut s1 = 0.0
  let mut s2 = 0.0
  let mut s3 = 0.0
  let mut i = 0
  while i + 3 < n {
    s0 += a.unsafe_get(i) * b.unsafe_get(i)
    s1 += a.unsafe_get(i + 1) * b.unsafe_get(i + 1)
    s2 += a.unsafe_get(i + 2) * b.unsafe_get(i + 2)
    s3 += a.unsafe_get(i + 3) * b.unsafe_get(i + 3)
    i += 4
  }
  let mut s = (s0 + s1) + (s2 + s3)
  while i < n {
    s += a.unsafe_get(i) * b.unsafe_get(i)
    i += 1
  }
  s
}

///|
fn norm2_fixed(a : FixedArray[Double], n : Int) -> Double {
  dot_fixed(a, a, n).sqrt()
}

///|
/// 4-way unrolled inner product between `a[0..n]` and `b[b_off..b_off+n]`.
fn dot_slice(
  a : FixedArray[Double],
  b : FixedArray[Double],
  b_off : Int,
  n : Int,
) -> Double {
  let mut s0 = 0.0
  let mut s1 = 0.0
  let mut s2 = 0.0
  let mut s3 = 0.0
  let mut i = 0
  while i + 3 < n {
    s0 += a.unsafe_get(i) * b.unsafe_get(b_off + i)
    s1 += a.unsafe_get(i + 1) * b.unsafe_get(b_off + i + 1)
    s2 += a.unsafe_get(i + 2) * b.unsafe_get(b_off + i + 2)
    s3 += a.unsafe_get(i + 3) * b.unsafe_get(b_off + i + 3)
    i += 4
  }
  let mut s = (s0 + s1) + (s2 + s3)
  while i < n {
    s += a.unsafe_get(i) * b.unsafe_get(b_off + i)
    i += 1
  }
  s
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
    Some(v) => to_fixed_double(v)
    None => FixedArray::make(n, 0.0)
  }
  let b_buf = to_fixed_double(b)
  let inv_m = FixedArray::make(n, 1.0)
  let indptr = a.indptr
  let indices = a.indices
  let values = a.values
  for i = 0; i < n; i = i + 1 {
    let end = indptr.unsafe_get(i + 1)
    for k = indptr.unsafe_get(i); k < end; k = k + 1 {
      let c = indices.unsafe_get(k)
      if c >= i {
        if c == i {
          let d = values.unsafe_get(k)
          if d.abs() > 1.0e-15 {
            inv_m.unsafe_set(i, 1.0 / d)
          }
        }
        break
      }
    }
  }
  let r = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let p = FixedArray::make(n, 0.0)
  let ap = FixedArray::make(n, 0.0)
  a.mat_vec_into(x, ap)
  let mut r_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let ri = b_buf.unsafe_get(i) - ap.unsafe_get(i)
    r.unsafe_set(i, ri)
    r_sq += ri * ri
  }
  let b_norm = @cmp.maximum(1.0e-30, norm2_fixed(b_buf, n))
  let tol_b = tol * b_norm
  let mut r_norm = r_sq.sqrt()
  if r_norm <= tol_b {
    return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let mut rz = 0.0
  for i = 0; i < n; i = i + 1 {
    let ri = r.unsafe_get(i)
    let zi = inv_m.unsafe_get(i) * ri
    z.unsafe_set(i, zi)
    p.unsafe_set(i, zi)
    rz += ri * zi
  }
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    a.mat_vec_into(p, ap)
    let pap = dot_fixed(p, ap, n)
    if pap.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    let alpha = rz / pap
    let mut r_sq_new = 0.0
    for i = 0; i < n; i = i + 1 {
      x.unsafe_set(i, x.unsafe_get(i) + alpha * p.unsafe_get(i))
      let ri = r.unsafe_get(i) - alpha * ap.unsafe_get(i)
      r.unsafe_set(i, ri)
      r_sq_new += ri * ri
    }
    r_norm = r_sq_new.sqrt()
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: true }
    }
    let mut rz_new = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = r.unsafe_get(i)
      let zi = inv_m.unsafe_get(i) * ri
      z.unsafe_set(i, zi)
      rz_new += ri * zi
    }
    let beta = rz_new / rz
    for i = 0; i < n; i = i + 1 {
      p.unsafe_set(i, z.unsafe_get(i) + beta * p.unsafe_get(i))
    }
    rz = rz_new
  }
  { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: max_iter, converged: false }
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
    Some(v) => to_fixed_double(v)
    None => FixedArray::make(n, 0.0)
  }
  let b_buf = to_fixed_double(b)
  let r = FixedArray::make(n, 0.0)
  let r_hat = FixedArray::make(n, 0.0)
  let p = FixedArray::make(n, 0.0)
  let v = FixedArray::make(n, 0.0)
  let s = FixedArray::make(n, 0.0)
  let t = FixedArray::make(n, 0.0)
  a.mat_vec_into(x, v)
  let mut r_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let ri = b_buf.unsafe_get(i) - v.unsafe_get(i)
    r.unsafe_set(i, ri)
    r_hat.unsafe_set(i, ri)
    r_sq += ri * ri
  }
  let b_norm = @cmp.maximum(1.0e-30, norm2_fixed(b_buf, n))
  let tol_b = tol * b_norm
  let mut r_norm = r_sq.sqrt()
  if r_norm <= tol_b {
    return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let mut rho_old = 1.0
  let mut alpha = 1.0
  let mut omega = 1.0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    let rho = dot_fixed(r_hat, r, n)
    if rho.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    if iter == 1 {
      for i = 0; i < n; i = i + 1 {
        p.unsafe_set(i, r.unsafe_get(i))
      }
    } else {
      let beta = (rho / rho_old) * (alpha / omega)
      for i = 0; i < n; i = i + 1 {
        p.unsafe_set(
          i,
          r.unsafe_get(i) + beta * (p.unsafe_get(i) - omega * v.unsafe_get(i)),
        )
      }
    }
    a.mat_vec_into(p, v)
    let denom = dot_fixed(r_hat, v, n)
    if denom.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    alpha = rho / denom
    let mut s_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = r.unsafe_get(i) - alpha * v.unsafe_get(i)
      s.unsafe_set(i, si)
      s_sq += si * si
    }
    let s_norm = s_sq.sqrt()
    if s_norm <= tol_b {
      for i = 0; i < n; i = i + 1 {
        x.unsafe_set(i, x.unsafe_get(i) + alpha * p.unsafe_get(i))
      }
      return { x: from_fixed_double(x, n), residual_norm: s_norm, n_iter: iter, converged: true }
    }
    a.mat_vec_into(s, t)
    let mut tt = 0.0
    let mut ts = 0.0
    for i = 0; i < n; i = i + 1 {
      let ti = t.unsafe_get(i)
      tt += ti * ti
      ts += ti * s.unsafe_get(i)
    }
    omega = if tt > 1.0e-30 { ts / tt } else { 0.0 }
    let mut r_sq_new = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = s.unsafe_get(i)
      x.unsafe_set(i, x.unsafe_get(i) + alpha * p.unsafe_get(i) + omega * si)
      let ri = si - omega * t.unsafe_get(i)
      r.unsafe_set(i, ri)
      r_sq_new += ri * ri
    }
    r_norm = r_sq_new.sqrt()
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: true }
    }
    if omega.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    rho_old = rho
  }
  { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: max_iter, converged: false }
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
    Some(v) => to_fixed_double(v)
    None => FixedArray::make(n, 0.0)
  }
  let b_buf = to_fixed_double(b)
  let b_norm = @cmp.maximum(1.0e-30, norm2_fixed(b_buf, n))
  let tol_b = tol * b_norm
  // Reusable flat workspaces across all restarts
  let v_buf = FixedArray::make((m + 1) * n, 0.0)
  let h_buf = FixedArray::make((m + 1) * m, 0.0)
  let cs = FixedArray::make(m, 0.0)
  let sn = FixedArray::make(m, 0.0)
  let g = FixedArray::make(m + 1, 0.0)
  let y_sol = FixedArray::make(m, 0.0)
  let w = FixedArray::make(n, 0.0)
  let mut total_iter = 0
  let mut r_norm = 0.0
  while total_iter < max_iter {
    a.mat_vec_into(x, w)
    let mut r_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = b_buf.unsafe_get(i) - w.unsafe_get(i)
      w.unsafe_set(i, ri)
      r_sq += ri * ri
    }
    r_norm = r_sq.sqrt()
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
    let inv_r = 1.0 / r_norm
    for i = 0; i < n; i = i + 1 {
      v_buf.unsafe_set(i, w.unsafe_get(i) * inv_r)
    }
    g.unsafe_set(0, r_norm)
    for i = 1; i <= m; i = i + 1 {
      g.unsafe_set(i, 0.0)
    }
    let mut k_done = 0
    for j = 0; j < m; j = j + 1 {
      total_iter += 1
      csr_mat_vec_slice_into(a, v_buf, j * n, w)
      for i = 0; i <= j; i = i + 1 {
        let vi_off = i * n
        let hij = dot_slice(w, v_buf, vi_off, n)
        h_buf.unsafe_set(i * m + j, hij)
        for idx = 0; idx < n; idx = idx + 1 {
          w.unsafe_set(idx, w.unsafe_get(idx) - hij * v_buf.unsafe_get(vi_off + idx))
        }
      }
      let h_next = norm2_fixed(w, n)
      h_buf.unsafe_set((j + 1) * m + j, h_next)
      let v_next_off = (j + 1) * n
      if h_next > 1.0e-15 {
        let inv_h = 1.0 / h_next
        for idx = 0; idx < n; idx = idx + 1 {
          v_buf.unsafe_set(v_next_off + idx, w.unsafe_get(idx) * inv_h)
        }
      } else {
        for idx = 0; idx < n; idx = idx + 1 {
          v_buf.unsafe_set(v_next_off + idx, 0.0)
        }
      }
      // Apply previous Givens rotations to column j of H
      for i = 0; i < j; i = i + 1 {
        let p0 = i * m + j
        let p1 = (i + 1) * m + j
        let hi0 = h_buf.unsafe_get(p0)
        let hi1 = h_buf.unsafe_get(p1)
        let csi = cs.unsafe_get(i)
        let sni = sn.unsafe_get(i)
        h_buf.unsafe_set(p0, csi * hi0 + sni * hi1)
        h_buf.unsafe_set(p1, -sni * hi0 + csi * hi1)
      }
      let pj0 = j * m + j
      let pj1 = (j + 1) * m + j
      let hjj = h_buf.unsafe_get(pj0)
      let hj1 = h_buf.unsafe_get(pj1)
      let denom = (hjj * hjj + hj1 * hj1).sqrt()
      let (csj, snj) = if denom > 1.0e-30 {
        (hjj / denom, hj1 / denom)
      } else {
        (1.0, 0.0)
      }
      cs.unsafe_set(j, csj)
      sn.unsafe_set(j, snj)
      h_buf.unsafe_set(pj0, csj * hjj + snj * hj1)
      h_buf.unsafe_set(pj1, 0.0)
      let gj = g.unsafe_get(j)
      g.unsafe_set(j, csj * gj)
      g.unsafe_set(j + 1, -snj * gj)
      k_done = j + 1
      r_norm = g.unsafe_get(j + 1).abs()
      if r_norm <= tol_b || total_iter >= max_iter {
        break
      }
    }
    // Back-substitute upper triangular H[0..k_done, 0..k_done] * y = g[0..k_done]
    for i = k_done - 1; i >= 0; i = i - 1 {
      let mut s = g.unsafe_get(i)
      let row_off = i * m
      for j = i + 1; j < k_done; j = j + 1 {
        s -= h_buf.unsafe_get(row_off + j) * y_sol.unsafe_get(j)
      }
      let hii = h_buf.unsafe_get(row_off + i)
      y_sol.unsafe_set(i, if hii.abs() > 1.0e-30 { s / hii } else { 0.0 })
    }
    for j = 0; j < k_done; j = j + 1 {
      let yj = y_sol.unsafe_get(j)
      let vj_off = j * n
      for idx = 0; idx < n; idx = idx + 1 {
        x.unsafe_set(idx, x.unsafe_get(idx) + yj * v_buf.unsafe_get(vj_off + idx))
      }
    }
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
  }
  { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: total_iter, converged: false }
}

///|
/// Direct 2-pass O(m + n + nnz) counting scatter transpose of CSR -> (indptr, indices, values).
/// Produces automatically sorted indices with zero COO intermediate and zero sorting.
fn csr_transpose_raw(
  a : CsrMatrix,
) -> (Array[Int], Array[Int], Array[Double]) {
  let m = a.rows
  let n = a.cols
  let indptr_a = a.indptr
  let indices_a = a.indices
  let values_a = a.values
  let counts = FixedArray::make(n + 1, 0)
  for r = 0; r < m; r = r + 1 {
    let end = indptr_a.unsafe_get(r + 1)
    for k = indptr_a.unsafe_get(r); k < end; k = k + 1 {
      if values_a.unsafe_get(k) != 0.0 {
        let c = indices_a.unsafe_get(k)
        counts.unsafe_set(c + 1, counts.unsafe_get(c + 1) + 1)
      }
    }
  }
  for c = 0; c < n; c = c + 1 {
    counts.unsafe_set(c + 1, counts.unsafe_get(c + 1) + counts.unsafe_get(c))
  }
  let total_nnz = counts.unsafe_get(n)
  let out_indptr = Array::make(n + 1, 0)
  for c = 0; c <= n; c = c + 1 {
    out_indptr.unsafe_set(c, counts.unsafe_get(c))
  }
  let out_indices = Array::make(total_nnz, 0)
  let out_values = Array::make(total_nnz, 0.0)
  let cursor = counts
  for r = 0; r < m; r = r + 1 {
    let end = indptr_a.unsafe_get(r + 1)
    for k = indptr_a.unsafe_get(r); k < end; k = k + 1 {
      let v = values_a.unsafe_get(k)
      if v != 0.0 {
        let c = indices_a.unsafe_get(k)
        let pos = cursor.unsafe_get(c)
        cursor.unsafe_set(c, pos + 1)
        out_indices.unsafe_set(pos, r)
        out_values.unsafe_set(pos, v)
      }
    }
  }
  (out_indptr, out_indices, out_values)
}

///|
/// Sparse transpose of a CSR matrix returning a new CSR matrix in O(m + n + nnz).
pub fn CsrMatrix::transpose(self : CsrMatrix) -> CsrMatrix raise @numeric.NumericError {
  if self.rows < 0 || self.cols < 0 {
    raise @numeric.InvalidDimension("CsrMatrix::transpose: negative dimensions")
  }
  let (indptr, indices, values) = csr_transpose_raw(self)
  { rows: self.cols, cols: self.rows, indptr, indices, values }
}

///|
/// Sparse linear combination `alpha * self + beta * other` in CSR format
/// via single-pass 2-pointer merge of sorted CSR rows.
pub fn CsrMatrix::add_scaled(
  self : CsrMatrix,
  other : CsrMatrix,
  alpha? : Double = 1.0,
  beta? : Double = 1.0,
) -> CsrMatrix raise @numeric.NumericError {
  if self.rows != other.rows || self.cols != other.cols {
    raise @numeric.InvalidDimension("CsrMatrix::add_scaled: shape mismatch")
  }
  let m = self.rows
  let indptr = Array::make(m + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  let a_ptr = self.indptr
  let a_idx = self.indices
  let a_val = self.values
  let b_ptr = other.indptr
  let b_idx = other.indices
  let b_val = other.values
  for r = 0; r < m; r = r + 1 {
    let mut pa = a_ptr.unsafe_get(r)
    let ea = a_ptr.unsafe_get(r + 1)
    let mut pb = b_ptr.unsafe_get(r)
    let eb = b_ptr.unsafe_get(r + 1)
    while pa < ea && pb < eb {
      let ca = a_idx.unsafe_get(pa)
      let cb = b_idx.unsafe_get(pb)
      if ca == cb {
        let v = alpha * a_val.unsafe_get(pa) + beta * b_val.unsafe_get(pb)
        if v != 0.0 {
          indices.push(ca)
          values.push(v)
        }
        pa += 1
        pb += 1
      } else if ca < cb {
        let v = alpha * a_val.unsafe_get(pa)
        if v != 0.0 {
          indices.push(ca)
          values.push(v)
        }
        pa += 1
      } else {
        let v = beta * b_val.unsafe_get(pb)
        if v != 0.0 {
          indices.push(cb)
          values.push(v)
        }
        pb += 1
      }
    }
    if alpha != 0.0 {
      while pa < ea {
        let v = alpha * a_val.unsafe_get(pa)
        if v != 0.0 {
          indices.push(a_idx.unsafe_get(pa))
          values.push(v)
        }
        pa += 1
      }
    }
    if beta != 0.0 {
      while pb < eb {
        let v = beta * b_val.unsafe_get(pb)
        if v != 0.0 {
          indices.push(b_idx.unsafe_get(pb))
          values.push(v)
        }
        pb += 1
      }
    }
    indptr.unsafe_set(r + 1, indices.length())
  }
  { rows: self.rows, cols: self.cols, indptr, indices, values }
}

///|
/// Sparse matrix-matrix product (SpGEMM) `self * other` in CSR format
/// using Gustavson's SPA (sparse accumulator) algorithm.
pub fn CsrMatrix::mat_mul(
  self : CsrMatrix,
  other : CsrMatrix,
) -> CsrMatrix raise @numeric.NumericError {
  if self.cols != other.rows {
    raise @numeric.InvalidDimension("CsrMatrix::mat_mul: inner dimension mismatch")
  }
  let m = self.rows
  let n_cols = other.cols
  let indptr = Array::make(m + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  if m == 0 || n_cols == 0 {
    return { rows: m, cols: n_cols, indptr, indices, values }
  }
  let w = FixedArray::make(n_cols, 0.0)
  let mark = FixedArray::make(n_cols, -1)
  let cols_buf = FixedArray::make(n_cols, 0)
  let a_ptr = self.indptr
  let a_idx = self.indices
  let a_val = self.values
  let b_ptr = other.indptr
  let b_idx = other.indices
  let b_val = other.values
  for i = 0; i < m; i = i + 1 {
    let mut cnt = 0
    let a_end = a_ptr.unsafe_get(i + 1)
    for ka = a_ptr.unsafe_get(i); ka < a_end; ka = ka + 1 {
      let aik = a_val.unsafe_get(ka)
      if aik == 0.0 {
        continue
      }
      let k = a_idx.unsafe_get(ka)
      let b_end = b_ptr.unsafe_get(k + 1)
      for kb = b_ptr.unsafe_get(k); kb < b_end; kb = kb + 1 {
        let j = b_idx.unsafe_get(kb)
        let prod = aik * b_val.unsafe_get(kb)
        if mark.unsafe_get(j) != i {
          mark.unsafe_set(j, i)
          w.unsafe_set(j, prod)
          cols_buf.unsafe_set(cnt, j)
          cnt += 1
        } else {
          w.unsafe_set(j, w.unsafe_get(j) + prod)
        }
      }
    }
    if cnt > 1 {
      sort_slice_ints(cols_buf, 0, cnt)
    }
    for t = 0; t < cnt; t = t + 1 {
      let j = cols_buf.unsafe_get(t)
      let v = w.unsafe_get(j)
      if v != 0.0 {
        indices.push(j)
        values.push(v)
      }
    }
    indptr.unsafe_set(i + 1, indices.length())
  }
  { rows: m, cols: n_cols, indptr, indices, values }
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
  priv indptr_f : FixedArray[Int]
  priv indices_f : FixedArray[Int]
  priv lu_vals_f : FixedArray[Double]
  priv diag_pos_f : FixedArray[Int]
  priv inv_diag : FixedArray[Double]
}

///|
/// Computes the `ILU(0)` incomplete LU factorization of a square CSR matrix `a`
/// using O(1) column-position lookup and precomputed inverse diagonal pivots.
pub fn ilu0(a : CsrMatrix) -> Ilu0Preconditioner raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse::ilu0: matrix must be square")
  }
  let nnz = a.values.length()
  let indptr_f = FixedArray::make(n + 1, 0)
  for i = 0; i <= n; i = i + 1 {
    indptr_f.unsafe_set(i, a.indptr.unsafe_get(i))
  }
  let indices_f = FixedArray::make(nnz, 0)
  let lu_vals_f = FixedArray::make(nnz, 0.0)
  for k = 0; k < nnz; k = k + 1 {
    indices_f.unsafe_set(k, a.indices.unsafe_get(k))
    lu_vals_f.unsafe_set(k, a.values.unsafe_get(k))
  }
  let diag_pos_f = FixedArray::make(n, -1)
  for i = 0; i < n; i = i + 1 {
    let end = indptr_f.unsafe_get(i + 1)
    for p = indptr_f.unsafe_get(i); p < end; p = p + 1 {
      let c = indices_f.unsafe_get(p)
      if c >= i {
        if c == i {
          diag_pos_f.unsafe_set(i, p)
        }
        break
      }
    }
    if diag_pos_f.unsafe_get(i) < 0 {
      raise @numeric.SingularMatrix("sparse::ilu0: missing diagonal entry at row \{i}")
    }
  }
  let inv_diag = FixedArray::make(n, 0.0)
  if n > 0 {
    let u00 = lu_vals_f.unsafe_get(diag_pos_f.unsafe_get(0))
    if u00.abs() <= 1.0e-15 {
      raise @numeric.SingularMatrix("sparse::ilu0: zero pivot at row 0")
    }
    inv_diag.unsafe_set(0, 1.0 / u00)
  }
  // IKJ variant of ILU(0) with O(1) column-index lookup array `iw`
  let iw = FixedArray::make(n, -1)
  for i = 1; i < n; i = i + 1 {
    let row_start = indptr_f.unsafe_get(i)
    let row_end = indptr_f.unsafe_get(i + 1)
    let diag_i = diag_pos_f.unsafe_get(i)
    for p = row_start; p < row_end; p = p + 1 {
      iw.unsafe_set(indices_f.unsafe_get(p), p)
    }
    for p = row_start; p < diag_i; p = p + 1 {
      let k = indices_f.unsafe_get(p)
      let l_ik = lu_vals_f.unsafe_get(p) * inv_diag.unsafe_get(k)
      lu_vals_f.unsafe_set(p, l_ik)
      let k_end = indptr_f.unsafe_get(k + 1)
      for pk = diag_pos_f.unsafe_get(k) + 1; pk < k_end; pk = pk + 1 {
        let pi = iw.unsafe_get(indices_f.unsafe_get(pk))
        if pi >= 0 {
          lu_vals_f.unsafe_set(
            pi,
            lu_vals_f.unsafe_get(pi) - l_ik * lu_vals_f.unsafe_get(pk),
          )
        }
      }
    }
    for p = row_start; p < row_end; p = p + 1 {
      iw.unsafe_set(indices_f.unsafe_get(p), -1)
    }
    let u_ii = lu_vals_f.unsafe_get(diag_i)
    if u_ii.abs() <= 1.0e-15 {
      raise @numeric.SingularMatrix("sparse::ilu0: zero pivot at row \{i}")
    }
    inv_diag.unsafe_set(i, 1.0 / u_ii)
  }
  let indptr = a.indptr.copy()
  let indices = a.indices.copy()
  let lu_vals = Array::makei(nnz, fn(k) { lu_vals_f.unsafe_get(k) })
  let diag_pos = Array::makei(n, fn(i) { diag_pos_f.unsafe_get(i) })
  {
    n,
    indptr,
    indices,
    lu_vals,
    diag_pos,
    indptr_f,
    indices_f,
    lu_vals_f,
    diag_pos_f,
    inv_diag,
  }
}

///|
/// Zero-allocation ILU(0) preconditioner apply `out = U^-1 * L^-1 * r` on `FixedArray[Double]`.
pub fn ilu0_apply_into(
  precond : Ilu0Preconditioner,
  r : FixedArray[Double],
  y_work : FixedArray[Double],
  out : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let n = precond.n
  if r.length() < n || y_work.length() < n || out.length() < n {
    raise @numeric.InvalidDimension("sparse::ilu0_apply_into: workspace buffer too small")
  }
  let indptr = precond.indptr_f
  let indices = precond.indices_f
  let lu_vals = precond.lu_vals_f
  let diag_pos = precond.diag_pos_f
  let inv_diag = precond.inv_diag
  for i = 0; i < n; i = i + 1 {
    let mut s = r.unsafe_get(i)
    let end = diag_pos.unsafe_get(i)
    for p = indptr.unsafe_get(i); p < end; p = p + 1 {
      s -= lu_vals.unsafe_get(p) * y_work.unsafe_get(indices.unsafe_get(p))
    }
    y_work.unsafe_set(i, s)
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y_work.unsafe_get(i)
    let end = indptr.unsafe_get(i + 1)
    for p = diag_pos.unsafe_get(i) + 1; p < end; p = p + 1 {
      s -= lu_vals.unsafe_get(p) * out.unsafe_get(indices.unsafe_get(p))
    }
    out.unsafe_set(i, s * inv_diag.unsafe_get(i))
  }
}

///|
/// Zero-allocation ILU(0) preconditioner apply from slice `r[r_off .. r_off + n]`
/// into `out[out_off .. out_off + n]`.
fn ilu0_apply_slice_into(
  precond : Ilu0Preconditioner,
  r : FixedArray[Double],
  r_off : Int,
  y_work : FixedArray[Double],
  out : FixedArray[Double],
  out_off : Int,
) -> Unit {
  let n = precond.n
  let indptr = precond.indptr_f
  let indices = precond.indices_f
  let lu_vals = precond.lu_vals_f
  let diag_pos = precond.diag_pos_f
  let inv_diag = precond.inv_diag
  for i = 0; i < n; i = i + 1 {
    let mut s = r.unsafe_get(r_off + i)
    let end = diag_pos.unsafe_get(i)
    for p = indptr.unsafe_get(i); p < end; p = p + 1 {
      s -= lu_vals.unsafe_get(p) * y_work.unsafe_get(indices.unsafe_get(p))
    }
    y_work.unsafe_set(i, s)
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y_work.unsafe_get(i)
    let end = indptr.unsafe_get(i + 1)
    for p = diag_pos.unsafe_get(i) + 1; p < end; p = p + 1 {
      s -= lu_vals.unsafe_get(p) * out.unsafe_get(out_off + indices.unsafe_get(p))
    }
    out.unsafe_set(out_off + i, s * inv_diag.unsafe_get(i))
  }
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
  let r_buf = to_fixed_double(r)
  let y_work = FixedArray::make(n, 0.0)
  let x_buf = FixedArray::make(n, 0.0)
  ilu0_apply_into(self, r_buf, y_work, x_buf)
  from_fixed_double(x_buf, n)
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
    Some(v) => to_fixed_double(v)
    None => FixedArray::make(n, 0.0)
  }
  let b_buf = to_fixed_double(b)
  let r = FixedArray::make(n, 0.0)
  let r_hat = FixedArray::make(n, 0.0)
  let p = FixedArray::make(n, 0.0)
  let v = FixedArray::make(n, 0.0)
  let s = FixedArray::make(n, 0.0)
  let t = FixedArray::make(n, 0.0)
  let y = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let work = FixedArray::make(n, 0.0)
  a.mat_vec_into(x, v)
  let mut r_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let ri = b_buf.unsafe_get(i) - v.unsafe_get(i)
    r.unsafe_set(i, ri)
    r_hat.unsafe_set(i, ri)
    r_sq += ri * ri
  }
  let b_norm = @cmp.maximum(1.0e-30, norm2_fixed(b_buf, n))
  let tol_b = tol * b_norm
  let mut r_norm = r_sq.sqrt()
  if r_norm <= tol_b {
    return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let mut rho_old = 1.0
  let mut alpha = 1.0
  let mut omega = 1.0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    let rho = dot_fixed(r_hat, r, n)
    if rho.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    if iter == 1 {
      for i = 0; i < n; i = i + 1 {
        p.unsafe_set(i, r.unsafe_get(i))
      }
    } else {
      let beta = (rho / rho_old) * (alpha / omega)
      for i = 0; i < n; i = i + 1 {
        p.unsafe_set(
          i,
          r.unsafe_get(i) + beta * (p.unsafe_get(i) - omega * v.unsafe_get(i)),
        )
      }
    }
    ilu0_apply_into(precond, p, work, y)
    a.mat_vec_into(y, v)
    let denom = dot_fixed(r_hat, v, n)
    if denom.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    alpha = rho / denom
    let mut s_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = r.unsafe_get(i) - alpha * v.unsafe_get(i)
      s.unsafe_set(i, si)
      s_sq += si * si
    }
    let s_norm = s_sq.sqrt()
    if s_norm <= tol_b {
      for i = 0; i < n; i = i + 1 {
        x.unsafe_set(i, x.unsafe_get(i) + alpha * y.unsafe_get(i))
      }
      return { x: from_fixed_double(x, n), residual_norm: s_norm, n_iter: iter, converged: true }
    }
    ilu0_apply_into(precond, s, work, z)
    a.mat_vec_into(z, t)
    let mut tt = 0.0
    let mut ts = 0.0
    for i = 0; i < n; i = i + 1 {
      let ti = t.unsafe_get(i)
      tt += ti * ti
      ts += ti * s.unsafe_get(i)
    }
    omega = if tt > 1.0e-30 { ts / tt } else { 0.0 }
    let mut r_sq_new = 0.0
    for i = 0; i < n; i = i + 1 {
      let si = s.unsafe_get(i)
      x.unsafe_set(i, x.unsafe_get(i) + alpha * y.unsafe_get(i) + omega * z.unsafe_get(i))
      let ri = si - omega * t.unsafe_get(i)
      r.unsafe_set(i, ri)
      r_sq_new += ri * ri
    }
    r_norm = r_sq_new.sqrt()
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: true }
    }
    if omega.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    rho_old = rho
  }
  { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: max_iter, converged: false }
}
