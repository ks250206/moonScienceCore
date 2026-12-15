///|
/// Dense complex-valued matrix stored in row-major Structure-of-Arrays (`re`, `im`) buffers
/// for unboxed inner loops, quantum/Hamiltonian calculations, impedance spectroscopy, and complex decompositions.
#derive(Debug)
pub struct ComplexMatrix {
  rows : Int
  cols : Int
  re : FixedArray[Double]
  im : FixedArray[Double]
}

///|
/// Creates an `rows x cols` zero complex matrix.
pub fn ComplexMatrix::zeros(
  rows : Int,
  cols : Int,
) -> ComplexMatrix raise @numeric.NumericError {
  if rows <= 0 || cols <= 0 {
    raise @numeric.InvalidDimension("ComplexMatrix::zeros: rows and cols must be > 0")
  }
  let n64 = rows.to_int64() * cols.to_int64()
  if n64 > 268435456L {
    raise @numeric.InvalidDimension("ComplexMatrix::zeros: element count exceeds maximum capacity")
  }
  let n = n64.to_int()
  {
    rows,
    cols,
    re: FixedArray::make(n, 0.0),
    im: FixedArray::make(n, 0.0),
  }
}

///|
/// Creates an `n x n` complex identity matrix.
pub fn ComplexMatrix::identity(
  n : Int,
) -> ComplexMatrix raise @numeric.NumericError {
  let m = ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    m.re.unsafe_set(i * n + i, 1.0)
  }
  m
}

///|
/// Promotes a real `Matrix` to a `ComplexMatrix` with zero imaginary part.
pub fn ComplexMatrix::from_real(a : Matrix) -> ComplexMatrix {
  let n = a.rows * a.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  let raw = a.raw_data()
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, raw.unsafe_get(i))
  }
  { rows: a.rows, cols: a.cols, re, im }
}

///|
/// Constructs a `ComplexMatrix` from separate real and imaginary `Matrix` parts of equal shape.
pub fn ComplexMatrix::from_real_imag(
  real_m : Matrix,
  imag_m : Matrix,
) -> ComplexMatrix raise @numeric.NumericError {
  if real_m.rows != imag_m.rows || real_m.cols != imag_m.cols {
    raise @numeric.InvalidDimension(
      "ComplexMatrix::from_real_imag: real and imag matrices must have equal shape",
    )
  }
  let n = real_m.rows * real_m.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  let rr = real_m.raw_data()
  let ir = imag_m.raw_data()
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, rr.unsafe_get(i))
    im.unsafe_set(i, ir.unsafe_get(i))
  }
  { rows: real_m.rows, cols: real_m.cols, re, im }
}

///|
/// Constructs a `ComplexMatrix` from row-major nested arrays of `Complex` values.
pub fn ComplexMatrix::from_rows(
  rows_data : Array[Array[@complex.Complex]],
) -> ComplexMatrix raise @numeric.NumericError {
  let r = rows_data.length()
  if r == 0 || rows_data[0].is_empty() {
    raise @numeric.InvalidDimension("ComplexMatrix::from_rows: empty matrix")
  }
  let c = rows_data[0].length()
  let m = ComplexMatrix::zeros(r, c)
  for i = 0; i < r; i = i + 1 {
    if rows_data[i].length() != c {
      raise @numeric.InvalidDimension("ComplexMatrix::from_rows: ragged rows")
    }
    let row = rows_data[i]
    let base = i * c
    for j = 0; j < c; j = j + 1 {
      let z = row[j]
      m.re.unsafe_set(base + j, z.re)
      m.im.unsafe_set(base + j, z.im)
    }
  }
  m
}

///|
pub fn ComplexMatrix::rows(self : ComplexMatrix) -> Int {
  self.rows
}

///|
pub fn ComplexMatrix::cols(self : ComplexMatrix) -> Int {
  self.cols
}

///|
/// Direct reference to the underlying row-major real-part storage.
pub fn ComplexMatrix::raw_re(self : ComplexMatrix) -> FixedArray[Double] {
  self.re
}

///|
/// Direct reference to the underlying row-major imaginary-part storage.
pub fn ComplexMatrix::raw_im(self : ComplexMatrix) -> FixedArray[Double] {
  self.im
}

///|
pub fn ComplexMatrix::copy(self : ComplexMatrix) -> ComplexMatrix {
  let n = self.rows * self.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, self.re.unsafe_get(i))
    im.unsafe_set(i, self.im.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, re, im }
}

///|
pub fn ComplexMatrix::get(
  self : ComplexMatrix,
  i : Int,
  j : Int,
) -> @complex.Complex raise @numeric.NumericError {
  if i < 0 || i >= self.rows || j < 0 || j >= self.cols {
    raise @numeric.OutOfRange("ComplexMatrix::get: index out of bounds")
  }
  let idx = i * self.cols + j
  @complex.Complex::new(self.re.unsafe_get(idx), self.im.unsafe_get(idx))
}

///|
pub fn ComplexMatrix::set(
  self : ComplexMatrix,
  i : Int,
  j : Int,
  v : @complex.Complex,
) -> Unit raise @numeric.NumericError {
  if i < 0 || i >= self.rows || j < 0 || j >= self.cols {
    raise @numeric.OutOfRange("ComplexMatrix::set: index out of bounds")
  }
  let idx = i * self.cols + j
  self.re.unsafe_set(idx, v.re)
  self.im.unsafe_set(idx, v.im)
}

///|
pub fn ComplexMatrix::unsafe_get_re(
  self : ComplexMatrix,
  i : Int,
  j : Int,
) -> Double {
  self.re.unsafe_get(i * self.cols + j)
}

///|
pub fn ComplexMatrix::unsafe_get_im(
  self : ComplexMatrix,
  i : Int,
  j : Int,
) -> Double {
  self.im.unsafe_get(i * self.cols + j)
}

///|
pub fn ComplexMatrix::unsafe_set_parts(
  self : ComplexMatrix,
  i : Int,
  j : Int,
  re : Double,
  im : Double,
) -> Unit {
  let idx = i * self.cols + j
  self.re.unsafe_set(idx, re)
  self.im.unsafe_set(idx, im)
}

///|
/// Extracts the real part as a real `Matrix`.
pub fn ComplexMatrix::real_part(self : ComplexMatrix) -> Matrix {
  let n = self.rows * self.cols
  let out = Matrix::zeros(self.rows, self.cols) catch { _ => abort("unreachable") }
  let raw = out.raw_data()
  for i = 0; i < n; i = i + 1 {
    raw.unsafe_set(i, self.re.unsafe_get(i))
  }
  out
}

///|
/// Extracts the imaginary part as a real `Matrix`.
pub fn ComplexMatrix::imag_part(self : ComplexMatrix) -> Matrix {
  let n = self.rows * self.cols
  let out = Matrix::zeros(self.rows, self.cols) catch { _ => abort("unreachable") }
  let raw = out.raw_data()
  for i = 0; i < n; i = i + 1 {
    raw.unsafe_set(i, self.im.unsafe_get(i))
  }
  out
}

///|
/// Element-wise complex addition `self + other`.
pub fn ComplexMatrix::add(
  self : ComplexMatrix,
  other : ComplexMatrix,
) -> ComplexMatrix raise @numeric.NumericError {
  if self.rows != other.rows || self.cols != other.cols {
    raise @numeric.InvalidDimension("ComplexMatrix::add: shape mismatch")
  }
  let n = self.rows * self.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, self.re.unsafe_get(i) + other.re.unsafe_get(i))
    im.unsafe_set(i, self.im.unsafe_get(i) + other.im.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, re, im }
}

///|
/// Element-wise complex subtraction `self - other`.
pub fn ComplexMatrix::sub(
  self : ComplexMatrix,
  other : ComplexMatrix,
) -> ComplexMatrix raise @numeric.NumericError {
  if self.rows != other.rows || self.cols != other.cols {
    raise @numeric.InvalidDimension("ComplexMatrix::sub: shape mismatch")
  }
  let n = self.rows * self.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, self.re.unsafe_get(i) - other.re.unsafe_get(i))
    im.unsafe_set(i, self.im.unsafe_get(i) - other.im.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, re, im }
}

///|
/// Scales every entry by a complex scalar `alpha`.
pub fn ComplexMatrix::scale(
  self : ComplexMatrix,
  alpha : @complex.Complex,
) -> ComplexMatrix {
  let n = self.rows * self.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  let ar = alpha.re
  let ai = alpha.im
  for i = 0; i < n; i = i + 1 {
    let br = self.re.unsafe_get(i)
    let bi = self.im.unsafe_get(i)
    re.unsafe_set(i, ar * br - ai * bi)
    im.unsafe_set(i, ar * bi + ai * br)
  }
  { rows: self.rows, cols: self.cols, re, im }
}

///|
/// Scales every entry by a real scalar `alpha`.
pub fn ComplexMatrix::scale_real(
  self : ComplexMatrix,
  alpha : Double,
) -> ComplexMatrix {
  let n = self.rows * self.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, alpha * self.re.unsafe_get(i))
    im.unsafe_set(i, alpha * self.im.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, re, im }
}

///|
/// Element-wise complex conjugate `conj(A)`.
pub fn ComplexMatrix::conj(self : ComplexMatrix) -> ComplexMatrix {
  let n = self.rows * self.cols
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(i, self.re.unsafe_get(i))
    im.unsafe_set(i, -self.im.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, re, im }
}

///|
/// Non-conjugate transpose `A^T` (32x32 cache-tiled).
pub fn ComplexMatrix::transpose(self : ComplexMatrix) -> ComplexMatrix {
  let r = self.rows
  let c = self.cols
  let re = FixedArray::make(r * c, 0.0)
  let im = FixedArray::make(r * c, 0.0)
  let s_re = self.re
  let s_im = self.im
  let tile = 32
  let mut i0 = 0
  while i0 < r {
    let i_end = if i0 + tile < r { i0 + tile } else { r }
    let mut j0 = 0
    while j0 < c {
      let j_end = if j0 + tile < c { j0 + tile } else { c }
      for i = i0; i < i_end; i = i + 1 {
        let row_off = i * c
        for j = j0; j < j_end; j = j + 1 {
          let src = row_off + j
          let dst = j * r + i
          re.unsafe_set(dst, s_re.unsafe_get(src))
          im.unsafe_set(dst, s_im.unsafe_get(src))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  { rows: c, cols: r, re, im }
}

///|
/// Hermitian conjugate transpose `A^H = conj(A)^T` (32x32 cache-tiled).
pub fn ComplexMatrix::adjoint(self : ComplexMatrix) -> ComplexMatrix {
  let r = self.rows
  let c = self.cols
  let re = FixedArray::make(r * c, 0.0)
  let im = FixedArray::make(r * c, 0.0)
  let s_re = self.re
  let s_im = self.im
  let tile = 32
  let mut i0 = 0
  while i0 < r {
    let i_end = if i0 + tile < r { i0 + tile } else { r }
    let mut j0 = 0
    while j0 < c {
      let j_end = if j0 + tile < c { j0 + tile } else { c }
      for i = i0; i < i_end; i = i + 1 {
        let row_off = i * c
        for j = j0; j < j_end; j = j + 1 {
          let src = row_off + j
          let dst = j * r + i
          re.unsafe_set(dst, s_re.unsafe_get(src))
          im.unsafe_set(dst, -s_im.unsafe_get(src))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  { rows: c, cols: r, re, im }
}

///|
/// Complex matrix-matrix multiplication `self * other` via 4 exact real GEMMs on SoA `re`/`im`
/// with zero temporary matrices (`o_re = a_re*b_re - a_im*b_im`, `o_im = a_re*b_im + a_im*b_re`).
pub fn ComplexMatrix::mat_mul(
  self : ComplexMatrix,
  other : ComplexMatrix,
) -> ComplexMatrix raise @numeric.NumericError {
  if self.cols != other.rows {
    raise @numeric.InvalidDimension("ComplexMatrix::mat_mul: inner dimension mismatch")
  }
  let m = self.rows
  let k_len = self.cols
  let n = other.cols
  let out = ComplexMatrix::zeros(m, n)
  let o_re = out.re
  let o_im = out.im
  let a_re = self.re
  let a_im = self.im
  let b_re = other.re
  let b_im = other.im
  dgemm_raw(m, n, k_len, 1.0, a_re, b_re, 0.0, o_re)
  dgemm_raw(m, n, k_len, -1.0, a_im, b_im, 1.0, o_re)
  dgemm_raw(m, n, k_len, 1.0, a_re, b_im, 0.0, o_im)
  dgemm_raw(m, n, k_len, 1.0, a_im, b_re, 1.0, o_im)
  out
}

///|
/// Complex matrix-vector multiplication `self * v` (4-row unrolled).
pub fn ComplexMatrix::mat_vec(
  self : ComplexMatrix,
  v : Array[@complex.Complex],
) -> Array[@complex.Complex] raise @numeric.NumericError {
  if self.cols != v.length() {
    raise @numeric.InvalidDimension("ComplexMatrix::mat_vec: dimension mismatch")
  }
  let m = self.rows
  let n = self.cols
  let a_re = self.re
  let a_im = self.im
  let out = Array::make(m, @complex.Complex::zero())
  let mut i = 0
  while i + 3 < m {
    let r0 = i * n
    let r1 = r0 + n
    let r2 = r1 + n
    let r3 = r2 + n
    let mut sr0 = 0.0
    let mut si0 = 0.0
    let mut sr1 = 0.0
    let mut si1 = 0.0
    let mut sr2 = 0.0
    let mut si2 = 0.0
    let mut sr3 = 0.0
    let mut si3 = 0.0
    for j = 0; j < n; j = j + 1 {
      let vj = v.unsafe_get(j)
      let vr = vj.re
      let vi = vj.im
      let a0r = a_re.unsafe_get(r0 + j)
      let a0i = a_im.unsafe_get(r0 + j)
      sr0 += a0r * vr - a0i * vi
      si0 += a0r * vi + a0i * vr
      let a1r = a_re.unsafe_get(r1 + j)
      let a1i = a_im.unsafe_get(r1 + j)
      sr1 += a1r * vr - a1i * vi
      si1 += a1r * vi + a1i * vr
      let a2r = a_re.unsafe_get(r2 + j)
      let a2i = a_im.unsafe_get(r2 + j)
      sr2 += a2r * vr - a2i * vi
      si2 += a2r * vi + a2i * vr
      let a3r = a_re.unsafe_get(r3 + j)
      let a3i = a_im.unsafe_get(r3 + j)
      sr3 += a3r * vr - a3i * vi
      si3 += a3r * vi + a3i * vr
    }
    out.unsafe_set(i, @complex.Complex::new(sr0, si0))
    out.unsafe_set(i + 1, @complex.Complex::new(sr1, si1))
    out.unsafe_set(i + 2, @complex.Complex::new(sr2, si2))
    out.unsafe_set(i + 3, @complex.Complex::new(sr3, si3))
    i += 4
  }
  while i < m {
    let base = i * n
    let mut sr = 0.0
    let mut si = 0.0
    for j = 0; j < n; j = j + 1 {
      let ar = a_re.unsafe_get(base + j)
      let ai = a_im.unsafe_get(base + j)
      let vj = v.unsafe_get(j)
      sr += ar * vj.re - ai * vj.im
      si += ar * vj.im + ai * vj.re
    }
    out.unsafe_set(i, @complex.Complex::new(sr, si))
    i += 1
  }
  out
}

///|
/// Frobenius norm `sqrt(sum_{i,j} |A_{i,j}|^2)`.
pub fn ComplexMatrix::frobenius_norm(self : ComplexMatrix) -> Double {
  let n = self.rows * self.cols
  let mut max_a = 0.0
  for i = 0; i < n; i = i + 1 {
    let r = self.re.unsafe_get(i).abs()
    let m = self.im.unsafe_get(i).abs()
    if r > max_a { max_a = r }
    if m > max_a { max_a = m }
  }
  if max_a == 0.0 {
    return 0.0
  }
  let inv = 1.0 / max_a
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let r = self.re.unsafe_get(i) * inv
    let m = self.im.unsafe_get(i) * inv
    s += r * r + m * m
  }
  max_a * s.sqrt()
}

///|
/// Trace `sum_i A_{i,i}` of a square complex matrix.
pub fn ComplexMatrix::trace(
  self : ComplexMatrix,
) -> @complex.Complex raise @numeric.NumericError {
  if self.rows != self.cols {
    raise @numeric.InvalidDimension("ComplexMatrix::trace: matrix must be square")
  }
  let mut sr = 0.0
  let mut si = 0.0
  for i = 0; i < self.rows; i = i + 1 {
    let idx = i * self.cols + i
    sr += self.re.unsafe_get(idx)
    si += self.im.unsafe_get(idx)
  }
  @complex.Complex::new(sr, si)
}

///|
/// Checks whether `A` is Hermitian (`||A - A^H||_max <= tol * max(1, ||A||_max)`).
pub fn ComplexMatrix::is_hermitian(
  self : ComplexMatrix,
  tol? : Double = 1.0e-12,
) -> Bool {
  if self.rows != self.cols {
    return false
  }
  let n = self.rows
  let mut scale = 0.0
  for i = 0; i < n * n; i = i + 1 {
    let a = self.re.unsafe_get(i).abs() + self.im.unsafe_get(i).abs()
    if a > scale { scale = a }
  }
  let thresh = tol * (if scale > 0.0 { scale } else { 1.0 })
  for i = 0; i < n; i = i + 1 {
    if self.unsafe_get_im(i, i).abs() > thresh {
      return false
    }
    for j = i + 1; j < n; j = j + 1 {
      let dr = (self.unsafe_get_re(i, j) - self.unsafe_get_re(j, i)).abs()
      let di = (self.unsafe_get_im(i, j) + self.unsafe_get_im(j, i)).abs()
      if dr > thresh || di > thresh {
        return false
      }
    }
  }
  true
}
