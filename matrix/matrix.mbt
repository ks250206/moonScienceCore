///|
/// Stack-friendly 3x3 matrix for crystallography, reciprocal lattices, and 3D transforms.
#derive(Eq, Debug)
pub(all) struct Mat3 {
  m00 : Double
  m01 : Double
  m02 : Double
  m10 : Double
  m11 : Double
  m12 : Double
  m20 : Double
  m21 : Double
  m22 : Double
}

///|
pub fn Mat3::new(
  m00 : Double,
  m01 : Double,
  m02 : Double,
  m10 : Double,
  m11 : Double,
  m12 : Double,
  m20 : Double,
  m21 : Double,
  m22 : Double,
) -> Mat3 {
  { m00, m01, m02, m10, m11, m12, m20, m21, m22 }
}

///|
pub fn Mat3::zero() -> Mat3 {
  {
    m00: 0.0,
    m01: 0.0,
    m02: 0.0,
    m10: 0.0,
    m11: 0.0,
    m12: 0.0,
    m20: 0.0,
    m21: 0.0,
    m22: 0.0,
  }
}

///|
pub fn Mat3::identity() -> Mat3 {
  {
    m00: 1.0,
    m01: 0.0,
    m02: 0.0,
    m10: 0.0,
    m11: 1.0,
    m12: 0.0,
    m20: 0.0,
    m21: 0.0,
    m22: 1.0,
  }
}

///|
pub fn Mat3::diag(d0 : Double, d1 : Double, d2 : Double) -> Mat3 {
  {
    m00: d0,
    m01: 0.0,
    m02: 0.0,
    m10: 0.0,
    m11: d1,
    m12: 0.0,
    m20: 0.0,
    m21: 0.0,
    m22: d2,
  }
}

///|
pub fn Mat3::from_rows(
  r0 : @vector.Vec3,
  r1 : @vector.Vec3,
  r2 : @vector.Vec3,
) -> Mat3 {
  {
    m00: r0.x,
    m01: r0.y,
    m02: r0.z,
    m10: r1.x,
    m11: r1.y,
    m12: r1.z,
    m20: r2.x,
    m21: r2.y,
    m22: r2.z,
  }
}

///|
pub fn Mat3::from_cols(
  c0 : @vector.Vec3,
  c1 : @vector.Vec3,
  c2 : @vector.Vec3,
) -> Mat3 {
  {
    m00: c0.x,
    m01: c1.x,
    m02: c2.x,
    m10: c0.y,
    m11: c1.y,
    m12: c2.y,
    m20: c0.z,
    m21: c1.z,
    m22: c2.z,
  }
}

///|
pub fn Mat3::row(self : Mat3, r : Int) -> @vector.Vec3 raise @numeric.NumericError {
  match r {
    0 => @vector.Vec3::new(self.m00, self.m01, self.m02)
    1 => @vector.Vec3::new(self.m10, self.m11, self.m12)
    2 => @vector.Vec3::new(self.m20, self.m21, self.m22)
    _ => raise @numeric.BoundsError("Mat3::row: index \{r} out of [0, 3)")
  }
}

///|
pub fn Mat3::col(self : Mat3, c : Int) -> @vector.Vec3 raise @numeric.NumericError {
  match c {
    0 => @vector.Vec3::new(self.m00, self.m10, self.m20)
    1 => @vector.Vec3::new(self.m01, self.m11, self.m21)
    2 => @vector.Vec3::new(self.m02, self.m12, self.m22)
    _ => raise @numeric.BoundsError("Mat3::col: index \{c} out of [0, 3)")
  }
}

///|
pub impl Add for Mat3 with fn add(self, other) {
  {
    m00: self.m00 + other.m00,
    m01: self.m01 + other.m01,
    m02: self.m02 + other.m02,
    m10: self.m10 + other.m10,
    m11: self.m11 + other.m11,
    m12: self.m12 + other.m12,
    m20: self.m20 + other.m20,
    m21: self.m21 + other.m21,
    m22: self.m22 + other.m22,
  }
}

///|
pub impl Sub for Mat3 with fn sub(self, other) {
  {
    m00: self.m00 - other.m00,
    m01: self.m01 - other.m01,
    m02: self.m02 - other.m02,
    m10: self.m10 - other.m10,
    m11: self.m11 - other.m11,
    m12: self.m12 - other.m12,
    m20: self.m20 - other.m20,
    m21: self.m21 - other.m21,
    m22: self.m22 - other.m22,
  }
}

///|
pub impl Neg for Mat3 with fn neg(self) {
  {
    m00: -self.m00,
    m01: -self.m01,
    m02: -self.m02,
    m10: -self.m10,
    m11: -self.m11,
    m12: -self.m12,
    m20: -self.m20,
    m21: -self.m21,
    m22: -self.m22,
  }
}

///|
pub impl Mul for Mat3 with fn mul(self, other) {
  {
    m00: self.m00 * other.m00 + self.m01 * other.m10 + self.m02 * other.m20,
    m01: self.m00 * other.m01 + self.m01 * other.m11 + self.m02 * other.m21,
    m02: self.m00 * other.m02 + self.m01 * other.m12 + self.m02 * other.m22,
    m10: self.m10 * other.m00 + self.m11 * other.m10 + self.m12 * other.m20,
    m11: self.m10 * other.m01 + self.m11 * other.m11 + self.m12 * other.m21,
    m12: self.m10 * other.m02 + self.m11 * other.m12 + self.m12 * other.m22,
    m20: self.m20 * other.m00 + self.m21 * other.m10 + self.m22 * other.m20,
    m21: self.m20 * other.m01 + self.m21 * other.m11 + self.m22 * other.m21,
    m22: self.m20 * other.m02 + self.m21 * other.m12 + self.m22 * other.m22,
  }
}

///|
pub fn Mat3::scale(self : Mat3, s : Double) -> Mat3 {
  {
    m00: self.m00 * s,
    m01: self.m01 * s,
    m02: self.m02 * s,
    m10: self.m10 * s,
    m11: self.m11 * s,
    m12: self.m12 * s,
    m20: self.m20 * s,
    m21: self.m21 * s,
    m22: self.m22 * s,
  }
}

///|
pub fn Mat3::transpose(self : Mat3) -> Mat3 {
  {
    m00: self.m00,
    m01: self.m10,
    m02: self.m20,
    m10: self.m01,
    m11: self.m11,
    m12: self.m21,
    m20: self.m02,
    m21: self.m12,
    m22: self.m22,
  }
}

///|
pub fn Mat3::trace(self : Mat3) -> Double {
  self.m00 + self.m11 + self.m22
}

///|
pub fn Mat3::det(self : Mat3) -> Double {
  self.m00 * (self.m11 * self.m22 - self.m12 * self.m21) -
  self.m01 * (self.m10 * self.m22 - self.m12 * self.m20) +
  self.m02 * (self.m10 * self.m21 - self.m11 * self.m20)
}

///|
pub fn Mat3::inv(self : Mat3) -> Mat3 raise @numeric.NumericError {
  let c00 = self.m11 * self.m22 - self.m12 * self.m21
  let c01 = -(self.m10 * self.m22 - self.m12 * self.m20)
  let c02 = self.m10 * self.m21 - self.m11 * self.m20
  let d = self.m00 * c00 + self.m01 * c01 + self.m02 * c02
  if d.abs() <= 1.0e-30 {
    raise @numeric.SingularMatrix("Mat3::inv: matrix is singular")
  }
  let inv_d = 1.0 / d
  {
    m00: c00 * inv_d,
    m01: -(self.m01 * self.m22 - self.m02 * self.m21) * inv_d,
    m02: (self.m01 * self.m12 - self.m02 * self.m11) * inv_d,
    m10: c01 * inv_d,
    m11: (self.m00 * self.m22 - self.m02 * self.m20) * inv_d,
    m12: -(self.m00 * self.m12 - self.m02 * self.m10) * inv_d,
    m20: c02 * inv_d,
    m21: -(self.m00 * self.m21 - self.m01 * self.m20) * inv_d,
    m22: (self.m00 * self.m11 - self.m01 * self.m10) * inv_d,
  }
}

///|
pub fn Mat3::mul_vec3(self : Mat3, v : @vector.Vec3) -> @vector.Vec3 {
  {
    x: self.m00 * v.x + self.m01 * v.y + self.m02 * v.z,
    y: self.m10 * v.x + self.m11 * v.y + self.m12 * v.z,
    z: self.m20 * v.x + self.m21 * v.y + self.m22 * v.z,
  }
}

///|
pub fn Mat3::solve(
  self : Mat3,
  b : @vector.Vec3,
) -> @vector.Vec3 raise @numeric.NumericError {
  self.inv().mul_vec3(b)
}

///|
pub fn Mat3::frobenius_norm(self : Mat3) -> Double {
  let s = self.m00 * self.m00 +
    self.m01 * self.m01 +
    self.m02 * self.m02 +
    self.m10 * self.m10 +
    self.m11 * self.m11 +
    self.m12 * self.m12 +
    self.m20 * self.m20 +
    self.m21 * self.m21 +
    self.m22 * self.m22
  s.sqrt()
}

///|
pub fn Mat3::to_matrix(self : Mat3) -> Matrix {
  {
    rows: 3,
    cols: 3,
    data: [
      self.m00,
      self.m01,
      self.m02,
      self.m10,
      self.m11,
      self.m12,
      self.m20,
      self.m21,
      self.m22,
    ],
  }
}

///|
pub fn Mat3::approx_eq(
  self : Mat3,
  other : Mat3,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  @numeric.approx_eq(self.m00, other.m00, rtol~, atol~) &&
  @numeric.approx_eq(self.m01, other.m01, rtol~, atol~) &&
  @numeric.approx_eq(self.m02, other.m02, rtol~, atol~) &&
  @numeric.approx_eq(self.m10, other.m10, rtol~, atol~) &&
  @numeric.approx_eq(self.m11, other.m11, rtol~, atol~) &&
  @numeric.approx_eq(self.m12, other.m12, rtol~, atol~) &&
  @numeric.approx_eq(self.m20, other.m20, rtol~, atol~) &&
  @numeric.approx_eq(self.m21, other.m21, rtol~, atol~) &&
  @numeric.approx_eq(self.m22, other.m22, rtol~, atol~)
}

///|
/// Dense row-major matrix stored in a contiguous `FixedArray[Double]`.
#derive(Eq, Debug)
pub struct Matrix {
  rows : Int
  cols : Int
  data : FixedArray[Double]
}

///|
/// Creates a `rows x cols` matrix from a row-major `Array[Double]`.
pub fn Matrix::new(
  rows : Int,
  cols : Int,
  values : Array[Double],
) -> Matrix raise @numeric.NumericError {
  if rows < 0 || cols < 0 {
    raise @numeric.InvalidDimension(
      "Matrix::new: negative dimensions (\{rows} x \{cols})",
    )
  }
  if values.length() != rows * cols {
    raise @numeric.InvalidDimension(
      "Matrix::new: expected \{rows * cols} elements, got \{values.length()}",
    )
  }
  let data = FixedArray::makei(values.length(), fn(i) { values[i] })
  { rows, cols, data }
}

///|
/// Creates a `rows x cols` matrix from a row-major `FixedArray[Double]` (defensively copied).
pub fn Matrix::from_fixed(
  rows : Int,
  cols : Int,
  data : FixedArray[Double],
) -> Matrix raise @numeric.NumericError {
  if rows < 0 || cols < 0 {
    raise @numeric.InvalidDimension(
      "Matrix::from_fixed: negative dimensions (\{rows} x \{cols})",
    )
  }
  if data.length() != rows * cols {
    raise @numeric.InvalidDimension(
      "Matrix::from_fixed: expected \{rows * cols} elements, got \{data.length()}",
    )
  }
  { rows, cols, data: data.copy() }
}

///|
/// Creates a matrix from a 2D array of rows.
pub fn Matrix::from_rows(
  rows_data : Array[Array[Double]],
) -> Matrix raise @numeric.NumericError {
  let r = rows_data.length()
  if r == 0 {
    return { rows: 0, cols: 0, data: [] }
  }
  let c = rows_data[0].length()
  let data = FixedArray::make(r * c, 0.0)
  for i = 0; i < r; i = i + 1 {
    if rows_data[i].length() != c {
      raise @numeric.InvalidDimension(
        "Matrix::from_rows: ragged row \{i} (expected \{c}, got \{rows_data[i].length()})",
      )
    }
    let row_off = i * c
    for j = 0; j < c; j = j + 1 {
      data[row_off + j] = rows_data[i][j]
    }
  }
  { rows: r, cols: c, data }
}

///|
pub fn Matrix::zeros(rows : Int, cols : Int) -> Matrix raise @numeric.NumericError {
  if rows < 0 || cols < 0 {
    raise @numeric.InvalidDimension(
      "Matrix::zeros: negative dimensions (\{rows} x \{cols})",
    )
  }
  { rows, cols, data: FixedArray::make(rows * cols, 0.0) }
}

///|
pub fn Matrix::ones(rows : Int, cols : Int) -> Matrix raise @numeric.NumericError {
  if rows < 0 || cols < 0 {
    raise @numeric.InvalidDimension(
      "Matrix::ones: negative dimensions (\{rows} x \{cols})",
    )
  }
  { rows, cols, data: FixedArray::make(rows * cols, 1.0) }
}

///|
pub fn Matrix::identity(n : Int) -> Matrix raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("Matrix::identity: negative size \{n}")
  }
  let data = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    data[i * n + i] = 1.0
  }
  { rows: n, cols: n, data }
}

///|
pub fn Matrix::diag(values : Array[Double]) -> Matrix {
  let n = values.length()
  let data = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    data[i * n + i] = values[i]
  }
  { rows: n, cols: n, data }
}

///|
pub fn Matrix::from_fn(
  rows : Int,
  cols : Int,
  f : (Int, Int) -> Double,
) -> Matrix raise @numeric.NumericError {
  if rows < 0 || cols < 0 {
    raise @numeric.InvalidDimension(
      "Matrix::from_fn: negative dimensions (\{rows} x \{cols})",
    )
  }
  let data = FixedArray::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    let off = i * cols
    for j = 0; j < cols; j = j + 1 {
      data[off + j] = f(i, j)
    }
  }
  { rows, cols, data }
}

///|
pub fn Matrix::rows(self : Matrix) -> Int {
  self.rows
}

///|
pub fn Matrix::cols(self : Matrix) -> Int {
  self.cols
}

///|
pub fn Matrix::shape(self : Matrix) -> (Int, Int) {
  (self.rows, self.cols)
}

///|
pub fn Matrix::is_square(self : Matrix) -> Bool {
  self.rows == self.cols
}

///|
pub fn Matrix::copy(self : Matrix) -> Matrix {
  { rows: self.rows, cols: self.cols, data: self.data.copy() }
}

///|
/// Direct reference to the underlying row-major `FixedArray[Double]` storage
/// for high-performance numeric kernels.
pub fn Matrix::raw_data(self : Matrix) -> FixedArray[Double] {
  self.data
}

///|
pub fn Matrix::get(
  self : Matrix,
  r : Int,
  c : Int,
) -> Double raise @numeric.NumericError {
  if r < 0 || r >= self.rows || c < 0 || c >= self.cols {
    raise @numeric.BoundsError(
      "Matrix::get: (\{r}, \{c}) out of bounds for (\{self.rows}, \{self.cols})",
    )
  }
  self.data[r * self.cols + c]
}

///|
/// Unchecked fast element read for tight numerical loops.
pub fn Matrix::unsafe_get(self : Matrix, r : Int, c : Int) -> Double {
  self.data.unsafe_get(r * self.cols + c)
}

///|
/// Unchecked fast element write for tight in-place numerical kernels.
pub fn Matrix::unsafe_set(self : Matrix, r : Int, c : Int, v : Double) -> Unit {
  self.data.unsafe_set(r * self.cols + c, v)
}

///|
/// In-place element mutation with bounds check.
pub fn Matrix::set_in_place(
  self : Matrix,
  r : Int,
  c : Int,
  v : Double,
) -> Unit raise @numeric.NumericError {
  if r < 0 || r >= self.rows || c < 0 || c >= self.cols {
    raise @numeric.BoundsError(
      "Matrix::set_in_place: (\{r}, \{c}) out of bounds for (\{self.rows}, \{self.cols})",
    )
  }
  self.data[r * self.cols + c] = v
}

///|
/// Functional element update returning a new matrix.
pub fn Matrix::with_set(
  self : Matrix,
  r : Int,
  c : Int,
  v : Double,
) -> Matrix raise @numeric.NumericError {
  if r < 0 || r >= self.rows || c < 0 || c >= self.cols {
    raise @numeric.BoundsError(
      "Matrix::with_set: (\{r}, \{c}) out of bounds for (\{self.rows}, \{self.cols})",
    )
  }
  let next = self.data.copy()
  next[r * self.cols + c] = v
  { rows: self.rows, cols: self.cols, data: next }
}

///|
pub fn Matrix::get_row(
  self : Matrix,
  r : Int,
) -> Array[Double] raise @numeric.NumericError {
  if r < 0 || r >= self.rows {
    raise @numeric.BoundsError("Matrix::get_row: row \{r} out of bounds")
  }
  let off = r * self.cols
  Array::makei(self.cols, fn(j) { self.data[off + j] })
}

///|
pub fn Matrix::get_col(
  self : Matrix,
  c : Int,
) -> Array[Double] raise @numeric.NumericError {
  if c < 0 || c >= self.cols {
    raise @numeric.BoundsError("Matrix::get_col: col \{c} out of bounds")
  }
  Array::makei(self.rows, fn(i) { self.data[i * self.cols + c] })
}

///|
pub fn Matrix::to_rows(self : Matrix) -> Array[Array[Double]] {
  Array::makei(self.rows, fn(i) {
    let off = i * self.cols
    Array::makei(self.cols, fn(j) { self.data[off + j] })
  })
}

///|
pub fn Matrix::transpose(self : Matrix) -> Matrix {
  let r = self.rows
  let c = self.cols
  let out = FixedArray::make(r * c, 0.0)
  let src = self.data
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
          out.unsafe_set(j * r + i, src.unsafe_get(row_off + j))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  { rows: c, cols: r, data: out }
}

///|
pub fn Matrix::add(
  self : Matrix,
  other : Matrix,
) -> Matrix raise @numeric.NumericError {
  if self.rows != other.rows || self.cols != other.cols {
    raise @numeric.InvalidDimension(
      "Matrix::add: shape mismatch (\{self.rows}x\{self.cols} vs \{other.rows}x\{other.cols})",
    )
  }
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let a = self.data
  let b = other.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, a.unsafe_get(i) + b.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, data: out }
}

///|
pub fn Matrix::sub(
  self : Matrix,
  other : Matrix,
) -> Matrix raise @numeric.NumericError {
  if self.rows != other.rows || self.cols != other.cols {
    raise @numeric.InvalidDimension(
      "Matrix::sub: shape mismatch (\{self.rows}x\{self.cols} vs \{other.rows}x\{other.cols})",
    )
  }
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let a = self.data
  let b = other.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, a.unsafe_get(i) - b.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, data: out }
}

///|
pub impl Neg for Matrix with fn neg(self) {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let a = self.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, -a.unsafe_get(i))
  }
  { rows: self.rows, cols: self.cols, data: out }
}

///|
pub fn Matrix::scale(self : Matrix, s : Double) -> Matrix {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let a = self.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, a.unsafe_get(i) * s)
  }
  { rows: self.rows, cols: self.cols, data: out }
}

///|
/// Pure MoonBit BLIS-style GEMM with base offsets:
/// `C[off_c..] = alpha * A[off_a..] * B[off_b..] + beta * C[off_c..]`.
/// Uses `j0 -> k0 -> pack B micro-panels (stride 4) -> i0 -> 3x4 register-fit micro-kernel`
/// so all 12 accumulators + B strip + A broadcast fit in 16 XMM registers without spills.
pub fn dgemm_pure_offset(
  m : Int,
  n : Int,
  k_dim : Int,
  alpha : Double,
  a : FixedArray[Double],
  off_a : Int,
  b : FixedArray[Double],
  off_b : Int,
  beta : Double,
  c : FixedArray[Double],
  off_c : Int,
) -> Unit raise @numeric.NumericError {
  if m < 0 || n < 0 || k_dim < 0 || off_a < 0 || off_b < 0 || off_c < 0 {
    raise @numeric.InvalidDimension("dgemm_pure_offset: negative dimension or offset")
  }
  let need_a = off_a.to_int64() + m.to_int64() * k_dim.to_int64()
  let need_b = off_b.to_int64() + k_dim.to_int64() * n.to_int64()
  let need_c = off_c.to_int64() + m.to_int64() * n.to_int64()
  if need_a > a.length().to_int64() ||
    need_b > b.length().to_int64() ||
    need_c > c.length().to_int64() {
    raise @numeric.InvalidDimension("dgemm_pure_offset: buffer too small for dimensions and offsets")
  }
  if m == 0 || n == 0 {
    return
  }
  let (a, off_a) = if physical_equal(a, c) {
    let len_a = m * k_dim
    let tmp = FixedArray::make(len_a, 0.0)
    for i = 0; i < len_a; i = i + 1 {
      tmp.unsafe_set(i, a.unsafe_get(off_a + i))
    }
    (tmp, 0)
  } else {
    (a, off_a)
  }
  let (b, off_b) = if physical_equal(b, c) {
    let len_b = k_dim * n
    let tmp = FixedArray::make(len_b, 0.0)
    for i = 0; i < len_b; i = i + 1 {
      tmp.unsafe_set(i, b.unsafe_get(off_b + i))
    }
    (tmp, 0)
  } else {
    (b, off_b)
  }
  let total_c = m * n
  if beta == 0.0 {
    for idx = 0; idx < total_c; idx = idx + 1 {
      c.unsafe_set(off_c + idx, 0.0)
    }
  } else if beta != 1.0 {
    for idx = 0; idx < total_c; idx = idx + 1 {
      c.unsafe_set(off_c + idx, c.unsafe_get(off_c + idx) * beta)
    }
  }
  if alpha == 0.0 || k_dim <= 0 {
    return
  }
  // Small-matrix zero-allocation fast path (unrolled i-k-j)
  if m.to_int64() * n.to_int64() * k_dim.to_int64() <= 512L {
    for i = 0; i < m; i = i + 1 {
      let a_row = off_a + i * k_dim
      let c_row = off_c + i * n
      for p = 0; p < k_dim; p = p + 1 {
        let av = alpha * a.unsafe_get(a_row + p)
        let b_row = off_b + p * n
        let mut j = 0
        while j + 3 < n {
          c.unsafe_set(
            c_row + j,
            c.unsafe_get(c_row + j) + av * b.unsafe_get(b_row + j),
          )
          c.unsafe_set(
            c_row + j + 1,
            c.unsafe_get(c_row + j + 1) + av * b.unsafe_get(b_row + j + 1),
          )
          c.unsafe_set(
            c_row + j + 2,
            c.unsafe_get(c_row + j + 2) + av * b.unsafe_get(b_row + j + 2),
          )
          c.unsafe_set(
            c_row + j + 3,
            c.unsafe_get(c_row + j + 3) + av * b.unsafe_get(b_row + j + 3),
          )
          j += 4
        }
        while j < n {
          c.unsafe_set(
            c_row + j,
            c.unsafe_get(c_row + j) + av * b.unsafe_get(b_row + j),
          )
          j += 1
        }
      }
    }
    return
  }
  let nc_tile = 64
  let kc_tile = 64
  let mc_tile = 48
  let pack_kc = if k_dim < kc_tile { k_dim } else { kc_tile }
  let pack_nc = if n < nc_tile { n } else { nc_tile }
  let pack_nc_aligned = ((pack_nc + 3) / 4) * 4
  let b_pack = FixedArray::make(pack_kc * pack_nc_aligned, 0.0)
  let mut j0 = 0
  while j0 < n {
    let j_end = if j0 + nc_tile < n { j0 + nc_tile } else { n }
    let nc = j_end - j0
    let mut k0 = 0
    while k0 < k_dim {
      let k_end = if k0 + kc_tile < k_dim { k0 + kc_tile } else { k_dim }
      let kc = k_end - k0
      // Pack B[k0..k_end, j0..j_end] into contiguous 4-wide micro-panels
      let mut jr = 0
      while jr + 3 < nc {
        let bp_base = jr * kc
        let col = j0 + jr
        for p = 0; p < kc; p = p + 1 {
          let src = off_b + (k0 + p) * n + col
          let dst = bp_base + p * 4
          b_pack.unsafe_set(dst, b.unsafe_get(src))
          b_pack.unsafe_set(dst + 1, b.unsafe_get(src + 1))
          b_pack.unsafe_set(dst + 2, b.unsafe_get(src + 2))
          b_pack.unsafe_set(dst + 3, b.unsafe_get(src + 3))
        }
        jr += 4
      }
      let rem_n = nc - jr
      if rem_n > 0 {
        let bp_base = jr * kc
        let col = j0 + jr
        for p = 0; p < kc; p = p + 1 {
          let src = off_b + (k0 + p) * n + col
          let dst = bp_base + p * 4
          for r = 0; r < rem_n; r = r + 1 {
            b_pack.unsafe_set(dst + r, b.unsafe_get(src + r))
          }
          for r = rem_n; r < 4; r = r + 1 {
            b_pack.unsafe_set(dst + r, 0.0)
          }
        }
      }
      // Macro-loop over rows of A and C in mc_tile blocks
      let mut i0 = 0
      while i0 < m {
        let i_end = if i0 + mc_tile < m { i0 + mc_tile } else { m }
        let mut jp = 0
        while jp + 3 < nc {
          let bp_base = jp * kc
          let cj = j0 + jp
          let mut i = i0
          while i + 2 < i_end {
            let a0 = off_a + i * k_dim + k0
            let a1 = a0 + k_dim
            let a2 = a1 + k_dim
            let mut s00 = 0.0
            let mut s01 = 0.0
            let mut s02 = 0.0
            let mut s03 = 0.0
            let mut s10 = 0.0
            let mut s11 = 0.0
            let mut s12 = 0.0
            let mut s13 = 0.0
            let mut s20 = 0.0
            let mut s21 = 0.0
            let mut s22 = 0.0
            let mut s23 = 0.0
            for p = 0; p < kc; p = p + 1 {
              let bp = bp_base + p * 4
              let b0 = b_pack.unsafe_get(bp)
              let b1 = b_pack.unsafe_get(bp + 1)
              let b2 = b_pack.unsafe_get(bp + 2)
              let b3 = b_pack.unsafe_get(bp + 3)
              let av0 = a.unsafe_get(a0 + p)
              s00 += av0 * b0
              s01 += av0 * b1
              s02 += av0 * b2
              s03 += av0 * b3
              let av1 = a.unsafe_get(a1 + p)
              s10 += av1 * b0
              s11 += av1 * b1
              s12 += av1 * b2
              s13 += av1 * b3
              let av2 = a.unsafe_get(a2 + p)
              s20 += av2 * b0
              s21 += av2 * b1
              s22 += av2 * b2
              s23 += av2 * b3
            }
            let c0 = off_c + i * n + cj
            let c1 = c0 + n
            let c2 = c1 + n
            if alpha == 1.0 {
              c.unsafe_set(c0, c.unsafe_get(c0) + s00)
              c.unsafe_set(c0 + 1, c.unsafe_get(c0 + 1) + s01)
              c.unsafe_set(c0 + 2, c.unsafe_get(c0 + 2) + s02)
              c.unsafe_set(c0 + 3, c.unsafe_get(c0 + 3) + s03)
              c.unsafe_set(c1, c.unsafe_get(c1) + s10)
              c.unsafe_set(c1 + 1, c.unsafe_get(c1 + 1) + s11)
              c.unsafe_set(c1 + 2, c.unsafe_get(c1 + 2) + s12)
              c.unsafe_set(c1 + 3, c.unsafe_get(c1 + 3) + s13)
              c.unsafe_set(c2, c.unsafe_get(c2) + s20)
              c.unsafe_set(c2 + 1, c.unsafe_get(c2 + 1) + s21)
              c.unsafe_set(c2 + 2, c.unsafe_get(c2 + 2) + s22)
              c.unsafe_set(c2 + 3, c.unsafe_get(c2 + 3) + s23)
            } else {
              c.unsafe_set(c0, c.unsafe_get(c0) + alpha * s00)
              c.unsafe_set(c0 + 1, c.unsafe_get(c0 + 1) + alpha * s01)
              c.unsafe_set(c0 + 2, c.unsafe_get(c0 + 2) + alpha * s02)
              c.unsafe_set(c0 + 3, c.unsafe_get(c0 + 3) + alpha * s03)
              c.unsafe_set(c1, c.unsafe_get(c1) + alpha * s10)
              c.unsafe_set(c1 + 1, c.unsafe_get(c1 + 1) + alpha * s11)
              c.unsafe_set(c1 + 2, c.unsafe_get(c1 + 2) + alpha * s12)
              c.unsafe_set(c1 + 3, c.unsafe_get(c1 + 3) + alpha * s13)
              c.unsafe_set(c2, c.unsafe_get(c2) + alpha * s20)
              c.unsafe_set(c2 + 1, c.unsafe_get(c2 + 1) + alpha * s21)
              c.unsafe_set(c2 + 2, c.unsafe_get(c2 + 2) + alpha * s22)
              c.unsafe_set(c2 + 3, c.unsafe_get(c2 + 3) + alpha * s23)
            }
            i += 3
          }
          while i < i_end {
            let a0 = off_a + i * k_dim + k0
            let mut s0 = 0.0
            let mut s1 = 0.0
            let mut s2 = 0.0
            let mut s3 = 0.0
            for p = 0; p < kc; p = p + 1 {
              let bp = bp_base + p * 4
              let av = a.unsafe_get(a0 + p)
              s0 += av * b_pack.unsafe_get(bp)
              s1 += av * b_pack.unsafe_get(bp + 1)
              s2 += av * b_pack.unsafe_get(bp + 2)
              s3 += av * b_pack.unsafe_get(bp + 3)
            }
            let c0 = off_c + i * n + cj
            c.unsafe_set(c0, c.unsafe_get(c0) + alpha * s0)
            c.unsafe_set(c0 + 1, c.unsafe_get(c0 + 1) + alpha * s1)
            c.unsafe_set(c0 + 2, c.unsafe_get(c0 + 2) + alpha * s2)
            c.unsafe_set(c0 + 3, c.unsafe_get(c0 + 3) + alpha * s3)
            i += 1
          }
          jp += 4
        }
        if rem_n > 0 {
          let bp_base = jp * kc
          let cj = j0 + jp
          for i = i0; i < i_end; i = i + 1 {
            let a0 = off_a + i * k_dim + k0
            let c0 = off_c + i * n + cj
            let mut s0 = 0.0
            let mut s1 = 0.0
            let mut s2 = 0.0
            for p = 0; p < kc; p = p + 1 {
              let bp = bp_base + p * 4
              let av = a.unsafe_get(a0 + p)
              s0 += av * b_pack.unsafe_get(bp)
              s1 += av * b_pack.unsafe_get(bp + 1)
              s2 += av * b_pack.unsafe_get(bp + 2)
            }
            c.unsafe_set(c0, c.unsafe_get(c0) + alpha * s0)
            if rem_n > 1 {
              c.unsafe_set(c0 + 1, c.unsafe_get(c0 + 1) + alpha * s1)
            }
            if rem_n > 2 {
              c.unsafe_set(c0 + 2, c.unsafe_get(c0 + 2) + alpha * s2)
            }
          }
        }
        i0 += mc_tile
      }
      k0 += kc_tile
    }
    j0 += nc_tile
  }
}

///|
/// High-performance GEMM `C = alpha * A * B + beta * C` on flat row-major `FixedArray[Double]`.
/// Dispatches to native `@accel.dgemm_fast` when enabled and `m * n * k >= 2048`,
/// falling back to Pure MoonBit BLIS packed 3x4 GEMM.
pub fn dgemm_raw(
  m : Int,
  n : Int,
  k_dim : Int,
  alpha : Double,
  a : FixedArray[Double],
  b : FixedArray[Double],
  beta : Double,
  c : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  if m < 0 || n < 0 || k_dim < 0 {
    raise @numeric.InvalidDimension("dgemm_raw: negative dimension")
  }
  if m.to_int64() * k_dim.to_int64() > a.length().to_int64() ||
    k_dim.to_int64() * n.to_int64() > b.length().to_int64() ||
    m.to_int64() * n.to_int64() > c.length().to_int64() {
    raise @numeric.InvalidDimension("dgemm_raw: buffer too small for dimensions")
  }
  if m == 0 || n == 0 {
    return
  }
  let a_safe = if physical_equal(a, c) { a.copy() } else { a }
  let b_safe = if physical_equal(b, c) { b.copy() } else { b }
  if @accel.is_enabled() &&
    m.to_int64() * n.to_int64() * k_dim.to_int64() >= 2048L {
    if @accel.dgemm_fast(m, n, k_dim, alpha, a_safe, b_safe, beta, c) == 0 {
      return
    }
  }
  dgemm_pure_offset(m, n, k_dim, alpha, a_safe, 0, b_safe, 0, beta, c, 0)
}

///|
/// High-performance matrix multiply accumulating `C += A * B`.
pub fn mat_mul_accum_raw(
  a : FixedArray[Double],
  b : FixedArray[Double],
  c : FixedArray[Double],
  m : Int,
  k_dim : Int,
  n : Int,
) -> Unit raise @numeric.NumericError {
  dgemm_raw(m, n, k_dim, 1.0, a, b, 1.0, c)
}

///|
/// Cache-friendly matrix multiplication writing into caller-supplied output `out`.
pub fn Matrix::mat_mul_into(
  self : Matrix,
  other : Matrix,
  out : Matrix,
) -> Unit raise @numeric.NumericError {
  if self.cols != other.rows {
    raise @numeric.InvalidDimension(
      "Matrix::mat_mul_into: inner dimension mismatch (\{self.rows}x\{self.cols} * \{other.rows}x\{other.cols})",
    )
  }
  if out.rows != self.rows || out.cols != other.cols {
    raise @numeric.InvalidDimension(
      "Matrix::mat_mul_into: output shape mismatch (expected \{self.rows}x\{other.cols}, got \{out.rows}x\{out.cols})",
    )
  }
  let m = self.rows
  let k_dim = self.cols
  let n = other.cols
  dgemm_raw(m, n, k_dim, 1.0, self.data, other.data, 0.0, out.data)
}

///|
/// Matrix multiplication `self * other`.
pub fn Matrix::mat_mul(
  self : Matrix,
  other : Matrix,
) -> Matrix raise @numeric.NumericError {
  if self.cols != other.rows {
    raise @numeric.InvalidDimension(
      "Matrix::mat_mul: inner dimension mismatch (\{self.rows}x\{self.cols} * \{other.rows}x\{other.cols})",
    )
  }
  let out = Matrix::zeros(self.rows, other.cols)
  dgemm_raw(
    self.rows,
    other.cols,
    self.cols,
    1.0,
    self.data,
    other.data,
    0.0,
    out.data,
  )
  out
}

///|
/// Matrix-vector product `self * x` with `Array[Double]` (4-row unrolled).
pub fn Matrix::mat_vec(
  self : Matrix,
  x : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if self.cols != x.length() {
    raise @numeric.InvalidDimension(
      "Matrix::mat_vec: dimension mismatch (\{self.cols} vs \{x.length()})",
    )
  }
  let m = self.rows
  let n = self.cols
  let a = self.data
  let out = Array::make(m, 0.0)
  let mut i = 0
  while i + 3 < m {
    let r0 = i * n
    let r1 = r0 + n
    let r2 = r1 + n
    let r3 = r2 + n
    let mut s0 = 0.0
    let mut s1 = 0.0
    let mut s2 = 0.0
    let mut s3 = 0.0
    for j = 0; j < n; j = j + 1 {
      let xj = x.unsafe_get(j)
      s0 += a.unsafe_get(r0 + j) * xj
      s1 += a.unsafe_get(r1 + j) * xj
      s2 += a.unsafe_get(r2 + j) * xj
      s3 += a.unsafe_get(r3 + j) * xj
    }
    out.unsafe_set(i, s0)
    out.unsafe_set(i + 1, s1)
    out.unsafe_set(i + 2, s2)
    out.unsafe_set(i + 3, s3)
    i += 4
  }
  while i < m {
    let off = i * n
    let mut sum = 0.0
    for j = 0; j < n; j = j + 1 {
      sum += a.unsafe_get(off + j) * x.unsafe_get(j)
    }
    out.unsafe_set(i, sum)
    i += 1
  }
  out
}

///|
/// Matrix-vector product `self * x` with `@vector.Vector` (4-row unrolled).
pub fn Matrix::mul_vector(
  self : Matrix,
  x : @vector.Vector,
) -> @vector.Vector raise @numeric.NumericError {
  if self.cols != x.len() {
    raise @numeric.InvalidDimension(
      "Matrix::mul_vector: dimension mismatch (\{self.cols} vs \{x.len()})",
    )
  }
  let m = self.rows
  let n = self.cols
  let a = self.data
  let out = FixedArray::make(m, 0.0)
  let mut i = 0
  while i + 3 < m {
    let r0 = i * n
    let r1 = r0 + n
    let r2 = r1 + n
    let r3 = r2 + n
    let mut s0 = 0.0
    let mut s1 = 0.0
    let mut s2 = 0.0
    let mut s3 = 0.0
    for j = 0; j < n; j = j + 1 {
      let xj = x.unsafe_get(j)
      s0 += a.unsafe_get(r0 + j) * xj
      s1 += a.unsafe_get(r1 + j) * xj
      s2 += a.unsafe_get(r2 + j) * xj
      s3 += a.unsafe_get(r3 + j) * xj
    }
    out.unsafe_set(i, s0)
    out.unsafe_set(i + 1, s1)
    out.unsafe_set(i + 2, s2)
    out.unsafe_set(i + 3, s3)
    i += 4
  }
  while i < m {
    let off = i * n
    let mut sum = 0.0
    for j = 0; j < n; j = j + 1 {
      sum += a.unsafe_get(off + j) * x.unsafe_get(j)
    }
    out.unsafe_set(i, sum)
    i += 1
  }
  @vector.Vector::from_fixed(out)
}

///|
/// Trace of a square matrix.
pub fn Matrix::trace(self : Matrix) -> Double raise @numeric.NumericError {
  if !self.is_square() {
    raise @numeric.InvalidDimension("Matrix::trace: matrix must be square")
  }
  let mut s = 0.0
  for i = 0; i < self.rows; i = i + 1 {
    s += self.data[i * self.cols + i]
  }
  s
}

///|
/// Frobenius norm `sqrt(sum(a_ij^2))` with overflow-safe scaling.
pub fn Matrix::frobenius_norm(self : Matrix) -> Double {
  let n = self.data.length()
  if n == 0 {
    return 0.0
  }
  let mut scale = 0.0
  let mut ssq = 1.0
  for i = 0; i < n; i = i + 1 {
    let absxi = self.data[i].abs()
    if absxi != 0.0 {
      if scale < absxi {
        let r = scale / absxi
        ssq = 1.0 + ssq * r * r
        scale = absxi
      } else {
        let r = absxi / scale
        ssq += r * r
      }
    }
  }
  scale * ssq.sqrt()
}

///|
/// Matrix 1-norm (maximum absolute column sum) via row-major accumulation.
pub fn Matrix::norm_1(self : Matrix) -> Double {
  let r = self.rows
  let c = self.cols
  if r == 0 || c == 0 {
    return 0.0
  }
  let col_sums = FixedArray::make(c, 0.0)
  let a = self.data
  for i = 0; i < r; i = i + 1 {
    let off = i * c
    for j = 0; j < c; j = j + 1 {
      col_sums.unsafe_set(j, col_sums.unsafe_get(j) + a.unsafe_get(off + j).abs())
    }
  }
  let mut best = 0.0
  for j = 0; j < c; j = j + 1 {
    let v = col_sums.unsafe_get(j)
    if v > best {
      best = v
    }
  }
  best
}

///|
/// Matrix infinity-norm (maximum absolute row sum).
pub fn Matrix::norm_inf(self : Matrix) -> Double {
  let r = self.rows
  let c = self.cols
  let a = self.data
  let mut best = 0.0
  for i = 0; i < r; i = i + 1 {
    let off = i * c
    let mut row_sum = 0.0
    for j = 0; j < c; j = j + 1 {
      row_sum += a.unsafe_get(off + j).abs()
    }
    if row_sum > best {
      best = row_sum
    }
  }
  best
}

///|
/// Returns true if the matrix is square and `A[i, j] ~= A[j, i]`.
pub fn Matrix::is_symmetric(
  self : Matrix,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  if !self.is_square() {
    return false
  }
  for i = 0; i < self.rows; i = i + 1 {
    for j = i + 1; j < self.cols; j = j + 1 {
      if !@numeric.approx_eq(
          self.data[i * self.cols + j],
          self.data[j * self.cols + i],
          rtol~,
          atol~,
        ) {
        return false
      }
    }
  }
  true
}

///|
pub fn Matrix::approx_eq(
  self : Matrix,
  other : Matrix,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  if self.rows != other.rows || self.cols != other.cols {
    return false
  }
  for i = 0; i < self.data.length(); i = i + 1 {
    if !@numeric.approx_eq(self.data[i], other.data[i], rtol~, atol~) {
      return false
    }
  }
  true
}

///|
/// Zero-copy read-only view into a rectangular submatrix of a `Matrix`.
pub struct MatrixView {
  row_offset : Int
  col_offset : Int
  rows : Int
  cols : Int
  stride : Int
  data : FixedArray[Double]
}

///|
/// Creates a zero-copy `MatrixView` covering rows `[r0, r0 + nrows)` and cols `[c0, c0 + ncols)`.
pub fn Matrix::view(
  self : Matrix,
  r0 : Int,
  c0 : Int,
  nrows : Int,
  ncols : Int,
) -> MatrixView raise @numeric.NumericError {
  if r0 < 0 ||
    c0 < 0 ||
    nrows < 0 ||
    ncols < 0 ||
    r0 + nrows > self.rows ||
    c0 + ncols > self.cols {
    raise @numeric.BoundsError("Matrix::view: submatrix out of bounds")
  }
  {
    row_offset: r0,
    col_offset: c0,
    rows: nrows,
    cols: ncols,
    stride: self.cols,
    data: self.data,
  }
}

///|
pub fn MatrixView::rows(self : MatrixView) -> Int {
  self.rows
}

///|
pub fn MatrixView::cols(self : MatrixView) -> Int {
  self.cols
}

///|
pub fn MatrixView::get(
  self : MatrixView,
  r : Int,
  c : Int,
) -> Double raise @numeric.NumericError {
  if r < 0 || r >= self.rows || c < 0 || c >= self.cols {
    raise @numeric.BoundsError("MatrixView::get: out of bounds")
  }
  self.data[(self.row_offset + r) * self.stride + (self.col_offset + c)]
}

///|
pub fn MatrixView::subview(
  self : MatrixView,
  r0 : Int,
  c0 : Int,
  nrows : Int,
  ncols : Int,
) -> MatrixView raise @numeric.NumericError {
  if r0 < 0 ||
    c0 < 0 ||
    nrows < 0 ||
    ncols < 0 ||
    r0 + nrows > self.rows ||
    c0 + ncols > self.cols {
    raise @numeric.BoundsError("MatrixView::subview: out of bounds")
  }
  {
    row_offset: self.row_offset + r0,
    col_offset: self.col_offset + c0,
    rows: nrows,
    cols: ncols,
    stride: self.stride,
    data: self.data,
  }
}

///|
/// Materializes the view into an owned contiguous `Matrix`.
pub fn MatrixView::to_matrix(self : MatrixView) -> Matrix {
  let out = FixedArray::make(self.rows * self.cols, 0.0)
  for i = 0; i < self.rows; i = i + 1 {
    let src_off = (self.row_offset + i) * self.stride + self.col_offset
    let dst_off = i * self.cols
    for j = 0; j < self.cols; j = j + 1 {
      out[dst_off + j] = self.data[src_off + j]
    }
  }
  { rows: self.rows, cols: self.cols, data: out }
}
