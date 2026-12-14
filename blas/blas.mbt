///|
/// Optional OpenBLAS / LAPACK native acceleration layer with automatic Pure MoonBit fallback.
///
/// On `native` and `llvm` targets, dynamically loads OpenBLAS / MKL / Apple Accelerate /
/// Netlib LAPACK (via `MOONSCI_BLAS_LIB`, explicit `load(path)`, or standard OS library paths).
/// On `wasm-gc`, `wasm`, and `js` — or whenever no native BLAS library is found or `set_enabled(false)`
/// is set — all functions transparently delegate to Pure MoonBit `@matrix` and `@linalg`.

///|
let enabled_flag : Ref[Bool] = Ref(true)

///|
/// Explicitly loads an OpenBLAS / LAPACK shared library from `path` (native/llvm only).
/// Returns `true` if BLAS symbols were successfully resolved.
pub fn load(path : String) -> Bool {
  let bytes = @utf8.encode(path)
  ffi_blas_load(bytes, bytes.length()) != 0
}

///|
/// Enables or disables native BLAS/LAPACK dispatch (useful for A/B benchmarking and debugging).
pub fn set_enabled(enabled : Bool) -> Unit {
  enabled_flag.val = enabled
}

///|
/// Returns whether native BLAS/LAPACK dispatch is currently enabled.
pub fn is_enabled() -> Bool {
  enabled_flag.val
}

///|
/// Returns `true` if a native BLAS library is loaded and enabled.
pub fn is_available() -> Bool {
  enabled_flag.val && ffi_blas_is_available() != 0
}

///|
/// Returns `true` if native LAPACK routines (`dgesv`, `dsyevd`, `dgesdd`, `dpotrf`, `dgeqrf`) are available and enabled.
pub fn has_lapack() -> Bool {
  enabled_flag.val && ffi_blas_has_lapack() != 0
}

///|
/// Human-readable active backend identifier (`"openblas/lapack"`, `"openblas/blas-only"`, or `"pure-moonbit"`).
pub fn backend_name() -> String {
  if !enabled_flag.val || ffi_blas_is_available() == 0 {
    "pure-moonbit"
  } else if ffi_blas_has_lapack() != 0 {
    "openblas/lapack"
  } else {
    "openblas/blas-only"
  }
}

///|
/// Accelerated dense matrix multiplication `C = A * B`.
/// Dispatches directly to `cblas_dgemm` / `dgemm_` with zero copy when available,
/// falling back to Pure MoonBit `@matrix.Matrix::mat_mul`.
pub fn mat_mul(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if a.cols() != b.rows() {
    raise @numeric.InvalidDimension(
      "blas::mat_mul: incompatible shapes (\{a.rows()}x\{a.cols()}) and (\{b.rows()}x\{b.cols()})",
    )
  }
  if is_available() {
    let m = a.rows()
    let k = a.cols()
    let n = b.cols()
    let out = @matrix.Matrix::zeros(m, n)
    let rc = ffi_blas_dgemm(
      m,
      n,
      k,
      1.0,
      a.raw_data(),
      b.raw_data(),
      0.0,
      out.raw_data(),
    )
    if rc == 0 {
      return out
    }
  }
  a.mat_mul(b)
}

///|
/// In-place BLAS Level 3 GEMM: `c = alpha * a * b + beta * c`.
pub fn dgemm(
  alpha : Double,
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  beta : Double,
  c : @matrix.Matrix,
) -> Unit raise @numeric.NumericError {
  if a.cols() != b.rows() || c.rows() != a.rows() || c.cols() != b.cols() {
    raise @numeric.InvalidDimension(
      "blas::dgemm: incompatible shapes A(\{a.rows()}x\{a.cols()}), B(\{b.rows()}x\{b.cols()}), C(\{c.rows()}x\{c.cols()})",
    )
  }
  let m = a.rows()
  let k = a.cols()
  let n = b.cols()
  if is_available() {
    let c_raw = c.raw_data()
    let a_raw = if physical_equal(a.raw_data(), c_raw) {
      a.raw_data().copy()
    } else {
      a.raw_data()
    }
    let b_raw = if physical_equal(b.raw_data(), c_raw) {
      b.raw_data().copy()
    } else {
      b.raw_data()
    }
    let rc = ffi_blas_dgemm(m, n, k, alpha, a_raw, b_raw, beta, c_raw)
    if rc == 0 {
      return
    }
  }
  // Pure MoonBit fallback
  let prod = a.mat_mul(b)
  let p_raw = prod.raw_data()
  let c_raw = c.raw_data()
  let total = m * n
  if beta == 0.0 {
    for i = 0; i < total; i = i + 1 {
      c_raw.unsafe_set(i, alpha * p_raw.unsafe_get(i))
    }
  } else {
    for i = 0; i < total; i = i + 1 {
      c_raw.unsafe_set(i, alpha * p_raw.unsafe_get(i) + beta * c_raw.unsafe_get(i))
    }
  }
}

///|
/// Accelerated dense linear solve `A * x = b` via LAPACK `dgesv_`,
/// with transparent fallback to Pure MoonBit `@linalg.solve`.
pub fn solve(
  a : @matrix.Matrix,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if !a.is_square() || b.length() != a.rows() {
    raise @numeric.InvalidDimension(
      "blas::solve: incompatible dimensions (\{a.rows()}x\{a.cols()}) and rhs length \{b.length()}",
    )
  }
  let n = a.rows()
  if has_lapack() && n > 0 {
    let b_fix = FixedArray::makei(n, fn(i) { b.unsafe_get(i) })
    let x_fix = FixedArray::make(n, 0.0)
    let rc = ffi_lapack_dgesv(n, a.raw_data(), b_fix, x_fix)
    if rc == 0 {
      return Array::makei(n, fn(i) { x_fix.unsafe_get(i) })
    } else if rc > 0 {
      raise @numeric.SingularMatrix("blas::solve: matrix is singular (info=\{rc})")
    }
  }
  @linalg.solve(a, b)
}

///|
/// Accelerated Cholesky factorization `A = L * L^T` via LAPACK `dpotrf_`,
/// with transparent fallback to Pure MoonBit `@linalg.cholesky`.
pub fn cholesky(
  a : @matrix.Matrix,
) -> @linalg.CholeskyResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("blas::cholesky: matrix must be square")
  }
  let n = a.rows()
  if has_lapack() && n > 0 {
    let l_mat = @matrix.Matrix::zeros(n, n)
    let rc = ffi_lapack_dpotrf(n, a.raw_data(), l_mat.raw_data())
    if rc == 0 {
      return @linalg.CholeskyResult::new(l_mat)
    } else if rc > 0 {
      raise @numeric.NotPositiveDefinite(
        "blas::cholesky: leading minor of order \{rc} is not positive definite",
      )
    }
  }
  @linalg.cholesky(a)
}

///|
/// Accelerated reduced QR factorization `A = Q * R` via LAPACK `dgeqrf_` + `dorgqr_`,
/// with transparent fallback to Pure MoonBit `@linalg.qr`.
pub fn qr(
  a : @matrix.Matrix,
) -> @linalg.QrResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if m < n {
    raise @numeric.InvalidDimension("blas::qr: expected rows >= cols")
  }
  if has_lapack() && m > 0 && n > 0 {
    let k = if m < n { m } else { n }
    let q_mat = @matrix.Matrix::zeros(m, k)
    let r_mat = @matrix.Matrix::zeros(k, n)
    let rc = ffi_lapack_qr(m, n, a.raw_data(), q_mat.raw_data(), r_mat.raw_data())
    if rc == 0 {
      return @linalg.QrResult::new(q_mat, r_mat)
    }
  }
  @linalg.qr(a)
}

///|
/// Accelerated symmetric eigendecomposition `A * V = V * diag(w)` via LAPACK `dsyevd_` (or `dsyev_`),
/// with transparent fallback to Pure MoonBit `@linalg.eigh`.
pub fn eigh(
  a : @matrix.Matrix,
) -> @linalg.EighResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("blas::eigh: matrix must be square")
  }
  let n = a.rows()
  if has_lapack() && n > 0 {
    let w_fix = FixedArray::make(n, 0.0)
    let v_mat = @matrix.Matrix::zeros(n, n)
    let rc = ffi_lapack_dsyevd(n, a.raw_data(), w_fix, v_mat.raw_data())
    if rc == 0 {
      let w = Array::makei(n, fn(i) { w_fix.unsafe_get(i) })
      return @linalg.EighResult::new(w, v_mat)
    }
  }
  @linalg.eigh(a)
}

///|
/// Accelerated thin SVD `A = U * diag(s) * Vt` via LAPACK `dgesdd_` (or `dgesvd_`),
/// with transparent fallback to Pure MoonBit `@linalg.svd`.
pub fn svd(
  a : @matrix.Matrix,
) -> @linalg.SvdResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if has_lapack() && m > 0 && n > 0 {
    let k = if m < n { m } else { n }
    let u_mat = @matrix.Matrix::zeros(m, k)
    let s_fix = FixedArray::make(k, 0.0)
    let vt_mat = @matrix.Matrix::zeros(k, n)
    let rc = ffi_lapack_dgesdd(
      m,
      n,
      a.raw_data(),
      u_mat.raw_data(),
      s_fix,
      vt_mat.raw_data(),
    )
    if rc == 0 {
      let s = Array::makei(k, fn(i) { s_fix.unsafe_get(i) })
      return @linalg.SvdResult::new(u_mat, s, vt_mat)
    }
  }
  @linalg.svd(a)
}
