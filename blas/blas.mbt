///|
/// Optional OpenBLAS / LAPACK native acceleration layer with automatic Pure MoonBit fallback.
///
/// Delegates to `ks250206/moonScienceCore/internal/accel`:
/// - On `native` and `llvm` targets, dynamically loads OpenBLAS / MKL / Apple Accelerate /
///   Netlib LAPACK (via `MOONSCI_BLAS_LIB`, explicit `load(path)`, or standard OS library paths),
///   and accelerates `mat_mul` / `dgemm` with built-in SIMD-packed `dgemm_fast` even when no
///   external BLAS library is installed.
/// - On `wasm-gc`, `wasm`, and `js` — or whenever `set_enabled(false)` is active — all functions
///   transparently run Pure MoonBit BLIS GEMM and `@linalg`.

///|
/// Explicitly loads an OpenBLAS / LAPACK shared library from `path` (native/llvm only).
/// Returns `true` if BLAS symbols were successfully resolved.
pub fn load(path : String) -> Bool {
  @accel.load(path)
}

///|
/// Enables or disables native BLAS/LAPACK dispatch (useful for A/B benchmarking and debugging).
pub fn set_enabled(enabled : Bool) -> Unit {
  @accel.set_enabled(enabled)
}

///|
/// Returns whether native BLAS/LAPACK dispatch is currently enabled.
pub fn is_enabled() -> Bool {
  @accel.is_enabled()
}

///|
/// Returns `true` if an external native BLAS library is loaded and enabled.
pub fn is_available() -> Bool {
  @accel.is_blas_available()
}

///|
/// Returns `true` if native LAPACK routines (`dgesv`, `dsyevd`, `dgesdd`, `dpotrf`, `dgeqrf`) are available and enabled.
pub fn has_lapack() -> Bool {
  @accel.has_lapack()
}

///|
/// Human-readable active backend identifier (`"openblas/lapack"`, `"openblas/blas-only"`, or `"pure-moonbit"`).
pub fn backend_name() -> String {
  if !@accel.is_blas_available() {
    "pure-moonbit"
  } else if @accel.has_lapack() {
    "openblas/lapack"
  } else {
    "openblas/blas-only"
  }
}

///|
/// Accelerated dense matrix multiplication `C = A * B`.
/// Dispatches directly to `@accel.dgemm_fast` (OpenBLAS or built-in SIMD GEMM) when enabled,
/// falling back to Pure MoonBit BLIS GEMM.
pub fn mat_mul(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if a.cols() != b.rows() {
    raise @numeric.InvalidDimension(
      "blas::mat_mul: incompatible shapes (\{a.rows()}x\{a.cols()}) and (\{b.rows()}x\{b.cols()})",
    )
  }
  let m = a.rows()
  let k = a.cols()
  let n = b.cols()
  let out = @matrix.Matrix::zeros(m, n)
  if @accel.is_enabled() {
    let rc = @accel.dgemm_fast(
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
  @matrix.dgemm_pure_offset(
    m,
    n,
    k,
    1.0,
    a.raw_data(),
    0,
    b.raw_data(),
    0,
    0.0,
    out.raw_data(),
    0,
  )
  out
}

///|
/// In-place BLAS Level 3 GEMM: `c = alpha * a * b + beta * c`.
/// Scales `c` in-place without allocating a temporary product matrix and safely handles aliased `c == a` or `c == b`.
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
  if @accel.is_enabled() {
    let rc = @accel.dgemm_fast(m, n, k, alpha, a_raw, b_raw, beta, c_raw)
    if rc == 0 {
      return
    }
  }
  @matrix.dgemm_pure_offset(m, n, k, alpha, a_raw, 0, b_raw, 0, beta, c_raw, 0)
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
  if @accel.has_lapack() && n > 0 {
    let b_fix = FixedArray::makei(n, fn(i) { b.unsafe_get(i) })
    let x_fix = FixedArray::make(n, 0.0)
    let rc = @accel.lapack_dgesv(n, a.raw_data(), b_fix, x_fix)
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
  if @accel.has_lapack() && n > 0 {
    let l_mat = @matrix.Matrix::zeros(n, n)
    let rc = @accel.lapack_dpotrf(n, a.raw_data(), l_mat.raw_data())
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
  if @accel.has_lapack() && m > 0 && n > 0 {
    let k = if m < n { m } else { n }
    let q_mat = @matrix.Matrix::zeros(m, k)
    let r_mat = @matrix.Matrix::zeros(k, n)
    let rc = @accel.lapack_qr(m, n, a.raw_data(), q_mat.raw_data(), r_mat.raw_data())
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
  if @accel.has_lapack() && n > 0 {
    let w_fix = FixedArray::make(n, 0.0)
    let v_mat = @matrix.Matrix::zeros(n, n)
    let rc = @accel.lapack_dsyevd(n, a.raw_data(), w_fix, v_mat.raw_data())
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
  if @accel.has_lapack() && m > 0 && n > 0 {
    let k = if m < n { m } else { n }
    let u_mat = @matrix.Matrix::zeros(m, k)
    let s_fix = FixedArray::make(k, 0.0)
    let vt_mat = @matrix.Matrix::zeros(k, n)
    let rc = @accel.lapack_dgesdd(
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
