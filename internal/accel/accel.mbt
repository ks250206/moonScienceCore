///|
/// Shared internal native acceleration layer for moonScienceCore.
///
/// On `native` and `llvm` targets:
///   1. Dynamically loads OpenBLAS / MKL / Apple Accelerate / Netlib LAPACK when present.
///   2. Provides a built-in zero-dependency SIMD-accelerated (runtime-dispatched
///      AVX-512 / AVX2+FMA / portable C99 restrict) BLIS-packed `dgemm` kernel.
/// On `wasm`, `wasm-gc`, and `js`, or when `set_enabled(false)` is active, all calls
/// return `-1` / `false` so callers execute Pure MoonBit kernels with zero overhead.

///|
let enabled_flag : Ref[Bool] = Ref(true)

///|
pub fn load(path : String) -> Bool {
  let bytes = @utf8.encode(path)
  ffi_accel_load(bytes, bytes.length()) != 0
}

///|
pub fn set_enabled(enabled : Bool) -> Unit {
  enabled_flag.val = enabled
}

///|
pub fn is_enabled() -> Bool {
  enabled_flag.val
}

///|
pub fn is_blas_available() -> Bool {
  enabled_flag.val && ffi_accel_is_available() != 0
}

///|
pub fn has_lapack() -> Bool {
  enabled_flag.val && ffi_accel_has_lapack() != 0
}

///|
pub fn dgemm_blas(
  m : Int,
  n : Int,
  k : Int,
  alpha : Double,
  a : FixedArray[Double],
  b : FixedArray[Double],
  beta : Double,
  c : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_blas_dgemm(m, n, k, alpha, a, b, beta, c)
}

///|
/// Fast native GEMM (`C = alpha * A * B + beta * C`): uses external OpenBLAS if loaded,
/// otherwise uses built-in runtime-dispatched AVX-512 / AVX2+FMA / C99 packed GEMM.
/// Returns 0 on success, -1 if disabled or non-native target.
pub fn dgemm_fast(
  m : Int,
  n : Int,
  k : Int,
  alpha : Double,
  a : FixedArray[Double],
  b : FixedArray[Double],
  beta : Double,
  c : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_dgemm_fast(m, n, k, alpha, a, b, beta, c)
}

///|
pub fn lapack_dgesv(
  n : Int,
  a_row : FixedArray[Double],
  b_in : FixedArray[Double],
  x_out : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_dgesv(n, a_row, b_in, x_out)
}

///|
pub fn lapack_dpotrf(
  n : Int,
  a_row : FixedArray[Double],
  l_row_out : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_dpotrf(n, a_row, l_row_out)
}

///|
pub fn lapack_dsyevd(
  n : Int,
  a_row : FixedArray[Double],
  w_out : FixedArray[Double],
  v_row_out : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_dsyevd(n, a_row, w_out, v_row_out)
}

///|
pub fn lapack_dgesdd(
  m : Int,
  n : Int,
  a_row : FixedArray[Double],
  u_row_out : FixedArray[Double],
  s_out : FixedArray[Double],
  vt_row_out : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_dgesdd(m, n, a_row, u_row_out, s_out, vt_row_out)
}

///|
pub fn lapack_qr(
  m : Int,
  n : Int,
  a_row : FixedArray[Double],
  q_row_out : FixedArray[Double],
  r_row_out : FixedArray[Double],
) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_accel_qr(m, n, a_row, q_row_out, r_row_out)
}
