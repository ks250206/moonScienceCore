///|
/// Pure no-op stubs for wasm / wasm-gc / js targets.

///|
fn ffi_accel_load(_path_utf8 : Bytes, _len : Int) -> Int {
  0
}

///|
fn ffi_accel_is_available() -> Int {
  0
}

///|
fn ffi_accel_has_lapack() -> Int {
  0
}

///|
fn ffi_accel_blas_dgemm(
  _m : Int,
  _n : Int,
  _k : Int,
  _alpha : Double,
  _a : FixedArray[Double],
  _b : FixedArray[Double],
  _beta : Double,
  _c : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_accel_dgemm_fast(
  _m : Int,
  _n : Int,
  _k : Int,
  _alpha : Double,
  _a : FixedArray[Double],
  _b : FixedArray[Double],
  _beta : Double,
  _c : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_accel_dgesv(
  _n : Int,
  _a_row : FixedArray[Double],
  _b_in : FixedArray[Double],
  _x_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_accel_dpotrf(
  _n : Int,
  _a_row : FixedArray[Double],
  _l_row_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_accel_dsyevd(
  _n : Int,
  _a_row : FixedArray[Double],
  _w_out : FixedArray[Double],
  _v_row_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_accel_dgesdd(
  _m : Int,
  _n : Int,
  _a_row : FixedArray[Double],
  _u_row_out : FixedArray[Double],
  _s_out : FixedArray[Double],
  _vt_row_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_accel_qr(
  _m : Int,
  _n : Int,
  _a_row : FixedArray[Double],
  _q_row_out : FixedArray[Double],
  _r_row_out : FixedArray[Double],
) -> Int {
  -1
}
