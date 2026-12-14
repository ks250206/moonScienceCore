///|
/// Pure fallback stubs for wasm / wasm-gc / js targets where native BLAS is absent.

///|
fn ffi_blas_load(_path_utf8 : Bytes, _len : Int) -> Int {
  0
}

///|
fn ffi_blas_is_available() -> Int {
  0
}

///|
fn ffi_blas_has_lapack() -> Int {
  0
}

///|
fn ffi_blas_dgemm(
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
fn ffi_lapack_dgesv(
  _n : Int,
  _a_row : FixedArray[Double],
  _b_in : FixedArray[Double],
  _x_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_lapack_dpotrf(
  _n : Int,
  _a_row : FixedArray[Double],
  _l_row_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_lapack_dsyevd(
  _n : Int,
  _a_row : FixedArray[Double],
  _w_out : FixedArray[Double],
  _v_row_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_lapack_dgesdd(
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
fn ffi_lapack_qr(
  _m : Int,
  _n : Int,
  _a_row : FixedArray[Double],
  _q_row_out : FixedArray[Double],
  _r_row_out : FixedArray[Double],
) -> Int {
  -1
}
