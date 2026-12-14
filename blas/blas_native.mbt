///|
/// Native & LLVM backend FFI bindings to optional OpenBLAS / LAPACK dynamic stub.

///|
#borrow(path_utf8)
extern "C" fn ffi_blas_load(path_utf8 : Bytes, len : Int) -> Int = "moonsci_blas_load"

///|
extern "C" fn ffi_blas_is_available() -> Int = "moonsci_blas_is_available"

///|
extern "C" fn ffi_blas_has_lapack() -> Int = "moonsci_blas_has_lapack"

///|
#borrow(a, b, c)
extern "C" fn ffi_blas_dgemm(
  m : Int,
  n : Int,
  k : Int,
  alpha : Double,
  a : FixedArray[Double],
  b : FixedArray[Double],
  beta : Double,
  c : FixedArray[Double],
) -> Int = "moonsci_blas_dgemm"

///|
#borrow(a_row, b_in, x_out)
extern "C" fn ffi_lapack_dgesv(
  n : Int,
  a_row : FixedArray[Double],
  b_in : FixedArray[Double],
  x_out : FixedArray[Double],
) -> Int = "moonsci_lapack_dgesv"

///|
#borrow(a_row, l_row_out)
extern "C" fn ffi_lapack_dpotrf(
  n : Int,
  a_row : FixedArray[Double],
  l_row_out : FixedArray[Double],
) -> Int = "moonsci_lapack_dpotrf"

///|
#borrow(a_row, w_out, v_row_out)
extern "C" fn ffi_lapack_dsyevd(
  n : Int,
  a_row : FixedArray[Double],
  w_out : FixedArray[Double],
  v_row_out : FixedArray[Double],
) -> Int = "moonsci_lapack_dsyevd"

///|
#borrow(a_row, u_row_out, s_out, vt_row_out)
extern "C" fn ffi_lapack_dgesdd(
  m : Int,
  n : Int,
  a_row : FixedArray[Double],
  u_row_out : FixedArray[Double],
  s_out : FixedArray[Double],
  vt_row_out : FixedArray[Double],
) -> Int = "moonsci_lapack_dgesdd"

///|
#borrow(a_row, q_row_out, r_row_out)
extern "C" fn ffi_lapack_qr(
  m : Int,
  n : Int,
  a_row : FixedArray[Double],
  q_row_out : FixedArray[Double],
  r_row_out : FixedArray[Double],
) -> Int = "moonsci_lapack_qr"
