///|
test "ComplexMatrix arithmetic, adjoint, and Hermitian check" {
  let c = @complex.Complex::new
  let a = @matrix.ComplexMatrix::from_rows([
    [c(2.0, 0.0), c(1.0, -3.0)],
    [c(1.0, 3.0), c(5.0, 0.0)],
  ])
  assert_true(a.is_hermitian())
  let ah = a.adjoint()
  let diff = a.sub(ah)
  assert_true(diff.frobenius_norm() < 1.0e-14)
  let tr = a.trace()
  assert_true((tr.re - 7.0).abs() < 1.0e-14 && tr.im.abs() < 1.0e-14)

  let b = @matrix.ComplexMatrix::from_rows([
    [c(1.0, 2.0), c(0.0, -1.0)],
    [c(3.0, 0.0), c(2.0, 1.0)],
  ])
  let ab = a.mat_mul(b)
  // Row 0, Col 0: (2)(1+2i) + (1-3i)(3) = 2+4i + 3-9i = 5-5i
  let e00 = ab.get(0, 0)
  assert_true((e00.re - 5.0).abs() < 1.0e-13 && (e00.im + 5.0).abs() < 1.0e-13)
}
