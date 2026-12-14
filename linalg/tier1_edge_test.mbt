///|
test "sqrtm zero and singular PSD and small-scale null_space" {
  let z = @matrix.Matrix::zeros(2, 2)
  let sz = @linalg.sqrtm(z)
  assert_true(sz.frobenius_norm() < 1.0e-14)

  let psd = @matrix.Matrix::from_rows([[4.0, 0.0], [0.0, 0.0]])
  let spsd = @linalg.sqrtm(psd)
  assert_true((spsd.get(0, 0) - 2.0).abs() < 1.0e-12)
  assert_true(spsd.get(1, 1).abs() < 1.0e-12)

  // Scale-invariant null_space for tiny singular matrix 1e-12 * [[1, 2], [2, 4]]
  let tiny = @matrix.Matrix::from_rows([[1.0e-12, 2.0e-12], [2.0e-12, 4.0e-12]])
  let ns = @linalg.null_space(tiny)
  assert_eq(ns.cols(), 1)
  let v0 = ns.get(0, 0)
  let v1 = ns.get(1, 0)
  assert_true((v0 + 2.0 * v1).abs() < 1.0e-12)
}
