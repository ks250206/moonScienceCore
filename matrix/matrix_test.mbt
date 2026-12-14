///|
test "Mat3 inverse, multiplication, and solve" {
  let m = @matrix.Mat3::new(1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0)
  assert_true(@numeric.approx_eq(m.det(), 1.0))
  let inv = m.inv()
  assert_true((m * inv).approx_eq(@matrix.Mat3::identity(), atol=1.0e-12))
  let b = @vector.Vec3::new(14.0, 14.0, 17.0)
  let x = m.solve(b)
  assert_true(m.mul_vec3(x).approx_eq(b, atol=1.0e-12))
}

///|
test "Matrix operations and zero-copy MatrixView" {
  let a = @matrix.Matrix::from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  let b = @matrix.Matrix::from_rows([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
  let c = a.mat_mul(b)
  assert_eq(c.shape(), (2, 2))
  assert_true(@numeric.approx_eq(c.get(0, 0), 58.0))
  assert_true(@numeric.approx_eq(c.get(0, 1), 64.0))
  assert_true(@numeric.approx_eq(c.get(1, 0), 139.0))
  assert_true(@numeric.approx_eq(c.get(1, 1), 154.0))
  let v = a.view(0, 1, 2, 2)
  assert_true(@numeric.approx_eq(v.get(0, 0), 2.0))
  assert_true(@numeric.approx_eq(v.get(1, 1), 6.0))
  let sub = v.to_matrix()
  assert_true(
    sub.approx_eq(@matrix.Matrix::from_rows([[2.0, 3.0], [5.0, 6.0]])),
  )
}
