///|
test "Vec2 and Vec3 operations" {
  let a = @vector.Vec3::new(1.0, 2.0, 3.0)
  let b = @vector.Vec3::new(4.0, 5.0, 6.0)
  assert_true(@numeric.approx_eq(a.dot(b), 32.0))
  let c = a.cross(b)
  assert_true(c.approx_eq(@vector.Vec3::new(-3.0, 6.0, -3.0)))
  // Cross product is orthogonal to both inputs
  assert_true(@numeric.approx_eq(c.dot(a), 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(c.dot(b), 0.0, atol=1.0e-12))
  // Angle between unit_x and unit_y is pi/2
  assert_true(
    @numeric.approx_eq(
      @vector.Vec3::unit_x().angle(@vector.Vec3::unit_y()),
      @numeric.PI * 0.5,
    ),
  )
  let v2 = @vector.Vec2::unit_x().rotate(@numeric.PI * 0.5)
  assert_true(v2.approx_eq(@vector.Vec2::unit_y(), atol=1.0e-12))
}

///|
test "Vector norms and overflow safety" {
  let v = @vector.Vector::new([3.0, -4.0, 0.0])
  assert_true(@numeric.approx_eq(v.norm_l1(), 7.0))
  assert_true(@numeric.approx_eq(v.norm_l2(), 5.0))
  assert_true(@numeric.approx_eq(v.norm_inf(), 4.0))
  // Overflow-safe L2 norm
  let big = @vector.Vector::new([3.0e200, 4.0e200])
  assert_true(@numeric.approx_eq(big.norm_l2(), 5.0e200, rtol=1.0e-12))
  // AXPY in place
  let w = v.copy()
  w.axpy_in_place(2.0, @vector.Vector::new([1.0, 1.0, 1.0]))
  assert_true(w.approx_eq(@vector.Vector::new([5.0, -2.0, 2.0])))
}
