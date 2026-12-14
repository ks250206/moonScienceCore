///|
test "Quaternion rotation and matrix roundtrip" {
  let q = @geometry.Quaternion::from_axis_angle(
    @vector.Vec3::unit_z(),
    @numeric.PI * 0.5,
  )
  let rotated = q.rotate_vec3(@vector.Vec3::unit_x())
  assert_true(rotated.approx_eq(@vector.Vec3::unit_y(), atol=1.0e-12))
  let r = q.to_rotation_matrix()
  assert_true(r.mul_vec3(@vector.Vec3::unit_x()).approx_eq(@vector.Vec3::unit_y(), atol=1.0e-12))
  let q2 = @geometry.Quaternion::from_rotation_matrix(r)
  assert_true(q2.rotate_vec3(@vector.Vec3::unit_x()).approx_eq(@vector.Vec3::unit_y(), atol=1.0e-12))
}

///|
test "SLERP midpoint and Transform3D inverse" {
  let q0 = @geometry.Quaternion::identity()
  let q1 = @geometry.Quaternion::from_axis_angle(@vector.Vec3::unit_z(), @numeric.PI * 0.5)
  let qm = q0.slerp(q1, 0.5)
  let v = qm.rotate_vec3(@vector.Vec3::unit_x())
  let inv_s2 = 1.0 / @numeric.SQRT_2
  assert_true(v.approx_eq(@vector.Vec3::new(inv_s2, inv_s2, 0.0), atol=1.0e-12))

  let tf = @geometry.Transform3D::from_rotation_translation(
    q1,
    @vector.Vec3::new(1.0, 2.0, 3.0),
  )
  let p = @vector.Vec3::new(4.0, -1.0, 2.0)
  let p_back = tf.inverse().apply(tf.apply(p))
  assert_true(p_back.approx_eq(p, atol=1.0e-12))
}
