///|
test "spatial: general non-orthogonal hexagonal/triclinic BoxSize::Lattice KD-Tree" {
  // Hexagonal 3D crystal lattice: a = (4, 0, 0), b = (2, 2*sqrt(3), 0), c = (0, 0, 6)
  // Columns of Mat3 are lattice vectors a, b, c
  let s3 = (3.0).sqrt()
  let h = @matrix.Mat3::from_cols(
    @vector.Vec3::new(4.0, 0.0, 0.0),
    @vector.Vec3::new(2.0, 2.0 * s3, 0.0),
    @vector.Vec3::new(0.0, 0.0, 6.0),
  )
  // Place atom 0 at origin (0,0,0) and atom 1 at fractional (0.95, 0.95, 0.0)
  // Displacement in fractional is (-0.05, -0.05, 0.0):
  // Cartesian vector = -0.05*(a + b) = (-0.3, -0.1*sqrt(3), 0), norm = sqrt(0.09 + 0.03) = sqrt(0.12)
  let p1 = h.mul_vec3(@vector.Vec3::new(0.95, 0.95, 0.0))
  let p2 = h.mul_vec3(@vector.Vec3::new(0.5, 0.5, 0.5))
  let tree = @spatial.KdTree::new(
    [[0.0, 0.0, 0.0], [p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z]],
    boxsize=@spatial.BoxSize::Lattice(h),
  )
  let nn = tree.knn([0.0, 0.0, 0.0], 2)
  assert_eq(nn[0].index, 0)
  assert_eq(nn[1].index, 1)
  assert_true(@numeric.approx_eq(nn[1].distance, (0.12).sqrt(), atol=1.0e-12))

  let hits = tree.radius_search([0.0, 0.0, 0.0], 0.4)
  assert_eq(hits.length(), 2)
}
