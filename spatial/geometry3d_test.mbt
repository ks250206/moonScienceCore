///|
test "spatial::convex_hull_3d unit cube + interior point" {
  let pts = [
    @vector.Vec3::new(0.0, 0.0, 0.0),
    @vector.Vec3::new(1.0, 0.0, 0.0),
    @vector.Vec3::new(0.0, 1.0, 0.0),
    @vector.Vec3::new(1.0, 1.0, 0.0),
    @vector.Vec3::new(0.0, 0.0, 1.0),
    @vector.Vec3::new(1.0, 0.0, 1.0),
    @vector.Vec3::new(0.0, 1.0, 1.0),
    @vector.Vec3::new(1.0, 1.0, 1.0),
    @vector.Vec3::new(0.5, 0.5, 0.5), // strictly interior
    @vector.Vec3::new(0.25, 0.6, 0.4), // strictly interior
  ]
  let hull = @spatial.convex_hull_3d(pts)
  // Unit cube has 8 hull vertices, 12 triangular faces, surface area 6, volume 1
  assert_eq(hull.vertices.length(), 8)
  assert_eq(hull.faces.length(), 12)
  assert_true(@numeric.approx_eq(hull.area, 6.0, atol=1.0e-10))
  assert_true(@numeric.approx_eq(hull.volume, 1.0, atol=1.0e-10))
}

///|
test "spatial::delaunay_3d unit cube + interior point volume conservation" {
  let pts = [
    @vector.Vec3::new(0.0, 0.0, 0.0),
    @vector.Vec3::new(1.0, 0.0, 0.0),
    @vector.Vec3::new(0.0, 1.0, 0.0),
    @vector.Vec3::new(1.0, 1.0, 0.0),
    @vector.Vec3::new(0.0, 0.0, 1.0),
    @vector.Vec3::new(1.0, 0.0, 1.0),
    @vector.Vec3::new(0.0, 1.0, 1.0),
    @vector.Vec3::new(1.0, 1.0, 1.0),
    @vector.Vec3::new(0.5, 0.5, 0.5),
  ]
  let tets = @spatial.delaunay_3d(pts)
  // Cube with center splits into 12 positive-volume tetrahedra with total volume = 1.0
  assert_true(tets.length() >= 5)
  let mut vol = 0.0
  for t in tets {
    let v = (pts[t.1] - pts[t.0])
      .cross(pts[t.2] - pts[t.0])
      .dot(pts[t.3] - pts[t.0]) /
      6.0
    assert_true(v > 0.0)
    vol += v
  }
  assert_true(@numeric.approx_eq(vol, 1.0, atol=1.0e-10))
}
