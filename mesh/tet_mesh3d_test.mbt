///|
test "mesh::TetMesh3D box, from_points, quality, and VTK export" {
  let m = @mesh.TetMesh3D::box(0.0, 2.0, 2, 0.0, 1.0, 2, 0.0, 1.5, 2)
  assert_eq(m.tets.length(), 2 * 2 * 2 * 6)
  assert_true(@numeric.approx_eq(m.total_volume(), 3.0, atol=1.0e-12))
  let q = m.quality()
  assert_eq(q.n_tets, 48)
  assert_true(q.min_volume > 0.0)
  assert_true(q.max_aspect_ratio > 0.5 && q.max_aspect_ratio < 5.0)
  let vtk = m.to_vtk(
    point_scalars=Array::make(m.points.length(), 1.0),
    field_name="temp",
  )
  assert_true(vtk.contains("UNSTRUCTURED_GRID"))
  assert_true(vtk.contains("CELL_TYPES 48"))
  assert_true(vtk.contains("SCALARS temp double 1"))

  // Unstructured Delaunay 3D mesh from unit cube + center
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
  let um = @mesh.TetMesh3D::from_points(pts)
  assert_true(@numeric.approx_eq(um.total_volume(), 1.0, atol=1.0e-10))
  // Center node (index 8) must be interior, corners must be boundary
  assert_false(um.boundary_nodes[8])
  assert_true(um.boundary_nodes[0])
}
