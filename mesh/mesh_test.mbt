///|
test "Grid1D, Grid2D, and TriMesh2D area + uniform refinement" {
  let g1 = @mesh.Grid1D::uniform(0.0, 2.0, 5)
  assert_eq(g1.len(), 5)
  assert_eq(g1.cell_centers().length(), 4)

  let m = @mesh.TriMesh2D::rectangle(0.0, 2.0, 2, 0.0, 3.0, 3)
  assert_eq(m.triangles.length(), 12)
  assert_true(@numeric.approx_eq(m.total_area(), 6.0, atol=1.0e-12))

  let m_ref = m.refine_uniform()
  assert_eq(m_ref.triangles.length(), 48)
  assert_true(@numeric.approx_eq(m_ref.total_area(), 6.0, atol=1.0e-12))
}
