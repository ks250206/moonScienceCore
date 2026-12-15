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
  // 2x3 rectangle refined -> 4x6 grid -> perimeter has 2*(4+6) = 20 boundary nodes, strictly sorted
  assert_eq(m_ref.boundary_nodes.length(), 20)
  for i = 1; i < m_ref.boundary_nodes.length(); i = i + 1 {
    assert_true(m_ref.boundary_nodes[i] > m_ref.boundary_nodes[i - 1])
  }
  let q = m_ref.quality()
  assert_true(q.min_angle_deg > 30.0 && q.min_angle_deg < 46.0)
  assert_true(q.max_aspect_ratio > 1.0 && q.mean_aspect_ratio <= q.max_aspect_ratio + 1.0e-12)
}
