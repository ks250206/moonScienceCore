///|
test "pde & mesh: Advection-Diffusion, 2D Heat, Mixed Neumann/Robin FEM, Mesh quality & VTK" {
  // 1D steady advection-diffusion: -D u'' + v u' = 0, u(0) = 0, u(1) = 1
  // Exact boundary layer solution: u(x) = (exp(Pe*x) - 1) / (exp(Pe) - 1)
  let g1 = @mesh.Grid1D::uniform(0.0, 1.0, 101)
  let u_ad = @pde.solve_advection_diffusion_1d(g1, 5.0, 1.0, Array::make(101, 0.0), 0.0, 1.0)
  // Monotone and oscillation-free
  for i = 1; i < u_ad.length(); i = i + 1 {
    assert_true(u_ad[i] >= u_ad[i - 1] - 1.0e-12)
  }
  let exact_mid = (@math.exp(2.5) - 1.0) / (@math.exp(5.0) - 1.0)
  assert_true((u_ad[50] - exact_mid).abs() < 0.03)

  // 2D Heat equation: u(x, y, 0) = sin(pi*x)*sin(pi*y) => decays as exp(-2*pi^2*t)
  let g2 = @mesh.Grid2D::uniform(0.0, 1.0, 17, 0.0, 1.0, 17)
  let u0 = Array::make(17 * 17, 0.0)
  for iy = 0; iy < 17; iy = iy + 1 {
    for ix = 0; ix < 17; ix = ix + 1 {
      u0[g2.node_index(ix, iy)] = @math.sin(@numeric.PI * g2.x[ix]) * @math.sin(@numeric.PI * g2.y[iy])
    }
  }
  let u_end = @pde.solve_heat_2d_fdm(g2, u0, 1.0, 0.002, 25, fn(_, _) { 0.0 })
  let exact_2d = @math.exp(-2.0 * @numeric.PI * @numeric.PI * 0.05)
  assert_true((u_end[g2.node_index(8, 8)] - exact_2d).abs() < 0.03)

  // 2D Mixed Dirichlet (left x=0: u=0) + Neumann (right x=1: du/dn = 1) FEM for -nabla^2 u = 0 => exact u(x,y) = x!
  let m = @mesh.TriMesh2D::rectangle(0.0, 1.0, 6, 0.0, 1.0, 6)
  let q = m.quality()
  assert_true(q.min_angle_deg > 40.0)
  let dir_nodes : Array[Int] = []
  let right_nodes : Array[Int] = []
  for i = 0; i < m.vertices.length(); i = i + 1 {
    if m.vertices[i].x <= 1.0e-12 { dir_nodes.push(i) }
    if (m.vertices[i].x - 1.0).abs() <= 1.0e-12 { right_nodes.push(i) }
  }
  // Sort right-edge nodes by y to form boundary edges
  right_nodes.sort_by(fn(a, b) {
    if m.vertices[a].y < m.vertices[b].y { -1 } else if m.vertices[a].y > m.vertices[b].y { 1 } else { 0 }
  })
  let robin_edges : Array[@pde.RobinEdge] = []
  for k = 0; k < right_nodes.length() - 1; k = k + 1 {
    robin_edges.push({ n0: right_nodes[k], n1: right_nodes[k + 1], gamma: 0.0, flux: 1.0 })
  }
  let u_mixed = @pde.solve_poisson_2d_fem_mixed(
    m,
    fn(_, _) { 0.0 },
    dir_nodes,
    fn(_, _) { 0.0 },
    robin_edges,
  )
  // Exact linear solution u(x, y) = x is reproduced to machine precision by P1 FEM!
  for i = 0; i < m.vertices.length(); i = i + 1 {
    assert_true(@numeric.approx_eq(u_mixed[i], m.vertices[i].x, atol=1.0e-8))
  }
  let vtk = m.to_vtk(point_scalars=u_mixed, field_name="u")
  assert_true(vtk.contains("DATASET UNSTRUCTURED_GRID"))
  assert_true(vtk.contains("SCALARS u double 1"))
}
