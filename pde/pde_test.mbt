///|
test "1D Poisson FDM, Crank-Nicolson Heat, 1D FVM, 2D Poisson FDM and 2D P1 FEM" {
  // 1D Poisson: -u'' = pi^2 * sin(pi*x), u(0)=u(1)=0 => exact u(x) = sin(pi*x)
  let g1 = @mesh.Grid1D::uniform(0.0, 1.0, 51)
  let rhs1 = g1.x.map(fn(x) { @numeric.PI * @numeric.PI * @math.sin(@numeric.PI * x) })
  let u1 = @pde.solve_poisson_1d_fdm(
    g1,
    rhs1,
    @pde.BoundaryCond::Dirichlet(0.0),
    @pde.BoundaryCond::Dirichlet(0.0),
  )
  assert_true((u1[25] - 1.0).abs() < 1.0e-3)

  // 1D Heat equation: u(x, 0) = sin(pi*x), alpha = 1 => u(x, t) = exp(-pi^2 * t) * sin(pi*x)
  let u0 = g1.x.map(fn(x) { @math.sin(@numeric.PI * x) })
  let u_t = @pde.solve_heat_1d_crank_nicolson(g1, u0, 1.0, 0.002, 50, 0.0, 0.0)
  let exact_mid = @math.exp(-@numeric.PI * @numeric.PI * 0.1)
  assert_true((u_t[25] - exact_mid).abs() < 1.0e-3)

  // 1D FVM with constant diffusivity D = 2, source = 4 => -2 u'' = 4 => u(x) = x*(1 - x)
  let g_fvm = @mesh.Grid1D::uniform(0.0, 1.0, 41)
  let nc = g_fvm.len() - 1
  let u_fvm = @pde.solve_diffusion_1d_fvm(
    g_fvm,
    Array::make(nc, 2.0),
    Array::make(nc, 4.0),
    0.0,
    0.0,
  )
  let centers = g_fvm.cell_centers()
  for i = 0; i < nc; i = i + 1 {
    let exact = centers[i] * (1.0 - centers[i])
    assert_true((u_fvm[i] - exact).abs() < 1.0e-3)
  }

  // 2D Poisson on [0, 1]^2: exact u(x, y) = x*(1-x)*y*(1-y), -nabla^2 u = 2*y*(1-y) + 2*x*(1-x)
  let exact2d = fn(x : Double, y : Double) { x * (1.0 - x) * y * (1.0 - y) }
  let f2d = fn(x : Double, y : Double) { 2.0 * y * (1.0 - y) + 2.0 * x * (1.0 - x) }
  let g2 = @mesh.Grid2D::uniform(0.0, 1.0, 17, 0.0, 1.0, 17)
  let u2_fdm = @pde.solve_poisson_2d_fdm(g2, f2d, fn(_, _) { 0.0 })
  assert_true((u2_fdm[g2.node_index(8, 8)] - exact2d(0.5, 0.5)).abs() < 1.0e-3)

  let m2 = @mesh.TriMesh2D::rectangle(0.0, 1.0, 16, 0.0, 1.0, 16)
  let u2_fem = @pde.solve_poisson_2d_fem(m2, f2d, fn(_, _) { 0.0 })
  // Find center node (0.5, 0.5)
  let mut mid_idx = 0
  for i = 0; i < m2.vertices.length(); i = i + 1 {
    let p = m2.vertices[i]
    if (p.x - 0.5).abs() < 1.0e-9 && (p.y - 0.5).abs() < 1.0e-9 {
      mid_idx = i
      break
    }
  }
  assert_true((u2_fem[mid_idx] - exact2d(0.5, 0.5)).abs() < 2.0e-3)
}
