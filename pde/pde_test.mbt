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

///|
test "2D Poisson DST-I exactness with non-zero BCs & non-power-of-2 grids, plus non-pow2 phase-field" {
  // Non-zero Dirichlet BC + non-power-of-2 rectangular grid (nx=15, ny=12 -> mx=13, my=10)
  // Harmonic + quadratic exact polynomial u(x, y) = x^2 - 2*y^2 + 3*x*y + 2*x - y + 5
  // Note: 5-point stencil is EXACT (zero truncation error!) for quadratic polynomials!
  // -nabla^2 u = -(2 - 4) = +2.0 everywhere!
  let u_exact = fn(x : Double, y : Double) -> Double {
    x * x - 2.0 * y * y + 3.0 * x * y + 2.0 * x - y + 5.0
  }
  let g_rect = @mesh.Grid2D::uniform(0.0, 1.4, 15, 0.0, 1.1, 12)
  let u_dst = @pde.solve_poisson_2d_fdm(g_rect, fn(_, _) { 2.0 }, u_exact)
  for iy = 0; iy < 12; iy = iy + 1 {
    for ix = 0; ix < 15; ix = ix + 1 {
      let id = g_rect.node_index(ix, iy)
      let ex = u_exact(g_rect.x[ix], g_rect.y[iy])
      assert_true((u_dst[id] - ex).abs() < 1.0e-12)
    }
  }

  // Power-of-2 grid (nx=17, ny=33) with non-zero Dirichlet BC
  let g_p2 = @mesh.Grid2D::uniform(-1.0, 1.0, 17, 0.0, 2.0, 33)
  let u_p2 = @pde.solve_poisson_2d_fdm(g_p2, fn(_, _) { 2.0 }, u_exact)
  for iy = 0; iy < 33; iy = iy + 1 {
    for ix = 0; ix < 17; ix = ix + 1 {
      let id = g_p2.node_index(ix, iy)
      let ex = u_exact(g_p2.x[ix], g_p2.y[iy])
      assert_true((u_p2[id] - ex).abs() < 1.0e-11)
    }
  }

  // Non-power-of-2 & odd-dimension phase-field (15 x 12) mass conservation & energy decay
  let ny = 15
  let nx = 12
  let c0 = Array::makei(ny, fn(j) {
    Array::makei(nx, fn(i) {
      let x = i.to_double() * @numeric.TAU / nx.to_double()
      let y = j.to_double() * @numeric.TAU / ny.to_double()
      0.05 + 0.15 * @math.cos(x) * @math.sin(y)
    })
  })
  let ch0 = @pde.solve_cahn_hilliard_2d(c0, 1.0, 1.0, 1.0e-4, 0, kappa=0.002)
  let ch = @pde.solve_cahn_hilliard_2d(c0, 1.0, 1.0, 1.0e-4, 15, kappa=0.002)
  assert_true((ch.total_mass - ch0.total_mass).abs() < 1.0e-12)
  assert_true(ch.final_energy <= ch0.final_energy)
}
