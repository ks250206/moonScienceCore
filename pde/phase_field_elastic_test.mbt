///|
test "Cahn-Hilliard mass conservation, Allen-Cahn energy decay, nonlinear diffusion, and 2D elasticity FEM" {
  // 1. Cahn-Hilliard 2D on 16x16 grid: mass conserved, free energy decreases
  let n = 16
  let c0 = Array::makei(n, fn(j) {
    Array::makei(n, fn(i) {
      let x = i.to_double() * @numeric.TAU / n.to_double()
      let y = j.to_double() * @numeric.TAU / n.to_double()
      0.1 + 0.2 * @math.sin(x) * @math.cos(y)
    })
  })
  let ch0 = @pde.solve_cahn_hilliard_2d(c0, 1.0, 1.0, 1.0e-4, 0, kappa=0.002)
  let ch = @pde.solve_cahn_hilliard_2d(c0, 1.0, 1.0, 1.0e-4, 25, kappa=0.002)
  // Exact mass conservation
  assert_true((ch.total_mass - ch0.total_mass).abs() < 1.0e-12)
  assert_true(ch.final_energy <= ch0.final_energy)

  // 2. Allen-Cahn 2D: free energy monotonically decays
  let ac0 = @pde.solve_allen_cahn_2d(c0, 1.0, 1.0, 0.05, 0, epsilon=0.05)
  let ac = @pde.solve_allen_cahn_2d(c0, 1.0, 1.0, 0.05, 20, epsilon=0.05)
  assert_true(ac.final_energy < ac0.final_energy)

  // 3. 1D nonlinear diffusion with Neumann zero-flux BCs conserves total mass
  let u0 = Array::makei(21, fn(i) { if i < 10 { 1.0 } else { 0.2 } })
  let mut m0 = 0.0
  for v in u0 { m0 += v }
  let u1 = @pde.solve_nonlinear_diffusion_1d(
    u0,
    0.1,
    0.01,
    30,
    fn(u) { 0.1 + 0.5 * u * u },
  )
  let mut m1 = 0.0
  for v in u1 { m1 += v }
  assert_true((m1 - m0).abs() < 1.0e-10)
  assert_true(u1[0] > u1[20] && u1[0] < 1.0 && u1[20] > 0.2)

  // 4. 2D Plane-Stress Elasticity FEM uniaxial tension patch test:
  // Unit square [0,1]x[0,1] with E=100, nu=0.25, ux(x=0)=0, uy(0,0)=0, ux(x=1)=0.01
  // Exact solution: exx = 0.01, eyy = -nu * 0.01 = -0.0025, sxx = E * 0.01 = 1.0, syy = 0, txy = 0
  let pts = [
    @vector.Vec2::new(0.0, 0.0),
    @vector.Vec2::new(1.0, 0.0),
    @vector.Vec2::new(1.0, 1.0),
    @vector.Vec2::new(0.0, 1.0),
  ]
  let tri_mesh = @mesh.TriMesh2D::from_points(pts)
  let bcs : Array[(Int, Double?, Double?)] = [
    (0, Some(0.0), Some(0.0)),
    (3, Some(0.0), None),
    (1, Some(0.01), None),
    (2, Some(0.01), None),
  ]
  let el = @pde.solve_elasticity_2d_fem(tri_mesh, 100.0, 0.25, bcs, plane_stress=true)
  // Lateral Poisson contraction at y = 1: uy = -0.25 * 0.01 = -0.0025
  assert_true((el.uy[2] + 0.0025).abs() < 1.0e-12)
  assert_true((el.uy[3] + 0.0025).abs() < 1.0e-12)
  for sxx in el.sigma_xx {
    assert_true((sxx - 1.0).abs() < 1.0e-11)
  }
  for syy in el.sigma_yy {
    assert_true(syy.abs() < 1.0e-11)
  }
  for vm in el.von_mises {
    assert_true((vm - 1.0).abs() < 1.0e-11)
  }
}
