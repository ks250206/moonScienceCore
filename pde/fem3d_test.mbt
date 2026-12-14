///|
test "pde::solve_poisson_3d_fem exact linear & quadratic manufactured solutions" {
  // 1) Exact linear harmonic function u(x,y,z) = 2x - 3y + 4z + 1 (-nabla^2 u = 0)
  // Linear P1 FEM reproduces any affine function to machine precision!
  let m1 = @mesh.TetMesh3D::box(0.0, 1.0, 3, 0.0, 1.0, 3, 0.0, 1.0, 3)
  let exact_lin = fn(x : Double, y : Double, z : Double) -> Double {
    2.0 * x - 3.0 * y + 4.0 * z + 1.0
  }
  let u_lin = @pde.solve_poisson_3d_fem(
    m1,
    fn(_x, _y, _z) { 0.0 },
    exact_lin,
  )
  for i = 0; i < m1.points.length(); i = i + 1 {
    let p = m1.points[i]
    assert_true(@numeric.approx_eq(u_lin[i], exact_lin(p.x, p.y, p.z), atol=1.0e-10))
  }

  // 2) Manufactured 3D Poisson: u = sin(pi*x)*sin(pi*y)*sin(pi*z), -nabla^2 u = 3*pi^2*u
  let m2 = @mesh.TetMesh3D::box(0.0, 1.0, 6, 0.0, 1.0, 6, 0.0, 1.0, 6)
  let pi = @numeric.PI
  let exact_sin = fn(x : Double, y : Double, z : Double) -> Double {
    @math.sin(pi * x) * @math.sin(pi * y) * @math.sin(pi * z)
  }
  let u_sin = @pde.solve_poisson_3d_fem(
    m2,
    fn(x, y, z) { 3.0 * pi * pi * exact_sin(x, y, z) },
    fn(_x, _y, _z) { 0.0 },
  )
  let mut max_err = 0.0
  for i = 0; i < m2.points.length(); i = i + 1 {
    let p = m2.points[i]
    let e = (u_sin[i] - exact_sin(p.x, p.y, p.z)).abs()
    if e > max_err { max_err = e }
  }
  assert_true(max_err < 0.06)

  // 3) 3D Heat FEM decay: u0 = sin(pi*x)*sin(pi*y)*sin(pi*z), exact decay exp(-3*pi^2*alpha*t)
  let u0 = m2.points.map(fn(p) { exact_sin(p.x, p.y, p.z) })
  let alpha = 0.05
  let dt = 0.01
  let n_steps = 10
  let u_t = @pde.solve_heat_3d_fem(m2, u0, alpha, dt, n_steps, fn(_, _, _) { 0.0 })
  let decay = @math.exp(-3.0 * pi * pi * alpha * dt * n_steps.to_double())
  // Check center node at (0.5, 0.5, 0.5)
  let mut center_idx = 0
  for i = 0; i < m2.points.length(); i = i + 1 {
    let p = m2.points[i]
    if (p.x - 0.5).abs() + (p.y - 0.5).abs() + (p.z - 0.5).abs() < 1.0e-9 {
      center_idx = i
      break
    }
  }
  assert_true((u_t[center_idx] - decay).abs() < 0.05)
}
