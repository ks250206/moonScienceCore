///|
/// 3D Linear P1 Tetrahedral Galerkin Finite Element Method (FEM)
/// for 3D Poisson and 3D time-dependent heat/diffusion PDEs.

///|
/// Compute the 4 P1 shape function gradients `[grad_phi0, grad_phi1, grad_phi2, grad_phi3]`
/// and positive volume `V` of a 3D tetrahedron `(p0, p1, p2, p3)`.
fn p1_tet_gradients(
  p0 : @vector.Vec3,
  p1 : @vector.Vec3,
  p2 : @vector.Vec3,
  p3 : @vector.Vec3,
) -> (Double, Array[@vector.Vec3]) raise @numeric.NumericError {
  let e1 = p1 - p0
  let e2 = p2 - p0
  let e3 = p3 - p0
  // E = [e1, e2, e3] as columns; rows of E^-1 are grad_phi1, grad_phi2, grad_phi3
  let det = e1.dot(e2.cross(e3))
  let vol = det.abs() / 6.0
  if vol <= 1.0e-30 {
    raise @numeric.SingularMatrix("pde::p1_tet_gradients: degenerate zero-volume tetrahedron")
  }
  let inv_det = 1.0 / det
  // Cofactor columns divided by det give rows of E^-1:
  // row 0 = (e2 x e3) / det, row 1 = (e3 x e1) / det, row 2 = (e1 x e2) / det
  let g1 = e2.cross(e3).scale(inv_det)
  let g2 = e3.cross(e1).scale(inv_det)
  let g3 = e1.cross(e2).scale(inv_det)
  let g0 = (g1 + g2 + g3).scale(-1.0)
  (vol, [g0, g1, g2, g3])
}

///|
/// 3D linear P1 tetrahedral Galerkin FEM solver for the Poisson equation:
/// `-nabla^2 u = f(x, y, z)` on a 3D `TetMesh3D` with Dirichlet boundary `u = g(x, y, z)`.
/// Uses exact P1 stiffness matrices, 4-point symmetric Keast/Gauss tetrahedral quadrature
/// (exact for quadratic loads), symmetric Dirichlet lifting, and sparse PCG solve.
pub fn solve_poisson_3d_fem(
  mesh : @mesh.TetMesh3D,
  rhs_fn : (Double, Double, Double) -> Double,
  bc_fn : (Double, Double, Double) -> Double,
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let n = mesh.points.length()
  if n == 0 || mesh.tets.is_empty() {
    raise @numeric.InvalidInput("solve_poisson_3d_fem: empty 3D mesh")
  }
  // 4-point symmetric Gauss quadrature barycentric coordinates on reference tetrahedron
  let sq5 = (5.0).sqrt()
  let a_q = (5.0 + 3.0 * sq5) / 20.0
  let b_q = (5.0 - sq5) / 20.0
  let q_bary = [
    [a_q, b_q, b_q, b_q],
    [b_q, a_q, b_q, b_q],
    [b_q, b_q, a_q, b_q],
    [b_q, b_q, b_q, a_q],
  ]
  // Precompute Dirichlet values on boundary nodes
  let g_val = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    if mesh.boundary_nodes[i] {
      let p = mesh.points[i]
      g_val[i] = bc_fn(p.x, p.y, p.z)
    }
  }
  // Map interior nodes to reduced SPD system
  let interior_id = Array::make(n, -1)
  let mut n_int = 0
  for i = 0; i < n; i = i + 1 {
    if !mesh.boundary_nodes[i] {
      interior_id[i] = n_int
      n_int += 1
    }
  }
  if n_int == 0 {
    return g_val
  }
  let coo = @sparse.CooMatrix::new(n_int, n_int)
  let rhs = Array::make(n_int, 0.0)
  for t in mesh.tets {
    let nodes = [t.0, t.1, t.2, t.3]
    let p0 = mesh.points[t.0]
    let p1 = mesh.points[t.1]
    let p2 = mesh.points[t.2]
    let p3 = mesh.points[t.3]
    let (vol, grads) = p1_tet_gradients(p0, p1, p2, p3)
    // 4-point Gauss quadrature for element load vector
    let fe = Array::make(4, 0.0)
    let wq = 0.25 * vol
    for q = 0; q < 4; q = q + 1 {
      let l = q_bary[q]
      let qx = l[0] * p0.x + l[1] * p1.x + l[2] * p2.x + l[3] * p3.x
      let qy = l[0] * p0.y + l[1] * p1.y + l[2] * p2.y + l[3] * p3.y
      let qz = l[0] * p0.z + l[1] * p1.z + l[2] * p2.z + l[3] * p3.z
      let fval = rhs_fn(qx, qy, qz) * wq
      for a = 0; a < 4; a = a + 1 {
        fe[a] += l[a] * fval
      }
    }
    // Assemble element stiffness K^e_{ab} = vol * (grad_a . grad_b)
    for a = 0; a < 4; a = a + 1 {
      let row = interior_id[nodes[a]]
      if row < 0 {
        continue
      }
      rhs[row] += fe[a]
      for b = 0; b < 4; b = b + 1 {
        let kab = vol * grads[a].dot(grads[b])
        let col = interior_id[nodes[b]]
        if col >= 0 {
          coo.push(row, col, kab)
        } else {
          // Lift Dirichlet boundary node into RHS
          rhs[row] -= kab * g_val[nodes[b]]
        }
      }
    }
  }
  let csr = coo.to_csr()
  let sol_int = @sparse.cg_ic0(csr, rhs, tol~, max_iter=5000)
  let u = g_val.copy()
  for i = 0; i < n; i = i + 1 {
    let idx = interior_id[i]
    if idx >= 0 {
      u[i] = sol_int.x[idx]
    }
  }
  u
}

///|
/// 3D transient heat/diffusion FEM solver (`du/dt = alpha * nabla^2 u`) on a `TetMesh3D`
/// using consistent P1 mass matrix + Backward-Euler time stepping with sparse Cholesky
/// factorization reused across all time steps.
pub fn solve_heat_3d_fem(
  mesh : @mesh.TetMesh3D,
  u0 : Array[Double],
  alpha : Double,
  dt : Double,
  n_steps : Int,
  bc_fn : (Double, Double, Double) -> Double,
) -> Array[Double] raise @numeric.NumericError {
  let n = mesh.points.length()
  if u0.length() != n || alpha <= 0.0 || dt <= 0.0 || n_steps < 0 {
    raise @numeric.InvalidInput("solve_heat_3d_fem: invalid arguments")
  }
  let g_val = Array::make(n, 0.0)
  let interior_id = Array::make(n, -1)
  let mut n_int = 0
  for i = 0; i < n; i = i + 1 {
    if mesh.boundary_nodes[i] {
      let p = mesh.points[i]
      g_val[i] = bc_fn(p.x, p.y, p.z)
    } else {
      interior_id[i] = n_int
      n_int += 1
    }
  }
  let u = u0.copy()
  for i = 0; i < n; i = i + 1 {
    if mesh.boundary_nodes[i] {
      u[i] = g_val[i]
    }
  }
  if n_int == 0 || n_steps == 0 {
    return u
  }
  // Assemble consistent mass M and stiffness K on full/interior DOFs:
  // (M + alpha * dt * K) * u_int^{n+1} = M * u^n - (M + alpha * dt * K)_{ib} * g_b
  let lhs_coo = @sparse.CooMatrix::new(n_int, n_int)
  let m_full_coo = @sparse.CooMatrix::new(n_int, n)
  let bc_lift = Array::make(n_int, 0.0)
  for t in mesh.tets {
    let nodes = [t.0, t.1, t.2, t.3]
    let p0 = mesh.points[t.0]
    let p1 = mesh.points[t.1]
    let p2 = mesh.points[t.2]
    let p3 = mesh.points[t.3]
    let (vol, grads) = p1_tet_gradients(p0, p1, p2, p3)
    for a = 0; a < 4; a = a + 1 {
      let row = interior_id[nodes[a]]
      if row < 0 {
        continue
      }
      for b = 0; b < 4; b = b + 1 {
        let mab = vol / 20.0 * (if a == b { 2.0 } else { 1.0 })
        let kab = vol * grads[a].dot(grads[b])
        let lab = mab + alpha * dt * kab
        m_full_coo.push(row, nodes[b], mab)
        let col = interior_id[nodes[b]]
        if col >= 0 {
          lhs_coo.push(row, col, lab)
        } else {
          bc_lift[row] += lab * g_val[nodes[b]]
        }
      }
    }
  }
  let lhs_csr = lhs_coo.to_csr()
  let m_csr = m_full_coo.to_csr()
  // Factor SPD system matrix ONCE via sparse Cholesky and reuse across all steps!
  let fac = @sparse.sparse_cholesky(lhs_csr, reorder=true)
  for _step = 0; _step < n_steps; _step = _step + 1 {
    let mu = m_csr.mat_vec(u)
    let rhs = Array::makei(n_int, fn(i) { mu[i] - bc_lift[i] })
    let u_int_next = fac.solve(rhs)
    for i = 0; i < n; i = i + 1 {
      let idx = interior_id[i]
      if idx >= 0 {
        u[i] = u_int_next[idx]
      } else {
        u[i] = g_val[i]
      }
    }
  }
  u
}
