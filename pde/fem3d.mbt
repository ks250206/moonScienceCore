///|
/// 3D Linear P1 Tetrahedral Galerkin Finite Element Method (FEM)
/// for 3D Poisson and 3D time-dependent heat/diffusion PDEs.

///|
/// Unboxed scalar computation of the 4 P1 shape function gradients into `(gx, gy, gz)`
/// and positive volume `V` of a 3D tetrahedron `(p0, p1, p2, p3)` with zero heap allocations.
fn p1_tet_gradients_into(
  p0 : @vector.Vec3,
  p1 : @vector.Vec3,
  p2 : @vector.Vec3,
  p3 : @vector.Vec3,
  gx : FixedArray[Double],
  gy : FixedArray[Double],
  gz : FixedArray[Double],
) -> Double raise @numeric.NumericError {
  let e1x = p1.x - p0.x
  let e1y = p1.y - p0.y
  let e1z = p1.z - p0.z
  let e2x = p2.x - p0.x
  let e2y = p2.y - p0.y
  let e2z = p2.z - p0.z
  let e3x = p3.x - p0.x
  let e3y = p3.y - p0.y
  let e3z = p3.z - p0.z
  // c23 = e2 x e3
  let c23x = e2y * e3z - e2z * e3y
  let c23y = e2z * e3x - e2x * e3z
  let c23z = e2x * e3y - e2y * e3x
  let det = e1x * c23x + e1y * c23y + e1z * c23z
  let vol = det.abs() / 6.0
  if vol <= 1.0e-30 {
    raise @numeric.SingularMatrix("pde::p1_tet_gradients: degenerate zero-volume tetrahedron")
  }
  let inv_det = 1.0 / det
  let g1x = c23x * inv_det
  let g1y = c23y * inv_det
  let g1z = c23z * inv_det
  // e3 x e1
  let g2x = (e3y * e1z - e3z * e1y) * inv_det
  let g2y = (e3z * e1x - e3x * e1z) * inv_det
  let g2z = (e3x * e1y - e3y * e1x) * inv_det
  // e1 x e2
  let g3x = (e1y * e2z - e1z * e2y) * inv_det
  let g3y = (e1z * e2x - e1x * e2z) * inv_det
  let g3z = (e1x * e2y - e1y * e2x) * inv_det
  gx.unsafe_set(0, -(g1x + g2x + g3x))
  gy.unsafe_set(0, -(g1y + g2y + g3y))
  gz.unsafe_set(0, -(g1z + g2z + g3z))
  gx.unsafe_set(1, g1x)
  gy.unsafe_set(1, g1y)
  gz.unsafe_set(1, g1z)
  gx.unsafe_set(2, g2x)
  gy.unsafe_set(2, g2y)
  gz.unsafe_set(2, g2z)
  gx.unsafe_set(3, g3x)
  gy.unsafe_set(3, g3y)
  gz.unsafe_set(3, g3z)
  vol
}

///|
/// 3D linear P1 tetrahedral Galerkin FEM solver for the Poisson equation:
/// `-nabla^2 u = f(x, y, z)` on a 3D `TetMesh3D` with Dirichlet boundary `u = g(x, y, z)`.
/// Uses unboxed P1 stiffness assembly with upper-triangle symmetry, 4-point symmetric
/// Keast/Gauss tetrahedral quadrature, symmetric Dirichlet lifting, and `IC(0)`-PCG solve.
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
  let sq5 = (5.0 : Double).sqrt()
  let a_q = (5.0 + 3.0 * sq5) / 20.0
  let b_q = (5.0 - sq5) / 20.0
  let g_val = Array::make(n, 0.0)
  let interior_id = FixedArray::make(n, -1)
  let mut n_int = 0
  let pts = mesh.points
  let bnodes = mesh.boundary_nodes
  for i = 0; i < n; i = i + 1 {
    if bnodes.unsafe_get(i) {
      let p = pts.unsafe_get(i)
      g_val.unsafe_set(i, bc_fn(p.x, p.y, p.z))
    } else {
      interior_id.unsafe_set(i, n_int)
      n_int += 1
    }
  }
  if n_int == 0 {
    return g_val
  }
  let coo = @sparse.CooMatrix::new(n_int, n_int)
  let rhs = Array::make(n_int, 0.0)
  let nodes = FixedArray::make(4, 0)
  let gx = FixedArray::make(4, 0.0)
  let gy = FixedArray::make(4, 0.0)
  let gz = FixedArray::make(4, 0.0)
  let fe = FixedArray::make(4, 0.0)
  for t in mesh.tets {
    nodes.unsafe_set(0, t.0)
    nodes.unsafe_set(1, t.1)
    nodes.unsafe_set(2, t.2)
    nodes.unsafe_set(3, t.3)
    let p0 = pts.unsafe_get(t.0)
    let p1 = pts.unsafe_get(t.1)
    let p2 = pts.unsafe_get(t.2)
    let p3 = pts.unsafe_get(t.3)
    let vol = p1_tet_gradients_into(p0, p1, p2, p3, gx, gy, gz)
    // 4-point symmetric Gauss quadrature (unrolled, zero allocations)
    let wq = 0.25 * vol
    let f0 = rhs_fn(
        a_q * p0.x + b_q * (p1.x + p2.x + p3.x),
        a_q * p0.y + b_q * (p1.y + p2.y + p3.y),
        a_q * p0.z + b_q * (p1.z + p2.z + p3.z),
      ) * wq
    let f1 = rhs_fn(
        a_q * p1.x + b_q * (p0.x + p2.x + p3.x),
        a_q * p1.y + b_q * (p0.y + p2.y + p3.y),
        a_q * p1.z + b_q * (p0.z + p2.z + p3.z),
      ) * wq
    let f2 = rhs_fn(
        a_q * p2.x + b_q * (p0.x + p1.x + p3.x),
        a_q * p2.y + b_q * (p0.y + p1.y + p3.y),
        a_q * p2.z + b_q * (p0.z + p1.z + p3.z),
      ) * wq
    let f3 = rhs_fn(
        a_q * p3.x + b_q * (p0.x + p1.x + p2.x),
        a_q * p3.y + b_q * (p0.y + p1.y + p2.y),
        a_q * p3.z + b_q * (p0.z + p1.z + p2.z),
      ) * wq
    fe.unsafe_set(0, a_q * f0 + b_q * (f1 + f2 + f3))
    fe.unsafe_set(1, a_q * f1 + b_q * (f0 + f2 + f3))
    fe.unsafe_set(2, a_q * f2 + b_q * (f0 + f1 + f3))
    fe.unsafe_set(3, a_q * f3 + b_q * (f0 + f1 + f2))
    // Assemble symmetric element stiffness K^e_{ab} = vol * (grad_a . grad_b)
    for a = 0; a < 4; a = a + 1 {
      let na = nodes.unsafe_get(a)
      let row = interior_id.unsafe_get(na)
      if row >= 0 {
        rhs.unsafe_set(row, rhs.unsafe_get(row) + fe.unsafe_get(a))
      }
      let gax = gx.unsafe_get(a)
      let gay = gy.unsafe_get(a)
      let gaz = gz.unsafe_get(a)
      for b = a; b < 4; b = b + 1 {
        let nb = nodes.unsafe_get(b)
        let col = interior_id.unsafe_get(nb)
        if row < 0 && col < 0 {
          continue
        }
        let kab = vol * (gax * gx.unsafe_get(b) + gay * gy.unsafe_get(b) + gaz * gz.unsafe_get(b))
        if row >= 0 {
          if col >= 0 {
            coo.push(row, col, kab)
          } else {
            rhs.unsafe_set(row, rhs.unsafe_get(row) - kab * g_val.unsafe_get(nb))
          }
        }
        if b != a && col >= 0 {
          if row >= 0 {
            coo.push(col, row, kab)
          } else {
            rhs.unsafe_set(col, rhs.unsafe_get(col) - kab * g_val.unsafe_get(na))
          }
        }
      }
    }
  }
  let csr = coo.to_csr()
  let sol_int = @sparse.cg_ic0(csr, rhs, tol~, max_iter=5000)
  let u = g_val.copy()
  for i = 0; i < n; i = i + 1 {
    let idx = interior_id.unsafe_get(i)
    if idx >= 0 {
      u.unsafe_set(i, sol_int.x.unsafe_get(idx))
    }
  }
  u
}

///|
/// 3D transient heat/diffusion FEM solver (`du/dt = alpha * nabla^2 u`) on a `TetMesh3D`
/// using consistent P1 mass matrix + Backward-Euler time stepping.
/// Uses sparse Cholesky (reused across all steps) for small/medium meshes (`n_int <= 400`)
/// and precomputed `IC(0)` + warm-started PCG for large 3D meshes (`n_int > 400`).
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
  let pts = mesh.points
  let bnodes = mesh.boundary_nodes
  let g_val = FixedArray::make(n, 0.0)
  let interior_id = FixedArray::make(n, -1)
  let mut n_int = 0
  for i = 0; i < n; i = i + 1 {
    if bnodes.unsafe_get(i) {
      let p = pts.unsafe_get(i)
      g_val.unsafe_set(i, bc_fn(p.x, p.y, p.z))
    } else {
      interior_id.unsafe_set(i, n_int)
      n_int += 1
    }
  }
  let u = u0.copy()
  for i = 0; i < n; i = i + 1 {
    if bnodes.unsafe_get(i) {
      u.unsafe_set(i, g_val.unsafe_get(i))
    }
  }
  if n_int == 0 || n_steps == 0 {
    return u
  }
  let lhs_coo = @sparse.CooMatrix::new(n_int, n_int)
  let m_full_coo = @sparse.CooMatrix::new(n_int, n)
  let bc_lift = FixedArray::make(n_int, 0.0)
  let nodes = FixedArray::make(4, 0)
  let gx = FixedArray::make(4, 0.0)
  let gy = FixedArray::make(4, 0.0)
  let gz = FixedArray::make(4, 0.0)
  let adt = alpha * dt
  for t in mesh.tets {
    nodes.unsafe_set(0, t.0)
    nodes.unsafe_set(1, t.1)
    nodes.unsafe_set(2, t.2)
    nodes.unsafe_set(3, t.3)
    let vol = p1_tet_gradients_into(
      pts.unsafe_get(t.0),
      pts.unsafe_get(t.1),
      pts.unsafe_get(t.2),
      pts.unsafe_get(t.3),
      gx,
      gy,
      gz,
    )
    let m_diag = vol * 0.1
    let m_off = vol * 0.05
    for a = 0; a < 4; a = a + 1 {
      let na = nodes.unsafe_get(a)
      let row = interior_id.unsafe_get(na)
      let gax = gx.unsafe_get(a)
      let gay = gy.unsafe_get(a)
      let gaz = gz.unsafe_get(a)
      for b = a; b < 4; b = b + 1 {
        let nb = nodes.unsafe_get(b)
        let col = interior_id.unsafe_get(nb)
        if row < 0 && col < 0 {
          continue
        }
        let mab = if a == b { m_diag } else { m_off }
        let kab = vol * (gax * gx.unsafe_get(b) + gay * gy.unsafe_get(b) + gaz * gz.unsafe_get(b))
        let lab = mab + adt * kab
        if row >= 0 {
          m_full_coo.push(row, nb, mab)
          if col >= 0 {
            lhs_coo.push(row, col, lab)
          } else {
            bc_lift.unsafe_set(row, bc_lift.unsafe_get(row) + lab * g_val.unsafe_get(nb))
          }
        }
        if b != a && col >= 0 {
          m_full_coo.push(col, na, mab)
          if row >= 0 {
            lhs_coo.push(col, row, lab)
          } else {
            bc_lift.unsafe_set(col, bc_lift.unsafe_get(col) + lab * g_val.unsafe_get(na))
          }
        }
      }
    }
  }
  let lhs_csr = lhs_coo.to_csr()
  let m_csr = m_full_coo.to_csr()
  let u_fixed = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    u_fixed.unsafe_set(i, u.unsafe_get(i))
  }
  let mu_fixed = FixedArray::make(n_int, 0.0)
  let rhs = Array::make(n_int, 0.0)
  if n_int <= 400 {
    let fac = @sparse.sparse_cholesky(lhs_csr, reorder=true)
    for _step = 0; _step < n_steps; _step = _step + 1 {
      m_csr.mat_vec_into(u_fixed, mu_fixed)
      for i = 0; i < n_int; i = i + 1 {
        rhs.unsafe_set(i, mu_fixed.unsafe_get(i) - bc_lift.unsafe_get(i))
      }
      let u_int_next = fac.solve(rhs)
      for i = 0; i < n; i = i + 1 {
        let idx = interior_id.unsafe_get(i)
        if idx >= 0 {
          u_fixed.unsafe_set(i, u_int_next.unsafe_get(idx))
        } else {
          u_fixed.unsafe_set(i, g_val.unsafe_get(i))
        }
      }
    }
  } else {
    // Large 3D mesh: precompute IC(0) once + warm-started PCG across all steps
    let precond = @sparse.ic0(lhs_csr)
    let mut u_int_cur = Array::make(n_int, 0.0)
    for i = 0; i < n; i = i + 1 {
      let idx = interior_id.unsafe_get(i)
      if idx >= 0 {
        u_int_cur.unsafe_set(idx, u_fixed.unsafe_get(i))
      }
    }
    for _step = 0; _step < n_steps; _step = _step + 1 {
      m_csr.mat_vec_into(u_fixed, mu_fixed)
      for i = 0; i < n_int; i = i + 1 {
        rhs.unsafe_set(i, mu_fixed.unsafe_get(i) - bc_lift.unsafe_get(i))
      }
      u_int_cur = @sparse.cg_with_ic0(lhs_csr, precond, rhs, x0=u_int_cur, tol=1.0e-11).x
      for i = 0; i < n; i = i + 1 {
        let idx = interior_id.unsafe_get(i)
        if idx >= 0 {
          u_fixed.unsafe_set(i, u_int_cur.unsafe_get(idx))
        } else {
          u_fixed.unsafe_set(i, g_val.unsafe_get(i))
        }
      }
    }
  }
  for i = 0; i < n; i = i + 1 {
    u.unsafe_set(i, u_fixed.unsafe_get(i))
  }
  u
}
