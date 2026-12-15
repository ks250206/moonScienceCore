///|
/// Advanced PDE solvers:
/// - 1D Upwind-stabilized Advection-Diffusion FDM (`-D u'' + v u' = s`)
/// - 2D Time-Dependent Heat/Diffusion Backward-Euler FDM (precomputed `bc_rhs` + `IC(0)` PCG)
/// - 2D P1 Triangular FEM with mixed Dirichlet + Robin/Neumann boundaries (`du/dn + gamma*u = g`).

///|
/// 1D steady advection-diffusion `-D * u'' + v * u' = source` using upwind stabilization
/// (oscillation-free at arbitrary cell Péclet number).
pub fn solve_advection_diffusion_1d(
  grid : @mesh.Grid1D,
  velocity : Double,
  diffusivity : Double,
  source : Array[Double],
  u_left : Double,
  u_right : Double,
) -> Array[Double] raise @numeric.NumericError {
  let n = grid.len()
  if source.length() != n || diffusivity <= 0.0 || n < 3 {
    raise @numeric.InvalidInput("solve_advection_diffusion_1d: invalid inputs")
  }
  let h = grid.dx(0)
  let d_coeff = diffusivity / (h * h)
  let lower = Array::make(n - 1, 0.0)
  let diag = Array::make(n, 0.0)
  let upper = Array::make(n - 1, 0.0)
  let rhs = source.copy()
  diag[0] = 1.0
  rhs[0] = u_left
  diag[n - 1] = 1.0
  rhs[n - 1] = u_right
  for i = 1; i < n - 1; i = i + 1 {
    if velocity >= 0.0 {
      lower[i - 1] = -d_coeff - velocity / h
      diag[i] = 2.0 * d_coeff + velocity / h
      upper[i] = -d_coeff
    } else {
      lower[i - 1] = -d_coeff
      diag[i] = 2.0 * d_coeff - velocity / h
      upper[i] = -d_coeff + velocity / h
    }
  }
  @linalg.solve_tridiagonal(lower, diag, upper, rhs)
}

///|
/// 2D Time-dependent Heat/Diffusion `du/dt = alpha * nabla^2 u` on `Grid2D`
/// using unconditionally stable Backward-Euler time stepping solved via precomputed
/// `IC(0)`-PCG and precomputed constant boundary lifting `bc_rhs`.
pub fn solve_heat_2d_fdm(
  grid : @mesh.Grid2D,
  u0 : Array[Double],
  alpha : Double,
  dt : Double,
  n_steps : Int,
  bc_fn : (Double, Double) -> Double,
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let nx = grid.nx()
  let ny = grid.ny()
  let n_total = nx * ny
  if u0.length() != n_total || alpha <= 0.0 || dt <= 0.0 {
    raise @numeric.InvalidInput("solve_heat_2d_fdm: invalid inputs")
  }
  if n_steps == 0 {
    return u0.copy()
  }
  let hx = grid.x.unsafe_get(1) - grid.x.unsafe_get(0)
  let hy = grid.y.unsafe_get(1) - grid.y.unsafe_get(0)
  let rx = alpha * dt / (hx * hx)
  let ry = alpha * dt / (hy * hy)
  let diag_c = 1.0 + 2.0 * (rx + ry)
  let is_bc = FixedArray::make(n_total, false)
  let bc_rhs = FixedArray::make(n_total, 0.0)
  // Precompute boundary values once
  for ix = 0; ix < nx; ix = ix + 1 {
    let x = grid.x.unsafe_get(ix)
    let id0 = ix
    is_bc.unsafe_set(id0, true)
    bc_rhs.unsafe_set(id0, bc_fn(x, grid.y.unsafe_get(0)))
    let id1 = (ny - 1) * nx + ix
    is_bc.unsafe_set(id1, true)
    bc_rhs.unsafe_set(id1, bc_fn(x, grid.y.unsafe_get(ny - 1)))
  }
  for iy = 1; iy < ny - 1; iy = iy + 1 {
    let y = grid.y.unsafe_get(iy)
    let id0 = iy * nx
    is_bc.unsafe_set(id0, true)
    bc_rhs.unsafe_set(id0, bc_fn(grid.x.unsafe_get(0), y))
    let id1 = iy * nx + (nx - 1)
    is_bc.unsafe_set(id1, true)
    bc_rhs.unsafe_set(id1, bc_fn(grid.x.unsafe_get(nx - 1), y))
  }
  // Assemble constant SPD matrix and precompute boundary RHS contributions for interior nodes
  let coo = @sparse.CooMatrix::new(n_total, n_total)
  for iy = 0; iy < ny; iy = iy + 1 {
    let row_off = iy * nx
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = row_off + ix
      if is_bc.unsafe_get(id) {
        coo.push(id, id, 1.0)
      } else {
        coo.push(id, id, diag_c)
        let mut b_lift = 0.0
        if ix - 1 == 0 {
          b_lift += rx * bc_rhs.unsafe_get(id - 1)
        } else {
          coo.push(id, id - 1, -rx)
        }
        if ix + 1 == nx - 1 {
          b_lift += rx * bc_rhs.unsafe_get(id + 1)
        } else {
          coo.push(id, id + 1, -rx)
        }
        if iy - 1 == 0 {
          b_lift += ry * bc_rhs.unsafe_get(id - nx)
        } else {
          coo.push(id, id - nx, -ry)
        }
        if iy + 1 == ny - 1 {
          b_lift += ry * bc_rhs.unsafe_get(id + nx)
        } else {
          coo.push(id, id + nx, -ry)
        }
        bc_rhs.unsafe_set(id, b_lift)
      }
    }
  }
  let csr = coo.to_csr()
  let precond = @sparse.ic0(csr)
  let mut u = u0.copy()
  let rhs = Array::make(n_total, 0.0)
  for _step = 0; _step < n_steps; _step = _step + 1 {
    for id = 0; id < n_total; id = id + 1 {
      if is_bc.unsafe_get(id) {
        rhs.unsafe_set(id, bc_rhs.unsafe_get(id))
      } else {
        rhs.unsafe_set(id, u.unsafe_get(id) + bc_rhs.unsafe_get(id))
      }
    }
    u = @sparse.cg_with_ic0(csr, precond, rhs, x0=u, tol~).x
  }
  u
}

///|
/// Boundary edge `(node_a, node_b)` with Robin/Neumann condition `du/dn + gamma * u = g`.
/// Set `gamma = 0.0` for pure Neumann flux `du/dn = g`.
#derive(Debug)
pub(all) struct RobinEdge {
  n0 : Int
  n1 : Int
  gamma : Double
  flux : Double
}

///|
/// 2D Linear P1 Triangular FEM for `-nabla^2 u = f` supporting mixed Dirichlet nodes
/// and Robin/Neumann boundary edges (`du/dn + gamma * u = flux`), solved via `@sparse.cg_ic0`.
pub fn solve_poisson_2d_fem_mixed(
  mesh : @mesh.TriMesh2D,
  rhs_fn : (Double, Double) -> Double,
  dirichlet_nodes : Array[Int],
  dirichlet_fn : (Double, Double) -> Double,
  robin_edges : Array[RobinEdge],
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let n_nodes = mesh.vertices.length()
  let is_dir = FixedArray::make(n_nodes, false)
  let dir_val = FixedArray::make(n_nodes, 0.0)
  let verts = mesh.vertices
  for dn in dirichlet_nodes {
    is_dir.unsafe_set(dn, true)
    let p = verts.unsafe_get(dn)
    dir_val.unsafe_set(dn, dirichlet_fn(p.x, p.y))
  }
  let coo = @sparse.CooMatrix::new(n_nodes, n_nodes)
  let load = Array::make(n_nodes, 0.0)
  let b_c = FixedArray::make(3, 0.0)
  let c_c = FixedArray::make(3, 0.0)
  let nodes = FixedArray::make(3, 0)
  // Interior stiffness & load assembly
  for tri in mesh.triangles {
    let (i0, i1, i2) = tri
    let p0 = verts.unsafe_get(i0)
    let p1 = verts.unsafe_get(i1)
    let p2 = verts.unsafe_get(i2)
    let det = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
    let area = 0.5 * det.abs()
    if area <= 1.0e-18 {
      continue
    }
    let inv_4a = 0.25 / area
    b_c.unsafe_set(0, p1.y - p2.y)
    b_c.unsafe_set(1, p2.y - p0.y)
    b_c.unsafe_set(2, p0.y - p1.y)
    c_c.unsafe_set(0, p2.x - p1.x)
    c_c.unsafe_set(1, p0.x - p2.x)
    c_c.unsafe_set(2, p1.x - p0.x)
    nodes.unsafe_set(0, i0)
    nodes.unsafe_set(1, i1)
    nodes.unsafe_set(2, i2)
    let cx = (p0.x + p1.x + p2.x) / 3.0
    let cy = (p0.y + p1.y + p2.y) / 3.0
    let f_elem = rhs_fn(cx, cy) * area / 3.0
    for a = 0; a < 3; a = a + 1 {
      let na = nodes.unsafe_get(a)
      let na_dir = is_dir.unsafe_get(na)
      if !na_dir {
        load.unsafe_set(na, load.unsafe_get(na) + f_elem)
      }
      let ba = b_c.unsafe_get(a)
      let ca = c_c.unsafe_get(a)
      for b = a; b < 3; b = b + 1 {
        let nb = nodes.unsafe_get(b)
        let ke = (ba * b_c.unsafe_get(b) + ca * c_c.unsafe_get(b)) * inv_4a
        let nb_dir = is_dir.unsafe_get(nb)
        if !na_dir {
          if nb_dir {
            load.unsafe_set(na, load.unsafe_get(na) - ke * dir_val.unsafe_get(nb))
          } else {
            coo.push(na, nb, ke)
          }
        }
        if b != a && !nb_dir {
          if na_dir {
            load.unsafe_set(nb, load.unsafe_get(nb) - ke * dir_val.unsafe_get(na))
          } else {
            coo.push(nb, na, ke)
          }
        }
      }
    }
  }
  // Robin/Neumann edge contributions: int_e gamma * phi_a * phi_b ds and int_e flux * phi_a ds
  let enodes = FixedArray::make(2, 0)
  for edge in robin_edges {
    let p0 = verts.unsafe_get(edge.n0)
    let p1 = verts.unsafe_get(edge.n1)
    let dx = p1.x - p0.x
    let dy = p1.y - p0.y
    let elen = (dx * dx + dy * dy).sqrt()
    enodes.unsafe_set(0, edge.n0)
    enodes.unsafe_set(1, edge.n1)
    for a = 0; a < 2; a = a + 1 {
      let na = enodes.unsafe_get(a)
      if !is_dir.unsafe_get(na) {
        load.unsafe_set(na, load.unsafe_get(na) + 0.5 * elen * edge.flux)
      }
      if edge.gamma != 0.0 {
        for b = 0; b < 2; b = b + 1 {
          let nb = enodes.unsafe_get(b)
          let me = edge.gamma * elen * (if a == b { 1.0 / 3.0 } else { 1.0 / 6.0 })
          if !is_dir.unsafe_get(na) {
            if is_dir.unsafe_get(nb) {
              load.unsafe_set(na, load.unsafe_get(na) - me * dir_val.unsafe_get(nb))
            } else {
              coo.push(na, nb, me)
            }
          }
        }
      }
    }
  }
  for dn in dirichlet_nodes {
    coo.push(dn, dn, 1.0)
    load.unsafe_set(dn, dir_val.unsafe_get(dn))
  }
  @sparse.cg_ic0(coo.to_csr(), load, tol~).x
}
