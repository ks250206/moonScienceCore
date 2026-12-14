///|
/// Advanced PDE solvers:
/// - 1D Upwind-stabilized Advection-Diffusion FDM (`-D u'' + v u' = s`)
/// - 2D Time-Dependent Heat/Diffusion Backward-Euler FDM (`@sparse.cg`)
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
      // Backward difference for u'
      lower[i - 1] = -d_coeff - velocity / h
      diag[i] = 2.0 * d_coeff + velocity / h
      upper[i] = -d_coeff
    } else {
      // Forward difference for u'
      lower[i - 1] = -d_coeff
      diag[i] = 2.0 * d_coeff - velocity / h
      upper[i] = -d_coeff + velocity / h
    }
  }
  @linalg.solve_tridiagonal(lower, diag, upper, rhs)
}

///|
/// 2D Time-dependent Heat/Diffusion `du/dt = alpha * nabla^2 u` on `Grid2D`
/// using unconditionally stable Backward-Euler time stepping solved via sparse CG.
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
  let hx = grid.x[1] - grid.x[0]
  let hy = grid.y[1] - grid.y[0]
  let rx = alpha * dt / (hx * hx)
  let ry = alpha * dt / (hy * hy)
  let coo = @sparse.CooMatrix::new(n_total, n_total)
  for iy = 0; iy < ny; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = grid.node_index(ix, iy)
      if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 {
        coo.push(id, id, 1.0)
      } else {
        coo.push(id, id, 1.0 + 2.0 * (rx + ry))
        let nbs = [
          (ix - 1, iy, rx),
          (ix + 1, iy, rx),
          (ix, iy - 1, ry),
          (ix, iy + 1, ry),
        ]
        for nb in nbs {
          let (nx_i, ny_i, w) = nb
          if !(nx_i == 0 || nx_i == nx - 1 || ny_i == 0 || ny_i == ny - 1) {
            coo.push(id, grid.node_index(nx_i, ny_i), -w)
          }
        }
      }
    }
  }
  let csr = coo.to_csr()
  let mut u = u0.copy()
  for _step = 0; _step < n_steps; _step = _step + 1 {
    let rhs = Array::make(n_total, 0.0)
    for iy = 0; iy < ny; iy = iy + 1 {
      for ix = 0; ix < nx; ix = ix + 1 {
        let id = grid.node_index(ix, iy)
        if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 {
          rhs[id] = bc_fn(grid.x[ix], grid.y[iy])
        } else {
          let mut rv = u[id]
          let nbs = [
            (ix - 1, iy, rx),
            (ix + 1, iy, rx),
            (ix, iy - 1, ry),
            (ix, iy + 1, ry),
          ]
          for nb in nbs {
            let (nx_i, ny_i, w) = nb
            if nx_i == 0 || nx_i == nx - 1 || ny_i == 0 || ny_i == ny - 1 {
              rv += w * bc_fn(grid.x[nx_i], grid.y[ny_i])
            }
          }
          rhs[id] = rv
        }
      }
    }
    u = @sparse.cg(csr, rhs, x0=u, tol~).x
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
/// and Robin/Neumann boundary edges (`du/dn + gamma * u = flux`).
pub fn solve_poisson_2d_fem_mixed(
  mesh : @mesh.TriMesh2D,
  rhs_fn : (Double, Double) -> Double,
  dirichlet_nodes : Array[Int],
  dirichlet_fn : (Double, Double) -> Double,
  robin_edges : Array[RobinEdge],
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let n_nodes = mesh.vertices.length()
  let is_dir = Array::make(n_nodes, false)
  let dir_val = Array::make(n_nodes, 0.0)
  for dn in dirichlet_nodes {
    is_dir[dn] = true
    let p = mesh.vertices[dn]
    dir_val[dn] = dirichlet_fn(p.x, p.y)
  }
  let coo = @sparse.CooMatrix::new(n_nodes, n_nodes)
  let load = Array::make(n_nodes, 0.0)
  // Interior stiffness & load assembly
  for tri in mesh.triangles {
    let (i0, i1, i2) = tri
    let p0 = mesh.vertices[i0]
    let p1 = mesh.vertices[i1]
    let p2 = mesh.vertices[i2]
    let det = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
    let area = 0.5 * det.abs()
    if area <= 1.0e-18 { continue }
    let b_c = [p1.y - p2.y, p2.y - p0.y, p0.y - p1.y]
    let c_c = [p2.x - p1.x, p0.x - p2.x, p1.x - p0.x]
    let nodes = [i0, i1, i2]
    let cx = (p0.x + p1.x + p2.x) / 3.0
    let cy = (p0.y + p1.y + p2.y) / 3.0
    let f_elem = rhs_fn(cx, cy) * area / 3.0
    for a = 0; a < 3; a = a + 1 {
      let na = nodes[a]
      if !is_dir[na] { load[na] += f_elem }
      for b = 0; b < 3; b = b + 1 {
        let nb = nodes[b]
        let ke = (b_c[a] * b_c[b] + c_c[a] * c_c[b]) / (4.0 * area)
        if !is_dir[na] {
          if is_dir[nb] {
            load[na] -= ke * dir_val[nb]
          } else {
            coo.push(na, nb, ke)
          }
        }
      }
    }
  }
  // Robin/Neumann edge contributions: int_e gamma * phi_a * phi_b ds and int_e flux * phi_a ds
  for edge in robin_edges {
    let p0 = mesh.vertices[edge.n0]
    let p1 = mesh.vertices[edge.n1]
    let elen = p0.distance(p1)
    let enodes = [edge.n0, edge.n1]
    for a = 0; a < 2; a = a + 1 {
      let na = enodes[a]
      if !is_dir[na] {
        load[na] += 0.5 * elen * edge.flux
      }
      if edge.gamma != 0.0 {
        for b = 0; b < 2; b = b + 1 {
          let nb = enodes[b]
          let me = edge.gamma * elen * (if a == b { 1.0 / 3.0 } else { 1.0 / 6.0 })
          if !is_dir[na] {
            if is_dir[nb] {
              load[na] -= me * dir_val[nb]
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
    load[dn] = dir_val[dn]
  }
  @sparse.cg(coo.to_csr(), load, tol~).x
}
