///|
/// Partial Differential Equation (PDE) solvers:
/// - FDM: 1D Poisson, 1D Heat/Diffusion (Crank-Nicolson), 2D Poisson (sparse CG)
/// - FVM: 1D conservative variable-diffusivity steady diffusion `-d/dx(D(x) du/dx) = s(x)`
/// - FEM: 2D linear P1 triangular Galerkin FEM for Poisson `-div(grad u) = f` on `TriMesh2D`.

///|
/// Boundary condition specification for 1D PDE boundaries.
#derive(Eq, Debug)
pub(all) enum BoundaryCond {
  Dirichlet(Double) // u = value
  Neumann(Double) // du/dn = flux (outward normal derivative: -u' at left, +u' at right)
}

///|
/// 1D Finite Difference Poisson solver: `-u''(x) = f(x)` on a uniform `Grid1D`
/// with Dirichlet or Neumann boundary conditions (`O(N)` tridiagonal solve).
pub fn solve_poisson_1d_fdm(
  grid : @mesh.Grid1D,
  rhs : Array[Double],
  bc_left : BoundaryCond,
  bc_right : BoundaryCond,
) -> Array[Double] raise @numeric.NumericError {
  let n = grid.len()
  if rhs.length() != n || n < 3 {
    raise @numeric.InvalidDimension("solve_poisson_1d_fdm: rhs length mismatch")
  }
  let h = grid.dx(0)
  let h2 = h * h
  let lower = Array::make(n - 1, -1.0 / h2)
  let diag = Array::make(n, 2.0 / h2)
  let upper = Array::make(n - 1, -1.0 / h2)
  let b = rhs.copy()

  match bc_left {
    Dirichlet(val) => {
      diag[0] = 1.0
      upper[0] = 0.0
      b[0] = val
    }
    Neumann(flux) => {
      // Outward normal at left is -x: -u'(a) = flux => (u0 - u1)/h = flux
      diag[0] = 1.0 / h
      upper[0] = -1.0 / h
      b[0] = flux
    }
  }
  match bc_right {
    Dirichlet(val) => {
      lower[n - 2] = 0.0
      diag[n - 1] = 1.0
      b[n - 1] = val
    }
    Neumann(flux) => {
      // Outward normal at right is +x: u'(b) = flux => (u_{n-1} - u_{n-2})/h = flux
      lower[n - 2] = -1.0 / h
      diag[n - 1] = 1.0 / h
      b[n - 1] = flux
    }
  }
  @linalg.solve_tridiagonal(lower, diag, upper, b)
}

///|
/// 1D Heat / Fickian Diffusion time evolution `du/dt = alpha * d^2u/dx^2` via
/// unconditionally stable 2nd-order Crank-Nicolson scheme (Dirichlet boundary conditions).
pub fn solve_heat_1d_crank_nicolson(
  grid : @mesh.Grid1D,
  u0 : Array[Double],
  alpha : Double,
  dt : Double,
  n_steps : Int,
  u_left : Double,
  u_right : Double,
) -> Array[Double] raise @numeric.NumericError {
  let n = grid.len()
  if u0.length() != n || alpha <= 0.0 || dt <= 0.0 || n < 3 {
    raise @numeric.InvalidInput("solve_heat_1d_crank_nicolson: invalid parameters")
  }
  let h = grid.dx(0)
  let r = 0.5 * alpha * dt / (h * h)
  let m = n - 2 // interior nodes 1..n-2
  let lower = Array::make(m - 1, -r)
  let diag = Array::make(m, 1.0 + 2.0 * r)
  let upper = Array::make(m - 1, -r)
  let u = u0.copy()
  u[0] = u_left
  u[n - 1] = u_right

  for _step = 0; _step < n_steps; _step = _step + 1 {
    let rhs = Array::make(m, 0.0)
    for k = 0; k < m; k = k + 1 {
      let i = k + 1
      rhs[k] = r * u[i - 1] + (1.0 - 2.0 * r) * u[i] + r * u[i + 1]
    }
    rhs[0] += r * u_left
    rhs[m - 1] += r * u_right
    let interior = @linalg.solve_tridiagonal(lower, diag, upper, rhs)
    u[0] = u_left
    for k = 0; k < m; k = k + 1 {
      u[k + 1] = interior[k]
    }
    u[n - 1] = u_right
  }
  u
}

///|
/// 1D Finite Volume Method (FVM) for steady conservative diffusion with heterogeneous diffusivity:
/// `-d/dx (D(x) * du/dx) = source(x)` using harmonic-mean interface diffusivities.
/// Cell centers are `grid.cell_centers()` (`N - 1` finite-volume cells) with Dirichlet ends.
pub fn solve_diffusion_1d_fvm(
  grid : @mesh.Grid1D,
  diffusivity : Array[Double],
  source : Array[Double],
  u_left : Double,
  u_right : Double,
) -> Array[Double] raise @numeric.NumericError {
  let n_cells = grid.len() - 1
  if diffusivity.length() != n_cells || source.length() != n_cells || n_cells < 2 {
    raise @numeric.InvalidDimension("solve_diffusion_1d_fvm: cell array length mismatch")
  }
  let dx = Array::makei(n_cells, fn(i) { grid.dx(i) })
  let lower = Array::make(n_cells - 1, 0.0)
  let diag = Array::make(n_cells, 0.0)
  let upper = Array::make(n_cells - 1, 0.0)
  let rhs = Array::makei(n_cells, fn(i) { source[i] * dx[i] })

  for i = 0; i < n_cells; i = i + 1 {
    // Left face transmissibility
    if i == 0 {
      let t_l = 2.0 * diffusivity[0] / dx[0]
      diag[0] += t_l
      rhs[0] += t_l * u_left
    } else {
      // Harmonic-weighted interface conductance between cell i-1 and cell i
      let t_l = 2.0 / (dx[i - 1] / diffusivity[i - 1] + dx[i] / diffusivity[i])
      lower[i - 1] = -t_l
      diag[i] += t_l
    }
    // Right face transmissibility
    if i == n_cells - 1 {
      let t_r = 2.0 * diffusivity[n_cells - 1] / dx[n_cells - 1]
      diag[i] += t_r
      rhs[i] += t_r * u_right
    } else {
      let t_r = 2.0 / (dx[i] / diffusivity[i] + dx[i + 1] / diffusivity[i + 1])
      upper[i] = -t_r
      diag[i] += t_r
    }
  }
  @linalg.solve_tridiagonal(lower, diag, upper, rhs)
}

///|
/// 2D Finite Difference Poisson solver `-nabla^2 u = f` on a uniform `Grid2D`
/// with Dirichlet boundary values `bc_fn(x, y)`, solved via sparse Conjugate Gradient (`@sparse.cg`).
pub fn solve_poisson_2d_fdm(
  grid : @mesh.Grid2D,
  rhs_fn : (Double, Double) -> Double,
  bc_fn : (Double, Double) -> Double,
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let nx = grid.nx()
  let ny = grid.ny()
  let hx = grid.x[1] - grid.x[0]
  let hy = grid.y[1] - grid.y[0]
  let inv_hx2 = 1.0 / (hx * hx)
  let inv_hy2 = 1.0 / (hy * hy)
  let n_total = nx * ny
  let coo = @sparse.CooMatrix::new(n_total, n_total)
  let b = Array::make(n_total, 0.0)
  for iy = 0; iy < ny; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = grid.node_index(ix, iy)
      let x = grid.x[ix]
      let y = grid.y[iy]
      if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 {
        coo.push(id, id, 1.0)
        b[id] = bc_fn(x, y)
      } else {
        coo.push(id, id, 2.0 * (inv_hx2 + inv_hy2))
        let mut rhs_val = rhs_fn(x, y)
        // Symmetrize Dirichlet elimination so A stays SPD for CG!
        let neighbors : Array[(Int, Int, Double)] = [
          (ix - 1, iy, inv_hx2),
          (ix + 1, iy, inv_hx2),
          (ix, iy - 1, inv_hy2),
          (ix, iy + 1, inv_hy2),
        ]
        for nb in neighbors {
          let (nx_i, ny_i, w) = nb
          if nx_i == 0 || nx_i == nx - 1 || ny_i == 0 || ny_i == ny - 1 {
            rhs_val += w * bc_fn(grid.x[nx_i], grid.y[ny_i])
          } else {
            coo.push(id, grid.node_index(nx_i, ny_i), -w)
          }
        }
        b[id] = rhs_val
      }
    }
  }
  let csr = coo.to_csr()
  @sparse.cg_ic0(csr, b, tol~).x
}

///|
/// 2D Linear P1 Triangular Finite Element Method (FEM) for Poisson equation `-nabla^2 u = f`
/// on an unstructured `@mesh.TriMesh2D` with Dirichlet boundary condition `bc_fn(x, y)`.
/// Assembles element stiffness matrices into `@sparse.CsrMatrix` and solves via `@sparse.cg`.
pub fn solve_poisson_2d_fem(
  mesh : @mesh.TriMesh2D,
  rhs_fn : (Double, Double) -> Double,
  bc_fn : (Double, Double) -> Double,
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let n_nodes = mesh.vertices.length()
  let is_bc = Array::make(n_nodes, false)
  let bc_val = Array::make(n_nodes, 0.0)
  for bn in mesh.boundary_nodes {
    is_bc[bn] = true
    let p = mesh.vertices[bn]
    bc_val[bn] = bc_fn(p.x, p.y)
  }
  let coo = @sparse.CooMatrix::new(n_nodes, n_nodes)
  let load = Array::make(n_nodes, 0.0)

  // Assemble P1 element stiffness K^e and load vector f^e
  for tri in mesh.triangles {
    let (i0, i1, i2) = tri
    let p0 = mesh.vertices[i0]
    let p1 = mesh.vertices[i1]
    let p2 = mesh.vertices[i2]
    let det = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
    let area = 0.5 * det.abs()
    if area <= 1.0e-18 {
      continue
    }
    // Basis gradients: grad(phi_a) = [b_a, c_a] / (2*area)
    let b_c = [p1.y - p2.y, p2.y - p0.y, p0.y - p1.y]
    let c_c = [p2.x - p1.x, p0.x - p2.x, p1.x - p0.x]
    let nodes = [i0, i1, i2]
    // 1-point centroid quadrature for load vector (exact for constant/linear f)
    let cx = (p0.x + p1.x + p2.x) / 3.0
    let cy = (p0.y + p1.y + p2.y) / 3.0
    let f_elem = rhs_fn(cx, cy) * area / 3.0
    for a = 0; a < 3; a = a + 1 {
      let na = nodes[a]
      if !is_bc[na] {
        load[na] += f_elem
      }
      for b = 0; b < 3; b = b + 1 {
        let nb = nodes[b]
        let ke_ab = (b_c[a] * b_c[b] + c_c[a] * c_c[b]) / (4.0 * area)
        if !is_bc[na] {
          if is_bc[nb] {
            load[na] -= ke_ab * bc_val[nb]
          } else {
            coo.push(na, nb, ke_ab)
          }
        }
      }
    }
  }
  for bn in mesh.boundary_nodes {
    coo.push(bn, bn, 1.0)
    load[bn] = bc_val[bn]
  }
  let csr = coo.to_csr()
  @sparse.cg_ic0(csr, load, tol~).x
}
