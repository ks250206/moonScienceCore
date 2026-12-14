///|
/// Phase-field microstructure evolution, nonlinear diffusion, and 2D linear elasticity FEM:
/// - `solve_cahn_hilliard_2d`: Mass-conserving Eyre-stabilized semi-implicit Fourier spectral solver
/// - `solve_allen_cahn_2d`: Non-conserved semi-implicit Fourier spectral grain-growth solver
/// - `solve_nonlinear_diffusion_1d`: Conservative finite-volume Picard-implicit solver for `d_t u = d_x(D(u) d_x u)`
/// - `solve_elasticity_2d_fem`: 2D linear isotropic elasticity P1 triangular FEM (plane stress / plane strain)

///|
/// Result of 2D phase-field simulation (`solve_cahn_hilliard_2d` or `solve_allen_cahn_2d`).
#derive(Debug)
pub struct PhaseFieldResult {
  field : Array[Array[Double]]
  final_energy : Double
  total_mass : Double
  n_steps : Int
}

///|
fn compute_k2_grid_rfft(ny : Int, nx : Int, lx : Double, ly : Double) -> Array[Array[Double]] {
  let half = nx / 2 + 1
  let dkx = @numeric.TAU / lx
  let dky = @numeric.TAU / ly
  let k2 : Array[Array[Double]] = []
  for j = 0; j < ny; j = j + 1 {
    let ky_idx = if j <= ny / 2 { j } else { j - ny }
    let ky = ky_idx.to_double() * dky
    let ky2 = ky * ky
    let row = Array::make(half, 0.0)
    for i = 0; i < half; i = i + 1 {
      let kx = i.to_double() * dkx
      row[i] = kx * kx + ky2
    }
    k2.push(row)
  }
  k2
}

///|
/// Computes Ginzburg-Landau free energy `int (0.25*(c^2 - 1)^2 + 0.5*kappa*|grad c|^2) dx dy`
/// and total mass `int c dx dy` on a periodic 2D grid.
fn phase_field_energy_mass(
  c : Array[Array[Double]],
  lx : Double,
  ly : Double,
  kappa : Double,
) -> (Double, Double) {
  let ny = c.length()
  let nx = c[0].length()
  let dx = lx / nx.to_double()
  let dy = ly / ny.to_double()
  let da = dx * dy
  let inv_2dx = 0.5 / dx
  let inv_2dy = 0.5 / dy
  let mut energy = 0.0
  let mut mass = 0.0
  for j = 0; j < ny; j = j + 1 {
    let jp = (j + 1) % ny
    let jm = (j + ny - 1) % ny
    for i = 0; i < nx; i = i + 1 {
      let ip = (i + 1) % nx
      let im = (i + nx - 1) % nx
      let cij = c[j][i]
      mass += cij * da
      let bulk = 0.25 * (cij * cij - 1.0) * (cij * cij - 1.0)
      let gx = (c[j][ip] - c[j][im]) * inv_2dx
      let gy = (c[jp][i] - c[jm][i]) * inv_2dy
      energy += (bulk + 0.5 * kappa * (gx * gx + gy * gy)) * da
    }
  }
  (energy, mass)
}

///|
/// Solves the 2D periodic Cahn-Hilliard phase-separation equation:
/// `dc/dt = M * laplacian(c^3 - c - kappa * laplacian(c))`
/// using an unconditionally energy-stable Eyre-stabilized semi-implicit Fourier spectral scheme.
/// Conserves total mass `int c dx dy` to machine precision across all time steps.
pub fn solve_cahn_hilliard_2d(
  c0 : Array[Array[Double]],
  lx : Double,
  ly : Double,
  dt : Double,
  n_steps : Int,
  mobility? : Double = 1.0,
  kappa? : Double = 0.01,
  stabilization? : Double = 2.0,
) -> PhaseFieldResult raise @numeric.NumericError {
  let ny = c0.length()
  if ny < 2 || c0[0].length() < 2 {
    raise @numeric.InvalidDimension("solve_cahn_hilliard_2d: grid must be at least 2x2")
  }
  let nx = c0[0].length()
  if lx <= 0.0 || ly <= 0.0 || dt <= 0.0 || n_steps < 0 || mobility <= 0.0 || kappa < 0.0 {
    raise @numeric.InvalidInput("solve_cahn_hilliard_2d: invalid physical or time parameters")
  }
  let half = nx / 2 + 1
  let k2 = compute_k2_grid_rfft(ny, nx, lx, ly)
  let mut field = Array::makei(ny, fn(j) { c0[j].copy() })
  let nl = Array::makei(ny, fn(_) { Array::make(nx, 0.0) })
  // Precompute spectral denominators: 1 + dt * M * (S * k^2 + kappa * k^4)
  let inv_denom = Array::makei(ny, fn(j) {
    Array::makei(half, fn(i) {
      let k2_ij = k2[j][i]
      1.0 / (1.0 + dt * mobility * (stabilization * k2_ij + kappa * k2_ij * k2_ij))
    })
  })
  let c_hat = @fft.rfft2(field)
  for _step = 0; _step < n_steps; _step = _step + 1 {
    // Nonlinear explicit term f_nl(c) = c^3 - (1 + S) * c
    for j = 0; j < ny; j = j + 1 {
      let row = field[j]
      let nl_row = nl[j]
      for i = 0; i < nx; i = i + 1 {
        let v = row[i]
        nl_row[i] = v * v * v - (1.0 + stabilization) * v
      }
    }
    let nl_hat = @fft.rfft2(nl)
    for j = 0; j < ny; j = j + 1 {
      for i = 0; i < half; i = i + 1 {
        let coef = -dt * mobility * k2[j][i]
        let num = c_hat[j][i] + nl_hat[j][i].scale(coef)
        c_hat[j][i] = num.scale(inv_denom[j][i])
      }
    }
    field = @fft.irfft2(c_hat, n_cols=nx)
  }
  let (energy, mass) = phase_field_energy_mass(field, lx, ly, kappa)
  { field, final_energy: energy, total_mass: mass, n_steps }
}

///|
/// Solves the 2D periodic Allen-Cahn phase-field equation:
/// `dphi/dt = -L * (phi^3 - phi - epsilon^2 * laplacian(phi))`
/// using an Eyre-stabilized semi-implicit Fourier spectral scheme.
pub fn solve_allen_cahn_2d(
  phi0 : Array[Array[Double]],
  lx : Double,
  ly : Double,
  dt : Double,
  n_steps : Int,
  mobility? : Double = 1.0,
  epsilon? : Double = 0.05,
  stabilization? : Double = 2.0,
) -> PhaseFieldResult raise @numeric.NumericError {
  let ny = phi0.length()
  if ny < 2 || phi0[0].length() < 2 {
    raise @numeric.InvalidDimension("solve_allen_cahn_2d: grid must be at least 2x2")
  }
  let nx = phi0[0].length()
  if lx <= 0.0 || ly <= 0.0 || dt <= 0.0 || n_steps < 0 || mobility <= 0.0 || epsilon < 0.0 {
    raise @numeric.InvalidInput("solve_allen_cahn_2d: invalid parameters")
  }
  let half = nx / 2 + 1
  let k2 = compute_k2_grid_rfft(ny, nx, lx, ly)
  let eps2 = epsilon * epsilon
  let mut field = Array::makei(ny, fn(j) { phi0[j].copy() })
  let nl = Array::makei(ny, fn(_) { Array::make(nx, 0.0) })
  let inv_denom = Array::makei(ny, fn(j) {
    Array::makei(half, fn(i) {
      1.0 / (1.0 + dt * mobility * (stabilization + eps2 * k2[j][i]))
    })
  })
  let p_hat = @fft.rfft2(field)
  for _step = 0; _step < n_steps; _step = _step + 1 {
    for j = 0; j < ny; j = j + 1 {
      let row = field[j]
      let nl_row = nl[j]
      for i = 0; i < nx; i = i + 1 {
        let v = row[i]
        nl_row[i] = v * v * v - (1.0 + stabilization) * v
      }
    }
    let nl_hat = @fft.rfft2(nl)
    for j = 0; j < ny; j = j + 1 {
      for i = 0; i < half; i = i + 1 {
        let num = p_hat[j][i] + nl_hat[j][i].scale(-dt * mobility)
        p_hat[j][i] = num.scale(inv_denom[j][i])
      }
    }
    field = @fft.irfft2(p_hat, n_cols=nx)
  }
  let (energy, mass) = phase_field_energy_mass(field, lx, ly, eps2)
  { field, final_energy: energy, total_mass: mass, n_steps }
}

///|
/// Solves 1D nonlinear Fickian diffusion `du/dt = d/dx (D(u) * du/dx)` on a uniform cell-centered grid
/// with spacing `dx` using conservative finite volumes and Picard-iterated backward Euler.
/// When `left_dirichlet` / `right_dirichlet` is `None`, enforces zero-flux (Neumann) boundary conditions.
pub fn solve_nonlinear_diffusion_1d(
  u0 : Array[Double],
  dx : Double,
  dt : Double,
  n_steps : Int,
  diffusivity : (Double) -> Double,
  left_dirichlet? : Double,
  right_dirichlet? : Double,
  picard_iters? : Int = 6,
) -> Array[Double] raise @numeric.NumericError {
  let n = u0.length()
  if n < 3 {
    raise @numeric.InvalidDimension("solve_nonlinear_diffusion_1d: requires at least 3 cells")
  }
  if dx <= 0.0 || dt <= 0.0 || n_steps < 0 {
    raise @numeric.InvalidInput("solve_nonlinear_diffusion_1d: invalid dx, dt, or n_steps")
  }
  let r = dt / (dx * dx)
  let mut u = u0.copy()
  let lower = Array::make(n - 1, 0.0)
  let diag = Array::make(n, 0.0)
  let upper = Array::make(n - 1, 0.0)
  let rhs = Array::make(n, 0.0)

  for _step = 0; _step < n_steps; _step = _step + 1 {
    let mut u_iter = u.copy()
    for _p = 0; _p < picard_iters; _p = _p + 1 {
      // Harmonic/arithmetic face diffusivities D_{i+1/2} = 0.5 * (D(u_i) + D(u_{i+1}))
      let d_cell = Array::makei(n, fn(i) { diffusivity(u_iter[i]) })
      for i = 0; i < n; i = i + 1 {
        let d_left = if i > 0 { 0.5 * (d_cell[i - 1] + d_cell[i]) } else { 0.0 }
        let d_right = if i + 1 < n { 0.5 * (d_cell[i] + d_cell[i + 1]) } else { 0.0 }
        diag[i] = 1.0 + r * (d_left + d_right)
        rhs[i] = u[i]
        if i > 0 { lower[i - 1] = -r * d_left }
        if i + 1 < n { upper[i] = -r * d_right }
      }
      match left_dirichlet {
        Some(v_l) => {
          diag[0] = 1.0
          upper[0] = 0.0
          rhs[0] = v_l
        }
        None => ()
      }
      match right_dirichlet {
        Some(v_r) => {
          diag[n - 1] = 1.0
          lower[n - 2] = 0.0
          rhs[n - 1] = v_r
        }
        None => ()
      }
      let u_next = @linalg.solve_tridiagonal(lower, diag, upper, rhs)
      let mut max_diff = 0.0
      for i = 0; i < n; i = i + 1 {
        let df = (u_next[i] - u_iter[i]).abs()
        if df > max_diff { max_diff = df }
      }
      u_iter = u_next
      if max_diff < 1.0e-11 {
        break
      }
    }
    u = u_iter
  }
  u
}

///|
/// Result of 2D linear isotropic elasticity P1 triangular FEM solver (`solve_elasticity_2d_fem`).
#derive(Debug)
pub struct Elasticity2DResult {
  ux : Array[Double]
  uy : Array[Double]
  sigma_xx : Array[Double]
  sigma_yy : Array[Double]
  tau_xy : Array[Double]
  von_mises : Array[Double]
}

///|
/// 2D linear isotropic elasticity P1 constant-strain triangle (CST) FEM solver.
/// - `dirichlet_bcs`: array of `(node_index, fixed_ux_opt, fixed_uy_opt)` constraints
/// - `nodal_loads`: optional array of `(node_index, fx, fy)` point loads
/// - `body_force`: optional uniform body force `(bx, by)` per unit area
/// - `plane_stress`: `true` for plane stress (thin plate), `false` for plane strain
pub fn solve_elasticity_2d_fem(
  mesh : @mesh.TriMesh2D,
  youngs_modulus : Double,
  poisson_ratio : Double,
  dirichlet_bcs : Array[(Int, Double?, Double?)],
  nodal_loads? : Array[(Int, Double, Double)] = [],
  body_force? : (Double, Double) = (0.0, 0.0),
  plane_stress? : Bool = true,
) -> Elasticity2DResult raise @numeric.NumericError {
  if youngs_modulus <= 0.0 || poisson_ratio <= -1.0 || poisson_ratio >= 0.5 {
    raise @numeric.OutOfRange("solve_elasticity_2d_fem: invalid E or nu")
  }
  let n_nodes = mesh.vertices.length()
  let n_dof = 2 * n_nodes
  if n_nodes == 0 || mesh.triangles.is_empty() {
    raise @numeric.InvalidDimension("solve_elasticity_2d_fem: empty mesh")
  }
  // Constitutive matrix D (3x3 symmetric): [sxx, syy, txy]^T = D * [exx, eyy, gxy]^T
  let (d11, d12, d33) = if plane_stress {
    let c = youngs_modulus / (1.0 - poisson_ratio * poisson_ratio)
    (c, c * poisson_ratio, c * 0.5 * (1.0 - poisson_ratio))
  } else {
    let c = youngs_modulus / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    (c * (1.0 - poisson_ratio), c * poisson_ratio, c * 0.5 * (1.0 - 2.0 * poisson_ratio))
  }

  let fixed = Array::make(n_dof, false)
  let fixed_val = Array::make(n_dof, 0.0)
  for bc in dirichlet_bcs {
    let (node, ux_opt, uy_opt) = bc
    if node < 0 || node >= n_nodes {
      raise @numeric.OutOfRange("solve_elasticity_2d_fem: BC node index out of range")
    }
    match ux_opt {
      Some(v) => {
        fixed[2 * node] = true
        fixed_val[2 * node] = v
      }
      None => ()
    }
    match uy_opt {
      Some(v) => {
        fixed[2 * node + 1] = true
        fixed_val[2 * node + 1] = v
      }
      None => ()
    }
  }

  let rhs = Array::make(n_dof, 0.0)
  for load in nodal_loads {
    let (node, fx, fy) = load
    if node >= 0 && node < n_nodes {
      rhs[2 * node] += fx
      rhs[2 * node + 1] += fy
    }
  }
  let (bx, by) = body_force

  let coo = @sparse.CooMatrix::new(n_dof, n_dof)
  let n_tris = mesh.triangles.length()
  // Scale-invariant degenerate-triangle area threshold based on mesh bounding box
  let mut xmin = mesh.vertices[0].x
  let mut xmax = xmin
  let mut ymin = mesh.vertices[0].y
  let mut ymax = ymin
  for v in mesh.vertices {
    if v.x < xmin { xmin = v.x }
    if v.x > xmax { xmax = v.x }
    if v.y < ymin { ymin = v.y }
    if v.y > ymax { ymax = v.y }
  }
  let bbox_area = (xmax - xmin) * (ymax - ymin)
  let min_area = if bbox_area > 0.0 { 1.0e-14 * bbox_area } else { 1.0e-300 }
  // Store element B-matrix coefficients for stress post-processing
  let b_list : Array[(Double, Double, Double, Double, Double, Double, Double)] = []
  for t_idx = 0; t_idx < n_tris; t_idx = t_idx + 1 {
    let (n0, n1, n2) = mesh.triangles[t_idx]
    let p0 = mesh.vertices[n0]
    let p1 = mesh.vertices[n1]
    let p2 = mesh.vertices[n2]
    let two_a = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
    let area = 0.5 * two_a.abs()
    if area <= min_area {
      b_list.push((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
      continue
    }
    let inv_2a = 1.0 / two_a
    let b0 = (p1.y - p2.y) * inv_2a
    let b1 = (p2.y - p0.y) * inv_2a
    let b2 = (p0.y - p1.y) * inv_2a
    let c0 = (p2.x - p1.x) * inv_2a
    let c1 = (p0.x - p2.x) * inv_2a
    let c2 = (p1.x - p0.x) * inv_2a
    b_list.push((b0, b1, b2, c0, c1, c2, area))

    // Strain-displacement B (3 x 6): cols correspond to [u0, v0, u1, v1, u2, v2]
    let b_row0 : FixedArray[Double] = [b0, 0.0, b1, 0.0, b2, 0.0]
    let b_row1 : FixedArray[Double] = [0.0, c0, 0.0, c1, 0.0, c2]
    let b_row2 : FixedArray[Double] = [c0, b0, c1, b1, c2, b2]
    let dofs : FixedArray[Int] = [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]

    // Body force distribution (area / 3 per vertex)
    let bf_x = bx * area / 3.0
    let bf_y = by * area / 3.0
    rhs[2 * n0] += bf_x
    rhs[2 * n0 + 1] += bf_y
    rhs[2 * n1] += bf_x
    rhs[2 * n1 + 1] += bf_y
    rhs[2 * n2] += bf_x
    rhs[2 * n2 + 1] += bf_y

    // Element stiffness K_e = area * B^T * D * B
    for a = 0; a < 6; a = a + 1 {
      let da = dofs[a]
      let ba0 = b_row0[a]
      let ba1 = b_row1[a]
      let ba2 = b_row2[a]
      // D * B[:, a]
      let db0 = d11 * ba0 + d12 * ba1
      let db1 = d12 * ba0 + d11 * ba1
      let db2 = d33 * ba2
      for b = 0; b < 6; b = b + 1 {
        let db = dofs[b]
        let ke_ab = area * (b_row0[b] * db0 + b_row1[b] * db1 + b_row2[b] * db2)
        if !fixed[da] {
          if fixed[db] {
            rhs[da] -= ke_ab * fixed_val[db]
          } else {
            coo.push(da, db, ke_ab)
          }
        }
      }
    }
  }
  for dof = 0; dof < n_dof; dof = dof + 1 {
    if fixed[dof] {
      coo.push(dof, dof, 1.0)
      rhs[dof] = fixed_val[dof]
    }
  }
  let k_csr = coo.to_csr()
  let u_all = @sparse.sparse_lu_solve(k_csr, rhs)
  let ux = Array::makei(n_nodes, fn(i) { u_all[2 * i] })
  let uy = Array::makei(n_nodes, fn(i) { u_all[2 * i + 1] })

  // Compute per-element stresses and von Mises equivalent stress
  let sigma_xx = Array::make(n_tris, 0.0)
  let sigma_yy = Array::make(n_tris, 0.0)
  let tau_xy = Array::make(n_tris, 0.0)
  let von_mises = Array::make(n_tris, 0.0)
  for t_idx = 0; t_idx < n_tris; t_idx = t_idx + 1 {
    let (n0, n1, n2) = mesh.triangles[t_idx]
    let (b0, b1, b2, c0, c1, c2, area) = b_list[t_idx]
    if area <= min_area {
      continue
    }
    let exx = b0 * ux[n0] + b1 * ux[n1] + b2 * ux[n2]
    let eyy = c0 * uy[n0] + c1 * uy[n1] + c2 * uy[n2]
    let gxy = c0 * ux[n0] + b0 * uy[n0] + c1 * ux[n1] + b1 * uy[n1] + c2 * ux[n2] + b2 * uy[n2]
    let sxx = d11 * exx + d12 * eyy
    let syy = d12 * exx + d11 * eyy
    let txy = d33 * gxy
    sigma_xx[t_idx] = sxx
    sigma_yy[t_idx] = syy
    tau_xy[t_idx] = txy
    let vm2 = if plane_stress {
      sxx * sxx - sxx * syy + syy * syy + 3.0 * txy * txy
    } else {
      // Plane strain: out-of-plane stress sigma_zz = nu * (sigma_xx + sigma_yy)
      let szz = poisson_ratio * (sxx + syy)
      let d1 = sxx - syy
      let d2 = syy - szz
      let d3 = szz - sxx
      0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * txy * txy
    }
    von_mises[t_idx] = (if vm2 > 0.0 { vm2 } else { 0.0 }).sqrt()
  }
  { ux, uy, sigma_xx, sigma_yy, tau_xy, von_mises }
}
