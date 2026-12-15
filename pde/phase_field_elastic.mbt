///|
/// Phase-field microstructure evolution, nonlinear diffusion, and 2D linear elasticity FEM:
/// - `solve_cahn_hilliard_2d`: Mass-conserving Eyre-stabilized semi-implicit Fourier spectral solver
///   with precomputed 1D `@fft.FftPlan`s and zero-allocation flat `FixedArray` time loop
/// - `solve_allen_cahn_2d`: Non-conserved semi-implicit Fourier spectral grain-growth solver
/// - `solve_nonlinear_diffusion_1d`: Conservative finite-volume Picard-implicit solver for `d_t u = d_x(D(u) d_x u)`
/// - `solve_elasticity_2d_fem`: 2D linear isotropic elasticity P1 triangular FEM (SPD Cholesky / IC0-PCG)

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
/// Precompute flat `ny x (nx/2 + 1)` squared wavenumber grid `k^2 = kx^2 + ky^2`.
fn compute_k2_flat(ny : Int, nx : Int, lx : Double, ly : Double) -> FixedArray[Double] {
  let half = nx / 2 + 1
  let dkx = @numeric.TAU / lx
  let dky = @numeric.TAU / ly
  let k2 = FixedArray::make(ny * half, 0.0)
  for j = 0; j < ny; j = j + 1 {
    let ky_idx = if j <= ny / 2 { j } else { j - ny }
    let ky = ky_idx.to_double() * dky
    let ky2 = ky * ky
    let row_off = j * half
    for i = 0; i < half; i = i + 1 {
      let kx = i.to_double() * dkx
      k2.unsafe_set(row_off + i, kx * kx + ky2)
    }
  }
  k2
}

///|
/// Zero-allocation forward 2D real-to-half-complex FFT (`ny x nx` real -> `ny x (nx/2 + 1)` split complex),
/// packing 2 real rows per complex FFT for 2x row throughput.
fn rfft2_flat_into(
  src : FixedArray[Double],
  ny : Int,
  nx : Int,
  plan_x : Plan1D,
  plan_y : Plan1D,
  row_re : FixedArray[Double],
  row_im : FixedArray[Double],
  col_re : FixedArray[Double],
  col_im : FixedArray[Double],
  out_re : FixedArray[Double],
  out_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let half = nx / 2 + 1
  // 1. Row-wise real FFTs (2 rows packed simultaneously)
  let mut j = 0
  while j + 1 < ny {
    let s0 = j * nx
    let s1 = (j + 1) * nx
    for i = 0; i < nx; i = i + 1 {
      row_re.unsafe_set(i, src.unsafe_get(s0 + i))
      row_im.unsafe_set(i, src.unsafe_get(s1 + i))
    }
    plan_x.transform_in_place(row_re, row_im, false)
    let d0 = j * half
    let d1 = (j + 1) * half
    out_re.unsafe_set(d0, row_re.unsafe_get(0))
    out_im.unsafe_set(d0, 0.0)
    out_re.unsafe_set(d1, row_im.unsafe_get(0))
    out_im.unsafe_set(d1, 0.0)
    for k = 1; k < half; k = k + 1 {
      let mk = nx - k
      let zrk = row_re.unsafe_get(k)
      let zik = row_im.unsafe_get(k)
      let zrm = row_re.unsafe_get(mk)
      let zim = row_im.unsafe_get(mk)
      out_re.unsafe_set(d0 + k, 0.5 * (zrk + zrm))
      out_im.unsafe_set(d0 + k, 0.5 * (zik - zim))
      out_re.unsafe_set(d1 + k, 0.5 * (zik + zim))
      out_im.unsafe_set(d1 + k, 0.5 * (zrm - zrk))
    }
    j += 2
  }
  if j < ny {
    let s0 = j * nx
    for i = 0; i < nx; i = i + 1 {
      row_re.unsafe_set(i, src.unsafe_get(s0 + i))
      row_im.unsafe_set(i, 0.0)
    }
    plan_x.transform_in_place(row_re, row_im, false)
    let d0 = j * half
    for k = 0; k < half; k = k + 1 {
      out_re.unsafe_set(d0 + k, row_re.unsafe_get(k))
      out_im.unsafe_set(d0 + k, row_im.unsafe_get(k))
    }
  }
  // 2. Column-wise complex FFTs on half columns 0..half-1
  for i = 0; i < half; i = i + 1 {
    for r = 0; r < ny; r = r + 1 {
      let p = r * half + i
      col_re.unsafe_set(r, out_re.unsafe_get(p))
      col_im.unsafe_set(r, out_im.unsafe_get(p))
    }
    plan_y.transform_in_place(col_re, col_im, false)
    for r = 0; r < ny; r = r + 1 {
      let p = r * half + i
      out_re.unsafe_set(p, col_re.unsafe_get(r))
      out_im.unsafe_set(p, col_im.unsafe_get(r))
    }
  }
}

///|
/// Zero-allocation inverse 2D half-complex-to-real FFT (`ny x (nx/2 + 1)` -> `ny x nx` real),
/// preserving `(in_re, in_im)` and packing 2 conjugate-symmetric rows per inverse FFT.
fn irfft2_flat_into(
  in_re : FixedArray[Double],
  in_im : FixedArray[Double],
  ny : Int,
  nx : Int,
  plan_x : Plan1D,
  plan_y : Plan1D,
  row_re : FixedArray[Double],
  row_im : FixedArray[Double],
  col_re : FixedArray[Double],
  col_im : FixedArray[Double],
  work_re : FixedArray[Double],
  work_im : FixedArray[Double],
  dst : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let half = nx / 2 + 1
  // 1. Column-wise inverse complex FFTs into (work_re, work_im)
  for i = 0; i < half; i = i + 1 {
    for r = 0; r < ny; r = r + 1 {
      let p = r * half + i
      col_re.unsafe_set(r, in_re.unsafe_get(p))
      col_im.unsafe_set(r, in_im.unsafe_get(p))
    }
    plan_y.transform_in_place(col_re, col_im, true)
    for r = 0; r < ny; r = r + 1 {
      let p = r * half + i
      work_re.unsafe_set(p, col_re.unsafe_get(r))
      work_im.unsafe_set(p, col_im.unsafe_get(r))
    }
  }
  // 2. Row-wise inverse real FFTs (2 Hermitian rows packed into Z = A + i * B -> IFFT(Z) = a + i*b)
  let mut j = 0
  while j + 1 < ny {
    let r0 = j * half
    let r1 = (j + 1) * half
    row_re.unsafe_set(0, work_re.unsafe_get(r0) - work_im.unsafe_get(r1))
    row_im.unsafe_set(0, work_im.unsafe_get(r0) + work_re.unsafe_get(r1))
    for k = 1; k < half; k = k + 1 {
      let ar = work_re.unsafe_get(r0 + k)
      let ai = work_im.unsafe_get(r0 + k)
      let br = work_re.unsafe_get(r1 + k)
      let bi = work_im.unsafe_get(r1 + k)
      row_re.unsafe_set(k, ar - bi)
      row_im.unsafe_set(k, ai + br)
      let mk = nx - k
      if mk != k {
        row_re.unsafe_set(mk, ar + bi)
        row_im.unsafe_set(mk, br - ai)
      }
    }
    plan_x.transform_in_place(row_re, row_im, true)
    let d0 = j * nx
    let d1 = (j + 1) * nx
    for i = 0; i < nx; i = i + 1 {
      dst.unsafe_set(d0 + i, row_re.unsafe_get(i))
      dst.unsafe_set(d1 + i, row_im.unsafe_get(i))
    }
    j += 2
  }
  if j < ny {
    let r0 = j * half
    row_re.unsafe_set(0, work_re.unsafe_get(r0))
    row_im.unsafe_set(0, work_im.unsafe_get(r0))
    for k = 1; k < half; k = k + 1 {
      let ar = work_re.unsafe_get(r0 + k)
      let ai = work_im.unsafe_get(r0 + k)
      row_re.unsafe_set(k, ar)
      row_im.unsafe_set(k, ai)
      let mk = nx - k
      if mk != k {
        row_re.unsafe_set(mk, ar)
        row_im.unsafe_set(mk, -ai)
      }
    }
    plan_x.transform_in_place(row_re, row_im, true)
    let d0 = j * nx
    for i = 0; i < nx; i = i + 1 {
      dst.unsafe_set(d0 + i, row_re.unsafe_get(i))
    }
  }
}

///|
/// Computes Ginzburg-Landau free energy `int (0.25*(c^2 - 1)^2 + 0.5*kappa*|grad c|^2) dx dy`
/// and total mass `int c dx dy` on a flat contiguous periodic 2D grid.
fn phase_field_energy_mass_flat(
  c : FixedArray[Double],
  ny : Int,
  nx : Int,
  lx : Double,
  ly : Double,
  kappa : Double,
) -> (Double, Double) {
  let dx = lx / nx.to_double()
  let dy = ly / ny.to_double()
  let da = dx * dy
  let inv_2dx = 0.5 / dx
  let inv_2dy = 0.5 / dy
  let mut energy = 0.0
  let mut mass = 0.0
  for j = 0; j < ny; j = j + 1 {
    let jp = if j + 1 < ny { j + 1 } else { 0 }
    let jm = if j > 0 { j - 1 } else { ny - 1 }
    let row = j * nx
    let row_p = jp * nx
    let row_m = jm * nx
    for i = 0; i < nx; i = i + 1 {
      let ip = if i + 1 < nx { i + 1 } else { 0 }
      let im = if i > 0 { i - 1 } else { nx - 1 }
      let cij = c.unsafe_get(row + i)
      mass += cij * da
      let diff = cij * cij - 1.0
      let bulk = 0.25 * diff * diff
      let gx = (c.unsafe_get(row + ip) - c.unsafe_get(row + im)) * inv_2dx
      let gy = (c.unsafe_get(row_p + i) - c.unsafe_get(row_m + i)) * inv_2dy
      energy += (bulk + 0.5 * kappa * (gx * gx + gy * gy)) * da
    }
  }
  (energy, mass)
}

///|
/// Solves the 2D periodic Cahn-Hilliard phase-separation equation:
/// `dc/dt = M * laplacian(c^3 - c - kappa * laplacian(c))`
/// using an unconditionally energy-stable Eyre-stabilized semi-implicit Fourier spectral scheme.
/// Precomputes row & column `@fft.FftPlan`s once and runs with zero allocations & zero trig
/// calls inside the time loop.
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
  let total = ny * nx
  let field_flat = FixedArray::make(total, 0.0)
  for j = 0; j < ny; j = j + 1 {
    let row = c0.unsafe_get(j)
    let off = j * nx
    for i = 0; i < nx; i = i + 1 {
      field_flat.unsafe_set(off + i, row.unsafe_get(i))
    }
  }
  if n_steps > 0 {
    let half = nx / 2 + 1
    let n_spec = ny * half
    let k2 = compute_k2_flat(ny, nx, lx, ly)
    let inv_denom = FixedArray::make(n_spec, 0.0)
    let nl_coef = FixedArray::make(n_spec, 0.0)
    let dtm = dt * mobility
    for p = 0; p < n_spec; p = p + 1 {
      let k2p = k2.unsafe_get(p)
      let inv_d = 1.0 / (1.0 + dtm * (stabilization * k2p + kappa * k2p * k2p))
      inv_denom.unsafe_set(p, inv_d)
      nl_coef.unsafe_set(p, -dtm * k2p * inv_d)
    }
    let plan_x = Plan1D::new(nx)
    let plan_y = Plan1D::new(ny)
    let row_re = FixedArray::make(nx, 0.0)
    let row_im = FixedArray::make(nx, 0.0)
    let col_re = FixedArray::make(ny, 0.0)
    let col_im = FixedArray::make(ny, 0.0)
    let nl_flat = FixedArray::make(total, 0.0)
    let c_re = FixedArray::make(n_spec, 0.0)
    let c_im = FixedArray::make(n_spec, 0.0)
    let nl_re = FixedArray::make(n_spec, 0.0)
    let nl_im = FixedArray::make(n_spec, 0.0)
    let one_plus_s = 1.0 + stabilization
    rfft2_flat_into(
      field_flat, ny, nx, plan_x, plan_y, row_re, row_im, col_re, col_im, c_re, c_im,
    )
    for _step = 0; _step < n_steps; _step = _step + 1 {
      for p = 0; p < total; p = p + 1 {
        let v = field_flat.unsafe_get(p)
        nl_flat.unsafe_set(p, v * v * v - one_plus_s * v)
      }
      rfft2_flat_into(
        nl_flat, ny, nx, plan_x, plan_y, row_re, row_im, col_re, col_im, nl_re, nl_im,
      )
      for p = 0; p < n_spec; p = p + 1 {
        let id = inv_denom.unsafe_get(p)
        let nc = nl_coef.unsafe_get(p)
        c_re.unsafe_set(p, c_re.unsafe_get(p) * id + nl_re.unsafe_get(p) * nc)
        c_im.unsafe_set(p, c_im.unsafe_get(p) * id + nl_im.unsafe_get(p) * nc)
      }
      // Reuse (nl_re, nl_im) as temporary column-IFFT workspace (zero extra memory!)
      irfft2_flat_into(
        c_re, c_im, ny, nx, plan_x, plan_y, row_re, row_im, col_re, col_im,
        nl_re, nl_im, field_flat,
      )
    }
  }
  let (energy, mass) = phase_field_energy_mass_flat(field_flat, ny, nx, lx, ly, kappa)
  let field = Array::makei(ny, fn(j) {
    let off = j * nx
    Array::makei(nx, fn(i) { field_flat.unsafe_get(off + i) })
  })
  { field, final_energy: energy, total_mass: mass, n_steps }
}

///|
/// Solves the 2D periodic Allen-Cahn phase-field equation:
/// `dphi/dt = -L * (phi^3 - phi - epsilon^2 * laplacian(phi))`
/// using an Eyre-stabilized semi-implicit Fourier spectral scheme with precomputed
/// `@fft.FftPlan`s and zero allocations inside the time loop.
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
  let eps2 = epsilon * epsilon
  let total = ny * nx
  let field_flat = FixedArray::make(total, 0.0)
  for j = 0; j < ny; j = j + 1 {
    let row = phi0.unsafe_get(j)
    let off = j * nx
    for i = 0; i < nx; i = i + 1 {
      field_flat.unsafe_set(off + i, row.unsafe_get(i))
    }
  }
  if n_steps > 0 {
    let half = nx / 2 + 1
    let n_spec = ny * half
    let k2 = compute_k2_flat(ny, nx, lx, ly)
    let inv_denom = FixedArray::make(n_spec, 0.0)
    let nl_coef = FixedArray::make(n_spec, 0.0)
    let dtm = dt * mobility
    for p = 0; p < n_spec; p = p + 1 {
      let id = 1.0 / (1.0 + dtm * (stabilization + eps2 * k2.unsafe_get(p)))
      inv_denom.unsafe_set(p, id)
      nl_coef.unsafe_set(p, -dtm * id)
    }
    let plan_x = Plan1D::new(nx)
    let plan_y = Plan1D::new(ny)
    let row_re = FixedArray::make(nx, 0.0)
    let row_im = FixedArray::make(nx, 0.0)
    let col_re = FixedArray::make(ny, 0.0)
    let col_im = FixedArray::make(ny, 0.0)
    let nl_flat = FixedArray::make(total, 0.0)
    let p_re = FixedArray::make(n_spec, 0.0)
    let p_im = FixedArray::make(n_spec, 0.0)
    let nl_re = FixedArray::make(n_spec, 0.0)
    let nl_im = FixedArray::make(n_spec, 0.0)
    let one_plus_s = 1.0 + stabilization
    rfft2_flat_into(
      field_flat, ny, nx, plan_x, plan_y, row_re, row_im, col_re, col_im, p_re, p_im,
    )
    for _step = 0; _step < n_steps; _step = _step + 1 {
      for p = 0; p < total; p = p + 1 {
        let v = field_flat.unsafe_get(p)
        nl_flat.unsafe_set(p, v * v * v - one_plus_s * v)
      }
      rfft2_flat_into(
        nl_flat, ny, nx, plan_x, plan_y, row_re, row_im, col_re, col_im, nl_re, nl_im,
      )
      for p = 0; p < n_spec; p = p + 1 {
        let id = inv_denom.unsafe_get(p)
        let nc = nl_coef.unsafe_get(p)
        p_re.unsafe_set(p, p_re.unsafe_get(p) * id + nl_re.unsafe_get(p) * nc)
        p_im.unsafe_set(p, p_im.unsafe_get(p) * id + nl_im.unsafe_get(p) * nc)
      }
      irfft2_flat_into(
        p_re, p_im, ny, nx, plan_x, plan_y, row_re, row_im, col_re, col_im,
        nl_re, nl_im, field_flat,
      )
    }
  }
  let (energy, mass) = phase_field_energy_mass_flat(field_flat, ny, nx, lx, ly, eps2)
  let field = Array::makei(ny, fn(j) {
    let off = j * nx
    Array::makei(nx, fn(i) { field_flat.unsafe_get(off + i) })
  })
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
  let mut u = FixedArray::makei(n, fn(i) { u0.unsafe_get(i) })
  let mut u_iter = FixedArray::make(n, 0.0)
  let mut u_next = FixedArray::make(n, 0.0)
  let d_cell = FixedArray::make(n, 0.0)
  let cp = FixedArray::make(n, 0.0)
  let dp = FixedArray::make(n, 0.0)

  for _step = 0; _step < n_steps; _step = _step + 1 {
    for i = 0; i < n; i = i + 1 {
      u_iter.unsafe_set(i, u.unsafe_get(i))
    }
    for _p = 0; _p < picard_iters; _p = _p + 1 {
      for i = 0; i < n; i = i + 1 {
        d_cell.unsafe_set(i, diffusivity(u_iter.unsafe_get(i)))
      }
      // Fused assembly + zero-allocation forward Thomas sweep
      let (diag0, upper0, rhs0) = match left_dirichlet {
        Some(v_l) => (1.0, 0.0, v_l)
        None => {
          let dr0 = 0.5 * (d_cell.unsafe_get(0) + d_cell.unsafe_get(1))
          (1.0 + r * dr0, -r * dr0, u.unsafe_get(0))
        }
      }
      if diag0.abs() <= 1.0e-30 {
        raise @numeric.SingularMatrix("solve_nonlinear_diffusion_1d: singular tridiagonal system")
      }
      let inv_d0 = 1.0 / diag0
      cp.unsafe_set(0, upper0 * inv_d0)
      dp.unsafe_set(0, rhs0 * inv_d0)
      for i = 1; i < n - 1; i = i + 1 {
        let di = d_cell.unsafe_get(i)
        let d_left = 0.5 * (d_cell.unsafe_get(i - 1) + di)
        let d_right = 0.5 * (di + d_cell.unsafe_get(i + 1))
        let a_i = -r * d_left
        let b_i = 1.0 + r * (d_left + d_right)
        let c_i = -r * d_right
        let denom = b_i - a_i * cp.unsafe_get(i - 1)
        if denom.abs() <= 1.0e-30 {
          raise @numeric.SingularMatrix("solve_nonlinear_diffusion_1d: singular tridiagonal system")
        }
        let inv_d = 1.0 / denom
        cp.unsafe_set(i, c_i * inv_d)
        dp.unsafe_set(i, (u.unsafe_get(i) - a_i * dp.unsafe_get(i - 1)) * inv_d)
      }
      let (a_last, b_last, rhs_last) = match right_dirichlet {
        Some(v_r) => (0.0, 1.0, v_r)
        None => {
          let dl = 0.5 * (d_cell.unsafe_get(n - 2) + d_cell.unsafe_get(n - 1))
          (-r * dl, 1.0 + r * dl, u.unsafe_get(n - 1))
        }
      }
      let denom_last = b_last - a_last * cp.unsafe_get(n - 2)
      if denom_last.abs() <= 1.0e-30 {
        raise @numeric.SingularMatrix("solve_nonlinear_diffusion_1d: singular tridiagonal system")
      }
      let x_last = (rhs_last - a_last * dp.unsafe_get(n - 2)) / denom_last
      u_next.unsafe_set(n - 1, x_last)
      let mut max_diff = (x_last - u_iter.unsafe_get(n - 1)).abs()
      let mut next_x = x_last
      for i = n - 2; i >= 0; i = i - 1 {
        next_x = dp.unsafe_get(i) - cp.unsafe_get(i) * next_x
        u_next.unsafe_set(i, next_x)
        let df = (next_x - u_iter.unsafe_get(i)).abs()
        if df > max_diff {
          max_diff = df
        }
      }
      let tmp = u_iter
      u_iter = u_next
      u_next = tmp
      if max_diff < 1.0e-11 {
        break
      }
    }
    let tmp_u = u
    u = u_iter
    u_iter = tmp_u
  }
  Array::makei(n, fn(i) { u.unsafe_get(i) })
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
/// Uses unboxed symmetric 6x6 CST assembly and SPD sparse Cholesky / IC(0)-PCG solve.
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
  let (d11, d12, d33) = if plane_stress {
    let c = youngs_modulus / (1.0 - poisson_ratio * poisson_ratio)
    (c, c * poisson_ratio, c * 0.5 * (1.0 - poisson_ratio))
  } else {
    let c = youngs_modulus / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    (c * (1.0 - poisson_ratio), c * poisson_ratio, c * 0.5 * (1.0 - 2.0 * poisson_ratio))
  }

  let fixed = FixedArray::make(n_dof, false)
  let fixed_val = FixedArray::make(n_dof, 0.0)
  for bc in dirichlet_bcs {
    let (node, ux_opt, uy_opt) = bc
    if node < 0 || node >= n_nodes {
      raise @numeric.OutOfRange("solve_elasticity_2d_fem: BC node index out of range")
    }
    match ux_opt {
      Some(v) => {
        fixed.unsafe_set(2 * node, true)
        fixed_val.unsafe_set(2 * node, v)
      }
      None => ()
    }
    match uy_opt {
      Some(v) => {
        fixed.unsafe_set(2 * node + 1, true)
        fixed_val.unsafe_set(2 * node + 1, v)
      }
      None => ()
    }
  }

  let rhs = Array::make(n_dof, 0.0)
  for load in nodal_loads {
    let (node, fx, fy) = load
    if node >= 0 && node < n_nodes {
      rhs.unsafe_set(2 * node, rhs.unsafe_get(2 * node) + fx)
      rhs.unsafe_set(2 * node + 1, rhs.unsafe_get(2 * node + 1) + fy)
    }
  }
  let (bx, by) = body_force

  let coo = @sparse.CooMatrix::new(n_dof, n_dof)
  let verts = mesh.vertices
  let tris = mesh.triangles
  let n_tris = tris.length()
  let mut xmin = verts.unsafe_get(0).x
  let mut xmax = xmin
  let mut ymin = verts.unsafe_get(0).y
  let mut ymax = ymin
  for i = 1; i < n_nodes; i = i + 1 {
    let v = verts.unsafe_get(i)
    if v.x < xmin { xmin = v.x }
    if v.x > xmax { xmax = v.x }
    if v.y < ymin { ymin = v.y }
    if v.y > ymax { ymax = v.y }
  }
  let bbox_area = (xmax - xmin) * (ymax - ymin)
  let min_area = if bbox_area > 0.0 { 1.0e-14 * bbox_area } else { 1.0e-300 }

  // Flat element B-coefficients for stress post-processing (zero boxed 7-tuples)
  let b0_arr = FixedArray::make(n_tris, 0.0)
  let b1_arr = FixedArray::make(n_tris, 0.0)
  let b2_arr = FixedArray::make(n_tris, 0.0)
  let c0_arr = FixedArray::make(n_tris, 0.0)
  let c1_arr = FixedArray::make(n_tris, 0.0)
  let c2_arr = FixedArray::make(n_tris, 0.0)
  let area_arr = FixedArray::make(n_tris, 0.0)

  // Hoisted reusable 6-element workspaces (zero per-triangle allocations)
  let b_row0 = FixedArray::make(6, 0.0)
  let b_row1 = FixedArray::make(6, 0.0)
  let b_row2 = FixedArray::make(6, 0.0)
  let dofs = FixedArray::make(6, 0)

  for t_idx = 0; t_idx < n_tris; t_idx = t_idx + 1 {
    let (n0, n1, n2) = tris.unsafe_get(t_idx)
    let p0 = verts.unsafe_get(n0)
    let p1 = verts.unsafe_get(n1)
    let p2 = verts.unsafe_get(n2)
    let two_a = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
    let area = 0.5 * two_a.abs()
    if area <= min_area {
      continue
    }
    let inv_2a = 1.0 / two_a
    let b0 = (p1.y - p2.y) * inv_2a
    let b1 = (p2.y - p0.y) * inv_2a
    let b2 = (p0.y - p1.y) * inv_2a
    let c0 = (p2.x - p1.x) * inv_2a
    let c1 = (p0.x - p2.x) * inv_2a
    let c2 = (p1.x - p0.x) * inv_2a
    b0_arr.unsafe_set(t_idx, b0)
    b1_arr.unsafe_set(t_idx, b1)
    b2_arr.unsafe_set(t_idx, b2)
    c0_arr.unsafe_set(t_idx, c0)
    c1_arr.unsafe_set(t_idx, c1)
    c2_arr.unsafe_set(t_idx, c2)
    area_arr.unsafe_set(t_idx, area)

    b_row0.unsafe_set(0, b0)
    b_row0.unsafe_set(1, 0.0)
    b_row0.unsafe_set(2, b1)
    b_row0.unsafe_set(3, 0.0)
    b_row0.unsafe_set(4, b2)
    b_row0.unsafe_set(5, 0.0)
    b_row1.unsafe_set(0, 0.0)
    b_row1.unsafe_set(1, c0)
    b_row1.unsafe_set(2, 0.0)
    b_row1.unsafe_set(3, c1)
    b_row1.unsafe_set(4, 0.0)
    b_row1.unsafe_set(5, c2)
    b_row2.unsafe_set(0, c0)
    b_row2.unsafe_set(1, b0)
    b_row2.unsafe_set(2, c1)
    b_row2.unsafe_set(3, b1)
    b_row2.unsafe_set(4, c2)
    b_row2.unsafe_set(5, b2)
    dofs.unsafe_set(0, 2 * n0)
    dofs.unsafe_set(1, 2 * n0 + 1)
    dofs.unsafe_set(2, 2 * n1)
    dofs.unsafe_set(3, 2 * n1 + 1)
    dofs.unsafe_set(4, 2 * n2)
    dofs.unsafe_set(5, 2 * n2 + 1)

    if bx != 0.0 || by != 0.0 {
      let bf_x = bx * area / 3.0
      let bf_y = by * area / 3.0
      rhs.unsafe_set(2 * n0, rhs.unsafe_get(2 * n0) + bf_x)
      rhs.unsafe_set(2 * n0 + 1, rhs.unsafe_get(2 * n0 + 1) + bf_y)
      rhs.unsafe_set(2 * n1, rhs.unsafe_get(2 * n1) + bf_x)
      rhs.unsafe_set(2 * n1 + 1, rhs.unsafe_get(2 * n1 + 1) + bf_y)
      rhs.unsafe_set(2 * n2, rhs.unsafe_get(2 * n2) + bf_x)
      rhs.unsafe_set(2 * n2 + 1, rhs.unsafe_get(2 * n2 + 1) + bf_y)
    }

    // Symmetric 6x6 element stiffness K_e = area * B^T * D * B (upper triangle b >= a)
    for a = 0; a < 6; a = a + 1 {
      let da = dofs.unsafe_get(a)
      let fa = fixed.unsafe_get(da)
      let ba0 = b_row0.unsafe_get(a)
      let ba1 = b_row1.unsafe_get(a)
      let ba2 = b_row2.unsafe_get(a)
      let db0 = area * (d11 * ba0 + d12 * ba1)
      let db1 = area * (d12 * ba0 + d11 * ba1)
      let db2 = area * d33 * ba2
      for b = a; b < 6; b = b + 1 {
        let db = dofs.unsafe_get(b)
        let fb = fixed.unsafe_get(db)
        if fa && fb {
          continue
        }
        let ke_ab = b_row0.unsafe_get(b) * db0 + b_row1.unsafe_get(b) * db1 + b_row2.unsafe_get(b) * db2
        if !fa {
          if fb {
            rhs.unsafe_set(da, rhs.unsafe_get(da) - ke_ab * fixed_val.unsafe_get(db))
          } else {
            coo.push(da, db, ke_ab)
          }
        }
        if b != a && !fb {
          if fa {
            rhs.unsafe_set(db, rhs.unsafe_get(db) - ke_ab * fixed_val.unsafe_get(da))
          } else {
            coo.push(db, da, ke_ab)
          }
        }
      }
    }
  }
  for dof = 0; dof < n_dof; dof = dof + 1 {
    if fixed.unsafe_get(dof) {
      coo.push(dof, dof, 1.0)
      rhs.unsafe_set(dof, fixed_val.unsafe_get(dof))
    }
  }
  let k_csr = coo.to_csr()
  // Stiffness matrix K with symmetric Dirichlet elimination is SPD -> use sparse Cholesky / IC(0)-PCG!
  let u_all = if n_dof <= 2000 {
    @sparse.sparse_cholesky_solve(k_csr, rhs, reorder=true)
  } else {
    let cg_res = @sparse.cg_ic0(k_csr, rhs, tol=1.0e-12, max_iter=5000)
    if cg_res.converged {
      cg_res.x
    } else {
      @sparse.sparse_cholesky_solve(k_csr, rhs, reorder=true)
    }
  }
  let ux = Array::makei(n_nodes, fn(i) { u_all.unsafe_get(2 * i) })
  let uy = Array::makei(n_nodes, fn(i) { u_all.unsafe_get(2 * i + 1) })

  let sigma_xx = Array::make(n_tris, 0.0)
  let sigma_yy = Array::make(n_tris, 0.0)
  let tau_xy = Array::make(n_tris, 0.0)
  let von_mises = Array::make(n_tris, 0.0)
  for t_idx = 0; t_idx < n_tris; t_idx = t_idx + 1 {
    let area = area_arr.unsafe_get(t_idx)
    if area <= min_area {
      continue
    }
    let (n0, n1, n2) = tris.unsafe_get(t_idx)
    let b0 = b0_arr.unsafe_get(t_idx)
    let b1 = b1_arr.unsafe_get(t_idx)
    let b2 = b2_arr.unsafe_get(t_idx)
    let c0 = c0_arr.unsafe_get(t_idx)
    let c1 = c1_arr.unsafe_get(t_idx)
    let c2 = c2_arr.unsafe_get(t_idx)
    let exx = b0 * ux.unsafe_get(n0) + b1 * ux.unsafe_get(n1) + b2 * ux.unsafe_get(n2)
    let eyy = c0 * uy.unsafe_get(n0) + c1 * uy.unsafe_get(n1) + c2 * uy.unsafe_get(n2)
    let gxy = c0 * ux.unsafe_get(n0) + b0 * uy.unsafe_get(n0) +
      c1 * ux.unsafe_get(n1) + b1 * uy.unsafe_get(n1) +
      c2 * ux.unsafe_get(n2) + b2 * uy.unsafe_get(n2)
    let sxx = d11 * exx + d12 * eyy
    let syy = d12 * exx + d11 * eyy
    let txy = d33 * gxy
    sigma_xx.unsafe_set(t_idx, sxx)
    sigma_yy.unsafe_set(t_idx, syy)
    tau_xy.unsafe_set(t_idx, txy)
    let vm2 = if plane_stress {
      sxx * sxx - sxx * syy + syy * syy + 3.0 * txy * txy
    } else {
      let szz = poisson_ratio * (sxx + syy)
      let d1 = sxx - syy
      let d2 = syy - szz
      let d3 = szz - sxx
      0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * txy * txy
    }
    von_mises.unsafe_set(t_idx, (if vm2 > 0.0 { vm2 } else { 0.0 }).sqrt())
  }
  { ux, uy, sigma_xx, sigma_yy, tau_xy, von_mises }
}
