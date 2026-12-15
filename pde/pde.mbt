///|
/// Partial Differential Equation (PDE) solvers:
/// - FDM: 1D Poisson, 1D Heat/Diffusion (pre-factored Crank-Nicolson),
///   2D Poisson (exact O(N log N) 2D Type-I DST fast Poisson solver via `@fft.FftPlan`)
/// - FVM: 1D conservative variable-diffusivity steady diffusion `-d/dx(D(x) du/dx) = s(x)`
/// - FEM: 2D linear P1 triangular Galerkin FEM for Poisson `-div(grad u) = f` on `TriMesh2D`.

///|
/// Reusable 1D FFT plan supporting ANY length `n >= 1`:
/// - Direct `@fft.FftPlan` for powers of 2
/// - Precomputed Bluestein chirp-z backed by `@fft.FftPlan` for arbitrary non-power-of-2 sizes
/// Both paths perform zero heap allocations and zero trig calls during repeated transforms.
priv struct Plan1D {
  n : Int
  is_pow2 : Bool
  plan : @fft.FftPlan
  m : Int
  w_re : FixedArray[Double]
  w_im : FixedArray[Double]
  bh_re : FixedArray[Double]
  bh_im : FixedArray[Double]
  a_re : FixedArray[Double]
  a_im : FixedArray[Double]
}

///|
fn is_power_of_two(n : Int) -> Bool {
  n > 0 && (n & (n - 1)) == 0
}

///|
fn Plan1D::new(n : Int) -> Plan1D raise @numeric.NumericError {
  if is_power_of_two(n) {
    let plan = @fft.FftPlan::new(n)
    let empty : FixedArray[Double] = []
    return {
      n,
      is_pow2: true,
      plan,
      m: n,
      w_re: empty,
      w_im: empty,
      bh_re: empty,
      bh_im: empty,
      a_re: empty,
      a_im: empty,
    }
  }
  let m = @fft.next_pow2(2 * n - 1)
  let plan = @fft.FftPlan::new(m)
  let w_re = FixedArray::make(n, 0.0)
  let w_im = FixedArray::make(n, 0.0)
  let bh_re = FixedArray::make(m, 0.0)
  let bh_im = FixedArray::make(m, 0.0)
  let two_n = (2 * n).to_int64()
  let pi_over_n = @numeric.PI / n.to_double()
  w_re.unsafe_set(0, 1.0)
  w_im.unsafe_set(0, 0.0)
  bh_re.unsafe_set(0, 1.0)
  bh_im.unsafe_set(0, 0.0)
  for j = 1; j < n; j = j + 1 {
    let j64 = j.to_int64()
    let sq_mod = ((j64 * j64) % two_n).to_double()
    let ang = pi_over_n * sq_mod
    let c = @math.cos(ang)
    let s = @math.sin(ang)
    // w[j] = exp(-i * pi * j^2 / n), b[j] = conj(w[j]) = exp(+i * pi * j^2 / n)
    w_re.unsafe_set(j, c)
    w_im.unsafe_set(j, -s)
    bh_re.unsafe_set(j, c)
    bh_im.unsafe_set(j, s)
    bh_re.unsafe_set(m - j, c)
    bh_im.unsafe_set(m - j, s)
  }
  plan.transform_split_in_place(bh_re, bh_im, inverse=false)
  {
    n,
    is_pow2: false,
    plan,
    m,
    w_re,
    w_im,
    bh_re,
    bh_im,
    a_re: FixedArray::make(m, 0.0),
    a_im: FixedArray::make(m, 0.0),
  }
}

///|
/// Execute zero-allocation 1D complex FFT/IFFT in-place on split `FixedArray[Double]` `(re, im)`.
fn Plan1D::transform_in_place(
  self : Plan1D,
  re : FixedArray[Double],
  im : FixedArray[Double],
  inverse : Bool,
) -> Unit raise @numeric.NumericError {
  if self.is_pow2 {
    self.plan.transform_split_in_place(re, im, inverse~)
    return
  }
  let n = self.n
  let m = self.m
  let w_re = self.w_re
  let w_im = self.w_im
  let a_re = self.a_re
  let a_im = self.a_im
  let bh_re = self.bh_re
  let bh_im = self.bh_im
  if inverse {
    for j = 0; j < n; j = j + 1 {
      let xr = re.unsafe_get(j)
      let xi = -im.unsafe_get(j)
      let wr = w_re.unsafe_get(j)
      let wi = w_im.unsafe_get(j)
      a_re.unsafe_set(j, xr * wr - xi * wi)
      a_im.unsafe_set(j, xr * wi + xi * wr)
    }
  } else {
    for j = 0; j < n; j = j + 1 {
      let xr = re.unsafe_get(j)
      let xi = im.unsafe_get(j)
      let wr = w_re.unsafe_get(j)
      let wi = w_im.unsafe_get(j)
      a_re.unsafe_set(j, xr * wr - xi * wi)
      a_im.unsafe_set(j, xr * wi + xi * wr)
    }
  }
  for j = n; j < m; j = j + 1 {
    a_re.unsafe_set(j, 0.0)
    a_im.unsafe_set(j, 0.0)
  }
  self.plan.transform_split_in_place(a_re, a_im, inverse=false)
  for j = 0; j < m; j = j + 1 {
    let ar = a_re.unsafe_get(j)
    let ai = a_im.unsafe_get(j)
    let br = bh_re.unsafe_get(j)
    let bi = bh_im.unsafe_get(j)
    a_re.unsafe_set(j, ar * br - ai * bi)
    a_im.unsafe_set(j, ar * bi + ai * br)
  }
  self.plan.transform_split_in_place(a_re, a_im, inverse=true)
  if inverse {
    let inv_n = 1.0 / n.to_double()
    for k = 0; k < n; k = k + 1 {
      let cr = a_re.unsafe_get(k)
      let ci = a_im.unsafe_get(k)
      let wr = w_re.unsafe_get(k)
      let wi = w_im.unsafe_get(k)
      re.unsafe_set(k, (cr * wr - ci * wi) * inv_n)
      im.unsafe_set(k, -(cr * wi + ci * wr) * inv_n)
    }
  } else {
    for k = 0; k < n; k = k + 1 {
      let cr = a_re.unsafe_get(k)
      let ci = a_im.unsafe_get(k)
      let wr = w_re.unsafe_get(k)
      let wi = w_im.unsafe_get(k)
      re.unsafe_set(k, cr * wr - ci * wi)
      im.unsafe_set(k, cr * wi + ci * wr)
    }
  }
}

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
/// Pre-factors the constant tridiagonal system ONCE on `FixedArray` for zero-alloc time stepping.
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
  let diag_c = 1.0 + 2.0 * r
  let rhs_c = 1.0 - 2.0 * r
  let m = n - 2 // interior nodes 1..n-2
  // Pre-factor constant symmetric tridiagonal matrix ONCE
  let inv_d = FixedArray::make(m, 0.0)
  let cp = FixedArray::make(m, 0.0)
  let y_buf = FixedArray::make(m, 0.0)
  let d0 = diag_c
  inv_d.unsafe_set(0, 1.0 / d0)
  if m > 1 {
    cp.unsafe_set(0, -r * inv_d.unsafe_get(0))
  }
  for k = 1; k < m; k = k + 1 {
    let dk = diag_c + r * cp.unsafe_get(k - 1)
    let id = 1.0 / dk
    inv_d.unsafe_set(k, id)
    if k + 1 < m {
      cp.unsafe_set(k, -r * id)
    }
  }
  let u = u0.copy()
  u.unsafe_set(0, u_left)
  u.unsafe_set(n - 1, u_right)
  let r_left = r * u_left
  let r_right = r * u_right

  for _step = 0; _step < n_steps; _step = _step + 1 {
    // Fused RHS formation + forward Thomas sweep (zero allocations, zero divisions)
    let mut rhs0 = r * u.unsafe_get(0) + rhs_c * u.unsafe_get(1) + r * u.unsafe_get(2) + r_left
    if m == 1 {
      rhs0 += r_right
    }
    y_buf.unsafe_set(0, rhs0 * inv_d.unsafe_get(0))
    for k = 1; k < m; k = k + 1 {
      let i = k + 1
      let mut rk = r * u.unsafe_get(i - 1) + rhs_c * u.unsafe_get(i) + r * u.unsafe_get(i + 1)
      if k == m - 1 {
        rk += r_right
      }
      y_buf.unsafe_set(k, (rk + r * y_buf.unsafe_get(k - 1)) * inv_d.unsafe_get(k))
    }
    // Backward Thomas sweep directly into u[1..n-2]
    let mut next_u = y_buf.unsafe_get(m - 1)
    u.unsafe_set(m, next_u)
    for k = m - 2; k >= 0; k = k - 1 {
      next_u = y_buf.unsafe_get(k) - cp.unsafe_get(k) * next_u
      u.unsafe_set(k + 1, next_u)
    }
    u.unsafe_set(0, u_left)
    u.unsafe_set(n - 1, u_right)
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
    if i == 0 {
      let t_l = 2.0 * diffusivity[0] / dx[0]
      diag[0] += t_l
      rhs[0] += t_l * u_left
    } else {
      let t_l = 2.0 / (dx[i - 1] / diffusivity[i - 1] + dx[i] / diffusivity[i])
      lower[i - 1] = -t_l
      diag[i] += t_l
    }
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
/// Apply 2D unnormalized Type-I DST in-place on a `my x mx` flat `FixedArray[Double]`,
/// packing 2 rows / 2 columns simultaneously into each complex `Plan1D` FFT for 2x throughput.
fn dst1_2d_in_place(
  data : FixedArray[Double],
  my : Int,
  mx : Int,
  plan_x : Plan1D,
  plan_y : Plan1D,
  buf_x_re : FixedArray[Double],
  buf_x_im : FixedArray[Double],
  buf_y_re : FixedArray[Double],
  buf_y_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let lx = 2 * (mx + 1)
  let ly = 2 * (my + 1)
  // 1. Row-wise DST-I (2 rows packed per FFT: z_a + i * z_b -> DST(a) = -0.5*im, DST(b) = +0.5*re)
  let mut r = 0
  while r + 1 < my {
    let off0 = r * mx
    let off1 = (r + 1) * mx
    buf_x_re.unsafe_set(0, 0.0)
    buf_x_im.unsafe_set(0, 0.0)
    buf_x_re.unsafe_set(mx + 1, 0.0)
    buf_x_im.unsafe_set(mx + 1, 0.0)
    for j = 0; j < mx; j = j + 1 {
      let v0 = data.unsafe_get(off0 + j)
      let v1 = data.unsafe_get(off1 + j)
      let p = j + 1
      let q = lx - p
      buf_x_re.unsafe_set(p, v0)
      buf_x_re.unsafe_set(q, -v0)
      buf_x_im.unsafe_set(p, v1)
      buf_x_im.unsafe_set(q, -v1)
    }
    plan_x.transform_in_place(buf_x_re, buf_x_im, false)
    for j = 0; j < mx; j = j + 1 {
      let k = j + 1
      data.unsafe_set(off0 + j, -0.5 * buf_x_im.unsafe_get(k))
      data.unsafe_set(off1 + j, 0.5 * buf_x_re.unsafe_get(k))
    }
    r += 2
  }
  if r < my {
    let off0 = r * mx
    buf_x_re.unsafe_set(0, 0.0)
    buf_x_im.unsafe_set(0, 0.0)
    buf_x_re.unsafe_set(mx + 1, 0.0)
    buf_x_im.unsafe_set(mx + 1, 0.0)
    for j = 0; j < mx; j = j + 1 {
      let v0 = data.unsafe_get(off0 + j)
      let p = j + 1
      let q = lx - p
      buf_x_re.unsafe_set(p, v0)
      buf_x_re.unsafe_set(q, -v0)
      buf_x_im.unsafe_set(p, 0.0)
      buf_x_im.unsafe_set(q, 0.0)
    }
    plan_x.transform_in_place(buf_x_re, buf_x_im, false)
    for j = 0; j < mx; j = j + 1 {
      data.unsafe_set(off0 + j, -0.5 * buf_x_im.unsafe_get(j + 1))
    }
  }
  // 2. Column-wise DST-I (2 columns packed per FFT)
  let mut c = 0
  while c + 1 < mx {
    buf_y_re.unsafe_set(0, 0.0)
    buf_y_im.unsafe_set(0, 0.0)
    buf_y_re.unsafe_set(my + 1, 0.0)
    buf_y_im.unsafe_set(my + 1, 0.0)
    for j = 0; j < my; j = j + 1 {
      let base = j * mx
      let v0 = data.unsafe_get(base + c)
      let v1 = data.unsafe_get(base + c + 1)
      let p = j + 1
      let q = ly - p
      buf_y_re.unsafe_set(p, v0)
      buf_y_re.unsafe_set(q, -v0)
      buf_y_im.unsafe_set(p, v1)
      buf_y_im.unsafe_set(q, -v1)
    }
    plan_y.transform_in_place(buf_y_re, buf_y_im, false)
    for j = 0; j < my; j = j + 1 {
      let base = j * mx
      let k = j + 1
      data.unsafe_set(base + c, -0.5 * buf_y_im.unsafe_get(k))
      data.unsafe_set(base + c + 1, 0.5 * buf_y_re.unsafe_get(k))
    }
    c += 2
  }
  if c < mx {
    buf_y_re.unsafe_set(0, 0.0)
    buf_y_im.unsafe_set(0, 0.0)
    buf_y_re.unsafe_set(my + 1, 0.0)
    buf_y_im.unsafe_set(my + 1, 0.0)
    for j = 0; j < my; j = j + 1 {
      let v0 = data.unsafe_get(j * mx + c)
      let p = j + 1
      let q = ly - p
      buf_y_re.unsafe_set(p, v0)
      buf_y_re.unsafe_set(q, -v0)
      buf_y_im.unsafe_set(p, 0.0)
      buf_y_im.unsafe_set(q, 0.0)
    }
    plan_y.transform_in_place(buf_y_re, buf_y_im, false)
    for j = 0; j < my; j = j + 1 {
      data.unsafe_set(j * mx + c, -0.5 * buf_y_im.unsafe_get(j + 1))
    }
  }
}

///|
/// 2D Finite Difference Poisson solver `-nabla^2 u = f` on a uniform `Grid2D`
/// with Dirichlet boundary values `bc_fn(x, y)`.
/// Uses an exact O(N log N) 2D Type-I Discrete Sine Transform (DST-I) fast Poisson solver
/// via `@fft.FftPlan`, folding non-zero Dirichlet boundaries into the interior RHS so the
/// solution matches the exact 5-point finite-difference stencil to machine precision.
pub fn solve_poisson_2d_fdm(
  grid : @mesh.Grid2D,
  rhs_fn : (Double, Double) -> Double,
  bc_fn : (Double, Double) -> Double,
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  ignore(tol)
  let nx = grid.nx()
  let ny = grid.ny()
  let n_total = nx * ny
  let u = Array::make(n_total, 0.0)
  // Fill all boundary nodes once
  for ix = 0; ix < nx; ix = ix + 1 {
    let x = grid.x.unsafe_get(ix)
    u.unsafe_set(ix, bc_fn(x, grid.y.unsafe_get(0)))
    u.unsafe_set((ny - 1) * nx + ix, bc_fn(x, grid.y.unsafe_get(ny - 1)))
  }
  for iy = 1; iy < ny - 1; iy = iy + 1 {
    let y = grid.y.unsafe_get(iy)
    u.unsafe_set(iy * nx, bc_fn(grid.x.unsafe_get(0), y))
    u.unsafe_set(iy * nx + (nx - 1), bc_fn(grid.x.unsafe_get(nx - 1), y))
  }
  let mx = nx - 2
  let my = ny - 2
  if mx <= 0 || my <= 0 {
    return u
  }
  let hx = grid.x.unsafe_get(1) - grid.x.unsafe_get(0)
  let hy = grid.y.unsafe_get(1) - grid.y.unsafe_get(0)
  let inv_hx2 = 1.0 / (hx * hx)
  let inv_hy2 = 1.0 / (hy * hy)
  // Assemble interior RHS with boundary terms folded in
  let data = FixedArray::make(my * mx, 0.0)
  for iy = 1; iy < ny - 1; iy = iy + 1 {
    let y = grid.y.unsafe_get(iy)
    let ry = iy - 1
    let row_off = ry * mx
    let u_row = iy * nx
    for ix = 1; ix < nx - 1; ix = ix + 1 {
      let mut rv = rhs_fn(grid.x.unsafe_get(ix), y)
      if ix == 1 {
        rv += inv_hx2 * u.unsafe_get(u_row)
      }
      if ix == nx - 2 {
        rv += inv_hx2 * u.unsafe_get(u_row + nx - 1)
      }
      if iy == 1 {
        rv += inv_hy2 * u.unsafe_get(ix)
      }
      if iy == ny - 2 {
        rv += inv_hy2 * u.unsafe_get((ny - 1) * nx + ix)
      }
      data.unsafe_set(row_off + (ix - 1), rv)
    }
  }
  // Exact O(N log N) 2D DST-I Poisson solve
  let lx = 2 * (mx + 1)
  let ly = 2 * (my + 1)
  let plan_x = Plan1D::new(lx)
  let plan_y = Plan1D::new(ly)
  let buf_x_re = FixedArray::make(lx, 0.0)
  let buf_x_im = FixedArray::make(lx, 0.0)
  let buf_y_re = FixedArray::make(ly, 0.0)
  let buf_y_im = FixedArray::make(ly, 0.0)
  dst1_2d_in_place(data, my, mx, plan_x, plan_y, buf_x_re, buf_x_im, buf_y_re, buf_y_im)
  // Precompute 1D exact 5-point stencil eigenvalues: 4/h^2 * sin^2(pi*k / (2*(M+1)))
  let lam_x = FixedArray::make(mx, 0.0)
  let lam_y = FixedArray::make(my, 0.0)
  let fac_x = 0.5 * @numeric.PI / (mx + 1).to_double()
  let fac_y = 0.5 * @numeric.PI / (my + 1).to_double()
  for k = 0; k < mx; k = k + 1 {
    let s = @math.sin(fac_x * (k + 1).to_double())
    lam_x.unsafe_set(k, 4.0 * inv_hx2 * s * s)
  }
  for k = 0; k < my; k = k + 1 {
    let s = @math.sin(fac_y * (k + 1).to_double())
    lam_y.unsafe_set(k, 4.0 * inv_hy2 * s * s)
  }
  let norm = 4.0 / ((mx + 1).to_double() * (my + 1).to_double())
  for ky = 0; ky < my; ky = ky + 1 {
    let ly_k = lam_y.unsafe_get(ky)
    let off = ky * mx
    for kx = 0; kx < mx; kx = kx + 1 {
      data.unsafe_set(off + kx, data.unsafe_get(off + kx) * norm / (lam_x.unsafe_get(kx) + ly_k))
    }
  }
  dst1_2d_in_place(data, my, mx, plan_x, plan_y, buf_x_re, buf_x_im, buf_y_re, buf_y_im)
  for iy = 1; iy < ny - 1; iy = iy + 1 {
    let dst_row = iy * nx + 1
    let src_row = (iy - 1) * mx
    for rx = 0; rx < mx; rx = rx + 1 {
      u.unsafe_set(dst_row + rx, data.unsafe_get(src_row + rx))
    }
  }
  u
}

///|
/// 2D Linear P1 Triangular Finite Element Method (FEM) for Poisson equation `-nabla^2 u = f`
/// on an unstructured `@mesh.TriMesh2D` with Dirichlet boundary condition `bc_fn(x, y)`.
/// Assembles element stiffness matrices into `@sparse.CsrMatrix` and solves via `@sparse.cg_ic0`.
pub fn solve_poisson_2d_fem(
  mesh : @mesh.TriMesh2D,
  rhs_fn : (Double, Double) -> Double,
  bc_fn : (Double, Double) -> Double,
  tol? : Double = 1.0e-10,
) -> Array[Double] raise @numeric.NumericError {
  let n_nodes = mesh.vertices.length()
  let is_bc = FixedArray::make(n_nodes, false)
  let bc_val = FixedArray::make(n_nodes, 0.0)
  for bn in mesh.boundary_nodes {
    is_bc.unsafe_set(bn, true)
    let p = mesh.vertices.unsafe_get(bn)
    bc_val.unsafe_set(bn, bc_fn(p.x, p.y))
  }
  let coo = @sparse.CooMatrix::new(n_nodes, n_nodes)
  let load = Array::make(n_nodes, 0.0)
  let b_c = FixedArray::make(3, 0.0)
  let c_c = FixedArray::make(3, 0.0)
  let nodes = FixedArray::make(3, 0)
  let verts = mesh.vertices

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
      let na_bc = is_bc.unsafe_get(na)
      if !na_bc {
        load.unsafe_set(na, load.unsafe_get(na) + f_elem)
      }
      let ba = b_c.unsafe_get(a)
      let ca = c_c.unsafe_get(a)
      for b = a; b < 3; b = b + 1 {
        let nb = nodes.unsafe_get(b)
        let ke_ab = (ba * b_c.unsafe_get(b) + ca * c_c.unsafe_get(b)) * inv_4a
        let nb_bc = is_bc.unsafe_get(nb)
        if !na_bc {
          if nb_bc {
            load.unsafe_set(na, load.unsafe_get(na) - ke_ab * bc_val.unsafe_get(nb))
          } else {
            coo.push(na, nb, ke_ab)
          }
        }
        if b != a && !nb_bc {
          if na_bc {
            load.unsafe_set(nb, load.unsafe_get(nb) - ke_ab * bc_val.unsafe_get(na))
          } else {
            coo.push(nb, na, ke_ab)
          }
        }
      }
    }
  }
  for bn in mesh.boundary_nodes {
    coo.push(bn, bn, 1.0)
    load.unsafe_set(bn, bc_val.unsafe_get(bn))
  }
  let csr = coo.to_csr()
  @sparse.cg_ic0(csr, load, tol~).x
}
