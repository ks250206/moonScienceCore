///|
/// Domain 2: GPU-resident 2D Lattice PDE Simulation & Image Processing.
///
/// Supports multi-step ping-pong execution in a single WebGPU command submission
/// (zero host round-trips between steps) for:
/// - 2D explicit Heat diffusion (`heat2d_steps`)
/// - 2D Phase-Field Allen-Cahn (`allen_cahn2d_steps`)
/// - 2D Phase-Field Cahn-Hilliard (`cahn_hilliard2d_steps`)
/// - 2D Wave equation (`wave2d_steps`)
/// - 2D TMz Maxwell FDTD electromagnetic wave propagation (`fdtd2d_steps`)
/// - 2D Image convolution & Gaussian blur (`image_conv2d`, `gaussian_blur2d`)

///|
/// Boundary condition for 2D finite-difference lattice PDEs.
#derive(Eq, Debug)
pub(all) enum BoundaryCondition {
  Neumann
  Periodic
  Dirichlet(Double)
}

///|
pub impl Show for BoundaryCondition with output(self, logger) {
  match self {
    Neumann => logger.write_string("Neumann")
    Periodic => logger.write_string("Periodic")
    Dirichlet(v) => logger.write_string("Dirichlet(\{v})")
  }
}

///|
fn bc_to_code_val(bc : BoundaryCondition) -> (UInt, Double) {
  match bc {
    Neumann => (0U, 0.0)
    Periodic => (1U, 0.0)
    Dirichlet(v) => (2U, v)
  }
}

///|
/// Advances the 2D Heat equation `u_new = u + r * lap(u)` for `steps` time steps on an `nx x ny` grid.
/// On WebGPU, all `steps` ping-pong passes are encoded into a single command buffer submission.
pub fn heat2d_steps(
  ctx : GpuContext,
  initial : GpuBuffer,
  nx : Int,
  ny : Int,
  alpha_dt_dx2 : Double,
  steps : Int,
  bc? : BoundaryCondition = Neumann,
) -> GpuBuffer raise @numeric.NumericError {
  initial.check_alive("gpu::heat2d_steps")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidDimension("gpu::heat2d_steps: grid size mismatch")
  }
  let n = checked_mul(nx, ny, "gpu::heat2d_steps")
  if initial.length() != n {
    raise @numeric.InvalidDimension("gpu::heat2d_steps: grid size mismatch")
  }
  if steps < 0 {
    raise @numeric.InvalidInput("gpu::heat2d_steps: negative steps")
  }
  let (bc_code, dir_val) = bc_to_code_val(bc)
  if ctx.is_gpu_available() && initial.is_on_gpu() {
    if steps == 0 {
      return initial.clone(ctx)
    }
    let kern = ctx.compile_wgsl(WGSL_HEAT2D_STEP)
    let buf_a = initial.clone(ctx)
    errdefer buf_a.destroy()
    let buf_b = GpuBuffer::alloc_output(ctx, n)
    errdefer buf_b.destroy()
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      f64_bits(alpha_dt_dx2),
      bc_code,
      f64_bits(dir_val),
      0U,
      0U,
      0U,
    ])
    defer u.destroy()
    let rc = @webgpu.dispatch_pingpong(
      kern.handle,
      buf_a.handle,
      buf_b.handle,
      u.handle,
      0,
      steps,
      ceil_div(nx, 16),
      ceil_div(ny, 16),
      1,
    )
    if rc != 0 {
      raise @numeric.InvalidInput(
        "gpu::heat2d_steps: WebGPU ping-pong dispatch failed (\{@webgpu.last_error()})",
      )
    }
    if steps % 2 == 1 {
      buf_a.destroy()
      buf_b.gpu_dirty = true
      return buf_b
    } else {
      buf_b.destroy()
      buf_a.gpu_dirty = true
      return buf_a
    }
  }
  initial.sync_to_host()
  let a = FixedArray::makei(n, fn(i) { initial.host_f32.unsafe_get(i) })
  let b = FixedArray::make(n, Float::from_int(0))
  let r = Float::from_double(alpha_dt_dx2)
  let dv = Float::from_double(dir_val)
  let fast_rc = @webgpu.heat2d_f32_fast(
    nx,
    ny,
    r,
    bc_code.reinterpret_as_int(),
    dv,
    steps,
    a,
    b,
  )
  if fast_rc == 0 {
    return GpuBuffer::from_fixed_floats(ctx, a, n)
  } else if fast_rc == 1 {
    return GpuBuffer::from_fixed_floats(ctx, b, n)
  }
  let four = Float::from_int(4)
  let mut src = a
  let mut dst = b
  for _s = 0; _s < steps; _s = _s + 1 {
    for y = 0; y < ny; y = y + 1 {
      let ym = if bc_code == 1U {
        (y + ny - 1) % ny
      } else if y == 0 {
        0
      } else {
        y - 1
      }
      let yp = if bc_code == 1U {
        (y + 1) % ny
      } else if y + 1 >= ny {
        ny - 1
      } else {
        y + 1
      }
      let ry = y * nx
      let rym = ym * nx
      let ryp = yp * nx
      for x = 0; x < nx; x = x + 1 {
        let idx = ry + x
        if bc_code == 2U && (x == 0 || y == 0 || x + 1 == nx || y + 1 == ny) {
          dst.unsafe_set(idx, dv)
        } else {
          let xm = if bc_code == 1U {
            (x + nx - 1) % nx
          } else if x == 0 {
            0
          } else {
            x - 1
          }
          let xp = if bc_code == 1U {
            (x + 1) % nx
          } else if x + 1 >= nx {
            nx - 1
          } else {
            x + 1
          }
          let c = src.unsafe_get(idx)
          let lap = src.unsafe_get(ry + xm) +
            src.unsafe_get(ry + xp) +
            src.unsafe_get(rym + x) +
            src.unsafe_get(ryp + x) -
            four * c
          dst.unsafe_set(idx, c + r * lap)
        }
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  GpuBuffer::from_fixed_floats(ctx, src, n)
}

///|
/// Advances the 2D Phase-Field Allen-Cahn equation
/// `d(phi)/dt = M * (eps2 * lap(phi) - (phi^3 - phi))` for `steps` explicit steps.
pub fn allen_cahn2d_steps(
  ctx : GpuContext,
  initial_phi : GpuBuffer,
  nx : Int,
  ny : Int,
  mobility : Double,
  eps2 : Double,
  dt : Double,
  dx : Double,
  steps : Int,
  bc? : BoundaryCondition = Neumann,
) -> GpuBuffer raise @numeric.NumericError {
  initial_phi.check_alive("gpu::allen_cahn2d_steps")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidDimension("gpu::allen_cahn2d_steps: grid size mismatch")
  }
  let n = checked_mul(nx, ny, "gpu::allen_cahn2d_steps")
  if initial_phi.length() != n {
    raise @numeric.InvalidDimension("gpu::allen_cahn2d_steps: grid size mismatch")
  }
  if dx <= 0.0 || dt < 0.0 || steps < 0 {
    raise @numeric.InvalidInput("gpu::allen_cahn2d_steps: invalid parameters")
  }
  let dt_m = dt * mobility
  let eps2_inv_dx2 = eps2 / (dx * dx)
  let (bc_code, dir_val) = bc_to_code_val(bc)
  if ctx.is_gpu_available() && initial_phi.is_on_gpu() {
    if steps == 0 {
      return initial_phi.clone(ctx)
    }
    let kern = ctx.compile_wgsl(WGSL_ALLEN_CAHN2D_STEP)
    let buf_a = initial_phi.clone(ctx)
    errdefer buf_a.destroy()
    let buf_b = GpuBuffer::alloc_output(ctx, n)
    errdefer buf_b.destroy()
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      f64_bits(dt_m),
      f64_bits(eps2_inv_dx2),
      bc_code,
      f64_bits(dir_val),
      0U,
      0U,
    ])
    defer u.destroy()
    let rc = @webgpu.dispatch_pingpong(
      kern.handle,
      buf_a.handle,
      buf_b.handle,
      u.handle,
      0,
      steps,
      ceil_div(nx, 16),
      ceil_div(ny, 16),
      1,
    )
    if rc != 0 {
      raise @numeric.InvalidInput(
        "gpu::allen_cahn2d_steps: dispatch failed (\{@webgpu.last_error()})",
      )
    }
    if steps % 2 == 1 {
      buf_a.destroy()
      buf_b.gpu_dirty = true
      return buf_b
    } else {
      buf_b.destroy()
      buf_a.gpu_dirty = true
      return buf_a
    }
  }
  initial_phi.sync_to_host()
  let a = FixedArray::makei(n, fn(i) { initial_phi.host_f32.unsafe_get(i) })
  let b = FixedArray::make(n, Float::from_int(0))
  let dtm = Float::from_double(dt_m)
  let c_lap = Float::from_double(eps2_inv_dx2)
  let dv = Float::from_double(dir_val)
  let four = Float::from_int(4)
  let mut src = a
  let mut dst = b
  for _s = 0; _s < steps; _s = _s + 1 {
    for y = 0; y < ny; y = y + 1 {
      let ym = if bc_code == 1U {
        (y + ny - 1) % ny
      } else if y == 0 {
        0
      } else {
        y - 1
      }
      let yp = if bc_code == 1U {
        (y + 1) % ny
      } else if y + 1 >= ny {
        ny - 1
      } else {
        y + 1
      }
      let ry = y * nx
      let rym = ym * nx
      let ryp = yp * nx
      for x = 0; x < nx; x = x + 1 {
        let idx = ry + x
        if bc_code == 2U && (x == 0 || y == 0 || x + 1 == nx || y + 1 == ny) {
          dst.unsafe_set(idx, dv)
        } else {
          let xm = if bc_code == 1U {
            (x + nx - 1) % nx
          } else if x == 0 {
            0
          } else {
            x - 1
          }
          let xp = if bc_code == 1U {
            (x + 1) % nx
          } else if x + 1 >= nx {
            nx - 1
          } else {
            x + 1
          }
          let phi = src.unsafe_get(idx)
          let lap = src.unsafe_get(ry + xm) +
            src.unsafe_get(ry + xp) +
            src.unsafe_get(rym + x) +
            src.unsafe_get(ryp + x) -
            four * phi
          let rhs = c_lap * lap - (phi * phi * phi - phi)
          dst.unsafe_set(idx, phi + dtm * rhs)
        }
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  GpuBuffer::from_fixed_floats(ctx, src, n)
}

///|
/// Advances the conserved 2D Phase-Field Cahn-Hilliard equation with periodic BCs:
/// `mu = c^3 - c - kappa * lap(c)`, `dc/dt = M * lap(mu)`.
pub fn cahn_hilliard2d_steps(
  ctx : GpuContext,
  initial_c : GpuBuffer,
  nx : Int,
  ny : Int,
  mobility : Double,
  kappa : Double,
  dt : Double,
  dx : Double,
  steps : Int,
) -> GpuBuffer raise @numeric.NumericError {
  initial_c.check_alive("gpu::cahn_hilliard2d_steps")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidDimension("gpu::cahn_hilliard2d_steps: grid mismatch")
  }
  let n = checked_mul(nx, ny, "gpu::cahn_hilliard2d_steps")
  if initial_c.length() != n {
    raise @numeric.InvalidDimension("gpu::cahn_hilliard2d_steps: grid mismatch")
  }
  if dx <= 0.0 || dt < 0.0 || steps < 0 {
    raise @numeric.InvalidInput("gpu::cahn_hilliard2d_steps: invalid params")
  }
  let inv_dx2 = 1.0 / (dx * dx)
  let kappa_dx2 = kappa * inv_dx2
  let dtm_dx2 = dt * mobility * inv_dx2
  if ctx.is_gpu_available() && initial_c.is_on_gpu() {
    let k_mu = ctx.compile_wgsl(WGSL_CAHN_HILLIARD_MU)
    let k_up = ctx.compile_wgsl(WGSL_CAHN_HILLIARD_UPDATE)
    let b0 = initial_c.clone(ctx)
    errdefer b0.destroy()
    let b1 = GpuBuffer::alloc_output(ctx, n)
    errdefer b1.destroy()
    let mu = GpuBuffer::alloc_output(ctx, n)
    defer mu.destroy()
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      f64_bits(kappa_dx2),
      f64_bits(dtm_dx2),
    ])
    defer u.destroy()
    let mut cur = b0
    let mut nxt = b1
    let gx = ceil_div(nx, 16)
    let gy = ceil_div(ny, 16)
    ctx.with_batch(() => {
      for _s = 0; _s < steps; _s = _s + 1 {
        ctx.dispatch(k_mu, [cur, mu, u], gx, workgroups_y=gy)
        ctx.dispatch(k_up, [cur, mu, nxt, u], gx, workgroups_y=gy)
        let tmp = cur
        cur = nxt
        nxt = tmp
      }
    })
    nxt.destroy()
    return cur
  }
  initial_c.sync_to_host()
  let mut src = FixedArray::makei(n, fn(i) { initial_c.host_f32.unsafe_get(i) })
  let mut dst = FixedArray::make(n, Float::from_int(0))
  let mu = FixedArray::make(n, Float::from_int(0))
  let kdx2 = Float::from_double(kappa_dx2)
  let mdx2 = Float::from_double(dtm_dx2)
  let four = Float::from_int(4)
  for _s = 0; _s < steps; _s = _s + 1 {
    for y = 0; y < ny; y = y + 1 {
      let ym = (y + ny - 1) % ny
      let yp = (y + 1) % ny
      let ry = y * nx
      let rym = ym * nx
      let ryp = yp * nx
      for x = 0; x < nx; x = x + 1 {
        let xm = (x + nx - 1) % nx
        let xp = (x + 1) % nx
        let v = src.unsafe_get(ry + x)
        let lap = src.unsafe_get(ry + xm) +
          src.unsafe_get(ry + xp) +
          src.unsafe_get(rym + x) +
          src.unsafe_get(ryp + x) -
          four * v
        mu.unsafe_set(ry + x, v * v * v - v - kdx2 * lap)
      }
    }
    for y = 0; y < ny; y = y + 1 {
      let ym = (y + ny - 1) % ny
      let yp = (y + 1) % ny
      let ry = y * nx
      let rym = ym * nx
      let ryp = yp * nx
      for x = 0; x < nx; x = x + 1 {
        let xm = (x + nx - 1) % nx
        let xp = (x + 1) % nx
        let lap_mu = mu.unsafe_get(ry + xm) +
          mu.unsafe_get(ry + xp) +
          mu.unsafe_get(rym + x) +
          mu.unsafe_get(ryp + x) -
          four * mu.unsafe_get(ry + x)
        dst.unsafe_set(ry + x, src.unsafe_get(ry + x) + mdx2 * lap_mu)
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  GpuBuffer::from_fixed_floats(ctx, src, n)
}

///|
/// Advances the 2D Wave equation with zero Dirichlet boundaries for `steps` steps.
/// Returns `(u_prev_out, u_curr_out)`.
pub fn wave2d_steps(
  ctx : GpuContext,
  u_prev : GpuBuffer,
  u_curr : GpuBuffer,
  nx : Int,
  ny : Int,
  c_dt_dx : Double,
  steps : Int,
  damping? : Double = 1.0,
) -> (GpuBuffer, GpuBuffer) raise @numeric.NumericError {
  u_prev.check_alive("gpu::wave2d_steps(u_prev)")
  u_curr.check_alive("gpu::wave2d_steps(u_curr)")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidDimension("gpu::wave2d_steps: grid size mismatch")
  }
  let n = checked_mul(nx, ny, "gpu::wave2d_steps")
  if u_prev.length() != n || u_curr.length() != n {
    raise @numeric.InvalidDimension("gpu::wave2d_steps: grid size mismatch")
  }
  if steps < 0 {
    raise @numeric.InvalidInput("gpu::wave2d_steps: negative steps")
  }
  let c2 = c_dt_dx * c_dt_dx
  if ctx.is_gpu_available() && u_prev.is_on_gpu() && u_curr.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_WAVE2D_STEP)
    let b0 = u_prev.clone(ctx)
    errdefer b0.destroy()
    let b1 = u_curr.clone(ctx)
    errdefer b1.destroy()
    let b2 = GpuBuffer::alloc_output(ctx, n)
    errdefer b2.destroy()
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      f64_bits(c2),
      f64_bits(damping),
    ])
    defer u.destroy()
    let mut b_prev = b0
    let mut b_curr = b1
    let mut b_next = b2
    let gx = ceil_div(nx, 16)
    let gy = ceil_div(ny, 16)
    ctx.with_batch(() => {
      for _s = 0; _s < steps; _s = _s + 1 {
        ctx.dispatch(kern, [b_prev, b_curr, b_next, u], gx, workgroups_y=gy)
        let tmp = b_prev
        b_prev = b_curr
        b_curr = b_next
        b_next = tmp
      }
    })
    b_next.destroy()
    return (b_prev, b_curr)
  }
  u_prev.sync_to_host()
  u_curr.sync_to_host()
  let mut p_arr = FixedArray::makei(n, fn(i) { u_prev.host_f32.unsafe_get(i) })
  let mut c_arr = FixedArray::makei(n, fn(i) { u_curr.host_f32.unsafe_get(i) })
  let mut n_arr = FixedArray::make(n, Float::from_int(0))
  let c2f = Float::from_double(c2)
  let df = Float::from_double(damping)
  let two = Float::from_int(2)
  let four = Float::from_int(4)
  let zero = Float::from_int(0)
  for _s = 0; _s < steps; _s = _s + 1 {
    for y = 0; y < ny; y = y + 1 {
      let ry = y * nx
      for x = 0; x < nx; x = x + 1 {
        let idx = ry + x
        if x == 0 || y == 0 || x + 1 == nx || y + 1 == ny {
          n_arr.unsafe_set(idx, zero)
        } else {
          let uc = c_arr.unsafe_get(idx)
          let lap = c_arr.unsafe_get(idx - 1) +
            c_arr.unsafe_get(idx + 1) +
            c_arr.unsafe_get(idx - nx) +
            c_arr.unsafe_get(idx + nx) -
            four * uc
          n_arr.unsafe_set(
            idx,
            (two * uc - p_arr.unsafe_get(idx) + c2f * lap) * df,
          )
        }
      }
    }
    let tmp = p_arr
    p_arr = c_arr
    c_arr = n_arr
    n_arr = tmp
  }
  (
    GpuBuffer::from_fixed_floats(ctx, p_arr, n),
    GpuBuffer::from_fixed_floats(ctx, c_arr, n),
  )
}

///|
/// Advances a 2D TMz Maxwell FDTD electromagnetic grid (`Ez`, `Hx`, `Hy`) for `steps` steps
/// with normalized `c = 1`, Courant number `dt / dx <= 1/sqrt(2)`, and optional sinusoidal point source.
pub fn fdtd2d_steps(
  ctx : GpuContext,
  ez : GpuBuffer,
  hx : GpuBuffer,
  hy : GpuBuffer,
  nx : Int,
  ny : Int,
  dt : Double,
  dx : Double,
  steps : Int,
  src_x? : Int = -1,
  src_y? : Int = -1,
  src_amp? : Double = 0.0,
  src_freq? : Double = 0.1,
) -> (GpuBuffer, GpuBuffer, GpuBuffer) raise @numeric.NumericError {
  ez.check_alive("gpu::fdtd2d_steps(ez)")
  hx.check_alive("gpu::fdtd2d_steps(hx)")
  hy.check_alive("gpu::fdtd2d_steps(hy)")
  if nx <= 1 || ny <= 1 {
    raise @numeric.InvalidDimension("gpu::fdtd2d_steps: grid size mismatch")
  }
  let n = checked_mul(nx, ny, "gpu::fdtd2d_steps")
  if ez.length() != n || hx.length() != n || hy.length() != n {
    raise @numeric.InvalidDimension("gpu::fdtd2d_steps: grid size mismatch")
  }
  if dx <= 0.0 || dt <= 0.0 || steps < 0 {
    raise @numeric.InvalidInput("gpu::fdtd2d_steps: invalid parameters")
  }
  let cfl = dt / dx
  let sx_u = if src_x >= 0 && src_x < nx {
    src_x.reinterpret_as_uint()
  } else {
    0xFFFFFFFFU
  }
  let sy_u = if src_y >= 0 && src_y < ny {
    src_y.reinterpret_as_uint()
  } else {
    0xFFFFFFFFU
  }
  if ctx.is_gpu_available() && ez.is_on_gpu() && hx.is_on_gpu() && hy.is_on_gpu() {
    let kh = ctx.compile_wgsl(WGSL_FDTD2D_H)
    let ke = ctx.compile_wgsl(WGSL_FDTD2D_E)
    let ez_b = ez.clone(ctx)
    errdefer ez_b.destroy()
    let hx_b = hx.clone(ctx)
    errdefer hx_b.destroy()
    let hy_b = hy.clone(ctx)
    errdefer hy_b.destroy()
    let gx = ceil_div(nx, 16)
    let gy = ceil_div(ny, 16)
    ctx.with_batch(() => {
      for s = 0; s < steps; s = s + 1 {
        let sval = if src_amp != 0.0 {
          src_amp * @math.sin(2.0 * @math.PI * src_freq * s.to_double() * dt)
        } else {
          0.0
        }
        let u = make_uniform(ctx, [
          nx.reinterpret_as_uint(),
          ny.reinterpret_as_uint(),
          f64_bits(cfl),
          f64_bits(cfl),
          sx_u,
          sy_u,
          f64_bits(sval),
          0U,
        ])
        defer u.destroy()
        ctx.dispatch(kh, [ez_b, hx_b, hy_b, u], gx, workgroups_y=gy)
        ctx.dispatch(ke, [hx_b, hy_b, ez_b, u], gx, workgroups_y=gy)
      }
    })
    return (ez_b, hx_b, hy_b)
  }
  ez.sync_to_host()
  hx.sync_to_host()
  hy.sync_to_host()
  let ez_a = FixedArray::makei(n, fn(i) { ez.host_f32.unsafe_get(i) })
  let hx_a = FixedArray::makei(n, fn(i) { hx.host_f32.unsafe_get(i) })
  let hy_a = FixedArray::makei(n, fn(i) { hy.host_f32.unsafe_get(i) })
  let cf = Float::from_double(cfl)
  let zero = Float::from_int(0)
  for s = 0; s < steps; s = s + 1 {
    for y = 0; y < ny; y = y + 1 {
      let ry = y * nx
      for x = 0; x < nx; x = x + 1 {
        let idx = ry + x
        if y + 1 < ny {
          hx_a.unsafe_set(
            idx,
            hx_a.unsafe_get(idx) - cf * (ez_a.unsafe_get(idx + nx) - ez_a.unsafe_get(idx)),
          )
        }
        if x + 1 < nx {
          hy_a.unsafe_set(
            idx,
            hy_a.unsafe_get(idx) + cf * (ez_a.unsafe_get(idx + 1) - ez_a.unsafe_get(idx)),
          )
        }
      }
    }
    let sval = if src_amp != 0.0 {
      Float::from_double(
        src_amp * @math.sin(2.0 * @math.PI * src_freq * s.to_double() * dt),
      )
    } else {
      zero
    }
    for y = 0; y < ny; y = y + 1 {
      let ry = y * nx
      for x = 0; x < nx; x = x + 1 {
        let idx = ry + x
        if x == 0 || y == 0 || x + 1 == nx || y + 1 == ny {
          ez_a.unsafe_set(idx, zero)
        } else {
          let mut v = ez_a.unsafe_get(idx) +
            cf *
            (
              (hy_a.unsafe_get(idx) - hy_a.unsafe_get(idx - 1)) -
              (hx_a.unsafe_get(idx) - hx_a.unsafe_get(idx - nx))
            )
          if x == src_x && y == src_y {
            v = v + sval
          }
          ez_a.unsafe_set(idx, v)
        }
      }
    }
  }
  (
    GpuBuffer::from_fixed_floats(ctx, ez_a, n),
    GpuBuffer::from_fixed_floats(ctx, hx_a, n),
    GpuBuffer::from_fixed_floats(ctx, hy_a, n),
  )
}

///|
/// 2D single-channel image convolution with clamped edge padding (for AFM/SEM image analysis).
pub fn image_conv2d(
  ctx : GpuContext,
  image : GpuBuffer,
  width : Int,
  height : Int,
  kernel : GpuBuffer,
  kw : Int,
  kh : Int,
) -> GpuBuffer raise @numeric.NumericError {
  image.check_alive("gpu::image_conv2d(image)")
  kernel.check_alive("gpu::image_conv2d(kernel)")
  if width <= 0 || height <= 0 {
    raise @numeric.InvalidDimension("gpu::image_conv2d: image size mismatch")
  }
  let img_len = checked_mul(width, height, "gpu::image_conv2d")
  if image.length() != img_len {
    raise @numeric.InvalidDimension("gpu::image_conv2d: image size mismatch")
  }
  if kw <= 0 || kh <= 0 {
    raise @numeric.InvalidDimension("gpu::image_conv2d: kernel size mismatch")
  }
  let k_len = checked_mul(kw, kh, "gpu::image_conv2d")
  if kernel.length() != k_len {
    raise @numeric.InvalidDimension("gpu::image_conv2d: kernel size mismatch")
  }
  let out = GpuBuffer::alloc_output(ctx, img_len)
  errdefer out.destroy()
  if ctx.is_gpu_available() && image.is_on_gpu() && kernel.is_on_gpu() {
    let k = ctx.compile_wgsl(WGSL_IMAGE_CONV2D)
    let u = make_uniform(ctx, [
      width.reinterpret_as_uint(),
      height.reinterpret_as_uint(),
      kw.reinterpret_as_uint(),
      kh.reinterpret_as_uint(),
    ])
    defer u.destroy()
    ctx.dispatch(
      k,
      [image, kernel, out, u],
      ceil_div(width, 16),
      workgroups_y=ceil_div(height, 16),
    )
    return out
  }
  image.sync_to_host()
  kernel.sync_to_host()
  let img = image.host_f32
  let kbuf = kernel.host_f32
  let dst = out.host_f32
  let rx = kw / 2
  let ry = kh / 2
  let zero = Float::from_int(0)
  for y = 0; y < height; y = y + 1 {
    for x = 0; x < width; x = x + 1 {
      let mut acc = zero
      for ky = 0; ky < kh; ky = ky + 1 {
        let sy0 = y + ky - ry
        let sy = if sy0 < 0 { 0 } else if sy0 >= height { height - 1 } else { sy0 }
        let roff = sy * width
        let koff = ky * kw
        for kx = 0; kx < kw; kx = kx + 1 {
          let sx0 = x + kx - rx
          let sx = if sx0 < 0 { 0 } else if sx0 >= width { width - 1 } else { sx0 }
          acc = acc + img.unsafe_get(roff + sx) * kbuf.unsafe_get(koff + kx)
        }
      }
      dst.unsafe_set(y * width + x, acc)
    }
  }
  out.finish_cpu_write()
  out
}

///|
/// 2D isotropic Gaussian blur on a `width x height` image (builds normalized `(2*r+1) x (2*r+1)` kernel).
pub fn gaussian_blur2d(
  ctx : GpuContext,
  image : GpuBuffer,
  width : Int,
  height : Int,
  sigma : Double,
  radius? : Int = 0,
) -> GpuBuffer raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.InvalidInput("gpu::gaussian_blur2d: sigma must be > 0")
  }
  let r = if radius > 0 {
    radius
  } else {
    let est = (3.0 * sigma).ceil().to_int()
    if est < 1 { 1 } else { est }
  }
  let ksize = 2 * r + 1
  let klen = checked_mul(ksize, ksize, "gpu::gaussian_blur2d")
  let kvals = Array::make(klen, Float::from_int(0))
  let inv_2s2 = 0.5 / (sigma * sigma)
  let mut sum = 0.0
  for ky = 0; ky < ksize; ky = ky + 1 {
    let dy = (ky - r).to_double()
    for kx = 0; kx < ksize; kx = kx + 1 {
      let dx = (kx - r).to_double()
      let w = @math.exp(-(dx * dx + dy * dy) * inv_2s2)
      kvals[ky * ksize + kx] = Float::from_double(w)
      sum += w
    }
  }
  let inv_sum = Float::from_double(1.0 / sum)
  for i = 0; i < kvals.length(); i = i + 1 {
    kvals[i] = kvals[i] * inv_sum
  }
  let kbuf = GpuBuffer::from_floats(ctx, kvals)
  defer kbuf.destroy()
  image_conv2d(ctx, image, width, height, kbuf, ksize, ksize)
}

///|
/// Advances the 3D explicit Heat equation `u_new = u + r * lap3d(u)` for `steps` steps
/// on an `nx x ny x nz` grid (`idx = z * nx * ny + y * nx + x`).
/// On WebGPU, all `steps` ping-pong passes are encoded into a single command submission.
pub fn heat3d_steps(
  ctx : GpuContext,
  initial : GpuBuffer,
  nx : Int,
  ny : Int,
  nz : Int,
  alpha_dt_dx2 : Double,
  steps : Int,
  bc? : BoundaryCondition = Neumann,
) -> GpuBuffer raise @numeric.NumericError {
  initial.check_alive("gpu::heat3d_steps")
  if nx <= 0 || ny <= 0 || nz <= 0 {
    raise @numeric.InvalidDimension("gpu::heat3d_steps: grid size mismatch")
  }
  let nxy = checked_mul(nx, ny, "gpu::heat3d_steps")
  let n = checked_mul(nxy, nz, "gpu::heat3d_steps")
  if initial.length() != n {
    raise @numeric.InvalidDimension("gpu::heat3d_steps: grid size mismatch")
  }
  if steps < 0 {
    raise @numeric.InvalidInput("gpu::heat3d_steps: negative steps")
  }
  let (bc_code, dir_val) = bc_to_code_val(bc)
  if ctx.is_gpu_available() && initial.is_on_gpu() {
    if steps == 0 {
      return initial.clone(ctx)
    }
    let kern = ctx.compile_wgsl(WGSL_HEAT3D_STEP)
    let buf_a = initial.clone(ctx)
    errdefer buf_a.destroy()
    let buf_b = GpuBuffer::alloc_output(ctx, n)
    errdefer buf_b.destroy()
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      nz.reinterpret_as_uint(),
      f64_bits(alpha_dt_dx2),
      bc_code,
      f64_bits(dir_val),
      0U,
      0U,
    ])
    defer u.destroy()
    let rc = @webgpu.dispatch_pingpong(
      kern.handle,
      buf_a.handle,
      buf_b.handle,
      u.handle,
      0,
      steps,
      ceil_div(nx, 8),
      ceil_div(ny, 8),
      ceil_div(nz, 4),
    )
    if rc != 0 {
      raise @numeric.InvalidInput(
        "gpu::heat3d_steps: WebGPU ping-pong dispatch failed (\{@webgpu.last_error()})",
      )
    }
    if steps % 2 == 1 {
      buf_a.destroy()
      buf_b.gpu_dirty = true
      return buf_b
    } else {
      buf_b.destroy()
      buf_a.gpu_dirty = true
      return buf_a
    }
  }
  initial.sync_to_host()
  let mut src = FixedArray::makei(n, fn(i) { initial.host_f32.unsafe_get(i) })
  let mut dst = FixedArray::make(n, Float::from_int(0))
  let r = Float::from_double(alpha_dt_dx2)
  let dv = Float::from_double(dir_val)
  let six = Float::from_int(6)
  for _s = 0; _s < steps; _s = _s + 1 {
    for z = 0; z < nz; z = z + 1 {
      let zm = if bc_code == 1U {
        (z + nz - 1) % nz
      } else if z == 0 {
        0
      } else {
        z - 1
      }
      let zp = if bc_code == 1U {
        (z + 1) % nz
      } else if z + 1 >= nz {
        nz - 1
      } else {
        z + 1
      }
      let pz = z * nxy
      let pzm = zm * nxy
      let pzp = zp * nxy
      for y = 0; y < ny; y = y + 1 {
        let ym = if bc_code == 1U {
          (y + ny - 1) % ny
        } else if y == 0 {
          0
        } else {
          y - 1
        }
        let yp = if bc_code == 1U {
          (y + 1) % ny
        } else if y + 1 >= ny {
          ny - 1
        } else {
          y + 1
        }
        let ry = y * nx
        let rym = ym * nx
        let ryp = yp * nx
        for x = 0; x < nx; x = x + 1 {
          let idx = pz + ry + x
          if bc_code == 2U &&
            (x == 0 ||
            y == 0 ||
            z == 0 ||
            x + 1 == nx ||
            y + 1 == ny ||
            z + 1 == nz) {
            dst.unsafe_set(idx, dv)
          } else {
            let xm = if bc_code == 1U {
              (x + nx - 1) % nx
            } else if x == 0 {
              0
            } else {
              x - 1
            }
            let xp = if bc_code == 1U {
              (x + 1) % nx
            } else if x + 1 >= nx {
              nx - 1
            } else {
              x + 1
            }
            let c = src.unsafe_get(idx)
            let lap = src.unsafe_get(pz + ry + xm) +
              src.unsafe_get(pz + ry + xp) +
              src.unsafe_get(pz + rym + x) +
              src.unsafe_get(pz + ryp + x) +
              src.unsafe_get(pzm + ry + x) +
              src.unsafe_get(pzp + ry + x) -
              six * c
            dst.unsafe_set(idx, c + r * lap)
          }
        }
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  GpuBuffer::from_fixed_floats(ctx, src, n)
}

///|
/// Advances the 3D Phase-Field Allen-Cahn equation
/// `d(phi)/dt = M * (eps2 * lap3d(phi) - (phi^3 - phi))` for `steps` explicit steps.
pub fn allen_cahn3d_steps(
  ctx : GpuContext,
  initial_phi : GpuBuffer,
  nx : Int,
  ny : Int,
  nz : Int,
  mobility : Double,
  eps2 : Double,
  dt : Double,
  dx : Double,
  steps : Int,
  bc? : BoundaryCondition = Neumann,
) -> GpuBuffer raise @numeric.NumericError {
  initial_phi.check_alive("gpu::allen_cahn3d_steps")
  if nx <= 0 || ny <= 0 || nz <= 0 {
    raise @numeric.InvalidDimension("gpu::allen_cahn3d_steps: grid size mismatch")
  }
  let nxy = checked_mul(nx, ny, "gpu::allen_cahn3d_steps")
  let n = checked_mul(nxy, nz, "gpu::allen_cahn3d_steps")
  if initial_phi.length() != n {
    raise @numeric.InvalidDimension("gpu::allen_cahn3d_steps: grid size mismatch")
  }
  if dx <= 0.0 || dt < 0.0 || steps < 0 {
    raise @numeric.InvalidInput("gpu::allen_cahn3d_steps: invalid parameters")
  }
  let dt_m = dt * mobility
  let eps2_inv_dx2 = eps2 / (dx * dx)
  let (bc_code, dir_val) = bc_to_code_val(bc)
  if ctx.is_gpu_available() && initial_phi.is_on_gpu() {
    if steps == 0 {
      return initial_phi.clone(ctx)
    }
    let kern = ctx.compile_wgsl(WGSL_ALLEN_CAHN3D_STEP)
    let buf_a = initial_phi.clone(ctx)
    errdefer buf_a.destroy()
    let buf_b = GpuBuffer::alloc_output(ctx, n)
    errdefer buf_b.destroy()
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      nz.reinterpret_as_uint(),
      f64_bits(dt_m),
      f64_bits(eps2_inv_dx2),
      bc_code,
      f64_bits(dir_val),
      0U,
    ])
    defer u.destroy()
    let rc = @webgpu.dispatch_pingpong(
      kern.handle,
      buf_a.handle,
      buf_b.handle,
      u.handle,
      0,
      steps,
      ceil_div(nx, 8),
      ceil_div(ny, 8),
      ceil_div(nz, 4),
    )
    if rc != 0 {
      raise @numeric.InvalidInput(
        "gpu::allen_cahn3d_steps: dispatch failed (\{@webgpu.last_error()})",
      )
    }
    if steps % 2 == 1 {
      buf_a.destroy()
      buf_b.gpu_dirty = true
      return buf_b
    } else {
      buf_b.destroy()
      buf_a.gpu_dirty = true
      return buf_a
    }
  }
  initial_phi.sync_to_host()
  let mut src = FixedArray::makei(n, fn(i) { initial_phi.host_f32.unsafe_get(i) })
  let mut dst = FixedArray::make(n, Float::from_int(0))
  let dtm = Float::from_double(dt_m)
  let c_lap = Float::from_double(eps2_inv_dx2)
  let dv = Float::from_double(dir_val)
  let six = Float::from_int(6)
  for _s = 0; _s < steps; _s = _s + 1 {
    for z = 0; z < nz; z = z + 1 {
      let zm = if bc_code == 1U {
        (z + nz - 1) % nz
      } else if z == 0 {
        0
      } else {
        z - 1
      }
      let zp = if bc_code == 1U {
        (z + 1) % nz
      } else if z + 1 >= nz {
        nz - 1
      } else {
        z + 1
      }
      let pz = z * nxy
      let pzm = zm * nxy
      let pzp = zp * nxy
      for y = 0; y < ny; y = y + 1 {
        let ym = if bc_code == 1U {
          (y + ny - 1) % ny
        } else if y == 0 {
          0
        } else {
          y - 1
        }
        let yp = if bc_code == 1U {
          (y + 1) % ny
        } else if y + 1 >= ny {
          ny - 1
        } else {
          y + 1
        }
        let ry = y * nx
        let rym = ym * nx
        let ryp = yp * nx
        for x = 0; x < nx; x = x + 1 {
          let idx = pz + ry + x
          if bc_code == 2U &&
            (x == 0 ||
            y == 0 ||
            z == 0 ||
            x + 1 == nx ||
            y + 1 == ny ||
            z + 1 == nz) {
            dst.unsafe_set(idx, dv)
          } else {
            let xm = if bc_code == 1U {
              (x + nx - 1) % nx
            } else if x == 0 {
              0
            } else {
              x - 1
            }
            let xp = if bc_code == 1U {
              (x + 1) % nx
            } else if x + 1 >= nx {
              nx - 1
            } else {
              x + 1
            }
            let phi = src.unsafe_get(idx)
            let lap = src.unsafe_get(pz + ry + xm) +
              src.unsafe_get(pz + ry + xp) +
              src.unsafe_get(pz + rym + x) +
              src.unsafe_get(pz + ryp + x) +
              src.unsafe_get(pzm + ry + x) +
              src.unsafe_get(pzp + ry + x) -
              six * phi
            let rhs = c_lap * lap - (phi * phi * phi - phi)
            dst.unsafe_set(idx, phi + dtm * rhs)
          }
        }
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  GpuBuffer::from_fixed_floats(ctx, src, n)
}

///|
/// Advances a full 3D Yee Maxwell FDTD electromagnetic grid (`Ex, Ey, Ez, Hx, Hy, Hz`)
/// for `steps` steps (`c = 1`, Courant number `dt / dx <= 1/sqrt(3)`) with PEC walls
/// and an optional sinusoidal `Ez` point source.
pub fn fdtd3d_steps(
  ctx : GpuContext,
  ex : GpuBuffer,
  ey : GpuBuffer,
  ez : GpuBuffer,
  hx : GpuBuffer,
  hy : GpuBuffer,
  hz : GpuBuffer,
  nx : Int,
  ny : Int,
  nz : Int,
  dt : Double,
  dx : Double,
  steps : Int,
  src_x? : Int = -1,
  src_y? : Int = -1,
  src_z? : Int = -1,
  src_amp? : Double = 0.0,
  src_freq? : Double = 0.1,
) -> (GpuBuffer, GpuBuffer, GpuBuffer, GpuBuffer, GpuBuffer, GpuBuffer) raise @numeric.NumericError {
  ex.check_alive("gpu::fdtd3d_steps(ex)")
  ey.check_alive("gpu::fdtd3d_steps(ey)")
  ez.check_alive("gpu::fdtd3d_steps(ez)")
  hx.check_alive("gpu::fdtd3d_steps(hx)")
  hy.check_alive("gpu::fdtd3d_steps(hy)")
  hz.check_alive("gpu::fdtd3d_steps(hz)")
  if nx <= 1 || ny <= 1 || nz <= 1 {
    raise @numeric.InvalidDimension("gpu::fdtd3d_steps: grid size mismatch")
  }
  let nxy = checked_mul(nx, ny, "gpu::fdtd3d_steps")
  let n = checked_mul(nxy, nz, "gpu::fdtd3d_steps")
  if ex.length() != n ||
    ey.length() != n ||
    ez.length() != n ||
    hx.length() != n ||
    hy.length() != n ||
    hz.length() != n {
    raise @numeric.InvalidDimension("gpu::fdtd3d_steps: grid size mismatch")
  }
  if dx <= 0.0 || dt <= 0.0 || steps < 0 {
    raise @numeric.InvalidInput("gpu::fdtd3d_steps: invalid parameters")
  }
  let cfl = dt / dx
  let sx_u = if src_x >= 0 && src_x < nx {
    src_x.reinterpret_as_uint()
  } else {
    0xFFFFFFFFU
  }
  let sy_u = if src_y >= 0 && src_y < ny {
    src_y.reinterpret_as_uint()
  } else {
    0xFFFFFFFFU
  }
  let sz_u = if src_z >= 0 && src_z < nz {
    src_z.reinterpret_as_uint()
  } else {
    0xFFFFFFFFU
  }
  if ctx.is_gpu_available() &&
    ex.is_on_gpu() &&
    ey.is_on_gpu() &&
    ez.is_on_gpu() &&
    hx.is_on_gpu() &&
    hy.is_on_gpu() &&
    hz.is_on_gpu() {
    let kh = ctx.compile_wgsl(WGSL_FDTD3D_H)
    let ke = ctx.compile_wgsl(WGSL_FDTD3D_E)
    let ex_b = ex.clone(ctx)
    errdefer ex_b.destroy()
    let ey_b = ey.clone(ctx)
    errdefer ey_b.destroy()
    let ez_b = ez.clone(ctx)
    errdefer ez_b.destroy()
    let hx_b = hx.clone(ctx)
    errdefer hx_b.destroy()
    let hy_b = hy.clone(ctx)
    errdefer hy_b.destroy()
    let hz_b = hz.clone(ctx)
    errdefer hz_b.destroy()
    let gx = ceil_div(nx, 8)
    let gy = ceil_div(ny, 8)
    let gz = ceil_div(nz, 4)
    ctx.with_batch(() => {
      for s = 0; s < steps; s = s + 1 {
        let sval = if src_amp != 0.0 {
          src_amp * @math.sin(2.0 * @math.PI * src_freq * s.to_double() * dt)
        } else {
          0.0
        }
        let u = make_uniform(ctx, [
          nx.reinterpret_as_uint(),
          ny.reinterpret_as_uint(),
          nz.reinterpret_as_uint(),
          f64_bits(cfl),
          sx_u,
          sy_u,
          sz_u,
          f64_bits(sval),
        ])
        defer u.destroy()
        ctx.dispatch(
          kh,
          [ex_b, ey_b, ez_b, hx_b, hy_b, hz_b, u],
          gx,
          workgroups_y=gy,
          workgroups_z=gz,
        )
        ctx.dispatch(
          ke,
          [hx_b, hy_b, hz_b, ex_b, ey_b, ez_b, u],
          gx,
          workgroups_y=gy,
          workgroups_z=gz,
        )
      }
    })
    return (ex_b, ey_b, ez_b, hx_b, hy_b, hz_b)
  }
  ex.sync_to_host()
  ey.sync_to_host()
  ez.sync_to_host()
  hx.sync_to_host()
  hy.sync_to_host()
  hz.sync_to_host()
  let ex_a = FixedArray::makei(n, fn(i) { ex.host_f32.unsafe_get(i) })
  let ey_a = FixedArray::makei(n, fn(i) { ey.host_f32.unsafe_get(i) })
  let ez_a = FixedArray::makei(n, fn(i) { ez.host_f32.unsafe_get(i) })
  let hx_a = FixedArray::makei(n, fn(i) { hx.host_f32.unsafe_get(i) })
  let hy_a = FixedArray::makei(n, fn(i) { hy.host_f32.unsafe_get(i) })
  let hz_a = FixedArray::makei(n, fn(i) { hz.host_f32.unsafe_get(i) })
  let cf = Float::from_double(cfl)
  let zero = Float::from_int(0)
  for s = 0; s < steps; s = s + 1 {
    for z = 0; z < nz; z = z + 1 {
      let pz = z * nxy
      for y = 0; y < ny; y = y + 1 {
        let ry = pz + y * nx
        for x = 0; x < nx; x = x + 1 {
          let idx = ry + x
          if y + 1 < ny && z + 1 < nz {
            let dez_dy = ez_a.unsafe_get(idx + nx) - ez_a.unsafe_get(idx)
            let dey_dz = ey_a.unsafe_get(idx + nxy) - ey_a.unsafe_get(idx)
            hx_a.unsafe_set(idx, hx_a.unsafe_get(idx) - cf * (dez_dy - dey_dz))
          }
          if x + 1 < nx && z + 1 < nz {
            let dex_dz = ex_a.unsafe_get(idx + nxy) - ex_a.unsafe_get(idx)
            let dez_dx = ez_a.unsafe_get(idx + 1) - ez_a.unsafe_get(idx)
            hy_a.unsafe_set(idx, hy_a.unsafe_get(idx) - cf * (dex_dz - dez_dx))
          }
          if x + 1 < nx && y + 1 < ny {
            let dey_dx = ey_a.unsafe_get(idx + 1) - ey_a.unsafe_get(idx)
            let dex_dy = ex_a.unsafe_get(idx + nx) - ex_a.unsafe_get(idx)
            hz_a.unsafe_set(idx, hz_a.unsafe_get(idx) - cf * (dey_dx - dex_dy))
          }
        }
      }
    }
    let sval = if src_amp != 0.0 {
      Float::from_double(
        src_amp * @math.sin(2.0 * @math.PI * src_freq * s.to_double() * dt),
      )
    } else {
      zero
    }
    for z = 0; z < nz; z = z + 1 {
      let pz = z * nxy
      for y = 0; y < ny; y = y + 1 {
        let ry = pz + y * nx
        for x = 0; x < nx; x = x + 1 {
          let idx = ry + x
          if x == 0 ||
            y == 0 ||
            z == 0 ||
            x + 1 == nx ||
            y + 1 == ny ||
            z + 1 == nz {
            ex_a.unsafe_set(idx, zero)
            ey_a.unsafe_set(idx, zero)
            ez_a.unsafe_set(idx, zero)
          } else {
            ex_a.unsafe_set(
              idx,
              ex_a.unsafe_get(idx) +
              cf *
              (
                (hz_a.unsafe_get(idx) - hz_a.unsafe_get(idx - nx)) -
                (hy_a.unsafe_get(idx) - hy_a.unsafe_get(idx - nxy))
              ),
            )
            ey_a.unsafe_set(
              idx,
              ey_a.unsafe_get(idx) +
              cf *
              (
                (hx_a.unsafe_get(idx) - hx_a.unsafe_get(idx - nxy)) -
                (hz_a.unsafe_get(idx) - hz_a.unsafe_get(idx - 1))
              ),
            )
            let mut ez_v = ez_a.unsafe_get(idx) +
              cf *
              (
                (hy_a.unsafe_get(idx) - hy_a.unsafe_get(idx - 1)) -
                (hx_a.unsafe_get(idx) - hx_a.unsafe_get(idx - nx))
              )
            if x == src_x && y == src_y && z == src_z {
              ez_v = ez_v + sval
            }
            ez_a.unsafe_set(idx, ez_v)
          }
        }
      }
    }
  }
  (
    GpuBuffer::from_fixed_floats(ctx, ex_a, n),
    GpuBuffer::from_fixed_floats(ctx, ey_a, n),
    GpuBuffer::from_fixed_floats(ctx, ez_a, n),
    GpuBuffer::from_fixed_floats(ctx, hx_a, n),
    GpuBuffer::from_fixed_floats(ctx, hy_a, n),
    GpuBuffer::from_fixed_floats(ctx, hz_a, n),
  )
}
