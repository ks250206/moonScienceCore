///|
/// Double-Float (`vec2<f32>` Dekker/Knuth hi+lo) Emulated High-Precision GPU Compute.
///
/// Achieves ~14 decimal digits (~48-bit mantissa) of precision on standard WebGPU 1.0
/// (`f32`-only) devices without requiring the `shader-f64` extension, by splitting each
/// `Double` into a non-overlapping `(hi, lo)` pair of IEEE-754 `f32` buffers and executing
/// Knuth `TwoSum` + Dekker/Veltkamp 12-bit splitting `TwoProd` with runtime-opaque masking
/// (prevents NIR/LLVM fast-math contraction; valid for magnitudes up to ~`2^115`).

///|
/// Splits a `Double` into `(hi, lo)` `Float` components such that `hi + lo ≈ x` to ~14 digits.
fn split_double_to_df(x : Double) -> (Float, Float) {
  let hi = Float::from_double(x)
  let lo = Float::from_double(x - hi.to_double())
  (hi, lo)
}

///|
/// GPU-resident emulated double-precision (`hi + lo` `f32` pair) buffer.
pub struct GpuDoubleFloatBuffer {
  priv hi : GpuBuffer
  priv lo : GpuBuffer
}

///|
/// Uploads an `Array[Double]` as a GPU-resident double-float (`hi + lo`) pair.
pub fn GpuDoubleFloatBuffer::from_doubles(
  ctx : GpuContext,
  data : Array[Double],
) -> GpuDoubleFloatBuffer raise @numeric.NumericError {
  let n = data.length()
  let hi_arr = FixedArray::make(if n == 0 { 1 } else { n }, Float::from_int(0))
  let lo_arr = FixedArray::make(if n == 0 { 1 } else { n }, Float::from_int(0))
  for i = 0; i < n; i = i + 1 {
    let (h, l) = split_double_to_df(data.unsafe_get(i))
    hi_arr.unsafe_set(i, h)
    lo_arr.unsafe_set(i, l)
  }
  let hi = GpuBuffer::from_fixed_floats(ctx, hi_arr, n)
  errdefer hi.destroy()
  let lo = GpuBuffer::from_fixed_floats(ctx, lo_arr, n)
  { hi, lo }
}

///|
/// Allocates an uninitialized output double-float buffer of length `len`.
fn GpuDoubleFloatBuffer::alloc_output(
  ctx : GpuContext,
  len : Int,
) -> GpuDoubleFloatBuffer raise @numeric.NumericError {
  let hi = GpuBuffer::alloc_output(ctx, len)
  errdefer hi.destroy()
  let lo = GpuBuffer::alloc_output(ctx, len)
  { hi, lo }
}

///|
/// Returns the element count of this double-float buffer.
pub fn GpuDoubleFloatBuffer::length(self : GpuDoubleFloatBuffer) -> Int {
  self.hi.length()
}

///|
/// Returns whether both backing buffers reside on GPU.
pub fn GpuDoubleFloatBuffer::is_on_gpu(self : GpuDoubleFloatBuffer) -> Bool {
  self.hi.is_on_gpu() && self.lo.is_on_gpu()
}

///|
/// Downloads and reconstructs `hi + lo` as `Array[Double]` (~14-digit accuracy).
pub fn GpuDoubleFloatBuffer::to_doubles(
  self : GpuDoubleFloatBuffer,
) -> Array[Double] raise @numeric.NumericError {
  self.hi.check_alive("GpuDoubleFloatBuffer::to_doubles(hi)")
  self.lo.check_alive("GpuDoubleFloatBuffer::to_doubles(lo)")
  self.hi.sync_to_host()
  self.lo.sync_to_host()
  let n = self.hi.length()
  Array::makei(n, fn(i) {
    self.hi.host_f32.unsafe_get(i).to_double() +
    self.lo.host_f32.unsafe_get(i).to_double()
  })
}

///|
/// Clones this double-float buffer on GPU (or CPU fallback).
pub fn GpuDoubleFloatBuffer::clone(
  self : GpuDoubleFloatBuffer,
  ctx : GpuContext,
) -> GpuDoubleFloatBuffer raise @numeric.NumericError {
  let hi = self.hi.clone(ctx)
  errdefer hi.destroy()
  let lo = self.lo.clone(ctx)
  { hi, lo }
}

///|
/// Destroys both backing GPU buffers.
pub fn GpuDoubleFloatBuffer::destroy(self : GpuDoubleFloatBuffer) -> Unit {
  self.hi.destroy()
  self.lo.destroy()
}

///|
/// Double-float AXPY `out = alpha * a + b` (~14-digit precision on WebGPU `f32`).
pub fn df_axpy(
  ctx : GpuContext,
  alpha : Double,
  a : GpuDoubleFloatBuffer,
  b : GpuDoubleFloatBuffer,
) -> GpuDoubleFloatBuffer raise @numeric.NumericError {
  a.hi.check_alive("gpu::df_axpy(a)")
  a.lo.check_alive("gpu::df_axpy(a)")
  b.hi.check_alive("gpu::df_axpy(b)")
  b.lo.check_alive("gpu::df_axpy(b)")
  let n = a.length()
  if b.length() != n {
    raise @numeric.InvalidDimension(
      "gpu::df_axpy: length mismatch (\{n} != \{b.length()})",
    )
  }
  let out = GpuDoubleFloatBuffer::alloc_output(ctx, n)
  errdefer out.destroy()
  if n == 0 {
    return out
  }
  if ctx.is_gpu_available() && a.is_on_gpu() && b.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_DF_AXPY)
    let (a_hi, a_lo) = split_double_to_df(alpha)
    let u = make_uniform(ctx, [
      n.reinterpret_as_uint(),
      f32_bits(a_hi),
      f32_bits(a_lo),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(
      kern,
      [a.hi, a.lo, b.hi, b.lo, out.hi, out.lo, u],
      ceil_div(n, 64),
    )
    return out
  }
  a.hi.sync_to_host()
  a.lo.sync_to_host()
  b.hi.sync_to_host()
  b.lo.sync_to_host()
  for i = 0; i < n; i = i + 1 {
    let av = a.hi.host_f32.unsafe_get(i).to_double() +
      a.lo.host_f32.unsafe_get(i).to_double()
    let bv = b.hi.host_f32.unsafe_get(i).to_double() +
      b.lo.host_f32.unsafe_get(i).to_double()
    let (oh, ol) = split_double_to_df(alpha * av + bv)
    out.hi.host_f32.unsafe_set(i, oh)
    out.lo.host_f32.unsafe_set(i, ol)
  }
  out.hi.finish_cpu_write()
  out.lo.finish_cpu_write()
  out
}

///|
/// Double-float Matrix Multiplication `C[m, n] = A[m, k] * B[k, n]` (~14-digit precision on WebGPU `f32`).
pub fn df_matmul(
  ctx : GpuContext,
  a : GpuDoubleFloatBuffer,
  b : GpuDoubleFloatBuffer,
  m : Int,
  n : Int,
  k : Int,
) -> GpuDoubleFloatBuffer raise @numeric.NumericError {
  a.hi.check_alive("gpu::df_matmul(a)")
  a.lo.check_alive("gpu::df_matmul(a)")
  b.hi.check_alive("gpu::df_matmul(b)")
  b.lo.check_alive("gpu::df_matmul(b)")
  if m <= 0 || n <= 0 || k <= 0 {
    raise @numeric.InvalidDimension("gpu::df_matmul: dimensions must be > 0")
  }
  let mk = checked_mul(m, k, "gpu::df_matmul")
  let kn = checked_mul(k, n, "gpu::df_matmul")
  let mn = checked_mul(m, n, "gpu::df_matmul")
  if a.length() != mk || b.length() != kn {
    raise @numeric.InvalidDimension("gpu::df_matmul: buffer size mismatch")
  }
  let out = GpuDoubleFloatBuffer::alloc_output(ctx, mn)
  errdefer out.destroy()
  if ctx.is_gpu_available() && a.is_on_gpu() && b.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_DF_MATMUL)
    let u = make_uniform(ctx, [
      m.reinterpret_as_uint(),
      n.reinterpret_as_uint(),
      k.reinterpret_as_uint(),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch(
      kern,
      [a.hi, a.lo, b.hi, b.lo, out.hi, out.lo, u],
      ceil_div(n, 16),
      workgroups_y=ceil_div(m, 16),
    )
    return out
  }
  a.hi.sync_to_host()
  a.lo.sync_to_host()
  b.hi.sync_to_host()
  b.lo.sync_to_host()
  let a_d = FixedArray::makei(mk, fn(i) {
    a.hi.host_f32.unsafe_get(i).to_double() +
    a.lo.host_f32.unsafe_get(i).to_double()
  })
  let b_d = FixedArray::makei(kn, fn(i) {
    b.hi.host_f32.unsafe_get(i).to_double() +
    b.lo.host_f32.unsafe_get(i).to_double()
  })
  for i = 0; i < m; i = i + 1 {
    let ro = i * k
    let co = i * n
    for j = 0; j < n; j = j + 1 {
      let mut acc = 0.0
      for p = 0; p < k; p = p + 1 {
        acc += a_d.unsafe_get(ro + p) * b_d.unsafe_get(p * n + j)
      }
      let (oh, ol) = split_double_to_df(acc)
      out.hi.host_f32.unsafe_set(co + j, oh)
      out.lo.host_f32.unsafe_set(co + j, ol)
    }
  }
  out.hi.finish_cpu_write()
  out.lo.finish_cpu_write()
  out
}

///|
/// Double-float 2D explicit Heat diffusion `u_new = u + r * lap(u)` for `steps` steps
/// achieving ~13-14 digit accuracy on pure WebGPU `f32` hardware (batched into one submission).
pub fn df_heat2d_steps(
  ctx : GpuContext,
  initial : GpuDoubleFloatBuffer,
  nx : Int,
  ny : Int,
  alpha_dt_dx2 : Double,
  steps : Int,
  bc? : BoundaryCondition = Neumann,
) -> GpuDoubleFloatBuffer raise @numeric.NumericError {
  initial.hi.check_alive("gpu::df_heat2d_steps")
  initial.lo.check_alive("gpu::df_heat2d_steps")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidDimension("gpu::df_heat2d_steps: grid size mismatch")
  }
  let n = checked_mul(nx, ny, "gpu::df_heat2d_steps")
  if initial.length() != n {
    raise @numeric.InvalidDimension("gpu::df_heat2d_steps: grid size mismatch")
  }
  if steps < 0 {
    raise @numeric.InvalidInput("gpu::df_heat2d_steps: negative steps")
  }
  let (bc_code, dir_val) = bc_to_code_val(bc)
  if steps == 0 {
    return initial.clone(ctx)
  }
  if ctx.is_gpu_available() && initial.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_DF_HEAT2D_STEP)
    let b0 = initial.clone(ctx)
    errdefer b0.destroy()
    let b1 = GpuDoubleFloatBuffer::alloc_output(ctx, n)
    errdefer b1.destroy()
    let (r_hi, r_lo) = split_double_to_df(alpha_dt_dx2)
    let (d_hi, d_lo) = split_double_to_df(dir_val)
    let u = make_uniform(ctx, [
      nx.reinterpret_as_uint(),
      ny.reinterpret_as_uint(),
      f32_bits(r_hi),
      f32_bits(r_lo),
      bc_code,
      f32_bits(d_hi),
      f32_bits(d_lo),
      0U,
    ])
    defer u.destroy()
    let mut cur = b0
    let mut nxt = b1
    let gx = ceil_div(nx, 16)
    let gy = ceil_div(ny, 16)
    ctx.with_batch(() => {
      for _s = 0; _s < steps; _s = _s + 1 {
        ctx.dispatch(
          kern,
          [cur.hi, cur.lo, nxt.hi, nxt.lo, u],
          gx,
          workgroups_y=gy,
        )
        let tmp = cur
        cur = nxt
        nxt = tmp
      }
    })
    nxt.destroy()
    return cur
  }
  let vals = initial.to_doubles()
  let mut src = FixedArray::makei(n, fn(i) { vals.unsafe_get(i) })
  let mut dst = FixedArray::make(n, 0.0)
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
          dst.unsafe_set(idx, dir_val)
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
            4.0 * c
          dst.unsafe_set(idx, c + alpha_dt_dx2 * lap)
        }
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  GpuDoubleFloatBuffer::from_doubles(
    ctx,
    Array::makei(n, fn(i) { src.unsafe_get(i) }),
  )
}
