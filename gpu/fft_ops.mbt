///|
/// Domain 3: GPU-accelerated Batched 1D, 2D, and 3D Complex `f32` FFT.
///
/// Complex arrays are stored as interleaved `[re_0, im_0, re_1, im_1, ...]` in `GpuBuffer`
/// (length `2 * total_complex_elements`). Uses auto-sorting Stockham radix-2 stages on WebGPU
/// and pure CPU Stockham/Cooley-Tukey on fallback targets.

///|
fn is_power_of_two(n : Int) -> Bool {
  n > 0 && (n & (n - 1)) == 0
}

///|
fn log2_pow2(n : Int) -> Int {
  let mut k = 0
  let mut v = n
  while v > 1 {
    v = v >> 1
    k += 1
  }
  k
}

///|
/// Pure CPU Stockham 1D batched radix-2 FFT on interleaved `f32` complex buffers.
fn fft1d_batch_cpu_f32(
  src_in : FixedArray[Float],
  batch : Int,
  n : Int,
  inverse : Bool,
) -> FixedArray[Float] {
  let total_f = batch * n * 2
  let mut src = FixedArray::makei(total_f, fn(i) { src_in.unsafe_get(i) })
  if n <= 1 {
    return src
  }
  let mut dst = FixedArray::make(total_f, Float::from_int(0))
  let stages = log2_pow2(n)
  let half_n = n >> 1
  let sign = if inverse { 1.0 } else { -1.0 }
  for s = 0; s < stages; s = s + 1 {
    let m = 1 << s
    let two_m = m << 1
    let tw_re = FixedArray::make(m, Float::from_int(0))
    let tw_im = FixedArray::make(m, Float::from_int(0))
    let step = sign * @math.PI / m.to_double()
    for j = 0; j < m; j = j + 1 {
      let ang = step * j.to_double()
      tw_re.unsafe_set(j, Float::from_double(@math.cos(ang)))
      tw_im.unsafe_set(j, Float::from_double(@math.sin(ang)))
    }
    let groups = half_n / m
    for b = 0; b < batch; b = b + 1 {
      let in_base = b * n
      for g = 0; g < groups; g = g + 1 {
        let gm = g * m
        let g2m = g * two_m
        for j = 0; j < m; j = j + 1 {
          let i0 = (in_base + gm + j) * 2
          let i1 = (in_base + gm + j + half_n) * 2
          let a_re = src.unsafe_get(i0)
          let a_im = src.unsafe_get(i0 + 1)
          let b_re = src.unsafe_get(i1)
          let b_im = src.unsafe_get(i1 + 1)
          let wr = tw_re.unsafe_get(j)
          let wi = tw_im.unsafe_get(j)
          let t_re = wr * b_re - wi * b_im
          let t_im = wr * b_im + wi * b_re
          let o0 = (in_base + g2m + j) * 2
          let o1 = (in_base + g2m + j + m) * 2
          dst.unsafe_set(o0, a_re + t_re)
          dst.unsafe_set(o0 + 1, a_im + t_im)
          dst.unsafe_set(o1, a_re - t_re)
          dst.unsafe_set(o1 + 1, a_im - t_im)
        }
      }
    }
    let tmp = src
    src = dst
    dst = tmp
  }
  if inverse {
    let inv_n = Float::from_double(1.0 / n.to_double())
    for i = 0; i < total_f; i = i + 1 {
      src.unsafe_set(i, src.unsafe_get(i) * inv_n)
    }
  }
  src
}

///|
/// Batched 1D Complex FFT of `batch_size` signals, each of power-of-2 length `n`.
/// Input `data` is interleaved `[re, im]` of length `2 * batch_size * n`.
pub fn fft1d_batch(
  ctx : GpuContext,
  data : GpuBuffer,
  batch_size : Int,
  n : Int,
  inverse? : Bool = false,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::fft1d_batch")
  if batch_size <= 0 || !is_power_of_two(n) {
    raise @numeric.InvalidInput(
      "gpu::fft1d_batch: batch_size must be > 0 and n (\{n}) must be a power of 2",
    )
  }
  let bn = checked_mul(batch_size, n, "gpu::fft1d_batch")
  let expected = checked_mul(bn, 2, "gpu::fft1d_batch")
  if data.length() != expected {
    raise @numeric.InvalidDimension(
      "gpu::fft1d_batch: expected \{expected} floats, got \{data.length()}",
    )
  }
  if n == 1 {
    return data.clone(ctx)
  }
  if ctx.is_gpu_available() && data.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_FFT1D_STOCKHAM_STAGE)
    let stages = log2_pow2(n)
    let half_n = n >> 1
    let sign = if inverse { 1.0 } else { -1.0 }
    // Precompute f64-derived f32 twiddle table [cos, sin] for 0..half_n-1
    let tw_arr = FixedArray::make(n, Float::from_int(0))
    let step_ang = sign * @math.PI / half_n.to_double()
    for t = 0; t < half_n; t = t + 1 {
      let ang = step_ang * t.to_double()
      tw_arr.unsafe_set(t * 2, Float::from_double(@math.cos(ang)))
      tw_arr.unsafe_set(t * 2 + 1, Float::from_double(@math.sin(ang)))
    }
    let tw_buf = GpuBuffer::from_fixed_floats(ctx, tw_arr, n)
    defer tw_buf.destroy()
    let b0 = data.clone(ctx)
    errdefer b0.destroy()
    let b1 = GpuBuffer::alloc_output(ctx, expected)
    errdefer b1.destroy()
    let mut cur = b0
    let mut nxt = b1
    let wg = ceil_div(batch_size * half_n, 64)
    for s = 0; s < stages; s = s + 1 {
      let half_m = 1 << s
      let u = make_uniform(ctx, [
        n.reinterpret_as_uint(),
        batch_size.reinterpret_as_uint(),
        half_m.reinterpret_as_uint(),
        0U,
      ])
      defer u.destroy()
      ctx.dispatch_1d(kern, [cur, nxt, u, tw_buf], wg)
      let tmp = cur
      cur = nxt
      nxt = tmp
    }
    if inverse {
      let k_scale = ctx.compile_wgsl(WGSL_UNARY_OP)
      let u = make_uniform(ctx, [
        expected.reinterpret_as_uint(),
        5U,
        f64_bits(1.0 / n.to_double()),
        0U,
      ])
      defer u.destroy()
      ctx.dispatch_1d(k_scale, [cur, nxt, u], ceil_div(expected, 64))
      cur.destroy()
      return nxt
    }
    nxt.destroy()
    return cur
  }
  data.sync_to_host()
  let res = fft1d_batch_cpu_f32(data.host_f32, batch_size, n, inverse)
  GpuBuffer::from_fixed_floats(ctx, res, expected)
}

///|
fn transpose_complex_batch(
  ctx : GpuContext,
  data : GpuBuffer,
  batch : Int,
  rows : Int,
  cols : Int,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::transpose_complex_batch")
  let rc = checked_mul(rows, cols, "gpu::transpose_complex_batch")
  let brc = checked_mul(batch, rc, "gpu::transpose_complex_batch")
  let total = checked_mul(brc, 2, "gpu::transpose_complex_batch")
  let out = GpuBuffer::alloc_output(ctx, total)
  errdefer out.destroy()
  if ctx.is_gpu_available() && data.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_TRANSPOSE_COMPLEX2D)
    let u = make_uniform(ctx, [
      batch.reinterpret_as_uint(),
      rows.reinterpret_as_uint(),
      cols.reinterpret_as_uint(),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch(
      kern,
      [data, out, u],
      ceil_div(cols, 16),
      workgroups_y=ceil_div(rows, 16),
      workgroups_z=batch,
    )
    return out
  }
  data.sync_to_host()
  let src = data.host_f32
  let dst = out.host_f32
  let plane = rc
  for b = 0; b < batch; b = b + 1 {
    let bo = b * plane
    for r = 0; r < rows; r = r + 1 {
      for c = 0; c < cols; c = c + 1 {
        let si = (bo + r * cols + c) * 2
        let di = (bo + c * rows + r) * 2
        dst.unsafe_set(di, src.unsafe_get(si))
        dst.unsafe_set(di + 1, src.unsafe_get(si + 1))
      }
    }
  }
  out.finish_cpu_write()
  out
}

///|
/// 2D Complex FFT on an `nx x ny` power-of-2 grid (interleaved `[re, im]`, length `2 * nx * ny`).
/// Executes row-FFT → GPU transpose → column-FFT → GPU transpose entirely on GPU.
pub fn fft2d(
  ctx : GpuContext,
  data : GpuBuffer,
  nx : Int,
  ny : Int,
  inverse? : Bool = false,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::fft2d")
  if !is_power_of_two(nx) || !is_power_of_two(ny) {
    raise @numeric.InvalidInput("gpu::fft2d: nx and ny must be powers of 2")
  }
  let nxy = checked_mul(nx, ny, "gpu::fft2d")
  let expected = checked_mul(nxy, 2, "gpu::fft2d")
  if data.length() != expected {
    raise @numeric.InvalidDimension("gpu::fft2d: buffer length mismatch")
  }
  let row_fft = fft1d_batch(ctx, data, nx, ny, inverse~)
  defer row_fft.destroy()
  let t1 = transpose_complex_batch(ctx, row_fft, 1, nx, ny)
  defer t1.destroy()
  let col_fft = fft1d_batch(ctx, t1, ny, nx, inverse~)
  defer col_fft.destroy()
  transpose_complex_batch(ctx, col_fft, 1, ny, nx)
}

///|
/// 3D Complex FFT on an `nx x ny x nz` power-of-2 grid (e.g. DFT electron density grids).
/// Input `data` is interleaved `[re, im]` of length `2 * nx * ny * nz`.
pub fn fft3d(
  ctx : GpuContext,
  data : GpuBuffer,
  nx : Int,
  ny : Int,
  nz : Int,
  inverse? : Bool = false,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::fft3d")
  if !is_power_of_two(nx) || !is_power_of_two(ny) || !is_power_of_two(nz) {
    raise @numeric.InvalidInput(
      "gpu::fft3d: nx, ny, nz must all be powers of 2",
    )
  }
  let nxy = checked_mul(nx, ny, "gpu::fft3d")
  let nxyz = checked_mul(nxy, nz, "gpu::fft3d")
  let expected = checked_mul(nxyz, 2, "gpu::fft3d")
  if data.length() != expected {
    raise @numeric.InvalidDimension("gpu::fft3d: buffer length mismatch")
  }
  let nyz = ny * nz
  // 1. FFT along Z (last axis, batch = nx * ny)
  let fz = fft1d_batch(ctx, data, nxy, nz, inverse~)
  defer fz.destroy()
  // 2. Transpose [nx, ny, nz] -> [nx, nz, ny] and FFT along Y
  let ty1 = transpose_complex_batch(ctx, fz, nx, ny, nz)
  defer ty1.destroy()
  let fy = fft1d_batch(ctx, ty1, nx * nz, ny, inverse~)
  defer fy.destroy()
  // 3. Transpose [nx, nz, ny] -> [nx, ny, nz], then [nx, ny*nz] -> [ny*nz, nx] and FFT along X
  let ty2 = transpose_complex_batch(ctx, fy, nx, nz, ny)
  defer ty2.destroy()
  let tx1 = transpose_complex_batch(ctx, ty2, 1, nx, nyz)
  defer tx1.destroy()
  let fx = fft1d_batch(ctx, tx1, nyz, nx, inverse~)
  defer fx.destroy()
  transpose_complex_batch(ctx, fx, 1, nyz, nx)
}
