///|
/// Domain 3: GPU-accelerated Batched 1D, 2D, and 3D Complex & Real `f32` FFT
/// supporting arbitrary lengths `n >= 1` (power-of-2 Stockham radix-2 + Bluestein chirp-z).
///
/// Complex arrays are stored as interleaved `[re_0, im_0, re_1, im_1, ...]` in `GpuBuffer`
/// (length `2 * total_complex_elements`). All stages execute inside a single WebGPU command batch.

///|
fn is_power_of_two(n : Int) -> Bool {
  n > 0 && (n & (n - 1)) == 0
}

///|
fn next_power_of_two(n : Int) -> Int {
  let mut p = 1
  while p < n {
    p = p << 1
  }
  p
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
/// Pure CPU Stockham 1D batched radix-2 FFT on interleaved `f32` complex buffers (`n` power of 2).
fn fft1d_batch_pow2_cpu_f32(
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
/// Builds Bluestein chirp `w[k] = exp(sign * i * pi * k^2 / n)` (length `2*n`)
/// and zero-padded cyclic kernel `b` (length `2*m`, where `m = next_pow2(2*n - 1)`).
fn build_bluestein_tables(
  n : Int,
  m : Int,
  inverse : Bool,
) -> (FixedArray[Float], FixedArray[Float]) {
  let sign = if inverse { 1.0 } else { -1.0 }
  let chirp = FixedArray::make(n * 2, Float::from_int(0))
  let kern = FixedArray::make(m * 2, Float::from_int(0))
  let two_n = (2 * n).to_int64()
  let n_f = n.to_double()
  for k = 0; k < n; k = k + 1 {
    let k64 = k.to_int64()
    let k2 = (k64 * k64) % two_n
    let ang = sign * @math.PI * k2.to_double() / n_f
    let cr = Float::from_double(@math.cos(ang))
    let ci = Float::from_double(@math.sin(ang))
    chirp.unsafe_set(k * 2, cr)
    chirp.unsafe_set(k * 2 + 1, ci)
    if k == 0 {
      kern.unsafe_set(0, Float::from_int(1))
      kern.unsafe_set(1, Float::from_int(0))
    } else {
      let neg_ci = -ci
      kern.unsafe_set(k * 2, cr)
      kern.unsafe_set(k * 2 + 1, neg_ci)
      let mk = (m - k) * 2
      kern.unsafe_set(mk, cr)
      kern.unsafe_set(mk + 1, neg_ci)
    }
  }
  let kern_fft = fft1d_batch_pow2_cpu_f32(kern, 1, m, false)
  (chirp, kern_fft)
}

///|
/// Pure CPU Bluestein arbitrary-length batched 1D FFT on interleaved `f32` complex buffers.
fn fft1d_batch_bluestein_cpu_f32(
  src_in : FixedArray[Float],
  batch : Int,
  n : Int,
  inverse : Bool,
) -> FixedArray[Float] {
  let m = next_power_of_two(2 * n - 1)
  let (chirp, kern_fft) = build_bluestein_tables(n, m, inverse)
  let padded = FixedArray::make(batch * m * 2, Float::from_int(0))
  for b = 0; b < batch; b = b + 1 {
    let sb = b * n
    let db = b * m
    for k = 0; k < n; k = k + 1 {
      let si = (sb + k) * 2
      let di = (db + k) * 2
      let sr = src_in.unsafe_get(si)
      let sim = src_in.unsafe_get(si + 1)
      let cr = chirp.unsafe_get(k * 2)
      let cim = chirp.unsafe_get(k * 2 + 1)
      padded.unsafe_set(di, sr * cr - sim * cim)
      padded.unsafe_set(di + 1, sr * cim + sim * cr)
    }
  }
  let fa = fft1d_batch_pow2_cpu_f32(padded, batch, m, false)
  for b = 0; b < batch; b = b + 1 {
    let base = b * m
    for k = 0; k < m; k = k + 1 {
      let idx = (base + k) * 2
      let ar = fa.unsafe_get(idx)
      let aim = fa.unsafe_get(idx + 1)
      let br = kern_fft.unsafe_get(k * 2)
      let bim = kern_fft.unsafe_get(k * 2 + 1)
      fa.unsafe_set(idx, ar * br - aim * bim)
      fa.unsafe_set(idx + 1, ar * bim + aim * br)
    }
  }
  let conv = fft1d_batch_pow2_cpu_f32(fa, batch, m, true)
  let out = FixedArray::make(batch * n * 2, Float::from_int(0))
  let sc = if inverse {
    Float::from_double(1.0 / n.to_double())
  } else {
    Float::from_int(1)
  }
  for b = 0; b < batch; b = b + 1 {
    let sb = b * m
    let db = b * n
    for k = 0; k < n; k = k + 1 {
      let si = (sb + k) * 2
      let di = (db + k) * 2
      let sr = conv.unsafe_get(si)
      let sim = conv.unsafe_get(si + 1)
      let cr = chirp.unsafe_get(k * 2)
      let cim = chirp.unsafe_get(k * 2 + 1)
      out.unsafe_set(di, sc * (sr * cr - sim * cim))
      out.unsafe_set(di + 1, sc * (sr * cim + sim * cr))
    }
  }
  out
}

///|
/// Power-of-2 GPU Stockham FFT helper (executes inside caller's or its own batch).
fn fft1d_batch_pow2_gpu(
  ctx : GpuContext,
  data : GpuBuffer,
  batch_size : Int,
  n : Int,
  inverse : Bool,
) -> GpuBuffer raise @numeric.NumericError {
  let expected = batch_size * n * 2
  let kern = ctx.compile_wgsl(WGSL_FFT1D_STOCKHAM_STAGE)
  let stages = log2_pow2(n)
  let half_n = n >> 1
  let sign = if inverse { 1.0 } else { -1.0 }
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
  ctx.with_batch(() => {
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
      let tmp = cur
      cur = nxt
      nxt = tmp
    }
  })
  nxt.destroy()
  cur
}

///|
/// Batched 1D Complex FFT of `batch_size` signals of arbitrary positive length `n >= 1`.
/// Uses auto-sorting Stockham radix-2 for powers of 2 and Bluestein chirp-z convolution
/// for arbitrary non-power-of-2 lengths. Input `data` is interleaved `[re, im]` of length `2 * batch_size * n`.
pub fn fft1d_batch(
  ctx : GpuContext,
  data : GpuBuffer,
  batch_size : Int,
  n : Int,
  inverse? : Bool = false,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::fft1d_batch")
  if batch_size <= 0 || n <= 0 {
    raise @numeric.InvalidInput(
      "gpu::fft1d_batch: batch_size (\{batch_size}) and n (\{n}) must be positive",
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
  if is_power_of_two(n) {
    if ctx.is_gpu_available() && data.is_on_gpu() {
      return fft1d_batch_pow2_gpu(ctx, data, batch_size, n, inverse)
    }
    data.sync_to_host()
    let res = fft1d_batch_pow2_cpu_f32(data.host_f32, batch_size, n, inverse)
    return GpuBuffer::from_fixed_floats(ctx, res, expected)
  }
  // Arbitrary length via Bluestein chirp-z
  let m = next_power_of_two(2 * n - 1)
  let _ = checked_mul(checked_mul(batch_size, m, "gpu::fft1d_batch"), 2, "gpu::fft1d_batch")
  if ctx.is_gpu_available() && data.is_on_gpu() {
    let (chirp_arr, kern_fft_arr) = build_bluestein_tables(n, m, inverse)
    let chirp_buf = GpuBuffer::from_fixed_floats(ctx, chirp_arr, n * 2)
    defer chirp_buf.destroy()
    let kern_buf = GpuBuffer::from_fixed_floats(ctx, kern_fft_arr, m * 2)
    defer kern_buf.destroy()
    let padded = GpuBuffer::alloc_output(ctx, batch_size * m * 2)
    defer padded.destroy()
    let prod = GpuBuffer::alloc_output(ctx, batch_size * m * 2)
    defer prod.destroy()
    let out = GpuBuffer::alloc_output(ctx, expected)
    errdefer out.destroy()
    let k_pad = ctx.compile_wgsl(WGSL_BLUESTEIN_PAD_EXTRACT)
    let k_mul = ctx.compile_wgsl(WGSL_COMPLEX_MUL)
    ctx.with_batch(() => {
      let u_pad = make_uniform(ctx, [
        batch_size.reinterpret_as_uint(),
        n.reinterpret_as_uint(),
        m.reinterpret_as_uint(),
        0U,
        f64_bits(1.0),
        0U,
        0U,
        0U,
      ])
      defer u_pad.destroy()
      ctx.dispatch_1d(
        k_pad,
        [data, chirp_buf, padded, u_pad],
        ceil_div(batch_size * m, 64),
      )
      let fa = fft1d_batch_pow2_gpu(ctx, padded, batch_size, m, false)
      defer fa.destroy()
      let u_mul = make_uniform(ctx, [
        batch_size.reinterpret_as_uint(),
        m.reinterpret_as_uint(),
        2U,
        f64_bits(1.0),
      ])
      defer u_mul.destroy()
      ctx.dispatch_1d(
        k_mul,
        [fa, kern_buf, prod, u_mul],
        ceil_div(batch_size * m, 64),
      )
      let conv = fft1d_batch_pow2_gpu(ctx, prod, batch_size, m, true)
      defer conv.destroy()
      let sc = if inverse { 1.0 / n.to_double() } else { 1.0 }
      let u_ext = make_uniform(ctx, [
        batch_size.reinterpret_as_uint(),
        n.reinterpret_as_uint(),
        m.reinterpret_as_uint(),
        1U,
        f64_bits(sc),
        0U,
        0U,
        0U,
      ])
      defer u_ext.destroy()
      ctx.dispatch_1d(
        k_pad,
        [conv, chirp_buf, out, u_ext],
        ceil_div(batch_size * n, 64),
      )
    })
    return out
  }
  data.sync_to_host()
  let res = fft1d_batch_bluestein_cpu_f32(data.host_f32, batch_size, n, inverse)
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
/// 2D Complex FFT on an `nx x ny` grid of arbitrary positive sizes (interleaved `[re, im]`, length `2 * nx * ny`).
/// Executes row-FFT → GPU transpose → column-FFT → GPU transpose in a single WebGPU command batch.
pub fn fft2d(
  ctx : GpuContext,
  data : GpuBuffer,
  nx : Int,
  ny : Int,
  inverse? : Bool = false,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::fft2d")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidInput("gpu::fft2d: nx and ny must be positive")
  }
  let nxy = checked_mul(nx, ny, "gpu::fft2d")
  let expected = checked_mul(nxy, 2, "gpu::fft2d")
  if data.length() != expected {
    raise @numeric.InvalidDimension("gpu::fft2d: buffer length mismatch")
  }
  ctx.with_batch(() => {
    let row_fft = fft1d_batch(ctx, data, nx, ny, inverse~)
    defer row_fft.destroy()
    let t1 = transpose_complex_batch(ctx, row_fft, 1, nx, ny)
    defer t1.destroy()
    let col_fft = fft1d_batch(ctx, t1, ny, nx, inverse~)
    defer col_fft.destroy()
    transpose_complex_batch(ctx, col_fft, 1, ny, nx)
  })
}

///|
/// 3D Complex FFT on an `nx x ny x nz` grid of arbitrary positive sizes (e.g. DFT electron density grids).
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
  if nx <= 0 || ny <= 0 || nz <= 0 {
    raise @numeric.InvalidInput("gpu::fft3d: nx, ny, nz must all be positive")
  }
  let nxy = checked_mul(nx, ny, "gpu::fft3d")
  let nxyz = checked_mul(nxy, nz, "gpu::fft3d")
  let expected = checked_mul(nxyz, 2, "gpu::fft3d")
  if data.length() != expected {
    raise @numeric.InvalidDimension("gpu::fft3d: buffer length mismatch")
  }
  let nyz = ny * nz
  ctx.with_batch(() => {
    let fz = fft1d_batch(ctx, data, nxy, nz, inverse~)
    defer fz.destroy()
    let ty1 = transpose_complex_batch(ctx, fz, nx, ny, nz)
    defer ty1.destroy()
    let fy = fft1d_batch(ctx, ty1, nx * nz, ny, inverse~)
    defer fy.destroy()
    let ty2 = transpose_complex_batch(ctx, fy, nx, nz, ny)
    defer ty2.destroy()
    let tx1 = transpose_complex_batch(ctx, ty2, 1, nx, nyz)
    defer tx1.destroy()
    let fx = fft1d_batch(ctx, tx1, nyz, nx, inverse~)
    defer fx.destroy()
    transpose_complex_batch(ctx, fx, 1, nyz, nx)
  })
}

///|
/// Batched 1D Real-to-Complex FFT (`rfft`) of `batch_size` real signals of length `n >= 1`.
/// Input `data` has length `batch_size * n` real `f32` values.
/// Output is interleaved Hermitian complex `[re, im]` of length `2 * batch_size * (n / 2 + 1)`.
/// For even `n`, exploits the half-size `n/2` complex FFT optimization (2× fewer FLOPs & memory).
pub fn rfft1d_batch(
  ctx : GpuContext,
  data : GpuBuffer,
  batch_size : Int,
  n : Int,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::rfft1d_batch")
  if batch_size <= 0 || n <= 0 {
    raise @numeric.InvalidInput(
      "gpu::rfft1d_batch: batch_size and n must be positive",
    )
  }
  let bn = checked_mul(batch_size, n, "gpu::rfft1d_batch")
  if data.length() != bn {
    raise @numeric.InvalidDimension(
      "gpu::rfft1d_batch: expected \{bn} floats, got \{data.length()}",
    )
  }
  let out_bins = n / 2 + 1
  let out_len = checked_mul(
    checked_mul(batch_size, out_bins, "gpu::rfft1d_batch"),
    2,
    "gpu::rfft1d_batch",
  )
  if n == 1 {
    data.sync_to_host()
    let out = FixedArray::make(out_len, Float::from_int(0))
    for b = 0; b < batch_size; b = b + 1 {
      out.unsafe_set(b * 2, data.host_f32.unsafe_get(b))
    }
    return GpuBuffer::from_fixed_floats(ctx, out, out_len)
  }
  if n % 2 == 0 {
    let half_n = n / 2
    let tw = FixedArray::make((half_n + 1) * 2, Float::from_int(0))
    let step = -@math.PI / half_n.to_double()
    for k = 0; k <= half_n; k = k + 1 {
      let ang = step * k.to_double()
      tw.unsafe_set(k * 2, Float::from_double(@math.cos(ang)))
      tw.unsafe_set(k * 2 + 1, Float::from_double(@math.sin(ang)))
    }
    if ctx.is_gpu_available() && data.is_on_gpu() {
      let tw_buf = GpuBuffer::from_fixed_floats(ctx, tw, (half_n + 1) * 2)
      defer tw_buf.destroy()
      let out = GpuBuffer::alloc_output(ctx, out_len)
      errdefer out.destroy()
      let k_unp = ctx.compile_wgsl(WGSL_RFFT_UNPACK)
      ctx.with_batch(() => {
        let z = fft1d_batch(ctx, data, batch_size, half_n, inverse=false)
        defer z.destroy()
        let u = make_uniform(ctx, [
          batch_size.reinterpret_as_uint(),
          half_n.reinterpret_as_uint(),
          0U,
          0U,
        ])
        defer u.destroy()
        ctx.dispatch_1d(
          k_unp,
          [z, tw_buf, out, u],
          ceil_div(batch_size * out_bins, 64),
        )
      })
      return out
    }
    data.sync_to_host()
    let z = if is_power_of_two(half_n) {
      fft1d_batch_pow2_cpu_f32(data.host_f32, batch_size, half_n, false)
    } else {
      fft1d_batch_bluestein_cpu_f32(data.host_f32, batch_size, half_n, false)
    }
    let out = FixedArray::make(out_len, Float::from_int(0))
    let half_f = Float::from_double(0.5)
    let zero = Float::from_int(0)
    for b = 0; b < batch_size; b = b + 1 {
      let zb = b * half_n
      let ob = b * out_bins
      let z0r = z.unsafe_get(zb * 2)
      let z0i = z.unsafe_get(zb * 2 + 1)
      out.unsafe_set(ob * 2, z0r + z0i)
      out.unsafe_set(ob * 2 + 1, zero)
      out.unsafe_set((ob + half_n) * 2, z0r - z0i)
      out.unsafe_set((ob + half_n) * 2 + 1, zero)
      for k = 1; k < half_n; k = k + 1 {
        let i1 = (zb + k) * 2
        let i2 = (zb + (half_n - k)) * 2
        let z1r = z.unsafe_get(i1)
        let z1i = z.unsafe_get(i1 + 1)
        let z2r = z.unsafe_get(i2)
        let z2i = z.unsafe_get(i2 + 1)
        let even_r = half_f * (z1r + z2r)
        let even_i = half_f * (z1i - z2i)
        let odd_r = half_f * (z1i + z2i)
        let odd_i = -half_f * (z1r - z2r)
        let wr = tw.unsafe_get(k * 2)
        let wi = tw.unsafe_get(k * 2 + 1)
        let di = (ob + k) * 2
        out.unsafe_set(di, even_r + wr * odd_r - wi * odd_i)
        out.unsafe_set(di + 1, even_i + wr * odd_i + wi * odd_r)
      }
    }
    return GpuBuffer::from_fixed_floats(ctx, out, out_len)
  }
  // Odd n: promote real -> complex and run Bluestein FFT, slicing first out_bins
  data.sync_to_host()
  let cplx = FixedArray::make(bn * 2, Float::from_int(0))
  for i = 0; i < bn; i = i + 1 {
    cplx.unsafe_set(i * 2, data.host_f32.unsafe_get(i))
  }
  let full = fft1d_batch_bluestein_cpu_f32(cplx, batch_size, n, false)
  let out = FixedArray::make(out_len, Float::from_int(0))
  for b = 0; b < batch_size; b = b + 1 {
    let sb = b * n
    let ob = b * out_bins
    for k = 0; k < out_bins; k = k + 1 {
      let si = (sb + k) * 2
      let di = (ob + k) * 2
      out.unsafe_set(di, full.unsafe_get(si))
      out.unsafe_set(di + 1, full.unsafe_get(si + 1))
    }
  }
  GpuBuffer::from_fixed_floats(ctx, out, out_len)
}

///|
/// Batched 1D Complex-to-Real inverse FFT (`irfft`) recovering `batch_size` real signals
/// of length `n >= 1` from Hermitian spectra of length `2 * batch_size * (n / 2 + 1)`.
pub fn irfft1d_batch(
  ctx : GpuContext,
  spec : GpuBuffer,
  batch_size : Int,
  n : Int,
) -> GpuBuffer raise @numeric.NumericError {
  spec.check_alive("gpu::irfft1d_batch")
  if batch_size <= 0 || n <= 0 {
    raise @numeric.InvalidInput(
      "gpu::irfft1d_batch: batch_size and n must be positive",
    )
  }
  let in_bins = n / 2 + 1
  let expected_in = checked_mul(
    checked_mul(batch_size, in_bins, "gpu::irfft1d_batch"),
    2,
    "gpu::irfft1d_batch",
  )
  if spec.length() != expected_in {
    raise @numeric.InvalidDimension(
      "gpu::irfft1d_batch: expected \{expected_in} floats, got \{spec.length()}",
    )
  }
  let out_len = checked_mul(batch_size, n, "gpu::irfft1d_batch")
  if n == 1 {
    spec.sync_to_host()
    let out = FixedArray::make(out_len, Float::from_int(0))
    for b = 0; b < batch_size; b = b + 1 {
      out.unsafe_set(b, spec.host_f32.unsafe_get(b * 2))
    }
    return GpuBuffer::from_fixed_floats(ctx, out, out_len)
  }
  if n % 2 == 0 {
    let half_n = n / 2
    let tw = FixedArray::make((half_n + 1) * 2, Float::from_int(0))
    let step = @math.PI / half_n.to_double()
    for k = 0; k <= half_n; k = k + 1 {
      let ang = step * k.to_double()
      tw.unsafe_set(k * 2, Float::from_double(@math.cos(ang)))
      tw.unsafe_set(k * 2 + 1, Float::from_double(@math.sin(ang)))
    }
    if ctx.is_gpu_available() && spec.is_on_gpu() {
      let tw_buf = GpuBuffer::from_fixed_floats(ctx, tw, (half_n + 1) * 2)
      defer tw_buf.destroy()
      let z_buf = GpuBuffer::alloc_output(ctx, out_len)
      defer z_buf.destroy()
      let k_pack = ctx.compile_wgsl(WGSL_IRFFT_PACK)
      return ctx.with_batch(() => {
        let u = make_uniform(ctx, [
          batch_size.reinterpret_as_uint(),
          half_n.reinterpret_as_uint(),
          0U,
          0U,
        ])
        defer u.destroy()
        ctx.dispatch_1d(
          k_pack,
          [spec, tw_buf, z_buf, u],
          ceil_div(batch_size * half_n, 64),
        )
        fft1d_batch(ctx, z_buf, batch_size, half_n, inverse=true)
      })
    }
    spec.sync_to_host()
    let x = spec.host_f32
    let z = FixedArray::make(out_len, Float::from_int(0))
    let half_f = Float::from_double(0.5)
    for b = 0; b < batch_size; b = b + 1 {
      let xb = b * in_bins
      let zb = b * half_n
      let x0 = x.unsafe_get(xb * 2)
      let xm = x.unsafe_get((xb + half_n) * 2)
      z.unsafe_set(zb * 2, half_f * (x0 + xm))
      z.unsafe_set(zb * 2 + 1, half_f * (x0 - xm))
      for k = 1; k < half_n; k = k + 1 {
        let i1 = (xb + k) * 2
        let i2 = (xb + (half_n - k)) * 2
        let x1r = x.unsafe_get(i1)
        let x1i = x.unsafe_get(i1 + 1)
        let x2r = x.unsafe_get(i2)
        let x2i = x.unsafe_get(i2 + 1)
        let even_r = half_f * (x1r + x2r)
        let even_i = half_f * (x1i - x2i)
        let diff_r = half_f * (x1r - x2r)
        let diff_i = half_f * (x1i + x2i)
        let wr = tw.unsafe_get(k * 2)
        let wi = tw.unsafe_get(k * 2 + 1)
        let rot_r = wr * diff_r - wi * diff_i
        let rot_i = wr * diff_i + wi * diff_r
        let di = (zb + k) * 2
        z.unsafe_set(di, even_r - rot_i)
        z.unsafe_set(di + 1, even_i + rot_r)
      }
    }
    let res = if is_power_of_two(half_n) {
      fft1d_batch_pow2_cpu_f32(z, batch_size, half_n, true)
    } else {
      fft1d_batch_bluestein_cpu_f32(z, batch_size, half_n, true)
    }
    return GpuBuffer::from_fixed_floats(ctx, res, out_len)
  }
  // Odd n: mirror Hermitian spectrum to full length n and run inverse Bluestein FFT
  spec.sync_to_host()
  let full = FixedArray::make(out_len * 2, Float::from_int(0))
  for b = 0; b < batch_size; b = b + 1 {
    let xb = b * in_bins
    let fb = b * n
    for k = 0; k < in_bins; k = k + 1 {
      let si = (xb + k) * 2
      let re = spec.host_f32.unsafe_get(si)
      let im = spec.host_f32.unsafe_get(si + 1)
      let di = (fb + k) * 2
      full.unsafe_set(di, re)
      full.unsafe_set(di + 1, im)
      if k > 0 && k < n - k {
        let mi = (fb + (n - k)) * 2
        full.unsafe_set(mi, re)
        full.unsafe_set(mi + 1, -im)
      }
    }
  }
  let inv = fft1d_batch_bluestein_cpu_f32(full, batch_size, n, true)
  let out = FixedArray::make(out_len, Float::from_int(0))
  for i = 0; i < out_len; i = i + 1 {
    out.unsafe_set(i, inv.unsafe_get(i * 2))
  }
  GpuBuffer::from_fixed_floats(ctx, out, out_len)
}

///|
/// 2D Real-to-Complex FFT on a real `nx x ny` grid (length `nx * ny`).
/// Returns interleaved Hermitian complex spectrum of shape `[nx, ny/2 + 1]` (length `2 * nx * (ny/2 + 1)`).
pub fn rfft2d(
  ctx : GpuContext,
  data : GpuBuffer,
  nx : Int,
  ny : Int,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::rfft2d")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidInput("gpu::rfft2d: nx and ny must be positive")
  }
  let nxy = checked_mul(nx, ny, "gpu::rfft2d")
  if data.length() != nxy {
    raise @numeric.InvalidDimension("gpu::rfft2d: buffer length mismatch")
  }
  let ny_h = ny / 2 + 1
  ctx.with_batch(() => {
    let r_row = rfft1d_batch(ctx, data, nx, ny)
    defer r_row.destroy()
    let t1 = transpose_complex_batch(ctx, r_row, 1, nx, ny_h)
    defer t1.destroy()
    let c_fft = fft1d_batch(ctx, t1, ny_h, nx, inverse=false)
    defer c_fft.destroy()
    transpose_complex_batch(ctx, c_fft, 1, ny_h, nx)
  })
}

///|
/// 2D Complex-to-Real inverse FFT recovering a real `nx x ny` grid from a `[nx, ny/2 + 1]` Hermitian spectrum.
pub fn irfft2d(
  ctx : GpuContext,
  spec : GpuBuffer,
  nx : Int,
  ny : Int,
) -> GpuBuffer raise @numeric.NumericError {
  spec.check_alive("gpu::irfft2d")
  if nx <= 0 || ny <= 0 {
    raise @numeric.InvalidInput("gpu::irfft2d: nx and ny must be positive")
  }
  let ny_h = ny / 2 + 1
  let expected = checked_mul(
    checked_mul(nx, ny_h, "gpu::irfft2d"),
    2,
    "gpu::irfft2d",
  )
  if spec.length() != expected {
    raise @numeric.InvalidDimension("gpu::irfft2d: buffer length mismatch")
  }
  ctx.with_batch(() => {
    let t1 = transpose_complex_batch(ctx, spec, 1, nx, ny_h)
    defer t1.destroy()
    let c_ifft = fft1d_batch(ctx, t1, ny_h, nx, inverse=true)
    defer c_ifft.destroy()
    let t2 = transpose_complex_batch(ctx, c_ifft, 1, ny_h, nx)
    defer t2.destroy()
    irfft1d_batch(ctx, t2, nx, ny)
  })
}

///|
/// 3D Real-to-Complex FFT on a real `nx x ny x nz` volume (length `nx * ny * nz`).
/// Returns interleaved Hermitian complex spectrum of shape `[nx, ny, nz/2 + 1]` (length `2 * nx * ny * (nz/2 + 1)`).
pub fn rfft3d(
  ctx : GpuContext,
  data : GpuBuffer,
  nx : Int,
  ny : Int,
  nz : Int,
) -> GpuBuffer raise @numeric.NumericError {
  data.check_alive("gpu::rfft3d")
  if nx <= 0 || ny <= 0 || nz <= 0 {
    raise @numeric.InvalidInput("gpu::rfft3d: nx, ny, nz must all be positive")
  }
  let nxy = checked_mul(nx, ny, "gpu::rfft3d")
  let nxyz = checked_mul(nxy, nz, "gpu::rfft3d")
  if data.length() != nxyz {
    raise @numeric.InvalidDimension("gpu::rfft3d: buffer length mismatch")
  }
  let nz_h = nz / 2 + 1
  let nyz_h = ny * nz_h
  ctx.with_batch(() => {
    let fz = rfft1d_batch(ctx, data, nxy, nz)
    defer fz.destroy()
    let ty1 = transpose_complex_batch(ctx, fz, nx, ny, nz_h)
    defer ty1.destroy()
    let fy = fft1d_batch(ctx, ty1, nx * nz_h, ny, inverse=false)
    defer fy.destroy()
    let ty2 = transpose_complex_batch(ctx, fy, nx, nz_h, ny)
    defer ty2.destroy()
    let tx1 = transpose_complex_batch(ctx, ty2, 1, nx, nyz_h)
    defer tx1.destroy()
    let fx = fft1d_batch(ctx, tx1, nyz_h, nx, inverse=false)
    defer fx.destroy()
    transpose_complex_batch(ctx, fx, 1, nyz_h, nx)
  })
}

///|
/// 3D Complex-to-Real inverse FFT recovering a real `nx x ny x nz` volume from `[nx, ny, nz/2 + 1]` Hermitian spectrum.
pub fn irfft3d(
  ctx : GpuContext,
  spec : GpuBuffer,
  nx : Int,
  ny : Int,
  nz : Int,
) -> GpuBuffer raise @numeric.NumericError {
  spec.check_alive("gpu::irfft3d")
  if nx <= 0 || ny <= 0 || nz <= 0 {
    raise @numeric.InvalidInput("gpu::irfft3d: nx, ny, nz must all be positive")
  }
  let nxy = checked_mul(nx, ny, "gpu::irfft3d")
  let nz_h = nz / 2 + 1
  let nyz_h = ny * nz_h
  let expected = checked_mul(
    checked_mul(nxy, nz_h, "gpu::irfft3d"),
    2,
    "gpu::irfft3d",
  )
  if spec.length() != expected {
    raise @numeric.InvalidDimension("gpu::irfft3d: buffer length mismatch")
  }
  ctx.with_batch(() => {
    let tx1 = transpose_complex_batch(ctx, spec, 1, nx, nyz_h)
    defer tx1.destroy()
    let fx = fft1d_batch(ctx, tx1, nyz_h, nx, inverse=true)
    defer fx.destroy()
    let tx2 = transpose_complex_batch(ctx, fx, 1, nyz_h, nx)
    defer tx2.destroy()
    let ty1 = transpose_complex_batch(ctx, tx2, nx, ny, nz_h)
    defer ty1.destroy()
    let fy = fft1d_batch(ctx, ty1, nx * nz_h, ny, inverse=true)
    defer fy.destroy()
    let ty2 = transpose_complex_batch(ctx, fy, nx, nz_h, ny)
    defer ty2.destroy()
    irfft1d_batch(ctx, ty2, nxy, nz)
  })
}
