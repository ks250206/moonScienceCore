///|
/// Domain 1: GPU-accelerated `f32` Tensor & Neural Network compute primitives.
///
/// Covers tiled GEMM, batched GEMM, 2D NCHW convolution, LayerNorm, Softmax,
/// elementwise activations (`relu`, `gelu`, `silu`, `sigmoid`, `tanh_act`),
/// elementwise binary ops (`add`, `sub`, `mul`, `scale`, `axpy`), and reductions.

///|
/// 2D matrix multiplication `C = alpha * A * B` for `A: [M, K]` and `B: [K, N]`.
/// Uses `WGSL_MATMUL_TILED` (4x4 register-tiled 64x64 tiles) on WebGPU, AVX-512/AVX2 `sgemm_fast`
/// on native CPU fallback, and packed Pure MoonBit `f32` GEMM on wasm/wasm-gc/js.
pub fn matmul(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
  alpha? : Double = 1.0,
) -> GpuTensor raise @numeric.NumericError {
  a.buf.check_alive("gpu::matmul(a)")
  b.buf.check_alive("gpu::matmul(b)")
  if a.shape.length() != 2 || b.shape.length() != 2 {
    raise @numeric.InvalidDimension("gpu::matmul: inputs must be 2D tensors")
  }
  let m = a.shape[0]
  let k = a.shape[1]
  if b.shape[0] != k {
    raise @numeric.InvalidDimension(
      "gpu::matmul: inner dimension mismatch (\{k} != \{b.shape[0]})",
    )
  }
  let n = b.shape[1]
  let out_len = checked_mul(m, n, "gpu::matmul")
  let out_buf = GpuBuffer::alloc_output(ctx, out_len)
  errdefer out_buf.destroy()
  let af = Float::from_double(alpha)
  if m == 0 || n == 0 || k == 0 {
    out_buf.finish_cpu_write()
    return { shape: [m, n], buf: out_buf }
  }
  if ctx.is_gpu_available() && a.buf.is_on_gpu() && b.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_MATMUL_TILED)
    let u = make_uniform(ctx, [
      m.reinterpret_as_uint(),
      n.reinterpret_as_uint(),
      k.reinterpret_as_uint(),
      f32_bits(af),
      f32_bits(Float::from_int(0)),
      0U,
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch(
      kern,
      [a.buf, b.buf, out_buf, u],
      ceil_div(n, 64),
      workgroups_y=ceil_div(m, 64),
    )
    return { shape: [m, n], buf: out_buf }
  }
  a.buf.sync_to_host()
  b.buf.sync_to_host()
  if @webgpu.sgemm_fast(
      m,
      n,
      k,
      af,
      a.buf.host_f32,
      b.buf.host_f32,
      Float::from_int(0),
      out_buf.host_f32,
    ) !=
    0 {
    sgemm_pure_f32(
      m,
      n,
      k,
      af,
      a.buf.host_f32,
      0,
      b.buf.host_f32,
      0,
      out_buf.host_f32,
      0,
    )
  }
  out_buf.finish_cpu_write()
  { shape: [m, n], buf: out_buf }
}

///|
/// Pure MoonBit cache-friendly `f32` GEMM fallback (`C = alpha * A * B`).
fn sgemm_pure_f32(
  m : Int,
  n : Int,
  k : Int,
  alpha : Float,
  a : FixedArray[Float],
  off_a : Int,
  b : FixedArray[Float],
  off_b : Int,
  c : FixedArray[Float],
  off_c : Int,
) -> Unit {
  let zero = Float::from_int(0)
  for idx = 0; idx < m * n; idx = idx + 1 {
    c.unsafe_set(off_c + idx, zero)
  }
  for i = 0; i < m; i = i + 1 {
    let ar = off_a + i * k
    let cr = off_c + i * n
    for p = 0; p < k; p = p + 1 {
      let av = alpha * a.unsafe_get(ar + p)
      if av != zero {
        let br = off_b + p * n
        let mut j = 0
        while j + 3 < n {
          c.unsafe_set(cr + j, c.unsafe_get(cr + j) + av * b.unsafe_get(br + j))
          c.unsafe_set(
            cr + j + 1,
            c.unsafe_get(cr + j + 1) + av * b.unsafe_get(br + j + 1),
          )
          c.unsafe_set(
            cr + j + 2,
            c.unsafe_get(cr + j + 2) + av * b.unsafe_get(br + j + 2),
          )
          c.unsafe_set(
            cr + j + 3,
            c.unsafe_get(cr + j + 3) + av * b.unsafe_get(br + j + 3),
          )
          j += 4
        }
        while j < n {
          c.unsafe_set(cr + j, c.unsafe_get(cr + j) + av * b.unsafe_get(br + j))
          j += 1
        }
      }
    }
  }
}

///|
/// Batched 3D matrix multiplication `C[b] = A[b] * B[b]` for `[B, M, K]` and `[B, K, N]`.
pub fn batched_matmul(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  a.buf.check_alive("gpu::batched_matmul(a)")
  b.buf.check_alive("gpu::batched_matmul(b)")
  if a.shape.length() != 3 || b.shape.length() != 3 {
    raise @numeric.InvalidDimension("gpu::batched_matmul: inputs must be 3D")
  }
  let batch = a.shape[0]
  let m = a.shape[1]
  let k = a.shape[2]
  if b.shape[0] != batch || b.shape[1] != k {
    raise @numeric.InvalidDimension("gpu::batched_matmul: shape mismatch")
  }
  let n = b.shape[2]
  let mn = checked_mul(m, n, "gpu::batched_matmul")
  let out_len = checked_mul(batch, mn, "gpu::batched_matmul")
  let out_buf = GpuBuffer::alloc_output(ctx, out_len)
  errdefer out_buf.destroy()
  if batch == 0 || m == 0 || n == 0 || k == 0 {
    out_buf.finish_cpu_write()
    return { shape: [batch, m, n], buf: out_buf }
  }
  if ctx.is_gpu_available() && a.buf.is_on_gpu() && b.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_BATCHED_MATMUL)
    let u = make_uniform(ctx, [
      batch.reinterpret_as_uint(),
      m.reinterpret_as_uint(),
      n.reinterpret_as_uint(),
      k.reinterpret_as_uint(),
    ])
    defer u.destroy()
    ctx.dispatch(
      kern,
      [a.buf, b.buf, out_buf, u],
      ceil_div(n, 64),
      workgroups_y=ceil_div(m, 64),
      workgroups_z=batch,
    )
    return { shape: [batch, m, n], buf: out_buf }
  }
  a.buf.sync_to_host()
  b.buf.sync_to_host()
  let one = Float::from_int(1)
  let zero = Float::from_int(0)
  let a_slice = FixedArray::make(m * k, zero)
  let b_slice = FixedArray::make(k * n, zero)
  let c_slice = FixedArray::make(mn, zero)
  for bi = 0; bi < batch; bi = bi + 1 {
    let ao = bi * m * k
    let bo = bi * k * n
    let co = bi * mn
    for idx = 0; idx < m * k; idx = idx + 1 {
      a_slice.unsafe_set(idx, a.buf.host_f32.unsafe_get(ao + idx))
    }
    for idx = 0; idx < k * n; idx = idx + 1 {
      b_slice.unsafe_set(idx, b.buf.host_f32.unsafe_get(bo + idx))
    }
    if @webgpu.sgemm_fast(m, n, k, one, a_slice, b_slice, zero, c_slice) == 0 {
      for idx = 0; idx < mn; idx = idx + 1 {
        out_buf.host_f32.unsafe_set(co + idx, c_slice.unsafe_get(idx))
      }
    } else {
      sgemm_pure_f32(
        m,
        n,
        k,
        one,
        a.buf.host_f32,
        ao,
        b.buf.host_f32,
        bo,
        out_buf.host_f32,
        co,
      )
    }
  }
  out_buf.finish_cpu_write()
  { shape: [batch, m, n], buf: out_buf }
}

///|
/// 2D NCHW convolution: `input: [N, C_in, H, W]`, `weight: [C_out, C_in, kH, kW]`,
/// optional `bias: [C_out]`.
pub fn conv2d(
  ctx : GpuContext,
  input : GpuTensor,
  weight : GpuTensor,
  bias? : GpuTensor? = None,
  stride_h? : Int = 1,
  stride_w? : Int = 1,
  pad_h? : Int = 0,
  pad_w? : Int = 0,
) -> GpuTensor raise @numeric.NumericError {
  input.buf.check_alive("gpu::conv2d(input)")
  weight.buf.check_alive("gpu::conv2d(weight)")
  if input.shape.length() != 4 || weight.shape.length() != 4 {
    raise @numeric.InvalidDimension("gpu::conv2d: input and weight must be 4D")
  }
  if stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 {
    raise @numeric.InvalidInput("gpu::conv2d: invalid stride/padding")
  }
  let batch = input.shape[0]
  let c_in = input.shape[1]
  let h_in = input.shape[2]
  let w_in = input.shape[3]
  let c_out = weight.shape[0]
  if weight.shape[1] != c_in {
    raise @numeric.InvalidDimension("gpu::conv2d: C_in mismatch")
  }
  let kh = weight.shape[2]
  let kw = weight.shape[3]
  let eff_h = h_in + 2 * pad_h
  let eff_w = w_in + 2 * pad_w
  if kh <= 0 || kw <= 0 || eff_h < kh || eff_w < kw {
    raise @numeric.InvalidDimension(
      "gpu::conv2d: kernel size exceeds padded input dimensions",
    )
  }
  let h_out = (eff_h - kh) / stride_h + 1
  let w_out = (eff_w - kw) / stride_w + 1
  let (has_bias, bias_on_gpu) = match bias {
    Some(bt) => {
      bt.buf.check_alive("gpu::conv2d(bias)")
      if bt.size() != c_out {
        raise @numeric.InvalidDimension("gpu::conv2d: bias length != C_out")
      }
      (true, bt.buf.is_on_gpu())
    }
    None => (false, true)
  }
  let bc = checked_mul(batch, c_out, "gpu::conv2d")
  let hw = checked_mul(h_out, w_out, "gpu::conv2d")
  let total = checked_mul(bc, hw, "gpu::conv2d")
  let out_buf = GpuBuffer::alloc_output(ctx, total)
  errdefer out_buf.destroy()
  if ctx.is_gpu_available() &&
    input.buf.is_on_gpu() &&
    weight.buf.is_on_gpu() &&
    bias_on_gpu {
    let kern = ctx.compile_wgsl(WGSL_CONV2D_NCHW)
    let (bias_buf, owns_bias) = match bias {
      Some(bt) => (bt.buf, false)
      None => (GpuBuffer::zeros(ctx, 1), true)
    }
    defer {
      if owns_bias {
        bias_buf.destroy()
      }
    }
    let u = make_uniform(ctx, [
      batch.reinterpret_as_uint(),
      c_in.reinterpret_as_uint(),
      h_in.reinterpret_as_uint(),
      w_in.reinterpret_as_uint(),
      c_out.reinterpret_as_uint(),
      kh.reinterpret_as_uint(),
      kw.reinterpret_as_uint(),
      stride_h.reinterpret_as_uint(),
      stride_w.reinterpret_as_uint(),
      pad_h.reinterpret_as_uint(),
      pad_w.reinterpret_as_uint(),
      if has_bias { 1U } else { 0U },
      h_out.reinterpret_as_uint(),
      w_out.reinterpret_as_uint(),
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(
      kern,
      [input.buf, weight.buf, bias_buf, out_buf, u],
      ceil_div(total, 64),
    )
    return { shape: [batch, c_out, h_out, w_out], buf: out_buf }
  }
  input.buf.sync_to_host()
  weight.buf.sync_to_host()
  let bias_arr = match bias {
    Some(bt) => {
      bt.buf.sync_to_host()
      bt.buf.host_f32
    }
    None => FixedArray::make(1, Float::from_int(0))
  }
  if @webgpu.conv2d_f32_fast(
      batch,
      c_in,
      h_in,
      w_in,
      c_out,
      kh,
      kw,
      stride_h,
      stride_w,
      pad_h,
      pad_w,
      input.buf.host_f32,
      weight.buf.host_f32,
      bias_arr,
      if has_bias { 1 } else { 0 },
      out_buf.host_f32,
    ) !=
    0 {
    let x = input.buf.host_f32
    let w = weight.buf.host_f32
    let y = out_buf.host_f32
    let zero = Float::from_int(0)
    for n = 0; n < batch; n = n + 1 {
      for oc = 0; oc < c_out; oc = oc + 1 {
        let bval = if has_bias { bias_arr.unsafe_get(oc) } else { zero }
        let y_base = (n * c_out + oc) * h_out * w_out
        for oh = 0; oh < h_out; oh = oh + 1 {
          let ih0 = oh * stride_h - pad_h
          for ow = 0; ow < w_out; ow = ow + 1 {
            let iw0 = ow * stride_w - pad_w
            let mut acc = bval
            for ic = 0; ic < c_in; ic = ic + 1 {
              let x_base = (n * c_in + ic) * h_in * w_in
              let w_base = (oc * c_in + ic) * kh * kw
              for r = 0; r < kh; r = r + 1 {
                let ih = ih0 + r
                if ih >= 0 && ih < h_in {
                  let xr = x_base + ih * w_in
                  let wr = w_base + r * kw
                  for s = 0; s < kw; s = s + 1 {
                    let iw = iw0 + s
                    if iw >= 0 && iw < w_in {
                      acc = acc + x.unsafe_get(xr + iw) * w.unsafe_get(wr + s)
                    }
                  }
                }
              }
            }
            y.unsafe_set(y_base + oh * w_out + ow, acc)
          }
        }
      }
    }
  }
  out_buf.finish_cpu_write()
  { shape: [batch, c_out, h_out, w_out], buf: out_buf }
}

///|
/// Per-row LayerNorm over the last dimension of `x` (`gamma`, `beta` have length `last_dim`).
pub fn layer_norm(
  ctx : GpuContext,
  x : GpuTensor,
  gamma : GpuTensor,
  beta : GpuTensor,
  eps? : Double = 1.0e-5,
) -> GpuTensor raise @numeric.NumericError {
  x.buf.check_alive("gpu::layer_norm(x)")
  gamma.buf.check_alive("gpu::layer_norm(gamma)")
  beta.buf.check_alive("gpu::layer_norm(beta)")
  if x.ndim() == 0 {
    raise @numeric.InvalidDimension("gpu::layer_norm: x must have ndim >= 1")
  }
  let cols = x.shape[x.ndim() - 1]
  if cols <= 0 || gamma.size() != cols || beta.size() != cols {
    raise @numeric.InvalidDimension(
      "gpu::layer_norm: gamma/beta size must match last axis \{cols}",
    )
  }
  let rows = x.size() / cols
  let out_buf = GpuBuffer::alloc_output(ctx, x.size())
  errdefer out_buf.destroy()
  if ctx.is_gpu_available() &&
    x.buf.is_on_gpu() &&
    gamma.buf.is_on_gpu() &&
    beta.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_LAYER_NORM)
    let u = make_uniform(ctx, [
      rows.reinterpret_as_uint(),
      cols.reinterpret_as_uint(),
      f64_bits(eps),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [x.buf, gamma.buf, beta.buf, out_buf, u], rows)
    return { shape: x.shape.copy(), buf: out_buf }
  }
  x.buf.sync_to_host()
  gamma.buf.sync_to_host()
  beta.buf.sync_to_host()
  let xd = x.buf.host_f32
  let gd = gamma.buf.host_f32
  let bd = beta.buf.host_f32
  let yd = out_buf.host_f32
  for r = 0; r < rows; r = r + 1 {
    let base = r * cols
    let mut sum = 0.0
    for j = 0; j < cols; j = j + 1 {
      sum += xd.unsafe_get(base + j).to_double()
    }
    let mean = sum / cols.to_double()
    let mut sq = 0.0
    for j = 0; j < cols; j = j + 1 {
      let d = xd.unsafe_get(base + j).to_double() - mean
      sq += d * d
    }
    let inv_std = 1.0 / (sq / cols.to_double() + eps).sqrt()
    for j = 0; j < cols; j = j + 1 {
      let norm = (xd.unsafe_get(base + j).to_double() - mean) * inv_std
      let val = norm * gd.unsafe_get(j).to_double() + bd.unsafe_get(j).to_double()
      yd.unsafe_set(base + j, Float::from_double(val))
    }
  }
  out_buf.finish_cpu_write()
  { shape: x.shape.copy(), buf: out_buf }
}

///|
/// Numerically stable per-row Softmax over the last dimension of `x`.
pub fn softmax(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  x.buf.check_alive("gpu::softmax(x)")
  if x.ndim() == 0 {
    raise @numeric.InvalidDimension("gpu::softmax: x must have ndim >= 1")
  }
  let cols = x.shape[x.ndim() - 1]
  if cols <= 0 {
    raise @numeric.InvalidDimension("gpu::softmax: empty last axis")
  }
  let rows = x.size() / cols
  let out_buf = GpuBuffer::alloc_output(ctx, x.size())
  errdefer out_buf.destroy()
  if ctx.is_gpu_available() && x.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_SOFTMAX)
    let u = make_uniform(ctx, [
      rows.reinterpret_as_uint(),
      cols.reinterpret_as_uint(),
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [x.buf, out_buf, u], rows)
    return { shape: x.shape.copy(), buf: out_buf }
  }
  x.buf.sync_to_host()
  let xd = x.buf.host_f32
  let yd = out_buf.host_f32
  for r = 0; r < rows; r = r + 1 {
    let base = r * cols
    let mut mx = xd.unsafe_get(base).to_double()
    for j = 1; j < cols; j = j + 1 {
      let v = xd.unsafe_get(base + j).to_double()
      if v > mx {
        mx = v
      }
    }
    let mut sum = 0.0
    for j = 0; j < cols; j = j + 1 {
      let e = @math.exp(xd.unsafe_get(base + j).to_double() - mx)
      yd.unsafe_set(base + j, Float::from_double(e))
      sum += e
    }
    let inv_sum = 1.0 / sum
    for j = 0; j < cols; j = j + 1 {
      yd.unsafe_set(
        base + j,
        Float::from_double(yd.unsafe_get(base + j).to_double() * inv_sum),
      )
    }
  }
  out_buf.finish_cpu_write()
  { shape: x.shape.copy(), buf: out_buf }
}

///|
fn unary_tensor_op(
  ctx : GpuContext,
  x : GpuTensor,
  op : Int,
  scalar : Double,
) -> GpuTensor raise @numeric.NumericError {
  x.buf.check_alive("gpu unary op")
  let n = x.size()
  let out_buf = GpuBuffer::alloc_output(ctx, n)
  errdefer out_buf.destroy()
  if n == 0 {
    out_buf.finish_cpu_write()
    return { shape: x.shape.copy(), buf: out_buf }
  }
  if ctx.is_gpu_available() && x.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_UNARY_OP)
    let u = make_uniform(ctx, [
      n.reinterpret_as_uint(),
      op.reinterpret_as_uint(),
      f64_bits(scalar),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [x.buf, out_buf, u], ceil_div(n, 64))
    return { shape: x.shape.copy(), buf: out_buf }
  }
  x.buf.sync_to_host()
  let xd = x.buf.host_f32
  let yd = out_buf.host_f32
  for i = 0; i < n; i = i + 1 {
    let v = xd.unsafe_get(i).to_double()
    let r = match op {
      0 => if v > 0.0 { v } else { 0.0 }
      1 => {
        let c = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        0.5 * v * (1.0 + @math.tanh(c))
      }
      2 => v / (1.0 + @math.exp(-v))
      3 => 1.0 / (1.0 + @math.exp(-v))
      4 => @math.tanh(v)
      _ => v * scalar
    }
    yd.unsafe_set(i, Float::from_double(r))
  }
  out_buf.finish_cpu_write()
  { shape: x.shape.copy(), buf: out_buf }
}

///|
pub fn relu(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  unary_tensor_op(ctx, x, 0, 1.0)
}

///|
pub fn gelu(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  unary_tensor_op(ctx, x, 1, 1.0)
}

///|
pub fn silu(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  unary_tensor_op(ctx, x, 2, 1.0)
}

///|
pub fn sigmoid(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  unary_tensor_op(ctx, x, 3, 1.0)
}

///|
pub fn tanh_act(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  unary_tensor_op(ctx, x, 4, 1.0)
}

///|
pub fn scale(
  ctx : GpuContext,
  x : GpuTensor,
  alpha : Double,
) -> GpuTensor raise @numeric.NumericError {
  unary_tensor_op(ctx, x, 5, alpha)
}

///|
fn binary_tensor_op(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
  op : Int,
  alpha : Double,
) -> GpuTensor raise @numeric.NumericError {
  a.buf.check_alive("gpu binary op(a)")
  b.buf.check_alive("gpu binary op(b)")
  if a.size() != b.size() || a.shape != b.shape {
    raise @numeric.InvalidDimension("gpu binary op: tensor shape mismatch")
  }
  let n = a.size()
  let out_buf = GpuBuffer::alloc_output(ctx, n)
  errdefer out_buf.destroy()
  if n == 0 {
    out_buf.finish_cpu_write()
    return { shape: a.shape.copy(), buf: out_buf }
  }
  if ctx.is_gpu_available() && a.buf.is_on_gpu() && b.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_BINARY_OP)
    let u = make_uniform(ctx, [
      n.reinterpret_as_uint(),
      op.reinterpret_as_uint(),
      f64_bits(alpha),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [a.buf, b.buf, out_buf, u], ceil_div(n, 64))
    return { shape: a.shape.copy(), buf: out_buf }
  }
  a.buf.sync_to_host()
  b.buf.sync_to_host()
  let ad = a.buf.host_f32
  let bd = b.buf.host_f32
  let yd = out_buf.host_f32
  let af = Float::from_double(alpha)
  for i = 0; i < n; i = i + 1 {
    let va = ad.unsafe_get(i)
    let vb = bd.unsafe_get(i)
    let r = match op {
      0 => va + vb
      1 => va - vb
      2 => va * vb
      _ => af * va + vb
    }
    yd.unsafe_set(i, r)
  }
  out_buf.finish_cpu_write()
  { shape: a.shape.copy(), buf: out_buf }
}

///|
pub fn add(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  binary_tensor_op(ctx, a, b, 0, 1.0)
}

///|
pub fn sub(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  binary_tensor_op(ctx, a, b, 1, 1.0)
}

///|
pub fn mul(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  binary_tensor_op(ctx, a, b, 2, 1.0)
}

///|
/// Computes `alpha * a + b` elementwise on GPU/CPU.
pub fn axpy(
  ctx : GpuContext,
  alpha : Double,
  a : GpuTensor,
  b : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  binary_tensor_op(ctx, a, b, 3, alpha)
}

///|
fn reduce_buf(
  ctx : GpuContext,
  a : GpuBuffer,
  b : GpuBuffer,
  op : Int,
) -> Double raise @numeric.NumericError {
  a.check_alive("gpu::reduce(a)")
  b.check_alive("gpu::reduce(b)")
  let n = a.length()
  if n == 0 {
    return 0.0
  }
  if ctx.is_gpu_available() && a.is_on_gpu() && b.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_REDUCE)
    let n_wg = ceil_div(n, 256)
    let part = GpuBuffer::alloc_output(ctx, n_wg)
    defer part.destroy()
    let u = make_uniform(ctx, [
      n.reinterpret_as_uint(),
      op.reinterpret_as_uint(),
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [a, b, part, u], n_wg)
    // Multi-pass GPU reduction when partial count is large (> 4096 workgroups)
    if n_wg > 4096 {
      let next_op = if op == 1 { 1 } else { 0 }
      return reduce_buf(ctx, part, part, next_op)
    }
    let vals = part.to_floats()
    if op == 1 {
      let mut mx = vals[0].to_double()
      for i = 1; i < vals.length(); i = i + 1 {
        let v = vals[i].to_double()
        if v > mx {
          mx = v
        }
      }
      return mx
    }
    let mut sum = 0.0
    for v in vals {
      sum += v.to_double()
    }
    return sum
  }
  a.sync_to_host()
  if op == 2 {
    b.sync_to_host()
  }
  let ad = a.host_f32
  if op == 1 {
    let mut mx = ad.unsafe_get(0).to_double()
    for i = 1; i < n; i = i + 1 {
      let v = ad.unsafe_get(i).to_double()
      if v > mx {
        mx = v
      }
    }
    return mx
  }
  let mut sum = 0.0
  if op == 0 {
    for i = 0; i < n; i = i + 1 {
      sum += ad.unsafe_get(i).to_double()
    }
  } else {
    let bd = b.host_f32
    for i = 0; i < n; i = i + 1 {
      sum += ad.unsafe_get(i).to_double() * bd.unsafe_get(i).to_double()
    }
  }
  sum
}

///|
/// Sum of all elements in a `GpuTensor`.
pub fn reduce_sum(
  ctx : GpuContext,
  x : GpuTensor,
) -> Double raise @numeric.NumericError {
  reduce_buf(ctx, x.buf, x.buf, 0)
}

///|
/// Maximum element in a `GpuTensor`.
pub fn reduce_max(
  ctx : GpuContext,
  x : GpuTensor,
) -> Double raise @numeric.NumericError {
  if x.size() == 0 {
    raise @numeric.InvalidDimension("gpu::reduce_max: empty tensor")
  }
  reduce_buf(ctx, x.buf, x.buf, 1)
}

///|
/// Inner product `sum_i a[i] * b[i]` of two equal-length `GpuBuffer`s.
pub fn dot(
  ctx : GpuContext,
  a : GpuBuffer,
  b : GpuBuffer,
) -> Double raise @numeric.NumericError {
  if a.length() != b.length() {
    raise @numeric.InvalidDimension("gpu::dot: buffer length mismatch")
  }
  reduce_buf(ctx, a, b, 2)
}
