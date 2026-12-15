///|
/// GPU-resident Neural Network Backward Kernels & Fused AdamW Optimizer.
///
/// Enables end-to-end training loops entirely on GPU without host round-trips:
/// - `transpose2d`
/// - `matmul_backward`
/// - `conv2d_backward`
/// - `layer_norm_backward`
/// - `softmax_cross_entropy_backward`
/// - `adamw_step` / `GpuAdamW`

///|
/// Transposes a 2D `GpuTensor` `[rows, cols]` to `[cols, rows]` on GPU or CPU.
pub fn transpose2d(
  ctx : GpuContext,
  x : GpuTensor,
) -> GpuTensor raise @numeric.NumericError {
  x.buf.check_alive("gpu::transpose2d")
  if x.shape.length() != 2 {
    raise @numeric.InvalidDimension("gpu::transpose2d: expected 2D tensor")
  }
  let rows = x.shape[0]
  let cols = x.shape[1]
  let n = checked_mul(rows, cols, "gpu::transpose2d")
  let out_buf = GpuBuffer::alloc_output(ctx, n)
  errdefer out_buf.destroy()
  if n == 0 {
    return { shape: [cols, rows], buf: out_buf }
  }
  if ctx.is_gpu_available() && x.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_TRANSPOSE_F32)
    let u = make_uniform(ctx, [
      1U,
      rows.reinterpret_as_uint(),
      cols.reinterpret_as_uint(),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch(
      kern,
      [x.buf, out_buf, u],
      ceil_div(cols, 16),
      workgroups_y=ceil_div(rows, 16),
      workgroups_z=1,
    )
    return { shape: [cols, rows], buf: out_buf }
  }
  x.buf.sync_to_host()
  let src = x.buf.host_f32
  let dst = out_buf.host_f32
  for r = 0; r < rows; r = r + 1 {
    for c = 0; c < cols; c = c + 1 {
      dst.unsafe_set(c * rows + r, src.unsafe_get(r * cols + c))
    }
  }
  out_buf.finish_cpu_write()
  { shape: [cols, rows], buf: out_buf }
}

///|
/// Backward pass for 2D matrix multiplication `C = A @ B`:
/// returns `(dA, dB)` where `dA = dC @ B^T` and `dB = A^T @ dC`.
pub fn matmul_backward(
  ctx : GpuContext,
  a : GpuTensor,
  b : GpuTensor,
  dc : GpuTensor,
) -> (GpuTensor, GpuTensor) raise @numeric.NumericError {
  if a.shape.length() != 2 || b.shape.length() != 2 || dc.shape.length() != 2 {
    raise @numeric.InvalidDimension("gpu::matmul_backward: expected 2D tensors")
  }
  let m = a.shape[0]
  let k = a.shape[1]
  let n = b.shape[1]
  if b.shape[0] != k || dc.shape[0] != m || dc.shape[1] != n {
    raise @numeric.InvalidDimension(
      "gpu::matmul_backward: incompatible shapes [\{m},\{k}] x [\{b.shape[0]},\{n}] with dC [\{dc.shape[0]},\{dc.shape[1]}]",
    )
  }
  ctx.with_batch(() => {
    let bt = transpose2d(ctx, b)
    defer bt.destroy()
    let da = matmul(ctx, dc, bt)
    errdefer da.destroy()
    let at = transpose2d(ctx, a)
    defer at.destroy()
    let db = matmul(ctx, at, dc)
    (da, db)
  })
}

///|
/// Backward pass for NCHW 2D convolution `Y = conv2d(X, W, bias)`:
/// returns `(dX, dW, dBias)` with shapes matching `X`, `W`, and `[C_out]`.
pub fn conv2d_backward(
  ctx : GpuContext,
  x : GpuTensor,
  w : GpuTensor,
  dy : GpuTensor,
  stride_h? : Int = 1,
  stride_w? : Int = 1,
  pad_h? : Int = 0,
  pad_w? : Int = 0,
) -> (GpuTensor, GpuTensor, GpuTensor) raise @numeric.NumericError {
  x.buf.check_alive("gpu::conv2d_backward(x)")
  w.buf.check_alive("gpu::conv2d_backward(w)")
  dy.buf.check_alive("gpu::conv2d_backward(dy)")
  if x.shape.length() != 4 || w.shape.length() != 4 || dy.shape.length() != 4 {
    raise @numeric.InvalidDimension("gpu::conv2d_backward: expected 4D NCHW tensors")
  }
  if stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 {
    raise @numeric.InvalidInput("gpu::conv2d_backward: invalid stride/padding")
  }
  let batch = x.shape[0]
  let c_in = x.shape[1]
  let h_in = x.shape[2]
  let w_in = x.shape[3]
  let c_out = w.shape[0]
  let kh = w.shape[2]
  let kw = w.shape[3]
  let eff_h = h_in + 2 * pad_h
  let eff_w = w_in + 2 * pad_w
  if w.shape[1] != c_in || kh <= 0 || kw <= 0 || eff_h < kh || eff_w < kw {
    raise @numeric.InvalidDimension("gpu::conv2d_backward: invalid kernel/channel dimensions")
  }
  let h_out = (eff_h - kh) / stride_h + 1
  let w_out = (eff_w - kw) / stride_w + 1
  if dy.shape[0] != batch ||
    dy.shape[1] != c_out ||
    dy.shape[2] != h_out ||
    dy.shape[3] != w_out {
    raise @numeric.InvalidDimension("gpu::conv2d_backward: dy shape mismatch")
  }
  let x_len = x.buf.length()
  let w_len = w.buf.length()
  let dx_buf = GpuBuffer::alloc_output(ctx, x_len)
  errdefer dx_buf.destroy()
  let dw_buf = GpuBuffer::alloc_output(ctx, w_len)
  errdefer dw_buf.destroy()

  if ctx.is_gpu_available() &&
    x.buf.is_on_gpu() &&
    w.buf.is_on_gpu() &&
    dy.buf.is_on_gpu() {
    let k_dx = ctx.compile_wgsl(WGSL_CONV2D_BWD_INPUT)
    let k_dw = ctx.compile_wgsl(WGSL_CONV2D_BWD_WEIGHT)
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
      h_out.reinterpret_as_uint(),
      w_out.reinterpret_as_uint(),
      0U,
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.with_batch(() => {
      ctx.dispatch_1d(k_dx, [dy.buf, w.buf, dx_buf, u], ceil_div(x_len, 64))
      ctx.dispatch_1d(k_dw, [x.buf, dy.buf, dw_buf, u], ceil_div(w_len, 64))
    })
  } else {
    x.buf.sync_to_host()
    w.buf.sync_to_host()
    dy.buf.sync_to_host()
    let xd = x.buf.host_f32
    let wd = w.buf.host_f32
    let dyd = dy.buf.host_f32
    let dxd = dx_buf.host_f32
    let dwd = dw_buf.host_f32
    let zero = Float::from_int(0)
    for i = 0; i < x_len; i = i + 1 {
      dxd.unsafe_set(i, zero)
    }
    for i = 0; i < w_len; i = i + 1 {
      dwd.unsafe_set(i, zero)
    }
    for n = 0; n < batch; n = n + 1 {
      for co = 0; co < c_out; co = co + 1 {
        let dy_base = (n * c_out + co) * h_out * w_out
        for ci = 0; ci < c_in; ci = ci + 1 {
          let x_base = (n * c_in + ci) * h_in * w_in
          let w_base = (co * c_in + ci) * kh * kw
          for oy = 0; oy < h_out; oy = oy + 1 {
            let dy_row = dy_base + oy * w_out
            for ox = 0; ox < w_out; ox = ox + 1 {
              let g = dyd.unsafe_get(dy_row + ox)
              for ky = 0; ky < kh; ky = ky + 1 {
                let iy = oy * stride_h + ky - pad_h
                if iy < 0 || iy >= h_in {
                  continue
                }
                let x_row = x_base + iy * w_in
                let w_row = w_base + ky * kw
                for kx = 0; kx < kw; kx = kx + 1 {
                  let ix = ox * stride_w + kx - pad_w
                  if ix >= 0 && ix < w_in {
                    let xi = x_row + ix
                    let wi = w_row + kx
                    dxd.unsafe_set(xi, dxd.unsafe_get(xi) + g * wd.unsafe_get(wi))
                    dwd.unsafe_set(wi, dwd.unsafe_get(wi) + g * xd.unsafe_get(xi))
                  }
                }
              }
            }
          }
        }
      }
    }
    dx_buf.finish_cpu_write()
    dw_buf.finish_cpu_write()
  }
  // dBias[co] = sum_{n, oy, ox} dY[n, co, oy, ox]
  dy.buf.sync_to_host()
  let dyd = dy.buf.host_f32
  let db_arr = FixedArray::make(c_out, Float::from_int(0))
  let hw_out = h_out * w_out
  for co = 0; co < c_out; co = co + 1 {
    let mut acc = 0.0
    for n = 0; n < batch; n = n + 1 {
      let base = (n * c_out + co) * hw_out
      for p = 0; p < hw_out; p = p + 1 {
        acc += dyd.unsafe_get(base + p).to_double()
      }
    }
    db_arr.unsafe_set(co, Float::from_double(acc))
  }
  let db_buf = GpuBuffer::from_fixed_floats(ctx, db_arr, c_out)
  (
    { shape: x.shape.copy(), buf: dx_buf },
    { shape: w.shape.copy(), buf: dw_buf },
    { shape: [c_out], buf: db_buf },
  )
}

///|
/// Backward pass for row-wise `layer_norm`:
/// returns `(dX, dGamma, dBeta)` with shapes matching `x`, `[cols]`, `[cols]`.
pub fn layer_norm_backward(
  ctx : GpuContext,
  x : GpuTensor,
  dy : GpuTensor,
  gamma : GpuTensor,
  eps? : Double = 1.0e-5,
) -> (GpuTensor, GpuTensor, GpuTensor) raise @numeric.NumericError {
  x.buf.check_alive("gpu::layer_norm_backward(x)")
  dy.buf.check_alive("gpu::layer_norm_backward(dy)")
  gamma.buf.check_alive("gpu::layer_norm_backward(gamma)")
  if x.shape.length() < 1 || x.shape != dy.shape {
    raise @numeric.InvalidDimension("gpu::layer_norm_backward: x/dy shape mismatch")
  }
  let cols = x.shape[x.shape.length() - 1]
  if cols <= 0 || gamma.buf.length() != cols {
    raise @numeric.InvalidDimension("gpu::layer_norm_backward: gamma length mismatch")
  }
  let total = x.buf.length()
  let rows = total / cols
  let dx_buf = GpuBuffer::alloc_output(ctx, total)
  errdefer dx_buf.destroy()
  if ctx.is_gpu_available() &&
    x.buf.is_on_gpu() &&
    dy.buf.is_on_gpu() &&
    gamma.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_LAYER_NORM_BWD)
    let u = make_uniform(ctx, [
      rows.reinterpret_as_uint(),
      cols.reinterpret_as_uint(),
      f64_bits(eps),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [x.buf, dy.buf, gamma.buf, dx_buf, u], rows)
  } else {
    x.buf.sync_to_host()
    dy.buf.sync_to_host()
    gamma.buf.sync_to_host()
    let xd = x.buf.host_f32
    let dyd = dy.buf.host_f32
    let gd = gamma.buf.host_f32
    let dxd = dx_buf.host_f32
    let inv_c = 1.0 / cols.to_double()
    for r = 0; r < rows; r = r + 1 {
      let base = r * cols
      let mut mean = 0.0
      for c = 0; c < cols; c = c + 1 {
        mean += xd.unsafe_get(base + c).to_double()
      }
      mean *= inv_c
      let mut vari = 0.0
      for c = 0; c < cols; c = c + 1 {
        let d = xd.unsafe_get(base + c).to_double() - mean
        vari += d * d
      }
      let inv_std = 1.0 / (vari * inv_c + eps).sqrt()
      let mut s_dy = 0.0
      let mut s_dy_xhat = 0.0
      for c = 0; c < cols; c = c + 1 {
        let xhat = (xd.unsafe_get(base + c).to_double() - mean) * inv_std
        let gdy = dyd.unsafe_get(base + c).to_double() *
          gd.unsafe_get(c).to_double()
        s_dy += gdy
        s_dy_xhat += gdy * xhat
      }
      let m_dy = s_dy * inv_c
      let m_dy_xhat = s_dy_xhat * inv_c
      for c = 0; c < cols; c = c + 1 {
        let xhat = (xd.unsafe_get(base + c).to_double() - mean) * inv_std
        let gdy = dyd.unsafe_get(base + c).to_double() *
          gd.unsafe_get(c).to_double()
        dxd.unsafe_set(
          base + c,
          Float::from_double(inv_std * (gdy - m_dy - xhat * m_dy_xhat)),
        )
      }
    }
    dx_buf.finish_cpu_write()
  }
  // Compute dGamma and dBeta across rows
  x.buf.sync_to_host()
  dy.buf.sync_to_host()
  let xd = x.buf.host_f32
  let dyd = dy.buf.host_f32
  let dg_acc = FixedArray::make(cols, 0.0)
  let db_acc = FixedArray::make(cols, 0.0)
  let inv_c = 1.0 / cols.to_double()
  for r = 0; r < rows; r = r + 1 {
    let base = r * cols
    let mut mean = 0.0
    for c = 0; c < cols; c = c + 1 {
      mean += xd.unsafe_get(base + c).to_double()
    }
    mean *= inv_c
    let mut vari = 0.0
    for c = 0; c < cols; c = c + 1 {
      let d = xd.unsafe_get(base + c).to_double() - mean
      vari += d * d
    }
    let inv_std = 1.0 / (vari * inv_c + eps).sqrt()
    for c = 0; c < cols; c = c + 1 {
      let xhat = (xd.unsafe_get(base + c).to_double() - mean) * inv_std
      let g = dyd.unsafe_get(base + c).to_double()
      dg_acc.unsafe_set(c, dg_acc.unsafe_get(c) + g * xhat)
      db_acc.unsafe_set(c, db_acc.unsafe_get(c) + g)
    }
  }
  let dg_f = FixedArray::makei(cols, fn(c) {
    Float::from_double(dg_acc.unsafe_get(c))
  })
  let db_f = FixedArray::makei(cols, fn(c) {
    Float::from_double(db_acc.unsafe_get(c))
  })
  let dg_buf = GpuBuffer::from_fixed_floats(ctx, dg_f, cols)
  errdefer dg_buf.destroy()
  let db_buf = GpuBuffer::from_fixed_floats(ctx, db_f, cols)
  (
    { shape: x.shape.copy(), buf: dx_buf },
    { shape: [cols], buf: dg_buf },
    { shape: [cols], buf: db_buf },
  )
}

///|
/// Fused Softmax + Cross-Entropy loss and gradient w.r.t. `logits` (`[rows, cols]`).
/// Returns `(mean_loss, dLogits)` where `dLogits = (softmax(logits) - one_hot(targets)) / rows`.
pub fn softmax_cross_entropy_backward(
  ctx : GpuContext,
  logits : GpuTensor,
  targets : Array[Int],
) -> (Double, GpuTensor) raise @numeric.NumericError {
  logits.buf.check_alive("gpu::softmax_cross_entropy_backward")
  if logits.shape.length() != 2 {
    raise @numeric.InvalidDimension(
      "gpu::softmax_cross_entropy_backward: expected 2D [rows, cols] logits",
    )
  }
  let rows = logits.shape[0]
  let cols = logits.shape[1]
  if rows <= 0 || cols <= 0 || targets.length() != rows {
    raise @numeric.InvalidDimension(
      "gpu::softmax_cross_entropy_backward: targets length mismatch",
    )
  }
  let tgt_u = Array::make(rows, 0U)
  for r = 0; r < rows; r = r + 1 {
    let t = targets[r]
    if t < 0 || t >= cols {
      raise @numeric.InvalidInput(
        "gpu::softmax_cross_entropy_backward: target \{t} out of range [0, \{cols})",
      )
    }
    tgt_u[r] = t.reinterpret_as_uint()
  }
  let total = checked_mul(rows, cols, "gpu::softmax_cross_entropy_backward")
  let dlogits_buf = GpuBuffer::alloc_output(ctx, total)
  errdefer dlogits_buf.destroy()
  if ctx.is_gpu_available() && logits.buf.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_SOFTMAX_CE_BWD)
    let tgt_buf = GpuBuffer::from_u32(ctx, tgt_u, uniform=false)
    defer tgt_buf.destroy()
    let losses_buf = GpuBuffer::alloc_output(ctx, rows)
    defer losses_buf.destroy()
    let u = make_uniform(ctx, [
      rows.reinterpret_as_uint(),
      cols.reinterpret_as_uint(),
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [logits.buf, tgt_buf, dlogits_buf, losses_buf, u], rows)
    let mean_loss = reduce_sum(ctx, { shape: [rows], buf: losses_buf }) /
      rows.to_double()
    return (mean_loss, { shape: [rows, cols], buf: dlogits_buf })
  }
  logits.buf.sync_to_host()
  let ld = logits.buf.host_f32
  let gd = dlogits_buf.host_f32
  let inv_rows = 1.0 / rows.to_double()
  let mut loss_sum = 0.0
  for r = 0; r < rows; r = r + 1 {
    let base = r * cols
    let mut rmax = ld.unsafe_get(base).to_double()
    for c = 1; c < cols; c = c + 1 {
      let v = ld.unsafe_get(base + c).to_double()
      if v > rmax {
        rmax = v
      }
    }
    let mut sum_exp = 0.0
    for c = 0; c < cols; c = c + 1 {
      sum_exp += @math.exp(ld.unsafe_get(base + c).to_double() - rmax)
    }
    let tgt = targets[r]
    loss_sum += -(ld.unsafe_get(base + tgt).to_double() - rmax - @math.ln(sum_exp))
    let inv_sum = 1.0 / sum_exp
    for c = 0; c < cols; c = c + 1 {
      let prob = @math.exp(ld.unsafe_get(base + c).to_double() - rmax) * inv_sum
      let g = if c == tgt { prob - 1.0 } else { prob }
      gd.unsafe_set(base + c, Float::from_double(g * inv_rows))
    }
  }
  dlogits_buf.finish_cpu_write()
  (loss_sum * inv_rows, { shape: [rows, cols], buf: dlogits_buf })
}

///|
/// Fused GPU-resident AdamW optimizer step updating `param`, `m`, and `v` in-place.
/// `step_index` is 1-based (`1, 2, 3, ...`) for bias correction.
pub fn adamw_step(
  ctx : GpuContext,
  param : GpuBuffer,
  grad : GpuBuffer,
  m : GpuBuffer,
  v : GpuBuffer,
  step_index : Int,
  lr? : Double = 1.0e-3,
  beta1? : Double = 0.9,
  beta2? : Double = 0.999,
  eps? : Double = 1.0e-8,
  weight_decay? : Double = 0.01,
) -> Unit raise @numeric.NumericError {
  param.check_alive("gpu::adamw_step(param)")
  grad.check_alive("gpu::adamw_step(grad)")
  m.check_alive("gpu::adamw_step(m)")
  v.check_alive("gpu::adamw_step(v)")
  let n = param.length()
  if grad.length() != n || m.length() != n || v.length() != n {
    raise @numeric.InvalidDimension("gpu::adamw_step: buffer length mismatch")
  }
  if step_index <= 0 ||
    lr < 0.0 ||
    eps <= 0.0 ||
    beta1 < 0.0 ||
    beta1 >= 1.0 ||
    beta2 < 0.0 ||
    beta2 >= 1.0 {
    raise @numeric.InvalidInput("gpu::adamw_step: invalid hyperparameters")
  }
  if n == 0 {
    return
  }
  let bc1_inv = 1.0 / (1.0 - @math.pow(beta1, step_index.to_double()))
  let bc2_inv = 1.0 / (1.0 - @math.pow(beta2, step_index.to_double()))
  if ctx.is_gpu_available() &&
    param.is_on_gpu() &&
    grad.is_on_gpu() &&
    m.is_on_gpu() &&
    v.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_ADAMW_STEP)
    let u = make_uniform(ctx, [
      n.reinterpret_as_uint(),
      f64_bits(lr),
      f64_bits(beta1),
      f64_bits(beta2),
      f64_bits(eps),
      f64_bits(weight_decay),
      f64_bits(bc1_inv),
      f64_bits(bc2_inv),
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [param, grad, m, v, u], ceil_div(n, 64))
    return
  }
  param.sync_to_host()
  grad.sync_to_host()
  m.sync_to_host()
  v.sync_to_host()
  let pd = param.host_f32
  let gd = grad.host_f32
  let md = m.host_f32
  let vd = v.host_f32
  let one_m_b1 = 1.0 - beta1
  let one_m_b2 = 1.0 - beta2
  let wd_scale = 1.0 - lr * weight_decay
  for i = 0; i < n; i = i + 1 {
    let g = gd.unsafe_get(i).to_double()
    let m_new = beta1 * md.unsafe_get(i).to_double() + one_m_b1 * g
    let v_new = beta2 * vd.unsafe_get(i).to_double() + one_m_b2 * g * g
    md.unsafe_set(i, Float::from_double(m_new))
    vd.unsafe_set(i, Float::from_double(v_new))
    let m_hat = m_new * bc1_inv
    let v_hat = v_new * bc2_inv
    let w = pd.unsafe_get(i).to_double() * wd_scale
    pd.unsafe_set(i, Float::from_double(w - lr * m_hat / (v_hat.sqrt() + eps)))
  }
  param.finish_cpu_write()
  m.finish_cpu_write()
  v.finish_cpu_write()
}

///|
/// Stateful GPU-resident AdamW optimizer holding first/second moment buffers (`m`, `v`).
pub struct GpuAdamW {
  priv lr : Double
  priv beta1 : Double
  priv beta2 : Double
  priv eps : Double
  priv weight_decay : Double
  priv mut step_count : Int
  priv m : GpuBuffer
  priv v : GpuBuffer
}

///|
/// Creates a `GpuAdamW` optimizer state matching parameter buffer length `n`.
pub fn GpuAdamW::new(
  ctx : GpuContext,
  n : Int,
  lr? : Double = 1.0e-3,
  beta1? : Double = 0.9,
  beta2? : Double = 0.999,
  eps? : Double = 1.0e-8,
  weight_decay? : Double = 0.01,
) -> GpuAdamW raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("GpuAdamW::new: negative size")
  }
  if lr < 0.0 ||
    eps <= 0.0 ||
    beta1 < 0.0 ||
    beta1 >= 1.0 ||
    beta2 < 0.0 ||
    beta2 >= 1.0 {
    raise @numeric.InvalidInput("GpuAdamW::new: invalid hyperparameters")
  }
  let m = GpuBuffer::zeros(ctx, n)
  errdefer m.destroy()
  let v = GpuBuffer::zeros(ctx, n)
  { lr, beta1, beta2, eps, weight_decay, step_count: 0, m, v }
}

///|
/// Performs one fused GPU AdamW update step on `param` given `grad`.
pub fn GpuAdamW::step(
  self : GpuAdamW,
  ctx : GpuContext,
  param : GpuBuffer,
  grad : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  let next_step = self.step_count + 1
  adamw_step(
    ctx,
    param,
    grad,
    self.m,
    self.v,
    next_step,
    lr=self.lr,
    beta1=self.beta1,
    beta2=self.beta2,
    eps=self.eps,
    weight_decay=self.weight_decay,
  )
  self.step_count = next_step
}

///|
/// Returns the number of completed optimizer steps.
pub fn GpuAdamW::step_count(self : GpuAdamW) -> Int {
  self.step_count
}

///|
/// Releases GPU moment buffers (`m` and `v`).
pub fn GpuAdamW::destroy(self : GpuAdamW) -> Unit {
  self.m.destroy()
  self.v.destroy()
}
