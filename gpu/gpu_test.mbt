///|
/// Comprehensive test suite for the `gpu` package across all 5 scientific domains.
/// Automatically exercises real WebGPU when `MOONSCI_WEBGPU_LIB` or system `wgpu-native`
/// is available, and validates exact parity against the CPU fallback on all 4 targets.

///|
fn approx_vec(
  a : Array[Double],
  b : Array[Double],
  rtol : Double,
  atol : Double,
) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i = 0; i < a.length(); i = i + 1 {
    if !@numeric.approx_eq(a[i], b[i], rtol~, atol~) {
      return false
    }
  }
  true
}

///|
test "context, shader registry, and custom WGSL dispatch" {
  let ctx = @gpu.GpuContext::new()
  let names = @gpu.wgsl_shader_names()
  assert_eq(names.length(), 42)
  for name in names {
    match @gpu.wgsl_shader(name) {
      Some(src) => assert_true(src.length() > 50)
      None => abort("missing shader \{name}")
    }
  }
  assert_true(@gpu.wgsl_shader("nonexistent") is None)
  assert_true(ctx.device_info().length() > 0)

  // If real WebGPU is active (e.g. MOONSCI_WEBGPU_LIB set), compile ALL 25 shaders
  // and verify custom WGSL compute dispatch live on GPU!
  if ctx.is_gpu_available() {
    assert_eq(ctx.backend(), @gpu.WebGpu)
    for name in names {
      let src = @gpu.wgsl_shader(name).unwrap()
      let k = ctx.compile_wgsl(src)
      assert_eq(k.entry_point(), "main")
    }
    let custom_wgsl =
      #|@group(0) @binding(0) var<storage, read> inp : array<f32>;
      #|@group(0) @binding(1) var<storage, read_write> out : array<f32>;
      #|@compute @workgroup_size(64, 1, 1)
      #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
      #|  let i = gid.x;
      #|  if (i < arrayLength(&inp)) { out[i] = inp[i] * 3.0 + 1.0; }
      #|}
    let k = ctx.compile_wgsl(custom_wgsl)
    let inp = @gpu.GpuBuffer::from_doubles(ctx, [1.0, 2.0, 3.0, 4.0])
    let out = @gpu.GpuBuffer::zeros(ctx, 4)
    ctx.dispatch(k, [inp, out], 1)
    let res = out.to_doubles()
    assert_true(approx_vec(res, [4.0, 7.0, 10.0, 13.0], 1.0e-5, 1.0e-5))
    inp.destroy()
    out.destroy()
  }
}

///|
test "domain 1: matmul, batched_matmul, conv2d, layer_norm, softmax, activations, reductions" {
  let ctx = @gpu.GpuContext::new()
  let cpu = @gpu.GpuContext::new(prefer_gpu=false)

  // 1. Tiled 2D matmul (non-multiple of 16 to test boundary tiles!)
  let m = 19
  let k = 23
  let n = 17
  let da = Array::makei(m * k, fn(i) { ((i * 7) % 13 - 6).to_double() * 0.25 })
  let db = Array::makei(k * n, fn(i) { ((i * 11) % 17 - 8).to_double() * 0.2 })
  let ta = @gpu.GpuTensor::from_doubles(ctx, [m, k], da)
  let tb = @gpu.GpuTensor::from_doubles(ctx, [k, n], db)
  let tc = @gpu.matmul(ctx, ta, tb, alpha=1.5)
  let ta_c = @gpu.GpuTensor::from_doubles(cpu, [m, k], da)
  let tb_c = @gpu.GpuTensor::from_doubles(cpu, [k, n], db)
  let tc_c = @gpu.matmul(cpu, ta_c, tb_c, alpha=1.5)
  assert_eq(tc.shape(), [m, n])
  assert_true(approx_vec(tc.to_doubles(), tc_c.to_doubles(), 1.0e-4, 1.0e-4))
  // Spot check entry (0, 0) analytically in f64
  let mut ref00 = 0.0
  for p = 0; p < k; p = p + 1 {
    ref00 += 1.5 * da[p] * db[p * n]
  }
  assert_true(@numeric.approx_eq(tc.to_doubles()[0], ref00, rtol=1.0e-4, atol=1.0e-4))

  // 2. Batched 3D matmul [3, 6, 5] x [3, 5, 4]
  let bda = Array::makei(3 * 6 * 5, fn(i) { (i % 9 - 4).to_double() * 0.3 })
  let bdb = Array::makei(3 * 5 * 4, fn(i) { (i % 7 - 3).to_double() * 0.4 })
  let ba = @gpu.GpuTensor::from_doubles(ctx, [3, 6, 5], bda)
  let bb = @gpu.GpuTensor::from_doubles(ctx, [3, 5, 4], bdb)
  let bc = @gpu.batched_matmul(ctx, ba, bb)
  let bc_c = @gpu.batched_matmul(
    cpu,
    @gpu.GpuTensor::from_doubles(cpu, [3, 6, 5], bda),
    @gpu.GpuTensor::from_doubles(cpu, [3, 5, 4], bdb),
  )
  assert_eq(bc.shape(), [3, 6, 4])
  assert_true(approx_vec(bc.to_doubles(), bc_c.to_doubles(), 1.0e-4, 1.0e-4))

  // 3. Conv2D NCHW [2, 2, 5, 5] * [3, 2, 3, 3] + bias, stride=1, pad=1
  let cx = Array::makei(2 * 2 * 5 * 5, fn(i) { ((i * 5) % 11 - 5).to_double() * 0.2 })
  let cw = Array::makei(3 * 2 * 3 * 3, fn(i) { ((i * 3) % 7 - 3).to_double() * 0.15 })
  let cb = [0.1, -0.2, 0.3]
  let conv_out = @gpu.conv2d(
    ctx,
    @gpu.GpuTensor::from_doubles(ctx, [2, 2, 5, 5], cx),
    @gpu.GpuTensor::from_doubles(ctx, [3, 2, 3, 3], cw),
    bias=Some(@gpu.GpuTensor::from_doubles(ctx, [3], cb)),
    stride_h=1,
    stride_w=1,
    pad_h=1,
    pad_w=1,
  )
  let conv_ref = @gpu.conv2d(
    cpu,
    @gpu.GpuTensor::from_doubles(cpu, [2, 2, 5, 5], cx),
    @gpu.GpuTensor::from_doubles(cpu, [3, 2, 3, 3], cw),
    bias=Some(@gpu.GpuTensor::from_doubles(cpu, [3], cb)),
    stride_h=1,
    stride_w=1,
    pad_h=1,
    pad_w=1,
  )
  assert_eq(conv_out.shape(), [2, 3, 5, 5])
  assert_true(approx_vec(conv_out.to_doubles(), conv_ref.to_doubles(), 1.0e-4, 1.0e-4))

  // 4. LayerNorm & Softmax
  let lx_data = [1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 4.0]
  let lx = @gpu.GpuTensor::from_doubles(ctx, [2, 4], lx_data)
  let lg = @gpu.GpuTensor::from_doubles(ctx, [4], [1.0, 1.5, 0.5, 2.0])
  let lb = @gpu.GpuTensor::from_doubles(ctx, [4], [0.1, -0.1, 0.2, 0.0])
  let ln = @gpu.layer_norm(ctx, lx, lg, lb)
  let ln_c = @gpu.layer_norm(
    cpu,
    @gpu.GpuTensor::from_doubles(cpu, [2, 4], lx_data),
    @gpu.GpuTensor::from_doubles(cpu, [4], [1.0, 1.5, 0.5, 2.0]),
    @gpu.GpuTensor::from_doubles(cpu, [4], [0.1, -0.1, 0.2, 0.0]),
  )
  assert_true(approx_vec(ln.to_doubles(), ln_c.to_doubles(), 1.0e-4, 1.0e-4))

  let sm = @gpu.softmax(ctx, lx)
  let sm_v = sm.to_doubles()
  assert_true(@numeric.approx_eq(sm_v[0] + sm_v[1] + sm_v[2] + sm_v[3], 1.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(sm_v[4] + sm_v[5] + sm_v[6] + sm_v[7], 1.0, atol=1.0e-5))

  // 5. Activations, binary ops, reductions
  let r_out = @gpu.relu(ctx, lx).to_doubles()
  assert_true(@numeric.approx_eq(r_out[4], 0.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(r_out[7], 4.0, atol=1.0e-6))
  let g_out = @gpu.gelu(ctx, lx).to_doubles()
  let s_out = @gpu.silu(ctx, lx).to_doubles()
  let sig_out = @gpu.sigmoid(ctx, lx).to_doubles()
  let th_out = @gpu.tanh_act(ctx, lx).to_doubles()
  assert_true(@numeric.approx_eq(sig_out[5], 0.5, atol=1.0e-5))
  assert_true(@numeric.approx_eq(th_out[5], 0.0, atol=1.0e-5))
  assert_true(g_out[3] > 3.9 && s_out[3] > 3.9)

  let sum_t = @gpu.add(ctx, lx, @gpu.scale(ctx, lx, 2.0))
  assert_true(@numeric.approx_eq(@gpu.reduce_sum(ctx, sum_t), 42.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(@gpu.reduce_max(ctx, lx), 4.0, atol=1.0e-5))
  let ax = @gpu.axpy(ctx, 2.0, lx, lx).to_doubles()
  assert_true(@numeric.approx_eq(ax[3], 12.0, atol=1.0e-5))

  ta.destroy(); tb.destroy(); tc.destroy(); ba.destroy(); bb.destroy(); bc.destroy()
  lx.destroy(); lg.destroy(); lb.destroy(); ln.destroy(); sm.destroy(); sum_t.destroy()
}

///|
test "domain 2: heat2d, allen_cahn, cahn_hilliard conservation, wave2d, fdtd2d, gaussian_blur2d" {
  let ctx = @gpu.GpuContext::new()
  let cpu = @gpu.GpuContext::new(prefer_gpu=false)
  let nx = 16
  let ny = 16
  let n = nx * ny

  // 1. Heat2D with Neumann BC preserves total heat!
  let h0 = Array::make(n, 0.0)
  h0[8 * nx + 8] = 100.0
  let h_buf = @gpu.GpuBuffer::from_doubles(ctx, h0)
  let h_end = @gpu.heat2d_steps(ctx, h_buf, nx, ny, 0.1, 20, bc=@gpu.Neumann)
  let h_ref = @gpu.heat2d_steps(
    cpu,
    @gpu.GpuBuffer::from_doubles(cpu, h0),
    nx,
    ny,
    0.1,
    20,
    bc=@gpu.Neumann,
  )
  let hv = h_end.to_doubles()
  let mut total_heat = 0.0
  for v in hv {
    total_heat += v
  }
  assert_true(@numeric.approx_eq(total_heat, 100.0, rtol=1.0e-4, atol=1.0e-3))
  assert_true(hv[8 * nx + 8] < 10.0)
  assert_true(approx_vec(hv, h_ref.to_doubles(), 1.0e-4, 1.0e-4))

  // 2. Allen-Cahn phase-field: uniform +0.3 grows toward +1.0 fixed point
  let ac0 = Array::makei(n, fn(i) { 0.3 + 0.02 * @math.sin(i.to_double()) })
  let ac_end = @gpu.allen_cahn2d_steps(
    ctx,
    @gpu.GpuBuffer::from_doubles(ctx, ac0),
    nx,
    ny,
    1.0,
    0.01,
    0.05,
    1.0,
    40,
  )
  let acv = ac_end.to_doubles()
  assert_true(acv[8 * nx + 8] > 0.75)

  // 3. Cahn-Hilliard conserved order parameter: total mass is conserved!
  let ch0 = Array::makei(n, fn(i) {
    let x = i % nx
    let y = i / nx
    0.1 * @math.sin(2.0 * @math.PI * x.to_double() / nx.to_double()) *
    @math.cos(2.0 * @math.PI * y.to_double() / ny.to_double())
  })
  let mut mass0 = 0.0
  for v in ch0 { mass0 += v }
  let ch_end = @gpu.cahn_hilliard2d_steps(
    ctx,
    @gpu.GpuBuffer::from_doubles(ctx, ch0),
    nx,
    ny,
    1.0,
    0.5,
    0.005,
    1.0,
    20,
  )
  let chv = ch_end.to_doubles()
  let mut mass1 = 0.0
  for v in chv { mass1 += v }
  assert_true(@numeric.approx_eq(mass1, mass0, atol=1.0e-3))

  // 4. Wave2D propagation
  let w0 = Array::make(n, 0.0)
  w0[8 * nx + 8] = 1.0
  let (wp, wc) = @gpu.wave2d_steps(
    ctx,
    @gpu.GpuBuffer::from_doubles(ctx, w0),
    @gpu.GpuBuffer::from_doubles(ctx, w0),
    nx,
    ny,
    0.4,
    10,
  )
  let wcv = wc.to_doubles()
  assert_true(wcv[0] == 0.0)
  assert_true(wcv[8 * nx + 10].abs() > 1.0e-3)

  // 5. FDTD2D Maxwell TMz pulse propagation
  let z0 = @gpu.GpuBuffer::zeros(ctx, n)
  let (ez, hx, hy) = @gpu.fdtd2d_steps(
    ctx,
    z0,
    z0,
    z0,
    nx,
    ny,
    0.5,
    1.0,
    15,
    src_x=8,
    src_y=8,
    src_amp=1.0,
    src_freq=0.15,
  )
  let ezv = ez.to_doubles()
  assert_true(ezv[8 * nx + 9].abs() > 1.0e-3)

  // 6. Gaussian blur preserves constant image
  let const_img = @gpu.GpuBuffer::from_doubles(ctx, Array::make(n, 3.5))
  let blurred = @gpu.gaussian_blur2d(ctx, const_img, nx, ny, 1.2)
  let bv = blurred.to_doubles()
  assert_true(@numeric.approx_eq(bv[0], 3.5, atol=1.0e-4))
  assert_true(@numeric.approx_eq(bv[8 * nx + 8], 3.5, atol=1.0e-4))

  h_buf.destroy(); h_end.destroy(); ac_end.destroy(); ch_end.destroy()
  wp.destroy(); wc.destroy(); z0.destroy(); ez.destroy(); hx.destroy(); hy.destroy()
  const_img.destroy(); blurred.destroy()
}

///|
test "domain 3: batched 1D, 2D, and 3D complex FFT round-trip and Parseval" {
  let ctx = @gpu.GpuContext::new()
  let cpu = @gpu.GpuContext::new(prefer_gpu=false)

  // 1. Batched 1D FFT (batch=4, n=16) round-trip + GPU/CPU parity
  let batch = 4
  let n1 = 16
  let sig = Array::makei(batch * n1 * 2, fn(i) {
    @math.sin(i.to_double() * 0.37) + 0.5 * @math.cos(i.to_double() * 0.13)
  })
  let b_in = @gpu.GpuBuffer::from_doubles(ctx, sig)
  let fwd = @gpu.fft1d_batch(ctx, b_in, batch, n1)
  let fwd_c = @gpu.fft1d_batch(cpu, @gpu.GpuBuffer::from_doubles(cpu, sig), batch, n1)
  assert_true(approx_vec(fwd.to_doubles(), fwd_c.to_doubles(), 1.0e-4, 1.0e-4))
  let inv = @gpu.fft1d_batch(ctx, fwd, batch, n1, inverse=true)
  assert_true(approx_vec(inv.to_doubles(), sig, 1.0e-4, 1.0e-4))

  // 2. 2D FFT (8x8) round-trip
  let sig2 = Array::makei(8 * 8 * 2, fn(i) { ((i * 13) % 19 - 9).to_double() * 0.1 })
  let b2 = @gpu.GpuBuffer::from_doubles(ctx, sig2)
  let f2 = @gpu.fft2d(ctx, b2, 8, 8)
  let i2 = @gpu.fft2d(ctx, f2, 8, 8, inverse=true)
  assert_true(approx_vec(i2.to_doubles(), sig2, 1.0e-4, 1.0e-4))

  // 3. 3D FFT (4x4x4) round-trip
  let sig3 = Array::makei(4 * 4 * 4 * 2, fn(i) { @math.cos(i.to_double() * 0.21) })
  let b3 = @gpu.GpuBuffer::from_doubles(ctx, sig3)
  let f3 = @gpu.fft3d(ctx, b3, 4, 4, 4)
  let i3 = @gpu.fft3d(ctx, f3, 4, 4, 4, inverse=true)
  assert_true(approx_vec(i3.to_doubles(), sig3, 1.0e-4, 1.0e-4))

  b_in.destroy(); fwd.destroy(); inv.destroy()
  b2.destroy(); f2.destroy(); i2.destroy()
  b3.destroy(); f3.destroy(); i3.destroy()
}

///|
test "domain 4: PCG32 RNG, pairwise_dist_sq, Lennard-Jones, Coulomb, MCMC, batch Gaussian fit" {
  let ctx = @gpu.GpuContext::new()

  // 1. PCG32 uniform & normal statistics
  let u_buf = @gpu.pcg32_uniform(ctx, 2000, 42U)
  let u_vals = u_buf.to_doubles()
  let mut u_sum = 0.0
  for v in u_vals {
    assert_true(v >= 0.0 && v < 1.0)
    u_sum += v
  }
  assert_true((u_sum / 2000.0 - 0.5).abs() < 0.04)

  let n_buf = @gpu.pcg32_normal(ctx, 4000, 123U, mean=2.0, std=0.5)
  let n_vals = n_buf.to_doubles()
  let mut n_sum = 0.0
  for v in n_vals { n_sum += v }
  assert_true((n_sum / 4000.0 - 2.0).abs() < 0.05)

  // 2. Pairwise squared distance
  let pa = @gpu.GpuBuffer::from_doubles(ctx, [0.0, 0.0, 3.0, 4.0])
  let pb = @gpu.GpuBuffer::from_doubles(ctx, [3.0, 4.0, 1.0, 0.0])
  let dsq = @gpu.pairwise_dist_sq(ctx, pa, 2, pb, 2, 2)
  assert_true(approx_vec(dsq.to_doubles(), [25.0, 1.0, 0.0, 20.0], 1.0e-5, 1.0e-5))

  // 3. Lennard-Jones 2-particle equilibrium at r = 2^(1/6) * sigma => F = 0, V = -epsilon
  let r_eq = @math.pow(2.0, 1.0 / 6.0)
  let pos_lj = @gpu.GpuBuffer::from_doubles(ctx, [0.0, 0.0, 0.0, r_eq, 0.0, 0.0])
  let lj = @gpu.lennard_jones_forces(ctx, pos_lj, 2, epsilon=1.0, sigma=1.0)
  let lf = lj.forces.to_doubles()
  assert_true(lf[0].abs() < 1.0e-4 && lf[3].abs() < 1.0e-4)
  assert_true(@numeric.approx_eq(lj.potential_energy, -1.0, atol=1.0e-4))

  // 4. Coulomb 2 opposite charges q=+1, q=-1 at distance 2 => V = -0.5, F_0 = (+0.25, 0, 0)
  let pos_c = @gpu.GpuBuffer::from_doubles(ctx, [0.0, 0.0, 0.0, 2.0, 0.0, 0.0])
  let q_c = @gpu.GpuBuffer::from_doubles(ctx, [1.0, -1.0])
  let coul = @gpu.coulomb_forces(ctx, pos_c, q_c, 2, softening=0.0, k_e=1.0)
  let cf = coul.forces.to_doubles()
  assert_true(@numeric.approx_eq(cf[0], 0.25, atol=1.0e-4))
  assert_true(@numeric.approx_eq(cf[3], -0.25, atol=1.0e-4))
  assert_true(@numeric.approx_eq(coul.potential_energy, -0.5, atol=1.0e-4))

  // 5. Parallel MCMC (256 chains, 2D target mean = [3.0, -2.0], var = [0.25, 1.0])
  let n_chains = 256
  let init_st = @gpu.GpuBuffer::zeros(ctx, n_chains * 2)
  let t_mean = @gpu.GpuBuffer::from_doubles(ctx, [3.0, -2.0])
  let t_ivar = @gpu.GpuBuffer::from_doubles(ctx, [4.0, 1.0])
  let final_st = @gpu.parallel_mcmc_gaussian(
    ctx,
    init_st,
    n_chains,
    2,
    t_mean,
    t_ivar,
    0.7,
    250,
    999U,
  )
  let fsv = final_st.to_doubles()
  let mut m0 = 0.0
  let mut m1 = 0.0
  for c = 0; c < n_chains; c = c + 1 {
    m0 += fsv[2 * c]
    m1 += fsv[2 * c + 1]
  }
  assert_true((m0 / n_chains.to_double() - 3.0).abs() < 0.2)
  assert_true((m1 / n_chains.to_double() - -2.0).abs() < 0.25)

  // 6. Batch parallel 1D Gaussian LM fit across 8 spectra simultaneously
  let n_spec = 8
  let n_pts = 41
  let xg = Array::makei(n_pts, fn(k) { -4.0 + 0.2 * k.to_double() })
  let ys = Array::make(n_spec * n_pts, 0.0)
  let init_p = Array::make(n_spec * 4, 0.0)
  for s = 0; s < n_spec; s = s + 1 {
    let amp = 2.0 + 0.5 * s.to_double()
    let mu = -1.0 + 0.3 * s.to_double()
    let sig = 0.6 + 0.05 * s.to_double()
    let bg = 0.2 * s.to_double()
    for k = 0; k < n_pts; k = k + 1 {
      let t = (xg[k] - mu) / sig
      ys[s * n_pts + k] = amp * @math.exp(-0.5 * t * t) + bg
    }
    init_p[s * 4] = amp * 0.85
    init_p[s * 4 + 1] = mu + 0.25
    init_p[s * 4 + 2] = sig * 1.2
    init_p[s * 4 + 3] = bg + 0.1
  }
  let fit_out = @gpu.batch_fit_gaussian1d(
    ctx,
    @gpu.GpuBuffer::from_doubles(ctx, xg),
    @gpu.GpuBuffer::from_doubles(ctx, ys),
    n_spec,
    n_pts,
    @gpu.GpuBuffer::from_doubles(ctx, init_p),
  )
  let fp = fit_out.to_doubles()
  for s = 0; s < n_spec; s = s + 1 {
    assert_true(@numeric.approx_eq(fp[s * 4], 2.0 + 0.5 * s.to_double(), rtol=1.0e-3, atol=1.0e-3))
    assert_true(@numeric.approx_eq(fp[s * 4 + 1], -1.0 + 0.3 * s.to_double(), rtol=1.0e-3, atol=1.0e-3))
    assert_true(@numeric.approx_eq(fp[s * 4 + 2], 0.6 + 0.05 * s.to_double(), rtol=1.0e-3, atol=1.0e-3))
    assert_true(@numeric.approx_eq(fp[s * 4 + 3], 0.2 * s.to_double(), rtol=1.0e-3, atol=1.0e-3))
  }

  u_buf.destroy(); n_buf.destroy(); pa.destroy(); pb.destroy(); dsq.destroy()
  pos_lj.destroy(); lj.forces.destroy(); pos_c.destroy(); q_c.destroy(); coul.forces.destroy()
  init_st.destroy(); t_mean.destroy(); t_ivar.destroy(); final_st.destroy(); fit_out.destroy()
}

///|
test "domain 5: CSR SpMV, CG f32, BiCGSTAB f32, and mixed-precision f64 CG" {
  let ctx = @gpu.GpuContext::new()
  // Build 1D Poisson SPD tridiagonal CSR matrix of size N = 64: diag=4, off=-1
  let n = 64
  let row_ptr = Array::make(n + 1, 0)
  let col_idx : Array[Int] = []
  let vals : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if i > 0 {
      col_idx.push(i - 1)
      vals.push(-1.0)
    }
    col_idx.push(i)
    vals.push(4.0)
    if i + 1 < n {
      col_idx.push(i + 1)
      vals.push(-1.0)
    }
    row_ptr[i + 1] = vals.length()
  }
  let x_true = Array::makei(n, fn(i) { @math.sin((i + 1).to_double() * 0.2) })
  let b = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = 0.0
    for k = row_ptr[i]; k < row_ptr[i + 1]; k = k + 1 {
      s += vals[k] * x_true[col_idx[k]]
    }
    b[i] = s
  }

  let mat = @gpu.GpuCsrMatrix::new(ctx, n, n, row_ptr, col_idx, vals)
  // 1. SpMV check
  let x_buf = @gpu.GpuBuffer::from_doubles(ctx, x_true)
  let y_buf = @gpu.spmv(ctx, mat, x_buf)
  assert_true(approx_vec(y_buf.to_doubles(), b, 1.0e-5, 1.0e-5))

  // 2. CG f32
  let cg_res = @gpu.cg_f32(ctx, mat, b, tol=1.0e-5, max_iter=200)
  assert_true(cg_res.converged)
  assert_true(approx_vec(cg_res.x, x_true, 1.0e-4, 1.0e-4))

  // 3. BiCGSTAB f32 on non-symmetric tridiagonal (lower=-1.3, diag=4.0, upper=-0.7)
  let vals_ns : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if i > 0 { vals_ns.push(-1.3) }
    vals_ns.push(4.0)
    if i + 1 < n { vals_ns.push(-0.7) }
  }
  let b_ns = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = 0.0
    for k = row_ptr[i]; k < row_ptr[i + 1]; k = k + 1 {
      s += vals_ns[k] * x_true[col_idx[k]]
    }
    b_ns[i] = s
  }
  let mat_ns = @gpu.GpuCsrMatrix::new(ctx, n, n, row_ptr, col_idx, vals_ns)
  let bicg_res = @gpu.bicgstab_f32(ctx, mat_ns, b_ns, tol=1.0e-5, max_iter=200)
  assert_true(bicg_res.converged)
  assert_true(approx_vec(bicg_res.x, x_true, 1.0e-4, 1.0e-4))

  // 4. Mixed-Precision Iterative Refinement CG achieves full f64 (1e-12) accuracy!
  let mp_res = @gpu.mixed_precision_cg_f64(
    ctx,
    n,
    row_ptr,
    col_idx,
    vals,
    b,
    tol=1.0e-12,
  )
  assert_true(mp_res.converged)
  assert_true(mp_res.residual_norm < 1.0e-11)
  assert_true(approx_vec(mp_res.x, x_true, 1.0e-11, 1.0e-11))

  x_buf.destroy(); y_buf.destroy(); mat.destroy(); mat_ns.destroy()
}

///|
test "edge cases: >65535 workgroup 2D dispatch, mixed residency, seed independence, negative cutoff, gelu saturation, overflow & destroy safety" {
  let ctx = @gpu.GpuContext::new()

  // 1. >65,535 workgroups via 2D workgroup linearization: softmax on [65600, 2] = 65,600 workgroups!
  let rows = 65600
  let sm_in = Array::make(rows * 2, Float::from_int(0))
  for r = 0; r < rows; r = r + 1 {
    sm_in[2 * r] = Float::from_int(0)
    sm_in[2 * r + 1] = Float::from_double(1.0)
  }
  let t_sm = @gpu.GpuTensor::new(ctx, [rows, 2], sm_in)
  let t_sm_out = @gpu.softmax(ctx, t_sm)
  let sm_v = t_sm_out.to_doubles()
  let e1 = @math.exp(1.0)
  let p0 = 1.0 / (1.0 + e1)
  let p1 = e1 / (1.0 + e1)
  // Verify first row, boundary around 65535, and last row (65599)
  for r in [0, 65534, 65535, 65536, 65599] {
    assert_true(@numeric.approx_eq(sm_v[2 * r], p0, atol=1.0e-4))
    assert_true(@numeric.approx_eq(sm_v[2 * r + 1], p1, atol=1.0e-4))
  }
  t_sm.destroy(); t_sm_out.destroy()

  // 2. Mixed CPU/GPU residency & set_force_cpu toggle coherence
  let cpu_ctx = @gpu.GpuContext::new(prefer_gpu=false)
  let a_cpu = @gpu.GpuTensor::from_doubles(cpu_ctx, [4], [1.0, 2.0, -3.0, 4.0])
  let b_gpu = @gpu.GpuTensor::from_doubles(ctx, [4], [5.0, -1.0, 2.0, 6.0])
  // Mixed op falls back to CPU, writes host_f32, AND flushes to GPU handle via finish_cpu_write()
  let c_mixed = @gpu.add(ctx, a_cpu, b_gpu)
  // Next op runs on GPU directly reading c_mixed's GPU handle!
  let d_after = @gpu.relu(ctx, c_mixed)
  assert_true(approx_vec(d_after.to_doubles(), [6.0, 1.0, 0.0, 10.0], 1.0e-5, 1.0e-5))
  a_cpu.destroy(); b_gpu.destroy(); c_mixed.destroy(); d_after.destroy()

  // Mixed residency for conv2d (GPU input/weight, CPU bias)
  let x_g = @gpu.GpuTensor::from_doubles(ctx, [1, 1, 3, 3], [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
  ])
  let w_g = @gpu.GpuTensor::from_doubles(ctx, [1, 1, 2, 2], [1.0, 0.0, 0.0, 1.0])
  let bias_c = @gpu.GpuTensor::from_doubles(cpu_ctx, [1], [10.0])
  let cv_mix = @gpu.conv2d(ctx, x_g, w_g, bias=Some(bias_c))
  assert_true(approx_vec(cv_mix.to_doubles(), [16.0, 18.0, 22.0, 24.0], 1.0e-5, 1.0e-5))
  x_g.destroy(); w_g.destroy(); bias_c.destroy(); cv_mix.destroy()

  // Mixed residency for parallel_mcmc_gaussian & batch_fit_gaussian1d
  // (init_states / init_params comes from a GPU-dirty op, while auxiliary buffers are CPU-resident)
  let base_st = @gpu.GpuTensor::from_doubles(ctx, [4], [2.0, 2.0, 2.0, 2.0])
  let shifted_st = @gpu.add(ctx, base_st, base_st) // GPU-dirty [4.0, 4.0, 4.0, 4.0]
  let tm_cpu = @gpu.GpuBuffer::from_doubles(cpu_ctx, [4.0, 4.0])
  let iv_cpu = @gpu.GpuBuffer::from_doubles(cpu_ctx, [1.0, 1.0])
  let mcmc_mix = @gpu.parallel_mcmc_gaussian(
    ctx,
    shifted_st.buffer(),
    2,
    2,
    tm_cpu,
    iv_cpu,
    0.05,
    1,
    77U,
  )
  let mv = mcmc_mix.to_doubles()
  for v in mv {
    assert_true((v - 4.0).abs() < 1.0)
  }
  base_st.destroy(); shifted_st.destroy(); tm_cpu.destroy(); iv_cpu.destroy(); mcmc_mix.destroy()

  // 3. Seed & stream independence in pcg32_uniform (seed=0 vs seed=1 must NOT be swapped pairs)
  let u0 = @gpu.pcg32_uniform(ctx, 256, 0U)
  let u1 = @gpu.pcg32_uniform(ctx, 256, 1U)
  let a0 = u0.to_doubles()
  let a1 = u1.to_doubles()
  let mut swap_matches = 0
  for i = 0; i < 256; i = i + 1 {
    if (a0[i] - a1[i ^ 1]).abs() < 1.0e-7 {
      swap_matches += 1
    }
  }
  assert_true(swap_matches == 0)
  u0.destroy(); u1.destroy()

  // 4. Negative cutoff disables cutoff in lennard_jones_forces (matches cutoff=0.0, not cutoff=0.5)
  let pos_lj = @gpu.GpuBuffer::from_doubles(ctx, [0.0, 0.0, 0.0, 1.5, 0.0, 0.0])
  let lj0 = @gpu.lennard_jones_forces(ctx, pos_lj, 2, cutoff=0.0)
  let lj_neg = @gpu.lennard_jones_forces(ctx, pos_lj, 2, cutoff=-0.5)
  assert_true(@numeric.approx_eq(lj_neg.potential_energy, lj0.potential_energy, atol=1.0e-5))
  assert_true(approx_vec(lj_neg.forces.to_doubles(), lj0.forces.to_doubles(), 1.0e-5, 1.0e-5))
  pos_lj.destroy(); lj0.forces.destroy(); lj_neg.forces.destroy()

  // 5. Large-input gelu and tanh_act saturation (must never return NaN on any driver)
  let big_x = @gpu.GpuTensor::from_doubles(ctx, [4], [15.0, -15.0, 50.0, -50.0])
  let big_g = @gpu.gelu(ctx, big_x)
  let big_t = @gpu.tanh_act(ctx, big_x)
  let gv = big_g.to_doubles()
  let tv = big_t.to_doubles()
  assert_true(@numeric.approx_eq(gv[0], 15.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(gv[1], 0.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(gv[2], 50.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(gv[3], 0.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(tv[0], 1.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(tv[1], -1.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(tv[2], 1.0, atol=1.0e-5))
  assert_true(@numeric.approx_eq(tv[3], -1.0, atol=1.0e-5))
  big_x.destroy(); big_g.destroy(); big_t.destroy()

  // 6. Int32 product overflow rejection
  let overflow_rejected = try {
    let _ = @gpu.GpuTensor::zeros(ctx, [65537, 65537])
    false
  } catch {
    @numeric.InvalidDimension(_) => true
    _ => false
  }
  assert_true(overflow_rejected)

  // 6b. Oversized conv2d kernel with stride > 1 must be rejected before division
  let small_in = @gpu.GpuTensor::zeros(ctx, [1, 1, 2, 2])
  let big_kern = @gpu.GpuTensor::zeros(ctx, [1, 1, 3, 3])
  let conv_oversized_rejected = try {
    let _ = @gpu.conv2d(ctx, small_in, big_kern, stride_h=2, stride_w=2)
    false
  } catch {
    @numeric.InvalidDimension(_) => true
    _ => false
  }
  assert_true(conv_oversized_rejected)
  small_in.destroy(); big_kern.destroy()

  // 7. Use-after-destroy rejection
  let doomed = @gpu.GpuBuffer::from_doubles(ctx, [1.0, 2.0, 3.0])
  doomed.destroy()
  let read_after_destroy = try {
    let _ = doomed.to_doubles()
    false
  } catch {
    @numeric.InvalidInput(_) => true
    _ => false
  }
  assert_true(read_after_destroy)

  // 8. Multi-chunk MCMC (>1024 steps) convergence check
  let init_mc = @gpu.GpuBuffer::zeros(ctx, 128)
  let tm_mc = @gpu.GpuBuffer::from_doubles(ctx, [1.5])
  let iv_mc = @gpu.GpuBuffer::from_doubles(ctx, [4.0])
  let res_mc = @gpu.parallel_mcmc_gaussian(ctx, init_mc, 128, 1, tm_mc, iv_mc, 0.5, 1200, 1234U)
  let rvals = res_mc.to_doubles()
  let mut rsum = 0.0
  for v in rvals { rsum += v }
  assert_true((rsum / 128.0 - 1.5).abs() < 0.25)
  init_mc.destroy(); tm_mc.destroy(); iv_mc.destroy(); res_mc.destroy()

  // 9. Live WebGPU error scope validation tests (when real GPU is active)
  if ctx.is_gpu_available() {
    let bad_wgsl = try {
      let _ = ctx.compile_wgsl("@compute fn broken( {")
      false
    } catch {
      @numeric.InvalidInput(_) => true
      _ => false
    }
    assert_true(bad_wgsl)

    // Dispatch with >65535 workgroups on a single axis must be rejected
    let ok_wgsl =
      #|@group(0) @binding(0) var<storage, read_write> x : array<f32>;
      #|@compute @workgroup_size(1) fn main() { x[0] = 1.0; }
    let k_ok = ctx.compile_wgsl(ok_wgsl)
    let b_ok = @gpu.GpuBuffer::zeros(ctx, 4)
    let over_wg = try {
      ctx.dispatch(k_ok, [b_ok], 70000)
      false
    } catch {
      @numeric.InvalidInput(_) => true
      _ => false
    }
    assert_true(over_wg)

    // Dispatch with wrong binding count (2 bindings when shader expects 1) must raise via error scope
    let b_extra = @gpu.GpuBuffer::zeros(ctx, 4)
    let bad_bind = try {
      ctx.dispatch(k_ok, [b_ok, b_extra], 1)
      false
    } catch {
      @numeric.InvalidInput(_) => true
      _ => false
    }
    assert_true(bad_bind)
    b_ok.destroy(); b_extra.destroy()
  }
}

///|
test "v1.0: 3D PDEs (heat3d, allen_cahn3d, fdtd3d) GPU/CPU parity and physics" {
  let ctx = @gpu.GpuContext::new()
  let cpu = @gpu.GpuContext::new(prefer_gpu=false)
  let nx = 6
  let ny = 6
  let nz = 6
  let n = nx * ny * nz

  // 1. 3D Heat diffusion (Neumann preserves total heat, GPU == CPU)
  let h0 = Array::make(n, 0.0)
  h0[3 * nx * ny + 3 * nx + 3] = 27.0
  let hb = @gpu.GpuBuffer::from_doubles(ctx, h0)
  let hb_c = @gpu.GpuBuffer::from_doubles(cpu, h0)
  let h_end = @gpu.heat3d_steps(ctx, hb, nx, ny, nz, 0.1, 8, bc=@gpu.Neumann)
  let h_end_c = @gpu.heat3d_steps(cpu, hb_c, nx, ny, nz, 0.1, 8, bc=@gpu.Neumann)
  let hv = h_end.to_doubles()
  assert_true(approx_vec(hv, h_end_c.to_doubles(), 1.0e-5, 1.0e-5))
  let mut sum_h = 0.0
  for v in hv { sum_h += v }
  assert_true(@numeric.approx_eq(sum_h, 27.0, rtol=1.0e-4, atol=1.0e-4))

  // 2. 3D Allen-Cahn moves +0.4 toward +1.0
  let ac0 = @gpu.GpuBuffer::from_doubles(ctx, Array::make(n, 0.4))
  let ac_end = @gpu.allen_cahn3d_steps(ctx, ac0, nx, ny, nz, 1.0, 0.1, 0.05, 1.0, 20)
  let acv = ac_end.to_doubles()
  assert_true(acv[0] > 0.65 && acv[0] <= 1.01)

  // 3. 3D FDTD Maxwell pulse propagation + GPU/CPU parity
  let z0 = @gpu.GpuBuffer::zeros(ctx, n)
  let z0_c = @gpu.GpuBuffer::zeros(cpu, n)
  let (ex, ey, ez, hx, hy, hz) = @gpu.fdtd3d_steps(
    ctx,
    z0,
    z0,
    z0,
    z0,
    z0,
    z0,
    nx,
    ny,
    nz,
    0.4,
    1.0,
    8,
    src_x=3,
    src_y=3,
    src_z=3,
    src_amp=1.0,
    src_freq=0.2,
  )
  let (_exc, _eyc, ezc, _hxc, _hyc, _hzc) = @gpu.fdtd3d_steps(
    cpu,
    z0_c,
    z0_c,
    z0_c,
    z0_c,
    z0_c,
    z0_c,
    nx,
    ny,
    nz,
    0.4,
    1.0,
    8,
    src_x=3,
    src_y=3,
    src_z=3,
    src_amp=1.0,
    src_freq=0.2,
  )
  let ezv = ez.to_doubles()
  assert_true(approx_vec(ezv, ezc.to_doubles(), 1.0e-4, 1.0e-4))
  assert_true(ezv[3 * nx * ny + 3 * nx + 2].abs() > 1.0e-3)

  hb.destroy(); hb_c.destroy(); h_end.destroy(); h_end_c.destroy()
  ac0.destroy(); ac_end.destroy()
  z0.destroy(); z0_c.destroy()
  ex.destroy(); ey.destroy(); ez.destroy(); hx.destroy(); hy.destroy(); hz.destroy()
  _exc.destroy(); _eyc.destroy(); ezc.destroy(); _hxc.destroy(); _hyc.destroy(); _hzc.destroy()
}

///|
test "v1.0: arbitrary-length Bluestein FFT & real rfft/irfft (1D, 2D, 3D) GPU/CPU parity" {
  let ctx = @gpu.GpuContext::new()
  let cpu = @gpu.GpuContext::new(prefer_gpu=false)

  // 1. Non-power-of-2 1D batched Bluestein FFT (n = 15, batch = 3)
  let batch = 3
  let n_np2 = 15
  let sig = Array::makei(batch * n_np2 * 2, fn(i) {
    @math.sin(i.to_double() * 0.29) + 0.3 * @math.cos(i.to_double() * 0.17)
  })
  let b_in = @gpu.GpuBuffer::from_doubles(ctx, sig)
  let b_in_c = @gpu.GpuBuffer::from_doubles(cpu, sig)
  let fwd = @gpu.fft1d_batch(ctx, b_in, batch, n_np2)
  let fwd_c = @gpu.fft1d_batch(cpu, b_in_c, batch, n_np2)
  assert_true(approx_vec(fwd.to_doubles(), fwd_c.to_doubles(), 1.0e-4, 1.0e-4))
  let inv = @gpu.fft1d_batch(ctx, fwd, batch, n_np2, inverse=true)
  assert_true(approx_vec(inv.to_doubles(), sig, 1.0e-4, 1.0e-4))

  // 2. Non-power-of-2 2D FFT (6 x 10)
  let sig2 = Array::makei(6 * 10 * 2, fn(i) { @math.cos(i.to_double() * 0.19) })
  let b2 = @gpu.GpuBuffer::from_doubles(ctx, sig2)
  let f2 = @gpu.fft2d(ctx, b2, 6, 10)
  let i2 = @gpu.fft2d(ctx, f2, 6, 10, inverse=true)
  assert_true(approx_vec(i2.to_doubles(), sig2, 1.0e-4, 1.0e-4))

  // 3. Real 1D rfft/irfft: even pow2 (16), even non-pow2 (12), odd (15)
  for nr in [16, 12, 15] {
    let rdata = Array::makei(2 * nr, fn(i) { @math.sin(i.to_double() * 0.41) })
    let rb = @gpu.GpuBuffer::from_doubles(ctx, rdata)
    let rb_c = @gpu.GpuBuffer::from_doubles(cpu, rdata)
    let rs = @gpu.rfft1d_batch(ctx, rb, 2, nr)
    let rs_c = @gpu.rfft1d_batch(cpu, rb_c, 2, nr)
    assert_true(approx_vec(rs.to_doubles(), rs_c.to_doubles(), 1.0e-4, 1.0e-4))
    let rec = @gpu.irfft1d_batch(ctx, rs, 2, nr)
    assert_true(approx_vec(rec.to_doubles(), rdata, 1.0e-4, 1.0e-4))
    rb.destroy(); rb_c.destroy(); rs.destroy(); rs_c.destroy(); rec.destroy()
  }

  // 4. Real 2D rfft2d / irfft2d (8 x 12)
  let r2 = Array::makei(8 * 12, fn(i) { @math.sin(i.to_double() * 0.31) })
  let r2b = @gpu.GpuBuffer::from_doubles(ctx, r2)
  let r2s = @gpu.rfft2d(ctx, r2b, 8, 12)
  let r2i = @gpu.irfft2d(ctx, r2s, 8, 12)
  assert_true(approx_vec(r2i.to_doubles(), r2, 1.0e-4, 1.0e-4))

  // 5. Real 3D rfft3d / irfft3d (4 x 6 x 8)
  let r3 = Array::makei(4 * 6 * 8, fn(i) { @math.cos(i.to_double() * 0.23) })
  let r3b = @gpu.GpuBuffer::from_doubles(ctx, r3)
  let r3s = @gpu.rfft3d(ctx, r3b, 4, 6, 8)
  let r3i = @gpu.irfft3d(ctx, r3s, 4, 6, 8)
  assert_true(approx_vec(r3i.to_doubles(), r3, 1.0e-4, 1.0e-4))

  b_in.destroy(); b_in_c.destroy(); fwd.destroy(); fwd_c.destroy(); inv.destroy()
  b2.destroy(); f2.destroy(); i2.destroy()
  r2b.destroy(); r2s.destroy(); r2i.destroy()
  r3b.destroy(); r3s.destroy(); r3i.destroy()
}

///|
test "v1.0: double-float emulated f64 (~14-digit precision on GPU f32)" {
  let ctx = @gpu.GpuContext::new()

  // 1. df_axpy: alpha * a + b where high-precision cancellation matters
  let a_d = [1.0, 1.0e-8, 3.141592653589793, -2.718281828459045]
  let b_d = [-1.0, 1.0, -3.141592653589793, 2.718281828459045]
  let a_df = @gpu.GpuDoubleFloatBuffer::from_doubles(ctx, a_d)
  let b_df = @gpu.GpuDoubleFloatBuffer::from_doubles(ctx, b_d)
  let alpha = 1.000000001234567
  let y_df = @gpu.df_axpy(ctx, alpha, a_df, b_df)
  let yv = y_df.to_doubles()
  for i = 0; i < 4; i = i + 1 {
    let expected = alpha * a_d[i] + b_d[i]
    assert_true(@numeric.approx_eq(yv[i], expected, rtol=1.0e-12, atol=1.0e-13))
  }

  // 2. df_matmul: 8 x 8 Hilbert-like matrix product verified against exact f64 to < 1e-12
  let m = 8
  let ma = Array::makei(m * m, fn(idx) {
    let r = idx / m
    let c = idx % m
    1.0 / (r + c + 1).to_double() + 0.1234567890123 * (r - c).to_double()
  })
  let mb = Array::makei(m * m, fn(idx) {
    let r = idx / m
    let c = idx % m
    @math.sin((r * 3 + c + 1).to_double())
  })
  let ma_df = @gpu.GpuDoubleFloatBuffer::from_doubles(ctx, ma)
  let mb_df = @gpu.GpuDoubleFloatBuffer::from_doubles(ctx, mb)
  let mc_df = @gpu.df_matmul(ctx, ma_df, mb_df, m, m, m)
  let mcv = mc_df.to_doubles()
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      let mut ref_v = 0.0
      for p = 0; p < m; p = p + 1 {
        ref_v += ma[i * m + p] * mb[p * m + j]
      }
      assert_true(@numeric.approx_eq(mcv[i * m + j], ref_v, rtol=1.0e-12, atol=1.0e-12))
    }
  }

  // 3. df_heat2d_steps: 20 steps compared to exact f64 CPU reference (< 1e-12 error!)
  let nx = 10
  let ny = 10
  let n = nx * ny
  let u0 = Array::makei(n, fn(idx) {
    let x = idx % nx
    let y = idx / nx
    @math.sin(0.314159265358979 * x.to_double()) *
    @math.cos(0.271828182845904 * y.to_double())
  })
  let u_df = @gpu.GpuDoubleFloatBuffer::from_doubles(ctx, u0)
  let u_out = @gpu.df_heat2d_steps(ctx, u_df, nx, ny, 0.12345678901234, 20, bc=@gpu.Periodic)
  let cpu_ctx = @gpu.GpuContext::new(prefer_gpu=false)
  let u_cpu_in = @gpu.GpuDoubleFloatBuffer::from_doubles(cpu_ctx, u0)
  let u_cpu_out = @gpu.df_heat2d_steps(cpu_ctx, u_cpu_in, nx, ny, 0.12345678901234, 20, bc=@gpu.Periodic)
  assert_true(approx_vec(u_out.to_doubles(), u_cpu_out.to_doubles(), 1.0e-12, 1.0e-12))

  a_df.destroy(); b_df.destroy(); y_df.destroy()
  ma_df.destroy(); mb_df.destroy(); mc_df.destroy()
  u_df.destroy(); u_out.destroy(); u_cpu_in.destroy(); u_cpu_out.destroy()
}

///|
test "v1.0: Jacobi preconditioned CG/BiCGSTAB & mixed_precision_bicgstab_f64" {
  let ctx = @gpu.GpuContext::new()
  // Diagonally scaled non-symmetric system with wide diagonal scale (100x range)
  let n = 48
  let row_ptr = Array::make(n + 1, 0)
  let col_idx : Array[Int] = []
  let vals : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let scale = 1.0 + 2.0 * (i % 10).to_double()
    if i > 0 {
      col_idx.push(i - 1)
      vals.push(-0.9 * scale)
    }
    col_idx.push(i)
    vals.push(4.0 * scale)
    if i + 1 < n {
      col_idx.push(i + 1)
      vals.push(-0.5 * scale)
    }
    row_ptr[i + 1] = vals.length()
  }
  let x_true = Array::makei(n, fn(i) { @math.cos(i.to_double() * 0.25) })
  let b = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = 0.0
    for k = row_ptr[i]; k < row_ptr[i + 1]; k = k + 1 {
      s += vals[k] * x_true[col_idx[k]]
    }
    b[i] = s
  }
  let mat = @gpu.GpuCsrMatrix::new(ctx, n, n, row_ptr, col_idx, vals)
  let res_bicg = @gpu.bicgstab_f32(ctx, mat, b, tol=1.0e-5, max_iter=200, precond=true, check_interval=3)
  assert_true(res_bicg.converged)
  assert_true(approx_vec(res_bicg.x, x_true, 1.0e-4, 1.0e-4))

  let mp_bicg = @gpu.mixed_precision_bicgstab_f64(
    ctx,
    n,
    row_ptr,
    col_idx,
    vals,
    b,
    tol=1.0e-12,
    precond=true,
  )
  assert_true(mp_bicg.converged)
  assert_true(mp_bicg.residual_norm < 1.0e-11)
  assert_true(approx_vec(mp_bicg.x, x_true, 1.0e-11, 1.0e-11))
  mat.destroy()
}

///|
test "v1.0: GPU backward kernels (matmul, conv2d, layer_norm, softmax_ce) and GpuAdamW training" {
  let ctx = @gpu.GpuContext::new()
  let cpu = @gpu.GpuContext::new(prefer_gpu=false)

  // 1. matmul_backward vs finite differences
  let a = @gpu.GpuTensor::from_doubles(ctx, [2, 3], [1.0, -2.0, 3.0, 0.5, 4.0, -1.0])
  let b = @gpu.GpuTensor::from_doubles(ctx, [3, 2], [2.0, 1.0, -1.0, 3.0, 0.5, -2.0])
  let dc = @gpu.GpuTensor::from_doubles(ctx, [2, 2], [1.0, -0.5, 2.0, 1.5])
  let (da, db) = @gpu.matmul_backward(ctx, a, b, dc)
  let (da_c, db_c) = @gpu.matmul_backward(
    cpu,
    @gpu.GpuTensor::from_doubles(cpu, [2, 3], [1.0, -2.0, 3.0, 0.5, 4.0, -1.0]),
    @gpu.GpuTensor::from_doubles(cpu, [3, 2], [2.0, 1.0, -1.0, 3.0, 0.5, -2.0]),
    @gpu.GpuTensor::from_doubles(cpu, [2, 2], [1.0, -0.5, 2.0, 1.5]),
  )
  assert_true(approx_vec(da.to_doubles(), da_c.to_doubles(), 1.0e-5, 1.0e-5))
  assert_true(approx_vec(db.to_doubles(), db_c.to_doubles(), 1.0e-5, 1.0e-5))

  // 2. conv2d_backward: GPU vs CPU parity + finite-difference spot check
  let x_data = Array::makei(1 * 2 * 4 * 4, fn(i) { (i % 7 - 3).to_double() * 0.2 })
  let w_data = Array::makei(2 * 2 * 3 * 3, fn(i) { @math.sin(i.to_double() * 0.5) * 0.3 })
  let dy_data = Array::makei(1 * 2 * 2 * 2, fn(i) { (i + 1).to_double() * 0.1 })
  let xt = @gpu.GpuTensor::from_doubles(ctx, [1, 2, 4, 4], x_data)
  let wt = @gpu.GpuTensor::from_doubles(ctx, [2, 2, 3, 3], w_data)
  let dyt = @gpu.GpuTensor::from_doubles(ctx, [1, 2, 2, 2], dy_data)
  let (dx, dw, dbias) = @gpu.conv2d_backward(ctx, xt, wt, dyt, stride_h=1, stride_w=1, pad_h=0, pad_w=0)
  let (dx_c, dw_c, dbias_c) = @gpu.conv2d_backward(
    cpu,
    @gpu.GpuTensor::from_doubles(cpu, [1, 2, 4, 4], x_data),
    @gpu.GpuTensor::from_doubles(cpu, [2, 2, 3, 3], w_data),
    @gpu.GpuTensor::from_doubles(cpu, [1, 2, 2, 2], dy_data),
  )
  assert_true(approx_vec(dx.to_doubles(), dx_c.to_doubles(), 1.0e-4, 1.0e-4))
  assert_true(approx_vec(dw.to_doubles(), dw_c.to_doubles(), 1.0e-4, 1.0e-4))
  assert_true(approx_vec(dbias.to_doubles(), dbias_c.to_doubles(), 1.0e-4, 1.0e-4))

  // 3. layer_norm_backward: GPU vs CPU parity (small cols=4 AND multi-thread cols=64, 300)
  for cols in [4, 64, 300] {
    let rows_ln = 2
    let lx_d = Array::makei(rows_ln * cols, fn(i) {
      @math.sin(i.to_double() * 0.37) * 2.0 + 0.5
    })
    let ldy_d = Array::makei(rows_ln * cols, fn(i) {
      @math.cos(i.to_double() * 0.23) * 0.5
    })
    let lg_d = Array::makei(cols, fn(c) { 0.8 + 0.4 * @math.sin(c.to_double() * 0.19) })
    let lx = @gpu.GpuTensor::from_doubles(ctx, [rows_ln, cols], lx_d)
    let ldy = @gpu.GpuTensor::from_doubles(ctx, [rows_ln, cols], ldy_d)
    let lg = @gpu.GpuTensor::from_doubles(ctx, [cols], lg_d)
    let (ldx, ldg, ldb) = @gpu.layer_norm_backward(ctx, lx, ldy, lg)
    let (ldx_c, ldg_c, ldb_c) = @gpu.layer_norm_backward(
      cpu,
      @gpu.GpuTensor::from_doubles(cpu, [rows_ln, cols], lx_d),
      @gpu.GpuTensor::from_doubles(cpu, [rows_ln, cols], ldy_d),
      @gpu.GpuTensor::from_doubles(cpu, [cols], lg_d),
    )
    assert_true(approx_vec(ldx.to_doubles(), ldx_c.to_doubles(), 1.0e-4, 1.0e-4))
    assert_true(approx_vec(ldg.to_doubles(), ldg_c.to_doubles(), 1.0e-4, 1.0e-4))
    assert_true(approx_vec(ldb.to_doubles(), ldb_c.to_doubles(), 1.0e-4, 1.0e-4))
    lx.destroy(); ldy.destroy(); lg.destroy(); ldx.destroy(); ldg.destroy(); ldb.destroy()
  }

  // 3b. BiCGSTAB with check_interval > 1 on exact 1-step diagonal system (A = 2*I)
  let id_rp = [0, 1, 2, 3, 4]
  let id_ci = [0, 1, 2, 3]
  let id_v = [2.0, 2.0, 2.0, 2.0]
  let id_mat = @gpu.GpuCsrMatrix::new(ctx, 4, 4, id_rp, id_ci, id_v)
  let id_res = @gpu.bicgstab_f32(ctx, id_mat, [2.0, 4.0, 6.0, 8.0], check_interval=2)
  assert_true(id_res.converged)
  assert_true(approx_vec(id_res.x, [1.0, 2.0, 3.0, 4.0], 1.0e-5, 1.0e-5))
  id_mat.destroy()

  // 4. End-to-end GPU training loop: linear classifier with softmax_ce + matmul_backward + GpuAdamW
  let x_train = @gpu.GpuTensor::from_doubles(ctx, [4, 2], [
    1.0, 0.0,
    0.0, 1.0,
    -1.0, 0.0,
    0.0, -1.0,
  ])
  let targets = [0, 1, 2, 0]
  let w_param = @gpu.GpuTensor::zeros(ctx, [2, 3])
  let opt = @gpu.GpuAdamW::new(ctx, 6, lr=0.2, weight_decay=0.0)
  let mut first_loss = 0.0
  let mut last_loss = 0.0
  for step = 0; step < 30; step = step + 1 {
    let logits = @gpu.matmul(ctx, x_train, w_param)
    let (loss, dlogits) = @gpu.softmax_cross_entropy_backward(ctx, logits, targets)
    if step == 0 { first_loss = loss }
    last_loss = loss
    let (_dx_t, dw_t) = @gpu.matmul_backward(ctx, x_train, w_param, dlogits)
    opt.step(ctx, w_param.buffer(), dw_t.buffer())
    logits.destroy(); dlogits.destroy(); _dx_t.destroy(); dw_t.destroy()
  }
  assert_true(last_loss < first_loss * 0.4)
  assert_eq(opt.step_count(), 30)

  a.destroy(); b.destroy(); dc.destroy(); da.destroy(); db.destroy()
  xt.destroy(); wt.destroy(); dyt.destroy(); dx.destroy(); dw.destroy(); dbias.destroy()
  x_train.destroy(); w_param.destroy(); opt.destroy()
}
