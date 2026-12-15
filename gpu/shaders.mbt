///|
/// Production WGSL compute shaders for all 5 scientific computing domains in `gpu`.
///
/// Every shader strictly obeys WebGPU 1.0 uniform-control-flow (`workgroupBarrier`) and
/// 16-byte uniform struct alignment rules, and can be inspected via `wgsl_shader(name)`.

///|
/// Shared-memory 4x4 register-tiled 2D matrix multiplication `C = alpha * A * B + beta * C`
/// (16x16 workgroup computing a 64x64 output tile with vec4<f32> FMA register blocking).
/// Bindings: 0=A (read), 1=B (read), 2=C (read_write), 3=Params(uniform: M, N, K, alpha_bits, beta_bits, 0, 0, 0)
const WGSL_MATMUL_TILED : String =
  #|struct Params {
  #|  M : u32,
  #|  N : u32,
  #|  K : u32,
  #|  alpha_bits : u32,
  #|  beta_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a : array<f32>;
  #|@group(0) @binding(1) var<storage, read> b : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> c : array<f32>;
  #|@group(0) @binding(3) var<uniform> params : Params;
  #|
  #|var<workgroup> tileA : array<f32, 1024>;
  #|var<workgroup> tileB : array<f32, 1024>;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|) {
  #|  let M = params.M;
  #|  let N = params.N;
  #|  let K = params.K;
  #|  let lrow = lid.y;
  #|  let lcol = lid.x;
  #|  let row0 = wid.y * 64u + lrow * 4u;
  #|  let col0 = wid.x * 64u + lcol * 4u;
  #|  var c0 = vec4<f32>(0.0);
  #|  var c1 = vec4<f32>(0.0);
  #|  var c2 = vec4<f32>(0.0);
  #|  var c3 = vec4<f32>(0.0);
  #|  let num_tiles = (K + 15u) / 16u;
  #|  for (var t : u32 = 0u; t < num_tiles; t = t + 1u) {
  #|    let k_base = t * 16u;
  #|    let a_col = k_base + lcol;
  #|    for (var dr : u32 = 0u; dr < 4u; dr = dr + 1u) {
  #|      let gr = row0 + dr;
  #|      let tr = lrow * 4u + dr;
  #|      if (gr < M && a_col < K) {
  #|        tileA[tr * 16u + lcol] = a[gr * K + a_col];
  #|      } else {
  #|        tileA[tr * 16u + lcol] = 0.0;
  #|      }
  #|    }
  #|    let b_row = k_base + lrow;
  #|    for (var dc : u32 = 0u; dc < 4u; dc = dc + 1u) {
  #|      let gc = col0 + dc;
  #|      let tc = lcol * 4u + dc;
  #|      if (b_row < K && gc < N) {
  #|        tileB[lrow * 64u + tc] = b[b_row * N + gc];
  #|      } else {
  #|        tileB[lrow * 64u + tc] = 0.0;
  #|      }
  #|    }
  #|    workgroupBarrier();
  #|    let a_r = lrow * 4u;
  #|    let b_c = lcol * 4u;
  #|    for (var k : u32 = 0u; k < 16u; k = k + 1u) {
  #|      let bb = k * 64u + b_c;
  #|      let bv = vec4<f32>(tileB[bb], tileB[bb + 1u], tileB[bb + 2u], tileB[bb + 3u]);
  #|      c0 = fma(vec4<f32>(tileA[(a_r + 0u) * 16u + k]), bv, c0);
  #|      c1 = fma(vec4<f32>(tileA[(a_r + 1u) * 16u + k]), bv, c1);
  #|      c2 = fma(vec4<f32>(tileA[(a_r + 2u) * 16u + k]), bv, c2);
  #|      c3 = fma(vec4<f32>(tileA[(a_r + 3u) * 16u + k]), bv, c3);
  #|    }
  #|    workgroupBarrier();
  #|  }
  #|  let alpha = bitcast<f32>(params.alpha_bits);
  #|  let beta = bitcast<f32>(params.beta_bits);
  #|  var rows = array<vec4<f32>, 4>(c0, c1, c2, c3);
  #|  for (var dr : u32 = 0u; dr < 4u; dr = dr + 1u) {
  #|    let gr = row0 + dr;
  #|    if (gr < M) {
  #|      let rv = rows[dr];
  #|      let base = gr * N + col0;
  #|      if (col0 + 0u < N) { c[base + 0u] = select(alpha * rv.x + beta * c[base + 0u], alpha * rv.x, beta == 0.0); }
  #|      if (col0 + 1u < N) { c[base + 1u] = select(alpha * rv.y + beta * c[base + 1u], alpha * rv.y, beta == 0.0); }
  #|      if (col0 + 2u < N) { c[base + 2u] = select(alpha * rv.z + beta * c[base + 2u], alpha * rv.z, beta == 0.0); }
  #|      if (col0 + 3u < N) { c[base + 3u] = select(alpha * rv.w + beta * c[base + 3u], alpha * rv.w, beta == 0.0); }
  #|    }
  #|  }
  #|}

///|
/// Batched 4x4 register-tiled 3D matrix multiplication `[B, M, K] * [B, K, N] -> [B, M, N]`.
const WGSL_BATCHED_MATMUL : String =
  #|struct Params {
  #|  B : u32,
  #|  M : u32,
  #|  N : u32,
  #|  K : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a : array<f32>;
  #|@group(0) @binding(1) var<storage, read> b : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> c : array<f32>;
  #|@group(0) @binding(3) var<uniform> params : Params;
  #|
  #|var<workgroup> tileA : array<f32, 1024>;
  #|var<workgroup> tileB : array<f32, 1024>;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|) {
  #|  let batch = wid.z;
  #|  let M = params.M;
  #|  let N = params.N;
  #|  let K = params.K;
  #|  let lrow = lid.y;
  #|  let lcol = lid.x;
  #|  let row0 = wid.y * 64u + lrow * 4u;
  #|  let col0 = wid.x * 64u + lcol * 4u;
  #|  let a_off = batch * M * K;
  #|  let b_off = batch * K * N;
  #|  let c_off = batch * M * N;
  #|  var c0 = vec4<f32>(0.0);
  #|  var c1 = vec4<f32>(0.0);
  #|  var c2 = vec4<f32>(0.0);
  #|  var c3 = vec4<f32>(0.0);
  #|  let num_tiles = (K + 15u) / 16u;
  #|  for (var t : u32 = 0u; t < num_tiles; t = t + 1u) {
  #|    let k_base = t * 16u;
  #|    let a_col = k_base + lcol;
  #|    for (var dr : u32 = 0u; dr < 4u; dr = dr + 1u) {
  #|      let gr = row0 + dr;
  #|      let tr = lrow * 4u + dr;
  #|      if (batch < params.B && gr < M && a_col < K) {
  #|        tileA[tr * 16u + lcol] = a[a_off + gr * K + a_col];
  #|      } else {
  #|        tileA[tr * 16u + lcol] = 0.0;
  #|      }
  #|    }
  #|    let b_row = k_base + lrow;
  #|    for (var dc : u32 = 0u; dc < 4u; dc = dc + 1u) {
  #|      let gc = col0 + dc;
  #|      let tc = lcol * 4u + dc;
  #|      if (batch < params.B && b_row < K && gc < N) {
  #|        tileB[lrow * 64u + tc] = b[b_off + b_row * N + gc];
  #|      } else {
  #|        tileB[lrow * 64u + tc] = 0.0;
  #|      }
  #|    }
  #|    workgroupBarrier();
  #|    let a_r = lrow * 4u;
  #|    let b_c = lcol * 4u;
  #|    for (var k : u32 = 0u; k < 16u; k = k + 1u) {
  #|      let bb = k * 64u + b_c;
  #|      let bv = vec4<f32>(tileB[bb], tileB[bb + 1u], tileB[bb + 2u], tileB[bb + 3u]);
  #|      c0 = fma(vec4<f32>(tileA[(a_r + 0u) * 16u + k]), bv, c0);
  #|      c1 = fma(vec4<f32>(tileA[(a_r + 1u) * 16u + k]), bv, c1);
  #|      c2 = fma(vec4<f32>(tileA[(a_r + 2u) * 16u + k]), bv, c2);
  #|      c3 = fma(vec4<f32>(tileA[(a_r + 3u) * 16u + k]), bv, c3);
  #|    }
  #|    workgroupBarrier();
  #|  }
  #|  if (batch < params.B) {
  #|    var rows = array<vec4<f32>, 4>(c0, c1, c2, c3);
  #|    for (var dr : u32 = 0u; dr < 4u; dr = dr + 1u) {
  #|      let gr = row0 + dr;
  #|      if (gr < M) {
  #|        let rv = rows[dr];
  #|        let base = c_off + gr * N + col0;
  #|        if (col0 + 0u < N) { c[base + 0u] = rv.x; }
  #|        if (col0 + 1u < N) { c[base + 1u] = rv.y; }
  #|        if (col0 + 2u < N) { c[base + 2u] = rv.z; }
  #|        if (col0 + 3u < N) { c[base + 3u] = rv.w; }
  #|      }
  #|    }
  #|  }
  #|}

///|
/// 2D NCHW convolution with stride, padding, and optional bias.
const WGSL_CONV2D_NCHW : String =
  #|struct Params {
  #|  batch : u32,
  #|  c_in : u32,
  #|  h_in : u32,
  #|  w_in : u32,
  #|  c_out : u32,
  #|  kh : u32,
  #|  kw : u32,
  #|  sh : u32,
  #|  sw : u32,
  #|  ph : u32,
  #|  pw : u32,
  #|  has_bias : u32,
  #|  h_out : u32,
  #|  w_out : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read> w : array<f32>;
  #|@group(0) @binding(2) var<storage, read> bias : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> y : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let total = p.batch * p.c_out * p.h_out * p.w_out;
  #|  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (idx >= total) { return; }
  #|  let ow = idx % p.w_out;
  #|  let tmp1 = idx / p.w_out;
  #|  let oh = tmp1 % p.h_out;
  #|  let tmp2 = tmp1 / p.h_out;
  #|  let oc = tmp2 % p.c_out;
  #|  let n = tmp2 / p.c_out;
  #|  var acc : f32 = 0.0;
  #|  if (p.has_bias != 0u) { acc = bias[oc]; }
  #|  let ih0 = i32(oh * p.sh) - i32(p.ph);
  #|  let iw0 = i32(ow * p.sw) - i32(p.pw);
  #|  for (var ic : u32 = 0u; ic < p.c_in; ic = ic + 1u) {
  #|    let x_base = (n * p.c_in + ic) * p.h_in * p.w_in;
  #|    let w_base = (oc * p.c_in + ic) * p.kh * p.kw;
  #|    for (var r : u32 = 0u; r < p.kh; r = r + 1u) {
  #|      let ih = ih0 + i32(r);
  #|      if (ih >= 0 && ih < i32(p.h_in)) {
  #|        let xr = x_base + u32(ih) * p.w_in;
  #|        let wr = w_base + r * p.kw;
  #|        for (var s : u32 = 0u; s < p.kw; s = s + 1u) {
  #|          let iw = iw0 + i32(s);
  #|          if (iw >= 0 && iw < i32(p.w_in)) {
  #|            acc = fma(x[xr + u32(iw)], w[wr + s], acc);
  #|          }
  #|        }
  #|      }
  #|    }
  #|  }
  #|  y[idx] = acc;
  #|}

///|
/// Per-row LayerNorm over `[rows, cols]` with workgroup parallel reduction.
const WGSL_LAYER_NORM : String =
  #|struct Params {
  #|  rows : u32,
  #|  cols : u32,
  #|  eps_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read> gamma : array<f32>;
  #|@group(0) @binding(2) var<storage, read> beta : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> y : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|var<workgroup> sh_sum : array<f32, 64>;
  #|var<workgroup> sh_sq  : array<f32, 64>;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let row = wid.y * nwg.x + wid.x;
  #|  let tid = lid.x;
  #|  let cols = p.cols;
  #|  let base = row * cols;
  #|  var s : f32 = 0.0;
  #|  if (row < p.rows) {
  #|    for (var j : u32 = tid; j < cols; j = j + 64u) {
  #|      s = s + x[base + j];
  #|    }
  #|  }
  #|  sh_sum[tid] = s;
  #|  workgroupBarrier();
  #|  for (var stride : u32 = 32u; stride > 0u; stride = stride >> 1u) {
  #|    if (tid < stride) { sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride]; }
  #|    workgroupBarrier();
  #|  }
  #|  let mean = sh_sum[0] / f32(cols);
  #|  var sq : f32 = 0.0;
  #|  if (row < p.rows) {
  #|    for (var j : u32 = tid; j < cols; j = j + 64u) {
  #|      let d = x[base + j] - mean;
  #|      sq = fma(d, d, sq);
  #|    }
  #|  }
  #|  sh_sq[tid] = sq;
  #|  workgroupBarrier();
  #|  for (var stride : u32 = 32u; stride > 0u; stride = stride >> 1u) {
  #|    if (tid < stride) { sh_sq[tid] = sh_sq[tid] + sh_sq[tid + stride]; }
  #|    workgroupBarrier();
  #|  }
  #|  let eps = bitcast<f32>(p.eps_bits);
  #|  let inv_std = inverseSqrt(sh_sq[0] / f32(cols) + eps);
  #|  if (row < p.rows) {
  #|    for (var j : u32 = tid; j < cols; j = j + 64u) {
  #|      y[base + j] = (x[base + j] - mean) * inv_std * gamma[j] + beta[j];
  #|    }
  #|  }
  #|}

///|
/// Numerically stable per-row Softmax over `[rows, cols]`.
const WGSL_SOFTMAX : String =
  #|struct Params {
  #|  rows : u32,
  #|  cols : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> y : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|var<workgroup> sh_max : array<f32, 64>;
  #|var<workgroup> sh_sum : array<f32, 64>;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let row = wid.y * nwg.x + wid.x;
  #|  let tid = lid.x;
  #|  let cols = p.cols;
  #|  let base = row * cols;
  #|  var mx : f32 = -3.402823466e+38;
  #|  if (row < p.rows) {
  #|    for (var j : u32 = tid; j < cols; j = j + 64u) {
  #|      mx = max(mx, x[base + j]);
  #|    }
  #|  }
  #|  sh_max[tid] = mx;
  #|  workgroupBarrier();
  #|  for (var stride : u32 = 32u; stride > 0u; stride = stride >> 1u) {
  #|    if (tid < stride) { sh_max[tid] = max(sh_max[tid], sh_max[tid + stride]); }
  #|    workgroupBarrier();
  #|  }
  #|  let row_max = sh_max[0];
  #|  var sum : f32 = 0.0;
  #|  if (row < p.rows) {
  #|    for (var j : u32 = tid; j < cols; j = j + 64u) {
  #|      let e = exp(x[base + j] - row_max);
  #|      y[base + j] = e;
  #|      sum = sum + e;
  #|    }
  #|  }
  #|  sh_sum[tid] = sum;
  #|  workgroupBarrier();
  #|  for (var stride : u32 = 32u; stride > 0u; stride = stride >> 1u) {
  #|    if (tid < stride) { sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride]; }
  #|    workgroupBarrier();
  #|  }
  #|  let inv_sum = 1.0 / sh_sum[0];
  #|  if (row < p.rows) {
  #|    for (var j : u32 = tid; j < cols; j = j + 64u) {
  #|      y[base + j] = y[base + j] * inv_sum;
  #|    }
  #|  }
  #|}

///|
/// Elementwise unary activation / scaling kernel.
/// op: 0=relu, 1=gelu, 2=silu, 3=sigmoid, 4=tanh, 5=scale(param0)
const WGSL_UNARY_OP : String =
  #|struct Params {
  #|  n : u32,
  #|  op : u32,
  #|  scalar_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> y : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (i >= p.n) { return; }
  #|  let v = x[i];
  #|  var out : f32 = v;
  #|  if (p.op == 0u) {
  #|    out = max(v, 0.0);
  #|  } else if (p.op == 1u) {
  #|    let c = clamp(0.7978845608 * (v + 0.044715 * v * v * v), -10.0, 10.0);
  #|    out = 0.5 * v * (1.0 + tanh(c));
  #|  } else if (p.op == 2u) {
  #|    out = v / (1.0 + exp(-v));
  #|  } else if (p.op == 3u) {
  #|    out = 1.0 / (1.0 + exp(-v));
  #|  } else if (p.op == 4u) {
  #|    out = tanh(clamp(v, -10.0, 10.0));
  #|  } else {
  #|    out = v * bitcast<f32>(p.scalar_bits);
  #|  }
  #|  y[i] = out;
  #|}

///|
/// Elementwise binary kernel: 0=add, 1=sub, 2=mul, 3=axpy (alpha*a + b).
const WGSL_BINARY_OP : String =
  #|struct Params {
  #|  n : u32,
  #|  op : u32,
  #|  alpha_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a : array<f32>;
  #|@group(0) @binding(1) var<storage, read> b : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> y : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (i >= p.n) { return; }
  #|  let va = a[i];
  #|  let vb = b[i];
  #|  if (p.op == 0u) {
  #|    y[i] = va + vb;
  #|  } else if (p.op == 1u) {
  #|    y[i] = va - vb;
  #|  } else if (p.op == 2u) {
  #|    y[i] = va * vb;
  #|  } else {
  #|    y[i] = fma(bitcast<f32>(p.alpha_bits), va, vb);
  #|  }
  #|}

///|
/// Workgroup tree reduction kernel (op: 0=sum, 1=max, 2=dot(a,b)).
const WGSL_REDUCE : String =
  #|struct Params {
  #|  n : u32,
  #|  op : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a : array<f32>;
  #|@group(0) @binding(1) var<storage, read> b : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> partials : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|var<workgroup> sh : array<f32, 256>;
  #|
  #|@compute @workgroup_size(256, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let tid = lid.x;
  #|  let wg_idx = wid.y * nwg.x + wid.x;
  #|  let idx = wg_idx * 256u + tid;
  #|  var v : f32 = 0.0;
  #|  if (p.op == 1u) { v = -3.402823466e+38; }
  #|  if (idx < p.n) {
  #|    if (p.op == 0u) { v = a[idx]; }
  #|    else if (p.op == 1u) { v = a[idx]; }
  #|    else { v = a[idx] * b[idx]; }
  #|  }
  #|  sh[tid] = v;
  #|  workgroupBarrier();
  #|  for (var stride : u32 = 128u; stride > 0u; stride = stride >> 1u) {
  #|    if (tid < stride) {
  #|      if (p.op == 1u) { sh[tid] = max(sh[tid], sh[tid + stride]); }
  #|      else { sh[tid] = sh[tid] + sh[tid + stride]; }
  #|    }
  #|    workgroupBarrier();
  #|  }
  #|  if (tid == 0u && wg_idx * 256u < p.n) { partials[wg_idx] = sh[0]; }
  #|}

///|
/// 2D explicit Heat equation step (ping-pong compatible: binding 0=src, 1=dst, 2=Params).
/// bc_mode: 0=Neumann, 1=Periodic, 2=Dirichlet(dirichlet_val)
const WGSL_HEAT2D_STEP : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  r_bits : u32,
  #|  bc_mode : u32,
  #|  dir_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x;
  #|  let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let idx = y * p.nx + x;
  #|  if (p.bc_mode == 2u && (x == 0u || y == 0u || x + 1u == p.nx || y + 1u == p.ny)) {
  #|    dst[idx] = bitcast<f32>(p.dir_bits);
  #|    return;
  #|  }
  #|  var xm : u32 = 0u; var xp : u32 = 0u; var ym : u32 = 0u; var yp : u32 = 0u;
  #|  if (p.bc_mode == 1u) {
  #|    xm = (x + p.nx - 1u) % p.nx;
  #|    xp = (x + 1u) % p.nx;
  #|    ym = (y + p.ny - 1u) % p.ny;
  #|    yp = (y + 1u) % p.ny;
  #|  } else {
  #|    xm = select(x - 1u, 0u, x == 0u);
  #|    xp = select(x + 1u, p.nx - 1u, x + 1u >= p.nx);
  #|    ym = select(y - 1u, 0u, y == 0u);
  #|    yp = select(y + 1u, p.ny - 1u, y + 1u >= p.ny);
  #|  }
  #|  let c = src[idx];
  #|  let lap = src[y * p.nx + xm] + src[y * p.nx + xp] + src[ym * p.nx + x] + src[yp * p.nx + x] - 4.0 * c;
  #|  dst[idx] = fma(bitcast<f32>(p.r_bits), lap, c);
  #|}

///|
/// 2D Phase-Field Allen-Cahn step: phi_new = phi + dt * M * (eps2 * lap(phi) - (phi^3 - phi)).
const WGSL_ALLEN_CAHN2D_STEP : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  dt_m_bits : u32,
  #|  eps2_inv_dx2_bits : u32,
  #|  bc_mode : u32,
  #|  dir_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x;
  #|  let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let idx = y * p.nx + x;
  #|  if (p.bc_mode == 2u && (x == 0u || y == 0u || x + 1u == p.nx || y + 1u == p.ny)) {
  #|    dst[idx] = bitcast<f32>(p.dir_bits);
  #|    return;
  #|  }
  #|  var xm : u32 = 0u; var xp : u32 = 0u; var ym : u32 = 0u; var yp : u32 = 0u;
  #|  if (p.bc_mode == 1u) {
  #|    xm = (x + p.nx - 1u) % p.nx;
  #|    xp = (x + 1u) % p.nx;
  #|    ym = (y + p.ny - 1u) % p.ny;
  #|    yp = (y + 1u) % p.ny;
  #|  } else {
  #|    xm = select(x - 1u, 0u, x == 0u);
  #|    xp = select(x + 1u, p.nx - 1u, x + 1u >= p.nx);
  #|    ym = select(y - 1u, 0u, y == 0u);
  #|    yp = select(y + 1u, p.ny - 1u, y + 1u >= p.ny);
  #|  }
  #|  let phi = src[idx];
  #|  let lap = src[y * p.nx + xm] + src[y * p.nx + xp] + src[ym * p.nx + x] + src[yp * p.nx + x] - 4.0 * phi;
  #|  let rhs = bitcast<f32>(p.eps2_inv_dx2_bits) * lap - (phi * phi * phi - phi);
  #|  dst[idx] = fma(bitcast<f32>(p.dt_m_bits), rhs, phi);
  #|}

///|
/// 2D Cahn-Hilliard chemical potential pass: mu = c^3 - c - kappa * lap(c) (periodic BC).
const WGSL_CAHN_HILLIARD_MU : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  kappa_inv_dx2_bits : u32,
  #|  dt_m_inv_dx2_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> c_in : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> mu : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let xm = (x + p.nx - 1u) % p.nx; let xp = (x + 1u) % p.nx;
  #|  let ym = (y + p.ny - 1u) % p.ny; let yp = (y + 1u) % p.ny;
  #|  let idx = y * p.nx + x;
  #|  let v = c_in[idx];
  #|  let lap = c_in[y * p.nx + xm] + c_in[y * p.nx + xp] + c_in[ym * p.nx + x] + c_in[yp * p.nx + x] - 4.0 * v;
  #|  mu[idx] = v * v * v - v - bitcast<f32>(p.kappa_inv_dx2_bits) * lap;
  #|}

///|
/// 2D Cahn-Hilliard concentration update: c_out = c_in + dt * M * lap(mu) (periodic BC).
const WGSL_CAHN_HILLIARD_UPDATE : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  kappa_inv_dx2_bits : u32,
  #|  dt_m_inv_dx2_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> c_in : array<f32>;
  #|@group(0) @binding(1) var<storage, read> mu : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> c_out : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let xm = (x + p.nx - 1u) % p.nx; let xp = (x + 1u) % p.nx;
  #|  let ym = (y + p.ny - 1u) % p.ny; let yp = (y + 1u) % p.ny;
  #|  let idx = y * p.nx + x;
  #|  let lap_mu = mu[y * p.nx + xm] + mu[y * p.nx + xp] + mu[ym * p.nx + x] + mu[yp * p.nx + x] - 4.0 * mu[idx];
  #|  c_out[idx] = fma(bitcast<f32>(p.dt_m_inv_dx2_bits), lap_mu, c_in[idx]);
  #|}

///|
/// 2D Wave equation step: u_next = (2*u_curr - u_prev + c2*lap(u_curr)) * damping.
const WGSL_WAVE2D_STEP : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  c2_bits : u32,
  #|  damp_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> u_prev : array<f32>;
  #|@group(0) @binding(1) var<storage, read> u_curr : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> u_next : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let idx = y * p.nx + x;
  #|  if (x == 0u || y == 0u || x + 1u == p.nx || y + 1u == p.ny) {
  #|    u_next[idx] = 0.0;
  #|    return;
  #|  }
  #|  let c = u_curr[idx];
  #|  let lap = u_curr[idx - 1u] + u_curr[idx + 1u] + u_curr[idx - p.nx] + u_curr[idx + p.nx] - 4.0 * c;
  #|  let un = 2.0 * c - u_prev[idx] + bitcast<f32>(p.c2_bits) * lap;
  #|  u_next[idx] = un * bitcast<f32>(p.damp_bits);
  #|}

///|
/// 2D TMz Maxwell FDTD magnetic field update (Hx, Hy from Ez).
const WGSL_FDTD2D_H : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  ch_bits : u32,
  #|  ce_bits : u32,
  #|  src_x : u32,
  #|  src_y : u32,
  #|  src_val_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> ez : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> hx : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> hy : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let idx = y * p.nx + x;
  #|  let ch = bitcast<f32>(p.ch_bits);
  #|  if (y + 1u < p.ny) {
  #|    hx[idx] = hx[idx] - ch * (ez[(y + 1u) * p.nx + x] - ez[idx]);
  #|  }
  #|  if (x + 1u < p.nx) {
  #|    hy[idx] = hy[idx] + ch * (ez[y * p.nx + (x + 1u)] - ez[idx]);
  #|  }
  #|}

///|
/// 2D TMz Maxwell FDTD electric field update (Ez from Hx, Hy + optional point source).
const WGSL_FDTD2D_E : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  ch_bits : u32,
  #|  ce_bits : u32,
  #|  src_x : u32,
  #|  src_y : u32,
  #|  src_val_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> hx : array<f32>;
  #|@group(0) @binding(1) var<storage, read> hy : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> ez : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let idx = y * p.nx + x;
  #|  if (x == 0u || y == 0u || x + 1u == p.nx || y + 1u == p.ny) {
  #|    ez[idx] = 0.0;
  #|    return;
  #|  }
  #|  let ce = bitcast<f32>(p.ce_bits);
  #|  var v = ez[idx] + ce * ((hy[idx] - hy[idx - 1u]) - (hx[idx] - hx[idx - p.nx]));
  #|  if (x == p.src_x && y == p.src_y) {
  #|    v = v + bitcast<f32>(p.src_val_bits);
  #|  }
  #|  ez[idx] = v;
  #|}

///|
/// 2D image convolution with clamped edge padding (AFM/SEM image filtering).
const WGSL_IMAGE_CONV2D : String =
  #|struct Params {
  #|  w : u32,
  #|  h : u32,
  #|  kw : u32,
  #|  kh : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> img : array<f32>;
  #|@group(0) @binding(1) var<storage, read> kern : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> out : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.w || y >= p.h) { return; }
  #|  let rx = i32(p.kw / 2u);
  #|  let ry = i32(p.kh / 2u);
  #|  var acc : f32 = 0.0;
  #|  for (var ky : u32 = 0u; ky < p.kh; ky = ky + 1u) {
  #|    let sy = clamp(i32(y) + i32(ky) - ry, 0, i32(p.h) - 1);
  #|    let row_off = u32(sy) * p.w;
  #|    let k_off = ky * p.kw;
  #|    for (var kx : u32 = 0u; kx < p.kw; kx = kx + 1u) {
  #|      let sx = clamp(i32(x) + i32(kx) - rx, 0, i32(p.w) - 1);
  #|      acc = fma(img[row_off + u32(sx)], kern[k_off + kx], acc);
  #|    }
  #|  }
  #|  out[y * p.w + x] = acc;
  #|}

///|
/// Batched 1D Radix-2 Stockham FFT stage (interleaved complex `[re, im]`).
/// One pass transforms `src` -> `dst` for stage `s` (half-stride `m = 1 << s`) using
/// precomputed `f64`-derived `f32` twiddle pairs `[cos, sin]` in binding 3.
const WGSL_FFT1D_STOCKHAM_STAGE : String =
  #|struct Params {
  #|  n : u32,
  #|  batch : u32,
  #|  half_m : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|@group(0) @binding(3) var<storage, read> twiddles : array<f32>;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let half_n = p.n >> 1u;
  #|  let total = p.batch * half_n;
  #|  let tid = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (tid >= total) { return; }
  #|  let b = tid / half_n;
  #|  let k = tid % half_n;
  #|  let m = p.half_m;
  #|  let j = k % m;
  #|  let group = k / m;
  #|  let in_base = b * p.n;
  #|  let i0 = (in_base + group * m + j) * 2u;
  #|  let i1 = (in_base + group * m + j + half_n) * 2u;
  #|  let a_re = src[i0]; let a_im = src[i0 + 1u];
  #|  let b_re = src[i1]; let b_im = src[i1 + 1u];
  #|  let tw_idx = j * (half_n / m) * 2u;
  #|  let wr = twiddles[tw_idx]; let wi = twiddles[tw_idx + 1u];
  #|  let t_re = wr * b_re - wi * b_im;
  #|  let t_im = wr * b_im + wi * b_re;
  #|  let o0 = (in_base + group * (2u * m) + j) * 2u;
  #|  let o1 = (in_base + group * (2u * m) + j + m) * 2u;
  #|  dst[o0] = a_re + t_re;
  #|  dst[o0 + 1u] = a_im + t_im;
  #|  dst[o1] = a_re - t_re;
  #|  dst[o1 + 1u] = a_im - t_im;
  #|}

///|
/// Complex 2D matrix transpose `[rows, cols, 2] -> [cols, rows, 2]` (used for GPU 2D/3D FFT).
const WGSL_TRANSPOSE_COMPLEX2D : String =
  #|struct Params {
  #|  batch : u32,
  #|  rows : u32,
  #|  cols : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let c = gid.x; let r = gid.y; let b = gid.z;
  #|  if (b >= p.batch || r >= p.rows || c >= p.cols) { return; }
  #|  let plane = p.rows * p.cols;
  #|  let si = (b * plane + r * p.cols + c) * 2u;
  #|  let di = (b * plane + c * p.rows + r) * 2u;
  #|  dst[di] = src[si];
  #|  dst[di + 1u] = src[si + 1u];
  #|}

///|
/// Parallel counter-based PCG32 uniform `[0, 1)` and Box-Muller normal `N(mean, std^2)` RNG.
/// mode: 0=uniform [0,1), 1=normal(mean, std)
const WGSL_PCG32_RNG : String =
  #|struct Params {
  #|  count : u32,
  #|  seed : u32,
  #|  stream : u32,
  #|  mode : u32,
  #|  mean_bits : u32,
  #|  std_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read_write> out : array<f32>;
  #|@group(0) @binding(1) var<uniform> p : Params;
  #|
  #|fn pcg_hash(inp : u32) -> u32 {
  #|  let state = inp * 747796405u + 2891336453u;
  #|  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  #|  return (word >> 22u) ^ word;
  #|}
  #|
  #|fn keyed_hash(idx : u32, seed : u32, stream : u32) -> u32 {
  #|  let k0 = pcg_hash(seed + 0x9E3779B9u);
  #|  let k1 = pcg_hash(stream * 0x85EBCA6Bu + 0xC2B2AE35u);
  #|  return pcg_hash(pcg_hash(idx ^ k0) ^ k1);
  #|}
  #|
  #|fn to_unit_f32(u : u32) -> f32 {
  #|  return f32(u >> 8u) * 5.960464477539063e-8;
  #|}
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (p.mode == 0u) {
  #|    if (i >= p.count) { return; }
  #|    out[i] = to_unit_f32(keyed_hash(i, p.seed, p.stream));
  #|  } else {
  #|    let idx0 = i * 2u;
  #|    if (idx0 >= p.count) { return; }
  #|    let u1 = max(to_unit_f32(keyed_hash(idx0, p.seed, p.stream)), 1.17549435e-38);
  #|    let u2 = to_unit_f32(keyed_hash(idx0 + 1u, p.seed ^ 0xA5A5A5A5u, p.stream + 1u));
  #|    let r = sqrt(-2.0 * log(u1));
  #|    let theta = 6.283185307179586 * u2;
  #|    let mean = bitcast<f32>(p.mean_bits);
  #|    let stdv = bitcast<f32>(p.std_bits);
  #|    out[idx0] = mean + stdv * r * cos(theta);
  #|    if (idx0 + 1u < p.count) {
  #|      out[idx0 + 1u] = mean + stdv * r * sin(theta);
  #|    }
  #|  }
  #|}

///|
/// Pairwise squared Euclidean distance matrix `D[i, j] = ||A[i] - B[j]||^2`.
const WGSL_PAIRWISE_DIST_SQ : String =
  #|struct Params {
  #|  na : u32,
  #|  nb : u32,
  #|  dim : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a : array<f32>;
  #|@group(0) @binding(1) var<storage, read> b : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> dist : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let j = gid.x; let i = gid.y;
  #|  if (i >= p.na || j >= p.nb) { return; }
  #|  var acc : f32 = 0.0;
  #|  let ao = i * p.dim;
  #|  let bo = j * p.dim;
  #|  for (var d : u32 = 0u; d < p.dim; d = d + 1u) {
  #|    let diff = a[ao + d] - b[bo + d];
  #|    acc = fma(diff, diff, acc);
  #|  }
  #|  dist[i * p.nb + j] = acc;
  #|}

///|
/// Shared-memory tiled 3D Lennard-Jones 12-6 forces and per-particle potential energy
/// (64-particle workgroup cache cuts global memory bandwidth by 64x; supports cutoff & cubic PBC).
const WGSL_LENNARD_JONES : String =
  #|struct Params {
  #|  n : u32,
  #|  eps_bits : u32,
  #|  sigma2_bits : u32,
  #|  rc2_bits : u32,
  #|  box_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> pos : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> forces : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> pe : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|var<workgroup> tileX : array<f32, 64>;
  #|var<workgroup> tileY : array<f32, 64>;
  #|var<workgroup> tileZ : array<f32, 64>;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  let tid = lid.x;
  #|  let is_valid = i < p.n;
  #|  var xi : f32 = 0.0; var yi : f32 = 0.0; var zi : f32 = 0.0;
  #|  if (is_valid) {
  #|    xi = pos[3u * i];
  #|    yi = pos[3u * i + 1u];
  #|    zi = pos[3u * i + 2u];
  #|  }
  #|  let eps = bitcast<f32>(p.eps_bits);
  #|  let sigma2 = bitcast<f32>(p.sigma2_bits);
  #|  let rc2 = bitcast<f32>(p.rc2_bits);
  #|  let boxl = bitcast<f32>(p.box_bits);
  #|  let use_pbc = boxl > 0.0;
  #|  let inv_box = select(0.0, 1.0 / boxl, use_pbc);
  #|  var fx : f32 = 0.0; var fy : f32 = 0.0; var fz : f32 = 0.0;
  #|  var pe_i : f32 = 0.0;
  #|  let num_tiles = (p.n + 63u) / 64u;
  #|  for (var t : u32 = 0u; t < num_tiles; t = t + 1u) {
  #|    let gj = t * 64u + tid;
  #|    if (gj < p.n) {
  #|      tileX[tid] = pos[3u * gj];
  #|      tileY[tid] = pos[3u * gj + 1u];
  #|      tileZ[tid] = pos[3u * gj + 2u];
  #|    } else {
  #|      tileX[tid] = 0.0; tileY[tid] = 0.0; tileZ[tid] = 0.0;
  #|    }
  #|    workgroupBarrier();
  #|    if (is_valid) {
  #|      let tile_end = min(64u, p.n - t * 64u);
  #|      for (var k : u32 = 0u; k < tile_end; k = k + 1u) {
  #|        let j = t * 64u + k;
  #|        if (i == j) { continue; }
  #|        var dx = xi - tileX[k];
  #|        var dy = yi - tileY[k];
  #|        var dz = zi - tileZ[k];
  #|        if (use_pbc) {
  #|          dx = dx - boxl * round(dx * inv_box);
  #|          dy = dy - boxl * round(dy * inv_box);
  #|          dz = dz - boxl * round(dz * inv_box);
  #|        }
  #|        let r2 = dx * dx + dy * dy + dz * dz;
  #|        if (r2 > 1.0e-12 && (rc2 <= 0.0 || r2 < rc2)) {
  #|          let inv_r2 = 1.0 / r2;
  #|          let sr2 = sigma2 * inv_r2;
  #|          let sr6 = sr2 * sr2 * sr2;
  #|          let sr12 = sr6 * sr6;
  #|          let f_over_r = 24.0 * eps * inv_r2 * (2.0 * sr12 - sr6);
  #|          fx = fma(f_over_r, dx, fx);
  #|          fy = fma(f_over_r, dy, fy);
  #|          fz = fma(f_over_r, dz, fz);
  #|          pe_i = pe_i + 4.0 * eps * (sr12 - sr6);
  #|        }
  #|      }
  #|    }
  #|    workgroupBarrier();
  #|  }
  #|  if (is_valid) {
  #|    forces[3u * i] = fx;
  #|    forces[3u * i + 1u] = fy;
  #|    forces[3u * i + 2u] = fz;
  #|    pe[i] = 0.5 * pe_i;
  #|  }
  #|}

///|
/// 3D Softened Coulomb electrostatic forces and per-particle potential energy.
const WGSL_COULOMB : String =
  #|struct Params {
  #|  n : u32,
  #|  soft2_bits : u32,
  #|  ke_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> pos : array<f32>;
  #|@group(0) @binding(1) var<storage, read> q : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> forces : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> pe : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (i >= p.n) { return; }
  #|  let xi = pos[3u * i]; let yi = pos[3u * i + 1u]; let zi = pos[3u * i + 2u];
  #|  let qi = q[i];
  #|  let soft2 = bitcast<f32>(p.soft2_bits);
  #|  let ke = bitcast<f32>(p.ke_bits);
  #|  var fx : f32 = 0.0; var fy : f32 = 0.0; var fz : f32 = 0.0;
  #|  var pe_i : f32 = 0.0;
  #|  for (var j : u32 = 0u; j < p.n; j = j + 1u) {
  #|    if (i == j) { continue; }
  #|    let dx = xi - pos[3u * j];
  #|    let dy = yi - pos[3u * j + 1u];
  #|    let dz = zi - pos[3u * j + 2u];
  #|    let r2 = dx * dx + dy * dy + dz * dz + soft2;
  #|    let inv_r = inverseSqrt(r2);
  #|    let inv_r3 = inv_r * inv_r * inv_r;
  #|    let kqq = ke * qi * q[j];
  #|    let f_scale = kqq * inv_r3;
  #|    fx = fma(f_scale, dx, fx);
  #|    fy = fma(f_scale, dy, fy);
  #|    fz = fma(f_scale, dz, fz);
  #|    pe_i = pe_i + kqq * inv_r;
  #|  }
  #|  forces[3u * i] = fx;
  #|  forces[3u * i + 1u] = fy;
  #|  forces[3u * i + 2u] = fz;
  #|  pe[i] = 0.5 * pe_i;
  #|}

///|
/// Parallel Metropolis-Hastings MCMC across `n_chains` independent chains on a diagonal Gaussian target.
const WGSL_MCMC_GAUSSIAN : String =
  #|struct Params {
  #|  n_chains : u32,
  #|  dim : u32,
  #|  n_steps : u32,
  #|  step_bits : u32,
  #|  seed : u32,
  #|  step_offset : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read_write> states : array<f32>;
  #|@group(0) @binding(1) var<storage, read> target_mean : array<f32>;
  #|@group(0) @binding(2) var<storage, read> target_inv_var : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|fn pcg_mix(inp : u32) -> u32 {
  #|  let s = inp * 747796405u + 2891336453u;
  #|  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  #|  return (w >> 22u) ^ w;
  #|}
  #|
  #|fn pcg_next(state : ptr<function, u32>, inc : u32) -> u32 {
  #|  *state = (*state) * 747796405u + inc;
  #|  let s = *state;
  #|  let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  #|  return (word >> 22u) ^ word;
  #|}
  #|
  #|fn rand_u(state : ptr<function, u32>, inc : u32) -> f32 {
  #|  return f32(pcg_next(state, inc) >> 8u) * 5.960464477539063e-8;
  #|}
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let c = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (c >= p.n_chains) { return; }
  #|  let inc = ((c * 2u + 1u) * 0x9E3779B9u) | 1u;
  #|  var rng : u32 = pcg_mix(pcg_mix(p.seed ^ pcg_mix(c + 1u)) ^ pcg_mix(p.step_offset * 0x85EBCA6Bu + 7u));
  #|  let step = bitcast<f32>(p.step_bits);
  #|  let base = c * p.dim;
  #|  for (var s : u32 = 0u; s < p.n_steps; s = s + 1u) {
  #|    for (var d : u32 = 0u; d < p.dim; d = d + 1u) {
  #|      let u1 = max(rand_u(&rng, inc), 1.17549435e-38);
  #|      let u2 = rand_u(&rng, inc);
  #|      let z = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
  #|      let old_x = states[base + d];
  #|      let new_x = old_x + step * z;
  #|      let old_d = old_x - target_mean[d];
  #|      let new_d = new_x - target_mean[d];
  #|      let dlp = -0.5 * (new_d * new_d - old_d * old_d) * target_inv_var[d];
  #|      let acc_u = max(rand_u(&rng, inc), 1.17549435e-38);
  #|      if (dlp >= 0.0 || log(acc_u) < dlp) {
  #|        states[base + d] = new_x;
  #|      }
  #|    }
  #|  }
  #|}

///|
/// Batch parallel 1D Gaussian peak fitting via damped Levenberg-Marquardt per spectrum:
/// model(x) = A * exp(-0.5 * ((x - mu) / sigma)^2) + b  (4 params per spectrum).
const WGSL_BATCH_FIT_GAUSS1D : String =
  #|struct Params {
  #|  n_spectra : u32,
  #|  n_points : u32,
  #|  max_iter : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x_grid : array<f32>;
  #|@group(0) @binding(1) var<storage, read> y_all : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> params_io : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let s = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (s >= p.n_spectra) { return; }
  #|  let po = s * 4u;
  #|  var amp = params_io[po];
  #|  var mu  = params_io[po + 1u];
  #|  var sig = max(abs(params_io[po + 2u]), 1.0e-4);
  #|  var bg  = params_io[po + 3u];
  #|  var lam : f32 = 1.0e-3;
  #|  let y_base = s * p.n_points;
  #|  var cur_cost : f32 = 0.0;
  #|  for (var k : u32 = 0u; k < p.n_points; k = k + 1u) {
  #|    let t = (x_grid[k] - mu) / sig;
  #|    let r = amp * exp(-0.5 * t * t) + bg - y_all[y_base + k];
  #|    cur_cost = fma(r, r, cur_cost);
  #|  }
  #|  for (var it : u32 = 0u; it < p.max_iter; it = it + 1u) {
  #|    var h : array<f32, 16>;
  #|    var g : array<f32, 4>;
  #|    for (var i : u32 = 0u; i < 16u; i = i + 1u) { h[i] = 0.0; }
  #|    for (var i : u32 = 0u; i < 4u; i = i + 1u) { g[i] = 0.0; }
  #|    let inv_s = 1.0 / sig;
  #|    for (var k : u32 = 0u; k < p.n_points; k = k + 1u) {
  #|      let t = (x_grid[k] - mu) * inv_s;
  #|      let e = exp(-0.5 * t * t);
  #|      let r = amp * e + bg - y_all[y_base + k];
  #|      var j : array<f32, 4>;
  #|      j[0] = e;
  #|      j[1] = amp * e * t * inv_s;
  #|      j[2] = amp * e * t * t * inv_s;
  #|      j[3] = 1.0;
  #|      for (var r0 : u32 = 0u; r0 < 4u; r0 = r0 + 1u) {
  #|        g[r0] = fma(j[r0], r, g[r0]);
  #|        for (var c0 : u32 = 0u; c0 < 4u; c0 = c0 + 1u) {
  #|          h[r0 * 4u + c0] = fma(j[r0], j[c0], h[r0 * 4u + c0]);
  #|        }
  #|      }
  #|    }
  #|    var a : array<f32, 20>;
  #|    for (var r0 : u32 = 0u; r0 < 4u; r0 = r0 + 1u) {
  #|      for (var c0 : u32 = 0u; c0 < 4u; c0 = c0 + 1u) {
  #|        var v = h[r0 * 4u + c0];
  #|        if (r0 == c0) { v = v + lam * max(v, 1.0e-6); }
  #|        a[r0 * 5u + c0] = v;
  #|      }
  #|      a[r0 * 5u + 4u] = -g[r0];
  #|    }
  #|    var ok = true;
  #|    for (var col : u32 = 0u; col < 4u; col = col + 1u) {
  #|      var piv = col;
  #|      var maxv = abs(a[col * 5u + col]);
  #|      for (var r0 : u32 = col + 1u; r0 < 4u; r0 = r0 + 1u) {
  #|        let av = abs(a[r0 * 5u + col]);
  #|        if (av > maxv) { maxv = av; piv = r0; }
  #|      }
  #|      if (maxv < 1.0e-12) { ok = false; break; }
  #|      if (piv != col) {
  #|        for (var c0 : u32 = col; c0 < 5u; c0 = c0 + 1u) {
  #|          let tmp = a[col * 5u + c0];
  #|          a[col * 5u + c0] = a[piv * 5u + c0];
  #|          a[piv * 5u + c0] = tmp;
  #|        }
  #|      }
  #|      let inv_p = 1.0 / a[col * 5u + col];
  #|      for (var r0 : u32 = col + 1u; r0 < 4u; r0 = r0 + 1u) {
  #|        let f = a[r0 * 5u + col] * inv_p;
  #|        for (var c0 : u32 = col + 1u; c0 < 5u; c0 = c0 + 1u) {
  #|          a[r0 * 5u + c0] = a[r0 * 5u + c0] - f * a[col * 5u + c0];
  #|        }
  #|      }
  #|    }
  #|    if (!ok) { lam = min(lam * 10.0, 1.0e6); continue; }
  #|    var dx : array<f32, 4>;
  #|    for (var r0 : i32 = 3; r0 >= 0; r0 = r0 - 1) {
  #|      var rhs = a[u32(r0) * 5u + 4u];
  #|      for (var c0 : u32 = u32(r0) + 1u; c0 < 4u; c0 = c0 + 1u) {
  #|        rhs = rhs - a[u32(r0) * 5u + c0] * dx[c0];
  #|      }
  #|      dx[u32(r0)] = rhs / a[u32(r0) * 5u + u32(r0)];
  #|    }
  #|    let n_amp = amp + dx[0];
  #|    let n_mu  = mu + dx[1];
  #|    let n_sig = max(abs(sig + dx[2]), 1.0e-4);
  #|    let n_bg  = bg + dx[3];
  #|    var new_cost : f32 = 0.0;
  #|    for (var k : u32 = 0u; k < p.n_points; k = k + 1u) {
  #|      let t = (x_grid[k] - n_mu) / n_sig;
  #|      let r = n_amp * exp(-0.5 * t * t) + n_bg - y_all[y_base + k];
  #|      new_cost = fma(r, r, new_cost);
  #|    }
  #|    if (new_cost < cur_cost) {
  #|      let rel = (cur_cost - new_cost) / max(cur_cost, 1.0e-12);
  #|      amp = n_amp; mu = n_mu; sig = n_sig; bg = n_bg; cur_cost = new_cost;
  #|      lam = max(lam * 0.3, 1.0e-7);
  #|      if (rel < 1.0e-7) { break; }
  #|    } else {
  #|      lam = min(lam * 5.0, 1.0e6);
  #|    }
  #|  }
  #|  params_io[po] = amp;
  #|  params_io[po + 1u] = mu;
  #|  params_io[po + 2u] = sig;
  #|  params_io[po + 3u] = bg;
  #|}

///|
/// CSR Sparse Matrix-Vector Multiply `y = A * x`.
const WGSL_CSR_SPMV : String =
  #|struct Params {
  #|  nrows : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> row_ptr : array<u32>;
  #|@group(0) @binding(1) var<storage, read> col_idx : array<u32>;
  #|@group(0) @binding(2) var<storage, read> vals : array<f32>;
  #|@group(0) @binding(3) var<storage, read> x : array<f32>;
  #|@group(0) @binding(4) var<storage, read_write> y : array<f32>;
  #|@group(0) @binding(5) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let row = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (row >= p.nrows) { return; }
  #|  let start = row_ptr[row];
  #|  let end = row_ptr[row + 1u];
  #|  var acc : f32 = 0.0;
  #|  for (var k : u32 = start; k < end; k = k + 1u) {
  #|    acc = fma(vals[k], x[col_idx[k]], acc);
  #|  }
  #|  y[row] = acc;
  #|}

///|
/// 3D Explicit Heat Diffusion `u_new = u + r * lap3d(u)` (7-point stencil).
/// bc: 0=Neumann, 1=Periodic, 2=Dirichlet
const WGSL_HEAT3D_STEP : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  nz : u32,
  #|  r_bits : u32,
  #|  bc : u32,
  #|  dir_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(8, 8, 4)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y; let z = gid.z;
  #|  if (x >= p.nx || y >= p.ny || z >= p.nz) { return; }
  #|  let plane = p.nx * p.ny;
  #|  let idx = z * plane + y * p.nx + x;
  #|  if (p.bc == 2u && (x == 0u || y == 0u || z == 0u || x + 1u == p.nx || y + 1u == p.ny || z + 1u == p.nz)) {
  #|    dst[idx] = bitcast<f32>(p.dir_bits);
  #|    return;
  #|  }
  #|  var xm : u32; var xp : u32;
  #|  var ym : u32; var yp : u32;
  #|  var zm : u32; var zp : u32;
  #|  if (p.bc == 1u) {
  #|    xm = (x + p.nx - 1u) % p.nx; xp = (x + 1u) % p.nx;
  #|    ym = (y + p.ny - 1u) % p.ny; yp = (y + 1u) % p.ny;
  #|    zm = (z + p.nz - 1u) % p.nz; zp = (z + 1u) % p.nz;
  #|  } else {
  #|    xm = select(x - 1u, 0u, x == 0u);
  #|    xp = select(x + 1u, p.nx - 1u, x + 1u >= p.nx);
  #|    ym = select(y - 1u, 0u, y == 0u);
  #|    yp = select(y + 1u, p.ny - 1u, y + 1u >= p.ny);
  #|    zm = select(z - 1u, 0u, z == 0u);
  #|    zp = select(z + 1u, p.nz - 1u, z + 1u >= p.nz);
  #|  }
  #|  let c = src[idx];
  #|  let lap = src[z * plane + y * p.nx + xm] + src[z * plane + y * p.nx + xp]
  #|          + src[z * plane + ym * p.nx + x] + src[z * plane + yp * p.nx + x]
  #|          + src[zm * plane + y * p.nx + x] + src[zp * plane + y * p.nx + x]
  #|          - 6.0 * c;
  #|  dst[idx] = fma(bitcast<f32>(p.r_bits), lap, c);
  #|}

///|
/// 3D Phase-Field Allen-Cahn equation:
/// `phi_new = phi + dt_m * (eps2_inv_dx2 * lap3d(phi) - (phi^3 - phi))`.
const WGSL_ALLEN_CAHN3D_STEP : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  nz : u32,
  #|  dt_m_bits : u32,
  #|  eps2_dx2_bits : u32,
  #|  bc : u32,
  #|  dir_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(8, 8, 4)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y; let z = gid.z;
  #|  if (x >= p.nx || y >= p.ny || z >= p.nz) { return; }
  #|  let plane = p.nx * p.ny;
  #|  let idx = z * plane + y * p.nx + x;
  #|  if (p.bc == 2u && (x == 0u || y == 0u || z == 0u || x + 1u == p.nx || y + 1u == p.ny || z + 1u == p.nz)) {
  #|    dst[idx] = bitcast<f32>(p.dir_bits);
  #|    return;
  #|  }
  #|  var xm : u32; var xp : u32;
  #|  var ym : u32; var yp : u32;
  #|  var zm : u32; var zp : u32;
  #|  if (p.bc == 1u) {
  #|    xm = (x + p.nx - 1u) % p.nx; xp = (x + 1u) % p.nx;
  #|    ym = (y + p.ny - 1u) % p.ny; yp = (y + 1u) % p.ny;
  #|    zm = (z + p.nz - 1u) % p.nz; zp = (z + 1u) % p.nz;
  #|  } else {
  #|    xm = select(x - 1u, 0u, x == 0u);
  #|    xp = select(x + 1u, p.nx - 1u, x + 1u >= p.nx);
  #|    ym = select(y - 1u, 0u, y == 0u);
  #|    yp = select(y + 1u, p.ny - 1u, y + 1u >= p.ny);
  #|    zm = select(z - 1u, 0u, z == 0u);
  #|    zp = select(z + 1u, p.nz - 1u, z + 1u >= p.nz);
  #|  }
  #|  let phi = src[idx];
  #|  let lap = src[z * plane + y * p.nx + xm] + src[z * plane + y * p.nx + xp]
  #|          + src[z * plane + ym * p.nx + x] + src[z * plane + yp * p.nx + x]
  #|          + src[zm * plane + y * p.nx + x] + src[zp * plane + y * p.nx + x]
  #|          - 6.0 * phi;
  #|  let rhs = bitcast<f32>(p.eps2_dx2_bits) * lap - (phi * phi * phi - phi);
  #|  dst[idx] = fma(bitcast<f32>(p.dt_m_bits), rhs, phi);
  #|}

///|
/// 3D Yee Maxwell FDTD magnetic field update (Hx, Hy, Hz from Ex, Ey, Ez).
const WGSL_FDTD3D_H : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  nz : u32,
  #|  cfl_bits : u32,
  #|  src_x : u32,
  #|  src_y : u32,
  #|  src_z : u32,
  #|  src_val_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> ex : array<f32>;
  #|@group(0) @binding(1) var<storage, read> ey : array<f32>;
  #|@group(0) @binding(2) var<storage, read> ez : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> hx : array<f32>;
  #|@group(0) @binding(4) var<storage, read_write> hy : array<f32>;
  #|@group(0) @binding(5) var<storage, read_write> hz : array<f32>;
  #|@group(0) @binding(6) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(8, 8, 4)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y; let z = gid.z;
  #|  if (x >= p.nx || y >= p.ny || z >= p.nz) { return; }
  #|  let plane = p.nx * p.ny;
  #|  let idx = z * plane + y * p.nx + x;
  #|  let c = bitcast<f32>(p.cfl_bits);
  #|  if (y + 1u < p.ny && z + 1u < p.nz) {
  #|    let dez_dy = ez[idx + p.nx] - ez[idx];
  #|    let dey_dz = ey[idx + plane] - ey[idx];
  #|    hx[idx] = hx[idx] - c * (dez_dy - dey_dz);
  #|  }
  #|  if (x + 1u < p.nx && z + 1u < p.nz) {
  #|    let dex_dz = ex[idx + plane] - ex[idx];
  #|    let dez_dx = ez[idx + 1u] - ez[idx];
  #|    hy[idx] = hy[idx] - c * (dex_dz - dez_dx);
  #|  }
  #|  if (x + 1u < p.nx && y + 1u < p.ny) {
  #|    let dey_dx = ey[idx + 1u] - ey[idx];
  #|    let dex_dy = ex[idx + p.nx] - ex[idx];
  #|    hz[idx] = hz[idx] - c * (dey_dx - dex_dy);
  #|  }
  #|}

///|
/// 3D Yee Maxwell FDTD electric field update (Ex, Ey, Ez from Hx, Hy, Hz + PEC + optional Ez point source).
const WGSL_FDTD3D_E : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  nz : u32,
  #|  cfl_bits : u32,
  #|  src_x : u32,
  #|  src_y : u32,
  #|  src_z : u32,
  #|  src_val_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> hx : array<f32>;
  #|@group(0) @binding(1) var<storage, read> hy : array<f32>;
  #|@group(0) @binding(2) var<storage, read> hz : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> ex : array<f32>;
  #|@group(0) @binding(4) var<storage, read_write> ey : array<f32>;
  #|@group(0) @binding(5) var<storage, read_write> ez : array<f32>;
  #|@group(0) @binding(6) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(8, 8, 4)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y; let z = gid.z;
  #|  if (x >= p.nx || y >= p.ny || z >= p.nz) { return; }
  #|  let plane = p.nx * p.ny;
  #|  let idx = z * plane + y * p.nx + x;
  #|  if (x == 0u || y == 0u || z == 0u || x + 1u == p.nx || y + 1u == p.ny || z + 1u == p.nz) {
  #|    ex[idx] = 0.0;
  #|    ey[idx] = 0.0;
  #|    ez[idx] = 0.0;
  #|    return;
  #|  }
  #|  let c = bitcast<f32>(p.cfl_bits);
  #|  ex[idx] = ex[idx] + c * ((hz[idx] - hz[idx - p.nx]) - (hy[idx] - hy[idx - plane]));
  #|  ey[idx] = ey[idx] + c * ((hx[idx] - hx[idx - plane]) - (hz[idx] - hz[idx - 1u]));
  #|  var ez_v = ez[idx] + c * ((hy[idx] - hy[idx - 1u]) - (hx[idx] - hx[idx - p.nx]));
  #|  if (x == p.src_x && y == p.src_y && z == p.src_z) {
  #|    ez_v = ez_v + bitcast<f32>(p.src_val_bits);
  #|  }
  #|  ez[idx] = ez_v;
  #|}

///|
/// Double-float (`vec2<f32>` hi+lo) AXPY `out = alpha * a + b` (~14-digit precision in pure WebGPU f32).
const WGSL_DF_AXPY : String =
  #|struct Params {
  #|  n : u32,
  #|  alpha_hi_bits : u32,
  #|  alpha_lo_bits : u32,
  #|  z_mask : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a_hi : array<f32>;
  #|@group(0) @binding(1) var<storage, read> a_lo : array<f32>;
  #|@group(0) @binding(2) var<storage, read> b_hi : array<f32>;
  #|@group(0) @binding(3) var<storage, read> b_lo : array<f32>;
  #|@group(0) @binding(4) var<storage, read_write> out_hi : array<f32>;
  #|@group(0) @binding(5) var<storage, read_write> out_lo : array<f32>;
  #|@group(0) @binding(6) var<uniform> p : Params;
  #|
  #|fn opq(x : f32) -> f32 {
  #|  return bitcast<f32>(bitcast<u32>(x) | p.z_mask);
  #|}
  #|fn two_sum(a : f32, b : f32) -> vec2<f32> {
  #|  let s = opq(a + b);
  #|  let v = opq(s - a);
  #|  let e = opq(a - opq(s - v)) + opq(b - v);
  #|  return vec2<f32>(s, e);
  #|}
  #|fn quick_two_sum(a : f32, b : f32) -> vec2<f32> {
  #|  let s = opq(a + b);
  #|  let e = opq(b - opq(s - a));
  #|  return vec2<f32>(s, e);
  #|}
  #|fn split_f32(a : f32) -> vec2<f32> {
  #|  let c = opq(4097.0 * a);
  #|  let hi = opq(c - opq(c - a));
  #|  let lo = opq(a - hi);
  #|  return vec2<f32>(hi, lo);
  #|}
  #|fn two_prod(a : f32, b : f32) -> vec2<f32> {
  #|  let pr = opq(a * b);
  #|  let sa = split_f32(a);
  #|  let sb = split_f32(b);
  #|  let e = opq(opq(opq(sa.x * sb.x - pr) + sa.x * sb.y) + sa.y * sb.x) + sa.y * sb.y;
  #|  return vec2<f32>(pr, e);
  #|}
  #|fn df_add(a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  #|  let s = two_sum(a.x, b.x);
  #|  let t = two_sum(a.y, b.y);
  #|  let c = opq(s.y + t.x);
  #|  let v = quick_two_sum(s.x, c);
  #|  let w = opq(t.y + v.y);
  #|  return quick_two_sum(v.x, w);
  #|}
  #|fn df_mul(a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  #|  let pr = two_prod(a.x, b.x);
  #|  let err = opq(a.x * b.y) + opq(a.y * b.x) + pr.y;
  #|  return quick_two_sum(pr.x, err);
  #|}
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (i >= p.n) { return; }
  #|  let alpha = vec2<f32>(bitcast<f32>(p.alpha_hi_bits), bitcast<f32>(p.alpha_lo_bits));
  #|  let av = vec2<f32>(a_hi[i], a_lo[i]);
  #|  let bv = vec2<f32>(b_hi[i], b_lo[i]);
  #|  let res = df_add(df_mul(alpha, av), bv);
  #|  out_hi[i] = res.x;
  #|  out_lo[i] = res.y;
  #|}

///|
/// Double-float (`vec2<f32>`) shared-memory tiled Matrix Multiplication `C = A * B` (~14-digit precision).
const WGSL_DF_MATMUL : String =
  #|struct Params {
  #|  m : u32,
  #|  n : u32,
  #|  k : u32,
  #|  z_mask : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a_hi : array<f32>;
  #|@group(0) @binding(1) var<storage, read> a_lo : array<f32>;
  #|@group(0) @binding(2) var<storage, read> b_hi : array<f32>;
  #|@group(0) @binding(3) var<storage, read> b_lo : array<f32>;
  #|@group(0) @binding(4) var<storage, read_write> c_hi : array<f32>;
  #|@group(0) @binding(5) var<storage, read_write> c_lo : array<f32>;
  #|@group(0) @binding(6) var<uniform> p : Params;
  #|
  #|var<workgroup> tileA_hi : array<f32, 256>;
  #|var<workgroup> tileA_lo : array<f32, 256>;
  #|var<workgroup> tileB_hi : array<f32, 256>;
  #|var<workgroup> tileB_lo : array<f32, 256>;
  #|
  #|fn opq(x : f32) -> f32 {
  #|  return bitcast<f32>(bitcast<u32>(x) | p.z_mask);
  #|}
  #|fn two_sum(a : f32, b : f32) -> vec2<f32> {
  #|  let s = opq(a + b);
  #|  let v = opq(s - a);
  #|  let e = opq(a - opq(s - v)) + opq(b - v);
  #|  return vec2<f32>(s, e);
  #|}
  #|fn quick_two_sum(a : f32, b : f32) -> vec2<f32> {
  #|  let s = opq(a + b);
  #|  let e = opq(b - opq(s - a));
  #|  return vec2<f32>(s, e);
  #|}
  #|fn split_f32(a : f32) -> vec2<f32> {
  #|  let c = opq(4097.0 * a);
  #|  let hi = opq(c - opq(c - a));
  #|  let lo = opq(a - hi);
  #|  return vec2<f32>(hi, lo);
  #|}
  #|fn two_prod(a : f32, b : f32) -> vec2<f32> {
  #|  let pr = opq(a * b);
  #|  let sa = split_f32(a);
  #|  let sb = split_f32(b);
  #|  let e = opq(opq(opq(sa.x * sb.x - pr) + sa.x * sb.y) + sa.y * sb.x) + sa.y * sb.y;
  #|  return vec2<f32>(pr, e);
  #|}
  #|fn df_add(a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  #|  let s = two_sum(a.x, b.x);
  #|  let t = two_sum(a.y, b.y);
  #|  let c = opq(s.y + t.x);
  #|  let v = quick_two_sum(s.x, c);
  #|  let w = opq(t.y + v.y);
  #|  return quick_two_sum(v.x, w);
  #|}
  #|fn df_mul(a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  #|  let pr = two_prod(a.x, b.x);
  #|  let err = opq(a.x * b.y) + opq(a.y * b.x) + pr.y;
  #|  return quick_two_sum(pr.x, err);
  #|}
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(
  #|  @builtin(global_invocation_id) gid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|) {
  #|  let row = gid.y; let col = gid.x;
  #|  let lr = lid.y; let lc = lid.x;
  #|  var acc = vec2<f32>(0.0, 0.0);
  #|  let num_tiles = (p.k + 15u) / 16u;
  #|  for (var t : u32 = 0u; t < num_tiles; t = t + 1u) {
  #|    let ac = t * 16u + lc;
  #|    let br = t * 16u + lr;
  #|    let li = lr * 16u + lc;
  #|    if (row < p.m && ac < p.k) {
  #|      tileA_hi[li] = a_hi[row * p.k + ac];
  #|      tileA_lo[li] = a_lo[row * p.k + ac];
  #|    } else {
  #|      tileA_hi[li] = 0.0; tileA_lo[li] = 0.0;
  #|    }
  #|    if (br < p.k && col < p.n) {
  #|      tileB_hi[li] = b_hi[br * p.n + col];
  #|      tileB_lo[li] = b_lo[br * p.n + col];
  #|    } else {
  #|      tileB_hi[li] = 0.0; tileB_lo[li] = 0.0;
  #|    }
  #|    workgroupBarrier();
  #|    for (var i : u32 = 0u; i < 16u; i = i + 1u) {
  #|      let av = vec2<f32>(tileA_hi[lr * 16u + i], tileA_lo[lr * 16u + i]);
  #|      let bv = vec2<f32>(tileB_hi[i * 16u + lc], tileB_lo[i * 16u + lc]);
  #|      acc = df_add(acc, df_mul(av, bv));
  #|    }
  #|    workgroupBarrier();
  #|  }
  #|  if (row < p.m && col < p.n) {
  #|    c_hi[row * p.n + col] = acc.x;
  #|    c_lo[row * p.n + col] = acc.y;
  #|  }
  #|}

///|
/// Double-float (`vec2<f32>`) 2D explicit Heat diffusion step (~14-digit precision in WebGPU f32).
const WGSL_DF_HEAT2D_STEP : String =
  #|struct Params {
  #|  nx : u32,
  #|  ny : u32,
  #|  r_hi_bits : u32,
  #|  r_lo_bits : u32,
  #|  bc : u32,
  #|  dir_hi_bits : u32,
  #|  dir_lo_bits : u32,
  #|  z_mask : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src_hi : array<f32>;
  #|@group(0) @binding(1) var<storage, read> src_lo : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> dst_hi : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> dst_lo : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|fn opq(x : f32) -> f32 {
  #|  return bitcast<f32>(bitcast<u32>(x) | p.z_mask);
  #|}
  #|fn two_sum(a : f32, b : f32) -> vec2<f32> {
  #|  let s = opq(a + b);
  #|  let v = opq(s - a);
  #|  let e = opq(a - opq(s - v)) + opq(b - v);
  #|  return vec2<f32>(s, e);
  #|}
  #|fn quick_two_sum(a : f32, b : f32) -> vec2<f32> {
  #|  let s = opq(a + b);
  #|  let e = opq(b - opq(s - a));
  #|  return vec2<f32>(s, e);
  #|}
  #|fn split_f32(a : f32) -> vec2<f32> {
  #|  let c = opq(4097.0 * a);
  #|  let hi = opq(c - opq(c - a));
  #|  let lo = opq(a - hi);
  #|  return vec2<f32>(hi, lo);
  #|}
  #|fn two_prod(a : f32, b : f32) -> vec2<f32> {
  #|  let pr = opq(a * b);
  #|  let sa = split_f32(a);
  #|  let sb = split_f32(b);
  #|  let e = opq(opq(opq(sa.x * sb.x - pr) + sa.x * sb.y) + sa.y * sb.x) + sa.y * sb.y;
  #|  return vec2<f32>(pr, e);
  #|}
  #|fn df_add(a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  #|  let s = two_sum(a.x, b.x);
  #|  let t = two_sum(a.y, b.y);
  #|  let c = opq(s.y + t.x);
  #|  let v = quick_two_sum(s.x, c);
  #|  let w = opq(t.y + v.y);
  #|  return quick_two_sum(v.x, w);
  #|}
  #|fn df_mul(a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  #|  let pr = two_prod(a.x, b.x);
  #|  let err = opq(a.x * b.y) + opq(a.y * b.x) + pr.y;
  #|  return quick_two_sum(pr.x, err);
  #|}
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let x = gid.x; let y = gid.y;
  #|  if (x >= p.nx || y >= p.ny) { return; }
  #|  let idx = y * p.nx + x;
  #|  if (p.bc == 2u && (x == 0u || y == 0u || x + 1u == p.nx || y + 1u == p.ny)) {
  #|    dst_hi[idx] = bitcast<f32>(p.dir_hi_bits);
  #|    dst_lo[idx] = bitcast<f32>(p.dir_lo_bits);
  #|    return;
  #|  }
  #|  var xm : u32; var xp : u32; var ym : u32; var yp : u32;
  #|  if (p.bc == 1u) {
  #|    xm = (x + p.nx - 1u) % p.nx; xp = (x + 1u) % p.nx;
  #|    ym = (y + p.ny - 1u) % p.ny; yp = (y + 1u) % p.ny;
  #|  } else {
  #|    xm = select(x - 1u, 0u, x == 0u);
  #|    xp = select(x + 1u, p.nx - 1u, x + 1u >= p.nx);
  #|    ym = select(y - 1u, 0u, y == 0u);
  #|    yp = select(y + 1u, p.ny - 1u, y + 1u >= p.ny);
  #|  }
  #|  let c  = vec2<f32>(src_hi[idx], src_lo[idx]);
  #|  let il = y * p.nx + xm; let ir = y * p.nx + xp;
  #|  let iu = ym * p.nx + x; let id = yp * p.nx + x;
  #|  let sum_lr = df_add(vec2<f32>(src_hi[il], src_lo[il]), vec2<f32>(src_hi[ir], src_lo[ir]));
  #|  let sum_ud = df_add(vec2<f32>(src_hi[iu], src_lo[iu]), vec2<f32>(src_hi[id], src_lo[id]));
  #|  let sum4 = df_add(sum_lr, sum_ud);
  #|  let neg4c = vec2<f32>(-4.0 * c.x, -4.0 * c.y);
  #|  let lap = df_add(sum4, neg4c);
  #|  let r = vec2<f32>(bitcast<f32>(p.r_hi_bits), bitcast<f32>(p.r_lo_bits));
  #|  let res = df_add(c, df_mul(r, lap));
  #|  dst_hi[idx] = res.x;
  #|  dst_lo[idx] = res.y;
  #|}

///|
/// Batched elementwise complex multiplication (for Bluestein arbitrary-length FFT & spectral filters).
/// mode: 0 = a*b, 1 = a*conj(b), 2 = a*b_broadcast(mod n), 3 = a*conj(b_broadcast(mod n))
const WGSL_COMPLEX_MUL : String =
  #|struct Params {
  #|  batch : u32,
  #|  n : u32,
  #|  mode : u32,
  #|  scale_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> a : array<f32>;
  #|@group(0) @binding(1) var<storage, read> b : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> out : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  let total = p.batch * p.n;
  #|  if (idx >= total) { return; }
  #|  let ai = idx * 2u;
  #|  let bi = select(idx, idx % p.n, p.mode >= 2u) * 2u;
  #|  let ar = a[ai]; let aim = a[ai + 1u];
  #|  let br = b[bi];
  #|  let bim = select(b[bi + 1u], -b[bi + 1u], (p.mode & 1u) == 1u);
  #|  let sc = bitcast<f32>(p.scale_bits);
  #|  out[ai] = sc * (ar * br - aim * bim);
  #|  out[ai + 1u] = sc * (ar * bim + aim * br);
  #|}

///|
/// Bluestein pad-and-chirp kernel: copies length-`n` complex rows into zero-padded length-`m` rows
/// while multiplying by chirp `w[k]` (or extracts `n` bins from length-`m` rows when `mode == 1`).
const WGSL_BLUESTEIN_PAD_EXTRACT : String =
  #|struct Params {
  #|  batch : u32,
  #|  n : u32,
  #|  m : u32,
  #|  mode : u32,
  #|  scale_bits : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read> chirp : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let tid = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (p.mode == 0u) {
  #|    let total = p.batch * p.m;
  #|    if (tid >= total) { return; }
  #|    let b = tid / p.m;
  #|    let k = tid % p.m;
  #|    let di = tid * 2u;
  #|    if (k < p.n) {
  #|      let si = (b * p.n + k) * 2u;
  #|      let ci = k * 2u;
  #|      let sr = src[si]; let sim = src[si + 1u];
  #|      let cr = chirp[ci]; let cim = chirp[ci + 1u];
  #|      dst[di] = sr * cr - sim * cim;
  #|      dst[di + 1u] = sr * cim + sim * cr;
  #|    } else {
  #|      dst[di] = 0.0;
  #|      dst[di + 1u] = 0.0;
  #|    }
  #|  } else {
  #|    let total = p.batch * p.n;
  #|    if (tid >= total) { return; }
  #|    let b = tid / p.n;
  #|    let k = tid % p.n;
  #|    let si = (b * p.m + k) * 2u;
  #|    let ci = k * 2u;
  #|    let di = tid * 2u;
  #|    let sc = bitcast<f32>(p.scale_bits);
  #|    let sr = src[si]; let sim = src[si + 1u];
  #|    let cr = chirp[ci]; let cim = chirp[ci + 1u];
  #|    dst[di] = sc * (sr * cr - sim * cim);
  #|    dst[di + 1u] = sc * (sr * cim + sim * cr);
  #|  }
  #|}

///|
/// Real FFT unpack: converts length-`(n/2)` complex FFT `Z` of packed even real input into
/// `n/2 + 1` Hermitian frequency bins `X[0..n/2]` (half-size FFT optimization for `rfft`).
const WGSL_RFFT_UNPACK : String =
  #|struct Params {
  #|  batch : u32,
  #|  half_n : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> z : array<f32>;
  #|@group(0) @binding(1) var<storage, read> tw : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> out : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let m = p.half_n;
  #|  let out_bins = m + 1u;
  #|  let tid = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  let total = p.batch * out_bins;
  #|  if (tid >= total) { return; }
  #|  let b = tid / out_bins;
  #|  let k = tid % out_bins;
  #|  let zb = b * m;
  #|  let di = (b * out_bins + k) * 2u;
  #|  if (k == 0u) {
  #|    let z0r = z[zb * 2u];
  #|    let z0i = z[zb * 2u + 1u];
  #|    out[di] = z0r + z0i;
  #|    out[di + 1u] = 0.0;
  #|    return;
  #|  }
  #|  if (k == m) {
  #|    let z0r = z[zb * 2u];
  #|    let z0i = z[zb * 2u + 1u];
  #|    out[di] = z0r - z0i;
  #|    out[di + 1u] = 0.0;
  #|    return;
  #|  }
  #|  let i1 = (zb + k) * 2u;
  #|  let i2 = (zb + (m - k)) * 2u;
  #|  let z1r = z[i1]; let z1i = z[i1 + 1u];
  #|  let z2r = z[i2]; let z2i = z[i2 + 1u];
  #|  let even_r = 0.5 * (z1r + z2r);
  #|  let even_i = 0.5 * (z1i - z2i);
  #|  let odd_r = 0.5 * (z1i + z2i);
  #|  let odd_i = -0.5 * (z1r - z2r);
  #|  let wr = tw[k * 2u];
  #|  let wi = tw[k * 2u + 1u];
  #|  out[di] = even_r + wr * odd_r - wi * odd_i;
  #|  out[di + 1u] = even_i + wr * odd_i + wi * odd_r;
  #|}

///|
/// Inverse Real FFT pack: converts `n/2 + 1` Hermitian frequency bins `X[0..n/2]` into
/// length-`(n/2)` complex spectrum `Z` whose IFFT yields the interleaved even/odd real samples.
const WGSL_IRFFT_PACK : String =
  #|struct Params {
  #|  batch : u32,
  #|  half_n : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read> tw : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> z : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let m = p.half_n;
  #|  let in_bins = m + 1u;
  #|  let tid = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  let total = p.batch * m;
  #|  if (tid >= total) { return; }
  #|  let b = tid / m;
  #|  let k = tid % m;
  #|  let xb = b * in_bins;
  #|  let di = (b * m + k) * 2u;
  #|  if (k == 0u) {
  #|    let x0 = x[xb * 2u];
  #|    let xm = x[(xb + m) * 2u];
  #|    z[di] = 0.5 * (x0 + xm);
  #|    z[di + 1u] = 0.5 * (x0 - xm);
  #|    return;
  #|  }
  #|  let i1 = (xb + k) * 2u;
  #|  let i2 = (xb + (m - k)) * 2u;
  #|  let x1r = x[i1]; let x1i = x[i1 + 1u];
  #|  let x2r = x[i2]; let x2i = x[i2 + 1u];
  #|  let even_r = 0.5 * (x1r + x2r);
  #|  let even_i = 0.5 * (x1i - x2i);
  #|  let diff_r = 0.5 * (x1r - x2r);
  #|  let diff_i = 0.5 * (x1i + x2i);
  #|  let wr = tw[k * 2u];
  #|  let wi = tw[k * 2u + 1u];
  #|  let rot_r = wr * diff_r - wi * diff_i;
  #|  let rot_i = wr * diff_i + wi * diff_r;
  #|  z[di] = even_r - rot_i;
  #|  z[di + 1u] = even_i + rot_r;
  #|}

///|
/// Batched 2D real `f32` matrix transpose `[batch, rows, cols] -> [batch, cols, rows]`.
const WGSL_TRANSPOSE_F32 : String =
  #|struct Params {
  #|  batch : u32,
  #|  rows : u32,
  #|  cols : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> src : array<f32>;
  #|@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
  #|@group(0) @binding(2) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(16, 16, 1)
  #|fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  #|  let c = gid.x; let r = gid.y; let b = gid.z;
  #|  if (b >= p.batch || r >= p.rows || c >= p.cols) { return; }
  #|  let plane = p.rows * p.cols;
  #|  dst[b * plane + c * p.rows + r] = src[b * plane + r * p.cols + c];
  #|}

///|
/// NCHW 2D Convolution backward w.r.t. input `dX` from `dY` and `W`.
const WGSL_CONV2D_BWD_INPUT : String =
  #|struct Params {
  #|  batch : u32,
  #|  c_in : u32,
  #|  h_in : u32,
  #|  w_in : u32,
  #|  c_out : u32,
  #|  kh : u32,
  #|  kw : u32,
  #|  sh : u32,
  #|  sw : u32,
  #|  ph : u32,
  #|  pw : u32,
  #|  h_out : u32,
  #|  w_out : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> dy : array<f32>;
  #|@group(0) @binding(1) var<storage, read> w : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> dx : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  let total = p.batch * p.c_in * p.h_in * p.w_in;
  #|  if (idx >= total) { return; }
  #|  let ix = idx % p.w_in;
  #|  let t1 = idx / p.w_in;
  #|  let iy = t1 % p.h_in;
  #|  let t2 = t1 / p.h_in;
  #|  let ci = t2 % p.c_in;
  #|  let n = t2 / p.c_in;
  #|  var acc : f32 = 0.0;
  #|  let dy_n = n * p.c_out * p.h_out * p.w_out;
  #|  let w_stride_co = p.c_in * p.kh * p.kw;
  #|  let w_ci_off = ci * p.kh * p.kw;
  #|  for (var co : u32 = 0u; co < p.c_out; co = co + 1u) {
  #|    let dy_co = dy_n + co * p.h_out * p.w_out;
  #|    let w_co = co * w_stride_co + w_ci_off;
  #|    for (var ky : u32 = 0u; ky < p.kh; ky = ky + 1u) {
  #|      let num_y = i32(iy) + i32(p.ph) - i32(ky);
  #|      if (num_y < 0 || (num_y % i32(p.sh)) != 0) { continue; }
  #|      let oy = u32(num_y / i32(p.sh));
  #|      if (oy >= p.h_out) { continue; }
  #|      let dy_row = dy_co + oy * p.w_out;
  #|      let w_row = w_co + ky * p.kw;
  #|      for (var kx : u32 = 0u; kx < p.kw; kx = kx + 1u) {
  #|        let num_x = i32(ix) + i32(p.pw) - i32(kx);
  #|        if (num_x < 0 || (num_x % i32(p.sw)) != 0) { continue; }
  #|        let ox = u32(num_x / i32(p.sw));
  #|        if (ox >= p.w_out) { continue; }
  #|        acc = fma(dy[dy_row + ox], w[w_row + kx], acc);
  #|      }
  #|    }
  #|  }
  #|  dx[idx] = acc;
  #|}

///|
/// NCHW 2D Convolution backward w.r.t. weight `dW` from `X` and `dY`.
const WGSL_CONV2D_BWD_WEIGHT : String =
  #|struct Params {
  #|  batch : u32,
  #|  c_in : u32,
  #|  h_in : u32,
  #|  w_in : u32,
  #|  c_out : u32,
  #|  kh : u32,
  #|  kw : u32,
  #|  sh : u32,
  #|  sw : u32,
  #|  ph : u32,
  #|  pw : u32,
  #|  h_out : u32,
  #|  w_out : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|  pad2 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read> dy : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> dw : array<f32>;
  #|@group(0) @binding(3) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  let total = p.c_out * p.c_in * p.kh * p.kw;
  #|  if (idx >= total) { return; }
  #|  let kx = idx % p.kw;
  #|  let t1 = idx / p.kw;
  #|  let ky = t1 % p.kh;
  #|  let t2 = t1 / p.kh;
  #|  let ci = t2 % p.c_in;
  #|  let co = t2 / p.c_in;
  #|  var acc : f32 = 0.0;
  #|  for (var n : u32 = 0u; n < p.batch; n = n + 1u) {
  #|    let x_base = (n * p.c_in + ci) * p.h_in * p.w_in;
  #|    let dy_base = (n * p.c_out + co) * p.h_out * p.w_out;
  #|    for (var oy : u32 = 0u; oy < p.h_out; oy = oy + 1u) {
  #|      let iy = i32(oy * p.sh + ky) - i32(p.ph);
  #|      if (iy < 0 || iy >= i32(p.h_in)) { continue; }
  #|      let x_row = x_base + u32(iy) * p.w_in;
  #|      let dy_row = dy_base + oy * p.w_out;
  #|      for (var ox : u32 = 0u; ox < p.w_out; ox = ox + 1u) {
  #|        let ix = i32(ox * p.sw + kx) - i32(p.pw);
  #|        if (ix >= 0 && ix < i32(p.w_in)) {
  #|          acc = fma(x[x_row + u32(ix)], dy[dy_row + ox], acc);
  #|        }
  #|      }
  #|    }
  #|  }
  #|  dw[idx] = acc;
  #|}

///|
/// Row-wise LayerNorm backward w.r.t. input `dX` (1 workgroup of 64 threads per row).
const WGSL_LAYER_NORM_BWD : String =
  #|struct Params {
  #|  rows : u32,
  #|  cols : u32,
  #|  eps_bits : u32,
  #|  pad0 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> x : array<f32>;
  #|@group(0) @binding(1) var<storage, read> dy : array<f32>;
  #|@group(0) @binding(2) var<storage, read> gamma : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> dx : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|var<workgroup> sh_a : array<f32, 64>;
  #|var<workgroup> sh_b : array<f32, 64>;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let row = wid.y * nwg.x + wid.x;
  #|  if (row >= p.rows) { return; }
  #|  let tid = lid.x;
  #|  let base = row * p.cols;
  #|  let inv_cols = 1.0 / f32(p.cols);
  #|  var s : f32 = 0.0;
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) { s = s + x[base + c]; }
  #|  sh_a[tid] = s;
  #|  workgroupBarrier();
  #|  for (var st : u32 = 32u; st > 0u; st = st >> 1u) {
  #|    if (tid < st) { sh_a[tid] = sh_a[tid] + sh_a[tid + st]; }
  #|    workgroupBarrier();
  #|  }
  #|  let mean = sh_a[0] * inv_cols;
  #|  var v : f32 = 0.0;
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) {
  #|    let d = x[base + c] - mean;
  #|    v = fma(d, d, v);
  #|  }
  #|  sh_b[tid] = v;
  #|  workgroupBarrier();
  #|  for (var st : u32 = 32u; st > 0u; st = st >> 1u) {
  #|    if (tid < st) { sh_b[tid] = sh_b[tid] + sh_b[tid + st]; }
  #|    workgroupBarrier();
  #|  }
  #|  let inv_std = inverseSqrt(sh_b[0] * inv_cols + bitcast<f32>(p.eps_bits));
  #|  workgroupBarrier();
  #|  var s_dy : f32 = 0.0;
  #|  var s_dy_xhat : f32 = 0.0;
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) {
  #|    let xhat = (x[base + c] - mean) * inv_std;
  #|    let gdy = dy[base + c] * gamma[c];
  #|    s_dy = s_dy + gdy;
  #|    s_dy_xhat = fma(gdy, xhat, s_dy_xhat);
  #|  }
  #|  sh_a[tid] = s_dy;
  #|  sh_b[tid] = s_dy_xhat;
  #|  workgroupBarrier();
  #|  for (var st : u32 = 32u; st > 0u; st = st >> 1u) {
  #|    if (tid < st) {
  #|      sh_a[tid] = sh_a[tid] + sh_a[tid + st];
  #|      sh_b[tid] = sh_b[tid] + sh_b[tid + st];
  #|    }
  #|    workgroupBarrier();
  #|  }
  #|  let m_dy = sh_a[0] * inv_cols;
  #|  let m_dy_xhat = sh_b[0] * inv_cols;
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) {
  #|    let xhat = (x[base + c] - mean) * inv_std;
  #|    let gdy = dy[base + c] * gamma[c];
  #|    dx[base + c] = inv_std * (gdy - m_dy - xhat * m_dy_xhat);
  #|  }
  #|}

///|
/// Fused Softmax + Cross-Entropy forward loss and backward gradient `dLogits = (softmax - one_hot) / rows`.
const WGSL_SOFTMAX_CE_BWD : String =
  #|struct Params {
  #|  rows : u32,
  #|  cols : u32,
  #|  pad0 : u32,
  #|  pad1 : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read> logits : array<f32>;
  #|@group(0) @binding(1) var<storage, read> targets : array<u32>;
  #|@group(0) @binding(2) var<storage, read_write> dlogits : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> losses : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|var<workgroup> sh_max : array<f32, 64>;
  #|var<workgroup> sh_sum : array<f32, 64>;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let row = wid.y * nwg.x + wid.x;
  #|  if (row >= p.rows) { return; }
  #|  let tid = lid.x;
  #|  let base = row * p.cols;
  #|  var mx : f32 = -3.4028234e38;
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) { mx = max(mx, logits[base + c]); }
  #|  sh_max[tid] = mx;
  #|  workgroupBarrier();
  #|  for (var st : u32 = 32u; st > 0u; st = st >> 1u) {
  #|    if (tid < st) { sh_max[tid] = max(sh_max[tid], sh_max[tid + st]); }
  #|    workgroupBarrier();
  #|  }
  #|  let rmax = sh_max[0];
  #|  var sm : f32 = 0.0;
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) { sm = sm + exp(logits[base + c] - rmax); }
  #|  sh_sum[tid] = sm;
  #|  workgroupBarrier();
  #|  for (var st : u32 = 32u; st > 0u; st = st >> 1u) {
  #|    if (tid < st) { sh_sum[tid] = sh_sum[tid] + sh_sum[tid + st]; }
  #|    workgroupBarrier();
  #|  }
  #|  let sum_exp = sh_sum[0];
  #|  let inv_sum = 1.0 / sum_exp;
  #|  let inv_rows = 1.0 / f32(p.rows);
  #|  let tgt = targets[row];
  #|  if (tid == 0u) {
  #|    losses[row] = -(logits[base + tgt] - rmax - log(sum_exp));
  #|  }
  #|  for (var c : u32 = tid; c < p.cols; c = c + 64u) {
  #|    let prob = exp(logits[base + c] - rmax) * inv_sum;
  #|    let g = select(prob, prob - 1.0, c == tgt);
  #|    dlogits[base + c] = g * inv_rows;
  #|  }
  #|}

///|
/// Fused GPU-resident AdamW optimizer step (updates `params`, `m`, `v` in-place in one pass).
const WGSL_ADAMW_STEP : String =
  #|struct Params {
  #|  n : u32,
  #|  lr_bits : u32,
  #|  beta1_bits : u32,
  #|  beta2_bits : u32,
  #|  eps_bits : u32,
  #|  wd_bits : u32,
  #|  bc1_inv_bits : u32,
  #|  bc2_inv_bits : u32,
  #|};
  #|@group(0) @binding(0) var<storage, read_write> param : array<f32>;
  #|@group(0) @binding(1) var<storage, read> grad : array<f32>;
  #|@group(0) @binding(2) var<storage, read_write> m_buf : array<f32>;
  #|@group(0) @binding(3) var<storage, read_write> v_buf : array<f32>;
  #|@group(0) @binding(4) var<uniform> p : Params;
  #|
  #|@compute @workgroup_size(64, 1, 1)
  #|fn main(
  #|  @builtin(workgroup_id) wid : vec3<u32>,
  #|  @builtin(local_invocation_id) lid : vec3<u32>,
  #|  @builtin(num_workgroups) nwg : vec3<u32>,
  #|) {
  #|  let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  #|  if (i >= p.n) { return; }
  #|  let lr = bitcast<f32>(p.lr_bits);
  #|  let b1 = bitcast<f32>(p.beta1_bits);
  #|  let b2 = bitcast<f32>(p.beta2_bits);
  #|  let eps = bitcast<f32>(p.eps_bits);
  #|  let wd = bitcast<f32>(p.wd_bits);
  #|  let bc1_inv = bitcast<f32>(p.bc1_inv_bits);
  #|  let bc2_inv = bitcast<f32>(p.bc2_inv_bits);
  #|  let g = grad[i];
  #|  let m_new = b1 * m_buf[i] + (1.0 - b1) * g;
  #|  let v_new = b2 * v_buf[i] + (1.0 - b2) * g * g;
  #|  m_buf[i] = m_new;
  #|  v_buf[i] = v_new;
  #|  let m_hat = m_new * bc1_inv;
  #|  let v_hat = v_new * bc2_inv;
  #|  let w = param[i] * (1.0 - lr * wd);
  #|  param[i] = w - lr * m_hat / (sqrt(v_hat) + eps);
  #|}

///|
/// Returns the built-in WGSL shader source by canonical name, or `None` if unknown.
/// Useful for inspecting shaders or exporting them to custom browser JS/WASM WebGPU pipelines.
pub fn wgsl_shader(name : String) -> String? {
  match name {
    "matmul_tiled" => Some(WGSL_MATMUL_TILED)
    "batched_matmul" => Some(WGSL_BATCHED_MATMUL)
    "conv2d_nchw" => Some(WGSL_CONV2D_NCHW)
    "layer_norm" => Some(WGSL_LAYER_NORM)
    "softmax" => Some(WGSL_SOFTMAX)
    "unary_op" => Some(WGSL_UNARY_OP)
    "binary_op" => Some(WGSL_BINARY_OP)
    "reduce" => Some(WGSL_REDUCE)
    "heat2d_step" => Some(WGSL_HEAT2D_STEP)
    "allen_cahn2d_step" => Some(WGSL_ALLEN_CAHN2D_STEP)
    "cahn_hilliard_mu" => Some(WGSL_CAHN_HILLIARD_MU)
    "cahn_hilliard_update" => Some(WGSL_CAHN_HILLIARD_UPDATE)
    "wave2d_step" => Some(WGSL_WAVE2D_STEP)
    "fdtd2d_h" => Some(WGSL_FDTD2D_H)
    "fdtd2d_e" => Some(WGSL_FDTD2D_E)
    "image_conv2d" => Some(WGSL_IMAGE_CONV2D)
    "fft1d_stockham_stage" => Some(WGSL_FFT1D_STOCKHAM_STAGE)
    "transpose_complex2d" => Some(WGSL_TRANSPOSE_COMPLEX2D)
    "pcg32_rng" => Some(WGSL_PCG32_RNG)
    "pairwise_dist_sq" => Some(WGSL_PAIRWISE_DIST_SQ)
    "lennard_jones" => Some(WGSL_LENNARD_JONES)
    "coulomb" => Some(WGSL_COULOMB)
    "mcmc_gaussian" => Some(WGSL_MCMC_GAUSSIAN)
    "batch_fit_gauss1d" => Some(WGSL_BATCH_FIT_GAUSS1D)
    "csr_spmv" => Some(WGSL_CSR_SPMV)
    "heat3d_step" => Some(WGSL_HEAT3D_STEP)
    "allen_cahn3d_step" => Some(WGSL_ALLEN_CAHN3D_STEP)
    "fdtd3d_h" => Some(WGSL_FDTD3D_H)
    "fdtd3d_e" => Some(WGSL_FDTD3D_E)
    "df_axpy" => Some(WGSL_DF_AXPY)
    "df_matmul" => Some(WGSL_DF_MATMUL)
    "df_heat2d_step" => Some(WGSL_DF_HEAT2D_STEP)
    "complex_mul" => Some(WGSL_COMPLEX_MUL)
    "bluestein_pad_extract" => Some(WGSL_BLUESTEIN_PAD_EXTRACT)
    "rfft_unpack" => Some(WGSL_RFFT_UNPACK)
    "irfft_pack" => Some(WGSL_IRFFT_PACK)
    "transpose_f32" => Some(WGSL_TRANSPOSE_F32)
    "conv2d_bwd_input" => Some(WGSL_CONV2D_BWD_INPUT)
    "conv2d_bwd_weight" => Some(WGSL_CONV2D_BWD_WEIGHT)
    "layer_norm_bwd" => Some(WGSL_LAYER_NORM_BWD)
    "softmax_ce_bwd" => Some(WGSL_SOFTMAX_CE_BWD)
    "adamw_step" => Some(WGSL_ADAMW_STEP)
    _ => None
  }
}

///|
/// Lists all 42 built-in WGSL compute shader names shipped in `gpu`.
pub fn wgsl_shader_names() -> Array[String] {
  [
    "matmul_tiled",
    "batched_matmul",
    "conv2d_nchw",
    "layer_norm",
    "softmax",
    "unary_op",
    "binary_op",
    "reduce",
    "heat2d_step",
    "allen_cahn2d_step",
    "cahn_hilliard_mu",
    "cahn_hilliard_update",
    "wave2d_step",
    "fdtd2d_h",
    "fdtd2d_e",
    "image_conv2d",
    "fft1d_stockham_stage",
    "transpose_complex2d",
    "pcg32_rng",
    "pairwise_dist_sq",
    "lennard_jones",
    "coulomb",
    "mcmc_gaussian",
    "batch_fit_gauss1d",
    "csr_spmv",
    "heat3d_step",
    "allen_cahn3d_step",
    "fdtd3d_h",
    "fdtd3d_e",
    "df_axpy",
    "df_matmul",
    "df_heat2d_step",
    "complex_mul",
    "bluestein_pad_extract",
    "rfft_unpack",
    "irfft_pack",
    "transpose_f32",
    "conv2d_bwd_input",
    "conv2d_bwd_weight",
    "layer_norm_bwd",
    "softmax_ce_bwd",
    "adamw_step",
  ]
}
