///|
/// Shared internal WebGPU + SIMD f32 compute acceleration backend for moonScienceCore.
///
/// - On `native` / `llvm`:
///   1. Dynamically loads `wgpu-native` / `Dawn` (`webgpu.h` C ABI) via `dlopen` / `LoadLibraryA`
///      when present (or loaded explicitly via `load(path)` or `MOONSCI_WEBGPU_LIB`).
///   2. Provides a built-in zero-dependency runtime-dispatched AVX-512 / AVX2+FMA / C99 `f32`
///      CPU fallback (`sgemm_fast`, `conv2d_f32_fast`, `spmv_csr_f32_fast`, etc.).
/// - On `js`:
///   Detects `globalThis.navigator?.gpu` for browser/Deno WebGPU and falls back to Pure MoonBit CPU.
/// - On `wasm` / `wasm-gc`:
///   Zero-overhead pure no-op stubs so Pure MoonBit kernels execute seamlessly.

///|
let enabled_flag : Ref[Bool] = Ref(true)

///|
pub fn set_enabled(enabled : Bool) -> Unit {
  enabled_flag.val = enabled
}

///|
pub fn is_enabled() -> Bool {
  enabled_flag.val
}

///|
pub fn load(path : String) -> Bool {
  let bytes = @utf8.encode(path)
  ffi_wgpu_load(bytes, bytes.length()) != 0
}

///|
pub fn is_available() -> Bool {
  enabled_flag.val && ffi_wgpu_is_available() != 0
}

///|
pub fn max_workgroups_per_dim() -> Int {
  let v = ffi_wgpu_max_workgroups_per_dim()
  if v > 0 {
    v
  } else {
    65535
  }
}

///|
pub fn is_browser_gpu_present() -> Bool {
  ffi_wgpu_browser_available() != 0
}

///|
pub fn device_info() -> String {
  let buf = FixedArray::make(256, b'\x00')
  let len = ffi_wgpu_device_info(buf, 256)
  if len <= 0 {
    return "CPU Fallback"
  }
  let out = Bytes::makei(len, fn(i) { buf[i] })
  @utf8.decode_lossy(out[:])
}

///|
pub fn last_error() -> String {
  let buf = FixedArray::make(512, b'\x00')
  let len = ffi_wgpu_last_error(buf, 512)
  if len <= 0 {
    return ""
  }
  let out = Bytes::makei(len, fn(i) { buf[i] })
  @utf8.decode_lossy(out[:])
}

///|
pub fn buffer_create(byte_size : Int, is_uniform : Bool) -> Int {
  if !enabled_flag.val {
    return -1
  }
  ffi_wgpu_buffer_create(byte_size, if is_uniform { 1 } else { 0 })
}

///|
pub fn buffer_write_f32(
  handle : Int,
  data : FixedArray[Float],
  count : Int,
) -> Int {
  ffi_wgpu_buffer_write_f32(handle, data, count)
}

///|
pub fn buffer_write_u32(
  handle : Int,
  data : FixedArray[UInt],
  count : Int,
) -> Int {
  ffi_wgpu_buffer_write_u32(handle, data, count)
}

///|
pub fn buffer_read_f32(
  handle : Int,
  out : FixedArray[Float],
  count : Int,
) -> Int {
  ffi_wgpu_buffer_read_f32(handle, out, count)
}

///|
pub fn buffer_destroy(handle : Int) -> Unit {
  ffi_wgpu_buffer_destroy(handle)
}

///|
pub fn buffer_copy(src_handle : Int, dst_handle : Int, byte_size : Int) -> Int {
  ffi_wgpu_buffer_copy(src_handle, dst_handle, byte_size)
}

///|
pub fn pipeline_create(wgsl : String, entry_point : String) -> Int {
  if !enabled_flag.val {
    return -1
  }
  let wgsl_b = @utf8.encode(wgsl)
  let entry_b = @utf8.encode(entry_point)
  ffi_wgpu_pipeline_create(wgsl_b, wgsl_b.length(), entry_b, entry_b.length())
}

///|
pub fn pipeline_destroy(handle : Int) -> Unit {
  ffi_wgpu_pipeline_destroy(handle)
}

///|
pub fn dispatch(
  pipeline : Int,
  buf_handles : FixedArray[Int],
  num_bindings : Int,
  gx : Int,
  gy : Int,
  gz : Int,
) -> Int {
  ffi_wgpu_dispatch(pipeline, buf_handles, num_bindings, gx, gy, gz)
}

///|
pub fn dispatch_pingpong(
  pipeline : Int,
  buf_a : Int,
  buf_b : Int,
  uniform_buf : Int,
  extra_buf : Int,
  steps : Int,
  gx : Int,
  gy : Int,
  gz : Int,
) -> Int {
  ffi_wgpu_dispatch_pingpong(
    pipeline, buf_a, buf_b, uniform_buf, extra_buf, steps, gx, gy, gz,
  )
}

///|
/// Begins a multi-pass WebGPU command recording batch so consecutive dispatches
/// share a single `WGPUCommandEncoder` and `wgpuQueueSubmit`. Nesting is supported.
pub fn batch_begin() -> Int {
  ffi_wgpu_batch_begin()
}

///|
/// Ends the current command batch; when the outermost batch completes, submits
/// all recorded compute passes to the GPU queue and runs any deferred destroys.
pub fn batch_end() -> Int {
  ffi_wgpu_batch_end()
}

///|
/// Native SIMD `f32` GEMM (`C = alpha * A * B + beta * C`).
/// Returns 0 on success, -1 on non-native targets.
pub fn sgemm_fast(
  m : Int,
  n : Int,
  k : Int,
  alpha : Float,
  a : FixedArray[Float],
  b : FixedArray[Float],
  beta : Float,
  c : FixedArray[Float],
) -> Int {
  ffi_cpu_sgemm_fast(m, n, k, alpha, a, b, beta, c)
}

///|
/// Native C99/SIMD `f32` CSR SpMV (`y = A * x`).
pub fn spmv_csr_f32_fast(
  nrows : Int,
  row_ptr : FixedArray[UInt],
  col_idx : FixedArray[UInt],
  vals : FixedArray[Float],
  x : FixedArray[Float],
  y : FixedArray[Float],
) -> Int {
  ffi_cpu_spmv_csr_f32(nrows, row_ptr, col_idx, vals, x, y)
}

///|
/// Native C99/SIMD `f32` 2D NCHW convolution.
pub fn conv2d_f32_fast(
  batch : Int,
  c_in : Int,
  h_in : Int,
  w_in : Int,
  c_out : Int,
  kh : Int,
  kw : Int,
  sh : Int,
  sw : Int,
  ph : Int,
  pw : Int,
  x : FixedArray[Float],
  w : FixedArray[Float],
  bias : FixedArray[Float],
  has_bias : Int,
  y : FixedArray[Float],
) -> Int {
  ffi_cpu_conv2d_f32(
    batch, c_in, h_in, w_in, c_out, kh, kw, sh, sw, ph, pw, x, w, bias, has_bias,
    y,
  )
}

///|
/// Native C99/SIMD `f32` 3D Lennard-Jones forces + potential energy.
pub fn lj_forces_f32_fast(
  n : Int,
  eps : Float,
  sigma : Float,
  cutoff : Float,
  box_len : Float,
  pos : FixedArray[Float],
  forces : FixedArray[Float],
  pe_out : FixedArray[Double],
) -> Int {
  ffi_cpu_lj_forces_f32(n, eps, sigma, cutoff, box_len, pos, forces, pe_out)
}

///|
/// Native C99/SIMD interior-split 2D heat diffusion fallback.
/// Returns 0 if result is in `buf_a`, 1 if result is in `buf_b`, or -1 on non-native targets.
pub fn heat2d_f32_fast(
  nx : Int,
  ny : Int,
  r : Float,
  bc_mode : Int,
  dir_val : Float,
  steps : Int,
  buf_a : FixedArray[Float],
  buf_b : FixedArray[Float],
) -> Int {
  ffi_cpu_heat2d_f32(nx, ny, r, bc_mode, dir_val, steps, buf_a, buf_b)
}
