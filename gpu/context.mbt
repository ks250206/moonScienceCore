///|
/// WebGPU compute acceleration & GPU-resident `f32` scientific computing package.
///
/// Provides GPU-resident `GpuBuffer`, `GpuTensor`, and `ComputeKernel` abstractions over:
/// - **Native / LLVM**: dynamically loaded `wgpu-native` / Dawn (`webgpu.h` C ABI) with zero
///   build-time external dependencies, falling back automatically to built-in AVX-512 / AVX2 / C99 `f32` SIMD.
/// - **JS**: `navigator.gpu` capability detection + Pure MoonBit `f32` fallback.
/// - **Wasm / Wasm-GC**: Pure MoonBit `f32` fallback + full WGSL shader export for browser bridges.

///|
/// Active compute backend selected by a `GpuContext`.
#derive(Eq, Debug)
pub(all) enum GpuBackend {
  WebGpu
  CpuFallback
}

///|
pub impl Show for GpuBackend with output(self, logger) {
  match self {
    WebGpu => logger.write_string("WebGpu")
    CpuFallback => logger.write_string("CpuFallback")
  }
}

///|
let wgpu_load_generation : Ref[Int] = Ref(0)

///|
/// Compute context managing WebGPU device state, pipeline cache, and fallback policy.
pub struct GpuContext {
  priv mut force_cpu : Bool
  priv mut cache_gen : Int
  priv pipe_cache : Map[String, ComputeKernel]
}

///|
/// Creates a compute context. Uses WebGPU automatically when available unless `prefer_gpu=false`.
pub fn GpuContext::new(prefer_gpu? : Bool = true) -> GpuContext {
  {
    force_cpu: !prefer_gpu,
    cache_gen: wgpu_load_generation.val,
    pipe_cache: {},
  }
}

///|
/// Dynamically loads a native WebGPU shared library (`libwgpu_native.so` / `.dylib` / `.dll` / Dawn).
/// Returns `true` if the library loaded and initialized a WebGPU device successfully.
pub fn GpuContext::load_native_library(path : String) -> Bool {
  let ok = @webgpu.load(path)
  if ok {
    wgpu_load_generation.val = wgpu_load_generation.val + 1
  }
  ok
}

///|
/// Returns whether a real WebGPU device is currently active on this context.
pub fn GpuContext::is_gpu_available(self : GpuContext) -> Bool {
  !self.force_cpu && @webgpu.is_available()
}

///|
/// Returns whether a browser / Deno `navigator.gpu` object is detected on the JS target.
pub fn GpuContext::is_browser_gpu_present(_self : GpuContext) -> Bool {
  @webgpu.is_browser_gpu_present()
}

///|
/// Returns the active compute backend (`WebGpu` or `CpuFallback`).
pub fn GpuContext::backend(self : GpuContext) -> GpuBackend {
  if self.is_gpu_available() {
    WebGpu
  } else {
    CpuFallback
  }
}

///|
/// Returns a human-readable description of the active GPU adapter or CPU SIMD fallback.
pub fn GpuContext::device_info(self : GpuContext) -> String {
  if self.force_cpu {
    return "CPU Fallback (forced)"
  }
  @webgpu.device_info()
}

///|
/// Enables or disables forcing CPU fallback even when a WebGPU device is available.
pub fn GpuContext::set_force_cpu(self : GpuContext, force : Bool) -> Unit {
  self.force_cpu = force
}

///|
/// Returns the most recent WebGPU error message (empty if none).
pub fn GpuContext::last_error(_self : GpuContext) -> String {
  @webgpu.last_error()
}

///|
/// Opaque handle to a compiled WGSL compute pipeline.
pub struct ComputeKernel {
  priv handle : Int
  wgsl : String
  entry_point : String
}

///|
/// Returns the WGSL source code of this kernel.
pub fn ComputeKernel::wgsl(self : ComputeKernel) -> String {
  self.wgsl
}

///|
/// Returns the entry point function name of this kernel.
pub fn ComputeKernel::entry_point(self : ComputeKernel) -> String {
  self.entry_point
}

///|
/// Compiles (or fetches from cache) a WGSL compute shader pipeline on the active WebGPU device.
/// When running on `CpuFallback`, returns a handle `-1` storing the WGSL source for inspection.
pub fn GpuContext::compile_wgsl(
  self : GpuContext,
  wgsl : String,
  entry_point? : String = "main",
) -> ComputeKernel raise @numeric.NumericError {
  if wgsl.length() == 0 {
    raise @numeric.InvalidInput("compile_wgsl: empty WGSL source")
  }
  if !self.is_gpu_available() {
    return { handle: -1, wgsl, entry_point }
  }
  if self.cache_gen != wgpu_load_generation.val {
    self.pipe_cache.clear()
    self.cache_gen = wgpu_load_generation.val
  }
  let cache_key = "\{entry_point}\u0000\{wgsl}"
  match self.pipe_cache.get(cache_key) {
    Some(k) => return k
    None => ()
  }
  let h = @webgpu.pipeline_create(wgsl, entry_point)
  if h <= 0 {
    let err = @webgpu.last_error()
    raise @numeric.InvalidInput(
      "compile_wgsl: failed to compile shader (\{err})",
    )
  }
  let k : ComputeKernel = { handle: h, wgsl, entry_point }
  self.pipe_cache.set(cache_key, k)
  k
}

///|
/// Begins a multi-pass WebGPU command batch so consecutive `dispatch` / `copy` calls
/// share a single `WGPUCommandEncoder` and `QueueSubmit`. Nesting is supported.
pub fn GpuContext::begin_batch(
  self : GpuContext,
) -> Unit raise @numeric.NumericError {
  if !self.is_gpu_available() {
    return
  }
  if @webgpu.batch_begin() != 0 {
    let err = @webgpu.last_error()
    raise @numeric.InvalidInput("GpuContext::begin_batch failed (\{err})")
  }
}

///|
/// Ends the current command batch, submitting all recorded passes on the outermost end.
pub fn GpuContext::end_batch(
  self : GpuContext,
) -> Unit raise @numeric.NumericError {
  if !self.is_gpu_available() {
    return
  }
  if @webgpu.batch_end() != 0 {
    let err = @webgpu.last_error()
    raise @numeric.InvalidInput("GpuContext::end_batch failed (\{err})")
  }
}

///|
/// Executes `f` inside a WebGPU command batch, automatically ending the batch even on error.
pub fn[T] GpuContext::with_batch(
  self : GpuContext,
  f : () -> T raise @numeric.NumericError,
) -> T raise @numeric.NumericError {
  if !self.is_gpu_available() {
    return f()
  }
  self.begin_batch()
  let mut ended = false
  defer {
    if !ended {
      let _ = @webgpu.batch_end()
    }
  }
  let res = f()
  ended = true
  self.end_batch()
  res
}

///|
/// Maximum supported elements in a single `f32`/`u32` buffer so `len * 4` never overflows 32-bit signed `Int`.
const MAX_BUFFER_ELEMENTS : Int = 536870911

///|
fn checked_mul(
  a : Int,
  b : Int,
  caller : String,
) -> Int raise @numeric.NumericError {
  if a < 0 || b < 0 {
    raise @numeric.InvalidDimension("\{caller}: negative dimension")
  }
  let prod = a.to_int64() * b.to_int64()
  if prod > MAX_BUFFER_ELEMENTS.to_int64() {
    raise @numeric.InvalidDimension(
      "\{caller}: element count overflow (\{a} * \{b})",
    )
  }
  prod.to_int()
}

///|
/// GPU-resident contiguous `f32` (or `u32` uniform/index) buffer with transparent CPU mirror fallback.
///
/// When `GpuContext` uses `WebGpu`, data resides in GPU storage/uniform memory (`handle > 0`)
/// and is only transferred on explicit `from_*` / `upload_*` / `to_*` calls.
pub struct GpuBuffer {
  priv len : Int
  priv is_uniform : Bool
  priv mut handle : Int
  priv host_f32 : FixedArray[Float]
  priv mut gpu_dirty : Bool
  priv mut destroyed : Bool
}

///|
fn GpuBuffer::check_alive(
  self : GpuBuffer,
  caller : String,
) -> Unit raise @numeric.NumericError {
  if self.destroyed {
    raise @numeric.InvalidInput("\{caller}: buffer has been destroyed")
  }
}

///|
/// Creates a zero-initialized GPU-resident `f32` storage buffer of length `len`.
pub fn GpuBuffer::zeros(
  ctx : GpuContext,
  len : Int,
) -> GpuBuffer raise @numeric.NumericError {
  if len < 0 || len > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension("GpuBuffer::zeros: invalid length \{len}")
  }
  let alloc_len = if len == 0 { 1 } else { len }
  let host = FixedArray::make(alloc_len, Float::from_int(0))
  let mut h = -1
  if ctx.is_gpu_available() {
    h = @webgpu.buffer_create(alloc_len * 4, false)
    if h <= 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer::zeros: WebGPU allocation failed (\{err})",
      )
    }
    if @webgpu.buffer_write_f32(h, host, alloc_len) != 0 {
      @webgpu.buffer_destroy(h)
      raise @numeric.InvalidInput("GpuBuffer::zeros: WebGPU write failed")
    }
  }
  {
    len,
    is_uniform: false,
    handle: h,
    host_f32: host,
    gpu_dirty: false,
    destroyed: false,
  }
}

///|
/// Uploads an `Array[Float]` to a new GPU-resident storage buffer.
pub fn GpuBuffer::from_floats(
  ctx : GpuContext,
  data : Array[Float],
) -> GpuBuffer raise @numeric.NumericError {
  let len = data.length()
  if len > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension(
      "GpuBuffer::from_floats: length \{len} exceeds buffer limit",
    )
  }
  let alloc_len = if len == 0 { 1 } else { len }
  let host = FixedArray::make(alloc_len, Float::from_int(0))
  for i = 0; i < len; i = i + 1 {
    host.unsafe_set(i, data.unsafe_get(i))
  }
  let mut h = -1
  if ctx.is_gpu_available() {
    h = @webgpu.buffer_create(alloc_len * 4, false)
    if h <= 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer::from_floats: WebGPU allocation failed (\{err})",
      )
    }
    if @webgpu.buffer_write_f32(h, host, alloc_len) != 0 {
      @webgpu.buffer_destroy(h)
      raise @numeric.InvalidInput("GpuBuffer::from_floats: WebGPU write failed")
    }
  }
  {
    len,
    is_uniform: false,
    handle: h,
    host_f32: host,
    gpu_dirty: false,
    destroyed: false,
  }
}

///|
/// Uploads a `FixedArray[Float]` directly to a new GPU-resident storage buffer (internal fast path).
fn GpuBuffer::from_fixed_floats(
  ctx : GpuContext,
  data : FixedArray[Float],
  len : Int,
) -> GpuBuffer raise @numeric.NumericError {
  if len < 0 || len > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension("GpuBuffer: invalid length \{len}")
  }
  let alloc_len = if len == 0 { 1 } else { len }
  let host = FixedArray::make(alloc_len, Float::from_int(0))
  for i = 0; i < len; i = i + 1 {
    host.unsafe_set(i, data.unsafe_get(i))
  }
  let mut h = -1
  if ctx.is_gpu_available() {
    h = @webgpu.buffer_create(alloc_len * 4, false)
    if h <= 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer: WebGPU allocation failed (\{err})",
      )
    }
    if @webgpu.buffer_write_f32(h, host, alloc_len) != 0 {
      @webgpu.buffer_destroy(h)
      raise @numeric.InvalidInput("GpuBuffer: WebGPU write failed")
    }
  }
  {
    len,
    is_uniform: false,
    handle: h,
    host_f32: host,
    gpu_dirty: false,
    destroyed: false,
  }
}

///|
/// Uploads an `Array[Double]` (converted to `f32`) to a new GPU-resident storage buffer.
pub fn GpuBuffer::from_doubles(
  ctx : GpuContext,
  data : Array[Double],
) -> GpuBuffer raise @numeric.NumericError {
  let len = data.length()
  if len > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension(
      "GpuBuffer::from_doubles: length \{len} exceeds buffer limit",
    )
  }
  let alloc_len = if len == 0 { 1 } else { len }
  let host = FixedArray::make(alloc_len, Float::from_int(0))
  for i = 0; i < len; i = i + 1 {
    host.unsafe_set(i, Float::from_double(data.unsafe_get(i)))
  }
  let mut h = -1
  if ctx.is_gpu_available() {
    h = @webgpu.buffer_create(alloc_len * 4, false)
    if h <= 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer::from_doubles: WebGPU allocation failed (\{err})",
      )
    }
    if @webgpu.buffer_write_f32(h, host, alloc_len) != 0 {
      @webgpu.buffer_destroy(h)
      raise @numeric.InvalidInput(
        "GpuBuffer::from_doubles: WebGPU write failed",
      )
    }
  }
  {
    len,
    is_uniform: false,
    handle: h,
    host_f32: host,
    gpu_dirty: false,
    destroyed: false,
  }
}

///|
/// Uploads `u32` words to a GPU uniform or storage buffer (padded to 16-byte alignment).
pub fn GpuBuffer::from_u32(
  ctx : GpuContext,
  data : Array[UInt],
  uniform? : Bool = false,
) -> GpuBuffer raise @numeric.NumericError {
  let len = data.length()
  if len > MAX_BUFFER_ELEMENTS - 4 {
    raise @numeric.InvalidDimension(
      "GpuBuffer::from_u32: length \{len} exceeds buffer limit",
    )
  }
  let padded = if len == 0 { 4 } else { ((len + 3) / 4) * 4 }
  let u = FixedArray::make(padded, 0U)
  let host = FixedArray::make(padded, Float::from_int(0))
  for i = 0; i < len; i = i + 1 {
    let v = data.unsafe_get(i)
    u.unsafe_set(i, v)
    host.unsafe_set(i, Float::reinterpret_from_uint(v))
  }
  let mut h = -1
  if ctx.is_gpu_available() {
    h = @webgpu.buffer_create(padded * 4, uniform)
    if h <= 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer::from_u32: WebGPU allocation failed (\{err})",
      )
    }
    if @webgpu.buffer_write_u32(h, u, padded) != 0 {
      @webgpu.buffer_destroy(h)
      raise @numeric.InvalidInput("GpuBuffer::from_u32: WebGPU write failed")
    }
  }
  {
    len,
    is_uniform: uniform,
    handle: h,
    host_f32: host,
    gpu_dirty: false,
    destroyed: false,
  }
}

///|
/// Creates an empty GPU-allocated output buffer (avoids unnecessary initial upload on GPU).
fn GpuBuffer::alloc_output(
  ctx : GpuContext,
  len : Int,
) -> GpuBuffer raise @numeric.NumericError {
  if len < 0 || len > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension("GpuBuffer: invalid length \{len}")
  }
  let alloc_len = if len == 0 { 1 } else { len }
  let host = FixedArray::make(alloc_len, Float::from_int(0))
  let mut h = -1
  if ctx.is_gpu_available() {
    h = @webgpu.buffer_create(alloc_len * 4, false)
    if h <= 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer: WebGPU output allocation failed (\{err})",
      )
    }
  }
  {
    len,
    is_uniform: false,
    handle: h,
    host_f32: host,
    gpu_dirty: h > 0,
    destroyed: false,
  }
}

///|
/// Returns the logical element count of the buffer.
pub fn GpuBuffer::length(self : GpuBuffer) -> Int {
  self.len
}

///|
/// Returns whether this buffer is backed by an active WebGPU device buffer.
pub fn GpuBuffer::is_on_gpu(self : GpuBuffer) -> Bool {
  !self.destroyed && self.handle > 0
}

///|
/// Overwrites buffer contents with new `Float` data.
pub fn GpuBuffer::upload_floats(
  self : GpuBuffer,
  data : Array[Float],
) -> Unit raise @numeric.NumericError {
  self.check_alive("GpuBuffer::upload_floats")
  if data.length() != self.len {
    raise @numeric.InvalidDimension(
      "GpuBuffer::upload_floats: expected \{self.len}, got \{data.length()}",
    )
  }
  for i = 0; i < self.len; i = i + 1 {
    self.host_f32.unsafe_set(i, data.unsafe_get(i))
  }
  if self.handle > 0 && self.len > 0 {
    if @webgpu.buffer_write_f32(self.handle, self.host_f32, self.len) != 0 {
      raise @numeric.InvalidInput(
        "GpuBuffer::upload_floats: WebGPU write failed",
      )
    }
  }
  self.gpu_dirty = false
}

///|
/// Flushes CPU-computed `host_f32` contents into GPU memory when this buffer has a GPU backing
/// (prevents stale GPU contents in mixed CPU/GPU residency flows).
fn GpuBuffer::finish_cpu_write(
  self : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  self.check_alive("GpuBuffer::finish_cpu_write")
  if self.handle > 0 && self.len > 0 {
    if @webgpu.buffer_write_f32(self.handle, self.host_f32, self.len) != 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer: WebGPU sync-to-device failed (\{err})",
      )
    }
  }
  self.gpu_dirty = false
}

///|
/// Synchronizes GPU memory back to `self.host_f32` if needed.
fn GpuBuffer::sync_to_host(
  self : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  self.check_alive("GpuBuffer::sync_to_host")
  if self.handle > 0 && self.gpu_dirty && self.len > 0 {
    if @webgpu.buffer_read_f32(self.handle, self.host_f32, self.len) != 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer: WebGPU readback failed (\{err})",
      )
    }
    self.gpu_dirty = false
  }
}

///|
/// Downloads buffer contents as `Array[Float]`.
pub fn GpuBuffer::to_floats(
  self : GpuBuffer,
) -> Array[Float] raise @numeric.NumericError {
  self.check_alive("GpuBuffer::to_floats")
  self.sync_to_host()
  Array::makei(self.len, fn(i) { self.host_f32.unsafe_get(i) })
}

///|
/// Downloads buffer contents promoted to `Array[Double]`.
pub fn GpuBuffer::to_doubles(
  self : GpuBuffer,
) -> Array[Double] raise @numeric.NumericError {
  self.check_alive("GpuBuffer::to_doubles")
  self.sync_to_host()
  Array::makei(self.len, fn(i) { self.host_f32.unsafe_get(i).to_double() })
}

///|
/// Explicitly releases the underlying WebGPU device buffer (idempotent).
/// Subsequent reads/writes/dispatches on a destroyed buffer raise `InvalidInput`.
pub fn GpuBuffer::destroy(self : GpuBuffer) -> Unit {
  if self.handle > 0 {
    @webgpu.buffer_destroy(self.handle)
    self.handle = -1
  }
  self.gpu_dirty = false
  self.destroyed = true
}

///|
/// Copies contents from `self` into an existing equal-length `dst` buffer without NaN hazards.
fn GpuBuffer::copy_into(
  self : GpuBuffer,
  ctx : GpuContext,
  dst : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  self.check_alive("GpuBuffer::copy_into(src)")
  dst.check_alive("GpuBuffer::copy_into(dst)")
  if self.len != dst.len {
    raise @numeric.InvalidDimension(
      "GpuBuffer::copy_into: length mismatch (\{self.len} != \{dst.len})",
    )
  }
  if self.len == 0 {
    return
  }
  if ctx.is_gpu_available() && self.handle > 0 && dst.handle > 0 {
    if @webgpu.buffer_copy(self.handle, dst.handle, self.len * 4) != 0 {
      let err = @webgpu.last_error()
      raise @numeric.InvalidInput(
        "GpuBuffer::copy_into: WebGPU buffer copy failed (\{err})",
      )
    }
    dst.gpu_dirty = true
    return
  }
  self.sync_to_host()
  for i = 0; i < self.len; i = i + 1 {
    dst.host_f32.unsafe_set(i, self.host_f32.unsafe_get(i))
  }
  dst.finish_cpu_write()
}

///|
/// Clones this buffer into a new independent `GpuBuffer`.
/// When backed by WebGPU, executes a zero-round-trip GPU-to-GPU copy (`copyBufferToBuffer`).
pub fn GpuBuffer::clone(
  self : GpuBuffer,
  ctx : GpuContext,
) -> GpuBuffer raise @numeric.NumericError {
  self.check_alive("GpuBuffer::clone")
  if ctx.is_gpu_available() && self.handle > 0 {
    let dst = GpuBuffer::alloc_output(ctx, self.len)
    if self.len > 0 {
      if @webgpu.buffer_copy(self.handle, dst.handle, self.len * 4) != 0 {
        dst.destroy()
        let err = @webgpu.last_error()
        raise @numeric.InvalidInput(
          "GpuBuffer::clone: WebGPU buffer copy failed (\{err})",
        )
      }
      dst.gpu_dirty = true
    } else {
      dst.gpu_dirty = false
    }
    return dst
  }
  self.sync_to_host()
  GpuBuffer::from_fixed_floats(ctx, self.host_f32, self.len)
}

///|
/// Dispatches a compiled WGSL `ComputeKernel` on the active WebGPU device.
/// Output buffers modified by the shader should be marked dirty (all non-uniform bindings are marked dirty).
pub fn GpuContext::dispatch(
  self : GpuContext,
  kernel : ComputeKernel,
  bindings : Array[GpuBuffer],
  workgroups_x : Int,
  workgroups_y? : Int = 1,
  workgroups_z? : Int = 1,
) -> Unit raise @numeric.NumericError {
  if !self.is_gpu_available() || kernel.handle <= 0 {
    raise @numeric.InvalidInput(
      "GpuContext::dispatch: WebGPU backend is not active",
    )
  }
  let nb = bindings.length()
  if nb == 0 || nb > 16 {
    raise @numeric.InvalidInput(
      "GpuContext::dispatch: binding count \{nb} must be in 1..16",
    )
  }
  let handles = FixedArray::make(nb, 0)
  for i = 0; i < nb; i = i + 1 {
    let b = bindings.unsafe_get(i)
    b.check_alive("GpuContext::dispatch")
    if b.handle <= 0 {
      raise @numeric.InvalidInput(
        "GpuContext::dispatch: binding \{i} is not allocated on GPU",
      )
    }
    handles.unsafe_set(i, b.handle)
  }
  let rc = @webgpu.dispatch(
    kernel.handle,
    handles,
    nb,
    workgroups_x,
    workgroups_y,
    workgroups_z,
  )
  if rc != 0 {
    let err = @webgpu.last_error()
    raise @numeric.InvalidInput("GpuContext::dispatch failed (\{err})")
  }
  for i = 0; i < nb; i = i + 1 {
    let b = bindings.unsafe_get(i)
    if !b.is_uniform {
      b.gpu_dirty = true
    }
  }
}

///|
/// Dispatches a 1D-linearized compute shader (`wg_idx = wid.y * nwg.x + wid.x`),
/// automatically splitting into a 2D `(gx, gy)` grid when `total_wg > maxComputeWorkgroupsPerDimension`.
fn GpuContext::dispatch_1d(
  self : GpuContext,
  kernel : ComputeKernel,
  bindings : Array[GpuBuffer],
  total_wg : Int,
) -> Unit raise @numeric.NumericError {
  if total_wg <= 0 {
    return
  }
  let max_wg = @webgpu.max_workgroups_per_dim()
  if total_wg <= max_wg {
    self.dispatch(kernel, bindings, total_wg)
  } else {
    let gx = max_wg
    let gy = ceil_div(total_wg, gx)
    if gy > max_wg {
      raise @numeric.InvalidInput(
        "GpuContext::dispatch_1d: workgroup count \{total_wg} exceeds 2D device limit",
      )
    }
    self.dispatch(kernel, bindings, gx, workgroups_y=gy)
  }
}

///|
/// Internal helper: create a temporary uniform buffer from `u32` words.
fn make_uniform(
  ctx : GpuContext,
  words : Array[UInt],
) -> GpuBuffer raise @numeric.NumericError {
  GpuBuffer::from_u32(ctx, words, uniform=true)
}

///|
fn f32_bits(v : Float) -> UInt {
  v.reinterpret_as_uint()
}

///|
fn f64_bits(v : Double) -> UInt {
  Float::from_double(v).reinterpret_as_uint()
}

///|
fn ceil_div(a : Int, b : Int) -> Int {
  (a + b - 1) / b
}

///|
/// GPU-resident N-dimensional `f32` tensor backed by a `GpuBuffer`.
pub struct GpuTensor {
  priv shape : Array[Int]
  priv buf : GpuBuffer
}

///|
fn product_shape(shape : Array[Int]) -> Int raise @numeric.NumericError {
  let mut total = 1
  for d in shape {
    if d < 0 {
      raise @numeric.InvalidDimension("GpuTensor: negative dimension \{d}")
    }
    total = checked_mul(total, d, "GpuTensor")
  }
  total
}

///|
/// Creates a `GpuTensor` from an `Array[Float]` and shape.
pub fn GpuTensor::new(
  ctx : GpuContext,
  shape : Array[Int],
  data : Array[Float],
) -> GpuTensor raise @numeric.NumericError {
  let n = product_shape(shape)
  if data.length() != n {
    raise @numeric.InvalidDimension(
      "GpuTensor::new: data length \{data.length()} != shape product \{n}",
    )
  }
  let buf = GpuBuffer::from_floats(ctx, data)
  { shape: shape.copy(), buf }
}

///|
/// Creates a `GpuTensor` from an `Array[Double]` (converted to `f32`) and shape.
pub fn GpuTensor::from_doubles(
  ctx : GpuContext,
  shape : Array[Int],
  data : Array[Double],
) -> GpuTensor raise @numeric.NumericError {
  let n = product_shape(shape)
  if data.length() != n {
    raise @numeric.InvalidDimension(
      "GpuTensor::from_doubles: data length \{data.length()} != shape product \{n}",
    )
  }
  let buf = GpuBuffer::from_doubles(ctx, data)
  { shape: shape.copy(), buf }
}

///|
/// Creates a zero-filled `GpuTensor` of the given shape.
pub fn GpuTensor::zeros(
  ctx : GpuContext,
  shape : Array[Int],
) -> GpuTensor raise @numeric.NumericError {
  let n = product_shape(shape)
  let buf = GpuBuffer::zeros(ctx, n)
  { shape: shape.copy(), buf }
}

///|
/// Creates a one-filled `GpuTensor` of the given shape.
pub fn GpuTensor::ones(
  ctx : GpuContext,
  shape : Array[Int],
) -> GpuTensor raise @numeric.NumericError {
  let n = product_shape(shape)
  let data = Array::make(n, Float::from_int(1))
  let buf = GpuBuffer::from_floats(ctx, data)
  { shape: shape.copy(), buf }
}

///|
pub fn GpuTensor::shape(self : GpuTensor) -> Array[Int] {
  self.shape.copy()
}

///|
pub fn GpuTensor::ndim(self : GpuTensor) -> Int {
  self.shape.length()
}

///|
pub fn GpuTensor::size(self : GpuTensor) -> Int {
  self.buf.length()
}

///|
pub fn GpuTensor::buffer(self : GpuTensor) -> GpuBuffer {
  self.buf
}

///|
pub fn GpuTensor::to_floats(
  self : GpuTensor,
) -> Array[Float] raise @numeric.NumericError {
  self.buf.to_floats()
}

///|
pub fn GpuTensor::to_doubles(
  self : GpuTensor,
) -> Array[Double] raise @numeric.NumericError {
  self.buf.to_doubles()
}

///|
/// Returns a view with a new shape sharing the same underlying GPU buffer.
pub fn GpuTensor::reshape(
  self : GpuTensor,
  new_shape : Array[Int],
) -> GpuTensor raise @numeric.NumericError {
  let n = product_shape(new_shape)
  if n != self.buf.length() {
    raise @numeric.InvalidDimension(
      "GpuTensor::reshape: element count \{n} != \{self.buf.length()}",
    )
  }
  { shape: new_shape.copy(), buf: self.buf }
}

///|
/// Releases the underlying GPU buffer.
pub fn GpuTensor::destroy(self : GpuTensor) -> Unit {
  self.buf.destroy()
}
