///|
/// Native & LLVM FFI bindings for `internal/webgpu`.

///|
#borrow(path_utf8)
extern "C" fn ffi_wgpu_load(path_utf8 : Bytes, len : Int) -> Int = "moonsci_wgpu_load"

///|
extern "C" fn ffi_wgpu_is_available() -> Int = "moonsci_wgpu_is_available"

///|
extern "C" fn ffi_wgpu_max_workgroups_per_dim() -> Int = "moonsci_wgpu_max_workgroups_per_dim"

///|
fn ffi_wgpu_browser_available() -> Int {
  0
}

///|
#borrow(out_buf)
extern "C" fn ffi_wgpu_device_info(
  out_buf : FixedArray[Byte],
  max_len : Int,
) -> Int = "moonsci_wgpu_device_info"

///|
#borrow(out_buf)
extern "C" fn ffi_wgpu_last_error(
  out_buf : FixedArray[Byte],
  max_len : Int,
) -> Int = "moonsci_wgpu_last_error"

///|
extern "C" fn ffi_wgpu_buffer_create(byte_size : Int, is_uniform : Int) -> Int = "moonsci_wgpu_buffer_create"

///|
#borrow(data)
extern "C" fn ffi_wgpu_buffer_write_f32(
  handle : Int,
  data : FixedArray[Float],
  count : Int,
) -> Int = "moonsci_wgpu_buffer_write_f32"

///|
#borrow(data)
extern "C" fn ffi_wgpu_buffer_write_u32(
  handle : Int,
  data : FixedArray[UInt],
  count : Int,
) -> Int = "moonsci_wgpu_buffer_write_u32"

///|
#borrow(out)
extern "C" fn ffi_wgpu_buffer_read_f32(
  handle : Int,
  out : FixedArray[Float],
  count : Int,
) -> Int = "moonsci_wgpu_buffer_read_f32"

///|
extern "C" fn ffi_wgpu_buffer_destroy(handle : Int) -> Unit = "moonsci_wgpu_buffer_destroy"

///|
extern "C" fn ffi_wgpu_buffer_copy(
  src_handle : Int,
  dst_handle : Int,
  byte_size : Int,
) -> Int = "moonsci_wgpu_buffer_copy"

///|
#borrow(wgsl_utf8, entry_utf8)
extern "C" fn ffi_wgpu_pipeline_create(
  wgsl_utf8 : Bytes,
  wgsl_len : Int,
  entry_utf8 : Bytes,
  entry_len : Int,
) -> Int = "moonsci_wgpu_pipeline_create"

///|
extern "C" fn ffi_wgpu_pipeline_destroy(handle : Int) -> Unit = "moonsci_wgpu_pipeline_destroy"

///|
#borrow(buf_handles)
extern "C" fn ffi_wgpu_dispatch(
  pipeline : Int,
  buf_handles : FixedArray[Int],
  num_bindings : Int,
  gx : Int,
  gy : Int,
  gz : Int,
) -> Int = "moonsci_wgpu_dispatch"

///|
extern "C" fn ffi_wgpu_dispatch_pingpong(
  pipeline : Int,
  buf_a : Int,
  buf_b : Int,
  uniform_buf : Int,
  extra_buf : Int,
  steps : Int,
  gx : Int,
  gy : Int,
  gz : Int,
) -> Int = "moonsci_wgpu_dispatch_pingpong"

///|
extern "C" fn ffi_wgpu_batch_begin() -> Int = "moonsci_wgpu_batch_begin"

///|
extern "C" fn ffi_wgpu_batch_end() -> Int = "moonsci_wgpu_batch_end"

///|
#borrow(a, b, c)
extern "C" fn ffi_cpu_sgemm_fast(
  m : Int,
  n : Int,
  k : Int,
  alpha : Float,
  a : FixedArray[Float],
  b : FixedArray[Float],
  beta : Float,
  c : FixedArray[Float],
) -> Int = "moonsci_cpu_sgemm_fast"

///|
#borrow(row_ptr, col_idx, vals, x, y)
extern "C" fn ffi_cpu_spmv_csr_f32(
  nrows : Int,
  row_ptr : FixedArray[UInt],
  col_idx : FixedArray[UInt],
  vals : FixedArray[Float],
  x : FixedArray[Float],
  y : FixedArray[Float],
) -> Int = "moonsci_cpu_spmv_csr_f32"

///|
#borrow(x, w, bias, y)
extern "C" fn ffi_cpu_conv2d_f32(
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
) -> Int = "moonsci_cpu_conv2d_f32"

///|
#borrow(pos, forces, pe_out)
extern "C" fn ffi_cpu_lj_forces_f32(
  n : Int,
  eps : Float,
  sigma : Float,
  cutoff : Float,
  box_len : Float,
  pos : FixedArray[Float],
  forces : FixedArray[Float],
  pe_out : FixedArray[Double],
) -> Int = "moonsci_cpu_lj_forces_f32"

///|
#borrow(buf_a, buf_b)
extern "C" fn ffi_cpu_heat2d_f32(
  nx : Int,
  ny : Int,
  r : Float,
  bc_mode : Int,
  dir_val : Float,
  steps : Int,
  buf_a : FixedArray[Float],
  buf_b : FixedArray[Float],
) -> Int = "moonsci_cpu_heat2d_f32"
