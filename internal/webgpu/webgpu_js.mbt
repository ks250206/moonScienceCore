///|
/// JavaScript target bindings for `internal/webgpu`.
/// Detects browser / Deno `navigator.gpu` and provides clean fallbacks for synchronous Node.js calls.

///|
extern "js" fn js_navigator_gpu_exists() -> Int =
  #| () => (typeof globalThis !== 'undefined' && globalThis.navigator && globalThis.navigator.gpu) ? 1 : 0

///|
fn ffi_wgpu_load(_path_utf8 : Bytes, _len : Int) -> Int {
  0
}

///|
fn ffi_wgpu_is_available() -> Int {
  0
}

///|
fn ffi_wgpu_max_workgroups_per_dim() -> Int {
  65535
}

///|
fn ffi_wgpu_browser_available() -> Int {
  js_navigator_gpu_exists()
}

///|
fn ffi_wgpu_device_info(_out_buf : FixedArray[Byte], _max_len : Int) -> Int {
  0
}

///|
fn ffi_wgpu_last_error(_out_buf : FixedArray[Byte], _max_len : Int) -> Int {
  0
}

///|
fn ffi_wgpu_buffer_create(_byte_size : Int, _is_uniform : Int) -> Int {
  -1
}

///|
fn ffi_wgpu_buffer_write_f32(
  _handle : Int,
  _data : FixedArray[Float],
  _count : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_buffer_write_u32(
  _handle : Int,
  _data : FixedArray[UInt],
  _count : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_buffer_read_f32(
  _handle : Int,
  _out : FixedArray[Float],
  _count : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_buffer_destroy(_handle : Int) -> Unit {
  ()
}

///|
fn ffi_wgpu_buffer_copy(
  _src_handle : Int,
  _dst_handle : Int,
  _byte_size : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_pipeline_create(
  _wgsl_utf8 : Bytes,
  _wgsl_len : Int,
  _entry_utf8 : Bytes,
  _entry_len : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_pipeline_destroy(_handle : Int) -> Unit {
  ()
}

///|
fn ffi_wgpu_dispatch(
  _pipeline : Int,
  _buf_handles : FixedArray[Int],
  _num_bindings : Int,
  _gx : Int,
  _gy : Int,
  _gz : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_dispatch_pingpong(
  _pipeline : Int,
  _buf_a : Int,
  _buf_b : Int,
  _uniform_buf : Int,
  _extra_buf : Int,
  _steps : Int,
  _gx : Int,
  _gy : Int,
  _gz : Int,
) -> Int {
  -1
}

///|
fn ffi_wgpu_batch_begin() -> Int {
  0
}

///|
fn ffi_wgpu_batch_end() -> Int {
  0
}

///|
fn ffi_cpu_sgemm_fast(
  _m : Int,
  _n : Int,
  _k : Int,
  _alpha : Float,
  _a : FixedArray[Float],
  _b : FixedArray[Float],
  _beta : Float,
  _c : FixedArray[Float],
) -> Int {
  -1
}

///|
fn ffi_cpu_spmv_csr_f32(
  _nrows : Int,
  _row_ptr : FixedArray[UInt],
  _col_idx : FixedArray[UInt],
  _vals : FixedArray[Float],
  _x : FixedArray[Float],
  _y : FixedArray[Float],
) -> Int {
  -1
}

///|
fn ffi_cpu_conv2d_f32(
  _batch : Int,
  _c_in : Int,
  _h_in : Int,
  _w_in : Int,
  _c_out : Int,
  _kh : Int,
  _kw : Int,
  _sh : Int,
  _sw : Int,
  _ph : Int,
  _pw : Int,
  _x : FixedArray[Float],
  _w : FixedArray[Float],
  _bias : FixedArray[Float],
  _has_bias : Int,
  _y : FixedArray[Float],
) -> Int {
  -1
}

///|
fn ffi_cpu_lj_forces_f32(
  _n : Int,
  _eps : Float,
  _sigma : Float,
  _cutoff : Float,
  _box_len : Float,
  _pos : FixedArray[Float],
  _forces : FixedArray[Float],
  _pe_out : FixedArray[Double],
) -> Int {
  -1
}

///|
fn ffi_cpu_heat2d_f32(
  _nx : Int,
  _ny : Int,
  _r : Float,
  _bc_mode : Int,
  _dir_val : Float,
  _steps : Int,
  _buf_a : FixedArray[Float],
  _buf_b : FixedArray[Float],
) -> Int {
  -1
}
