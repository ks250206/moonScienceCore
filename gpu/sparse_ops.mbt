///|
/// Domain 5: GPU-accelerated CSR Sparse Matrix-Vector Multiply (`spmv`),
/// GPU `f32` Krylov solvers (`cg_f32`, `bicgstab_f32`), and Mixed-Precision `f64`
/// Iterative Refinement (`mixed_precision_cg_f64`) achieving full double precision
/// using GPU `f32` inner solves!

///|
/// GPU-resident Compressed Sparse Row (CSR) matrix in `f32`.
pub struct GpuCsrMatrix {
  priv nrows : Int
  priv ncols : Int
  priv nnz : Int
  priv row_ptr_buf : GpuBuffer
  priv col_idx_buf : GpuBuffer
  priv vals_buf : GpuBuffer
  priv row_ptr_host : FixedArray[UInt]
  priv col_idx_host : FixedArray[UInt]
}

///|
/// Result of a GPU sparse linear solver (`cg_f32`, `bicgstab_f32`, `mixed_precision_cg_f64`).
#derive(Debug)
pub struct GpuSolveResult {
  x : Array[Double]
  iterations : Int
  residual_norm : Double
  converged : Bool
}

///|
pub impl Show for GpuSolveResult with output(self, logger) {
  logger.write_string(
    "GpuSolveResult(converged=\{self.converged}, iterations=\{self.iterations}, residual_norm=\{self.residual_norm})",
  )
}

///|
/// Constructs a GPU-resident `GpuCsrMatrix` from CSR arrays (`row_ptr`, `col_idx`, `values`).
pub fn GpuCsrMatrix::new(
  ctx : GpuContext,
  nrows : Int,
  ncols : Int,
  row_ptr : Array[Int],
  col_idx : Array[Int],
  values : Array[Double],
) -> GpuCsrMatrix raise @numeric.NumericError {
  if nrows <= 0 || ncols <= 0 {
    raise @numeric.InvalidDimension("GpuCsrMatrix::new: non-positive dimensions")
  }
  if row_ptr.length() != nrows + 1 {
    raise @numeric.InvalidDimension(
      "GpuCsrMatrix::new: row_ptr length \{row_ptr.length()} != nrows + 1 (\{nrows + 1})",
    )
  }
  let nnz = values.length()
  if col_idx.length() != nnz || row_ptr[0] != 0 || row_ptr[nrows] != nnz {
    raise @numeric.InvalidDimension("GpuCsrMatrix::new: inconsistent CSR structure")
  }
  let rp_u = Array::make(nrows + 1, 0U)
  let rp_h = FixedArray::make(nrows + 1, 0U)
  for i = 0; i <= nrows; i = i + 1 {
    let v = row_ptr[i]
    if v < 0 || (i > 0 && v < row_ptr[i - 1]) {
      raise @numeric.InvalidInput("GpuCsrMatrix::new: row_ptr not monotonic")
    }
    let vu = v.reinterpret_as_uint()
    rp_u[i] = vu
    rp_h.unsafe_set(i, vu)
  }
  let ci_u = Array::make(if nnz == 0 { 1 } else { nnz }, 0U)
  let ci_h = FixedArray::make(if nnz == 0 { 1 } else { nnz }, 0U)
  for k = 0; k < nnz; k = k + 1 {
    let c = col_idx[k]
    if c < 0 || c >= ncols {
      raise @numeric.InvalidDimension("GpuCsrMatrix::new: column index \{c} out of range")
    }
    let cu = c.reinterpret_as_uint()
    ci_u[k] = cu
    ci_h.unsafe_set(k, cu)
  }
  let row_ptr_buf = GpuBuffer::from_u32(ctx, rp_u, uniform=false)
  errdefer row_ptr_buf.destroy()
  let col_idx_buf = GpuBuffer::from_u32(ctx, ci_u, uniform=false)
  errdefer col_idx_buf.destroy()
  let vals_buf = GpuBuffer::from_doubles(ctx, values)
  {
    nrows,
    ncols,
    nnz,
    row_ptr_buf,
    col_idx_buf,
    vals_buf,
    row_ptr_host: rp_h,
    col_idx_host: ci_h,
  }
}

///|
pub fn GpuCsrMatrix::nrows(self : GpuCsrMatrix) -> Int {
  self.nrows
}

///|
pub fn GpuCsrMatrix::ncols(self : GpuCsrMatrix) -> Int {
  self.ncols
}

///|
pub fn GpuCsrMatrix::nnz(self : GpuCsrMatrix) -> Int {
  self.nnz
}

///|
pub fn GpuCsrMatrix::destroy(self : GpuCsrMatrix) -> Unit {
  self.row_ptr_buf.destroy()
  self.col_idx_buf.destroy()
  self.vals_buf.destroy()
}

///|
/// Executes `y = A * x` into an existing output `GpuBuffer` (zero-allocation inner loop helper).
fn spmv_into(
  ctx : GpuContext,
  mat : GpuCsrMatrix,
  x : GpuBuffer,
  y : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  mat.row_ptr_buf.check_alive("gpu::spmv(mat)")
  mat.col_idx_buf.check_alive("gpu::spmv(mat)")
  mat.vals_buf.check_alive("gpu::spmv(mat)")
  x.check_alive("gpu::spmv(x)")
  y.check_alive("gpu::spmv(y)")
  if ctx.is_gpu_available() &&
    mat.row_ptr_buf.is_on_gpu() &&
    mat.col_idx_buf.is_on_gpu() &&
    mat.vals_buf.is_on_gpu() &&
    x.is_on_gpu() &&
    y.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_CSR_SPMV)
    let u = make_uniform(ctx, [mat.nrows.reinterpret_as_uint(), 0U, 0U, 0U])
    defer u.destroy()
    ctx.dispatch_1d(
      kern,
      [mat.row_ptr_buf, mat.col_idx_buf, mat.vals_buf, x, y, u],
      ceil_div(mat.nrows, 64),
    )
    return
  }
  x.sync_to_host()
  mat.vals_buf.sync_to_host()
  if @webgpu.spmv_csr_f32_fast(
      mat.nrows,
      mat.row_ptr_host,
      mat.col_idx_host,
      mat.vals_buf.host_f32,
      x.host_f32,
      y.host_f32,
    ) !=
    0 {
    let rp = mat.row_ptr_host
    let ci = mat.col_idx_host
    let vals = mat.vals_buf.host_f32
    let xd = x.host_f32
    let yd = y.host_f32
    let zero = Float::from_int(0)
    for i = 0; i < mat.nrows; i = i + 1 {
      let start = rp.unsafe_get(i).reinterpret_as_int()
      let end = rp.unsafe_get(i + 1).reinterpret_as_int()
      let mut acc = zero
      for k = start; k < end; k = k + 1 {
        acc = acc +
          vals.unsafe_get(k) * xd.unsafe_get(ci.unsafe_get(k).reinterpret_as_int())
      }
      yd.unsafe_set(i, acc)
    }
  }
  y.finish_cpu_write()
}

///|
/// Sparse Matrix-Vector Multiply `y = A * x` on GPU (or SIMD/pure CPU fallback).
pub fn spmv(
  ctx : GpuContext,
  mat : GpuCsrMatrix,
  x : GpuBuffer,
) -> GpuBuffer raise @numeric.NumericError {
  if x.length() != mat.ncols {
    raise @numeric.InvalidDimension(
      "gpu::spmv: vector length \{x.length()} != ncols \{mat.ncols}",
    )
  }
  let y = GpuBuffer::alloc_output(ctx, mat.nrows)
  errdefer y.destroy()
  spmv_into(ctx, mat, x, y)
  y
}

///|
/// Internal GPU/CPU vector update `y[i] = alpha * a[i] + b[i]` into existing `out` buffer.
fn axpy_into(
  ctx : GpuContext,
  alpha : Double,
  a : GpuBuffer,
  b : GpuBuffer,
  out : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  a.check_alive("gpu::axpy_into(a)")
  b.check_alive("gpu::axpy_into(b)")
  out.check_alive("gpu::axpy_into(out)")
  let n = a.length()
  if ctx.is_gpu_available() && a.is_on_gpu() && b.is_on_gpu() && out.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_BINARY_OP)
    let u = make_uniform(ctx, [n.reinterpret_as_uint(), 3U, f64_bits(alpha), 0U])
    defer u.destroy()
    ctx.dispatch_1d(kern, [a, b, out, u], ceil_div(n, 64))
    return
  }
  a.sync_to_host()
  b.sync_to_host()
  let af = Float::from_double(alpha)
  for i = 0; i < n; i = i + 1 {
    out.host_f32.unsafe_set(
      i,
      af * a.host_f32.unsafe_get(i) + b.host_f32.unsafe_get(i),
    )
  }
  out.finish_cpu_write()
}

///|
/// Internal GPU/CPU elementwise product `out[i] = a[i] * b[i]` into existing `out` buffer.
fn mul_into(
  ctx : GpuContext,
  a : GpuBuffer,
  b : GpuBuffer,
  out : GpuBuffer,
) -> Unit raise @numeric.NumericError {
  a.check_alive("gpu::mul_into(a)")
  b.check_alive("gpu::mul_into(b)")
  out.check_alive("gpu::mul_into(out)")
  let n = a.length()
  if ctx.is_gpu_available() && a.is_on_gpu() && b.is_on_gpu() && out.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_BINARY_OP)
    let u = make_uniform(ctx, [n.reinterpret_as_uint(), 2U, f64_bits(1.0), 0U])
    defer u.destroy()
    ctx.dispatch_1d(kern, [a, b, out, u], ceil_div(n, 64))
    return
  }
  a.sync_to_host()
  b.sync_to_host()
  for i = 0; i < n; i = i + 1 {
    out.host_f32.unsafe_set(
      i,
      a.host_f32.unsafe_get(i) * b.host_f32.unsafe_get(i),
    )
  }
  out.finish_cpu_write()
}

///|
/// Extracts Jacobi inverse diagonal `inv_d[i] = 1 / A[i,i]` (or `1.0` if near zero).
fn extract_inv_diag(
  ctx : GpuContext,
  mat : GpuCsrMatrix,
) -> GpuBuffer raise @numeric.NumericError {
  mat.vals_buf.sync_to_host()
  let n = mat.nrows
  let inv_d = FixedArray::make(n, Float::from_int(1))
  let rp = mat.row_ptr_host
  let ci = mat.col_idx_host
  let vals = mat.vals_buf.host_f32
  for i = 0; i < n; i = i + 1 {
    let start = rp.unsafe_get(i).reinterpret_as_int()
    let end = rp.unsafe_get(i + 1).reinterpret_as_int()
    for k = start; k < end; k = k + 1 {
      if ci.unsafe_get(k).reinterpret_as_int() == i {
        let d = vals.unsafe_get(k).to_double()
        if d.abs() > 1.0e-12 {
          inv_d.unsafe_set(i, Float::from_double(1.0 / d))
        }
        break
      }
    }
  }
  GpuBuffer::from_fixed_floats(ctx, inv_d, n)
}

///|
/// GPU-resident Conjugate Gradient solver for symmetric positive-definite CSR systems `A * x = b` in `f32`.
/// Supports optional Jacobi diagonal preconditioning (`precond=true`) and configurable residual-check interval.
pub fn cg_f32(
  ctx : GpuContext,
  mat : GpuCsrMatrix,
  b : Array[Double],
  x0? : Array[Double]? = None,
  tol? : Double = 1.0e-5,
  max_iter? : Int = 500,
  precond? : Bool = false,
  check_interval? : Int = 1,
) -> GpuSolveResult raise @numeric.NumericError {
  if mat.nrows != mat.ncols || b.length() != mat.nrows {
    raise @numeric.InvalidDimension(
      "gpu::cg_f32: square matrix and matching RHS required",
    )
  }
  if check_interval <= 0 {
    raise @numeric.InvalidInput("gpu::cg_f32: check_interval must be >= 1")
  }
  let n = mat.nrows
  match x0 {
    Some(xv) =>
      if xv.length() != n {
        raise @numeric.InvalidDimension("gpu::cg_f32: x0 length mismatch")
      }
    None => ()
  }
  let b_buf = GpuBuffer::from_doubles(ctx, b)
  defer b_buf.destroy()
  let x0_buf = match x0 {
    Some(xv) => GpuBuffer::from_doubles(ctx, xv)
    None => GpuBuffer::zeros(ctx, n)
  }
  defer x0_buf.destroy()
  let x1_buf = GpuBuffer::alloc_output(ctx, n)
  defer x1_buf.destroy()
  let ap_buf = GpuBuffer::alloc_output(ctx, n)
  defer ap_buf.destroy()
  let r0_buf = GpuBuffer::alloc_output(ctx, n)
  defer r0_buf.destroy()
  let r1_buf = GpuBuffer::alloc_output(ctx, n)
  defer r1_buf.destroy()
  let p0_buf = GpuBuffer::alloc_output(ctx, n)
  defer p0_buf.destroy()
  let p1_buf = GpuBuffer::alloc_output(ctx, n)
  defer p1_buf.destroy()
  let inv_d_buf = if precond {
    Some(extract_inv_diag(ctx, mat))
  } else {
    None
  }
  defer {
    match inv_d_buf {
      Some(d) => d.destroy()
      None => ()
    }
  }
  let z_buf = if precond { Some(GpuBuffer::alloc_output(ctx, n)) } else { None }
  defer {
    match z_buf {
      Some(z) => z.destroy()
      None => ()
    }
  }

  let mut x_buf = x0_buf
  let mut x_tmp = x1_buf
  let mut r_buf = r0_buf
  let mut r_tmp = r1_buf
  let mut p_buf = p0_buf
  let mut p_tmp = p1_buf

  // r0 = b - A * x0
  spmv_into(ctx, mat, x_buf, ap_buf)
  axpy_into(ctx, -1.0, ap_buf, b_buf, r_buf)
  match (inv_d_buf, z_buf) {
    (Some(inv_d), Some(z)) => {
      mul_into(ctx, inv_d, r_buf, z)
      z.copy_into(ctx, p_buf)
    }
    _ => r_buf.copy_into(ctx, p_buf)
  }

  let b_norm = dot(ctx, b_buf, b_buf).sqrt()
  let abs_tol = tol * (if b_norm > 1.0e-12 { b_norm } else { 1.0 })
  let mut res_norm = dot(ctx, r_buf, r_buf).sqrt()
  let mut rz_old = match z_buf {
    Some(z) => dot(ctx, r_buf, z)
    None => res_norm * res_norm
  }
  let mut iters = 0
  let mut converged = res_norm <= abs_tol

  while !converged && iters < max_iter {
    spmv_into(ctx, mat, p_buf, ap_buf)
    let pap = dot(ctx, p_buf, ap_buf)
    if pap <= 1.0e-30 {
      break
    }
    let alpha = rz_old / pap
    // Batch x and r updates together before reduction
    ctx.with_batch(() => {
      axpy_into(ctx, alpha, p_buf, x_buf, x_tmp)
      axpy_into(ctx, -alpha, ap_buf, r_buf, r_tmp)
    })
    let tx = x_buf; x_buf = x_tmp; x_tmp = tx
    let tr = r_buf; r_buf = r_tmp; r_tmp = tr
    iters += 1
    let rz_new = match (inv_d_buf, z_buf) {
      (Some(inv_d), Some(z)) => {
        mul_into(ctx, inv_d, r_buf, z)
        dot(ctx, r_buf, z)
      }
      _ => dot(ctx, r_buf, r_buf)
    }
    let do_check = iters % check_interval == 0 ||
      iters == max_iter ||
      rz_new <= 1.0e-30
    if do_check {
      res_norm = if precond {
        dot(ctx, r_buf, r_buf).sqrt()
      } else {
        rz_new.sqrt()
      }
      if res_norm <= abs_tol {
        converged = true
        break
      }
    } else if !precond {
      res_norm = rz_new.sqrt()
      if res_norm <= abs_tol {
        converged = true
        break
      }
    }
    if rz_old.abs() <= 1.0e-30 {
      break
    }
    let beta = rz_new / rz_old
    match z_buf {
      Some(z) => axpy_into(ctx, beta, p_buf, z, p_tmp)
      None => axpy_into(ctx, beta, p_buf, r_buf, p_tmp)
    }
    let tp = p_buf; p_buf = p_tmp; p_tmp = tp
    rz_old = rz_new
  }

  let x_out = x_buf.to_doubles()
  { x: x_out, iterations: iters, residual_norm: res_norm, converged }
}

///|
/// GPU-resident BiCGSTAB solver for general non-symmetric CSR systems `A * x = b` in `f32`.
/// Supports optional right Jacobi diagonal preconditioning (`precond=true`) and `check_interval`.
pub fn bicgstab_f32(
  ctx : GpuContext,
  mat : GpuCsrMatrix,
  b : Array[Double],
  x0? : Array[Double]? = None,
  tol? : Double = 1.0e-5,
  max_iter? : Int = 500,
  precond? : Bool = false,
  check_interval? : Int = 1,
) -> GpuSolveResult raise @numeric.NumericError {
  if mat.nrows != mat.ncols || b.length() != mat.nrows {
    raise @numeric.InvalidDimension(
      "gpu::bicgstab_f32: square matrix and matching RHS required",
    )
  }
  if check_interval <= 0 {
    raise @numeric.InvalidInput("gpu::bicgstab_f32: check_interval must be >= 1")
  }
  let n = mat.nrows
  match x0 {
    Some(xv) =>
      if xv.length() != n {
        raise @numeric.InvalidDimension("gpu::bicgstab_f32: x0 length mismatch")
      }
    None => ()
  }
  let b_buf = GpuBuffer::from_doubles(ctx, b)
  defer b_buf.destroy()
  let x0_buf = match x0 {
    Some(xv) => GpuBuffer::from_doubles(ctx, xv)
    None => GpuBuffer::zeros(ctx, n)
  }
  defer x0_buf.destroy()
  let x1_buf = GpuBuffer::alloc_output(ctx, n)
  defer x1_buf.destroy()
  let r_buf = GpuBuffer::alloc_output(ctx, n)
  defer r_buf.destroy()
  let r0_buf = GpuBuffer::alloc_output(ctx, n)
  defer r0_buf.destroy()
  let p_buf = GpuBuffer::alloc_output(ctx, n)
  defer p_buf.destroy()
  let p_tmp = GpuBuffer::alloc_output(ctx, n)
  defer p_tmp.destroy()
  let v_buf = GpuBuffer::alloc_output(ctx, n)
  defer v_buf.destroy()
  let s_buf = GpuBuffer::alloc_output(ctx, n)
  defer s_buf.destroy()
  let t_buf = GpuBuffer::alloc_output(ctx, n)
  defer t_buf.destroy()
  let inv_d_buf = if precond {
    Some(extract_inv_diag(ctx, mat))
  } else {
    None
  }
  defer {
    match inv_d_buf {
      Some(d) => d.destroy()
      None => ()
    }
  }
  let phat_buf = if precond {
    Some(GpuBuffer::alloc_output(ctx, n))
  } else {
    None
  }
  defer {
    match phat_buf {
      Some(ph) => ph.destroy()
      None => ()
    }
  }
  let shat_buf = if precond {
    Some(GpuBuffer::alloc_output(ctx, n))
  } else {
    None
  }
  defer {
    match shat_buf {
      Some(sh) => sh.destroy()
      None => ()
    }
  }

  let mut x_buf = x0_buf
  let mut x_tmp = x1_buf

  spmv_into(ctx, mat, x_buf, v_buf)
  axpy_into(ctx, -1.0, v_buf, b_buf, r_buf)
  r_buf.copy_into(ctx, r0_buf)
  r_buf.copy_into(ctx, p_buf)

  let b_norm = dot(ctx, b_buf, b_buf).sqrt()
  let abs_tol = tol * (if b_norm > 1.0e-12 { b_norm } else { 1.0 })
  let mut rho_old = dot(ctx, r0_buf, r_buf)
  let mut res_norm = dot(ctx, r_buf, r_buf).sqrt()
  let mut iters = 0
  let mut converged = res_norm <= abs_tol

  while !converged && iters < max_iter {
    let p_eff = match (inv_d_buf, phat_buf) {
      (Some(inv_d), Some(ph)) => {
        mul_into(ctx, inv_d, p_buf, ph)
        ph
      }
      _ => p_buf
    }
    spmv_into(ctx, mat, p_eff, v_buf)
    let r0v = dot(ctx, r0_buf, v_buf)
    if r0v.abs() <= 1.0e-30 {
      break
    }
    let alpha = rho_old / r0v
    axpy_into(ctx, -alpha, v_buf, r_buf, s_buf)
    let do_check = (iters + 1) % check_interval == 0 || iters + 1 == max_iter
    if do_check {
      let s_norm = dot(ctx, s_buf, s_buf).sqrt()
      if s_norm <= abs_tol {
        axpy_into(ctx, alpha, p_eff, x_buf, x_tmp)
        let tx = x_buf; x_buf = x_tmp; x_tmp = tx
        res_norm = s_norm
        iters += 1
        converged = true
        break
      }
    }
    let s_eff = match (inv_d_buf, shat_buf) {
      (Some(inv_d), Some(sh)) => {
        mul_into(ctx, inv_d, s_buf, sh)
        sh
      }
      _ => s_buf
    }
    spmv_into(ctx, mat, s_eff, t_buf)
    let tt = dot(ctx, t_buf, t_buf)
    if tt <= 1.0e-30 {
      // s (or A * M^-1 * s) vanished — apply the half-step x += alpha * p_eff before exiting
      axpy_into(ctx, alpha, p_eff, x_buf, x_tmp)
      let tx = x_buf; x_buf = x_tmp; x_tmp = tx
      s_buf.copy_into(ctx, r_buf)
      res_norm = dot(ctx, r_buf, r_buf).sqrt()
      iters += 1
      converged = res_norm <= abs_tol
      break
    }
    let omega = dot(ctx, t_buf, s_buf) / tt
    // Batch x and r updates together
    ctx.with_batch(() => {
      axpy_into(ctx, alpha, p_eff, x_buf, x_tmp)
      axpy_into(ctx, omega, s_eff, x_tmp, x_buf)
      axpy_into(ctx, -omega, t_buf, s_buf, r_buf)
    })
    iters += 1
    if do_check {
      res_norm = dot(ctx, r_buf, r_buf).sqrt()
      if res_norm <= abs_tol {
        converged = true
        break
      }
    }
    if omega.abs() <= 1.0e-30 {
      break
    }
    let rho_new = dot(ctx, r0_buf, r_buf)
    if rho_new.abs() <= 1.0e-30 {
      break
    }
    let beta = (rho_new / rho_old) * (alpha / omega)
    ctx.with_batch(() => {
      axpy_into(ctx, -omega, v_buf, p_buf, p_tmp)
      axpy_into(ctx, beta, p_tmp, r_buf, p_buf)
    })
    rho_old = rho_new
  }
  if !converged {
    res_norm = dot(ctx, r_buf, r_buf).sqrt()
    converged = res_norm <= abs_tol
  }

  let x_out = x_buf.to_doubles()
  { x: x_out, iterations: iters, residual_norm: res_norm, converged }
}

///|
/// Mixed-Precision Iterative Refinement CG (`f64` residual + GPU `f32` correction solves).
///
/// Computes exact `f64` residuals `r = b - A * x` on CPU, solves the scaled correction system
/// `A * d = r / ||r||` on GPU in fast `f32` via `cg_f32`, and updates `x <- x + ||r|| * d`
/// in `f64` until full double-precision tolerance (`tol = 1e-12`) is achieved!
pub fn mixed_precision_cg_f64(
  ctx : GpuContext,
  nrows : Int,
  row_ptr : Array[Int],
  col_idx : Array[Int],
  values_f64 : Array[Double],
  b_f64 : Array[Double],
  tol? : Double = 1.0e-12,
  max_outer? : Int = 8,
  inner_iter? : Int = 200,
  precond? : Bool = false,
) -> GpuSolveResult raise @numeric.NumericError {
  if nrows <= 0 || b_f64.length() != nrows {
    raise @numeric.InvalidDimension(
      "gpu::mixed_precision_cg_f64: dimension mismatch",
    )
  }
  let gpu_mat = GpuCsrMatrix::new(
    ctx,
    nrows,
    nrows,
    row_ptr,
    col_idx,
    values_f64,
  )
  defer gpu_mat.destroy()
  let x = Array::make(nrows, 0.0)
  let r = Array::make(nrows, 0.0)
  let mut b_norm2 = 0.0
  for i = 0; i < nrows; i = i + 1 {
    b_norm2 += b_f64[i] * b_f64[i]
  }
  let b_norm = b_norm2.sqrt()
  let abs_tol = tol * (if b_norm > 1.0e-15 { b_norm } else { 1.0 })
  let mut total_iters = 0
  let mut res_norm = b_norm
  let mut converged = false

  for _outer = 0; _outer < max_outer; _outer = _outer + 1 {
    let mut r2 = 0.0
    for i = 0; i < nrows; i = i + 1 {
      let mut ax = 0.0
      let start = row_ptr[i]
      let end = row_ptr[i + 1]
      for k = start; k < end; k = k + 1 {
        ax += values_f64[k] * x[col_idx[k]]
      }
      let ri = b_f64[i] - ax
      r[i] = ri
      r2 += ri * ri
    }
    res_norm = r2.sqrt()
    if res_norm <= abs_tol {
      converged = true
      break
    }
    let inv_rn = 1.0 / res_norm
    let r_scaled = Array::makei(nrows, fn(i) { r[i] * inv_rn })
    let inner = cg_f32(
      ctx,
      gpu_mat,
      r_scaled,
      tol=1.0e-4,
      max_iter=inner_iter,
      precond~,
    )
    total_iters += inner.iterations
    for i = 0; i < nrows; i = i + 1 {
      x[i] += res_norm * inner.x[i]
    }
  }
  if !converged {
    let mut r2 = 0.0
    for i = 0; i < nrows; i = i + 1 {
      let mut ax = 0.0
      for k = row_ptr[i]; k < row_ptr[i + 1]; k = k + 1 {
        ax += values_f64[k] * x[col_idx[k]]
      }
      let ri = b_f64[i] - ax
      r2 += ri * ri
    }
    res_norm = r2.sqrt()
    converged = res_norm <= abs_tol
  }
  { x, iterations: total_iters, residual_norm: res_norm, converged }
}

///|
/// Mixed-Precision Iterative Refinement BiCGSTAB (`f64` residual + GPU `f32` correction solves)
/// for general non-symmetric CSR sparse systems, achieving full double-precision (`1e-12`) accuracy.
pub fn mixed_precision_bicgstab_f64(
  ctx : GpuContext,
  nrows : Int,
  row_ptr : Array[Int],
  col_idx : Array[Int],
  values_f64 : Array[Double],
  b_f64 : Array[Double],
  tol? : Double = 1.0e-12,
  max_outer? : Int = 8,
  inner_iter? : Int = 250,
  precond? : Bool = true,
) -> GpuSolveResult raise @numeric.NumericError {
  if nrows <= 0 || b_f64.length() != nrows {
    raise @numeric.InvalidDimension(
      "gpu::mixed_precision_bicgstab_f64: dimension mismatch",
    )
  }
  let gpu_mat = GpuCsrMatrix::new(
    ctx,
    nrows,
    nrows,
    row_ptr,
    col_idx,
    values_f64,
  )
  defer gpu_mat.destroy()
  let x = Array::make(nrows, 0.0)
  let r = Array::make(nrows, 0.0)
  let mut b_norm2 = 0.0
  for i = 0; i < nrows; i = i + 1 {
    b_norm2 += b_f64[i] * b_f64[i]
  }
  let b_norm = b_norm2.sqrt()
  let abs_tol = tol * (if b_norm > 1.0e-15 { b_norm } else { 1.0 })
  let mut total_iters = 0
  let mut res_norm = b_norm
  let mut converged = false

  for _outer = 0; _outer < max_outer; _outer = _outer + 1 {
    let mut r2 = 0.0
    for i = 0; i < nrows; i = i + 1 {
      let mut ax = 0.0
      let start = row_ptr[i]
      let end = row_ptr[i + 1]
      for k = start; k < end; k = k + 1 {
        ax += values_f64[k] * x[col_idx[k]]
      }
      let ri = b_f64[i] - ax
      r[i] = ri
      r2 += ri * ri
    }
    res_norm = r2.sqrt()
    if res_norm <= abs_tol {
      converged = true
      break
    }
    let inv_rn = 1.0 / res_norm
    let r_scaled = Array::makei(nrows, fn(i) { r[i] * inv_rn })
    let inner = bicgstab_f32(
      ctx,
      gpu_mat,
      r_scaled,
      tol=1.0e-4,
      max_iter=inner_iter,
      precond~,
    )
    total_iters += inner.iterations
    for i = 0; i < nrows; i = i + 1 {
      x[i] += res_norm * inner.x[i]
    }
  }
  if !converged {
    let mut r2 = 0.0
    for i = 0; i < nrows; i = i + 1 {
      let mut ax = 0.0
      for k = row_ptr[i]; k < row_ptr[i + 1]; k = k + 1 {
        ax += values_f64[k] * x[col_idx[k]]
      }
      let ri = b_f64[i] - ax
      r2 += ri * ri
    }
    res_norm = r2.sqrt()
    converged = res_norm <= abs_tol
  }
  { x, iterations: total_iters, residual_norm: res_norm, converged }
}
