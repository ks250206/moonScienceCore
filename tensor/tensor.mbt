///|
/// General N-dimensional `Tensor` (NDArray) with row-major contiguous storage,
/// NumPy-style broadcasting, zero-division axis reductions, tiled transpose,
/// fast GEMM-backed batched N-D `matmul`, outer product, and zero-copy `tensordot`.

///|
/// General-rank floating-point tensor (`NDArray`) backed by contiguous `FixedArray[Double]`.
#derive(Eq, Debug)
pub struct Tensor {
  shape : Array[Int]
  strides : Array[Int]
  data : FixedArray[Double]
}

///|
fn compute_strides(shape : Array[Int]) -> (Array[Int], Int) raise @numeric.NumericError {
  let ndim = shape.length()
  let strides = Array::make(ndim, 1)
  let mut total = 1
  for i = ndim - 1; i >= 0; i = i - 1 {
    if shape[i] < 0 {
      raise @numeric.InvalidDimension("Tensor: negative axis length \{shape[i]}")
    }
    strides[i] = total
    total *= shape[i]
  }
  (strides, total)
}

///|
fn shapes_equal(a : Array[Int], b : Array[Int]) -> Bool {
  let n = a.length()
  if n != b.length() {
    return false
  }
  for i = 0; i < n; i = i + 1 {
    if a.unsafe_get(i) != b.unsafe_get(i) {
      return false
    }
  }
  true
}

///|
fn is_identity_perm(perm : Array[Int]) -> Bool {
  let n = perm.length()
  for i = 0; i < n; i = i + 1 {
    if perm.unsafe_get(i) != i {
      return false
    }
  }
  true
}

///|
/// Internal zero-copy reshape for freshly owned intermediate tensors.
fn Tensor::reshape_owned(
  self : Tensor,
  new_shape : Array[Int],
) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(new_shape)
  if total != self.data.length() {
    raise @numeric.InvalidDimension(
      "Tensor::reshape: cannot reshape \{self.data.length()} elements into \{total}",
    )
  }
  { shape: new_shape.copy(), strides, data: self.data }
}

///|
pub fn Tensor::new(
  shape : Array[Int],
  values : Array[Double],
) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(shape)
  if values.length() != total {
    raise @numeric.InvalidDimension(
      "Tensor::new: expected \{total} elements for shape, got \{values.length()}",
    )
  }
  let data = FixedArray::make(total, 0.0)
  for i = 0; i < total; i = i + 1 {
    data.unsafe_set(i, values.unsafe_get(i))
  }
  { shape: shape.copy(), strides, data }
}

///|
pub fn Tensor::zeros(shape : Array[Int]) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(shape)
  { shape: shape.copy(), strides, data: FixedArray::make(total, 0.0) }
}

///|
pub fn Tensor::ones(shape : Array[Int]) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(shape)
  { shape: shape.copy(), strides, data: FixedArray::make(total, 1.0) }
}

///|
pub fn Tensor::full(
  shape : Array[Int],
  val : Double,
) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(shape)
  { shape: shape.copy(), strides, data: FixedArray::make(total, val) }
}

///|
pub fn Tensor::from_matrix(m : @matrix.Matrix) -> Tensor {
  let r = m.rows()
  let c = m.cols()
  { shape: [r, c], strides: [c, 1], data: m.raw_data().copy() }
}

///|
pub fn Tensor::to_matrix(self : Tensor) -> @matrix.Matrix raise @numeric.NumericError {
  if self.shape.length() != 2 {
    raise @numeric.InvalidDimension("Tensor::to_matrix: requires rank-2 tensor")
  }
  @matrix.Matrix::from_fixed(self.shape[0], self.shape[1], self.data)
}

///|
pub fn Tensor::ndim(self : Tensor) -> Int {
  self.shape.length()
}

///|
pub fn Tensor::size(self : Tensor) -> Int {
  self.data.length()
}

///|
fn flat_index(
  shape : Array[Int],
  strides : Array[Int],
  indices : Array[Int],
) -> Int raise @numeric.NumericError {
  if indices.length() != shape.length() {
    raise @numeric.InvalidDimension(
      "Tensor: expected \{shape.length()} indices, got \{indices.length()}",
    )
  }
  let mut idx = 0
  for i = 0; i < shape.length(); i = i + 1 {
    let k = indices[i]
    if k < 0 || k >= shape[i] {
      raise @numeric.BoundsError("Tensor: index \{k} out of bounds for axis \{i} (len \{shape[i]})")
    }
    idx += k * strides[i]
  }
  idx
}

///|
pub fn Tensor::get(
  self : Tensor,
  indices : Array[Int],
) -> Double raise @numeric.NumericError {
  self.data[flat_index(self.shape, self.strides, indices)]
}

///|
pub fn Tensor::set_in_place(
  self : Tensor,
  indices : Array[Int],
  val : Double,
) -> Unit raise @numeric.NumericError {
  self.data[flat_index(self.shape, self.strides, indices)] = val
}

///|
pub fn Tensor::reshape(
  self : Tensor,
  new_shape : Array[Int],
) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(new_shape)
  if total != self.data.length() {
    raise @numeric.InvalidDimension(
      "Tensor::reshape: cannot reshape \{self.data.length()} elements into \{total}",
    )
  }
  { shape: new_shape.copy(), strides, data: self.data.copy() }
}

///|
/// Tiled 32x32 2D transpose on slice `src[off..]` (`r x c`) -> `dst[off..]` (`c x r`).
fn transpose_2d_tiled(
  src : FixedArray[Double],
  dst : FixedArray[Double],
  off : Int,
  r : Int,
  c : Int,
) -> Unit {
  let tile = 32
  let mut i0 = 0
  while i0 < r {
    let i_end = if i0 + tile < r { i0 + tile } else { r }
    let mut j0 = 0
    while j0 < c {
      let j_end = if j0 + tile < c { j0 + tile } else { c }
      for i = i0; i < i_end; i = i + 1 {
        let row_off = off + i * c
        for j = j0; j < j_end; j = j + 1 {
          dst.unsafe_set(off + j * r + i, src.unsafe_get(row_off + j))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
}

///|
/// Permutes tensor axes according to `axes` (defaults to reversing all axes).
/// Fast-paths identity, 2D, and batched trailing-2D transposes with 32x32 tiling,
/// and uses a zero-division odometer loop for arbitrary N-D permutations.
pub fn Tensor::transpose(
  self : Tensor,
  axes? : Array[Int],
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  let perm = match axes {
    Some(p) => {
      if p.length() != nd {
        raise @numeric.InvalidDimension("Tensor::transpose: axes length != ndim")
      }
      let seen = Array::make(nd, false)
      for a in p {
        if a < 0 || a >= nd || seen[a] {
          raise @numeric.InvalidInput("Tensor::transpose: invalid axis permutation")
        }
        seen[a] = true
      }
      p
    }
    None => Array::makei(nd, fn(i) { nd - 1 - i })
  }
  if nd <= 1 || is_identity_perm(perm) {
    return {
      shape: self.shape.copy(),
      strides: self.strides.copy(),
      data: self.data.copy(),
    }
  }
  let new_shape = Array::makei(nd, fn(i) { self.shape[perm[i]] })
  let (new_strides, total) = compute_strides(new_shape)
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: new_shape, strides: new_strides, data: out }
  }
  // Fast path: 2D transpose
  if nd == 2 {
    transpose_2d_tiled(self.data, out, 0, self.shape[0], self.shape[1])
    return { shape: new_shape, strides: new_strides, data: out }
  }
  // Fast path: batched trailing-2D transpose (e.g. [..., M, N] -> [..., N, M])
  let mut trailing_2d = perm[nd - 2] == nd - 1 && perm[nd - 1] == nd - 2
  if trailing_2d {
    for d = 0; d < nd - 2; d = d + 1 {
      if perm[d] != d {
        trailing_2d = false
        break
      }
    }
  }
  if trailing_2d {
    let r = self.shape[nd - 2]
    let c = self.shape[nd - 1]
    let slice_sz = r * c
    let n_batches = total / slice_sz
    for b = 0; b < n_batches; b = b + 1 {
      transpose_2d_tiled(self.data, out, b * slice_sz, r, c)
    }
    return { shape: new_shape, strides: new_strides, data: out }
  }
  // General N-D transpose via zero-division odometer with hoisted FixedArray strides
  let src_strides = FixedArray::makei(nd, fn(d) { self.strides[perm[d]] })
  let dims = FixedArray::makei(nd, fn(d) { new_shape[d] })
  let coords = FixedArray::make(nd, 0)
  let inner_dim = dims.unsafe_get(nd - 1)
  let inner_stride = src_strides.unsafe_get(nd - 1)
  let src_data = self.data
  let mut dst = 0
  let mut src_base = 0
  let outer_total = total / inner_dim
  for _o = 0; _o < outer_total; _o = _o + 1 {
    let mut s = src_base
    for j = 0; j < inner_dim; j = j + 1 {
      out.unsafe_set(dst + j, src_data.unsafe_get(s))
      s += inner_stride
    }
    dst += inner_dim
    // Advance outer coordinates [0..nd-2]
    for d = nd - 2; d >= 0; d = d - 1 {
      let c = coords.unsafe_get(d) + 1
      if c < dims.unsafe_get(d) {
        coords.unsafe_set(d, c)
        src_base += src_strides.unsafe_get(d)
        break
      } else {
        coords.unsafe_set(d, 0)
        src_base -= (dims.unsafe_get(d) - 1) * src_strides.unsafe_get(d)
      }
    }
  }
  { shape: new_shape, strides: new_strides, data: out }
}

///|
/// Computes the NumPy-compatible right-aligned broadcast shape of two shapes.
pub fn broadcast_shape(
  a : Array[Int],
  b : Array[Int],
) -> Array[Int] raise @numeric.NumericError {
  let na = a.length()
  let nb = b.length()
  let nd = @cmp.maximum(na, nb)
  let out = Array::make(nd, 1)
  for i = 0; i < nd; i = i + 1 {
    let da = if i < nd - na { 1 } else { a[i - (nd - na)] }
    let db = if i < nd - nb { 1 } else { b[i - (nd - nb)] }
    if da == db {
      out[i] = da
    } else if da == 1 {
      out[i] = db
    } else if db == 1 {
      out[i] = da
    } else {
      raise @numeric.InvalidDimension(
        "broadcast_shape: incompatible dimensions \{da} and \{db} at axis \{i}",
      )
    }
  }
  out
}

///|
/// Element-wise binary operation with full NumPy-style broadcasting (zero-division odometer).
pub fn Tensor::broadcast_zip(
  self : Tensor,
  other : Tensor,
  op : (Double, Double) -> Double,
) -> Tensor raise @numeric.NumericError {
  if shapes_equal(self.shape, other.shape) {
    let total = self.data.length()
    let out = FixedArray::make(total, 0.0)
    let a = self.data
    let b = other.data
    for i = 0; i < total; i = i + 1 {
      out.unsafe_set(i, op(a.unsafe_get(i), b.unsafe_get(i)))
    }
    return {
      shape: self.shape.copy(),
      strides: self.strides.copy(),
      data: out,
    }
  }
  let out_shape = broadcast_shape(self.shape, other.shape)
  let (out_strides, total) = compute_strides(out_shape)
  let nd = out_shape.length()
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  if nd == 0 {
    out.unsafe_set(0, op(self.data.unsafe_get(0), other.data.unsafe_get(0)))
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let na = self.shape.length()
  let nb = other.shape.length()
  let sa = FixedArray::makei(nd, fn(i) {
    if i < nd - na {
      0
    } else {
      let k = i - (nd - na)
      if self.shape[k] == 1 { 0 } else { self.strides[k] }
    }
  })
  let sb = FixedArray::makei(nd, fn(i) {
    if i < nd - nb {
      0
    } else {
      let k = i - (nd - nb)
      if other.shape[k] == 1 { 0 } else { other.strides[k] }
    }
  })
  let dims = FixedArray::makei(nd, fn(d) { out_shape[d] })
  let coords = FixedArray::make(nd, 0)
  let inner_dim = dims.unsafe_get(nd - 1)
  let sa_in = sa.unsafe_get(nd - 1)
  let sb_in = sb.unsafe_get(nd - 1)
  let a_data = self.data
  let b_data = other.data
  let mut dst = 0
  let mut ia_base = 0
  let mut ib_base = 0
  let outer_total = total / inner_dim
  for _o = 0; _o < outer_total; _o = _o + 1 {
    let mut ia = ia_base
    let mut ib = ib_base
    for j = 0; j < inner_dim; j = j + 1 {
      out.unsafe_set(dst + j, op(a_data.unsafe_get(ia), b_data.unsafe_get(ib)))
      ia += sa_in
      ib += sb_in
    }
    dst += inner_dim
    for d = nd - 2; d >= 0; d = d - 1 {
      let c = coords.unsafe_get(d) + 1
      if c < dims.unsafe_get(d) {
        coords.unsafe_set(d, c)
        ia_base += sa.unsafe_get(d)
        ib_base += sb.unsafe_get(d)
        break
      } else {
        coords.unsafe_set(d, 0)
        let span = dims.unsafe_get(d) - 1
        ia_base -= span * sa.unsafe_get(d)
        ib_base -= span * sb.unsafe_get(d)
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
pub fn Tensor::add(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  if shapes_equal(self.shape, other.shape) {
    let n = self.data.length()
    let out = FixedArray::make(n, 0.0)
    let a = self.data
    let b = other.data
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, a.unsafe_get(i) + b.unsafe_get(i))
    }
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  self.broadcast_zip(other, fn(a, b) { a + b })
}

///|
pub fn Tensor::sub(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  if shapes_equal(self.shape, other.shape) {
    let n = self.data.length()
    let out = FixedArray::make(n, 0.0)
    let a = self.data
    let b = other.data
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, a.unsafe_get(i) - b.unsafe_get(i))
    }
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  self.broadcast_zip(other, fn(a, b) { a - b })
}

///|
pub fn Tensor::mul(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  if shapes_equal(self.shape, other.shape) {
    let n = self.data.length()
    let out = FixedArray::make(n, 0.0)
    let a = self.data
    let b = other.data
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, a.unsafe_get(i) * b.unsafe_get(i))
    }
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  self.broadcast_zip(other, fn(a, b) { a * b })
}

///|
pub fn Tensor::div(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  if shapes_equal(self.shape, other.shape) {
    let n = self.data.length()
    let out = FixedArray::make(n, 0.0)
    let a = self.data
    let b = other.data
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, a.unsafe_get(i) / b.unsafe_get(i))
    }
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  self.broadcast_zip(other, fn(a, b) { a / b })
}

///|
pub fn Tensor::map(self : Tensor, f : (Double) -> Double) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let a = self.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, f(a.unsafe_get(i)))
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
pub fn Tensor::sum(self : Tensor) -> Double {
  let a = self.data
  let n = a.length()
  let mut s = 0.0
  let mut c = 0.0
  for i = 0; i < n; i = i + 1 {
    let x = a.unsafe_get(i)
    let t = s + x
    if s.abs() >= x.abs() { c += s - t + x } else { c += x - t + s }
    s = t
  }
  s + c
}

///|
pub fn Tensor::mean(self : Tensor) -> Double raise @numeric.NumericError {
  if self.data.length() == 0 {
    raise @numeric.InvalidInput("Tensor::mean: empty tensor")
  }
  self.sum() / self.data.length().to_double()
}

///|
/// Sum reduction along a single `axis` using a 3-loop `(outer, axis_len, inner)`
/// unit-stride zero-division kernel.
pub fn Tensor::sum_axis(
  self : Tensor,
  axis : Int,
  keepdims? : Bool = false,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::sum_axis: axis \{axis} out of range")
  }
  let mut outer = 1
  for d = 0; d < axis; d = d + 1 {
    outer *= self.shape[d]
  }
  let ax_len = self.shape[axis]
  let mut inner = 1
  for d = axis + 1; d < nd; d = d + 1 {
    inner *= self.shape[d]
  }
  let out_shape : Array[Int] = []
  for i = 0; i < nd; i = i + 1 {
    if i == axis {
      if keepdims {
        out_shape.push(1)
      }
    } else {
      out_shape.push(self.shape[i])
    }
  }
  let (out_strides, total_out) = compute_strides(out_shape)
  let out = FixedArray::make(total_out, 0.0)
  let src = self.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut s = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        s += src.unsafe_get(base + a)
      }
      out.unsafe_set(o, s)
    }
  } else {
    let outer_stride = ax_len * inner
    for o = 0; o < outer; o = o + 1 {
      let dst_base = o * inner
      let src_outer = o * outer_stride
      let mut a = 0
      while a + 3 < ax_len {
        let sb0 = src_outer + a * inner
        let sb1 = sb0 + inner
        let sb2 = sb1 + inner
        let sb3 = sb2 + inner
        for j = 0; j < inner; j = j + 1 {
          let sum4 = (src.unsafe_get(sb0 + j) + src.unsafe_get(sb1 + j)) +
            (src.unsafe_get(sb2 + j) + src.unsafe_get(sb3 + j))
          out.unsafe_set(dst_base + j, out.unsafe_get(dst_base + j) + sum4)
        }
        a += 4
      }
      while a < ax_len {
        let src_base = src_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(
            dst_base + j,
            out.unsafe_get(dst_base + j) + src.unsafe_get(src_base + j),
          )
        }
        a += 1
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// Mean reduction along `axis` with fused in-place scaling (zero extra tensor allocation).
pub fn Tensor::mean_axis(
  self : Tensor,
  axis : Int,
  keepdims? : Bool = false,
) -> Tensor raise @numeric.NumericError {
  let s = self.sum_axis(axis, keepdims~)
  let inv = 1.0 / self.shape[axis].to_double()
  let d = s.data
  let n = d.length()
  for i = 0; i < n; i = i + 1 {
    d.unsafe_set(i, d.unsafe_get(i) * inv)
  }
  s
}

///|
/// Batched N-dimensional matrix multiplication (`[..., M, K] @ [..., K, N] -> [..., M, N]`)
/// with broadcasting across leading batch dimensions (and 1D dot product when both inputs are 1D).
/// Routes through `@matrix` fast GEMM (`@accel.dgemm_fast` + Pure MoonBit BLIS 3x4 packed kernel).
pub fn matmul(a : Tensor, b : Tensor) -> Tensor raise @numeric.NumericError {
  let na = a.ndim()
  let nb = b.ndim()
  if na == 1 && nb == 1 {
    if a.shape[0] != b.shape[0] {
      raise @numeric.InvalidDimension("tensor::matmul: 1D inner length mismatch")
    }
    let len = a.shape[0]
    let ad = a.data
    let bd = b.data
    let mut s = 0.0
    for i = 0; i < len; i = i + 1 {
      s += ad.unsafe_get(i) * bd.unsafe_get(i)
    }
    return Tensor::new([], [s])
  }
  if na < 2 || nb < 2 {
    raise @numeric.InvalidDimension("tensor::matmul: requires both rank >= 2 (or both rank 1)")
  }
  let m = a.shape[na - 2]
  let k = a.shape[na - 1]
  let kb = b.shape[nb - 2]
  let n = b.shape[nb - 1]
  if k != kb {
    raise @numeric.InvalidDimension("tensor::matmul: inner dim mismatch (\{k} vs \{kb})")
  }
  let batch_a = Array::makei(na - 2, fn(i) { a.shape[i] })
  let batch_b = Array::makei(nb - 2, fn(i) { b.shape[i] })
  let batch_out = broadcast_shape(batch_a, batch_b)
  let n_batch_axes = batch_out.length()
  let out_shape = batch_out.copy()
  out_shape.push(m)
  out_shape.push(n)
  let (out_strides, total_out) = compute_strides(out_shape)
  let (_, n_batches) = compute_strides(batch_out)
  let out = FixedArray::make(total_out, 0.0)
  if total_out == 0 || k == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let a_raw = a.data
  let b_raw = b.data
  // Fast zero-copy path for single matrix multiply (2D or batch size 1)
  if n_batches == 1 {
    @matrix.dgemm_raw(m, n, k, 1.0, a_raw, b_raw, 0.0, out)
    return { shape: out_shape, strides: out_strides, data: out }
  }
  // Fast flattened single-GEMM path when B is 2D/broadcast across all batch axes
  // and A has contiguous batch axes matching batch_out: [n_batches * M, K] @ [K, N]
  if b_raw.length() == k * n && a_raw.length() == n_batches * m * k {
    @matrix.dgemm_raw(n_batches * m, n, k, 1.0, a_raw, b_raw, 0.0, out)
    return { shape: out_shape, strides: out_strides, data: out }
  }
  // Broadcast batch strides into A and B with zero-division odometer
  let sa_b = FixedArray::makei(n_batch_axes, fn(i) {
    if i < n_batch_axes - batch_a.length() {
      0
    } else {
      let idx = i - (n_batch_axes - batch_a.length())
      if a.shape[idx] == 1 { 0 } else { a.strides[idx] }
    }
  })
  let sb_b = FixedArray::makei(n_batch_axes, fn(i) {
    if i < n_batch_axes - batch_b.length() {
      0
    } else {
      let idx = i - (n_batch_axes - batch_b.length())
      if b.shape[idx] == 1 { 0 } else { b.strides[idx] }
    }
  })
  let b_dims = FixedArray::makei(n_batch_axes, fn(d) { batch_out[d] })
  let b_coords = FixedArray::make(n_batch_axes, 0)
  let use_native_batch = @accel.is_enabled() &&
    m.to_int64() * n.to_int64() * k.to_int64() >= 2048L
  let mk = m * k
  let kn = k * n
  let mn = m * n
  let a_buf = if use_native_batch { FixedArray::make(mk, 0.0) } else { FixedArray::make(0, 0.0) }
  let b_buf = if use_native_batch { FixedArray::make(kn, 0.0) } else { FixedArray::make(0, 0.0) }
  let c_buf = if use_native_batch { FixedArray::make(mn, 0.0) } else { FixedArray::make(0, 0.0) }
  let mut off_a = 0
  let mut off_b = 0
  let mut native_ok = use_native_batch
  for bi = 0; bi < n_batches; bi = bi + 1 {
    let off_c = bi * mn
    if native_ok {
      for idx = 0; idx < mk; idx = idx + 1 {
        a_buf.unsafe_set(idx, a_raw.unsafe_get(off_a + idx))
      }
      for idx = 0; idx < kn; idx = idx + 1 {
        b_buf.unsafe_set(idx, b_raw.unsafe_get(off_b + idx))
      }
      let rc = @accel.dgemm_fast(m, n, k, 1.0, a_buf, b_buf, 0.0, c_buf)
      if rc == 0 {
        for idx = 0; idx < mn; idx = idx + 1 {
          out.unsafe_set(off_c + idx, c_buf.unsafe_get(idx))
        }
      } else {
        native_ok = false
        @matrix.dgemm_pure_offset(m, n, k, 1.0, a_raw, off_a, b_raw, off_b, 0.0, out, off_c)
      }
    } else {
      @matrix.dgemm_pure_offset(m, n, k, 1.0, a_raw, off_a, b_raw, off_b, 0.0, out, off_c)
    }
    // Advance batch odometer
    for d = n_batch_axes - 1; d >= 0; d = d - 1 {
      let c = b_coords.unsafe_get(d) + 1
      if c < b_dims.unsafe_get(d) {
        b_coords.unsafe_set(d, c)
        off_a += sa_b.unsafe_get(d)
        off_b += sb_b.unsafe_get(d)
        break
      } else {
        b_coords.unsafe_set(d, 0)
        let span = b_dims.unsafe_get(d) - 1
        off_a -= span * sa_b.unsafe_get(d)
        off_b -= span * sb_b.unsafe_get(d)
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// General tensor contraction `tensordot(a, b, axes_a, axes_b)` summing over paired contracted axes.
/// Avoids unnecessary transposes and uses zero-copy `reshape_owned` around fast GEMM.
pub fn tensordot(
  a : Tensor,
  b : Tensor,
  axes_a : Array[Int],
  axes_b : Array[Int],
) -> Tensor raise @numeric.NumericError {
  if axes_a.length() != axes_b.length() {
    raise @numeric.InvalidDimension("tensordot: axes_a and axes_b length mismatch")
  }
  let na = a.ndim()
  let nb = b.ndim()
  let free_a : Array[Int] = []
  for i = 0; i < na; i = i + 1 {
    if !axes_a.contains(i) {
      free_a.push(i)
    }
  }
  let free_b : Array[Int] = []
  for i = 0; i < nb; i = i + 1 {
    if !axes_b.contains(i) {
      free_b.push(i)
    }
  }
  let mut k_size = 1
  for idx = 0; idx < axes_a.length(); idx = idx + 1 {
    let da = a.shape[axes_a[idx]]
    let db = b.shape[axes_b[idx]]
    if da != db {
      raise @numeric.InvalidDimension("tensordot: contracted axis mismatch (\{da} vs \{db})")
    }
    k_size *= da
  }
  let perm_a = free_a.copy()
  for ax in axes_a { perm_a.push(ax) }
  let perm_b = axes_b.copy()
  for ax in free_b { perm_b.push(ax) }
  let mut m_size = 1
  let out_shape : Array[Int] = []
  for ax in free_a {
    m_size *= a.shape[ax]
    out_shape.push(a.shape[ax])
  }
  let mut n_size = 1
  for ax in free_b {
    n_size *= b.shape[ax]
    out_shape.push(b.shape[ax])
  }
  let a_2d = if is_identity_perm(perm_a) {
    a.reshape_owned([m_size, k_size])
  } else {
    a.transpose(axes=perm_a).reshape_owned([m_size, k_size])
  }
  let b_2d = if is_identity_perm(perm_b) {
    b.reshape_owned([k_size, n_size])
  } else {
    b.transpose(axes=perm_b).reshape_owned([k_size, n_size])
  }
  let prod = matmul(a_2d, b_2d)
  prod.reshape_owned(out_shape)
}

///|
/// Tensor outer product of two arbitrary-rank tensors.
pub fn outer(a : Tensor, b : Tensor) -> Tensor raise @numeric.NumericError {
  tensordot(a, b, [], [])
}

///|
pub fn Tensor::approx_eq(
  self : Tensor,
  other : Tensor,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  if !shapes_equal(self.shape, other.shape) {
    return false
  }
  let n = self.data.length()
  let a = self.data
  let b = other.data
  for i = 0; i < n; i = i + 1 {
    if !@numeric.approx_eq(a.unsafe_get(i), b.unsafe_get(i), rtol~, atol~) {
      return false
    }
  }
  true
}
