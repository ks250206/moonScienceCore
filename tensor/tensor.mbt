///|
/// General N-dimensional `Tensor` (NDArray) with row-major contiguous storage,
/// NumPy-style broadcasting, axis reductions, reshape/transpose/permute,
/// batched N-D `matmul`, outer product, and general `tensordot` contractions.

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
  {
    shape: shape.copy(),
    strides,
    data: FixedArray::makei(total, fn(i) { values[i] }),
  }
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
  let data = FixedArray::make(r * c, 0.0)
  for i = 0; i < r; i = i + 1 {
    for j = 0; j < c; j = j + 1 {
      data[i * c + j] = m.unsafe_get(i, j)
    }
  }
  { shape: [r, c], strides: [c, 1], data }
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
/// Permutes tensor axes according to `axes` (defaults to reversing all axes).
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
  let new_shape = Array::makei(nd, fn(i) { self.shape[perm[i]] })
  let (new_strides, total) = compute_strides(new_shape)
  let out = FixedArray::make(total, 0.0)
  let coords = Array::make(nd, 0)
  for flat = 0; flat < total; flat = flat + 1 {
    // Decode flat index in new_shape
    let mut rem = flat
    for d = 0; d < nd; d = d + 1 {
      let c = rem / new_strides[d]
      rem -= c * new_strides[d]
      coords[perm[d]] = c
    }
    let mut src = 0
    for d = 0; d < nd; d = d + 1 {
      src += coords[d] * self.strides[d]
    }
    out[flat] = self.data[src]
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
/// Element-wise binary operation with full NumPy-style broadcasting.
pub fn Tensor::broadcast_zip(
  self : Tensor,
  other : Tensor,
  op : (Double, Double) -> Double,
) -> Tensor raise @numeric.NumericError {
  let out_shape = broadcast_shape(self.shape, other.shape)
  let (out_strides, total) = compute_strides(out_shape)
  let nd = out_shape.length()
  let na = self.shape.length()
  let nb = other.shape.length()
  // Effective broadcast strides (0 when axis is broadcast from size 1 or prepended)
  let sa = Array::makei(nd, fn(i) {
    if i < nd - na {
      0
    } else {
      let k = i - (nd - na)
      if self.shape[k] == 1 { 0 } else { self.strides[k] }
    }
  })
  let sb = Array::makei(nd, fn(i) {
    if i < nd - nb {
      0
    } else {
      let k = i - (nd - nb)
      if other.shape[k] == 1 { 0 } else { other.strides[k] }
    }
  })
  let out = FixedArray::make(total, 0.0)
  for flat = 0; flat < total; flat = flat + 1 {
    let mut rem = flat
    let mut ia = 0
    let mut ib = 0
    for d = 0; d < nd; d = d + 1 {
      let c = rem / out_strides[d]
      rem -= c * out_strides[d]
      ia += c * sa[d]
      ib += c * sb[d]
    }
    out[flat] = op(self.data[ia], other.data[ib])
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
pub fn Tensor::add(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  self.broadcast_zip(other, fn(a, b) { a + b })
}

///|
pub fn Tensor::sub(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  self.broadcast_zip(other, fn(a, b) { a - b })
}

///|
pub fn Tensor::mul(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  self.broadcast_zip(other, fn(a, b) { a * b })
}

///|
pub fn Tensor::div(self : Tensor, other : Tensor) -> Tensor raise @numeric.NumericError {
  self.broadcast_zip(other, fn(a, b) { a / b })
}

///|
pub fn Tensor::map(self : Tensor, f : (Double) -> Double) -> Tensor {
  {
    shape: self.shape.copy(),
    strides: self.strides.copy(),
    data: FixedArray::makei(self.data.length(), fn(i) { f(self.data[i]) }),
  }
}

///|
pub fn Tensor::sum(self : Tensor) -> Double {
  let mut s = 0.0
  let mut c = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    let x = self.data[i]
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
/// Sum reduction along a single `axis` (optionally retaining reduced dimension as size 1).
pub fn Tensor::sum_axis(
  self : Tensor,
  axis : Int,
  keepdims? : Bool = false,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::sum_axis: axis \{axis} out of range")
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
  let total_in = self.data.length()
  for flat = 0; flat < total_in; flat = flat + 1 {
    let mut rem = flat
    let mut dst = 0
    let mut od = 0
    for d = 0; d < nd; d = d + 1 {
      let c = rem / self.strides[d]
      rem -= c * self.strides[d]
      if d == axis {
        if keepdims {
          od += 1
        }
      } else {
        dst += c * out_strides[od]
        od += 1
      }
    }
    out[dst] += self.data[flat]
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// Mean reduction along `axis`.
pub fn Tensor::mean_axis(
  self : Tensor,
  axis : Int,
  keepdims? : Bool = false,
) -> Tensor raise @numeric.NumericError {
  let s = self.sum_axis(axis, keepdims~)
  let inv = 1.0 / self.shape[axis].to_double()
  s.map(fn(v) { v * inv })
}

///|
/// Batched N-dimensional matrix multiplication (`[..., M, K] @ [..., K, N] -> [..., M, N]`)
/// with broadcasting across leading batch dimensions (and 1D dot product when both inputs are 1D).
pub fn matmul(a : Tensor, b : Tensor) -> Tensor raise @numeric.NumericError {
  let na = a.ndim()
  let nb = b.ndim()
  if na == 1 && nb == 1 {
    if a.shape[0] != b.shape[0] {
      raise @numeric.InvalidDimension("tensor::matmul: 1D inner length mismatch")
    }
    let mut s = 0.0
    for i = 0; i < a.shape[0]; i = i + 1 {
      s += a.data[i] * b.data[i]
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
  let (batch_strides, n_batches) = compute_strides(batch_out)
  // Broadcast batch strides into A and B
  let sa_b = Array::makei(n_batch_axes, fn(i) {
    if i < n_batch_axes - batch_a.length() {
      0
    } else {
      let idx = i - (n_batch_axes - batch_a.length())
      if a.shape[idx] == 1 { 0 } else { a.strides[idx] }
    }
  })
  let sb_b = Array::makei(n_batch_axes, fn(i) {
    if i < n_batch_axes - batch_b.length() {
      0
    } else {
      let idx = i - (n_batch_axes - batch_b.length())
      if b.shape[idx] == 1 { 0 } else { b.strides[idx] }
    }
  })
  let out = FixedArray::make(total_out, 0.0)
  let a_raw = a.data
  let b_raw = b.data
  let block = 32
  for bi = 0; bi < n_batches; bi = bi + 1 {
    let mut rem = bi
    let mut off_a = 0
    let mut off_b = 0
    for d = 0; d < n_batch_axes; d = d + 1 {
      let c = rem / batch_strides[d]
      rem -= c * batch_strides[d]
      off_a += c * sa_b[d]
      off_b += c * sb_b[d]
    }
    let off_c = bi * m * n
    // 32x32 cache-tiled 4x4 register-blocked matrix multiply per batch slice
    let mut i0 = 0
    while i0 < m {
      let i_end = if i0 + block < m { i0 + block } else { m }
      let mut p0 = 0
      while p0 < k {
        let p_end = if p0 + block < k { p0 + block } else { k }
        let mut j0 = 0
        while j0 < n {
          let j_end = if j0 + block < n { j0 + block } else { n }
          let mut i = i0
          while i + 3 < i_end {
            let a0 = off_a + i * k
            let a1 = a0 + k
            let a2 = a1 + k
            let a3 = a2 + k
            let c0 = off_c + i * n
            let c1 = c0 + n
            let c2 = c1 + n
            let c3 = c2 + n
            let mut j = j0
            while j + 3 < j_end {
              let mut s00 = out.unsafe_get(c0 + j)
              let mut s01 = out.unsafe_get(c0 + j + 1)
              let mut s02 = out.unsafe_get(c0 + j + 2)
              let mut s03 = out.unsafe_get(c0 + j + 3)
              let mut s10 = out.unsafe_get(c1 + j)
              let mut s11 = out.unsafe_get(c1 + j + 1)
              let mut s12 = out.unsafe_get(c1 + j + 2)
              let mut s13 = out.unsafe_get(c1 + j + 3)
              let mut s20 = out.unsafe_get(c2 + j)
              let mut s21 = out.unsafe_get(c2 + j + 1)
              let mut s22 = out.unsafe_get(c2 + j + 2)
              let mut s23 = out.unsafe_get(c2 + j + 3)
              let mut s30 = out.unsafe_get(c3 + j)
              let mut s31 = out.unsafe_get(c3 + j + 1)
              let mut s32 = out.unsafe_get(c3 + j + 2)
              let mut s33 = out.unsafe_get(c3 + j + 3)
              for p = p0; p < p_end; p = p + 1 {
                let bp = off_b + p * n + j
                let b0 = b_raw.unsafe_get(bp)
                let b1 = b_raw.unsafe_get(bp + 1)
                let b2 = b_raw.unsafe_get(bp + 2)
                let b3 = b_raw.unsafe_get(bp + 3)
                let av0 = a_raw.unsafe_get(a0 + p)
                s00 += av0 * b0; s01 += av0 * b1; s02 += av0 * b2; s03 += av0 * b3
                let av1 = a_raw.unsafe_get(a1 + p)
                s10 += av1 * b0; s11 += av1 * b1; s12 += av1 * b2; s13 += av1 * b3
                let av2 = a_raw.unsafe_get(a2 + p)
                s20 += av2 * b0; s21 += av2 * b1; s22 += av2 * b2; s23 += av2 * b3
                let av3 = a_raw.unsafe_get(a3 + p)
                s30 += av3 * b0; s31 += av3 * b1; s32 += av3 * b2; s33 += av3 * b3
              }
              out.unsafe_set(c0 + j, s00); out.unsafe_set(c0 + j + 1, s01)
              out.unsafe_set(c0 + j + 2, s02); out.unsafe_set(c0 + j + 3, s03)
              out.unsafe_set(c1 + j, s10); out.unsafe_set(c1 + j + 1, s11)
              out.unsafe_set(c1 + j + 2, s12); out.unsafe_set(c1 + j + 3, s13)
              out.unsafe_set(c2 + j, s20); out.unsafe_set(c2 + j + 1, s21)
              out.unsafe_set(c2 + j + 2, s22); out.unsafe_set(c2 + j + 3, s23)
              out.unsafe_set(c3 + j, s30); out.unsafe_set(c3 + j + 1, s31)
              out.unsafe_set(c3 + j + 2, s32); out.unsafe_set(c3 + j + 3, s33)
              j += 4
            }
            while j < j_end {
              let mut s0 = out.unsafe_get(c0 + j)
              let mut s1 = out.unsafe_get(c1 + j)
              let mut s2 = out.unsafe_get(c2 + j)
              let mut s3 = out.unsafe_get(c3 + j)
              for p = p0; p < p_end; p = p + 1 {
                let bj = b_raw.unsafe_get(off_b + p * n + j)
                s0 += a_raw.unsafe_get(a0 + p) * bj
                s1 += a_raw.unsafe_get(a1 + p) * bj
                s2 += a_raw.unsafe_get(a2 + p) * bj
                s3 += a_raw.unsafe_get(a3 + p) * bj
              }
              out.unsafe_set(c0 + j, s0); out.unsafe_set(c1 + j, s1)
              out.unsafe_set(c2 + j, s2); out.unsafe_set(c3 + j, s3)
              j += 1
            }
            i += 4
          }
          while i < i_end {
            let a_row = off_a + i * k
            let c_row = off_c + i * n
            for p = p0; p < p_end; p = p + 1 {
              let aip = a_raw.unsafe_get(a_row + p)
              if aip != 0.0 {
                let b_row = off_b + p * n
                for j = j0; j < j_end; j = j + 1 {
                  out.unsafe_set(
                    c_row + j,
                    out.unsafe_get(c_row + j) + aip * b_raw.unsafe_get(b_row + j),
                  )
                }
              }
            }
            i += 1
          }
          j0 += block
        }
        p0 += block
      }
      i0 += block
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// General tensor contraction `tensordot(a, b, axes_a, axes_b)` summing over paired contracted axes.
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
  // Permute A to [free_a..., axes_a...] and B to [axes_b..., free_b...], reshape to 2D, matmul!
  let perm_a = free_a.copy()
  for ax in axes_a { perm_a.push(ax) }
  let perm_b = axes_b.copy()
  for ax in free_b { perm_b.push(ax) }
  let a_p = a.transpose(axes=perm_a)
  let b_p = b.transpose(axes=perm_b)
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
  let prod = matmul(a_p.reshape([m_size, k_size]), b_p.reshape([k_size, n_size]))
  prod.reshape(out_shape)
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
  if self.shape != other.shape {
    return false
  }
  for i = 0; i < self.data.length(); i = i + 1 {
    if !@numeric.approx_eq(self.data[i], other.data[i], rtol~, atol~) {
      return false
    }
  }
  true
}
