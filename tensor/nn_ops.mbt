///|
/// Foundational neural-network tensor operations:
/// - Indexing & masking (`clip`, `where_select`, `gather`, `scatter_add`)
/// - Numerically stable activations & normalizations (`relu`, `leaky_relu`, `sigmoid`,
///   `softplus`, `gelu`, `silu`, `tanh`, `logsumexp`, `softmax`, `log_softmax`, `layer_norm`)
/// - Loss functions (`mse_loss`, `huber_loss`, `cross_entropy_loss`, `kl_divergence`)
/// - High-performance `im2col` + GEMM convolutions (`conv1d`, `conv2d`) and 2D pooling
///   (`max_pool2d`, `avg_pool2d`).

///|
const INV_SQRT_2 : Double = 0.70710678118654752440

///|
/// Constructs a `Tensor` from a `FixedArray[Double]` (copies the backing array for safety).
pub fn Tensor::from_fixed(
  shape : Array[Int],
  data : FixedArray[Double],
) -> Tensor raise @numeric.NumericError {
  let (strides, total) = compute_strides(shape)
  if data.length() != total {
    raise @numeric.InvalidDimension(
      "Tensor::from_fixed: expected \{total} elements for shape, got \{data.length()}",
    )
  }
  { shape: shape.copy(), strides, data: data.copy() }
}

///|
fn axis_dims(shape : Array[Int], axis : Int) -> (Int, Int, Int) {
  let nd = shape.length()
  let mut outer = 1
  for d = 0; d < axis; d = d + 1 {
    outer *= shape[d]
  }
  let ax_len = shape[axis]
  let mut inner = 1
  for d = axis + 1; d < nd; d = d + 1 {
    inner *= shape[d]
  }
  (outer, ax_len, inner)
}

///|
fn sigmoid_scalar(x : Double) -> Double {
  if x >= 0.0 {
    1.0 / (1.0 + @math.exp(-x))
  } else {
    let e = @math.exp(x)
    e / (1.0 + e)
  }
}

///|
/// Clamps all elements of the tensor to `[min_val, max_val]`.
pub fn Tensor::clip(
  self : Tensor,
  min_val : Double,
  max_val : Double,
) -> Tensor raise @numeric.NumericError {
  if min_val > max_val || min_val.is_nan() || max_val.is_nan() {
    raise @numeric.InvalidInput(
      "Tensor::clip: invalid range [\{min_val}, \{max_val}]",
    )
  }
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    let v = src.unsafe_get(i)
    let c = if v < min_val {
      min_val
    } else if v > max_val {
      max_val
    } else {
      v
    }
    out.unsafe_set(i, c)
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise conditional selection: returns `a[i]` where `mask[i]` is `true`, else `b[i]`.
/// Supports same-shape tensors as well as NumPy-broadcastable `a` and `b` whose broadcast
/// size matches `mask.length()`.
pub fn where_select(
  mask : Array[Bool],
  a : Tensor,
  b : Tensor,
) -> Tensor raise @numeric.NumericError {
  if shapes_equal(a.shape, b.shape) {
    let n = a.data.length()
    if mask.length() != n {
      raise @numeric.InvalidDimension(
        "where_select: mask length \{mask.length()} != tensor size \{n}",
      )
    }
    let out = FixedArray::make(n, 0.0)
    let ad = a.data
    let bd = b.data
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(
        i,
        if mask.unsafe_get(i) { ad.unsafe_get(i) } else { bd.unsafe_get(i) },
      )
    }
    return { shape: a.shape.copy(), strides: a.strides.copy(), data: out }
  }
  let out_shape = broadcast_shape(a.shape, b.shape)
  let (out_strides, total) = compute_strides(out_shape)
  if mask.length() != total {
    raise @numeric.InvalidDimension(
      "where_select: mask length \{mask.length()} != broadcast size \{total}",
    )
  }
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let nd = out_shape.length()
  if nd == 0 {
    out.unsafe_set(
      0,
      if mask.unsafe_get(0) { a.data.unsafe_get(0) } else { b.data.unsafe_get(0) },
    )
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let na = a.shape.length()
  let nb = b.shape.length()
  let sa = FixedArray::makei(nd, fn(i) {
    if i < nd - na {
      0
    } else {
      let k = i - (nd - na)
      if a.shape[k] == 1 { 0 } else { a.strides[k] }
    }
  })
  let sb = FixedArray::makei(nd, fn(i) {
    if i < nd - nb {
      0
    } else {
      let k = i - (nd - nb)
      if b.shape[k] == 1 { 0 } else { b.strides[k] }
    }
  })
  let dims = FixedArray::makei(nd, fn(d) { out_shape[d] })
  let coords = FixedArray::make(nd, 0)
  let inner_dim = dims.unsafe_get(nd - 1)
  let sa_in = sa.unsafe_get(nd - 1)
  let sb_in = sb.unsafe_get(nd - 1)
  let a_data = a.data
  let b_data = b.data
  let mut dst = 0
  let mut ia_base = 0
  let mut ib_base = 0
  let outer_total = total / inner_dim
  for _o = 0; _o < outer_total; _o = _o + 1 {
    let mut ia = ia_base
    let mut ib = ib_base
    for j = 0; j < inner_dim; j = j + 1 {
      let idx = dst + j
      out.unsafe_set(
        idx,
        if mask.unsafe_get(idx) {
          a_data.unsafe_get(ia)
        } else {
          b_data.unsafe_get(ib)
        },
      )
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
/// Gathers slices along `axis` at positions given by `indices` with full bounds validation.
pub fn Tensor::gather(
  self : Tensor,
  axis : Int,
  indices : Array[Int],
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::gather: axis \{axis} out of range")
  }
  let ax_len = self.shape[axis]
  let n_idx = indices.length()
  for k = 0; k < n_idx; k = k + 1 {
    let idx = indices[k]
    if idx < 0 || idx >= ax_len {
      raise @numeric.BoundsError(
        "Tensor::gather: index \{idx} out of bounds for axis \{axis} (len \{ax_len})",
      )
    }
  }
  let out_shape = self.shape.copy()
  out_shape[axis] = n_idx
  let (out_strides, total) = compute_strides(out_shape)
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let (outer, _, inner) = axis_dims(self.shape, axis)
  let src = self.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let s_base = o * ax_len
      let d_base = o * n_idx
      for k = 0; k < n_idx; k = k + 1 {
        out.unsafe_set(d_base + k, src.unsafe_get(s_base + indices.unsafe_get(k)))
      }
    }
  } else {
    let src_outer_stride = ax_len * inner
    let dst_outer_stride = n_idx * inner
    for o = 0; o < outer; o = o + 1 {
      let s_outer = o * src_outer_stride
      let d_outer = o * dst_outer_stride
      for k = 0; k < n_idx; k = k + 1 {
        let s_base = s_outer + indices.unsafe_get(k) * inner
        let d_base = d_outer + k * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(d_base + j, src.unsafe_get(s_base + j))
        }
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// Returns a new tensor equal to `self` with slices of `updates` accumulated at `indices` along `axis`.
/// Duplicate indices accumulate additively.
pub fn Tensor::scatter_add(
  self : Tensor,
  axis : Int,
  indices : Array[Int],
  updates : Tensor,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::scatter_add: axis \{axis} out of range")
  }
  if updates.shape.length() != nd {
    raise @numeric.InvalidDimension(
      "Tensor::scatter_add: updates ndim \{updates.shape.length()} != \{nd}",
    )
  }
  let n_idx = indices.length()
  for d = 0; d < nd; d = d + 1 {
    if d == axis {
      if updates.shape[d] != n_idx {
        raise @numeric.InvalidDimension(
          "Tensor::scatter_add: updates axis \{axis} len \{updates.shape[d]} != indices len \{n_idx}",
        )
      }
    } else if updates.shape[d] != self.shape[d] {
      raise @numeric.InvalidDimension(
        "Tensor::scatter_add: shape mismatch at axis \{d} (\{updates.shape[d]} vs \{self.shape[d]})",
      )
    }
  }
  let ax_len = self.shape[axis]
  for k = 0; k < n_idx; k = k + 1 {
    let idx = indices[k]
    if idx < 0 || idx >= ax_len {
      raise @numeric.BoundsError(
        "Tensor::scatter_add: index \{idx} out of bounds for axis \{axis} (len \{ax_len})",
      )
    }
  }
  let out = self.data.copy()
  if updates.data.length() == 0 {
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  let (outer, _, inner) = axis_dims(self.shape, axis)
  let upd = updates.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let d_base = o * ax_len
      let u_base = o * n_idx
      for k = 0; k < n_idx; k = k + 1 {
        let pos = d_base + indices.unsafe_get(k)
        out.unsafe_set(pos, out.unsafe_get(pos) + upd.unsafe_get(u_base + k))
      }
    }
  } else {
    let dst_outer_stride = ax_len * inner
    let upd_outer_stride = n_idx * inner
    for o = 0; o < outer; o = o + 1 {
      let d_outer = o * dst_outer_stride
      let u_outer = o * upd_outer_stride
      for k = 0; k < n_idx; k = k + 1 {
        let d_base = d_outer + indices.unsafe_get(k) * inner
        let u_base = u_outer + k * inner
        for j = 0; j < inner; j = j + 1 {
          let pos = d_base + j
          out.unsafe_set(pos, out.unsafe_get(pos) + upd.unsafe_get(u_base + j))
        }
      }
    }
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise Rectified Linear Unit `max(0, x)`.
pub fn Tensor::relu(self : Tensor) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    let v = src.unsafe_get(i)
    out.unsafe_set(i, if v > 0.0 { v } else { 0.0 })
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise Leaky ReLU: `x` if `x > 0` else `alpha * x`.
pub fn Tensor::leaky_relu(self : Tensor, alpha? : Double = 0.01) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    let v = src.unsafe_get(i)
    out.unsafe_set(i, if v > 0.0 { v } else { alpha * v })
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise overflow-safe logistic sigmoid `1 / (1 + exp(-x))`.
pub fn Tensor::sigmoid(self : Tensor) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, sigmoid_scalar(src.unsafe_get(i)))
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise overflow-safe Softplus `(1 / beta) * ln(1 + exp(beta * x))`.
/// Raises `@numeric.InvalidInput` if `beta` is non-finite or `<= 0.0`.
pub fn Tensor::softplus(
  self : Tensor,
  beta? : Double = 1.0,
) -> Tensor raise @numeric.NumericError {
  if !@numeric.is_finite(beta) || beta <= 0.0 {
    raise @numeric.InvalidInput("Tensor::softplus: beta must be finite and > 0")
  }
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  let inv_beta = 1.0 / beta
  for i = 0; i < n; i = i + 1 {
    let bx = beta * src.unsafe_get(i)
    let pos = if bx > 0.0 { bx } else { 0.0 }
    out.unsafe_set(i, (pos + @math.ln(1.0 + @math.exp(-bx.abs()))) * inv_beta)
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise exact Gaussian Error Linear Unit `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn Tensor::gelu(self : Tensor) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    let x = src.unsafe_get(i)
    out.unsafe_set(i, 0.5 * x * (1.0 + @special.erf(x * INV_SQRT_2)))
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise SiLU / Swish activation `x * sigmoid(x)`.
pub fn Tensor::silu(self : Tensor) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    let x = src.unsafe_get(i)
    out.unsafe_set(i, x * sigmoid_scalar(x))
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Element-wise hyperbolic tangent `tanh(x)`.
pub fn Tensor::tanh(self : Tensor) -> Tensor {
  let n = self.data.length()
  let out = FixedArray::make(n, 0.0)
  let src = self.data
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, @math.tanh(src.unsafe_get(i)))
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Numerically stable max-shifted `log(sum(exp(x)))` reduction along `axis`.
pub fn Tensor::logsumexp(
  self : Tensor,
  axis : Int,
  keepdims? : Bool = false,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::logsumexp: axis \{axis} out of range")
  }
  let ax_len = self.shape[axis]
  if ax_len == 0 {
    raise @numeric.InvalidDimension("Tensor::logsumexp: empty reduction axis")
  }
  let out_shape : Array[Int] = []
  for d = 0; d < nd; d = d + 1 {
    if d == axis {
      if keepdims {
        out_shape.push(1)
      }
    } else {
      out_shape.push(self.shape[d])
    }
  }
  let (out_strides, total_out) = compute_strides(out_shape)
  let out = FixedArray::make(total_out, 0.0)
  if total_out == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let (outer, _, inner) = axis_dims(self.shape, axis)
  let src = self.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut m = src.unsafe_get(base)
      for a = 1; a < ax_len; a = a + 1 {
        let v = src.unsafe_get(base + a)
        if v > m || v.is_nan() {
          m = v
        }
      }
      if !@numeric.is_finite(m) {
        out.unsafe_set(o, m)
      } else {
        let mut s = 0.0
        for a = 0; a < ax_len; a = a + 1 {
          s += @math.exp(src.unsafe_get(base + a) - m)
        }
        out.unsafe_set(o, m + @math.ln(s))
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let max_buf = FixedArray::make(inner, 0.0)
    let sum_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let src_outer = o * outer_stride
      let dst_base = o * inner
      for j = 0; j < inner; j = j + 1 {
        max_buf.unsafe_set(j, src.unsafe_get(src_outer + j))
        sum_buf.unsafe_set(j, 0.0)
      }
      for a = 1; a < ax_len; a = a + 1 {
        let s_base = src_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let v = src.unsafe_get(s_base + j)
          let cur = max_buf.unsafe_get(j)
          if v > cur || v.is_nan() {
            max_buf.unsafe_set(j, v)
          }
        }
      }
      for a = 0; a < ax_len; a = a + 1 {
        let s_base = src_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let m = max_buf.unsafe_get(j)
          if @numeric.is_finite(m) {
            sum_buf.unsafe_set(
              j,
              sum_buf.unsafe_get(j) + @math.exp(src.unsafe_get(s_base + j) - m),
            )
          }
        }
      }
      for j = 0; j < inner; j = j + 1 {
        let m = max_buf.unsafe_get(j)
        out.unsafe_set(
          dst_base + j,
          if @numeric.is_finite(m) {
            m + @math.ln(sum_buf.unsafe_get(j))
          } else {
            m
          },
        )
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// Numerically stable max-shifted softmax along `axis`.
pub fn Tensor::softmax(
  self : Tensor,
  axis : Int,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::softmax: axis \{axis} out of range")
  }
  let ax_len = self.shape[axis]
  if ax_len == 0 {
    raise @numeric.InvalidDimension("Tensor::softmax: empty axis")
  }
  let total = self.data.length()
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  let (outer, _, inner) = axis_dims(self.shape, axis)
  let src = self.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut m = src.unsafe_get(base)
      for a = 1; a < ax_len; a = a + 1 {
        let v = src.unsafe_get(base + a)
        if v > m || v.is_nan() {
          m = v
        }
      }
      let mut s = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        let e = @math.exp(src.unsafe_get(base + a) - m)
        out.unsafe_set(base + a, e)
        s += e
      }
      let inv_s = 1.0 / s
      for a = 0; a < ax_len; a = a + 1 {
        out.unsafe_set(base + a, out.unsafe_get(base + a) * inv_s)
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let max_buf = FixedArray::make(inner, 0.0)
    let sum_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      for j = 0; j < inner; j = j + 1 {
        max_buf.unsafe_set(j, src.unsafe_get(base_outer + j))
        sum_buf.unsafe_set(j, 0.0)
      }
      for a = 1; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let v = src.unsafe_get(off + j)
          if v > max_buf.unsafe_get(j) || v.is_nan() {
            max_buf.unsafe_set(j, v)
          }
        }
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let e = @math.exp(src.unsafe_get(off + j) - max_buf.unsafe_get(j))
          out.unsafe_set(off + j, e)
          sum_buf.unsafe_set(j, sum_buf.unsafe_get(j) + e)
        }
      }
      for j = 0; j < inner; j = j + 1 {
        sum_buf.unsafe_set(j, 1.0 / sum_buf.unsafe_get(j))
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(off + j, out.unsafe_get(off + j) * sum_buf.unsafe_get(j))
        }
      }
    }
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Numerically stable max-shifted `log_softmax(x) = x - logsumexp(x)` along `axis`.
pub fn Tensor::log_softmax(
  self : Tensor,
  axis : Int,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::log_softmax: axis \{axis} out of range")
  }
  let ax_len = self.shape[axis]
  if ax_len == 0 {
    raise @numeric.InvalidDimension("Tensor::log_softmax: empty axis")
  }
  let total = self.data.length()
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  let (outer, _, inner) = axis_dims(self.shape, axis)
  let src = self.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut m = src.unsafe_get(base)
      for a = 1; a < ax_len; a = a + 1 {
        let v = src.unsafe_get(base + a)
        if v > m || v.is_nan() {
          m = v
        }
      }
      let mut s = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        s += @math.exp(src.unsafe_get(base + a) - m)
      }
      let lse = m + @math.ln(s)
      for a = 0; a < ax_len; a = a + 1 {
        out.unsafe_set(base + a, src.unsafe_get(base + a) - lse)
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let max_buf = FixedArray::make(inner, 0.0)
    let sum_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      for j = 0; j < inner; j = j + 1 {
        max_buf.unsafe_set(j, src.unsafe_get(base_outer + j))
        sum_buf.unsafe_set(j, 0.0)
      }
      for a = 1; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let v = src.unsafe_get(off + j)
          if v > max_buf.unsafe_get(j) || v.is_nan() {
            max_buf.unsafe_set(j, v)
          }
        }
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          sum_buf.unsafe_set(
            j,
            sum_buf.unsafe_get(j) + @math.exp(src.unsafe_get(off + j) - max_buf.unsafe_get(j)),
          )
        }
      }
      for j = 0; j < inner; j = j + 1 {
        sum_buf.unsafe_set(j, max_buf.unsafe_get(j) + @math.ln(sum_buf.unsafe_get(j)))
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(off + j, src.unsafe_get(off + j) - sum_buf.unsafe_get(j))
        }
      }
    }
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Layer normalization `(x - mean) / sqrt(var + eps)` computed along `axis`.
pub fn Tensor::layer_norm(
  self : Tensor,
  axis : Int,
  eps? : Double = 1.0e-5,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::layer_norm: axis \{axis} out of range")
  }
  let ax_len = self.shape[axis]
  if ax_len == 0 {
    raise @numeric.InvalidDimension("Tensor::layer_norm: empty axis")
  }
  if eps < 0.0 || eps.is_nan() {
    raise @numeric.InvalidInput("Tensor::layer_norm: eps must be non-negative")
  }
  let total = self.data.length()
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
  }
  let (outer, _, inner) = axis_dims(self.shape, axis)
  let inv_d = 1.0 / ax_len.to_double()
  let src = self.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut sum = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        sum += src.unsafe_get(base + a)
      }
      let mu = sum * inv_d
      let mut var_sum = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        let d = src.unsafe_get(base + a) - mu
        var_sum += d * d
      }
      let inv_std = 1.0 / (var_sum * inv_d + eps).sqrt()
      for a = 0; a < ax_len; a = a + 1 {
        out.unsafe_set(base + a, (src.unsafe_get(base + a) - mu) * inv_std)
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let mean_buf = FixedArray::make(inner, 0.0)
    let var_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      for j = 0; j < inner; j = j + 1 {
        mean_buf.unsafe_set(j, 0.0)
        var_buf.unsafe_set(j, 0.0)
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          mean_buf.unsafe_set(j, mean_buf.unsafe_get(j) + src.unsafe_get(off + j))
        }
      }
      for j = 0; j < inner; j = j + 1 {
        mean_buf.unsafe_set(j, mean_buf.unsafe_get(j) * inv_d)
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let d = src.unsafe_get(off + j) - mean_buf.unsafe_get(j)
          var_buf.unsafe_set(j, var_buf.unsafe_get(j) + d * d)
        }
      }
      for j = 0; j < inner; j = j + 1 {
        var_buf.unsafe_set(j, 1.0 / (var_buf.unsafe_get(j) * inv_d + eps).sqrt())
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(
            off + j,
            (src.unsafe_get(off + j) - mean_buf.unsafe_get(j)) * var_buf.unsafe_get(j),
          )
        }
      }
    }
  }
  { shape: self.shape.copy(), strides: self.strides.copy(), data: out }
}

///|
/// Mean squared error loss `mean((pred - target)^2)`.
pub fn mse_loss(pred : Tensor, target : Tensor) -> Double raise @numeric.NumericError {
  if !shapes_equal(pred.shape, target.shape) {
    raise @numeric.InvalidDimension("mse_loss: pred and target shape mismatch")
  }
  let n = pred.data.length()
  if n == 0 {
    raise @numeric.InvalidInput("mse_loss: empty tensor")
  }
  let p = pred.data
  let t = target.data
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = p.unsafe_get(i) - t.unsafe_get(i)
    s += d * d
  }
  s / n.to_double()
}

///|
/// Huber (smooth L1) loss averaged over all elements with threshold `delta > 0`.
pub fn huber_loss(
  pred : Tensor,
  target : Tensor,
  delta? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if !shapes_equal(pred.shape, target.shape) {
    raise @numeric.InvalidDimension("huber_loss: pred and target shape mismatch")
  }
  if delta <= 0.0 || delta.is_nan() {
    raise @numeric.InvalidInput("huber_loss: delta must be positive")
  }
  let n = pred.data.length()
  if n == 0 {
    raise @numeric.InvalidInput("huber_loss: empty tensor")
  }
  let p = pred.data
  let t = target.data
  let half_delta = 0.5 * delta
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = (p.unsafe_get(i) - t.unsafe_get(i)).abs()
    if d <= delta {
      s += 0.5 * d * d
    } else {
      s += delta * (d - half_delta)
    }
  }
  s / n.to_double()
}

///|
/// Numerically stable mean cross-entropy loss for 2D `logits` of shape `[batch, num_classes]`
/// and integer class indices `targets` of length `batch`.
pub fn cross_entropy_loss(
  logits : Tensor,
  targets : Array[Int],
) -> Double raise @numeric.NumericError {
  if logits.shape.length() != 2 {
    raise @numeric.InvalidDimension(
      "cross_entropy_loss: logits must be 2D [batch, num_classes]",
    )
  }
  let batch = logits.shape[0]
  let n_classes = logits.shape[1]
  if batch == 0 || n_classes == 0 {
    raise @numeric.InvalidDimension("cross_entropy_loss: empty batch or classes")
  }
  if targets.length() != batch {
    raise @numeric.InvalidDimension(
      "cross_entropy_loss: targets length \{targets.length()} != batch size \{batch}",
    )
  }
  for b = 0; b < batch; b = b + 1 {
    let c = targets[b]
    if c < 0 || c >= n_classes {
      raise @numeric.BoundsError(
        "cross_entropy_loss: target \{c} out of range [0, \{n_classes})",
      )
    }
  }
  let src = logits.data
  let mut total = 0.0
  for b = 0; b < batch; b = b + 1 {
    let row = b * n_classes
    let mut m = src.unsafe_get(row)
    for c = 1; c < n_classes; c = c + 1 {
      let v = src.unsafe_get(row + c)
      if v > m || v.is_nan() {
        m = v
      }
    }
    let mut s = 0.0
    for c = 0; c < n_classes; c = c + 1 {
      s += @math.exp(src.unsafe_get(row + c) - m)
    }
    let lse = m + @math.ln(s)
    total += lse - src.unsafe_get(row + targets.unsafe_get(b))
  }
  total / batch.to_double()
}

///|
/// Kullback-Leibler divergence `sum(exp(log_p) * (log_p - log_q))` between log-probabilities.
pub fn kl_divergence(
  log_p : Tensor,
  log_q : Tensor,
) -> Double raise @numeric.NumericError {
  if !shapes_equal(log_p.shape, log_q.shape) {
    raise @numeric.InvalidDimension("kl_divergence: shape mismatch")
  }
  let n = log_p.data.length()
  let lp = log_p.data
  let lq = log_q.data
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let a = lp.unsafe_get(i)
    let p = @math.exp(a)
    if p > 0.0 {
      s += p * (a - lq.unsafe_get(i))
    }
  }
  s
}

///|
/// 1D cross-correlation / convolution via `im2col` + fast GEMM (`@matrix.dgemm_raw`).
/// - `input`: `[N, C_in, L]`
/// - `weight`: `[C_out, C_in, K]`
/// - `bias`: optional `[C_out]`
/// - returns `[N, C_out, L_out]` where `L_out = (L + 2*padding - K) / stride + 1`.
pub fn conv1d(
  input : Tensor,
  weight : Tensor,
  bias? : Tensor,
  stride? : Int = 1,
  padding? : Int = 0,
) -> Tensor raise @numeric.NumericError {
  if input.shape.length() != 3 {
    raise @numeric.InvalidDimension("conv1d: input must be 3D [N, C_in, L]")
  }
  if weight.shape.length() != 3 {
    raise @numeric.InvalidDimension("conv1d: weight must be 3D [C_out, C_in, K]")
  }
  if stride <= 0 {
    raise @numeric.InvalidInput("conv1d: stride must be positive")
  }
  if padding < 0 {
    raise @numeric.InvalidInput("conv1d: padding must be non-negative")
  }
  let n_batch = input.shape[0]
  let c_in = input.shape[1]
  let l_in = input.shape[2]
  let c_out = weight.shape[0]
  let w_cin = weight.shape[1]
  let k = weight.shape[2]
  if c_in != w_cin {
    raise @numeric.InvalidDimension(
      "conv1d: input channels \{c_in} != weight channels \{w_cin}",
    )
  }
  if k <= 0 {
    raise @numeric.InvalidDimension("conv1d: kernel size must be positive")
  }
  match bias {
    Some(b) =>
      if b.shape.length() != 1 || b.shape[0] != c_out {
        raise @numeric.InvalidDimension("conv1d: bias must have shape [C_out]")
      }
    None => ()
  }
  let eff_l = l_in + 2 * padding
  if eff_l < k {
    raise @numeric.InvalidDimension(
      "conv1d: padded length \{eff_l} < kernel size \{k}",
    )
  }
  let l_out = (eff_l - k) / stride + 1
  let out_shape = [n_batch, c_out, l_out]
  let (out_strides, total_out) = compute_strides(out_shape)
  let out = FixedArray::make(total_out, 0.0)
  if total_out == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let ck = c_in * k
  let in_batch_stride = c_in * l_in
  let out_batch_stride = c_out * l_out
  let bias_data : FixedArray[Double]? = match bias {
    Some(b) => Some(b.data)
    None => None
  }
  if ck > 0 {
    let in_data = input.data
    let w_data = weight.data
    // Fast path: 1x1 convolution (k == 1, stride == 1, padding == 0) skips im2col entirely
    if k == 1 && stride == 1 && padding == 0 {
      if n_batch == 1 {
        @matrix.dgemm_raw(c_out, l_out, c_in, 1.0, w_data, in_data, 0.0, out)
        match bias_data {
          Some(bd) =>
            for oc = 0; oc < c_out; oc = oc + 1 {
              let bv = bd.unsafe_get(oc)
              let oc_off = oc * l_out
              for o = 0; o < l_out; o = o + 1 {
                out.unsafe_set(oc_off + o, out.unsafe_get(oc_off + o) + bv)
              }
            }
          None => ()
        }
      } else {
        let use_native = @accel.is_enabled() &&
          c_out.to_int64() * l_out.to_int64() * c_in.to_int64() >= 2048L
        if use_native {
          let in_n_buf = FixedArray::make(in_batch_stride, 0.0)
          let out_n = FixedArray::make(out_batch_stride, 0.0)
          for n = 0; n < n_batch; n = n + 1 {
            let in_n = n * in_batch_stride
            for i = 0; i < in_batch_stride; i = i + 1 {
              in_n_buf.unsafe_set(i, in_data.unsafe_get(in_n + i))
            }
            @matrix.dgemm_raw(c_out, l_out, c_in, 1.0, w_data, in_n_buf, 0.0, out_n)
            let dst_off = n * out_batch_stride
            match bias_data {
              Some(bd) =>
                for oc = 0; oc < c_out; oc = oc + 1 {
                  let bv = bd.unsafe_get(oc)
                  let oc_rel = oc * l_out
                  let oc_dst = dst_off + oc_rel
                  for o = 0; o < l_out; o = o + 1 {
                    out.unsafe_set(oc_dst + o, out_n.unsafe_get(oc_rel + o) + bv)
                  }
                }
              None =>
                for i = 0; i < out_batch_stride; i = i + 1 {
                  out.unsafe_set(dst_off + i, out_n.unsafe_get(i))
                }
            }
          }
        } else {
          for n = 0; n < n_batch; n = n + 1 {
            let dst_off = n * out_batch_stride
            @matrix.dgemm_pure_offset(
              c_out,
              l_out,
              c_in,
              1.0,
              w_data,
              0,
              in_data,
              n * in_batch_stride,
              0.0,
              out,
              dst_off,
            )
            match bias_data {
              Some(bd) =>
                for oc = 0; oc < c_out; oc = oc + 1 {
                  let bv = bd.unsafe_get(oc)
                  let oc_dst = dst_off + oc * l_out
                  for o = 0; o < l_out; o = o + 1 {
                    out.unsafe_set(oc_dst + o, out.unsafe_get(oc_dst + o) + bv)
                  }
                }
              None => ()
            }
          }
        }
      }
      return { shape: out_shape, strides: out_strides, data: out }
    }
    // General im2col + GEMM with precomputed clamped [o_start, o_end) (branchless inner loop)
    let o_starts = FixedArray::make(k, 0)
    let o_ends = FixedArray::make(k, 0)
    for ki = 0; ki < k; ki = ki + 1 {
      let lo_num = padding - ki
      let mut os = if lo_num <= 0 { 0 } else { (lo_num + stride - 1) / stride }
      if os > l_out {
        os = l_out
      }
      let hi_num = l_in + padding - ki
      let mut oe = if hi_num <= 0 { 0 } else { (hi_num + stride - 1) / stride }
      if oe > l_out {
        oe = l_out
      }
      if oe < os {
        oe = os
      }
      o_starts.unsafe_set(ki, os)
      o_ends.unsafe_set(ki, oe)
    }
    let col = FixedArray::make(ck * l_out, 0.0)
    let out_n = if n_batch == 1 { out } else { FixedArray::make(out_batch_stride, 0.0) }
    for n = 0; n < n_batch; n = n + 1 {
      let in_n = n * in_batch_stride
      for c = 0; c < c_in; c = c + 1 {
        let in_nc = in_n + c * l_in
        for ki = 0; ki < k; ki = ki + 1 {
          let row_off = (c * k + ki) * l_out
          let os = o_starts.unsafe_get(ki)
          let oe = o_ends.unsafe_get(ki)
          for o = 0; o < os; o = o + 1 {
            col.unsafe_set(row_off + o, 0.0)
          }
          let mut idx = os * stride - padding + ki
          if stride == 1 {
            for o = os; o < oe; o = o + 1 {
              col.unsafe_set(row_off + o, in_data.unsafe_get(in_nc + idx))
              idx += 1
            }
          } else {
            for o = os; o < oe; o = o + 1 {
              col.unsafe_set(row_off + o, in_data.unsafe_get(in_nc + idx))
              idx += stride
            }
          }
          for o = oe; o < l_out; o = o + 1 {
            col.unsafe_set(row_off + o, 0.0)
          }
        }
      }
      @matrix.dgemm_raw(c_out, l_out, ck, 1.0, w_data, col, 0.0, out_n)
      if n_batch == 1 {
        match bias_data {
          Some(bd) =>
            for oc = 0; oc < c_out; oc = oc + 1 {
              let bv = bd.unsafe_get(oc)
              let oc_off = oc * l_out
              for o = 0; o < l_out; o = o + 1 {
                out.unsafe_set(oc_off + o, out.unsafe_get(oc_off + o) + bv)
              }
            }
          None => ()
        }
      } else {
        let dst_off = n * out_batch_stride
        match bias_data {
          Some(bd) =>
            for oc = 0; oc < c_out; oc = oc + 1 {
              let bv = bd.unsafe_get(oc)
              let oc_rel = oc * l_out
              let oc_dst = dst_off + oc_rel
              for o = 0; o < l_out; o = o + 1 {
                out.unsafe_set(oc_dst + o, out_n.unsafe_get(oc_rel + o) + bv)
              }
            }
          None =>
            for i = 0; i < out_batch_stride; i = i + 1 {
              out.unsafe_set(dst_off + i, out_n.unsafe_get(i))
            }
        }
      }
    }
  } else {
    match bias_data {
      Some(bd) =>
        for n = 0; n < n_batch; n = n + 1 {
          let n_off = n * out_batch_stride
          for oc = 0; oc < c_out; oc = oc + 1 {
            let bv = bd.unsafe_get(oc)
            let oc_off = n_off + oc * l_out
            for o = 0; o < l_out; o = o + 1 {
              out.unsafe_set(oc_off + o, bv)
            }
          }
        }
      None => ()
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// 2D cross-correlation / convolution via `im2col` + fast GEMM (`@matrix.dgemm_raw`).
/// - `input`: `[N, C_in, H, W]`
/// - `weight`: `[C_out, C_in, KH, KW]`
/// - `bias`: optional `[C_out]`
/// - returns `[N, C_out, H_out, W_out]`.
pub fn conv2d(
  input : Tensor,
  weight : Tensor,
  bias? : Tensor,
  stride? : Int = 1,
  padding? : Int = 0,
) -> Tensor raise @numeric.NumericError {
  if input.shape.length() != 4 {
    raise @numeric.InvalidDimension("conv2d: input must be 4D [N, C_in, H, W]")
  }
  if weight.shape.length() != 4 {
    raise @numeric.InvalidDimension(
      "conv2d: weight must be 4D [C_out, C_in, KH, KW]",
    )
  }
  if stride <= 0 {
    raise @numeric.InvalidInput("conv2d: stride must be positive")
  }
  if padding < 0 {
    raise @numeric.InvalidInput("conv2d: padding must be non-negative")
  }
  let n_batch = input.shape[0]
  let c_in = input.shape[1]
  let h_in = input.shape[2]
  let w_in = input.shape[3]
  let c_out = weight.shape[0]
  let w_cin = weight.shape[1]
  let kh = weight.shape[2]
  let kw = weight.shape[3]
  if c_in != w_cin {
    raise @numeric.InvalidDimension(
      "conv2d: input channels \{c_in} != weight channels \{w_cin}",
    )
  }
  if kh <= 0 || kw <= 0 {
    raise @numeric.InvalidDimension("conv2d: kernel dimensions must be positive")
  }
  match bias {
    Some(b) =>
      if b.shape.length() != 1 || b.shape[0] != c_out {
        raise @numeric.InvalidDimension("conv2d: bias must have shape [C_out]")
      }
    None => ()
  }
  let eff_h = h_in + 2 * padding
  let eff_w = w_in + 2 * padding
  if eff_h < kh || eff_w < kw {
    raise @numeric.InvalidDimension(
      "conv2d: padded spatial dims (\{eff_h}, \{eff_w}) < kernel (\{kh}, \{kw})",
    )
  }
  let h_out = (eff_h - kh) / stride + 1
  let w_out = (eff_w - kw) / stride + 1
  let out_shape = [n_batch, c_out, h_out, w_out]
  let (out_strides, total_out) = compute_strides(out_shape)
  let out = FixedArray::make(total_out, 0.0)
  if total_out == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let hw_in = h_in * w_in
  let hw_out = h_out * w_out
  let k_area = kh * kw
  let ckk = c_in * k_area
  let in_batch_stride = c_in * hw_in
  let out_batch_stride = c_out * hw_out
  let bias_data : FixedArray[Double]? = match bias {
    Some(b) => Some(b.data)
    None => None
  }
  if ckk > 0 {
    let in_data = input.data
    let w_data = weight.data
    // Fast path: 1x1 convolution (kh == 1, kw == 1, stride == 1, padding == 0) skips im2col
    if kh == 1 && kw == 1 && stride == 1 && padding == 0 {
      if n_batch == 1 {
        @matrix.dgemm_raw(c_out, hw_out, c_in, 1.0, w_data, in_data, 0.0, out)
        match bias_data {
          Some(bd) =>
            for oc = 0; oc < c_out; oc = oc + 1 {
              let bv = bd.unsafe_get(oc)
              let oc_off = oc * hw_out
              for p = 0; p < hw_out; p = p + 1 {
                out.unsafe_set(oc_off + p, out.unsafe_get(oc_off + p) + bv)
              }
            }
          None => ()
        }
      } else {
        let use_native = @accel.is_enabled() &&
          c_out.to_int64() * hw_out.to_int64() * c_in.to_int64() >= 2048L
        if use_native {
          let in_n_buf = FixedArray::make(in_batch_stride, 0.0)
          let out_n = FixedArray::make(out_batch_stride, 0.0)
          for n = 0; n < n_batch; n = n + 1 {
            let in_n = n * in_batch_stride
            for i = 0; i < in_batch_stride; i = i + 1 {
              in_n_buf.unsafe_set(i, in_data.unsafe_get(in_n + i))
            }
            @matrix.dgemm_raw(c_out, hw_out, c_in, 1.0, w_data, in_n_buf, 0.0, out_n)
            let dst_off = n * out_batch_stride
            match bias_data {
              Some(bd) =>
                for oc = 0; oc < c_out; oc = oc + 1 {
                  let bv = bd.unsafe_get(oc)
                  let oc_rel = oc * hw_out
                  let oc_dst = dst_off + oc_rel
                  for p = 0; p < hw_out; p = p + 1 {
                    out.unsafe_set(oc_dst + p, out_n.unsafe_get(oc_rel + p) + bv)
                  }
                }
              None =>
                for i = 0; i < out_batch_stride; i = i + 1 {
                  out.unsafe_set(dst_off + i, out_n.unsafe_get(i))
                }
            }
          }
        } else {
          for n = 0; n < n_batch; n = n + 1 {
            let dst_off = n * out_batch_stride
            @matrix.dgemm_pure_offset(
              c_out,
              hw_out,
              c_in,
              1.0,
              w_data,
              0,
              in_data,
              n * in_batch_stride,
              0.0,
              out,
              dst_off,
            )
            match bias_data {
              Some(bd) =>
                for oc = 0; oc < c_out; oc = oc + 1 {
                  let bv = bd.unsafe_get(oc)
                  let oc_dst = dst_off + oc * hw_out
                  for p = 0; p < hw_out; p = p + 1 {
                    out.unsafe_set(oc_dst + p, out.unsafe_get(oc_dst + p) + bv)
                  }
                }
              None => ()
            }
          }
        }
      }
      return { shape: out_shape, strides: out_strides, data: out }
    }
    // Precompute clamped [oh_start, oh_end) per r and [ow_start, ow_end) per s
    let oh_starts = FixedArray::make(kh, 0)
    let oh_ends = FixedArray::make(kh, 0)
    for r = 0; r < kh; r = r + 1 {
      let lo_num = padding - r
      let mut os = if lo_num <= 0 { 0 } else { (lo_num + stride - 1) / stride }
      if os > h_out {
        os = h_out
      }
      let hi_num = h_in + padding - r
      let mut oe = if hi_num <= 0 { 0 } else { (hi_num + stride - 1) / stride }
      if oe > h_out {
        oe = h_out
      }
      if oe < os {
        oe = os
      }
      oh_starts.unsafe_set(r, os)
      oh_ends.unsafe_set(r, oe)
    }
    let ow_starts = FixedArray::make(kw, 0)
    let ow_ends = FixedArray::make(kw, 0)
    for s = 0; s < kw; s = s + 1 {
      let lo_num = padding - s
      let mut os = if lo_num <= 0 { 0 } else { (lo_num + stride - 1) / stride }
      if os > w_out {
        os = w_out
      }
      let hi_num = w_in + padding - s
      let mut oe = if hi_num <= 0 { 0 } else { (hi_num + stride - 1) / stride }
      if oe > w_out {
        oe = w_out
      }
      if oe < os {
        oe = os
      }
      ow_starts.unsafe_set(s, os)
      ow_ends.unsafe_set(s, oe)
    }
    let col = FixedArray::make(ckk * hw_out, 0.0)
    let out_n = if n_batch == 1 { out } else { FixedArray::make(out_batch_stride, 0.0) }
    for n = 0; n < n_batch; n = n + 1 {
      let in_n = n * in_batch_stride
      for c = 0; c < c_in; c = c + 1 {
        let in_nc = in_n + c * hw_in
        let c_row_base = c * k_area
        for r = 0; r < kh; r = r + 1 {
          let ohs = oh_starts.unsafe_get(r)
          let ohe = oh_ends.unsafe_get(r)
          for s = 0; s < kw; s = s + 1 {
            let row_off = (c_row_base + r * kw + s) * hw_out
            let ows = ow_starts.unsafe_get(s)
            let owe = ow_ends.unsafe_get(s)
            let iw_start = ows * stride - padding + s
            // Top padded rows
            for oh = 0; oh < ohs; oh = oh + 1 {
              let oh_off = row_off + oh * w_out
              for ow = 0; ow < w_out; ow = ow + 1 {
                col.unsafe_set(oh_off + ow, 0.0)
              }
            }
            // Valid rows with branchless [0..ows), [ows..owe), [owe..w_out)
            let mut ih = ohs * stride - padding + r
            for oh = ohs; oh < ohe; oh = oh + 1 {
              let oh_off = row_off + oh * w_out
              let in_row = in_nc + ih * w_in
              for ow = 0; ow < ows; ow = ow + 1 {
                col.unsafe_set(oh_off + ow, 0.0)
              }
              let mut iw = iw_start
              if stride == 1 {
                for ow = ows; ow < owe; ow = ow + 1 {
                  col.unsafe_set(oh_off + ow, in_data.unsafe_get(in_row + iw))
                  iw += 1
                }
              } else {
                for ow = ows; ow < owe; ow = ow + 1 {
                  col.unsafe_set(oh_off + ow, in_data.unsafe_get(in_row + iw))
                  iw += stride
                }
              }
              for ow = owe; ow < w_out; ow = ow + 1 {
                col.unsafe_set(oh_off + ow, 0.0)
              }
              ih += stride
            }
            // Bottom padded rows
            for oh = ohe; oh < h_out; oh = oh + 1 {
              let oh_off = row_off + oh * w_out
              for ow = 0; ow < w_out; ow = ow + 1 {
                col.unsafe_set(oh_off + ow, 0.0)
              }
            }
          }
        }
      }
      @matrix.dgemm_raw(c_out, hw_out, ckk, 1.0, w_data, col, 0.0, out_n)
      if n_batch == 1 {
        match bias_data {
          Some(bd) =>
            for oc = 0; oc < c_out; oc = oc + 1 {
              let bv = bd.unsafe_get(oc)
              let oc_off = oc * hw_out
              for p = 0; p < hw_out; p = p + 1 {
                out.unsafe_set(oc_off + p, out.unsafe_get(oc_off + p) + bv)
              }
            }
          None => ()
        }
      } else {
        let dst_off = n * out_batch_stride
        match bias_data {
          Some(bd) =>
            for oc = 0; oc < c_out; oc = oc + 1 {
              let bv = bd.unsafe_get(oc)
              let oc_rel = oc * hw_out
              let oc_dst = dst_off + oc_rel
              for p = 0; p < hw_out; p = p + 1 {
                out.unsafe_set(oc_dst + p, out_n.unsafe_get(oc_rel + p) + bv)
              }
            }
          None =>
            for i = 0; i < out_batch_stride; i = i + 1 {
              out.unsafe_set(dst_off + i, out_n.unsafe_get(i))
            }
        }
      }
    }
  } else {
    match bias_data {
      Some(bd) =>
        for n = 0; n < n_batch; n = n + 1 {
          let n_off = n * out_batch_stride
          for oc = 0; oc < c_out; oc = oc + 1 {
            let bv = bd.unsafe_get(oc)
            let oc_off = n_off + oc * hw_out
            for p = 0; p < hw_out; p = p + 1 {
              out.unsafe_set(oc_off + p, bv)
            }
          }
        }
      None => ()
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// 2D max pooling over `[N, C, H, W]` with square `kernel_size` and optional `stride`
/// (defaults to `kernel_size`).
pub fn max_pool2d(
  input : Tensor,
  kernel_size : Int,
  stride? : Int,
) -> Tensor raise @numeric.NumericError {
  if input.shape.length() != 4 {
    raise @numeric.InvalidDimension("max_pool2d: input must be 4D [N, C, H, W]")
  }
  if kernel_size <= 0 {
    raise @numeric.InvalidInput("max_pool2d: kernel_size must be positive")
  }
  let s = match stride {
    Some(v) => v
    None => kernel_size
  }
  if s <= 0 {
    raise @numeric.InvalidInput("max_pool2d: stride must be positive")
  }
  let n_batch = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  if h < kernel_size || w < kernel_size {
    raise @numeric.InvalidDimension(
      "max_pool2d: spatial dims (\{h}, \{w}) < kernel_size \{kernel_size}",
    )
  }
  let h_out = (h - kernel_size) / s + 1
  let w_out = (w - kernel_size) / s + 1
  let out_shape = [n_batch, c, h_out, w_out]
  let (out_strides, total) = compute_strides(out_shape)
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let nc = n_batch * c
  let hw_in = h * w
  let hw_out = h_out * w_out
  let src = input.data
  for p = 0; p < nc; p = p + 1 {
    let in_base = p * hw_in
    let out_base = p * hw_out
    for oh = 0; oh < h_out; oh = oh + 1 {
      let ih0 = oh * s
      let out_row = out_base + oh * w_out
      for ow = 0; ow < w_out; ow = ow + 1 {
        let iw0 = ow * s
        let mut best = src.unsafe_get(in_base + ih0 * w + iw0)
        for kh = 0; kh < kernel_size; kh = kh + 1 {
          let in_row = in_base + (ih0 + kh) * w + iw0
          for kw = 0; kw < kernel_size; kw = kw + 1 {
            let v = src.unsafe_get(in_row + kw)
            if v > best || v.is_nan() {
              best = v
            }
          }
        }
        out.unsafe_set(out_row + ow, best)
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// 2D average pooling over `[N, C, H, W]` with square `kernel_size` and optional `stride`
/// (defaults to `kernel_size`).
pub fn avg_pool2d(
  input : Tensor,
  kernel_size : Int,
  stride? : Int,
) -> Tensor raise @numeric.NumericError {
  if input.shape.length() != 4 {
    raise @numeric.InvalidDimension("avg_pool2d: input must be 4D [N, C, H, W]")
  }
  if kernel_size <= 0 {
    raise @numeric.InvalidInput("avg_pool2d: kernel_size must be positive")
  }
  let s = match stride {
    Some(v) => v
    None => kernel_size
  }
  if s <= 0 {
    raise @numeric.InvalidInput("avg_pool2d: stride must be positive")
  }
  let n_batch = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  if h < kernel_size || w < kernel_size {
    raise @numeric.InvalidDimension(
      "avg_pool2d: spatial dims (\{h}, \{w}) < kernel_size \{kernel_size}",
    )
  }
  let h_out = (h - kernel_size) / s + 1
  let w_out = (w - kernel_size) / s + 1
  let out_shape = [n_batch, c, h_out, w_out]
  let (out_strides, total) = compute_strides(out_shape)
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let nc = n_batch * c
  let hw_in = h * w
  let hw_out = h_out * w_out
  let inv_area = 1.0 / (kernel_size * kernel_size).to_double()
  let src = input.data
  for p = 0; p < nc; p = p + 1 {
    let in_base = p * hw_in
    let out_base = p * hw_out
    for oh = 0; oh < h_out; oh = oh + 1 {
      let ih0 = oh * s
      let out_row = out_base + oh * w_out
      for ow = 0; ow < w_out; ow = ow + 1 {
        let iw0 = ow * s
        let mut sum = 0.0
        for kh = 0; kh < kernel_size; kh = kh + 1 {
          let in_row = in_base + (ih0 + kh) * w + iw0
          for kw = 0; kw < kernel_size; kw = kw + 1 {
            sum += src.unsafe_get(in_row + kw)
          }
        }
        out.unsafe_set(out_row + ow, sum * inv_area)
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}
