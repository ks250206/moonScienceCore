///|
/// Advanced N-D Tensor operations: squeeze, unsqueeze, slice_axis, concat, stack,
/// min/max/argmin/argmax along an axis, and GEMM-accelerated Einstein summation (`einsum`).

///|
/// Removes all axes of size 1 from the tensor shape.
pub fn Tensor::squeeze(self : Tensor) -> Tensor raise @numeric.NumericError {
  let new_shape : Array[Int] = []
  for d in self.shape {
    if d != 1 {
      new_shape.push(d)
    }
  }
  self.reshape(new_shape)
}

///|
/// Inserts a new size-1 axis at position `axis in [0, ndim]`.
pub fn Tensor::unsqueeze(
  self : Tensor,
  axis : Int,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis > nd {
    raise @numeric.OutOfRange("Tensor::unsqueeze: axis \{axis} out of [0, \{nd}]")
  }
  let new_shape : Array[Int] = []
  for i = 0; i <= nd; i = i + 1 {
    if i == axis {
      new_shape.push(1)
    }
    if i < nd {
      new_shape.push(self.shape[i])
    }
  }
  self.reshape(new_shape)
}

///|
/// Extracts the sub-tensor slice `[start, stop)` along `axis` via a unit-stride zero-division kernel.
pub fn Tensor::slice_axis(
  self : Tensor,
  axis : Int,
  start : Int,
  stop : Int,
) -> Tensor raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::slice_axis: axis out of range")
  }
  if start < 0 || stop > self.shape[axis] || start > stop {
    raise @numeric.BoundsError("Tensor::slice_axis: invalid slice [\{start}, \{stop})")
  }
  let new_shape = self.shape.copy()
  let slice_len = stop - start
  new_shape[axis] = slice_len
  let (new_strides, total) = compute_strides(new_shape)
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: new_shape, strides: new_strides, data: out }
  }
  let mut outer = 1
  for d = 0; d < axis; d = d + 1 {
    outer *= self.shape[d]
  }
  let mut inner = 1
  for d = axis + 1; d < nd; d = d + 1 {
    inner *= self.shape[d]
  }
  let chunk = slice_len * inner
  let src_outer_stride = self.shape[axis] * inner
  let start_off = start * inner
  let src = self.data
  for o = 0; o < outer; o = o + 1 {
    let s_base = o * src_outer_stride + start_off
    let d_base = o * chunk
    for j = 0; j < chunk; j = j + 1 {
      out.unsafe_set(d_base + j, src.unsafe_get(s_base + j))
    }
  }
  { shape: new_shape, strides: new_strides, data: out }
}

///|
/// Concatenates tensors along an existing `axis` via a unit-stride zero-division kernel.
pub fn concat(
  tensors : Array[Tensor],
  axis : Int,
) -> Tensor raise @numeric.NumericError {
  if tensors.is_empty() {
    raise @numeric.InvalidInput("tensor::concat: empty tensor list")
  }
  let nd = tensors[0].ndim()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("tensor::concat: axis out of range")
  }
  let mut total_ax = 0
  for t in tensors {
    if t.ndim() != nd {
      raise @numeric.InvalidDimension("tensor::concat: ndim mismatch")
    }
    for d = 0; d < nd; d = d + 1 {
      if d != axis && t.shape[d] != tensors[0].shape[d] {
        raise @numeric.InvalidDimension("tensor::concat: non-concat axis \{d} mismatch")
      }
    }
    total_ax += t.shape[axis]
  }
  let out_shape = tensors[0].shape.copy()
  out_shape[axis] = total_ax
  let (out_strides, total) = compute_strides(out_shape)
  let out = FixedArray::make(total, 0.0)
  if total == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let mut outer = 1
  for d = 0; d < axis; d = d + 1 {
    outer *= out_shape[d]
  }
  let mut inner = 1
  for d = axis + 1; d < nd; d = d + 1 {
    inner *= out_shape[d]
  }
  let out_outer_stride = total_ax * inner
  let mut ax_offset = 0
  for t in tensors {
    let t_ax = t.shape[axis]
    let chunk = t_ax * inner
    let dst_off0 = ax_offset * inner
    let src = t.data
    for o = 0; o < outer; o = o + 1 {
      let s_base = o * chunk
      let d_base = o * out_outer_stride + dst_off0
      for j = 0; j < chunk; j = j + 1 {
        out.unsafe_set(d_base + j, src.unsafe_get(s_base + j))
      }
    }
    ax_offset += t_ax
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// Stacks equal-shaped tensors along a newly inserted `axis`.
pub fn stack(
  tensors : Array[Tensor],
  axis : Int,
) -> Tensor raise @numeric.NumericError {
  if tensors.is_empty() {
    raise @numeric.InvalidInput("tensor::stack: empty tensor list")
  }
  let nd = tensors[0].ndim()
  if axis < 0 || axis > nd {
    raise @numeric.OutOfRange("tensor::stack: axis \{axis} out of [0, \{nd}]")
  }
  let expanded : Array[Tensor] = []
  for t in tensors {
    if t.ndim() != nd {
      raise @numeric.InvalidDimension("tensor::stack: ndim mismatch")
    }
    let new_shape : Array[Int] = []
    for i = 0; i <= nd; i = i + 1 {
      if i == axis {
        new_shape.push(1)
      }
      if i < nd {
        new_shape.push(t.shape[i])
      }
    }
    expanded.push(t.reshape_owned(new_shape))
  }
  concat(expanded, axis)
}

///|
/// Axis-wise maximum (or minimum when `find_min=true`) and argmax/argmin along `axis`
/// via a 3-loop `(outer, axis_len, inner)` unit-stride zero-division kernel.
pub fn Tensor::max_argmin_axis(
  self : Tensor,
  axis : Int,
  find_min? : Bool = false,
) -> (Tensor, Array[Int]) raise @numeric.NumericError {
  let nd = self.shape.length()
  if axis < 0 || axis >= nd || self.shape[axis] == 0 {
    raise @numeric.OutOfRange("Tensor::max_argmin_axis: invalid or empty axis")
  }
  let out_shape : Array[Int] = []
  for d = 0; d < nd; d = d + 1 {
    if d != axis { out_shape.push(self.shape[d]) }
  }
  let (out_strides, total_out) = compute_strides(out_shape)
  let vals = FixedArray::make(total_out, 0.0)
  let arg_idx = Array::make(total_out, 0)
  if total_out == 0 {
    return ({ shape: out_shape, strides: out_strides, data: vals }, arg_idx)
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
  let src = self.data
  if inner == 1 {
    if find_min {
      for o = 0; o < outer; o = o + 1 {
        let base = o * ax_len
        let mut best_v = src.unsafe_get(base)
        let mut best_i = 0
        for a = 1; a < ax_len; a = a + 1 {
          let v = src.unsafe_get(base + a)
          if v < best_v {
            best_v = v
            best_i = a
          }
        }
        vals.unsafe_set(o, best_v)
        arg_idx.unsafe_set(o, best_i)
      }
    } else {
      for o = 0; o < outer; o = o + 1 {
        let base = o * ax_len
        let mut best_v = src.unsafe_get(base)
        let mut best_i = 0
        for a = 1; a < ax_len; a = a + 1 {
          let v = src.unsafe_get(base + a)
          if v > best_v {
            best_v = v
            best_i = a
          }
        }
        vals.unsafe_set(o, best_v)
        arg_idx.unsafe_set(o, best_i)
      }
    }
  } else {
    let outer_stride = ax_len * inner
    for o = 0; o < outer; o = o + 1 {
      let dst_base = o * inner
      let src_outer = o * outer_stride
      // Initialize with axis index 0
      for j = 0; j < inner; j = j + 1 {
        vals.unsafe_set(dst_base + j, src.unsafe_get(src_outer + j))
        arg_idx.unsafe_set(dst_base + j, 0)
      }
      if find_min {
        for a = 1; a < ax_len; a = a + 1 {
          let src_base = src_outer + a * inner
          for j = 0; j < inner; j = j + 1 {
            let v = src.unsafe_get(src_base + j)
            if v < vals.unsafe_get(dst_base + j) {
              vals.unsafe_set(dst_base + j, v)
              arg_idx.unsafe_set(dst_base + j, a)
            }
          }
        }
      } else {
        for a = 1; a < ax_len; a = a + 1 {
          let src_base = src_outer + a * inner
          for j = 0; j < inner; j = j + 1 {
            let v = src.unsafe_get(src_base + j)
            if v > vals.unsafe_get(dst_base + j) {
              vals.unsafe_set(dst_base + j, v)
              arg_idx.unsafe_set(dst_base + j, a)
            }
          }
        }
      }
    }
  }
  ({ shape: out_shape, strides: out_strides, data: vals }, arg_idx)
}

///|
fn has_dup_labels(spec : Array[Char]) -> Bool {
  let n = spec.length()
  for i = 0; i < n; i = i + 1 {
    let c = spec[i]
    for j = i + 1; j < n; j = j + 1 {
      if spec[j] == c {
        return true
      }
    }
  }
  false
}

///|
fn label_index_of(spec : Array[Char], lbl : Char) -> Int {
  for i = 0; i < spec.length(); i = i + 1 {
    if spec[i] == lbl {
      return i
    }
  }
  -1
}

///|
/// General zero-allocation, division-free odometer fallback for arbitrary einsum expressions
/// (including diagonals, traces, and repeated labels within an operand or output).
fn einsum_odometer(
  in_specs : Array[Array[Char]],
  out_spec : Array[Char],
  operands : Array[Tensor],
  label_dim : Map[Char, Int],
  all_labels : Array[Char],
) -> Tensor raise @numeric.NumericError {
  let out_shape : Array[Int] = []
  for lbl in out_spec {
    out_shape.push(label_dim[lbl])
  }
  let (out_strides, total_out) = compute_strides(out_shape)
  let out = FixedArray::make(total_out, 0.0)
  let n_ops = operands.length()
  let n_lbl = all_labels.length()
  if n_lbl == 0 {
    let mut prod = 1.0
    for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
      prod *= operands[op_i].data.unsafe_get(0)
    }
    if total_out > 0 {
      out.unsafe_set(0, prod)
    }
    return { shape: out_shape, strides: out_strides, data: out }
  }
  let lbl_idx : Map[Char, Int] = Map([])
  let lbl_sizes = FixedArray::make(n_lbl, 1)
  let mut total_comb = 1
  for i = 0; i < n_lbl; i = i + 1 {
    lbl_idx[all_labels[i]] = i
    let sz = label_dim[all_labels[i]]
    lbl_sizes.unsafe_set(i, sz)
    total_comb *= sz
  }
  if total_comb == 0 || total_out == 0 {
    return { shape: out_shape, strides: out_strides, data: out }
  }
  // Hoist flat FixedArray[Int] strides: op_strides[op_i * n_lbl + l]
  let op_strides = FixedArray::make(n_ops * n_lbl, 0)
  for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
    let spec = in_specs[op_i]
    let t = operands[op_i]
    let base = op_i * n_lbl
    for ax = 0; ax < spec.length(); ax = ax + 1 {
      let li = lbl_idx[spec[ax]]
      op_strides.unsafe_set(base + li, op_strides.unsafe_get(base + li) + t.strides[ax])
    }
  }
  let out_lbl_strides = FixedArray::make(n_lbl, 0)
  for ax = 0; ax < out_spec.length(); ax = ax + 1 {
    let li = lbl_idx[out_spec[ax]]
    out_lbl_strides.unsafe_set(li, out_lbl_strides.unsafe_get(li) + out_strides[ax])
  }
  let op_data = Array::makei(n_ops, fn(i) { operands[i].data })
  let coords = FixedArray::make(n_lbl, 0)
  let op_offs = FixedArray::make(n_ops, 0)
  let inner_l = n_lbl - 1
  let inner_len = lbl_sizes.unsafe_get(inner_l)
  let out_s_in = out_lbl_strides.unsafe_get(inner_l)
  let outer_total = total_comb / inner_len
  let mut dst_base = 0
  if n_ops == 1 {
    let d0 = op_data[0]
    let s0_in = op_strides.unsafe_get(inner_l)
    let mut off0_base = 0
    for _o = 0; _o < outer_total; _o = _o + 1 {
      let mut dst = dst_base
      let mut off0 = off0_base
      for _c = 0; _c < inner_len; _c = _c + 1 {
        out.unsafe_set(dst, out.unsafe_get(dst) + d0.unsafe_get(off0))
        dst += out_s_in
        off0 += s0_in
      }
      for l = n_lbl - 2; l >= 0; l = l - 1 {
        let c = coords.unsafe_get(l) + 1
        if c < lbl_sizes.unsafe_get(l) {
          coords.unsafe_set(l, c)
          dst_base += out_lbl_strides.unsafe_get(l)
          off0_base += op_strides.unsafe_get(l)
          break
        } else {
          coords.unsafe_set(l, 0)
          let span = lbl_sizes.unsafe_get(l) - 1
          dst_base -= span * out_lbl_strides.unsafe_get(l)
          off0_base -= span * op_strides.unsafe_get(l)
        }
      }
    }
  } else if n_ops == 2 {
    let d0 = op_data[0]
    let d1 = op_data[1]
    let s0_in = op_strides.unsafe_get(inner_l)
    let s1_in = op_strides.unsafe_get(n_lbl + inner_l)
    let mut off0_base = 0
    let mut off1_base = 0
    for _o = 0; _o < outer_total; _o = _o + 1 {
      let mut dst = dst_base
      let mut off0 = off0_base
      let mut off1 = off1_base
      for _c = 0; _c < inner_len; _c = _c + 1 {
        out.unsafe_set(
          dst,
          out.unsafe_get(dst) + d0.unsafe_get(off0) * d1.unsafe_get(off1),
        )
        dst += out_s_in
        off0 += s0_in
        off1 += s1_in
      }
      for l = n_lbl - 2; l >= 0; l = l - 1 {
        let c = coords.unsafe_get(l) + 1
        if c < lbl_sizes.unsafe_get(l) {
          coords.unsafe_set(l, c)
          dst_base += out_lbl_strides.unsafe_get(l)
          off0_base += op_strides.unsafe_get(l)
          off1_base += op_strides.unsafe_get(n_lbl + l)
          break
        } else {
          coords.unsafe_set(l, 0)
          let span = lbl_sizes.unsafe_get(l) - 1
          dst_base -= span * out_lbl_strides.unsafe_get(l)
          off0_base -= span * op_strides.unsafe_get(l)
          off1_base -= span * op_strides.unsafe_get(n_lbl + l)
        }
      }
    }
  } else {
    for _o = 0; _o < outer_total; _o = _o + 1 {
      let mut dst = dst_base
      for _c = 0; _c < inner_len; _c = _c + 1 {
        let mut prod = 1.0
        for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
          prod *= op_data[op_i].unsafe_get(op_offs.unsafe_get(op_i))
          op_offs.unsafe_set(
            op_i,
            op_offs.unsafe_get(op_i) + op_strides.unsafe_get(op_i * n_lbl + inner_l),
          )
        }
        out.unsafe_set(dst, out.unsafe_get(dst) + prod)
        dst += out_s_in
      }
      // Reset inner_l contribution on op_offs
      for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
        op_offs.unsafe_set(
          op_i,
          op_offs.unsafe_get(op_i) - inner_len * op_strides.unsafe_get(op_i * n_lbl + inner_l),
        )
      }
      for l = n_lbl - 2; l >= 0; l = l - 1 {
        let c = coords.unsafe_get(l) + 1
        if c < lbl_sizes.unsafe_get(l) {
          coords.unsafe_set(l, c)
          dst_base += out_lbl_strides.unsafe_get(l)
          for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
            op_offs.unsafe_set(
              op_i,
              op_offs.unsafe_get(op_i) + op_strides.unsafe_get(op_i * n_lbl + l),
            )
          }
          break
        } else {
          coords.unsafe_set(l, 0)
          let span = lbl_sizes.unsafe_get(l) - 1
          dst_base -= span * out_lbl_strides.unsafe_get(l)
          for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
            op_offs.unsafe_set(
              op_i,
              op_offs.unsafe_get(op_i) - span * op_strides.unsafe_get(op_i * n_lbl + l),
            )
          }
        }
      }
    }
  }
  { shape: out_shape, strides: out_strides, data: out }
}

///|
/// Fast-path 2-operand contraction via batched `matmul` / `dgemm_fast` when neither operand
/// nor output has duplicate labels. Classifies labels into `(batch, free_a, free_b, contract)`.
fn einsum_pair_fast(
  spec_a_in : Array[Char],
  spec_b_in : Array[Char],
  out_spec : Array[Char],
  ta_in : Tensor,
  tb_in : Tensor,
  label_dim : Map[Char, Int],
) -> Tensor raise @numeric.NumericError {
  // First sum out any solo labels unique to A (or B) that do not appear in out_spec
  let mut ta = ta_in
  let mut spec_a = spec_a_in.copy()
  for ax = spec_a.length() - 1; ax >= 0; ax = ax - 1 {
    let lbl = spec_a[ax]
    if label_index_of(spec_b_in, lbl) < 0 && label_index_of(out_spec, lbl) < 0 {
      ta = ta.sum_axis(ax)
      let next_spec : Array[Char] = []
      for i = 0; i < spec_a.length(); i = i + 1 {
        if i != ax { next_spec.push(spec_a[i]) }
      }
      spec_a = next_spec
    }
  }
  let mut tb = tb_in
  let mut spec_b = spec_b_in.copy()
  for ax = spec_b.length() - 1; ax >= 0; ax = ax - 1 {
    let lbl = spec_b[ax]
    if label_index_of(spec_a, lbl) < 0 && label_index_of(out_spec, lbl) < 0 {
      tb = tb.sum_axis(ax)
      let next_spec : Array[Char] = []
      for i = 0; i < spec_b.length(); i = i + 1 {
        if i != ax { next_spec.push(spec_b[i]) }
      }
      spec_b = next_spec
    }
  }
  // Classify remaining labels into (batch, free_a, free_b, contract)
  let batch : Array[Char] = []
  let free_a : Array[Char] = []
  let free_b : Array[Char] = []
  let contract : Array[Char] = []
  for lbl in out_spec {
    let in_a = label_index_of(spec_a, lbl) >= 0
    let in_b = label_index_of(spec_b, lbl) >= 0
    if in_a && in_b {
      batch.push(lbl)
    } else if in_a {
      free_a.push(lbl)
    } else if in_b {
      free_b.push(lbl)
    }
  }
  for lbl in spec_a {
    if label_index_of(spec_b, lbl) >= 0 && label_index_of(out_spec, lbl) < 0 {
      contract.push(lbl)
    }
  }
  // Build target axis permutations:
  // A -> [batch..., free_a..., contract...]
  // B -> [batch..., contract..., free_b...]
  let perm_a : Array[Int] = []
  let perm_b : Array[Int] = []
  let mat_labels : Array[Char] = []
  let mat_shape : Array[Int] = []
  let mut b_sz = 1
  for lbl in batch {
    perm_a.push(label_index_of(spec_a, lbl))
    perm_b.push(label_index_of(spec_b, lbl))
    mat_labels.push(lbl)
    let sz = label_dim[lbl]
    mat_shape.push(sz)
    b_sz *= sz
  }
  let mut m_sz = 1
  for lbl in free_a {
    perm_a.push(label_index_of(spec_a, lbl))
    mat_labels.push(lbl)
    let sz = label_dim[lbl]
    mat_shape.push(sz)
    m_sz *= sz
  }
  let mut k_sz = 1
  for lbl in contract {
    perm_a.push(label_index_of(spec_a, lbl))
    perm_b.push(label_index_of(spec_b, lbl))
    k_sz *= label_dim[lbl]
  }
  let mut n_sz = 1
  for lbl in free_b {
    perm_b.push(label_index_of(spec_b, lbl))
    mat_labels.push(lbl)
    let sz = label_dim[lbl]
    mat_shape.push(sz)
    n_sz *= sz
  }
  let a_p = if is_identity_perm(perm_a) { ta } else { ta.transpose(axes=perm_a) }
  let b_p = if is_identity_perm(perm_b) { tb } else { tb.transpose(axes=perm_b) }
  // Fast specializations before general batched GEMM
  let prod = if free_a.is_empty() && free_b.is_empty() && contract.is_empty() {
    // Pure element-wise (Hadamard) product on aligned batch dims
    let total = b_sz
    let out = FixedArray::make(total, 0.0)
    let ad = a_p.data
    let bd = b_p.data
    for i = 0; i < total; i = i + 1 {
      out.unsafe_set(i, ad.unsafe_get(i) * bd.unsafe_get(i))
    }
    let (st, _) = compute_strides(mat_shape)
    { shape: mat_shape, strides: st, data: out }
  } else if batch.is_empty() && free_a.is_empty() && free_b.is_empty() {
    // Full inner product -> scalar []
    let ad = a_p.data
    let bd = b_p.data
    let mut s = 0.0
    for i = 0; i < k_sz; i = i + 1 {
      s += ad.unsafe_get(i) * bd.unsafe_get(i)
    }
    Tensor::new([], [s])
  } else if batch.is_empty() {
    let a_2d = a_p.reshape_owned([m_sz, k_sz])
    let b_2d = b_p.reshape_owned([k_sz, n_sz])
    matmul(a_2d, b_2d).reshape_owned(mat_shape)
  } else {
    let a_3d = a_p.reshape_owned([b_sz, m_sz, k_sz])
    let b_3d = b_p.reshape_owned([b_sz, k_sz, n_sz])
    matmul(a_3d, b_3d).reshape_owned(mat_shape)
  }
  // Permute [batch..., free_a..., free_b...] into requested out_spec order if needed
  let out_perm : Array[Int] = []
  for lbl in out_spec {
    out_perm.push(label_index_of(mat_labels, lbl))
  }
  if is_identity_perm(out_perm) {
    prod
  } else {
    prod.transpose(axes=out_perm)
  }
}

///|
/// Dispatch a single 1- or 2-operand contraction (fast path when applicable, else zero-div odometer).
fn einsum_dispatch(
  in_specs : Array[Array[Char]],
  out_spec : Array[Char],
  operands : Array[Tensor],
  label_dim : Map[Char, Int],
) -> Tensor raise @numeric.NumericError {
  if operands.length() == 1 && !has_dup_labels(in_specs[0]) && !has_dup_labels(out_spec) {
    let spec0 = in_specs[0]
    let mut t = operands[0]
    let mut cur_spec = spec0.copy()
    // Sum out any axes absent from out_spec
    for ax = cur_spec.length() - 1; ax >= 0; ax = ax - 1 {
      if label_index_of(out_spec, cur_spec[ax]) < 0 {
        t = t.sum_axis(ax)
        let next_s : Array[Char] = []
        for i = 0; i < cur_spec.length(); i = i + 1 {
          if i != ax { next_s.push(cur_spec[i]) }
        }
        cur_spec = next_s
      }
    }
    let perm : Array[Int] = []
    for lbl in out_spec {
      perm.push(label_index_of(cur_spec, lbl))
    }
    if is_identity_perm(perm) {
      return {
        shape: t.shape.copy(),
        strides: t.strides.copy(),
        data: t.data.copy(),
      }
    }
    return t.transpose(axes=perm)
  }
  if operands.length() == 2 &&
    !has_dup_labels(in_specs[0]) &&
    !has_dup_labels(in_specs[1]) &&
    !has_dup_labels(out_spec) {
    return einsum_pair_fast(
      in_specs[0],
      in_specs[1],
      out_spec,
      operands[0],
      operands[1],
      label_dim,
    )
  }
  // Collect ordered unique labels across inputs
  let all_labels : Array[Char] = []
  for spec in in_specs {
    for lbl in spec {
      if label_index_of(all_labels, lbl) < 0 {
        all_labels.push(lbl)
      }
    }
  }
  einsum_odometer(in_specs, out_spec, operands, label_dim, all_labels)
}

///|
/// General Einstein summation `einsum(subscripts, operands)` supporting arbitrary 1-, 2-, or
/// multi-operand index expressions such as `"ij->ji"`, `"ii->"`, `"ij,jk->ik"`, `"bij,bjk->bik"`,
/// `"ij,ij->"`, `"i,j->ij"`, and `"ij,jk,kl->il"`.
/// Automatically routes 2-operand contractions to batched GEMM (`dgemm_fast` + BLIS),
/// uses greedy pairwise contraction for `>= 3` operands, and falls back to a zero-allocation
/// division-free odometer loop for general diagonal/trace expressions.
pub fn einsum(
  subscripts : String,
  operands : Array[Tensor],
) -> Tensor raise @numeric.NumericError {
  let clean : Array[Char] = []
  for c in subscripts.to_array() {
    if c != ' ' { clean.push(c) }
  }
  let mut arrow = -1
  for i = 0; i < clean.length() - 1; i = i + 1 {
    if clean[i] == '-' && clean[i + 1] == '>' {
      arrow = i
      break
    }
  }
  if arrow < 0 {
    raise @numeric.InvalidInput("einsum: subscript must contain '->'")
  }
  let in_specs : Array[Array[Char]] = [[]]
  for i = 0; i < arrow; i = i + 1 {
    if clean[i] == ',' {
      in_specs.push([])
    } else {
      in_specs[in_specs.length() - 1].push(clean[i])
    }
  }
  let out_spec : Array[Char] = []
  for i = arrow + 2; i < clean.length(); i = i + 1 {
    out_spec.push(clean[i])
  }
  if in_specs.length() != operands.length() || operands.is_empty() {
    raise @numeric.InvalidInput("einsum: operand count mismatch")
  }
  // Validate ranks and collect dimension sizes for every index label
  let label_dim : Map[Char, Int] = Map([])
  for op_i = 0; op_i < operands.length(); op_i = op_i + 1 {
    let spec = in_specs[op_i]
    let t = operands[op_i]
    if spec.length() != t.ndim() {
      raise @numeric.InvalidDimension("einsum: operand \{op_i} rank mismatch")
    }
    for ax = 0; ax < spec.length(); ax = ax + 1 {
      let lbl = spec[ax]
      let sz = t.shape[ax]
      match label_dim.get(lbl) {
        Some(prev) =>
          if prev != sz {
            raise @numeric.InvalidDimension("einsum: index '\{lbl}' dim mismatch (\{prev} vs \{sz})")
          }
        None => label_dim[lbl] = sz
      }
    }
  }
  for lbl in out_spec {
    match label_dim.get(lbl) {
      Some(_) => ()
      None => raise @numeric.InvalidInput("einsum: output label '\{lbl}' not in inputs")
    }
  }
  if operands.length() <= 2 {
    return einsum_dispatch(in_specs, out_spec, operands, label_dim)
  }
  // Greedy pairwise contraction for >= 3 operands
  let cur_specs = in_specs.copy()
  let cur_ops = operands.copy()
  while cur_ops.length() > 2 {
    let m = cur_ops.length()
    let mut best_i = 0
    let mut best_j = 1
    let mut best_cost : Int64 = 9223372036854775807L
    let mut best_inter_spec : Array[Char] = []
    for i = 0; i < m; i = i + 1 {
      for j = i + 1; j < m; j = j + 1 {
        // Compute intermediate output labels: labels in spec[i] U spec[j] needed later
        let union_lbls : Array[Char] = []
        for lbl in cur_specs[i] {
          if label_index_of(union_lbls, lbl) < 0 { union_lbls.push(lbl) }
        }
        for lbl in cur_specs[j] {
          if label_index_of(union_lbls, lbl) < 0 { union_lbls.push(lbl) }
        }
        let inter_spec : Array[Char] = []
        let mut flops : Int64 = 1L
        let mut inter_size : Int64 = 1L
        for lbl in union_lbls {
          let sz = label_dim[lbl].to_int64()
          flops = flops * sz
          let mut needed = label_index_of(out_spec, lbl) >= 0
          if !needed {
            for k = 0; k < m; k = k + 1 {
              if k != i && k != j && label_index_of(cur_specs[k], lbl) >= 0 {
                needed = true
                break
              }
            }
          }
          if needed {
            inter_spec.push(lbl)
            inter_size = inter_size * sz
          }
        }
        let cost = flops + inter_size
        if cost < best_cost {
          best_cost = cost
          best_i = i
          best_j = j
          best_inter_spec = inter_spec
        }
      }
    }
    let inter_tensor = einsum_dispatch(
      [cur_specs[best_i], cur_specs[best_j]],
      best_inter_spec,
      [cur_ops[best_i], cur_ops[best_j]],
      label_dim,
    )
    let next_specs : Array[Array[Char]] = []
    let next_ops : Array[Tensor] = []
    for k = 0; k < m; k = k + 1 {
      if k != best_i && k != best_j {
        next_specs.push(cur_specs[k])
        next_ops.push(cur_ops[k])
      }
    }
    next_specs.push(best_inter_spec)
    next_ops.push(inter_tensor)
    cur_specs.clear()
    cur_ops.clear()
    for s in next_specs { cur_specs.push(s) }
    for o in next_ops { cur_ops.push(o) }
  }
  einsum_dispatch(cur_specs, out_spec, cur_ops, label_dim)
}
