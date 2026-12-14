///|
/// Advanced N-D Tensor operations: squeeze, unsqueeze, slice_axis, concat, stack,
/// min/max/argmin/argmax along an axis, and Einstein summation (`einsum`).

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
/// Extracts the sub-tensor slice `[start, stop)` along `axis`.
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
  new_shape[axis] = stop - start
  let (new_strides, total) = compute_strides(new_shape)
  let out = FixedArray::make(total, 0.0)
  for flat = 0; flat < total; flat = flat + 1 {
    let mut rem = flat
    let mut src = 0
    for d = 0; d < nd; d = d + 1 {
      let c = rem / new_strides[d]
      rem -= c * new_strides[d]
      let sc = if d == axis { c + start } else { c }
      src += sc * self.strides[d]
    }
    out[flat] = self.data[src]
  }
  { shape: new_shape, strides: new_strides, data: out }
}

///|
/// Concatenates tensors along an existing `axis`.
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
  let mut ax_offset = 0
  for t in tensors {
    let n_el = t.size()
    for flat = 0; flat < n_el; flat = flat + 1 {
      let mut rem = flat
      let mut dst = 0
      for d = 0; d < nd; d = d + 1 {
        let c = rem / t.strides[d]
        rem -= c * t.strides[d]
        let dc = if d == axis { c + ax_offset } else { c }
        dst += dc * out_strides[d]
      }
      out[dst] = t.data[flat]
    }
    ax_offset += t.shape[axis]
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
  let expanded : Array[Tensor] = []
  for t in tensors {
    expanded.push(t.unsqueeze(axis))
  }
  concat(expanded, axis)
}

///|
/// Axis-wise maximum and argmax along `axis`. Returns `(max_values, argmax_indices)`.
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
  let vals = FixedArray::make(total_out, if find_min { 1.0e300 } else { -1.0e300 })
  let arg_idx = Array::make(total_out, 0)
  let total_in = self.data.length()
  for flat = 0; flat < total_in; flat = flat + 1 {
    let mut rem = flat
    let mut dst = 0
    let mut od = 0
    let mut ax_c = 0
    for d = 0; d < nd; d = d + 1 {
      let c = rem / self.strides[d]
      rem -= c * self.strides[d]
      if d == axis {
        ax_c = c
      } else {
        dst += c * out_strides[od]
        od += 1
      }
    }
    let v = self.data[flat]
    let better = if find_min { v < vals[dst] } else { v > vals[dst] }
    if better {
      vals[dst] = v
      arg_idx[dst] = ax_c
    }
  }
  ({ shape: out_shape, strides: out_strides, data: vals }, arg_idx)
}

///|
/// General Einstein summation `einsum(subscripts, operands)` supporting arbitrary 1- or 2-operand
/// index expressions such as `"ij->ji"`, `"ii->"`, `"ij,jk->ik"`, `"bij,bjk->bik"`, `"ij,ij->"`, `"i,j->ij"`.
pub fn einsum(
  subscripts : String,
  operands : Array[Tensor],
) -> Tensor raise @numeric.NumericError {
  // Parse "lhs->rhs" (remove spaces)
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
  // Collect dimension sizes for every index label
  let label_dim : Map[Char, Int] = Map([])
  let all_labels : Array[Char] = []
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
        None => {
          label_dim[lbl] = sz
          all_labels.push(lbl)
        }
      }
    }
  }
  // Build output shape and label-to-position map
  let out_shape : Array[Int] = []
  for lbl in out_spec {
    match label_dim.get(lbl) {
      Some(sz) => out_shape.push(sz)
      None => raise @numeric.InvalidInput("einsum: output label '\{lbl}' not in inputs")
    }
  }
  let (out_strides, total_out) = compute_strides(out_shape)
  let out = FixedArray::make(total_out, 0.0)
  // Iterate over full Cartesian product of `all_labels`
  let n_lbl = all_labels.length()
  let lbl_idx : Map[Char, Int] = Map([])
  let lbl_sizes = Array::make(n_lbl, 1)
  let mut total_comb = 1
  for i = 0; i < n_lbl; i = i + 1 {
    lbl_idx[all_labels[i]] = i
    let sz = label_dim[all_labels[i]]
    lbl_sizes[i] = sz
    total_comb *= sz
  }
  let (comb_strides, _) = compute_strides(lbl_sizes)
  // Precompute stride of each label inside each operand and output
  let n_ops = operands.length()
  let op_lbl_strides = Array::makei(n_ops, fn(op_i) {
    let s = Array::make(n_lbl, 0)
    let spec = in_specs[op_i]
    let t = operands[op_i]
    for ax = 0; ax < spec.length(); ax = ax + 1 {
      s[lbl_idx[spec[ax]]] += t.strides[ax]
    }
    s
  })
  let out_lbl_strides = Array::make(n_lbl, 0)
  for ax = 0; ax < out_spec.length(); ax = ax + 1 {
    out_lbl_strides[lbl_idx[out_spec[ax]]] += out_strides[ax]
  }
  for flat = 0; flat < total_comb; flat = flat + 1 {
    let mut rem = flat
    let mut dst = 0
    let mut prod = 1.0
    let op_offs = Array::make(n_ops, 0)
    for l = 0; l < n_lbl; l = l + 1 {
      let c = rem / comb_strides[l]
      rem -= c * comb_strides[l]
      dst += c * out_lbl_strides[l]
      for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
        op_offs[op_i] += c * op_lbl_strides[op_i][l]
      }
    }
    for op_i = 0; op_i < n_ops; op_i = op_i + 1 {
      prod *= operands[op_i].data[op_offs[op_i]]
    }
    out[dst] += prod
  }
  { shape: out_shape, strides: out_strides, data: out }
}
