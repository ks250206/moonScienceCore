///|
/// Reverse-mode Tensor Automatic Differentiation (`TensorTape`, `TensorVar`):
/// Full VJP (vector-Jacobian product) engine over N-D `@tensor.Tensor` with automatic
/// NumPy broadcast reduction (`unbroadcast`), batched matmul, activations, normalizations,
/// 1D/2D convolutions, pooling, and loss functions.

///|
const TAD_INV_SQRT_2 : Double = 0.70710678118654752440

///|
const TAD_INV_SQRT_2PI : Double = 0.39894228040143267794

///|
let next_tensor_tape_id : Ref[Int] = { val: 1 }

///|
fn clone_tensor(t : @tensor.Tensor) -> @tensor.Tensor {
  try! @tensor.Tensor::from_fixed(t.shape, t.data)
}

///|
fn zeros_like(t : @tensor.Tensor) -> @tensor.Tensor {
  try! @tensor.Tensor::zeros(t.shape)
}

///|
/// Tracked tensor handle on a reverse-mode `TensorTape`.
#derive(Eq, Debug)
pub struct TensorVar {
  id : Int
  priv tape_id : Int
  value : @tensor.Tensor
}

///|
pub fn TensorVar::val(self : TensorVar) -> @tensor.Tensor {
  clone_tensor(self.value)
}

///|
pub fn TensorVar::shape(self : TensorVar) -> Array[Int] {
  self.value.shape.copy()
}

///|
priv enum TensorOp {
  Leaf
  Add(Int, Int)
  Sub(Int, Int)
  Mul(Int, Int)
  Div(Int, Int)
  Neg(Int)
  Scale(Int, Double)
  MatMul(Int, Int)
  Transpose(Int, Array[Int])
  Reshape(Int, Array[Int])
  SumAll(Int)
  SumAxis(Int, Int, Bool)
  MeanAll(Int)
  MeanAxis(Int, Int, Bool)
  Exp(Int)
  Ln(Int)
  Sqrt(Int)
  PowConst(Int, Double)
  Sin(Int)
  Cos(Int)
  Tanh(Int)
  Relu(Int)
  LeakyRelu(Int, Double)
  Sigmoid(Int)
  Softplus(Int, Double)
  Gelu(Int)
  Silu(Int)
  Softmax(Int, Int)
  LogSoftmax(Int, Int)
  LayerNorm(Int, Int, FixedArray[Double])
  Conv1d(Int, Int, Int, Int, Int)
  Conv2d(Int, Int, Int, Int, Int)
  MaxPool2d(Int, FixedArray[Int])
  AvgPool2d(Int, Int, Int)
  MseLoss(Int, Int)
  HuberLoss(Int, Int, Double)
  CrossEntropyLoss(Int, Array[Int])
}

///|
priv struct TensorNode {
  op : TensorOp
  value : @tensor.Tensor
  requires_grad : Bool
}

///|
/// Reverse-mode Wengert tape recording N-D tensor operations for exact backpropagation.
pub struct TensorTape {
  priv tape_id : Int
  priv nodes : Array[TensorNode]
}

///|
pub fn TensorTape::new() -> TensorTape {
  let tid = next_tensor_tape_id.val
  next_tensor_tape_id.val = tid + 1
  { tape_id: tid, nodes: [] }
}

///|
fn TensorTape::push_node(
  self : TensorTape,
  op : TensorOp,
  value : @tensor.Tensor,
  requires_grad : Bool,
) -> TensorVar {
  let id = self.nodes.length()
  self.nodes.push({ op, value, requires_grad })
  { id, tape_id: self.tape_id, value }
}

///|
/// Registers a differentiable leaf tensor variable on the tape (defensively copies `t`).
pub fn TensorTape::variable(self : TensorTape, t : @tensor.Tensor) -> TensorVar {
  self.push_node(Leaf, clone_tensor(t), true)
}

///|
/// Registers a non-differentiable constant tensor on the tape (zero gradient in backward; defensively copies `t`).
pub fn TensorTape::const_tensor(
  self : TensorTape,
  t : @tensor.Tensor,
) -> TensorVar {
  self.push_node(Leaf, clone_tensor(t), false)
}

///|
fn shapes_eq(a : Array[Int], b : Array[Int]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i = 0; i < a.length(); i = i + 1 {
    if a.unsafe_get(i) != b.unsafe_get(i) {
      return false
    }
  }
  true
}

///|
fn sigmoid_f64(x : Double) -> Double {
  if x >= 0.0 {
    1.0 / (1.0 + @math.exp(-x))
  } else {
    let e = @math.exp(x)
    e / (1.0 + e)
  }
}

///|
fn axis_outer_inner(shape : Array[Int], axis : Int) -> (Int, Int, Int) {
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
/// Reduces a broadcast gradient tensor `grad` back to `target_shape` by summing over
/// prepended axes and axes of size 1.
pub fn unbroadcast(
  grad : @tensor.Tensor,
  target_shape : Array[Int],
) -> @tensor.Tensor raise @numeric.NumericError {
  if shapes_eq(grad.shape, target_shape) {
    return grad
  }
  let nt = target_shape.length()
  if nt == 0 {
    return @tensor.Tensor::new([], [grad.sum()])
  }
  let mut cur = grad
  while cur.ndim() > nt {
    cur = cur.sum_axis(0)
  }
  for d = 0; d < nt; d = d + 1 {
    if target_shape[d] == 1 && cur.shape[d] > 1 {
      cur = cur.sum_axis(d, keepdims=true)
    }
  }
  cur
}

///|
fn swap_last_two(t : @tensor.Tensor) -> @tensor.Tensor raise @numeric.NumericError {
  let nd = t.ndim()
  let perm = Array::makei(nd, fn(i) {
    if i == nd - 2 {
      nd - 1
    } else if i == nd - 1 {
      nd - 2
    } else {
      i
    }
  })
  t.transpose(axes=perm)
}

///|
fn accum_grad(
  grads : Array[@tensor.Tensor?],
  nodes : Array[TensorNode],
  idx : Int,
  dg : @tensor.Tensor,
) -> Unit {
  if idx < 0 || !nodes[idx].requires_grad {
    return
  }
  match grads[idx] {
    None => grads[idx] = Some(dg)
    Some(prev) => {
      let pd = prev.data
      let dd = dg.data
      let n = pd.length()
      for k = 0; k < n; k = k + 1 {
        pd.unsafe_set(k, pd.unsafe_get(k) + dd.unsafe_get(k))
      }
    }
  }
}

///|
/// Accumulates a borrowed gradient `dg` (which may still be referenced by another slot)
/// into `grads[idx]`, adding in-place if a slot already exists and cloning only if `None`.
fn accum_grad_borrowed(
  grads : Array[@tensor.Tensor?],
  nodes : Array[TensorNode],
  idx : Int,
  dg : @tensor.Tensor,
) -> Unit {
  if idx < 0 || !nodes[idx].requires_grad {
    return
  }
  match grads[idx] {
    None => grads[idx] = Some(clone_tensor(dg))
    Some(prev) => {
      let pd = prev.data
      let dd = dg.data
      let n = pd.length()
      for k = 0; k < n; k = k + 1 {
        pd.unsafe_set(k, pd.unsafe_get(k) + dd.unsafe_get(k))
      }
    }
  }
}

///|
fn expand_axis_grad(
  g : @tensor.Tensor,
  target_shape : Array[Int],
  axis : Int,
  scale : Double,
) -> @tensor.Tensor raise @numeric.NumericError {
  let out = @tensor.Tensor::zeros(target_shape)
  let od = out.data
  if od.length() == 0 {
    return out
  }
  let gd = g.data
  let (outer, ax_len, inner) = axis_outer_inner(target_shape, axis)
  if inner == 1 {
    if scale == 1.0 {
      for o = 0; o < outer; o = o + 1 {
        let gv = gd.unsafe_get(o)
        let base = o * ax_len
        for a = 0; a < ax_len; a = a + 1 {
          od.unsafe_set(base + a, gv)
        }
      }
    } else {
      for o = 0; o < outer; o = o + 1 {
        let gv = gd.unsafe_get(o) * scale
        let base = o * ax_len
        for a = 0; a < ax_len; a = a + 1 {
          od.unsafe_set(base + a, gv)
        }
      }
    }
  } else {
    let outer_stride = ax_len * inner
    if scale == 1.0 {
      for o = 0; o < outer; o = o + 1 {
        let g_base = o * inner
        let d_outer = o * outer_stride
        for a = 0; a < ax_len; a = a + 1 {
          let d_base = d_outer + a * inner
          for j = 0; j < inner; j = j + 1 {
            od.unsafe_set(d_base + j, gd.unsafe_get(g_base + j))
          }
        }
      }
    } else {
      for o = 0; o < outer; o = o + 1 {
        let g_base = o * inner
        let d_outer = o * outer_stride
        for a = 0; a < ax_len; a = a + 1 {
          let d_base = d_outer + a * inner
          for j = 0; j < inner; j = j + 1 {
            od.unsafe_set(d_base + j, gd.unsafe_get(g_base + j) * scale)
          }
        }
      }
    }
  }
  out
}

///|
fn TensorTape::check_var(
  self : TensorTape,
  v : TensorVar,
) -> Unit raise @numeric.NumericError {
  if v.tape_id != self.tape_id {
    raise @numeric.InvalidInput(
      "TensorTape: TensorVar belongs to a different TensorTape",
    )
  }
  if v.id < 0 || v.id >= self.nodes.length() {
    raise @numeric.BoundsError("TensorTape: invalid TensorVar id")
  }
}

///|
fn TensorTape::assert_var(self : TensorTape, v : TensorVar) -> Unit {
  if v.tape_id != self.tape_id {
    abort("TensorTape: TensorVar belongs to a different TensorTape")
  }
  if v.id < 0 || v.id >= self.nodes.length() {
    abort("TensorTape: invalid TensorVar id")
  }
}

///|
pub fn TensorTape::add(
  self : TensorTape,
  a : TensorVar,
  b : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  self.check_var(b)
  let v = a.value.add(b.value)
  let rg = self.nodes[a.id].requires_grad || self.nodes[b.id].requires_grad
  self.push_node(Add(a.id, b.id), v, rg)
}

///|
pub fn TensorTape::sub(
  self : TensorTape,
  a : TensorVar,
  b : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  self.check_var(b)
  let v = a.value.sub(b.value)
  let rg = self.nodes[a.id].requires_grad || self.nodes[b.id].requires_grad
  self.push_node(Sub(a.id, b.id), v, rg)
}

///|
pub fn TensorTape::mul(
  self : TensorTape,
  a : TensorVar,
  b : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  self.check_var(b)
  let v = a.value.mul(b.value)
  let rg = self.nodes[a.id].requires_grad || self.nodes[b.id].requires_grad
  self.push_node(Mul(a.id, b.id), v, rg)
}

///|
pub fn TensorTape::div(
  self : TensorTape,
  a : TensorVar,
  b : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  self.check_var(b)
  let v = a.value.div(b.value)
  let rg = self.nodes[a.id].requires_grad || self.nodes[b.id].requires_grad
  self.push_node(Div(a.id, b.id), v, rg)
}

///|
pub fn TensorTape::neg(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, -src.unsafe_get(k))
  }
  self.push_node(Neg(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::scale(
  self : TensorTape,
  a : TensorVar,
  c : Double,
) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, src.unsafe_get(k) * c)
  }
  self.push_node(Scale(a.id, c), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::matmul(
  self : TensorTape,
  a : TensorVar,
  b : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  self.check_var(b)
  let v = @tensor.matmul(a.value, b.value)
  let rg = self.nodes[a.id].requires_grad || self.nodes[b.id].requires_grad
  self.push_node(MatMul(a.id, b.id), v, rg)
}

///|
pub fn TensorTape::transpose(
  self : TensorTape,
  a : TensorVar,
  axes? : Array[Int],
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let nd = a.value.ndim()
  let perm = match axes {
    Some(p) => p.copy()
    None => Array::makei(nd, fn(i) { nd - 1 - i })
  }
  let v = a.value.transpose(axes=perm)
  let inv_perm = Array::make(nd, 0)
  for i = 0; i < nd; i = i + 1 {
    inv_perm[perm[i]] = i
  }
  self.push_node(Transpose(a.id, inv_perm), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::reshape(
  self : TensorTape,
  a : TensorVar,
  new_shape : Array[Int],
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = a.value.reshape(new_shape)
  self.push_node(
    Reshape(a.id, a.value.shape.copy()),
    v,
    self.nodes[a.id].requires_grad,
  )
}

///|
pub fn TensorTape::sum(
  self : TensorTape,
  a : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = @tensor.Tensor::new([], [a.value.sum()])
  self.push_node(SumAll(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::sum_axis(
  self : TensorTape,
  a : TensorVar,
  axis : Int,
  keepdims? : Bool = false,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = a.value.sum_axis(axis, keepdims~)
  self.push_node(SumAxis(a.id, axis, keepdims), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::mean(
  self : TensorTape,
  a : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = @tensor.Tensor::new([], [a.value.mean()])
  self.push_node(MeanAll(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::mean_axis(
  self : TensorTape,
  a : TensorVar,
  axis : Int,
  keepdims? : Bool = false,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = a.value.mean_axis(axis, keepdims~)
  self.push_node(
    MeanAxis(a.id, axis, keepdims),
    v,
    self.nodes[a.id].requires_grad,
  )
}

///|
pub fn TensorTape::exp(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, @math.exp(src.unsafe_get(k)))
  }
  self.push_node(Exp(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::ln(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, @math.ln(src.unsafe_get(k)))
  }
  self.push_node(Ln(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::sqrt(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, src.unsafe_get(k).sqrt())
  }
  self.push_node(Sqrt(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::pow_const(
  self : TensorTape,
  a : TensorVar,
  p : Double,
) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, @math.pow(src.unsafe_get(k), p))
  }
  self.push_node(PowConst(a.id, p), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::sin(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, @math.sin(src.unsafe_get(k)))
  }
  self.push_node(Sin(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::cos(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = zeros_like(a.value)
  let src = a.value.data
  let dst = v.data
  let n = src.length()
  for k = 0; k < n; k = k + 1 {
    dst.unsafe_set(k, @math.cos(src.unsafe_get(k)))
  }
  self.push_node(Cos(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::tanh(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = a.value.tanh()
  self.push_node(Tanh(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::relu(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = a.value.relu()
  self.push_node(Relu(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::leaky_relu(
  self : TensorTape,
  a : TensorVar,
  alpha? : Double = 0.01,
) -> TensorVar {
  self.assert_var(a)
  let v = a.value.leaky_relu(alpha~)
  self.push_node(LeakyRelu(a.id, alpha), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::sigmoid(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = a.value.sigmoid()
  self.push_node(Sigmoid(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::softplus(
  self : TensorTape,
  a : TensorVar,
  beta? : Double = 1.0,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = a.value.softplus(beta~)
  self.push_node(Softplus(a.id, beta), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::gelu(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = a.value.gelu()
  self.push_node(Gelu(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::silu(self : TensorTape, a : TensorVar) -> TensorVar {
  self.assert_var(a)
  let v = a.value.silu()
  self.push_node(Silu(a.id), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::softmax(
  self : TensorTape,
  a : TensorVar,
  axis : Int,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = a.value.softmax(axis)
  self.push_node(Softmax(a.id, axis), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::log_softmax(
  self : TensorTape,
  a : TensorVar,
  axis : Int,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let v = a.value.log_softmax(axis)
  self.push_node(LogSoftmax(a.id, axis), v, self.nodes[a.id].requires_grad)
}

///|
pub fn TensorTape::layer_norm(
  self : TensorTape,
  a : TensorVar,
  axis : Int,
  eps? : Double = 1.0e-5,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(a)
  let x = a.value
  let nd = x.shape.length()
  if axis < 0 || axis >= nd {
    raise @numeric.OutOfRange("Tensor::layer_norm: axis \{axis} out of range")
  }
  let ax_len = x.shape[axis]
  if ax_len == 0 {
    raise @numeric.InvalidDimension("Tensor::layer_norm: empty axis")
  }
  if eps < 0.0 || eps.is_nan() {
    raise @numeric.InvalidInput("Tensor::layer_norm: eps must be non-negative")
  }
  let v = @tensor.Tensor::zeros(x.shape)
  let total = x.size()
  if total == 0 {
    return self.push_node(
      LayerNorm(a.id, axis, FixedArray::make(0, 0.0)),
      v,
      self.nodes[a.id].requires_grad,
    )
  }
  let (outer, _, inner) = axis_outer_inner(x.shape, axis)
  let inv_d = 1.0 / ax_len.to_double()
  let src = x.data
  let dst = v.data
  let inv_stds = FixedArray::make(outer * inner, 0.0)
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut sum = 0.0
      for k = 0; k < ax_len; k = k + 1 {
        sum += src.unsafe_get(base + k)
      }
      let mu = sum * inv_d
      let mut var_sum = 0.0
      for k = 0; k < ax_len; k = k + 1 {
        let d = src.unsafe_get(base + k) - mu
        var_sum += d * d
      }
      let inv_std = 1.0 / (var_sum * inv_d + eps).sqrt()
      inv_stds.unsafe_set(o, inv_std)
      for k = 0; k < ax_len; k = k + 1 {
        dst.unsafe_set(base + k, (src.unsafe_get(base + k) - mu) * inv_std)
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let mean_buf = FixedArray::make(inner, 0.0)
    let var_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      let is_base = o * inner
      for j = 0; j < inner; j = j + 1 {
        mean_buf.unsafe_set(j, 0.0)
        var_buf.unsafe_set(j, 0.0)
      }
      for k = 0; k < ax_len; k = k + 1 {
        let off = base_outer + k * inner
        for j = 0; j < inner; j = j + 1 {
          mean_buf.unsafe_set(j, mean_buf.unsafe_get(j) + src.unsafe_get(off + j))
        }
      }
      for j = 0; j < inner; j = j + 1 {
        mean_buf.unsafe_set(j, mean_buf.unsafe_get(j) * inv_d)
      }
      for k = 0; k < ax_len; k = k + 1 {
        let off = base_outer + k * inner
        for j = 0; j < inner; j = j + 1 {
          let d = src.unsafe_get(off + j) - mean_buf.unsafe_get(j)
          var_buf.unsafe_set(j, var_buf.unsafe_get(j) + d * d)
        }
      }
      for j = 0; j < inner; j = j + 1 {
        let inv_std = 1.0 / (var_buf.unsafe_get(j) * inv_d + eps).sqrt()
        var_buf.unsafe_set(j, inv_std)
        inv_stds.unsafe_set(is_base + j, inv_std)
      }
      for k = 0; k < ax_len; k = k + 1 {
        let off = base_outer + k * inner
        for j = 0; j < inner; j = j + 1 {
          dst.unsafe_set(
            off + j,
            (src.unsafe_get(off + j) - mean_buf.unsafe_get(j)) *
            var_buf.unsafe_get(j),
          )
        }
      }
    }
  }
  self.push_node(
    LayerNorm(a.id, axis, inv_stds),
    v,
    self.nodes[a.id].requires_grad,
  )
}

///|
pub fn TensorTape::conv1d(
  self : TensorTape,
  input : TensorVar,
  weight : TensorVar,
  bias? : TensorVar,
  stride? : Int = 1,
  padding? : Int = 0,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(input)
  self.check_var(weight)
  let (v, b_id, b_rg) = match bias {
    Some(b) => {
      self.check_var(b)
      (
        @tensor.conv1d(input.value, weight.value, bias=b.value, stride~, padding~),
        b.id,
        self.nodes[b.id].requires_grad,
      )
    }
    None =>
      (@tensor.conv1d(input.value, weight.value, stride~, padding~), -1, false)
  }
  let rg = self.nodes[input.id].requires_grad ||
    self.nodes[weight.id].requires_grad ||
    b_rg
  self.push_node(Conv1d(input.id, weight.id, b_id, stride, padding), v, rg)
}

///|
pub fn TensorTape::conv2d(
  self : TensorTape,
  input : TensorVar,
  weight : TensorVar,
  bias? : TensorVar,
  stride? : Int = 1,
  padding? : Int = 0,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(input)
  self.check_var(weight)
  let (v, b_id, b_rg) = match bias {
    Some(b) => {
      self.check_var(b)
      (
        @tensor.conv2d(input.value, weight.value, bias=b.value, stride~, padding~),
        b.id,
        self.nodes[b.id].requires_grad,
      )
    }
    None =>
      (@tensor.conv2d(input.value, weight.value, stride~, padding~), -1, false)
  }
  let rg = self.nodes[input.id].requires_grad ||
    self.nodes[weight.id].requires_grad ||
    b_rg
  self.push_node(Conv2d(input.id, weight.id, b_id, stride, padding), v, rg)
}

///|
pub fn TensorTape::max_pool2d(
  self : TensorTape,
  input : TensorVar,
  kernel_size : Int,
  stride? : Int,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(input)
  let x = input.value
  if x.shape.length() != 4 {
    raise @numeric.InvalidDimension("max_pool2d: input must be 4D [N, C, H, W]")
  }
  if kernel_size <= 0 {
    raise @numeric.InvalidInput("max_pool2d: kernel_size must be positive")
  }
  let s = match stride {
    Some(val) => val
    None => kernel_size
  }
  if s <= 0 {
    raise @numeric.InvalidInput("max_pool2d: stride must be positive")
  }
  let n_batch = x.shape[0]
  let c = x.shape[1]
  let h = x.shape[2]
  let w = x.shape[3]
  if h < kernel_size || w < kernel_size {
    raise @numeric.InvalidDimension(
      "max_pool2d: spatial dims (\{h}, \{w}) < kernel_size \{kernel_size}",
    )
  }
  let h_out = (h - kernel_size) / s + 1
  let w_out = (w - kernel_size) / s + 1
  let v = @tensor.Tensor::zeros([n_batch, c, h_out, w_out])
  let total = v.size()
  let argmax = FixedArray::make(total, 0)
  if total > 0 {
    let src = x.data
    let dst = v.data
    let nc = n_batch * c
    let hw_in = h * w
    let hw_out = h_out * w_out
    for p = 0; p < nc; p = p + 1 {
      let in_base = p * hw_in
      let out_base = p * hw_out
      for oh = 0; oh < h_out; oh = oh + 1 {
        let ih0 = oh * s
        let out_row = out_base + oh * w_out
        for ow = 0; ow < w_out; ow = ow + 1 {
          let iw0 = ow * s
          let mut best_idx = in_base + ih0 * w + iw0
          let mut best_val = src.unsafe_get(best_idx)
          for kh = 0; kh < kernel_size; kh = kh + 1 {
            let row = in_base + (ih0 + kh) * w + iw0
            for kw = 0; kw < kernel_size; kw = kw + 1 {
              let idx = row + kw
              let val = src.unsafe_get(idx)
              if val > best_val || val.is_nan() {
                best_val = val
                best_idx = idx
              }
            }
          }
          dst.unsafe_set(out_row + ow, best_val)
          argmax.unsafe_set(out_row + ow, best_idx)
        }
      }
    }
  }
  self.push_node(MaxPool2d(input.id, argmax), v, self.nodes[input.id].requires_grad)
}

///|
pub fn TensorTape::avg_pool2d(
  self : TensorTape,
  input : TensorVar,
  kernel_size : Int,
  stride? : Int,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(input)
  let v = @tensor.avg_pool2d(input.value, kernel_size, stride?)
  let s = match stride {
    Some(val) => val
    None => kernel_size
  }
  self.push_node(
    AvgPool2d(input.id, kernel_size, s),
    v,
    self.nodes[input.id].requires_grad,
  )
}

///|
pub fn TensorTape::mse_loss(
  self : TensorTape,
  pred : TensorVar,
  target : TensorVar,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(pred)
  self.check_var(target)
  let l = @tensor.mse_loss(pred.value, target.value)
  let v = @tensor.Tensor::new([], [l])
  let rg = self.nodes[pred.id].requires_grad || self.nodes[target.id].requires_grad
  self.push_node(MseLoss(pred.id, target.id), v, rg)
}

///|
pub fn TensorTape::huber_loss(
  self : TensorTape,
  pred : TensorVar,
  target : TensorVar,
  delta? : Double = 1.0,
) -> TensorVar raise @numeric.NumericError {
  self.check_var(pred)
  self.check_var(target)
  let l = @tensor.huber_loss(pred.value, target.value, delta~)
  let v = @tensor.Tensor::new([], [l])
  let rg = self.nodes[pred.id].requires_grad || self.nodes[target.id].requires_grad
  self.push_node(HuberLoss(pred.id, target.id, delta), v, rg)
}

///|
pub fn TensorTape::cross_entropy_loss(
  self : TensorTape,
  logits : TensorVar,
  targets : Array[Int],
) -> TensorVar raise @numeric.NumericError {
  self.check_var(logits)
  let l = @tensor.cross_entropy_loss(logits.value, targets)
  let v = @tensor.Tensor::new([], [l])
  self.push_node(
    CrossEntropyLoss(logits.id, targets.copy()),
    v,
    self.nodes[logits.id].requires_grad,
  )
}

///|
fn softmax_vjp(
  g : @tensor.Tensor,
  y : @tensor.Tensor,
  axis : Int,
) -> @tensor.Tensor raise @numeric.NumericError {
  let out_t = @tensor.Tensor::zeros(y.shape)
  let total = y.size()
  if total == 0 {
    return out_t
  }
  let out = out_t.data
  let (outer, ax_len, inner) = axis_outer_inner(y.shape, axis)
  let gd = g.data
  let yd = y.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut dot = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        dot += gd.unsafe_get(base + a) * yd.unsafe_get(base + a)
      }
      for a = 0; a < ax_len; a = a + 1 {
        out.unsafe_set(
          base + a,
          yd.unsafe_get(base + a) * (gd.unsafe_get(base + a) - dot),
        )
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let dot_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      for j = 0; j < inner; j = j + 1 {
        dot_buf.unsafe_set(j, 0.0)
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          dot_buf.unsafe_set(
            j,
            dot_buf.unsafe_get(j) + gd.unsafe_get(off + j) * yd.unsafe_get(off + j),
          )
        }
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(
            off + j,
            yd.unsafe_get(off + j) * (gd.unsafe_get(off + j) - dot_buf.unsafe_get(j)),
          )
        }
      }
    }
  }
  out_t
}

///|
fn log_softmax_vjp(
  g : @tensor.Tensor,
  y : @tensor.Tensor,
  axis : Int,
) -> @tensor.Tensor raise @numeric.NumericError {
  let out_t = @tensor.Tensor::zeros(y.shape)
  let total = y.size()
  if total == 0 {
    return out_t
  }
  let out = out_t.data
  let (outer, ax_len, inner) = axis_outer_inner(y.shape, axis)
  let gd = g.data
  let yd = y.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let mut sum_g = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        sum_g += gd.unsafe_get(base + a)
      }
      for a = 0; a < ax_len; a = a + 1 {
        out.unsafe_set(
          base + a,
          gd.unsafe_get(base + a) - @math.exp(yd.unsafe_get(base + a)) * sum_g,
        )
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let sum_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      for j = 0; j < inner; j = j + 1 {
        sum_buf.unsafe_set(j, 0.0)
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          sum_buf.unsafe_set(j, sum_buf.unsafe_get(j) + gd.unsafe_get(off + j))
        }
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(
            off + j,
            gd.unsafe_get(off + j) -
              @math.exp(yd.unsafe_get(off + j)) * sum_buf.unsafe_get(j),
          )
        }
      }
    }
  }
  out_t
}

///|
fn layer_norm_vjp(
  g : @tensor.Tensor,
  y : @tensor.Tensor,
  axis : Int,
  inv_stds : FixedArray[Double],
) -> @tensor.Tensor raise @numeric.NumericError {
  let out_t = @tensor.Tensor::zeros(y.shape)
  let total = y.size()
  if total == 0 {
    return out_t
  }
  let out = out_t.data
  let (outer, ax_len, inner) = axis_outer_inner(y.shape, axis)
  let inv_d = 1.0 / ax_len.to_double()
  let yd = y.data
  let gd = g.data
  if inner == 1 {
    for o = 0; o < outer; o = o + 1 {
      let base = o * ax_len
      let inv_std = inv_stds.unsafe_get(o)
      let mut sum_g = 0.0
      let mut sum_gy = 0.0
      for a = 0; a < ax_len; a = a + 1 {
        let gv = gd.unsafe_get(base + a)
        sum_g += gv
        sum_gy += gv * yd.unsafe_get(base + a)
      }
      let mean_g = sum_g * inv_d
      let mean_gy = sum_gy * inv_d
      for a = 0; a < ax_len; a = a + 1 {
        out.unsafe_set(
          base + a,
          inv_std * (gd.unsafe_get(base + a) - mean_g - yd.unsafe_get(base + a) * mean_gy),
        )
      }
    }
  } else {
    let outer_stride = ax_len * inner
    let mean_g_buf = FixedArray::make(inner, 0.0)
    let mean_gy_buf = FixedArray::make(inner, 0.0)
    for o = 0; o < outer; o = o + 1 {
      let base_outer = o * outer_stride
      let is_base = o * inner
      for j = 0; j < inner; j = j + 1 {
        mean_g_buf.unsafe_set(j, 0.0)
        mean_gy_buf.unsafe_set(j, 0.0)
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          let gv = gd.unsafe_get(off + j)
          mean_g_buf.unsafe_set(j, mean_g_buf.unsafe_get(j) + gv)
          mean_gy_buf.unsafe_set(
            j,
            mean_gy_buf.unsafe_get(j) + gv * yd.unsafe_get(off + j),
          )
        }
      }
      for j = 0; j < inner; j = j + 1 {
        mean_g_buf.unsafe_set(j, mean_g_buf.unsafe_get(j) * inv_d)
        mean_gy_buf.unsafe_set(j, mean_gy_buf.unsafe_get(j) * inv_d)
      }
      for a = 0; a < ax_len; a = a + 1 {
        let off = base_outer + a * inner
        for j = 0; j < inner; j = j + 1 {
          out.unsafe_set(
            off + j,
            inv_stds.unsafe_get(is_base + j) *
              (gd.unsafe_get(off + j) -
                mean_g_buf.unsafe_get(j) -
                yd.unsafe_get(off + j) * mean_gy_buf.unsafe_get(j)),
          )
        }
      }
    }
  }
  out_t
}

///|
fn conv1d_vjp(
  g : @tensor.Tensor,
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  stride : Int,
  padding : Int,
  need_in : Bool,
  need_w : Bool,
  need_b : Bool,
) -> (@tensor.Tensor?, @tensor.Tensor?, @tensor.Tensor?) raise @numeric.NumericError {
  let n_batch = input.shape[0]
  let c_in = input.shape[1]
  let l_in = input.shape[2]
  let c_out = weight.shape[0]
  let k = weight.shape[2]
  let l_out = g.shape[2]
  let ck = c_in * k
  let in_batch_stride = c_in * l_in
  let out_batch_stride = c_out * l_out
  let gd = g.data
  let in_data = input.data
  let w_data = weight.data

  let db_opt = if need_b {
    let db_t = @tensor.Tensor::zeros([c_out])
    let db = db_t.data
    for n = 0; n < n_batch; n = n + 1 {
      let n_off = n * out_batch_stride
      for oc = 0; oc < c_out; oc = oc + 1 {
        let oc_off = n_off + oc * l_out
        let mut s = db.unsafe_get(oc)
        for o = 0; o < l_out; o = o + 1 {
          s += gd.unsafe_get(oc_off + o)
        }
        db.unsafe_set(oc, s)
      }
    }
    Some(db_t)
  } else {
    None
  }

  let dw_opt = if need_w {
    let dw_t = @tensor.Tensor::zeros(weight.shape)
    let dw = dw_t.data
    if n_batch > 0 && ck > 0 && l_out > 0 && c_out > 0 {
      let g_n = if n_batch == 1 { gd } else { FixedArray::make(out_batch_stride, 0.0) }
      let col_t = FixedArray::make(l_out * ck, 0.0)
      for n = 0; n < n_batch; n = n + 1 {
        if n_batch > 1 {
          let g_off = n * out_batch_stride
          for i = 0; i < out_batch_stride; i = i + 1 {
            g_n.unsafe_set(i, gd.unsafe_get(g_off + i))
          }
        }
        let in_n = n * in_batch_stride
        for o = 0; o < l_out; o = o + 1 {
          let row_off = o * ck
          let base_pos = o * stride - padding
          for c = 0; c < c_in; c = c + 1 {
            let in_nc = in_n + c * l_in
            let c_off = row_off + c * k
            for ki = 0; ki < k; ki = ki + 1 {
              let idx = base_pos + ki
              let v = if idx >= 0 && idx < l_in {
                in_data.unsafe_get(in_nc + idx)
              } else {
                0.0
              }
              col_t.unsafe_set(c_off + ki, v)
            }
          }
        }
        @matrix.dgemm_raw(c_out, ck, l_out, 1.0, g_n, col_t, 1.0, dw)
      }
    }
    Some(dw_t)
  } else {
    None
  }

  let din_opt = if need_in {
    let din_t = @tensor.Tensor::zeros(input.shape)
    let din = din_t.data
    if n_batch > 0 && ck > 0 && l_out > 0 && c_out > 0 {
      // w_t: [ck, c_out]
      let w_t = FixedArray::make(ck * c_out, 0.0)
      for oc = 0; oc < c_out; oc = oc + 1 {
        let w_row = oc * ck
        for p = 0; p < ck; p = p + 1 {
          w_t.unsafe_set(p * c_out + oc, w_data.unsafe_get(w_row + p))
        }
      }
      let g_n = if n_batch == 1 { gd } else { FixedArray::make(out_batch_stride, 0.0) }
      let dcol = FixedArray::make(ck * l_out, 0.0)
      for n = 0; n < n_batch; n = n + 1 {
        if n_batch > 1 {
          let g_off = n * out_batch_stride
          for i = 0; i < out_batch_stride; i = i + 1 {
            g_n.unsafe_set(i, gd.unsafe_get(g_off + i))
          }
        }
        @matrix.dgemm_raw(ck, l_out, c_out, 1.0, w_t, g_n, 0.0, dcol)
        let din_n = n * in_batch_stride
        for c = 0; c < c_in; c = c + 1 {
          let din_nc = din_n + c * l_in
          for ki = 0; ki < k; ki = ki + 1 {
            let row_off = (c * k + ki) * l_out
            for o = 0; o < l_out; o = o + 1 {
              let idx = o * stride - padding + ki
              if idx >= 0 && idx < l_in {
                let pos = din_nc + idx
                din.unsafe_set(pos, din.unsafe_get(pos) + dcol.unsafe_get(row_off + o))
              }
            }
          }
        }
      }
    }
    Some(din_t)
  } else {
    None
  }

  (din_opt, dw_opt, db_opt)
}

///|
fn conv2d_vjp(
  g : @tensor.Tensor,
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  stride : Int,
  padding : Int,
  need_in : Bool,
  need_w : Bool,
  need_b : Bool,
) -> (@tensor.Tensor?, @tensor.Tensor?, @tensor.Tensor?) raise @numeric.NumericError {
  let n_batch = input.shape[0]
  let c_in = input.shape[1]
  let h_in = input.shape[2]
  let w_in = input.shape[3]
  let c_out = weight.shape[0]
  let kh = weight.shape[2]
  let kw = weight.shape[3]
  let h_out = g.shape[2]
  let w_out = g.shape[3]
  let hw_in = h_in * w_in
  let hw_out = h_out * w_out
  let k_area = kh * kw
  let ckk = c_in * k_area
  let in_batch_stride = c_in * hw_in
  let out_batch_stride = c_out * hw_out
  let gd = g.data
  let in_data = input.data
  let w_data = weight.data

  let db_opt = if need_b {
    let db_t = @tensor.Tensor::zeros([c_out])
    let db = db_t.data
    for n = 0; n < n_batch; n = n + 1 {
      let n_off = n * out_batch_stride
      for oc = 0; oc < c_out; oc = oc + 1 {
        let oc_off = n_off + oc * hw_out
        let mut s = db.unsafe_get(oc)
        for p = 0; p < hw_out; p = p + 1 {
          s += gd.unsafe_get(oc_off + p)
        }
        db.unsafe_set(oc, s)
      }
    }
    Some(db_t)
  } else {
    None
  }

  let dw_opt = if need_w {
    let dw_t = @tensor.Tensor::zeros(weight.shape)
    let dw = dw_t.data
    if n_batch > 0 && ckk > 0 && hw_out > 0 && c_out > 0 {
      let g_n = if n_batch == 1 { gd } else { FixedArray::make(out_batch_stride, 0.0) }
      let col_t = FixedArray::make(hw_out * ckk, 0.0)
      for n = 0; n < n_batch; n = n + 1 {
        if n_batch > 1 {
          let g_off = n * out_batch_stride
          for i = 0; i < out_batch_stride; i = i + 1 {
            g_n.unsafe_set(i, gd.unsafe_get(g_off + i))
          }
        }
        let in_n = n * in_batch_stride
        for oh = 0; oh < h_out; oh = oh + 1 {
          let ih0 = oh * stride - padding
          for ow = 0; ow < w_out; ow = ow + 1 {
            let iw0 = ow * stride - padding
            let row_off = (oh * w_out + ow) * ckk
            for c = 0; c < c_in; c = c + 1 {
              let in_nc = in_n + c * hw_in
              let c_off = row_off + c * k_area
              for r = 0; r < kh; r = r + 1 {
                let ih = ih0 + r
                let r_off = c_off + r * kw
                if ih >= 0 && ih < h_in {
                  let in_row = in_nc + ih * w_in
                  for s = 0; s < kw; s = s + 1 {
                    let iw = iw0 + s
                    let v = if iw >= 0 && iw < w_in {
                      in_data.unsafe_get(in_row + iw)
                    } else {
                      0.0
                    }
                    col_t.unsafe_set(r_off + s, v)
                  }
                } else {
                  for s = 0; s < kw; s = s + 1 {
                    col_t.unsafe_set(r_off + s, 0.0)
                  }
                }
              }
            }
          }
        }
        @matrix.dgemm_raw(c_out, ckk, hw_out, 1.0, g_n, col_t, 1.0, dw)
      }
    }
    Some(dw_t)
  } else {
    None
  }

  let din_opt = if need_in {
    let din_t = @tensor.Tensor::zeros(input.shape)
    let din = din_t.data
    if n_batch > 0 && ckk > 0 && hw_out > 0 && c_out > 0 {
      let w_t = FixedArray::make(ckk * c_out, 0.0)
      for oc = 0; oc < c_out; oc = oc + 1 {
        let w_row = oc * ckk
        for p = 0; p < ckk; p = p + 1 {
          w_t.unsafe_set(p * c_out + oc, w_data.unsafe_get(w_row + p))
        }
      }
      let g_n = if n_batch == 1 { gd } else { FixedArray::make(out_batch_stride, 0.0) }
      let dcol = FixedArray::make(ckk * hw_out, 0.0)
      for n = 0; n < n_batch; n = n + 1 {
        if n_batch > 1 {
          let g_off = n * out_batch_stride
          for i = 0; i < out_batch_stride; i = i + 1 {
            g_n.unsafe_set(i, gd.unsafe_get(g_off + i))
          }
        }
        @matrix.dgemm_raw(ckk, hw_out, c_out, 1.0, w_t, g_n, 0.0, dcol)
        let din_n = n * in_batch_stride
        for c = 0; c < c_in; c = c + 1 {
          let din_nc = din_n + c * hw_in
          let c_row_base = c * k_area
          for r = 0; r < kh; r = r + 1 {
            for s = 0; s < kw; s = s + 1 {
              let row_off = (c_row_base + r * kw + s) * hw_out
              for oh = 0; oh < h_out; oh = oh + 1 {
                let ih = oh * stride - padding + r
                if ih >= 0 && ih < h_in {
                  let din_row = din_nc + ih * w_in
                  let oh_off = row_off + oh * w_out
                  for ow = 0; ow < w_out; ow = ow + 1 {
                    let iw = ow * stride - padding + s
                    if iw >= 0 && iw < w_in {
                      let pos = din_row + iw
                      din.unsafe_set(
                        pos,
                        din.unsafe_get(pos) + dcol.unsafe_get(oh_off + ow),
                      )
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    Some(din_t)
  } else {
    None
  }

  (din_opt, dw_opt, db_opt)
}

///|
/// Core reverse-mode backpropagation engine. When `keep_all` is `false`, non-leaf
/// gradient slots are popped as they are consumed so `g` can be moved zero-copy into
/// predecessors and intermediate tensors can be reclaimed immediately.
fn TensorTape::backward_core(
  self : TensorTape,
  loss : TensorVar,
  keep_all : Bool,
) -> Array[@tensor.Tensor?] raise @numeric.NumericError {
  if loss.tape_id != self.tape_id {
    raise @numeric.InvalidInput(
      "TensorTape::backward: TensorVar belongs to a different TensorTape",
    )
  }
  let n_nodes = self.nodes.length()
  if loss.id < 0 || loss.id >= n_nodes {
    raise @numeric.BoundsError("TensorTape::backward: invalid TensorVar id")
  }
  if loss.value.size() != 1 {
    raise @numeric.InvalidDimension(
      "TensorTape::backward: loss must be a scalar (size 1), got size \{loss.value.size()}",
    )
  }
  let grads : Array[@tensor.Tensor?] = Array::make(n_nodes, None)
  grads[loss.id] = Some(@tensor.Tensor::ones(loss.value.shape))
  for i = loss.id; i >= 0; i = i - 1 {
    let node = self.nodes[i]
    if !node.requires_grad {
      continue
    }
    let g = match grads[i] {
      Some(t) => t
      None => continue
    }
    match node.op {
      Leaf => ()
      _ => {
        if !keep_all {
          grads[i] = None
        }
        match node.op {
          Leaf => ()
          Add(a_id, b_id) => {
            let a_rg = self.nodes[a_id].requires_grad
            let b_rg = self.nodes[b_id].requires_grad
            if b_rg {
              let bv = self.nodes[b_id].value
              if shapes_eq(g.shape, bv.shape) {
                if keep_all || a_rg {
                  accum_grad_borrowed(grads, self.nodes, b_id, g)
                } else {
                  accum_grad(grads, self.nodes, b_id, g)
                }
              } else {
                accum_grad(grads, self.nodes, b_id, unbroadcast(g, bv.shape))
              }
            }
            if a_rg {
              let av = self.nodes[a_id].value
              if shapes_eq(g.shape, av.shape) {
                if keep_all {
                  accum_grad_borrowed(grads, self.nodes, a_id, g)
                } else {
                  accum_grad(grads, self.nodes, a_id, g)
                }
              } else {
                accum_grad(grads, self.nodes, a_id, unbroadcast(g, av.shape))
              }
            }
          }
          Sub(a_id, b_id) => {
            let a_rg = self.nodes[a_id].requires_grad
            let b_rg = self.nodes[b_id].requires_grad
            if b_rg {
              let ng_t = @tensor.Tensor::zeros(g.shape)
              let gd = g.data
              let ngd = ng_t.data
              let n = gd.length()
              for k = 0; k < n; k = k + 1 {
                ngd.unsafe_set(k, -gd.unsafe_get(k))
              }
              accum_grad(
                grads,
                self.nodes,
                b_id,
                unbroadcast(ng_t, self.nodes[b_id].value.shape),
              )
            }
            if a_rg {
              let av = self.nodes[a_id].value
              if shapes_eq(g.shape, av.shape) {
                if keep_all {
                  accum_grad_borrowed(grads, self.nodes, a_id, g)
                } else {
                  accum_grad(grads, self.nodes, a_id, g)
                }
              } else {
                accum_grad(grads, self.nodes, a_id, unbroadcast(g, av.shape))
              }
            }
          }
          Mul(a_id, b_id) => {
            let av = self.nodes[a_id].value
            let bv = self.nodes[b_id].value
            if self.nodes[a_id].requires_grad {
              accum_grad(grads, self.nodes, a_id, unbroadcast(g.mul(bv), av.shape))
            }
            if self.nodes[b_id].requires_grad {
              accum_grad(grads, self.nodes, b_id, unbroadcast(g.mul(av), bv.shape))
            }
          }
          Div(a_id, b_id) => {
            let av = self.nodes[a_id].value
            let bv = self.nodes[b_id].value
            let a_rg = self.nodes[a_id].requires_grad
            let b_rg = self.nodes[b_id].requires_grad
            if a_rg {
              accum_grad(grads, self.nodes, a_id, unbroadcast(g.div(bv), av.shape))
            }
            if b_rg {
              if shapes_eq(g.shape, av.shape) && shapes_eq(g.shape, bv.shape) {
                let db_t = @tensor.Tensor::zeros(bv.shape)
                let dbd = db_t.data
                let gd = g.data
                let ad = av.data
                let bd = bv.data
                let n = dbd.length()
                for k = 0; k < n; k = k + 1 {
                  let bvk = bd.unsafe_get(k)
                  dbd.unsafe_set(
                    k,
                    -gd.unsafe_get(k) * ad.unsafe_get(k) / (bvk * bvk),
                  )
                }
                accum_grad(grads, self.nodes, b_id, db_t)
              } else {
                let b2 = bv.mul(bv)
                let num = g.mul(av)
                let nd = num.data
                let n = nd.length()
                for k = 0; k < n; k = k + 1 {
                  nd.unsafe_set(k, -nd.unsafe_get(k))
                }
                accum_grad(
                  grads,
                  self.nodes,
                  b_id,
                  unbroadcast(num.div(b2), bv.shape),
                )
              }
            }
          }
          Neg(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let gd = g.data
              let od = out_t.data
              let n = gd.length()
              for k = 0; k < n; k = k + 1 {
                od.unsafe_set(k, -gd.unsafe_get(k))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Scale(a_id, c) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let gd = g.data
              let od = out_t.data
              let n = gd.length()
              for k = 0; k < n; k = k + 1 {
                od.unsafe_set(k, gd.unsafe_get(k) * c)
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          MatMul(a_id, b_id) => {
            let av = self.nodes[a_id].value
            let bv = self.nodes[b_id].value
            if av.ndim() == 1 && bv.ndim() == 1 {
              let g0 = g.data.unsafe_get(0)
              if self.nodes[a_id].requires_grad {
                let da_t = @tensor.Tensor::zeros(bv.shape)
                let dad = da_t.data
                let bd = bv.data
                let n = dad.length()
                for k = 0; k < n; k = k + 1 {
                  dad.unsafe_set(k, bd.unsafe_get(k) * g0)
                }
                accum_grad(grads, self.nodes, a_id, da_t)
              }
              if self.nodes[b_id].requires_grad {
                let db_t = @tensor.Tensor::zeros(av.shape)
                let dbd = db_t.data
                let ad = av.data
                let n = dbd.length()
                for k = 0; k < n; k = k + 1 {
                  dbd.unsafe_set(k, ad.unsafe_get(k) * g0)
                }
                accum_grad(grads, self.nodes, b_id, db_t)
              }
            } else {
              if self.nodes[a_id].requires_grad {
                let bt = swap_last_two(bv)
                let da = unbroadcast(@tensor.matmul(g, bt), av.shape)
                accum_grad(grads, self.nodes, a_id, da)
              }
              if self.nodes[b_id].requires_grad {
                let at = swap_last_two(av)
                let db = unbroadcast(@tensor.matmul(at, g), bv.shape)
                accum_grad(grads, self.nodes, b_id, db)
              }
            }
          }
          Transpose(a_id, inv_perm) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(grads, self.nodes, a_id, g.transpose(axes=inv_perm))
            }
          Reshape(a_id, orig_shape) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(grads, self.nodes, a_id, g.reshape(orig_shape))
            }
          SumAll(a_id) =>
            if self.nodes[a_id].requires_grad {
              let g0 = g.data.unsafe_get(0)
              accum_grad(
                grads,
                self.nodes,
                a_id,
                @tensor.Tensor::full(self.nodes[a_id].value.shape, g0),
              )
            }
          SumAxis(a_id, axis, _keepdims) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(
                grads,
                self.nodes,
                a_id,
                expand_axis_grad(g, self.nodes[a_id].value.shape, axis, 1.0),
              )
            }
          MeanAll(a_id) =>
            if self.nodes[a_id].requires_grad {
              let av = self.nodes[a_id].value
              let s = g.data.unsafe_get(0) / av.size().to_double()
              accum_grad(grads, self.nodes, a_id, @tensor.Tensor::full(av.shape, s))
            }
          MeanAxis(a_id, axis, _keepdims) =>
            if self.nodes[a_id].requires_grad {
              let av = self.nodes[a_id].value
              let inv = 1.0 / av.shape[axis].to_double()
              accum_grad(
                grads,
                self.nodes,
                a_id,
                expand_axis_grad(g, av.shape, axis, inv),
              )
            }
          Exp(a_id) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(grads, self.nodes, a_id, g.mul(node.value))
            }
          Ln(a_id) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(grads, self.nodes, a_id, g.div(self.nodes[a_id].value))
            }
          Sqrt(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let yd = node.value.data
              for k = 0; k < n; k = k + 1 {
                out.unsafe_set(k, gd.unsafe_get(k) / (2.0 * yd.unsafe_get(k)))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          PowConst(a_id, p) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              if p != 0.0 {
                let out = out_t.data
                let n = out.length()
                let gd = g.data
                let xd = self.nodes[a_id].value.data
                let pm1 = p - 1.0
                for k = 0; k < n; k = k + 1 {
                  out.unsafe_set(
                    k,
                    gd.unsafe_get(k) * p * @math.pow(xd.unsafe_get(k), pm1),
                  )
                }
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Sin(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                out.unsafe_set(k, gd.unsafe_get(k) * @math.cos(xd.unsafe_get(k)))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Cos(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                out.unsafe_set(k, -gd.unsafe_get(k) * @math.sin(xd.unsafe_get(k)))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Tanh(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let yd = node.value.data
              for k = 0; k < n; k = k + 1 {
                let yv = yd.unsafe_get(k)
                out.unsafe_set(k, gd.unsafe_get(k) * (1.0 - yv * yv))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Relu(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                out.unsafe_set(
                  k,
                  if xd.unsafe_get(k) > 0.0 { gd.unsafe_get(k) } else { 0.0 },
                )
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          LeakyRelu(a_id, alpha) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                let gv = gd.unsafe_get(k)
                out.unsafe_set(
                  k,
                  if xd.unsafe_get(k) > 0.0 { gv } else { gv * alpha },
                )
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Sigmoid(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let sd = node.value.data
              for k = 0; k < n; k = k + 1 {
                let s = sd.unsafe_get(k)
                out.unsafe_set(k, gd.unsafe_get(k) * s * (1.0 - s))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Softplus(a_id, beta) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                out.unsafe_set(
                  k,
                  gd.unsafe_get(k) * sigmoid_f64(beta * xd.unsafe_get(k)),
                )
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Gelu(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                let x = xd.unsafe_get(k)
                let cdf = 0.5 * (1.0 + @special.erf(x * TAD_INV_SQRT_2))
                let pdf = @math.exp(-0.5 * x * x) * TAD_INV_SQRT_2PI
                out.unsafe_set(k, gd.unsafe_get(k) * (cdf + x * pdf))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Silu(a_id) =>
            if self.nodes[a_id].requires_grad {
              let out_t = @tensor.Tensor::zeros(g.shape)
              let out = out_t.data
              let n = out.length()
              let gd = g.data
              let xd = self.nodes[a_id].value.data
              for k = 0; k < n; k = k + 1 {
                let x = xd.unsafe_get(k)
                let s = sigmoid_f64(x)
                out.unsafe_set(k, gd.unsafe_get(k) * s * (1.0 + x * (1.0 - s)))
              }
              accum_grad(grads, self.nodes, a_id, out_t)
            }
          Softmax(a_id, axis) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(
                grads,
                self.nodes,
                a_id,
                softmax_vjp(g, node.value, axis),
              )
            }
          LogSoftmax(a_id, axis) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(
                grads,
                self.nodes,
                a_id,
                log_softmax_vjp(g, node.value, axis),
              )
            }
          LayerNorm(a_id, axis, inv_stds) =>
            if self.nodes[a_id].requires_grad {
              accum_grad(
                grads,
                self.nodes,
                a_id,
                layer_norm_vjp(g, node.value, axis, inv_stds),
              )
            }
          Conv1d(in_id, w_id, b_id, stride, padding) => {
            let need_in = self.nodes[in_id].requires_grad
            let need_w = self.nodes[w_id].requires_grad
            let need_b = b_id >= 0 && self.nodes[b_id].requires_grad
            let (din_opt, dw_opt, db_opt) = conv1d_vjp(
              g,
              self.nodes[in_id].value,
              self.nodes[w_id].value,
              stride,
              padding,
              need_in,
              need_w,
              need_b,
            )
            match din_opt {
              Some(d) => accum_grad(grads, self.nodes, in_id, d)
              None => ()
            }
            match dw_opt {
              Some(d) => accum_grad(grads, self.nodes, w_id, d)
              None => ()
            }
            match db_opt {
              Some(d) => accum_grad(grads, self.nodes, b_id, d)
              None => ()
            }
          }
          Conv2d(in_id, w_id, b_id, stride, padding) => {
            let need_in = self.nodes[in_id].requires_grad
            let need_w = self.nodes[w_id].requires_grad
            let need_b = b_id >= 0 && self.nodes[b_id].requires_grad
            let (din_opt, dw_opt, db_opt) = conv2d_vjp(
              g,
              self.nodes[in_id].value,
              self.nodes[w_id].value,
              stride,
              padding,
              need_in,
              need_w,
              need_b,
            )
            match din_opt {
              Some(d) => accum_grad(grads, self.nodes, in_id, d)
              None => ()
            }
            match dw_opt {
              Some(d) => accum_grad(grads, self.nodes, w_id, d)
              None => ()
            }
            match db_opt {
              Some(d) => accum_grad(grads, self.nodes, b_id, d)
              None => ()
            }
          }
          MaxPool2d(in_id, argmax) =>
            if self.nodes[in_id].requires_grad {
              let inp = self.nodes[in_id].value
              let din_t = @tensor.Tensor::zeros(inp.shape)
              let din = din_t.data
              let gd = g.data
              let m = argmax.length()
              for k = 0; k < m; k = k + 1 {
                let idx = argmax.unsafe_get(k)
                din.unsafe_set(idx, din.unsafe_get(idx) + gd.unsafe_get(k))
              }
              accum_grad(grads, self.nodes, in_id, din_t)
            }
          AvgPool2d(in_id, kernel_size, stride) =>
            if self.nodes[in_id].requires_grad {
              let inp = self.nodes[in_id].value
              let n_batch = inp.shape[0]
              let c = inp.shape[1]
              let h = inp.shape[2]
              let w = inp.shape[3]
              let h_out = g.shape[2]
              let w_out = g.shape[3]
              let din_t = @tensor.Tensor::zeros(inp.shape)
              let din = din_t.data
              let gd = g.data
              let nc = n_batch * c
              let hw_in = h * w
              let hw_out = h_out * w_out
              let inv_area = 1.0 / (kernel_size * kernel_size).to_double()
              for p = 0; p < nc; p = p + 1 {
                let in_base = p * hw_in
                let out_base = p * hw_out
                for oh = 0; oh < h_out; oh = oh + 1 {
                  let ih0 = oh * stride
                  let out_row = out_base + oh * w_out
                  for ow = 0; ow < w_out; ow = ow + 1 {
                    let iw0 = ow * stride
                    let gv = gd.unsafe_get(out_row + ow) * inv_area
                    for kh = 0; kh < kernel_size; kh = kh + 1 {
                      let in_row = in_base + (ih0 + kh) * w + iw0
                      for kw = 0; kw < kernel_size; kw = kw + 1 {
                        let pos = in_row + kw
                        din.unsafe_set(pos, din.unsafe_get(pos) + gv)
                      }
                    }
                  }
                }
              }
              accum_grad(grads, self.nodes, in_id, din_t)
            }
          MseLoss(p_id, t_id) => {
            let pv = self.nodes[p_id].value
            let tv = self.nodes[t_id].value
            let n = pv.size()
            let scale = 2.0 * g.data.unsafe_get(0) / n.to_double()
            let pd = pv.data
            let td = tv.data
            if self.nodes[p_id].requires_grad {
              let dp_t = @tensor.Tensor::zeros(pv.shape)
              let dp = dp_t.data
              for k = 0; k < n; k = k + 1 {
                dp.unsafe_set(k, scale * (pd.unsafe_get(k) - td.unsafe_get(k)))
              }
              accum_grad(grads, self.nodes, p_id, dp_t)
            }
            if self.nodes[t_id].requires_grad {
              let dt_t = @tensor.Tensor::zeros(tv.shape)
              let dt = dt_t.data
              for k = 0; k < n; k = k + 1 {
                dt.unsafe_set(k, scale * (td.unsafe_get(k) - pd.unsafe_get(k)))
              }
              accum_grad(grads, self.nodes, t_id, dt_t)
            }
          }
          HuberLoss(p_id, t_id, delta) => {
            let pv = self.nodes[p_id].value
            let tv = self.nodes[t_id].value
            let n = pv.size()
            let scale = g.data.unsafe_get(0) / n.to_double()
            let pd = pv.data
            let td = tv.data
            if self.nodes[p_id].requires_grad {
              let dp_t = @tensor.Tensor::zeros(pv.shape)
              let dp = dp_t.data
              for k = 0; k < n; k = k + 1 {
                let diff = pd.unsafe_get(k) - td.unsafe_get(k)
                let d_elem = if diff.abs() <= delta {
                  diff
                } else if diff > 0.0 {
                  delta
                } else {
                  -delta
                }
                dp.unsafe_set(k, scale * d_elem)
              }
              accum_grad(grads, self.nodes, p_id, dp_t)
            }
            if self.nodes[t_id].requires_grad {
              let dt_t = @tensor.Tensor::zeros(tv.shape)
              let dt = dt_t.data
              for k = 0; k < n; k = k + 1 {
                let diff = pd.unsafe_get(k) - td.unsafe_get(k)
                let d_elem = if diff.abs() <= delta {
                  diff
                } else if diff > 0.0 {
                  delta
                } else {
                  -delta
                }
                dt.unsafe_set(k, -scale * d_elem)
              }
              accum_grad(grads, self.nodes, t_id, dt_t)
            }
          }
          CrossEntropyLoss(l_id, targets) =>
            if self.nodes[l_id].requires_grad {
              let lv = self.nodes[l_id].value
              let batch = lv.shape[0]
              let n_classes = lv.shape[1]
              // Mutate freshly allocated softmax tensor in-place (1 tensor alloc total)
              let probs = lv.softmax(1)
              let pd = probs.data
              let scale = g.data.unsafe_get(0) / batch.to_double()
              for b = 0; b < batch; b = b + 1 {
                let row = b * n_classes
                for c = 0; c < n_classes; c = c + 1 {
                  pd.unsafe_set(row + c, scale * pd.unsafe_get(row + c))
                }
                let tgt = row + targets.unsafe_get(b)
                pd.unsafe_set(tgt, pd.unsafe_get(tgt) - scale)
              }
              accum_grad(grads, self.nodes, l_id, probs)
            }
        }
      }
    }
  }
  grads
}

///|
/// Runs reverse-mode backpropagation from scalar `loss` (`size == 1`), returning one
/// gradient tensor per node on the tape (indexed by `TensorVar.id`).
pub fn TensorTape::backward(
  self : TensorTape,
  loss : TensorVar,
) -> Array[@tensor.Tensor] raise @numeric.NumericError {
  let grads = self.backward_core(loss, true)
  let n_nodes = self.nodes.length()
  let out : Array[@tensor.Tensor] = Array(capacity=n_nodes)
  for idx = 0; idx < n_nodes; idx = idx + 1 {
    match grads[idx] {
      Some(t) => out.push(t)
      None => out.push(@tensor.Tensor::zeros(self.nodes[idx].value.shape))
    }
  }
  out
}

///|
/// Internal leaf-only backpropagation helper: pops intermediate gradients as they are
/// consumed and never allocates zero tensors for intermediate non-leaf nodes.
fn TensorTape::backward_leaves(
  self : TensorTape,
  loss : TensorVar,
  leaves : Array[TensorVar],
) -> Array[@tensor.Tensor] raise @numeric.NumericError {
  let grads = self.backward_core(loss, false)
  let n_leaves = leaves.length()
  let out : Array[@tensor.Tensor] = Array(capacity=n_leaves)
  for i = 0; i < n_leaves; i = i + 1 {
    let id = leaves[i].id
    match grads[id] {
      Some(t) => {
        grads[id] = None
        out.push(t)
      }
      None => out.push(@tensor.Tensor::zeros(self.nodes[id].value.shape))
    }
  }
  out
}

///|
/// Retrieves a defensive copy of the gradient tensor for `v` from the gradient array
/// returned by `TensorTape::backward`.
pub fn TensorTape::grad(
  grads : Array[@tensor.Tensor],
  v : TensorVar,
) -> @tensor.Tensor raise @numeric.NumericError {
  if v.id < 0 || v.id >= grads.length() {
    raise @numeric.BoundsError("TensorTape::grad: TensorVar id out of bounds")
  }
  clone_tensor(grads[v.id])
}

///|
/// Evaluates scalar tensor objective `f(tape, vars)` and computes exact reverse-mode
/// gradients for all `inputs` in a single backward pass.
pub fn tensor_value_and_grad(
  f : (TensorTape, Array[TensorVar]) -> TensorVar raise @numeric.NumericError,
  inputs : Array[@tensor.Tensor],
) -> (Double, Array[@tensor.Tensor]) raise @numeric.NumericError {
  let tape = TensorTape::new()
  let vars = Array::makei(inputs.length(), fn(i) { tape.variable(inputs[i]) })
  let loss = f(tape, vars)
  if loss.value.size() != 1 {
    raise @numeric.InvalidDimension(
      "tensor_value_and_grad: objective must return scalar (size 1), got \{loss.value.size()}",
    )
  }
  let in_grads = tape.backward_leaves(loss, vars)
  (loss.value.data.unsafe_get(0), in_grads)
}
