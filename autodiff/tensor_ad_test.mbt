///|
/// Helper to verify analytical `tensor_value_and_grad` against central finite differences
/// on every element of every input tensor to tolerance `tol` (default `< 1e-6`).
fn check_grad_fd(
  f : (@autodiff.TensorTape, Array[@autodiff.TensorVar]) -> @autodiff.TensorVar raise @numeric.NumericError,
  inputs : Array[@tensor.Tensor],
  eps? : Double = 1.0e-6,
  tol? : Double = 1.0e-6,
) -> Unit raise {
  let (_, grads) = @autodiff.tensor_value_and_grad(f, inputs)
  let inv2h = 0.5 / eps
  for ti = 0; ti < inputs.length(); ti = ti + 1 {
    let t = inputs[ti]
    let g = grads[ti]
    assert_eq(g.shape, t.shape)
    let n = t.size()
    let base_data = t.data.copy()
    for k = 0; k < n; k = k + 1 {
      let orig = base_data[k]
      // +eps
      base_data[k] = orig + eps
      let tp = @tensor.Tensor::from_fixed(t.shape, base_data)
      let in_p = inputs.copy()
      in_p[ti] = tp
      let tape_p = @autodiff.TensorTape::new()
      let vp = Array::makei(in_p.length(), fn(i) { tape_p.variable(in_p[i]) })
      let fp = f(tape_p, vp).val().data[0]
      // -eps
      base_data[k] = orig - eps
      let tm = @tensor.Tensor::from_fixed(t.shape, base_data)
      let in_m = inputs.copy()
      in_m[ti] = tm
      let tape_m = @autodiff.TensorTape::new()
      let vm = Array::makei(in_m.length(), fn(i) { tape_m.variable(in_m[i]) })
      let fm = f(tape_m, vm).val().data[0]
      base_data[k] = orig

      let fd = (fp - fm) * inv2h
      let ad = g.data[k]
      assert_true(@numeric.approx_eq(ad, fd, rtol=tol, atol=tol))
    }
  }
}

///|
test "TensorTape arithmetic, broadcasting, aliasing, const_tensor, matmul, transpose, reshape, reductions" {
  // 1. Broadcast add, sub, mul, div, neg, scale, self-aliasing
  let a = @tensor.Tensor::new([2, 3], [1.2, -0.8, 2.3, -1.5, 0.7, 1.9])
  let b = @tensor.Tensor::new([1, 3], [0.5, 1.4, -0.9])
  let c = @tensor.Tensor::new([2, 1], [1.7, 2.2])
  check_grad_fd(
    (t, v) => {
      let x = v[0]
      let y = v[1]
      let z = v[2]
      let k = t.const_tensor(@tensor.Tensor::new([1, 3], [0.2, -0.3, 0.4]))
      let s1 = t.add(t.add(x, y), k)
      let denom = t.add(z, t.const_tensor(@tensor.Tensor::full([2, 1], 1.0)))
      let s2 = t.sub(t.mul(s1, z), t.div(t.add(x, x), denom))
      let s3 = t.scale(t.neg(t.mul(x, x)), 0.3)
      t.sum(t.add(s2, s3))
    },
    [a, b, c],
  )

  // Verify const_tensor gradient is zero
  let tape_c = @autodiff.TensorTape::new()
  let vx = tape_c.variable(a)
  let vc = tape_c.const_tensor(b)
  let out_c = tape_c.sum(tape_c.add(vx, vc))
  let gc = tape_c.backward(out_c)
  let grad_const = @autodiff.TensorTape::grad(gc, vc)
  for k = 0; k < grad_const.size(); k = k + 1 {
    assert_true(@numeric.approx_eq(grad_const.data[k], 0.0, atol=1.0e-15))
  }

  // 2. Matmul (1D dot, 2D, 3D batched with broadcast), transpose, reshape
  let u1 = @tensor.Tensor::new([4], [0.3, -1.2, 2.1, 0.7])
  let v1 = @tensor.Tensor::new([4], [-0.5, 1.8, 0.4, -1.1])
  check_grad_fd((t, v) => t.matmul(v[0], v[1]), [u1, v1])

  let ba = @tensor.Tensor::new(
    [2, 2, 3],
    [0.4, -0.7, 1.1, 0.2, 0.9, -0.5, -0.3, 0.8, 0.6, 1.2, -0.4, 0.5],
  )
  let bb = @tensor.Tensor::new([1, 3, 2], [0.7, -0.2, 0.5, 1.1, -0.8, 0.3])
  check_grad_fd(
    (t, v) => {
      let mm = t.matmul(v[0], v[1])
      let tr = t.transpose(mm, axes=[0, 2, 1])
      let rs = t.reshape(tr, [4, 2])
      let w = t.const_tensor(
        @tensor.Tensor::new([4, 2], [1.0, -2.0, 0.5, 1.5, -0.7, 0.9, 2.1, -0.4]),
      )
      t.mean(t.mul(rs, w))
    },
    [ba, bb],
  )

  // 3. sum_axis and mean_axis (keepdims=false and keepdims=true)
  let m = @tensor.Tensor::new(
    [2, 3, 2],
    Array::makei(12, fn(i) { (i + 1).to_double() * 0.3 - 1.5 }),
  )
  check_grad_fd(
    (t, v) => {
      let s0 = t.sum_axis(v[0], 1, keepdims=false)
      let m1 = t.mean_axis(v[0], 2, keepdims=true)
      let s1 = t.sum_axis(m1, 2, keepdims=false)
      let r1 = t.reshape(t.sum_axis(s1, 1, keepdims=false), [2, 1])
      t.sum(t.mul(s0, r1))
    },
    [m],
  )
}

///|
test "TensorTape unary math, activations, softmax, log_softmax, layer_norm VJPs" {
  // Positive inputs for ln, sqrt, pow_const
  let xpos = @tensor.Tensor::new([2, 3], [0.5, 1.2, 2.4, 0.8, 1.7, 3.1])
  let wts = @tensor.Tensor::new([2, 3], [0.4, -0.7, 1.1, -0.5, 0.9, 0.2])
  check_grad_fd(
    (t, v) => {
      let x = v[0]
      let w = t.const_tensor(wts)
      let e = t.exp(t.scale(x, 0.4))
      let l = t.ln(x)
      let s = t.sqrt(x)
      let p = t.pow_const(x, 2.3)
      let tr = t.add(t.sin(x), t.cos(x))
      let tot = t.add(t.add(t.add(e, l), t.add(s, p)), tr)
      t.sum(t.mul(tot, w))
    },
    [xpos],
  )

  // Signed inputs away from 0 for relu/leaky_relu smoothness, plus smooth activations
  let x = @tensor.Tensor::new([2, 4], [-1.3, -0.4, 0.6, 1.8, -0.9, 0.3, -1.7, 1.1])
  let w2 = @tensor.Tensor::new([2, 4], [0.5, -0.8, 1.2, -0.3, 0.7, 0.4, -1.1, 0.9])
  check_grad_fd(
    (t, v) => {
      let xv = v[0]
      let w = t.const_tensor(w2)
      let a1 = t.relu(xv)
      let a2 = t.leaky_relu(xv, alpha=0.15)
      let a3 = t.sigmoid(xv)
      let a4 = t.softplus(xv, beta=1.5)
      let a5 = t.gelu(xv)
      let a6 = t.silu(xv)
      let a7 = t.tanh(xv)
      let comb = t.add(t.add(t.add(a1, a2), t.add(a3, a4)), t.add(t.add(a5, a6), a7))
      t.sum(t.mul(comb, w))
    },
    [x],
  )

  // softmax, log_softmax, layer_norm along both axis 1 (inner=1) and axis 0 (inner>1)
  check_grad_fd(
    (t, v) => {
      let xv = v[0]
      let w = t.const_tensor(w2)
      let sm1 = t.softmax(xv, 1)
      let sm0 = t.softmax(xv, 0)
      let lsm1 = t.log_softmax(xv, 1)
      let lsm0 = t.log_softmax(xv, 0)
      let ln1 = t.layer_norm(xv, 1, eps=1.0e-5)
      let ln0 = t.layer_norm(xv, 0, eps=1.0e-5)
      let comb = t.add(t.add(t.add(sm1, sm0), t.add(lsm1, lsm0)), t.add(ln1, ln0))
      t.sum(t.mul(comb, w))
    },
    [x],
  )
}

///|
test "TensorTape conv1d, conv2d, pooling, and loss VJPs" {
  // conv1d with batch=2, C_in=2, L=5, C_out=3, K=3, stride=2, padding=1
  let x1 = @tensor.Tensor::new(
    [2, 2, 5],
    Array::makei(20, fn(i) { ((i * 7) % 13 - 6).to_double() * 0.15 }),
  )
  let w1 = @tensor.Tensor::new(
    [3, 2, 3],
    Array::makei(18, fn(i) { ((i * 5) % 11 - 5).to_double() * 0.2 }),
  )
  let b1 = @tensor.Tensor::new([3], [0.1, -0.3, 0.2])
  let g1 = @tensor.Tensor::new(
    [2, 3, 3],
    Array::makei(18, fn(i) { ((i * 3) % 7 - 3).to_double() * 0.4 + 0.1 }),
  )
  check_grad_fd(
    (t, v) => {
      let y = t.conv1d(v[0], v[1], bias=v[2], stride=2, padding=1)
      t.sum(t.mul(y, t.const_tensor(g1)))
    },
    [x1, w1, b1],
  )

  // conv2d with batch=2, C_in=2, H=4, W=4, C_out=2, KH=3, KW=2, stride=1, padding=1
  let x2 = @tensor.Tensor::new(
    [2, 2, 4, 4],
    Array::makei(64, fn(i) { ((i * 11) % 17 - 8).to_double() * 0.1 }),
  )
  let w2 = @tensor.Tensor::new(
    [2, 2, 3, 2],
    Array::makei(24, fn(i) { ((i * 7) % 13 - 6).to_double() * 0.15 }),
  )
  let b2 = @tensor.Tensor::new([2], [0.25, -0.15])
  let g2 = @tensor.Tensor::new(
    [2, 2, 4, 5],
    Array::makei(80, fn(i) { ((i * 3) % 9 - 4).to_double() * 0.25 + 0.05 }),
  )
  check_grad_fd(
    (t, v) => {
      let y = t.conv2d(v[0], v[1], bias=v[2], stride=1, padding=1)
      t.sum(t.mul(y, t.const_tensor(g2)))
    },
    [x2, w2, b2],
  )

  // max_pool2d & avg_pool2d (distinct values for unique max in each window)
  let xp = @tensor.Tensor::new(
    [1, 2, 4, 4],
    Array::makei(32, fn(i) { (i + 1).to_double() * 0.37 - 5.1 }),
  )
  let gp = @tensor.Tensor::new([1, 2, 2, 2], [0.5, -0.4, 0.9, -0.2, 0.3, 0.8, -0.6, 1.1])
  check_grad_fd(
    (t, v) => {
      let mp = t.max_pool2d(v[0], 2)
      let ap = t.avg_pool2d(v[0], 2)
      t.sum(t.mul(t.add(mp, ap), t.const_tensor(gp)))
    },
    [xp],
  )

  // mse_loss, huber_loss, cross_entropy_loss
  let pred = @tensor.Tensor::new([2, 3], [0.4, -1.5, 2.3, -0.2, 0.8, 1.7])
  let tgt = @tensor.Tensor::new([2, 3], [0.1, 0.2, 0.3, -0.5, 1.1, -0.4])
  check_grad_fd(
    (t, v) => {
      let l1 = t.mse_loss(v[0], v[1])
      let l2 = t.huber_loss(v[0], v[1], delta=0.8)
      let l3 = t.cross_entropy_loss(v[0], [2, 1])
      t.add(t.add(l1, l2), l3)
    },
    [pred, tgt],
  )
}

///|
test "End-to-end 2-layer MLP and CNN training steps with exact FD check" {
  // 1. 2-layer MLP: [N=4, 3] -> Linear(3, 5) -> GELU -> LayerNorm -> Linear(5, 3) -> CrossEntropy
  let x_mlp = @tensor.Tensor::new(
    [4, 3],
    [
      0.5, -0.3, 0.8,
      -0.7, 0.4, -0.2,
      0.9, 0.6, -0.5,
      -0.4, -0.8, 0.7,
    ],
  )
  let y_cls = [0, 1, 2, 1]
  let mut w1 = @tensor.Tensor::new(
    [3, 5],
    Array::makei(15, fn(i) { ((i * 7) % 11 - 5).to_double() * 0.15 }),
  )
  let mut b1 = @tensor.Tensor::new([1, 5], [0.05, -0.05, 0.02, -0.03, 0.04])
  let mut w2 = @tensor.Tensor::new(
    [5, 3],
    Array::makei(15, fn(i) { ((i * 5) % 9 - 4).to_double() * 0.15 }),
  )
  let mut b2 = @tensor.Tensor::new([1, 3], [0.01, -0.02, 0.03])

  let mlp_loss_fn = fn(
    t : @autodiff.TensorTape,
    p : Array[@autodiff.TensorVar],
  ) -> @autodiff.TensorVar raise @numeric.NumericError {
    let xv = t.const_tensor(x_mlp)
    let h1 = t.add(t.matmul(xv, p[0]), p[1])
    let h2 = t.layer_norm(t.gelu(h1), 1)
    let logits = t.add(t.matmul(h2, p[2]), p[3])
    t.cross_entropy_loss(logits, y_cls)
  }
  check_grad_fd(mlp_loss_fn, [w1, b1, w2, b2])

  // Run 15 SGD steps and confirm loss drops significantly
  let (loss0, _) = @autodiff.tensor_value_and_grad(mlp_loss_fn, [w1, b1, w2, b2])
  let lr = 0.25
  for _step = 0; _step < 15; _step = _step + 1 {
    let (_, gs) = @autodiff.tensor_value_and_grad(mlp_loss_fn, [w1, b1, w2, b2])
    w1 = w1.sub(gs[0].map(fn(v) { v * lr }))
    b1 = b1.sub(gs[1].map(fn(v) { v * lr }))
    w2 = w2.sub(gs[2].map(fn(v) { v * lr }))
    b2 = b2.sub(gs[3].map(fn(v) { v * lr }))
  }
  let (loss1, _) = @autodiff.tensor_value_and_grad(mlp_loss_fn, [w1, b1, w2, b2])
  assert_true(loss1 < loss0 * 0.5)

  // 2. Small CNN: [N=2, C=1, H=4, W=4] -> Conv2d(1->2, 3x3, pad=1) -> SiLU -> AvgPool(2) -> Flatten(8) -> Linear(8->2) -> CE
  let x_cnn = @tensor.Tensor::new(
    [2, 1, 4, 4],
    Array::makei(32, fn(i) {
      let base = ((i * 9) % 13 - 6).to_double() * 0.25
      if i < 16 { base + 0.8 } else { base - 0.8 }
    }),
  )
  let cnn_targets = [0, 1]
  let mut cw = @tensor.Tensor::new(
    [2, 1, 3, 3],
    Array::makei(18, fn(i) { ((i * 5) % 11 - 5).to_double() * 0.2 }),
  )
  let mut cb = @tensor.Tensor::new([2], [0.05, -0.05])
  let mut fc_w = @tensor.Tensor::new(
    [8, 2],
    Array::makei(16, fn(i) { ((i * 3) % 7 - 3).to_double() * 0.2 }),
  )
  let mut fc_b = @tensor.Tensor::new([1, 2], [0.02, -0.02])

  let cnn_loss_fn = fn(
    t : @autodiff.TensorTape,
    p : Array[@autodiff.TensorVar],
  ) -> @autodiff.TensorVar raise @numeric.NumericError {
    let xv = t.const_tensor(x_cnn)
    let c1 = t.silu(t.conv2d(xv, p[0], bias=p[1], stride=1, padding=1))
    let p1 = t.avg_pool2d(c1, 2)
    let flat = t.reshape(p1, [2, 8])
    let logits = t.add(t.matmul(flat, p[2]), p[3])
    t.cross_entropy_loss(logits, cnn_targets)
  }
  check_grad_fd(cnn_loss_fn, [cw, cb, fc_w, fc_b])

  let (cnn_l0, _) = @autodiff.tensor_value_and_grad(cnn_loss_fn, [cw, cb, fc_w, fc_b])
  for _step = 0; _step < 20; _step = _step + 1 {
    let (_, gs) = @autodiff.tensor_value_and_grad(cnn_loss_fn, [cw, cb, fc_w, fc_b])
    cw = cw.sub(gs[0].map(fn(v) { v * 0.25 }))
    cb = cb.sub(gs[1].map(fn(v) { v * 0.25 }))
    fc_w = fc_w.sub(gs[2].map(fn(v) { v * 0.25 }))
    fc_b = fc_b.sub(gs[3].map(fn(v) { v * 0.25 }))
  }
  let (cnn_l1, _) = @autodiff.tensor_value_and_grad(cnn_loss_fn, [cw, cb, fc_w, fc_b])
  assert_true(cnn_l1 < cnn_l0 * 0.3)
}

///|
test "TensorTape isolates mutating inputs, prevents gradient aliasing, checks tape id, and validates softplus beta" {
  let x = @tensor.Tensor::new([2], [3.0, 4.0])
  let t1 = @autodiff.TensorTape::new()
  let v1 = t1.variable(x)
  // Mutating caller's input after registration must not corrupt tape values or gradients
  x.data[0] = -999.0
  let y = t1.sum(t1.mul(v1, v1))
  let grads = t1.backward(y)
  let gx = @autodiff.TensorTape::grad(grads, v1)
  assert_true(@numeric.approx_eq(gx.data[0], 6.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(gx.data[1], 8.0, atol=1.0e-12))

  // Cross-tape op and backward must both raise InvalidInput
  let t2 = @autodiff.TensorTape::new()
  let v2 = t2.variable(@tensor.Tensor::new([1], [1.0]))
  let cross_op_err = try {
    ignore(t1.add(v1, v2))
    false
  } catch {
    _ => true
  }
  assert_true(cross_op_err)
  let cross_err = try {
    ignore(t1.backward(v2))
    false
  } catch {
    _ => true
  }
  assert_true(cross_err)

  // softplus beta <= 0 must raise InvalidInput
  let bad_beta = try {
    ignore(t1.softplus(v1, beta=0.0))
    false
  } catch {
    _ => true
  }
  assert_true(bad_beta)
}
