///|
test "Gradient clipping (norm and value) and LR schedules" {
  // clip_grad_norm
  let g1 = [3.0, 4.0]
  let n1 = @optimize.clip_grad_norm(g1, 2.5)
  assert_true(@numeric.approx_eq(n1, 5.0, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(g1[0], 1.5, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(g1[1], 2.0, rtol=1.0e-14))

  // No-op when norm <= max_norm
  let g2 = [0.6, 0.8]
  let n2 = @optimize.clip_grad_norm(g2, 2.0)
  assert_true(@numeric.approx_eq(n2, 1.0, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(g2[0], 0.6, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(g2[1], 0.8, rtol=1.0e-14))

  // clip_grad_value
  let g3 = [-5.0, -0.5, 0.25, 3.0]
  @optimize.clip_grad_value(g3, 1.0)
  assert_true(@numeric.all_close(g3, [-1.0, -0.5, 0.25, 1.0], rtol=1.0e-14))

  // LR schedules
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(Constant(0.05), 42), 0.05))
  let sd = @optimize.LrSchedule::StepDecay(0.1, 10, 0.5)
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(sd, 0), 0.1, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(sd, 9), 0.1, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(sd, 10), 0.05, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(sd, 25), 0.025, rtol=1.0e-14))

  let ed = @optimize.LrSchedule::ExponentialDecay(1.0, 0.9)
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(ed, 3), 0.729, rtol=1.0e-13))

  let ca = @optimize.LrSchedule::CosineAnnealing(0.1, 0.01, 100)
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(ca, 0), 0.1, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(ca, 50), 0.055, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(ca, 100), 0.01, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(ca, 150), 0.01, rtol=1.0e-14))

  let wc = @optimize.LrSchedule::WarmupCosine(0.1, 0.01, 10, 110)
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(wc, 0), 0.0, atol=1.0e-15))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(wc, 5), 0.05, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(wc, 10), 0.1, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(wc, 60), 0.055, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(@optimize.lr_at_step(wc, 110), 0.01, rtol=1.0e-14))
}

///|
test "SgdOptimizer (Nesterov), AdamOptimizer (Adam & AdamW), RmspropOptimizer on quadratic and Rosenbrock" {
  // Ill-conditioned quadratic: f(x, y) = 0.5 * (10*(x - 2)^2 + (y + 3)^2), min at (2, -3)
  let quad_grad = fn(p : Array[Double]) -> Array[Double] {
    [10.0 * (p[0] - 2.0), p[1] + 3.0]
  }

  // 1. SGD with Nesterov momentum
  let x_sgd = [-4.0, 5.0]
  let sgd = @optimize.SgdOptimizer::new(2, lr=0.05, momentum=0.9, nesterov=true)
  for _i = 0; _i < 250; _i = _i + 1 {
    sgd.step(x_sgd, quad_grad(x_sgd))
  }
  assert_true((x_sgd[0] - 2.0).abs() < 1.0e-5)
  assert_true((x_sgd[1] + 3.0).abs() < 1.0e-5)
  sgd.reset()

  // 2. RMSprop with momentum + cosine LR decay
  let x_rms = [-4.0, 5.0]
  let rms = @optimize.RmspropOptimizer::new(2, lr=0.1, alpha=0.9, momentum=0.5)
  let rms_sched = @optimize.LrSchedule::CosineAnnealing(0.1, 1.0e-5, 500)
  for i = 0; i < 500; i = i + 1 {
    rms.step(x_rms, quad_grad(x_rms), lr=@optimize.lr_at_step(rms_sched, i))
  }
  assert_true((x_rms[0] - 2.0).abs() < 1.0e-3)
  assert_true((x_rms[1] + 3.0).abs() < 1.0e-3)
  rms.reset()

  // 3. Adam vs AdamW on Rosenbrock: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2
  let rosen_val_grad = fn(p : Array[Double], _step : Int) -> (Double, Array[Double]) {
    let x = p[0]
    let y = p[1]
    let a = 1.0 - x
    let b = y - x * x
    let f = a * a + 100.0 * b * b
    let gx = -2.0 * a - 400.0 * x * b
    let gy = 200.0 * b
    (f, [gx, gy])
  }
  let res_rosen = @optimize.minimize_adam(
    rosen_val_grad,
    [-1.2, 1.0],
    lr=0.05,
    max_steps=4000,
    gtol=1.0e-6,
    clip_norm=50.0,
  )
  assert_true(res_rosen.fun < 1.0e-8)
  assert_true((res_rosen.x[0] - 1.0).abs() < 1.0e-4)
  assert_true((res_rosen.x[1] - 1.0).abs() < 1.0e-4)

  // 4. Verify AdamW (decoupled weight decay) shrinks zero-gradient weights purely by (1 - lr*wd)
  let p_adamw = [2.0, -4.0]
  let adamw = @optimize.AdamOptimizer::new(
    2,
    lr=0.1,
    weight_decay=0.5,
    decoupled_wd=true,
  )
  adamw.step(p_adamw, [0.0, 0.0])
  // p <- p - 0.1 * 0.5 * p = 0.95 * p
  assert_true(@numeric.approx_eq(p_adamw[0], 1.9, rtol=1.0e-13))
  assert_true(@numeric.approx_eq(p_adamw[1], -3.8, rtol=1.0e-13))
  assert_eq(adamw.step_count(), 1)
  adamw.reset()
  assert_eq(adamw.step_count(), 0)
}

///|
test "minimize_adam on noisy mini-batch linear regression with WarmupCosine schedule" {
  // True model: y = 3.0 * t - 1.5; deterministic mini-batch sampling of 8 points with mild noise
  let ts = [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0]
  let ys = Array::makei(8, fn(i) {
    let noise = if i % 2 == 0 { 0.02 } else { -0.02 }
    3.0 * ts[i] - 1.5 + noise
  })
  let minibatch_grad = fn(w : Array[Double], step : Int) -> (Double, Array[Double]) {
    let mut loss = 0.0
    let mut g0 = 0.0
    let mut g1 = 0.0
    // Mini-batch of 4 samples rotating each step
    let bsz = 4
    for k = 0; k < bsz; k = k + 1 {
      let idx = (step * 3 + k) % 8
      let ti = ts[idx]
      let pred = w[0] * ti + w[1]
      let err = pred - ys[idx]
      loss += err * err
      g0 += 2.0 * err * ti
      g1 += 2.0 * err
    }
    let inv = 1.0 / bsz.to_double()
    (loss * inv, [g0 * inv, g1 * inv])
  }
  let sched = @optimize.LrSchedule::WarmupCosine(0.1, 0.001, 20, 600)
  let res = @optimize.minimize_adam(
    minibatch_grad,
    [0.0, 0.0],
    lr=0.1,
    max_steps=600,
    gtol=1.0e-9,
    schedule=sched,
    clip_norm=10.0,
  )
  assert_true((res.x[0] - 3.0).abs() < 0.05)
  assert_true((res.x[1] + 1.5).abs() < 0.05)
}
