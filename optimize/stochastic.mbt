///|
/// Stochastic & deep-learning optimization primitives:
/// - Gradient clipping (`clip_grad_norm`, `clip_grad_value`)
/// - Learning rate schedulers (`LrSchedule`, `lr_at_step`)
/// - Stateful optimizers (`SgdOptimizer` with momentum/Nesterov, `AdamOptimizer` supporting
///   both classic Adam and decoupled AdamW, `RmspropOptimizer`)
/// - Convenience driver (`minimize_adam`) returning `OptimizeResult`.

///|
fn stable_l2_norm(v : Array[Double]) -> Double {
  let n = v.length()
  let mut max_abs = 0.0
  for i = 0; i < n; i = i + 1 {
    let a = v.unsafe_get(i).abs()
    if a.is_nan() {
      return a
    }
    if a > max_abs {
      max_abs = a
    }
  }
  if max_abs == 0.0 {
    return 0.0
  }
  if !@numeric.is_finite(max_abs) {
    return max_abs
  }
  let inv = 1.0 / max_abs
  let mut sum_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let s = v.unsafe_get(i) * inv
    sum_sq += s * s
  }
  max_abs * sum_sq.sqrt()
}

///|
/// Clips gradient vector `grads` in-place so its L2 norm does not exceed `max_norm`.
/// Returns the original L2 norm prior to clipping.
pub fn clip_grad_norm(
  grads : Array[Double],
  max_norm : Double,
) -> Double raise @numeric.NumericError {
  if max_norm < 0.0 || max_norm.is_nan() {
    raise @numeric.InvalidInput(
      "clip_grad_norm: max_norm must be non-negative, got \{max_norm}",
    )
  }
  let norm = stable_l2_norm(grads)
  if norm > max_norm && norm > 0.0 && @numeric.is_finite(norm) {
    let scale = max_norm / norm
    let n = grads.length()
    for i = 0; i < n; i = i + 1 {
      grads.unsafe_set(i, grads.unsafe_get(i) * scale)
    }
  }
  norm
}

///|
/// Clips every element of `grads` in-place to `[-max_val, max_val]`.
pub fn clip_grad_value(
  grads : Array[Double],
  max_val : Double,
) -> Unit raise @numeric.NumericError {
  if max_val < 0.0 || max_val.is_nan() {
    raise @numeric.InvalidInput(
      "clip_grad_value: max_val must be non-negative, got \{max_val}",
    )
  }
  let lo = -max_val
  let n = grads.length()
  for i = 0; i < n; i = i + 1 {
    let g = grads.unsafe_get(i)
    if g < lo {
      grads.unsafe_set(i, lo)
    } else if g > max_val {
      grads.unsafe_set(i, max_val)
    }
  }
}

///|
/// Learning rate schedule definitions for stochastic optimization:
/// - `Constant(lr)`
/// - `StepDecay(initial_lr, step_size, gamma)`
/// - `ExponentialDecay(initial_lr, gamma)`
/// - `CosineAnnealing(max_lr, min_lr, t_max)`
/// - `WarmupCosine(max_lr, min_lr, warmup_steps, total_steps)`
#derive(Eq, Debug)
pub(all) enum LrSchedule {
  Constant(Double)
  StepDecay(Double, Int, Double)
  ExponentialDecay(Double, Double)
  CosineAnnealing(Double, Double, Int)
  WarmupCosine(Double, Double, Int, Int)
}

///|
/// Evaluates learning rate schedule at 0-based `step`.
pub fn lr_at_step(schedule : LrSchedule, step : Int) -> Double {
  let s = if step < 0 { 0 } else { step }
  match schedule {
    Constant(lr) => lr
    StepDecay(initial_lr, step_size, gamma) =>
      if step_size <= 0 {
        initial_lr
      } else {
        let k = s / step_size
        initial_lr * @math.pow(gamma, k.to_double())
      }
    ExponentialDecay(initial_lr, gamma) =>
      initial_lr * @math.pow(gamma, s.to_double())
    CosineAnnealing(max_lr, min_lr, t_max) =>
      if t_max <= 0 || s >= t_max {
        min_lr
      } else {
        let prog = s.to_double() / t_max.to_double()
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + @math.cos(@numeric.PI * prog))
      }
    WarmupCosine(max_lr, min_lr, warmup_steps, total_steps) =>
      if warmup_steps > 0 && s < warmup_steps {
        max_lr * s.to_double() / warmup_steps.to_double()
      } else if s >= total_steps || total_steps <= warmup_steps {
        min_lr
      } else {
        let prog = (s - warmup_steps).to_double() /
          (total_steps - warmup_steps).to_double()
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + @math.cos(@numeric.PI * prog))
      }
  }
}

///|
/// Stateful Stochastic Gradient Descent (SGD) optimizer with optional heavy-ball / Nesterov
/// momentum and L2 weight decay.
pub struct SgdOptimizer {
  priv n : Int
  priv lr : Double
  priv momentum : Double
  priv weight_decay : Double
  priv nesterov : Bool
  priv velocity : FixedArray[Double]
}

///|
pub fn SgdOptimizer::new(
  n : Int,
  lr? : Double = 1.0e-2,
  momentum? : Double = 0.0,
  weight_decay? : Double = 0.0,
  nesterov? : Bool = false,
) -> SgdOptimizer raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("SgdOptimizer::new: n must be non-negative")
  }
  if lr < 0.0 || lr.is_nan() {
    raise @numeric.InvalidInput("SgdOptimizer::new: lr must be non-negative")
  }
  if momentum < 0.0 || momentum.is_nan() {
    raise @numeric.InvalidInput("SgdOptimizer::new: momentum must be non-negative")
  }
  if weight_decay < 0.0 || weight_decay.is_nan() {
    raise @numeric.InvalidInput(
      "SgdOptimizer::new: weight_decay must be non-negative",
    )
  }
  {
    n,
    lr,
    momentum,
    weight_decay,
    nesterov,
    velocity: FixedArray::make(n, 0.0),
  }
}

///|
/// Performs one in-place parameter update step `params <- params - lr * d`.
pub fn SgdOptimizer::step(
  self : SgdOptimizer,
  params : Array[Double],
  grads : Array[Double],
  lr? : Double,
) -> Unit raise @numeric.NumericError {
  if params.length() != self.n || grads.length() != self.n {
    raise @numeric.InvalidDimension(
      "SgdOptimizer::step: expected length \{self.n}, got params=\{params.length()}, grads=\{grads.length()}",
    )
  }
  let alpha = match lr {
    Some(v) => {
      if v < 0.0 || v.is_nan() {
        raise @numeric.InvalidInput("SgdOptimizer::step: lr must be non-negative")
      }
      v
    }
    None => self.lr
  }
  let wd = self.weight_decay
  let mu = self.momentum
  let nesterov = self.nesterov
  let vel = self.velocity
  let n = self.n
  if mu == 0.0 {
    if wd == 0.0 {
      for i = 0; i < n; i = i + 1 {
        params.unsafe_set(i, params.unsafe_get(i) - alpha * grads.unsafe_get(i))
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        let p = params.unsafe_get(i)
        let dp = grads.unsafe_get(i) + wd * p
        params.unsafe_set(i, p - alpha * dp)
      }
    }
  } else if nesterov {
    if wd == 0.0 {
      for i = 0; i < n; i = i + 1 {
        let dp = grads.unsafe_get(i)
        let v_new = mu * vel.unsafe_get(i) + dp
        vel.unsafe_set(i, v_new)
        params.unsafe_set(i, params.unsafe_get(i) - alpha * (dp + mu * v_new))
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        let p = params.unsafe_get(i)
        let dp = grads.unsafe_get(i) + wd * p
        let v_new = mu * vel.unsafe_get(i) + dp
        vel.unsafe_set(i, v_new)
        params.unsafe_set(i, p - alpha * (dp + mu * v_new))
      }
    }
  } else if wd == 0.0 {
    for i = 0; i < n; i = i + 1 {
      let v_new = mu * vel.unsafe_get(i) + grads.unsafe_get(i)
      vel.unsafe_set(i, v_new)
      params.unsafe_set(i, params.unsafe_get(i) - alpha * v_new)
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      let p = params.unsafe_get(i)
      let v_new = mu * vel.unsafe_get(i) + grads.unsafe_get(i) + wd * p
      vel.unsafe_set(i, v_new)
      params.unsafe_set(i, p - alpha * v_new)
    }
  }
}

///|
/// Resets internal momentum buffer to zero.
pub fn SgdOptimizer::reset(self : SgdOptimizer) -> Unit {
  for i = 0; i < self.n; i = i + 1 {
    self.velocity.unsafe_set(i, 0.0)
  }
}

///|
/// Stateful Adam / AdamW optimizer with bias-corrected first and second moment estimates.
/// Set `decoupled_wd=true` for AdamW (Loshchilov & Hutter, 2019).
pub struct AdamOptimizer {
  priv n : Int
  priv lr : Double
  priv beta1 : Double
  priv beta2 : Double
  priv eps : Double
  priv weight_decay : Double
  priv decoupled_wd : Bool
  priv m : FixedArray[Double]
  priv v : FixedArray[Double]
  priv mut t : Int
  priv mut b1_pow : Double
  priv mut b2_pow : Double
}

///|
pub fn AdamOptimizer::new(
  n : Int,
  lr? : Double = 1.0e-3,
  beta1? : Double = 0.9,
  beta2? : Double = 0.999,
  eps? : Double = 1.0e-8,
  weight_decay? : Double = 0.0,
  decoupled_wd? : Bool = false,
) -> AdamOptimizer raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("AdamOptimizer::new: n must be non-negative")
  }
  if lr < 0.0 || lr.is_nan() {
    raise @numeric.InvalidInput("AdamOptimizer::new: lr must be non-negative")
  }
  if beta1 < 0.0 || beta1 >= 1.0 || beta1.is_nan() {
    raise @numeric.InvalidInput("AdamOptimizer::new: beta1 must be in [0, 1)")
  }
  if beta2 < 0.0 || beta2 >= 1.0 || beta2.is_nan() {
    raise @numeric.InvalidInput("AdamOptimizer::new: beta2 must be in [0, 1)")
  }
  if eps <= 0.0 || eps.is_nan() {
    raise @numeric.InvalidInput("AdamOptimizer::new: eps must be positive")
  }
  if weight_decay < 0.0 || weight_decay.is_nan() {
    raise @numeric.InvalidInput(
      "AdamOptimizer::new: weight_decay must be non-negative",
    )
  }
  {
    n,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    decoupled_wd,
    m: FixedArray::make(n, 0.0),
    v: FixedArray::make(n, 0.0),
    t: 0,
    b1_pow: 1.0,
    b2_pow: 1.0,
  }
}

///|
/// Performs one in-place Adam / AdamW update step on `params`.
pub fn AdamOptimizer::step(
  self : AdamOptimizer,
  params : Array[Double],
  grads : Array[Double],
  lr? : Double,
) -> Unit raise @numeric.NumericError {
  if params.length() != self.n || grads.length() != self.n {
    raise @numeric.InvalidDimension(
      "AdamOptimizer::step: expected length \{self.n}, got params=\{params.length()}, grads=\{grads.length()}",
    )
  }
  let alpha = match lr {
    Some(v) => {
      if v < 0.0 || v.is_nan() {
        raise @numeric.InvalidInput("AdamOptimizer::step: lr must be non-negative")
      }
      v
    }
    None => self.lr
  }
  let b1 = self.beta1
  let b2 = self.beta2
  self.t += 1
  self.b1_pow *= b1
  self.b2_pow *= b2
  let omb1 = 1.0 - b1
  let omb2 = 1.0 - b2
  let bc1 = 1.0 - self.b1_pow
  let bc2 = 1.0 - self.b2_pow
  let step_size = alpha / bc1
  let inv_sqrt_bc2 = 1.0 / bc2.sqrt()
  let eps = self.eps
  let wd = self.weight_decay
  let decoupled = self.decoupled_wd
  let m = self.m
  let v = self.v
  let n = self.n
  if wd == 0.0 {
    for i = 0; i < n; i = i + 1 {
      let g = grads.unsafe_get(i)
      let m_new = b1 * m.unsafe_get(i) + omb1 * g
      let v_new = b2 * v.unsafe_get(i) + omb2 * g * g
      m.unsafe_set(i, m_new)
      v.unsafe_set(i, v_new)
      let denom = v_new.sqrt() * inv_sqrt_bc2 + eps
      params.unsafe_set(i, params.unsafe_get(i) - step_size * m_new / denom)
    }
  } else if decoupled {
    let awd = alpha * wd
    for i = 0; i < n; i = i + 1 {
      let p0 = params.unsafe_get(i)
      let p = p0 - awd * p0
      let g = grads.unsafe_get(i)
      let m_new = b1 * m.unsafe_get(i) + omb1 * g
      let v_new = b2 * v.unsafe_get(i) + omb2 * g * g
      m.unsafe_set(i, m_new)
      v.unsafe_set(i, v_new)
      let denom = v_new.sqrt() * inv_sqrt_bc2 + eps
      params.unsafe_set(i, p - step_size * m_new / denom)
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      let p = params.unsafe_get(i)
      let g = grads.unsafe_get(i) + wd * p
      let m_new = b1 * m.unsafe_get(i) + omb1 * g
      let v_new = b2 * v.unsafe_get(i) + omb2 * g * g
      m.unsafe_set(i, m_new)
      v.unsafe_set(i, v_new)
      let denom = v_new.sqrt() * inv_sqrt_bc2 + eps
      params.unsafe_set(i, p - step_size * m_new / denom)
    }
  }
}

///|
/// Resets moment buffers and step counter to zero.
pub fn AdamOptimizer::reset(self : AdamOptimizer) -> Unit {
  for i = 0; i < self.n; i = i + 1 {
    self.m.unsafe_set(i, 0.0)
    self.v.unsafe_set(i, 0.0)
  }
  self.t = 0
  self.b1_pow = 1.0
  self.b2_pow = 1.0
}

///|
/// Returns the number of completed optimization steps.
pub fn AdamOptimizer::step_count(self : AdamOptimizer) -> Int {
  self.t
}

///|
/// Stateful RMSprop optimizer with optional momentum and L2 weight decay.
pub struct RmspropOptimizer {
  priv n : Int
  priv lr : Double
  priv alpha : Double
  priv eps : Double
  priv momentum : Double
  priv weight_decay : Double
  priv sq_avg : FixedArray[Double]
  priv buf : FixedArray[Double]
}

///|
pub fn RmspropOptimizer::new(
  n : Int,
  lr? : Double = 1.0e-2,
  alpha? : Double = 0.99,
  eps? : Double = 1.0e-8,
  momentum? : Double = 0.0,
  weight_decay? : Double = 0.0,
) -> RmspropOptimizer raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("RmspropOptimizer::new: n must be non-negative")
  }
  if lr < 0.0 || lr.is_nan() {
    raise @numeric.InvalidInput("RmspropOptimizer::new: lr must be non-negative")
  }
  if alpha < 0.0 || alpha >= 1.0 || alpha.is_nan() {
    raise @numeric.InvalidInput("RmspropOptimizer::new: alpha must be in [0, 1)")
  }
  if eps <= 0.0 || eps.is_nan() {
    raise @numeric.InvalidInput("RmspropOptimizer::new: eps must be positive")
  }
  if momentum < 0.0 || momentum.is_nan() {
    raise @numeric.InvalidInput(
      "RmspropOptimizer::new: momentum must be non-negative",
    )
  }
  if weight_decay < 0.0 || weight_decay.is_nan() {
    raise @numeric.InvalidInput(
      "RmspropOptimizer::new: weight_decay must be non-negative",
    )
  }
  {
    n,
    lr,
    alpha,
    eps,
    momentum,
    weight_decay,
    sq_avg: FixedArray::make(n, 0.0),
    buf: FixedArray::make(n, 0.0),
  }
}

///|
/// Performs one in-place RMSprop update step on `params`.
pub fn RmspropOptimizer::step(
  self : RmspropOptimizer,
  params : Array[Double],
  grads : Array[Double],
  lr? : Double,
) -> Unit raise @numeric.NumericError {
  if params.length() != self.n || grads.length() != self.n {
    raise @numeric.InvalidDimension(
      "RmspropOptimizer::step: expected length \{self.n}, got params=\{params.length()}, grads=\{grads.length()}",
    )
  }
  let step_lr = match lr {
    Some(v) => {
      if v < 0.0 || v.is_nan() {
        raise @numeric.InvalidInput("RmspropOptimizer::step: lr must be non-negative")
      }
      v
    }
    None => self.lr
  }
  let a = self.alpha
  let oma = 1.0 - a
  let eps = self.eps
  let mu = self.momentum
  let wd = self.weight_decay
  let sq = self.sq_avg
  let buf = self.buf
  let n = self.n
  if mu > 0.0 {
    if wd == 0.0 {
      for i = 0; i < n; i = i + 1 {
        let g = grads.unsafe_get(i)
        let s_new = a * sq.unsafe_get(i) + oma * g * g
        sq.unsafe_set(i, s_new)
        let b_new = mu * buf.unsafe_get(i) + g / (s_new.sqrt() + eps)
        buf.unsafe_set(i, b_new)
        params.unsafe_set(i, params.unsafe_get(i) - step_lr * b_new)
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        let p = params.unsafe_get(i)
        let g = grads.unsafe_get(i) + wd * p
        let s_new = a * sq.unsafe_get(i) + oma * g * g
        sq.unsafe_set(i, s_new)
        let b_new = mu * buf.unsafe_get(i) + g / (s_new.sqrt() + eps)
        buf.unsafe_set(i, b_new)
        params.unsafe_set(i, p - step_lr * b_new)
      }
    }
  } else if wd == 0.0 {
    for i = 0; i < n; i = i + 1 {
      let g = grads.unsafe_get(i)
      let s_new = a * sq.unsafe_get(i) + oma * g * g
      sq.unsafe_set(i, s_new)
      params.unsafe_set(
        i,
        params.unsafe_get(i) - step_lr * g / (s_new.sqrt() + eps),
      )
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      let p = params.unsafe_get(i)
      let g = grads.unsafe_get(i) + wd * p
      let s_new = a * sq.unsafe_get(i) + oma * g * g
      sq.unsafe_set(i, s_new)
      params.unsafe_set(i, p - step_lr * g / (s_new.sqrt() + eps))
    }
  }
}

///|
/// Resets running squared gradient average and momentum buffer to zero.
pub fn RmspropOptimizer::reset(self : RmspropOptimizer) -> Unit {
  for i = 0; i < self.n; i = i + 1 {
    self.sq_avg.unsafe_set(i, 0.0)
    self.buf.unsafe_set(i, 0.0)
  }
}

///|
/// Convenience driver minimizing `grad_fn(x, step) -> (value, grad)` via Adam / AdamW
/// with optional learning-rate schedule and gradient norm clipping.
pub fn minimize_adam(
  grad_fn : (Array[Double], Int) -> (Double, Array[Double]),
  x0 : Array[Double],
  lr? : Double = 1.0e-2,
  max_steps? : Int = 1000,
  beta1? : Double = 0.9,
  beta2? : Double = 0.999,
  eps? : Double = 1.0e-8,
  weight_decay? : Double = 0.0,
  decoupled_wd? : Bool = false,
  gtol? : Double = 1.0e-6,
  clip_norm? : Double,
  schedule? : LrSchedule,
) -> OptimizeResult raise @numeric.NumericError {
  if max_steps < 0 {
    raise @numeric.InvalidInput("minimize_adam: max_steps must be non-negative")
  }
  match clip_norm {
    Some(cn) =>
      if cn < 0.0 || cn.is_nan() {
        raise @numeric.InvalidInput(
          "clip_grad_norm: max_norm must be non-negative, got \{cn}",
        )
      }
    None => ()
  }
  let n = x0.length()
  let x = x0.copy()
  let opt = AdamOptimizer::new(
    n,
    lr~,
    beta1~,
    beta2~,
    eps~,
    weight_decay~,
    decoupled_wd~,
  )
  let mut n_fev = 0
  for step = 0; step < max_steps; step = step + 1 {
    let (fval, g_raw) = grad_fn(x.copy(), step)
    n_fev += 1
    if g_raw.length() != n {
      raise @numeric.InvalidDimension(
        "minimize_adam: gradient length \{g_raw.length()} != \{n}",
      )
    }
    let g = g_raw.copy()
    let gnorm = stable_l2_norm(g)
    if !@numeric.is_finite(fval) || !@numeric.is_finite(gnorm) {
      return {
        x,
        fun: fval,
        grad: g,
        grad_norm: gnorm,
        n_iter: step,
        n_fev,
        converged: false,
        status: NumericalIssue("minimize_adam: non-finite objective or gradient"),
      }
    }
    if gnorm <= gtol {
      return {
        x,
        fun: fval,
        grad: g,
        grad_norm: gnorm,
        n_iter: step,
        n_fev,
        converged: true,
        status: GradientTolerance,
      }
    }
    match clip_norm {
      Some(cn) =>
        if gnorm > cn && gnorm > 0.0 {
          let scale = cn / gnorm
          for i = 0; i < n; i = i + 1 {
            g.unsafe_set(i, g.unsafe_get(i) * scale)
          }
        }
      None => ()
    }
    let step_lr = match schedule {
      Some(sched) => lr_at_step(sched, step)
      None => lr
    }
    opt.step(x, g, lr=step_lr)
  }
  let (fval, g) = grad_fn(x, max_steps)
  n_fev += 1
  if g.length() != n {
    raise @numeric.InvalidDimension(
      "minimize_adam: gradient length \{g.length()} != \{n}",
    )
  }
  let gnorm = stable_l2_norm(g)
  let converged = @numeric.is_finite(fval) &&
    @numeric.is_finite(gnorm) &&
    gnorm <= gtol
  let status = if !@numeric.is_finite(fval) || !@numeric.is_finite(gnorm) {
    NumericalIssue("minimize_adam: non-finite objective or gradient")
  } else if converged {
    GradientTolerance
  } else {
    MaxIterations
  }
  {
    x,
    fun: fval,
    grad: g,
    grad_norm: gnorm,
    n_iter: max_steps,
    n_fev,
    converged,
    status,
  }
}
