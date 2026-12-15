///|
/// Gradient-based Markov Chain Monte Carlo (MCMC):
/// - Hamiltonian Monte Carlo (`hmc_sample`) with optional Nesterov dual-averaging step-size adaptation
/// - No-U-Turn Sampler (`nuts_sample`, Hoffman & Gelman 2014 Algorithm 6) with recursive tree doubling,
///   U-turn termination, slice-variable trajectory transition, and dual-averaging warmup.

///|
/// Result of a gradient-based MCMC sampling run (`hmc_sample` or `nuts_sample`).
#derive(Debug)
pub struct HmcResult {
  samples : Array[Array[Double]]
  log_probs : Array[Double]
  accept_rate : Double
  step_size : Double
  n_divergences : Int
}

///|
fn vec_norm_sq(a : Array[Double]) -> Double {
  let n = a.length()
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let v = a.unsafe_get(i)
    s += v * v
  }
  s
}

///|
fn all_finite(a : Array[Double]) -> Bool {
  let n = a.length()
  for i = 0; i < n; i = i + 1 {
    if !@numeric.is_finite(a.unsafe_get(i)) {
      return false
    }
  }
  true
}

///|
fn no_u_turn(
  q_minus : Array[Double],
  q_plus : Array[Double],
  p_minus : Array[Double],
  p_plus : Array[Double],
) -> Bool {
  let d = q_minus.length()
  let mut dot_minus = 0.0
  let mut dot_plus = 0.0
  for i = 0; i < d; i = i + 1 {
    let dq = q_plus.unsafe_get(i) - q_minus.unsafe_get(i)
    dot_minus += dq * p_minus.unsafe_get(i)
    dot_plus += dq * p_plus.unsafe_get(i)
  }
  dot_minus >= 0.0 && dot_plus >= 0.0
}

///|
fn leapfrog_step(
  log_prob_and_grad : (Array[Double]) -> (Double, Array[Double]) raise @numeric.NumericError,
  q : Array[Double],
  p : Array[Double],
  grad : Array[Double],
  eps : Double,
) -> (Array[Double], Array[Double], Double, Array[Double], Bool) {
  let d = q.length()
  let p_new = Array::make(d, 0.0)
  let q_new = Array::make(d, 0.0)
  let half_eps = 0.5 * eps
  for i = 0; i < d; i = i + 1 {
    let ph = p.unsafe_get(i) + half_eps * grad.unsafe_get(i)
    p_new.unsafe_set(i, ph)
    q_new.unsafe_set(i, q.unsafe_get(i) + eps * ph)
  }
  if !all_finite(q_new) {
    return (q_new, p_new, -1.0 / 0.0, Array::make(d, 0.0), false)
  }
  let (lp_new, grad_new) = try {
    log_prob_and_grad(q_new)
  } catch {
    _ => return (q_new, p_new, -1.0 / 0.0, Array::make(d, 0.0), false)
  }
  if !@numeric.is_finite(lp_new) || grad_new.length() != d || !all_finite(grad_new) {
    return (q_new, p_new, -1.0 / 0.0, Array::make(d, 0.0), false)
  }
  for i = 0; i < d; i = i + 1 {
    p_new.unsafe_set(i, p_new.unsafe_get(i) + half_eps * grad_new.unsafe_get(i))
  }
  (q_new, p_new, lp_new, grad_new, all_finite(p_new))
}

///|
priv struct DualAveraging {
  mu : Double
  gamma : Double
  t0 : Double
  kappa : Double
  mut log_eps_bar : Double
  mut h_bar : Double
  mut step_size : Double
}

///|
fn DualAveraging::new(init_eps : Double) -> DualAveraging {
  let log_eps0 = @math.ln(init_eps)
  {
    mu: @math.ln(10.0 * init_eps),
    gamma: 0.05,
    t0: 10.0,
    kappa: 0.75,
    log_eps_bar: log_eps0,
    h_bar: 0.0,
    step_size: init_eps,
  }
}

///|
fn DualAveraging::update(
  self : DualAveraging,
  m : Int,
  accept_stat : Double,
  target_accept : Double,
) -> Double {
  let mf = m.to_double()
  let eta = 1.0 / (mf + self.t0)
  let a = if @numeric.is_finite(accept_stat) {
    @numeric.clamp(accept_stat, 0.0, 1.0)
  } else {
    0.0
  }
  self.h_bar = (1.0 - eta) * self.h_bar + eta * (target_accept - a)
  let raw_log_eps = self.mu - (mf.sqrt() / self.gamma) * self.h_bar
  let log_eps = @numeric.clamp(raw_log_eps, -12.0, 4.0)
  let m_pow = @math.pow(mf, -self.kappa)
  self.log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * self.log_eps_bar
  self.step_size = @math.exp(log_eps)
  self.step_size
}

///|
fn DualAveraging::final_step_size(self : DualAveraging) -> Double {
  @math.exp(self.log_eps_bar)
}

///|
/// Standard Hamiltonian Monte Carlo (HMC) sampler with leapfrog integration and
/// optional Nesterov dual-averaging step-size adaptation during warmup.
pub fn hmc_sample(
  log_prob_and_grad : (Array[Double]) -> (Double, Array[Double]) raise @numeric.NumericError,
  init : Array[Double],
  n_samples? : Int = 500,
  n_warmup? : Int = 250,
  step_size? : Double = 0.1,
  n_leapfrog? : Int = 10,
  adapt_step_size? : Bool = true,
  seed? : UInt64 = 42UL,
) -> HmcResult raise @numeric.NumericError {
  let d = init.length()
  if d == 0 {
    raise @numeric.InvalidDimension("fit::hmc_sample: init must be non-empty")
  }
  if n_samples < 1 || n_warmup < 0 || n_leapfrog < 1 {
    raise @numeric.OutOfRange(
      "fit::hmc_sample: requires n_samples >= 1, n_warmup >= 0, n_leapfrog >= 1",
    )
  }
  if step_size <= 0.0 || !@numeric.is_finite(step_size) {
    raise @numeric.OutOfRange("fit::hmc_sample: step_size must be finite and > 0")
  }
  let mut q_curr = init.copy()
  let (lp0, grad0) = log_prob_and_grad(q_curr.copy())
  if !@numeric.is_finite(lp0) || grad0.length() != d || !all_finite(grad0) {
    raise @numeric.InvalidInput(
      "fit::hmc_sample: initial log probability and gradient must be finite and match init length",
    )
  }
  let mut lp_curr = lp0
  let mut grad_curr = grad0
  let rng = @random.Rng::new(seed)
  let da = DualAveraging::new(step_size)
  let mut eps = step_size
  let target_accept = 0.65
  let delta_max = 1000.0
  let samples : Array[Array[Double]] = Array::make(n_samples, [])
  let log_probs : Array[Double] = Array::make(n_samples, 0.0)
  let mut q_prop = Array::make(d, 0.0)
  let p_prop = Array::make(d, 0.0)
  let mut accepted_count = 0
  let mut n_divergences = 0
  let total_iters = n_warmup + n_samples
  for it = 1; it <= total_iters; it = it + 1 {
    let mut p0_sq = 0.0
    for i = 0; i < d; i = i + 1 {
      let pi = rng.normal()
      p_prop.unsafe_set(i, pi)
      p0_sq += pi * pi
      q_prop.unsafe_set(i, q_curr.unsafe_get(i))
    }
    let joint_0 = lp_curr - 0.5 * p0_sq
    let mut lp_prop = lp_curr
    let mut grad_prop = grad_curr
    // Apply +/-10% step-size jitter after warmup to prevent periodic resonant trajectories
    let eps_traj = if it > n_warmup {
      eps * (0.9 + 0.2 * rng.uniform())
    } else {
      eps
    }
    let half_eps = 0.5 * eps_traj
    let mut ok = true
    for _step = 0; _step < n_leapfrog; _step = _step + 1 {
      for i = 0; i < d; i = i + 1 {
        let ph = p_prop.unsafe_get(i) + half_eps * grad_prop.unsafe_get(i)
        p_prop.unsafe_set(i, ph)
        q_prop.unsafe_set(i, q_prop.unsafe_get(i) + eps_traj * ph)
      }
      if !all_finite(q_prop) {
        ok = false
        break
      }
      let (lpn, gn) = try {
        log_prob_and_grad(q_prop.copy())
      } catch {
        _ => {
          ok = false
          break
        }
      }
      if !@numeric.is_finite(lpn) || gn.length() != d || !all_finite(gn) {
        ok = false
        break
      }
      for i = 0; i < d; i = i + 1 {
        p_prop.unsafe_set(i, p_prop.unsafe_get(i) + half_eps * gn.unsafe_get(i))
      }
      lp_prop = lpn
      grad_prop = gn
      if !all_finite(p_prop) {
        ok = false
        break
      }
    }
    let joint_1 = if ok { lp_prop - 0.5 * vec_norm_sq(p_prop) } else { -1.0 / 0.0 }
    let log_alpha = joint_1 - joint_0
    let divergent = !ok || !@numeric.is_finite(log_alpha) || (-log_alpha > delta_max)
    let accept_prob = if !ok || !@numeric.is_finite(log_alpha) {
      0.0
    } else if log_alpha >= 0.0 {
      1.0
    } else {
      @math.exp(log_alpha)
    }
    let accepted = !divergent && (log_alpha >= 0.0 || rng.uniform() < accept_prob)
    if accepted {
      let tmp = q_curr
      q_curr = q_prop
      q_prop = tmp
      lp_curr = lp_prop
      grad_curr = grad_prop
    }
    if it <= n_warmup {
      if adapt_step_size {
        eps = da.update(it, accept_prob, target_accept)
        if it == n_warmup {
          eps = da.final_step_size()
        }
      }
    } else {
      if divergent {
        n_divergences += 1
      }
      if accepted {
        accepted_count += 1
      }
      let idx = it - n_warmup - 1
      samples.unsafe_set(idx, q_curr.copy())
      log_probs.unsafe_set(idx, lp_curr)
    }
  }
  {
    samples,
    log_probs,
    accept_rate: accepted_count.to_double() / n_samples.to_double(),
    step_size: eps,
    n_divergences,
  }
}

///|
priv struct NutsTree {
  q_minus : Array[Double]
  p_minus : Array[Double]
  grad_minus : Array[Double]
  q_plus : Array[Double]
  p_plus : Array[Double]
  grad_plus : Array[Double]
  q_prime : Array[Double]
  lp_prime : Double
  grad_prime : Array[Double]
  n_prime : Int
  s_prime : Bool
  alpha : Double
  n_alpha : Int
  divergent : Bool
}

///|
fn build_tree(
  log_prob_and_grad : (Array[Double]) -> (Double, Array[Double]) raise @numeric.NumericError,
  q : Array[Double],
  p : Array[Double],
  grad : Array[Double],
  log_u : Double,
  v : Int,
  depth : Int,
  eps : Double,
  joint_0 : Double,
  rng : @random.Rng,
) -> NutsTree {
  let delta_max = 1000.0
  if depth == 0 {
    let (q1, p1, lp1, grad1, ok) = leapfrog_step(
      log_prob_and_grad,
      q,
      p,
      grad,
      v.to_double() * eps,
    )
    let joint_1 = if ok { lp1 - 0.5 * vec_norm_sq(p1) } else { -1.0 / 0.0 }
    let n1 = if ok && log_u <= joint_1 { 1 } else { 0 }
    let s1 = ok && joint_1 > log_u - delta_max
    let divergent = !ok || (joint_0 - joint_1 > delta_max)
    let alpha = if !ok {
      0.0
    } else {
      let diff = joint_1 - joint_0
      if diff >= 0.0 { 1.0 } else { @math.exp(diff) }
    }
    return {
      q_minus: q1,
      p_minus: p1,
      grad_minus: grad1,
      q_plus: q1,
      p_plus: p1,
      grad_plus: grad1,
      q_prime: q1,
      lp_prime: lp1,
      grad_prime: grad1,
      n_prime: n1,
      s_prime: s1,
      alpha,
      n_alpha: 1,
      divergent,
    }
  }
  let t1 = build_tree(
    log_prob_and_grad, q, p, grad, log_u, v, depth - 1, eps, joint_0, rng,
  )
  if !t1.s_prime {
    return t1
  }
  let t2 = if v == -1 {
    build_tree(
      log_prob_and_grad,
      t1.q_minus,
      t1.p_minus,
      t1.grad_minus,
      log_u,
      v,
      depth - 1,
      eps,
      joint_0,
      rng,
    )
  } else {
    build_tree(
      log_prob_and_grad,
      t1.q_plus,
      t1.p_plus,
      t1.grad_plus,
      log_u,
      v,
      depth - 1,
      eps,
      joint_0,
      rng,
    )
  }
  let (q_minus, p_minus, grad_minus, q_plus, p_plus, grad_plus) = if v == -1 {
    (
      t2.q_minus,
      t2.p_minus,
      t2.grad_minus,
      t1.q_plus,
      t1.p_plus,
      t1.grad_plus,
    )
  } else {
    (
      t1.q_minus,
      t1.p_minus,
      t1.grad_minus,
      t2.q_plus,
      t2.p_plus,
      t2.grad_plus,
    )
  }
  let n_total = t1.n_prime + t2.n_prime
  let pick_t2 = n_total > 0 &&
    rng.uniform() < t2.n_prime.to_double() / n_total.to_double()
  let q_prime = if pick_t2 { t2.q_prime } else { t1.q_prime }
  let lp_prime = if pick_t2 { t2.lp_prime } else { t1.lp_prime }
  let grad_prime = if pick_t2 { t2.grad_prime } else { t1.grad_prime }
  let s_prime = t2.s_prime && no_u_turn(q_minus, q_plus, p_minus, p_plus)
  {
    q_minus,
    p_minus,
    grad_minus,
    q_plus,
    p_plus,
    grad_plus,
    q_prime,
    lp_prime,
    grad_prime,
    n_prime: n_total,
    s_prime,
    alpha: t1.alpha + t2.alpha,
    n_alpha: t1.n_alpha + t2.n_alpha,
    divergent: t1.divergent || t2.divergent,
  }
}

///|
/// No-U-Turn Sampler (NUTS, Hoffman & Gelman 2014 Algorithm 6) with recursive binary tree doubling,
/// U-turn termination, slice-variable trajectory sampling, and Nesterov dual-averaging step-size
/// adaptation during warmup.
pub fn nuts_sample(
  log_prob_and_grad : (Array[Double]) -> (Double, Array[Double]) raise @numeric.NumericError,
  init : Array[Double],
  n_samples? : Int = 500,
  n_warmup? : Int = 250,
  init_step_size? : Double = 0.1,
  max_tree_depth? : Int = 8,
  target_accept? : Double = 0.8,
  seed? : UInt64 = 42UL,
) -> HmcResult raise @numeric.NumericError {
  let d = init.length()
  if d == 0 {
    raise @numeric.InvalidDimension("fit::nuts_sample: init must be non-empty")
  }
  if n_samples < 1 || n_warmup < 0 || max_tree_depth < 1 {
    raise @numeric.OutOfRange(
      "fit::nuts_sample: requires n_samples >= 1, n_warmup >= 0, max_tree_depth >= 1",
    )
  }
  if init_step_size <= 0.0 || !@numeric.is_finite(init_step_size) {
    raise @numeric.OutOfRange(
      "fit::nuts_sample: init_step_size must be finite and > 0",
    )
  }
  if target_accept <= 0.0 || target_accept >= 1.0 {
    raise @numeric.OutOfRange(
      "fit::nuts_sample: target_accept must be in (0, 1)",
    )
  }
  let mut q_curr = init.copy()
  let (lp0, grad0) = log_prob_and_grad(q_curr.copy())
  if !@numeric.is_finite(lp0) || grad0.length() != d || !all_finite(grad0) {
    raise @numeric.InvalidInput(
      "fit::nuts_sample: initial log probability and gradient must be finite and match init length",
    )
  }
  let mut lp_curr = lp0
  let mut grad_curr = grad0
  let rng = @random.Rng::new(seed)
  let da = DualAveraging::new(init_step_size)
  let mut eps = init_step_size
  let samples : Array[Array[Double]] = Array::make(n_samples, [])
  let log_probs : Array[Double] = Array::make(n_samples, 0.0)
  let mut accept_stat_sum = 0.0
  let mut n_divergences = 0
  let total_iters = n_warmup + n_samples
  for it = 1; it <= total_iters; it = it + 1 {
    let p0 = rng.normal_array(d)
    let joint_0 = lp_curr - 0.5 * vec_norm_sq(p0)
    // Log-space slice variable: log(u) = joint_0 - Exp(1)
    let log_u = joint_0 - rng.exponential(rate=1.0)
    let mut q_minus = q_curr
    let mut p_minus = p0
    let mut grad_minus = grad_curr
    let mut q_plus = q_curr
    let mut p_plus = p0
    let mut grad_plus = grad_curr
    let mut n_valid = 1
    let mut s_cont = true
    let mut depth = 0
    let mut alpha_sum = 0.0
    let mut n_alpha_sum = 0
    let mut iter_divergent = false
    while s_cont && depth < max_tree_depth {
      let v = if rng.uniform() < 0.5 { -1 } else { 1 }
      let t = if v == -1 {
        build_tree(
          log_prob_and_grad, q_minus, p_minus, grad_minus, log_u, v, depth, eps,
          joint_0, rng,
        )
      } else {
        build_tree(
          log_prob_and_grad, q_plus, p_plus, grad_plus, log_u, v, depth, eps,
          joint_0, rng,
        )
      }
      if v == -1 {
        q_minus = t.q_minus
        p_minus = t.p_minus
        grad_minus = t.grad_minus
      } else {
        q_plus = t.q_plus
        p_plus = t.p_plus
        grad_plus = t.grad_plus
      }
      if t.s_prime && t.n_prime > 0 {
        let mh_prob = @cmp.minimum(
          1.0,
          t.n_prime.to_double() / n_valid.to_double(),
        )
        if rng.uniform() < mh_prob {
          q_curr = t.q_prime
          lp_curr = t.lp_prime
          grad_curr = t.grad_prime
        }
      }
      n_valid += t.n_prime
      s_cont = t.s_prime && no_u_turn(q_minus, q_plus, p_minus, p_plus)
      alpha_sum += t.alpha
      n_alpha_sum += t.n_alpha
      if t.divergent {
        iter_divergent = true
      }
      depth += 1
    }
    let accept_stat = if n_alpha_sum > 0 {
      alpha_sum / n_alpha_sum.to_double()
    } else {
      0.0
    }
    if it <= n_warmup {
      eps = da.update(it, accept_stat, target_accept)
      if it == n_warmup {
        eps = da.final_step_size()
      }
    } else {
      accept_stat_sum += accept_stat
      if iter_divergent {
        n_divergences += 1
      }
      let idx = it - n_warmup - 1
      samples.unsafe_set(idx, q_curr.copy())
      log_probs.unsafe_set(idx, lp_curr)
    }
  }
  {
    samples,
    log_probs,
    accept_rate: accept_stat_sum / n_samples.to_double(),
    step_size: eps,
    n_divergences,
  }
}
