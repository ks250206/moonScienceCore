///|
/// Derivative-free global and multi-objective evolutionary optimizers:
/// - `cma_es`: Covariance Matrix Adaptation Evolution Strategy (Hansen's (mu/mu_w, lambda)-CMA-ES)
/// - `nsga2`: Non-dominated Sorting Genetic Algorithm II (Deb et al. 2002) with SBX & polynomial mutation

///|
priv struct EvoRng {
  mut state : UInt64
  mut has_spare : Bool
  mut spare : Double
}

///|
fn EvoRng::new(seed : UInt64) -> EvoRng {
  let s = if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed }
  { state: s, has_spare: false, spare: 0.0 }
}

///|
fn EvoRng::uniform(self : EvoRng) -> Double {
  let mut x = self.state
  x = x ^ (x >> 12)
  x = x ^ (x << 25)
  x = x ^ (x >> 27)
  self.state = x
  ((x * 0x2545F4914F6CDD1DUL) >> 11).to_double() * (1.0 / 9007199254740992.0)
}

///|
fn EvoRng::normal(self : EvoRng) -> Double {
  if self.has_spare {
    self.has_spare = false
    return self.spare
  }
  let u1 = @cmp.maximum(1.0e-300, self.uniform())
  let u2 = self.uniform()
  let r = (-2.0 * @math.ln(u1)).sqrt()
  let theta = @numeric.TAU * u2
  self.spare = r * @math.sin(theta)
  self.has_spare = true
  r * @math.cos(theta)
}

///|
/// Covariance Matrix Adaptation Evolution Strategy (CMA-ES) for continuous black-box minimization.
/// Highly effective on non-separable, ill-conditioned, multimodal functions in 2–50 dimensions.
pub fn cma_es(
  f : (Array[Double]) -> Double,
  x0 : Array[Double],
  sigma0 : Double,
  bounds? : Bounds,
  pop_size? : Int,
  max_gen? : Int = 250,
  tol? : Double = 1.0e-8,
  seed? : UInt64 = 42UL,
) -> OptimizeResult raise @numeric.NumericError {
  let n = x0.length()
  if n == 0 {
    raise @numeric.InvalidDimension("cma_es: x0 must be non-empty")
  }
  if sigma0 <= 0.0 {
    raise @numeric.OutOfRange("cma_es: sigma0 must be > 0")
  }
  let nf = n.to_double()
  let lam = match pop_size {
    Some(p) => if p < 4 { 4 } else { p }
    None => 4 + (3.0 * @math.ln(nf)).to_int()
  }
  let mu = lam / 2
  // Log-linear recombination weights
  let weights = Array::make(mu, 0.0)
  let mut w_sum = 0.0
  for i = 0; i < mu; i = i + 1 {
    let w = @math.ln(mu.to_double() + 0.5) - @math.ln((i + 1).to_double())
    weights[i] = w
    w_sum += w
  }
  let mut w_sq = 0.0
  for i = 0; i < mu; i = i + 1 {
    weights[i] = weights[i] / w_sum
    w_sq += weights[i] * weights[i]
  }
  let mu_eff = 1.0 / w_sq
  // Strategy parameters (Hansen 2016 tutorial defaults)
  let cc = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf)
  let cs = (mu_eff + 2.0) / (nf + mu_eff + 5.0)
  let c1 = 2.0 / ((nf + 1.3) * (nf + 1.3) + mu_eff)
  let cmu = @cmp.minimum(
    1.0 - c1,
    2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0) * (nf + 2.0) + mu_eff),
  )
  let damps = 1.0 + 2.0 * @cmp.maximum(0.0, ((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0) + cs
  let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf))

  let project_bounds = fn(v : Array[Double], b : Bounds) -> Array[Double] {
    let out = v.copy()
    for i = 0; i < out.length(); i = i + 1 {
      match b.lower[i] {
        Some(lo) => if out[i] < lo { out[i] = lo }
        None => ()
      }
      match b.upper[i] {
        Some(hi) => if out[i] > hi { out[i] = hi }
        None => ()
      }
    }
    out
  }
  let mut mean = x0.copy()
  match bounds {
    Some(b) => mean = project_bounds(mean, b)
    None => ()
  }
  let mut sigma = sigma0
  let pc = Array::make(n, 0.0)
  let ps = Array::make(n, 0.0)
  let cov = @matrix.Matrix::identity(n)
  let mut b_mat = @matrix.Matrix::identity(n)
  let d_vec = Array::make(n, 1.0)
  let rng = EvoRng::new(seed)

  let mut best_x = mean.copy()
  let mut best_f = f(best_x)
  let mut n_fev = 1
  let mut n_iter = 0
  let mut converged = false

  for gen = 0; gen < max_gen; gen = gen + 1 {
    n_iter = gen + 1
    // Sample lambda candidates x_k = mean + sigma * B * D * z_k
    let zs : Array[Array[Double]] = []
    let ys : Array[Array[Double]] = []
    let xs : Array[Array[Double]] = []
    let fs = Array::make(lam, 0.0)
    for k = 0; k < lam; k = k + 1 {
      let z = Array::makei(n, fn(_) { rng.normal() })
      let dz = Array::makei(n, fn(i) { d_vec[i] * z[i] })
      let y = b_mat.mat_vec(dz)
      let x = Array::makei(n, fn(i) { mean[i] + sigma * y[i] })
      let (x_eval, y_eff) = match bounds {
        Some(b) => {
          let xp = project_bounds(x, b)
          (xp, Array::makei(n, fn(i) { (xp[i] - mean[i]) / sigma }))
        }
        None => (x, y)
      }
      let fk = f(x_eval)
      n_fev += 1
      if fk < best_f {
        best_f = fk
        best_x = x_eval.copy()
      }
      zs.push(z)
      ys.push(y_eff)
      xs.push(x_eval)
      fs[k] = fk
    }
    // Sort indices by ascending fitness
    let order = Array::makei(lam, fn(i) { i })
    order.sort_by(fn(a, b) {
      if fs[a] < fs[b] { -1 } else if fs[a] > fs[b] { 1 } else { 0 }
    })
    // Recombine mean
    let old_mean = mean.copy()
    let y_w = Array::make(n, 0.0)
    let z_w = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let mut m_i = 0.0
      let mut z_i = 0.0
      for k = 0; k < mu; k = k + 1 {
        let idx = order[k]
        m_i += weights[k] * xs[idx][i]
        z_i += weights[k] * zs[idx][i]
      }
      mean[i] = m_i
      y_w[i] = (m_i - old_mean[i]) / sigma
      z_w[i] = z_i
    }
    // Conjugate evolution path ps (in isotropic coordinates: C^{-1/2} y_w = B z_w)
    let bz_w = b_mat.mat_vec(z_w)
    let cs_factor = (cs * (2.0 - cs) * mu_eff).sqrt()
    let mut ps_norm2 = 0.0
    for i = 0; i < n; i = i + 1 {
      ps[i] = (1.0 - cs) * ps[i] + cs_factor * bz_w[i]
      ps_norm2 += ps[i] * ps[i]
    }
    let ps_norm = ps_norm2.sqrt()
    let gen_f = (gen + 1).to_double()
    let h_sig = if ps_norm / (1.0 - @math.pow(1.0 - cs, 2.0 * gen_f)).sqrt() <
      (1.4 + 2.0 / (nf + 1.0)) * chi_n {
      1.0
    } else {
      0.0
    }
    // Evolution path pc
    let cc_factor = (cc * (2.0 - cc) * mu_eff).sqrt()
    for i = 0; i < n; i = i + 1 {
      pc[i] = (1.0 - cc) * pc[i] + h_sig * cc_factor * y_w[i]
    }
    // Rank-1 + Rank-mu covariance update
    let c1_adj = c1 * (1.0 - h_sig) * cc * (2.0 - cc)
    let keep_c = 1.0 - c1 - cmu + c1_adj
    for i = 0; i < n; i = i + 1 {
      for j = i; j < n; j = j + 1 {
        let mut rmu = 0.0
        for k = 0; k < mu; k = k + 1 {
          let idx = order[k]
          rmu += weights[k] * ys[idx][i] * ys[idx][j]
        }
        let val = keep_c * cov.unsafe_get(i, j) + c1 * pc[i] * pc[j] + cmu * rmu
        cov.unsafe_set(i, j, val)
        cov.unsafe_set(j, i, val)
      }
    }
    // Step-size adaptation
    sigma *= @math.exp((cs / damps) * (ps_norm / chi_n - 1.0))
    // Eigendecomposition of C
    let eig = @linalg.eigh(cov)
    b_mat = eig.eigenvectors
    let mut max_d = 0.0
    for i = 0; i < n; i = i + 1 {
      let di = @cmp.maximum(1.0e-12, eig.eigenvalues[i]).sqrt()
      d_vec[i] = di
      if di > max_d { max_d = di }
    }
    // Convergence check: step size & population fitness spread
    let f_spread = (fs[order[lam - 1]] - fs[order[0]]).abs()
    if sigma * max_d < tol && f_spread < tol {
      converged = true
      break
    }
  }
  {
    x: best_x,
    fun: best_f,
    grad: [],
    grad_norm: 0.0,
    n_iter,
    n_fev,
    converged,
    status: if converged {
      TerminationReason::FunctionTolerance
    } else {
      TerminationReason::MaxIterations
    },
  }
}

///|
/// Result of NSGA-II multi-objective evolutionary optimization.
#derive(Debug)
pub struct MultiObjResult {
  pareto_x : Array[Array[Double]]
  pareto_f : Array[Array[Double]]
  population_x : Array[Array[Double]]
  population_f : Array[Array[Double]]
  n_gen : Int
  n_fev : Int
}

///|
fn dominates(a : Array[Double], b : Array[Double]) -> Bool {
  let mut strictly_better = false
  for i = 0; i < a.length(); i = i + 1 {
    if a[i] > b[i] {
      return false
    }
    if a[i] < b[i] {
      strictly_better = true
    }
  }
  strictly_better
}

///|
/// Fast non-dominated sorting returning `(fronts, ranks)`.
fn fast_non_dominated_sort(
  fits : Array[Array[Double]],
) -> (Array[Array[Int]], Array[Int]) {
  let n = fits.length()
  let s_list : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let n_dom = Array::make(n, 0)
  let ranks = Array::make(n, 0)
  let fronts : Array[Array[Int]] = [[]]
  for p = 0; p < n; p = p + 1 {
    for q = 0; q < n; q = q + 1 {
      if p == q { continue }
      if dominates(fits[p], fits[q]) {
        s_list[p].push(q)
      } else if dominates(fits[q], fits[p]) {
        n_dom[p] = n_dom[p] + 1
      }
    }
    if n_dom[p] == 0 {
      ranks[p] = 0
      fronts[0].push(p)
    }
  }
  let mut cur = 0
  while cur < fronts.length() && !fronts[cur].is_empty() {
    let nxt : Array[Int] = []
    for p in fronts[cur] {
      for q in s_list[p] {
        n_dom[q] = n_dom[q] - 1
        if n_dom[q] == 0 {
          ranks[q] = cur + 1
          nxt.push(q)
        }
      }
    }
    if !nxt.is_empty() {
      fronts.push(nxt)
    }
    cur += 1
  }
  (fronts, ranks)
}

///|
fn crowding_distance(
  front : Array[Int],
  fits : Array[Array[Double]],
) -> Map[Int, Double] {
  let dist : Map[Int, Double] = Map([])
  let k = front.length()
  for idx in front {
    dist[idx] = 0.0
  }
  if k <= 2 {
    for idx in front {
      dist[idx] = 1.0e300
    }
    return dist
  }
  let m = fits[front[0]].length()
  for obj = 0; obj < m; obj = obj + 1 {
    let sorted = front.copy()
    sorted.sort_by(fn(a, b) {
      let va = fits[a][obj]
      let vb = fits[b][obj]
      if va < vb { -1 } else if va > vb { 1 } else { 0 }
    })
    dist[sorted[0]] = 1.0e300
    dist[sorted[k - 1]] = 1.0e300
    let span = fits[sorted[k - 1]][obj] - fits[sorted[0]][obj]
    if span > 1.0e-30 {
      for i = 1; i < k - 1; i = i + 1 {
        let prev_d = dist.get(sorted[i]).unwrap_or(0.0)
        if prev_d < 1.0e299 {
          dist[sorted[i]] = prev_d + (fits[sorted[i + 1]][obj] - fits[sorted[i - 1]][obj]) / span
        }
      }
    }
  }
  dist
}

///|
/// NSGA-II multi-objective evolutionary minimization over box bounds `[lower, upper]`.
/// `objectives(x)` returns a vector of `M >= 2` objective values to simultaneously minimize.
pub fn nsga2(
  objectives : (Array[Double]) -> Array[Double],
  lower : Array[Double],
  upper : Array[Double],
  pop_size? : Int = 60,
  n_gen? : Int = 80,
  crossover_prob? : Double = 0.9,
  mutation_prob? : Double,
  seed? : UInt64 = 42UL,
) -> MultiObjResult raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || upper.length() != d {
    raise @numeric.InvalidDimension("nsga2: lower and upper bounds mismatch")
  }
  for i = 0; i < d; i = i + 1 {
    if lower[i] >= upper[i] {
      raise @numeric.InvalidInput("nsga2: lower[i] must be < upper[i]")
    }
  }
  let npop = @cmp.maximum(8, pop_size)
  let p_mut = match mutation_prob {
    Some(p) => p
    None => 1.0 / d.to_double()
  }
  let rng = EvoRng::new(seed)
  let eta_c = 15.0
  let eta_m = 20.0

  let mut pop_x : Array[Array[Double]] = Array::makei(npop, fn(_) {
    Array::makei(d, fn(j) { lower[j] + rng.uniform() * (upper[j] - lower[j]) })
  })
  let mut pop_f : Array[Array[Double]] = Array::makei(npop, fn(i) { objectives(pop_x[i]) })
  let mut n_fev = npop

  for _g = 0; _g < n_gen; _g = _g + 1 {
    let (fronts, ranks) = fast_non_dominated_sort(pop_f)
    let crowd = Array::make(npop, 0.0)
    for fr in fronts {
      let cd = crowding_distance(fr, pop_f)
      for idx in fr {
        crowd[idx] = cd.get(idx).unwrap_or(0.0)
      }
    }
    // Binary tournament selection helper
    let select_one = fn() -> Int {
      let a = (rng.uniform() * npop.to_double()).to_int() % npop
      let b = (rng.uniform() * npop.to_double()).to_int() % npop
      if ranks[a] < ranks[b] {
        a
      } else if ranks[b] < ranks[a] {
        b
      } else if crowd[a] >= crowd[b] {
        a
      } else {
        b
      }
    }
    // Generate offspring via SBX crossover & polynomial mutation
    let off_x : Array[Array[Double]] = []
    let off_f : Array[Array[Double]] = []
    while off_x.length() < npop {
      let p1 = pop_x[select_one()]
      let p2 = pop_x[select_one()]
      let c1 = p1.copy()
      let c2 = p2.copy()
      if rng.uniform() < crossover_prob {
        for j = 0; j < d; j = j + 1 {
          if rng.uniform() <= 0.5 && (p1[j] - p2[j]).abs() > 1.0e-14 {
            let u = rng.uniform()
            let beta = if u <= 0.5 {
              @math.pow(2.0 * u, 1.0 / (eta_c + 1.0))
            } else {
              @math.pow(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta_c + 1.0))
            }
            c1[j] = @numeric.clamp(0.5 * ((1.0 + beta) * p1[j] + (1.0 - beta) * p2[j]), lower[j], upper[j])
            c2[j] = @numeric.clamp(0.5 * ((1.0 - beta) * p1[j] + (1.0 + beta) * p2[j]), lower[j], upper[j])
          }
        }
      }
      // Polynomial mutation on both children
      let mutate = fn(child : Array[Double]) -> Unit {
        for j = 0; j < d; j = j + 1 {
          if rng.uniform() < p_mut {
            let u = rng.uniform()
            let delta = if u < 0.5 {
              @math.pow(2.0 * u, 1.0 / (eta_m + 1.0)) - 1.0
            } else {
              1.0 - @math.pow(2.0 * (1.0 - u), 1.0 / (eta_m + 1.0))
            }
            child[j] = @numeric.clamp(child[j] + delta * (upper[j] - lower[j]), lower[j], upper[j])
          }
        }
      }
      mutate(c1)
      off_x.push(c1)
      off_f.push(objectives(c1))
      n_fev += 1
      if off_x.length() < npop {
        mutate(c2)
        off_x.push(c2)
        off_f.push(objectives(c2))
        n_fev += 1
      }
    }
    // Combine parent + offspring and select next generation of size npop
    let comb_x = pop_x.copy()
    let comb_f = pop_f.copy()
    for i = 0; i < off_x.length(); i = i + 1 {
      comb_x.push(off_x[i])
      comb_f.push(off_f[i])
    }
    let (c_fronts, _) = fast_non_dominated_sort(comb_f)
    let next_x : Array[Array[Double]] = []
    let next_f : Array[Array[Double]] = []
    for fr in c_fronts {
      if next_x.length() + fr.length() <= npop {
        for idx in fr {
          next_x.push(comb_x[idx])
          next_f.push(comb_f[idx])
        }
      } else {
        let cd = crowding_distance(fr, comb_f)
        let sorted = fr.copy()
        sorted.sort_by(fn(a, b) {
          let da = cd.get(a).unwrap_or(0.0)
          let db = cd.get(b).unwrap_or(0.0)
          if db > da { 1 } else if db < da { -1 } else { 0 }
        })
        let rem = npop - next_x.length()
        for i = 0; i < rem; i = i + 1 {
          let idx = sorted[i]
          next_x.push(comb_x[idx])
          next_f.push(comb_f[idx])
        }
        break
      }
    }
    pop_x = next_x
    pop_f = next_f
  }

  let (final_fronts, _) = fast_non_dominated_sort(pop_f)
  let pareto_x : Array[Array[Double]] = []
  let pareto_f : Array[Array[Double]] = []
  if !final_fronts.is_empty() {
    for idx in final_fronts[0] {
      pareto_x.push(pop_x[idx].copy())
      pareto_f.push(pop_f[idx].copy())
    }
  }
  {
    pareto_x,
    pareto_f,
    population_x: pop_x,
    population_f: pop_f,
    n_gen,
    n_fev,
  }
}
