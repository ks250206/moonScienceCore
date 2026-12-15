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

  let mean = FixedArray::makei(n, fn(i) { x0[i] })
  let has_bounds = match bounds {
    Some(_) => true
    None => false
  }
  let lo_has = FixedArray::make(n, false)
  let lo_val = FixedArray::make(n, 0.0)
  let hi_has = FixedArray::make(n, false)
  let hi_val = FixedArray::make(n, 0.0)
  match bounds {
    Some(b) =>
      for i = 0; i < n; i = i + 1 {
        match b.lower[i] {
          Some(lo) => {
            lo_has[i] = true
            lo_val[i] = lo
            if mean[i] < lo {
              mean[i] = lo
            }
          }
          None => ()
        }
        match b.upper[i] {
          Some(hi) => {
            hi_has[i] = true
            hi_val[i] = hi
            if mean[i] > hi {
              mean[i] = hi
            }
          }
          None => ()
        }
      }
    None => ()
  }
  let mut sigma = sigma0
  let pc = FixedArray::make(n, 0.0)
  let ps = FixedArray::make(n, 0.0)
  let cov = @matrix.Matrix::identity(n)
  let cov_raw = cov.raw_data()
  let mut b_mat = @matrix.Matrix::identity(n)
  let d_vec = FixedArray::make(n, 1.0)
  let mut max_d = 1.0
  let rng = EvoRng::new(seed)

  // Hansen lazy eigendecomposition interval: O(n^2) amortized per generation
  let eigen_interval = @cmp.maximum(
    1,
    (1.0 / (10.0 * nf * (c1 + cmu))).to_int(),
  )
  let mut last_eigen_gen = 0

  // Reusable flat workspaces allocated once
  let zs_flat = FixedArray::make(lam * n, 0.0)
  let ys_flat = FixedArray::make(lam * n, 0.0)
  let xs_flat = FixedArray::make(lam * n, 0.0)
  let fs = FixedArray::make(lam, 0.0)
  let order = Array::makei(lam, fn(i) { i })
  let dz_buf = FixedArray::make(n, 0.0)
  let x_cand = Array::make(n, 0.0)
  let old_mean = FixedArray::make(n, 0.0)
  let y_w = FixedArray::make(n, 0.0)
  let z_w = FixedArray::make(n, 0.0)
  let bz_w = FixedArray::make(n, 0.0)

  let mut best_x = Array::makei(n, fn(i) { mean[i] })
  let mut best_f = f(best_x)
  let mut n_fev = 1
  let mut n_iter = 0
  let mut converged = false
  let cs_factor = (cs * (2.0 - cs) * mu_eff).sqrt()
  let cc_factor = (cc * (2.0 - cc) * mu_eff).sqrt()
  let h_sig_thresh = (1.4 + 2.0 / (nf + 1.0)) * chi_n

  for gen = 0; gen < max_gen; gen = gen + 1 {
    n_iter = gen + 1
    let b_raw = b_mat.raw_data()
    let inv_sigma = 1.0 / sigma
    // Sample lambda candidates x_k = mean + sigma * B * D * z_k
    for k = 0; k < lam; k = k + 1 {
      let koff = k * n
      for i = 0; i < n; i = i + 1 {
        let zi = rng.normal()
        zs_flat.unsafe_set(koff + i, zi)
        dz_buf.unsafe_set(i, d_vec.unsafe_get(i) * zi)
      }
      for i = 0; i < n; i = i + 1 {
        let brow = i * n
        let mut yi = 0.0
        for j = 0; j < n; j = j + 1 {
          yi += b_raw.unsafe_get(brow + j) * dz_buf.unsafe_get(j)
        }
        let mut xi = mean.unsafe_get(i) + sigma * yi
        if has_bounds {
          if lo_has.unsafe_get(i) && xi < lo_val.unsafe_get(i) {
            xi = lo_val.unsafe_get(i)
            yi = (xi - mean.unsafe_get(i)) * inv_sigma
          } else if hi_has.unsafe_get(i) && xi > hi_val.unsafe_get(i) {
            xi = hi_val.unsafe_get(i)
            yi = (xi - mean.unsafe_get(i)) * inv_sigma
          }
        }
        ys_flat.unsafe_set(koff + i, yi)
        xs_flat.unsafe_set(koff + i, xi)
        x_cand[i] = xi
      }
      let fk = f(x_cand)
      n_fev += 1
      if fk < best_f {
        best_f = fk
        best_x = x_cand.copy()
      }
      fs.unsafe_set(k, fk)
    }
    // Sort indices by ascending fitness
    for i = 0; i < lam; i = i + 1 {
      order[i] = i
    }
    order.sort_by(fn(a, b) {
      let fa = fs.unsafe_get(a)
      let fb = fs.unsafe_get(b)
      if fa < fb { -1 } else if fa > fb { 1 } else { 0 }
    })
    // Recombine mean
    for i = 0; i < n; i = i + 1 {
      old_mean.unsafe_set(i, mean.unsafe_get(i))
      let mut m_i = 0.0
      let mut z_i = 0.0
      for k = 0; k < mu; k = k + 1 {
        let koff = order[k] * n
        let wk = weights[k]
        m_i += wk * xs_flat.unsafe_get(koff + i)
        z_i += wk * zs_flat.unsafe_get(koff + i)
      }
      mean.unsafe_set(i, m_i)
      y_w.unsafe_set(i, (m_i - old_mean.unsafe_get(i)) * inv_sigma)
      z_w.unsafe_set(i, z_i)
    }
    // Conjugate evolution path ps (in isotropic coordinates: C^{-1/2} y_w = B z_w)
    let mut ps_norm2 = 0.0
    for i = 0; i < n; i = i + 1 {
      let brow = i * n
      let mut acc = 0.0
      for j = 0; j < n; j = j + 1 {
        acc += b_raw.unsafe_get(brow + j) * z_w.unsafe_get(j)
      }
      bz_w.unsafe_set(i, acc)
      let psi = (1.0 - cs) * ps.unsafe_get(i) + cs_factor * acc
      ps.unsafe_set(i, psi)
      ps_norm2 += psi * psi
    }
    let ps_norm = ps_norm2.sqrt()
    let gen_f = (gen + 1).to_double()
    let h_sig = if ps_norm / (1.0 - @math.pow(1.0 - cs, 2.0 * gen_f)).sqrt() <
      h_sig_thresh {
      1.0
    } else {
      0.0
    }
    // Evolution path pc
    for i = 0; i < n; i = i + 1 {
      pc.unsafe_set(
        i,
        (1.0 - cc) * pc.unsafe_get(i) + h_sig * cc_factor * y_w.unsafe_get(i),
      )
    }
    // Rank-1 + Rank-mu covariance update (k-outer rank-mu for sequential ys_flat reads)
    let c1_adj = c1 * (1.0 - h_sig) * cc * (2.0 - cc)
    let keep_c = 1.0 - c1 - cmu + c1_adj
    for i = 0; i < n; i = i + 1 {
      let c1_pci = c1 * pc.unsafe_get(i)
      let crow = i * n
      for j = i; j < n; j = j + 1 {
        cov_raw.unsafe_set(
          crow + j,
          keep_c * cov_raw.unsafe_get(crow + j) + c1_pci * pc.unsafe_get(j),
        )
      }
    }
    for k = 0; k < mu; k = k + 1 {
      let koff = order[k] * n
      let cmu_wk = cmu * weights[k]
      for i = 0; i < n; i = i + 1 {
        let w_yki = cmu_wk * ys_flat.unsafe_get(koff + i)
        let crow = i * n
        for j = i; j < n; j = j + 1 {
          cov_raw.unsafe_set(
            crow + j,
            cov_raw.unsafe_get(crow + j) + w_yki * ys_flat.unsafe_get(koff + j),
          )
        }
      }
    }
    for i = 0; i < n; i = i + 1 {
      let crow = i * n
      for j = i + 1; j < n; j = j + 1 {
        cov_raw.unsafe_set(j * n + i, cov_raw.unsafe_get(crow + j))
      }
    }
    // Step-size adaptation
    sigma *= @math.exp((cs / damps) * (ps_norm / chi_n - 1.0))
    // Lazy eigendecomposition of C every eigen_interval generations
    if gen - last_eigen_gen >= eigen_interval || gen == 0 {
      last_eigen_gen = gen
      let eig = @linalg.eigh(cov)
      b_mat = eig.eigenvectors
      max_d = 0.0
      for i = 0; i < n; i = i + 1 {
        let di = @cmp.maximum(1.0e-12, eig.eigenvalues[i]).sqrt()
        d_vec.unsafe_set(i, di)
        if di > max_d {
          max_d = di
        }
      }
    }
    // Convergence check: step size & population fitness spread
    let f_spread = (fs.unsafe_get(order[lam - 1]) - fs.unsafe_get(order[0])).abs()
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
/// Uses O(N log N) sweep with binary search when `M == 2` and symmetric pair loop `q = p + 1 .. n` for `M >= 3`.
fn fast_non_dominated_sort(
  fits : Array[Array[Double]],
) -> (Array[Array[Int]], FixedArray[Int]) {
  let n = fits.length()
  let ranks = FixedArray::make(n, 0)
  if n == 0 {
    return ([], ranks)
  }
  let m = fits[0].length()
  if m == 2 {
    // O(N log N) 2D sweep: sort ascending by (f0, f1), binary-search front by last_f1
    let order = Array::makei(n, fn(i) { i })
    order.sort_by(fn(a, b) {
      let fa = fits[a]
      let fb = fits[b]
      if fa[0] < fb[0] {
        -1
      } else if fa[0] > fb[0] {
        1
      } else if fa[1] < fb[1] {
        -1
      } else if fa[1] > fb[1] {
        1
      } else {
        0
      }
    })
    let fronts : Array[Array[Int]] = []
    let last_f1 : Array[Double] = []
    let mut prev_f0 = 0.0 / 0.0
    let mut prev_f1 = 0.0 / 0.0
    let mut prev_rank = 0
    for idx in order {
      let f0 = fits[idx][0]
      let f1 = fits[idx][1]
      if f0 == prev_f0 && f1 == prev_f1 {
        ranks[idx] = prev_rank
        fronts[prev_rank].push(idx)
        continue
      }
      // Binary search for smallest front k with last_f1[k] > f1
      let nf = last_f1.length()
      let mut lo = 0
      let mut hi = nf
      while lo < hi {
        let mid = (lo + hi) >> 1
        if last_f1[mid] > f1 {
          hi = mid
        } else {
          lo = mid + 1
        }
      }
      if lo == nf {
        fronts.push([idx])
        last_f1.push(f1)
      } else {
        fronts[lo].push(idx)
        last_f1[lo] = f1
      }
      ranks[idx] = lo
      prev_f0 = f0
      prev_f1 = f1
      prev_rank = lo
    }
    return (fronts, ranks)
  }
  let s_list : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let n_dom = FixedArray::make(n, 0)
  let fronts : Array[Array[Int]] = [[]]
  for p = 0; p < n; p = p + 1 {
    let fp = fits[p]
    for q = p + 1; q < n; q = q + 1 {
      let fq = fits[q]
      if dominates(fp, fq) {
        s_list[p].push(q)
        n_dom[q] = n_dom[q] + 1
      } else if dominates(fq, fp) {
        s_list[q].push(p)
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
/// Computes crowding distances for a single front directly into flat `dist[idx]` (zero Map allocations).
fn crowding_distance_into(
  front : Array[Int],
  fits : Array[Array[Double]],
  dist : FixedArray[Double],
) -> Unit {
  let k = front.length()
  if k == 0 {
    return
  }
  if k <= 2 {
    for idx in front {
      dist[idx] = 1.0e300
    }
    return
  }
  for idx in front {
    dist[idx] = 0.0
  }
  let m = fits[front[0]].length()
  let sorted = front.copy()
  for obj = 0; obj < m; obj = obj + 1 {
    sorted.sort_by(fn(a, b) {
      let va = fits[a][obj]
      let vb = fits[b][obj]
      if va < vb { -1 } else if va > vb { 1 } else { 0 }
    })
    dist[sorted[0]] = 1.0e300
    dist[sorted[k - 1]] = 1.0e300
    let span = fits[sorted[k - 1]][obj] - fits[sorted[0]][obj]
    if span > 1.0e-30 {
      let inv_span = 1.0 / span
      for i = 1; i < k - 1; i = i + 1 {
        let idx = sorted[i]
        let prev_d = dist[idx]
        if prev_d < 1.0e299 {
          dist[idx] = prev_d +
            (fits[sorted[i + 1]][obj] - fits[sorted[i - 1]][obj]) * inv_span
        }
      }
    }
  }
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
  let inv_eta_c1 = 1.0 / (eta_c + 1.0)
  let inv_eta_m1 = 1.0 / (eta_m + 1.0)

  let mut pop_x : Array[Array[Double]] = Array::makei(npop, fn(_) {
    Array::makei(d, fn(j) { lower[j] + rng.uniform() * (upper[j] - lower[j]) })
  })
  let mut pop_f : Array[Array[Double]] = Array::makei(npop, fn(i) {
    objectives(pop_x[i])
  })
  let mut n_fev = npop

  // Compute initial ranks and crowding distances once before the generation loop
  let (init_fronts, init_ranks) = fast_non_dominated_sort(pop_f)
  let mut ranks = init_ranks
  let mut crowd = FixedArray::make(npop, 0.0)
  for fr in init_fronts {
    crowding_distance_into(fr, pop_f, crowd)
  }
  let comb_crowd = FixedArray::make(2 * npop, 0.0)

  for _g = 0; _g < n_gen; _g = _g + 1 {
    // Binary tournament selection helper using ranks & crowd from previous selection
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
    let off_x : Array[Array[Double]] = Array(capacity=npop)
    let off_f : Array[Array[Double]] = Array(capacity=npop)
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
              @math.pow(2.0 * u, inv_eta_c1)
            } else {
              @math.pow(1.0 / (2.0 * (1.0 - u)), inv_eta_c1)
            }
            c1[j] = @numeric.clamp(
              0.5 * ((1.0 + beta) * p1[j] + (1.0 - beta) * p2[j]),
              lower[j],
              upper[j],
            )
            c2[j] = @numeric.clamp(
              0.5 * ((1.0 - beta) * p1[j] + (1.0 + beta) * p2[j]),
              lower[j],
              upper[j],
            )
          }
        }
      }
      // Polynomial mutation on both children
      let mutate = fn(child : Array[Double]) -> Unit {
        for j = 0; j < d; j = j + 1 {
          if rng.uniform() < p_mut {
            let u = rng.uniform()
            let delta = if u < 0.5 {
              @math.pow(2.0 * u, inv_eta_m1) - 1.0
            } else {
              1.0 - @math.pow(2.0 * (1.0 - u), inv_eta_m1)
            }
            child[j] = @numeric.clamp(
              child[j] + delta * (upper[j] - lower[j]),
              lower[j],
              upper[j],
            )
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
    // Combine parent + offspring and select next generation of size npop (single sort per generation!)
    let comb_x : Array[Array[Double]] = Array(capacity=2 * npop)
    let comb_f : Array[Array[Double]] = Array(capacity=2 * npop)
    for i = 0; i < npop; i = i + 1 {
      comb_x.push(pop_x[i])
      comb_f.push(pop_f[i])
    }
    for i = 0; i < off_x.length(); i = i + 1 {
      comb_x.push(off_x[i])
      comb_f.push(off_f[i])
    }
    let (c_fronts, _) = fast_non_dominated_sort(comb_f)
    let next_x : Array[Array[Double]] = Array(capacity=npop)
    let next_f : Array[Array[Double]] = Array(capacity=npop)
    let next_ranks = FixedArray::make(npop, 0)
    let next_crowd = FixedArray::make(npop, 0.0)
    for fr_idx = 0; fr_idx < c_fronts.length(); fr_idx = fr_idx + 1 {
      let fr = c_fronts[fr_idx]
      crowding_distance_into(fr, comb_f, comb_crowd)
      if next_x.length() + fr.length() <= npop {
        for idx in fr {
          let pos = next_x.length()
          next_x.push(comb_x[idx])
          next_f.push(comb_f[idx])
          next_ranks[pos] = fr_idx
          next_crowd[pos] = comb_crowd[idx]
        }
      } else {
        let sorted = fr.copy()
        sorted.sort_by(fn(a, b) {
          let da = comb_crowd[a]
          let db = comb_crowd[b]
          if db > da { 1 } else if db < da { -1 } else { 0 }
        })
        let rem = npop - next_x.length()
        for i = 0; i < rem; i = i + 1 {
          let idx = sorted[i]
          let pos = next_x.length()
          next_x.push(comb_x[idx])
          next_f.push(comb_f[idx])
          next_ranks[pos] = fr_idx
          next_crowd[pos] = comb_crowd[idx]
        }
        break
      }
    }
    pop_x = next_x
    pop_f = next_f
    ranks = next_ranks
    crowd = next_crowd
  }

  let pareto_x : Array[Array[Double]] = []
  let pareto_f : Array[Array[Double]] = []
  for i = 0; i < npop; i = i + 1 {
    if ranks[i] == 0 {
      pareto_x.push(pop_x[i].copy())
      pareto_f.push(pop_f[i].copy())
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
