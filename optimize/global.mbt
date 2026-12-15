///|
/// Global Differential Evolution and general box-bounded Linear Programming (`linprog_bounded`).

///|
/// General box-bounded Linear Programming: minimizes `c^T * x` subject to
/// `A_ub * x <= b_ub`, `A_eq * x = b_eq`, and arbitrary `bounds` (`lower[i] <= x[i] <= upper[i]`,
/// including negative or unbounded/free variables). Automatically transforms to standard form.
pub fn linprog_bounded(
  c : Array[Double],
  a_ub : @matrix.Matrix,
  b_ub : Array[Double],
  bounds : Bounds,
  a_eq? : @matrix.Matrix,
  b_eq? : Array[Double],
  max_iter? : Int = 2000,
) -> OptimizeResult raise @numeric.NumericError {
  let n = c.length()
  if bounds.lower.length() != n || bounds.upper.length() != n {
    raise @numeric.InvalidDimension("linprog_bounded: bounds length mismatch")
  }
  let var_pos = Array::make(n, -1)
  let var_neg = Array::make(n, -1)
  let shift = Array::make(n, 0.0)
  let mut n_std = 0
  let extra_ub_rows : Array[(Int, Double, Double)] = []
  for j = 0; j < n; j = j + 1 {
    match (bounds.lower[j], bounds.upper[j]) {
      (Some(lo), Some(hi)) => {
        shift[j] = lo
        var_pos[j] = n_std
        extra_ub_rows.push((n_std, 1.0, hi - lo))
        n_std += 1
      }
      (Some(lo), None) => {
        shift[j] = lo
        var_pos[j] = n_std
        n_std += 1
      }
      (None, Some(hi)) => {
        shift[j] = hi
        var_neg[j] = n_std
        n_std += 1
      }
      (None, None) => {
        var_pos[j] = n_std
        var_neg[j] = n_std + 1
        n_std += 2
      }
    }
  }
  let c_std = Array::make(n_std, 0.0)
  let mut c_offset = 0.0
  for j = 0; j < n; j = j + 1 {
    c_offset += c[j] * shift[j]
    if var_pos[j] >= 0 {
      c_std[var_pos[j]] = c[j]
    }
    if var_neg[j] >= 0 {
      c_std[var_neg[j]] = -c[j]
    }
  }
  let m_ub = a_ub.rows()
  let total_ub = m_ub + extra_ub_rows.length()
  let aub_std = @matrix.Matrix::zeros(total_ub, n_std)
  let bub_std = Array::make(total_ub, 0.0)
  for i = 0; i < m_ub; i = i + 1 {
    let mut rhs = b_ub[i]
    for j = 0; j < n; j = j + 1 {
      let aij = a_ub.unsafe_get(i, j)
      rhs -= aij * shift[j]
      if var_pos[j] >= 0 {
        aub_std.unsafe_set(i, var_pos[j], aij)
      }
      if var_neg[j] >= 0 {
        aub_std.unsafe_set(i, var_neg[j], -aij)
      }
    }
    bub_std[i] = rhs
  }
  for k = 0; k < extra_ub_rows.length(); k = k + 1 {
    let (col, coeff, rhs) = extra_ub_rows[k]
    aub_std.unsafe_set(m_ub + k, col, coeff)
    bub_std[m_ub + k] = rhs
  }
  let lp_res = match (a_eq, b_eq) {
    (Some(ae), Some(be)) => {
      let m_eq = ae.rows()
      let aeq_std = @matrix.Matrix::zeros(m_eq, n_std)
      let beq_std = Array::make(m_eq, 0.0)
      for i = 0; i < m_eq; i = i + 1 {
        let mut rhs = be[i]
        for j = 0; j < n; j = j + 1 {
          let aij = ae.unsafe_get(i, j)
          rhs -= aij * shift[j]
          if var_pos[j] >= 0 {
            aeq_std.unsafe_set(i, var_pos[j], aij)
          }
          if var_neg[j] >= 0 {
            aeq_std.unsafe_set(i, var_neg[j], -aij)
          }
        }
        beq_std[i] = rhs
      }
      linprog(c_std, aub_std, bub_std, a_eq=aeq_std, b_eq=beq_std, max_iter~)
    }
    _ => linprog(c_std, aub_std, bub_std, max_iter~)
  }
  let x_out = Array::makei(n, fn(j) {
    let mut v = shift[j]
    if var_pos[j] >= 0 {
      v += lp_res.x[var_pos[j]]
    }
    if var_neg[j] >= 0 {
      v -= lp_res.x[var_neg[j]]
    }
    v
  })
  {
    x: x_out,
    fun: lp_res.fun + c_offset,
    grad: c.copy(),
    grad_norm: vec_inf_norm(c),
    n_iter: lp_res.n_iter,
    n_fev: lp_res.n_fev,
    converged: lp_res.converged,
    status: lp_res.status,
  }
}

///|
/// Global derivative-free optimization via Differential Evolution over box `[lower, upper]` —
/// ideal for multimodal XRR multilayer, EIS, and Rietveld global search.
pub fn differential_evolution(
  f : (Array[Double]) -> Double,
  lower : Array[Double],
  upper : Array[Double],
  pop_size? : Int = 30,
  max_gen? : Int = 200,
  f_weight? : Double = 0.7,
  crossover? : Double = 0.8,
  tol? : Double = 1.0e-7,
  seed? : UInt64 = 42UL,
) -> OptimizeResult raise @numeric.NumericError {
  let d = lower.length()
  if d == 0 || d != upper.length() || pop_size < 4 {
    raise @numeric.InvalidInput("differential_evolution: invalid bounds or pop_size")
  }
  for j = 0; j < d; j = j + 1 {
    if lower[j] >= upper[j] {
      raise @numeric.InvalidInput("differential_evolution: lower[\{j}] >= upper[\{j}]")
    }
  }
  let mut state = if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed }
  let next_u = fn() -> Double {
    state = state ^ (state >> 12)
    state = state ^ (state << 25)
    state = state ^ (state >> 27)
    ((state * 0x2545F4914F6CDD1DUL) >> 11).to_double() * (1.0 / 9007199254740992.0)
  }
  let next_int = fn(bound : Int) -> Int {
    state = state ^ (state >> 12)
    state = state ^ (state << 25)
    state = state ^ (state >> 27)
    ((state * 0x2545F4914F6CDD1DUL) % bound.to_uint64()).to_int()
  }
  let pop = Array::makei(pop_size, fn(_) {
    Array::makei(d, fn(j) { lower[j] + next_u() * (upper[j] - lower[j]) })
  })
  let fvals = Array::makei(pop_size, fn(i) { f(pop[i].copy()) })
  let mut n_fev = pop_size
  let mut best_idx = 0
  for i = 1; i < pop_size; i = i + 1 {
    if fvals[i] < fvals[best_idx] {
      best_idx = i
    }
  }
  let mut gen = 0
  let mut converged = false
  let mut status = TerminationReason::MaxIterations
  let mut trial = Array::make(d, 0.0)
  while gen < max_gen {
    gen += 1
    let mut f_mean = 0.0
    for fv in fvals { f_mean += fv }
    f_mean /= pop_size.to_double()
    let mut f_var = 0.0
    for fv in fvals { f_var += (fv - f_mean) * (fv - f_mean) }
    if (f_var / pop_size.to_double()).sqrt() <= tol * (1.0 + f_mean.abs()) {
      converged = true
      status = TerminationReason::FunctionTolerance
      break
    }
    for i = 0; i < pop_size; i = i + 1 {
      let mut r1 = next_int(pop_size)
      while r1 == i { r1 = next_int(pop_size) }
      let mut r2 = next_int(pop_size)
      while r2 == i || r2 == r1 { r2 = next_int(pop_size) }
      let mut r3 = next_int(pop_size)
      while r3 == i || r3 == r1 || r3 == r2 { r3 = next_int(pop_size) }
      let j_rand = next_int(d)
      let f_eff = f_weight * (0.5 + 0.5 * next_u())
      let pop_best = pop[best_idx]
      let pop_r1 = pop[r1]
      let pop_r2 = pop[r2]
      let pop_r3 = pop[r3]
      let pop_i = pop[i]
      for j = 0; j < d; j = j + 1 {
        if j == j_rand || next_u() < crossover {
          let base = 0.5 * (pop_best.unsafe_get(j) + pop_r1.unsafe_get(j))
          let v = base + f_eff * (pop_r2.unsafe_get(j) - pop_r3.unsafe_get(j))
          trial.unsafe_set(j, @numeric.clamp(v, lower.unsafe_get(j), upper.unsafe_get(j)))
        } else {
          trial.unsafe_set(j, pop_i.unsafe_get(j))
        }
      }
      let ft = f(trial.copy())
      n_fev += 1
      if ft <= fvals[i] {
        pop[i] = trial
        trial = pop_i
        fvals[i] = ft
        if ft < fvals[best_idx] {
          best_idx = i
        }
      }
    }
  }
  let best_x = pop[best_idx].copy()
  let g = @numeric.numerical_gradient(f, best_x)
  {
    x: best_x,
    fun: fvals[best_idx],
    grad: g,
    grad_norm: vec_inf_norm(g),
    n_iter: gen,
    n_fev,
    converged,
    status,
  }
}
