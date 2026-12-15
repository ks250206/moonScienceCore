///|
/// Fixed-point mixing accelerators for self-consistent field (SCF) cycles and nonlinear PDEs:
/// - `AndersonMixer` & `anderson_mixing`: Pulay DIIS / Anderson Type-II acceleration
/// - `BroydenMixer` & `broyden_mixing`: Johnson (1988) modified Broyden's second method
/// - `kerker_precondition`: Kerker reciprocal-space charge-sloshing preconditioner

///|
/// Result of a fixed-point mixing solver `x = g(x)`.
#derive(Debug)
pub struct MixingResult {
  x : Array[Double]
  residual_norm : Double
  iterations : Int
  converged : Bool
}

///|
fn vec_dot_fixed(
  a : FixedArray[Double],
  b : FixedArray[Double],
  n : Int,
) -> Double {
  let mut s0 = 0.0
  let mut s1 = 0.0
  let mut s2 = 0.0
  let mut s3 = 0.0
  let mut i = 0
  while i + 3 < n {
    s0 += a.unsafe_get(i) * b.unsafe_get(i)
    s1 += a.unsafe_get(i + 1) * b.unsafe_get(i + 1)
    s2 += a.unsafe_get(i + 2) * b.unsafe_get(i + 2)
    s3 += a.unsafe_get(i + 3) * b.unsafe_get(i + 3)
    i += 4
  }
  let mut s = s0 + s1 + (s2 + s3)
  while i < n {
    s += a.unsafe_get(i) * b.unsafe_get(i)
    i += 1
  }
  s
}

///|
/// Stateful Anderson Type-II (Pulay DIIS) fixed-point mixer.
/// Given input iterate `x_in` and fixed-point evaluation `f_out = g(x_in)`,
/// forms residual `r = f_out - x_in` and minimizes `||r_curr - dR * gamma||^2 + reg * s * ||gamma||^2`
/// over the last `m` steps to produce an accelerated next iterate.
pub struct AndersonMixer {
  m : Int
  beta : Double
  reg : Double
  priv mut count : Int
  priv mut head : Int
  priv mut dim : Int
  priv mut x_hist : FixedArray[FixedArray[Double]]
  priv mut r_hist : FixedArray[FixedArray[Double]]
  priv mut dxs : FixedArray[FixedArray[Double]]
  priv mut drs : FixedArray[FixedArray[Double]]
  priv mut r_curr : FixedArray[Double]
}

///|
/// Create a new `AndersonMixer` with history depth `m` (default `6`),
/// linear mixing factor `beta` (default `0.5`, must be finite and > 0),
/// and relative Tikhonov regularization `reg` (default `1.0e-12`).
pub fn AndersonMixer::new(
  m? : Int = 6,
  beta? : Double = 0.5,
  reg? : Double = 1.0e-12,
) -> AndersonMixer raise @numeric.NumericError {
  if !@numeric.is_finite(beta) || beta <= 0.0 {
    raise @numeric.InvalidInput("AndersonMixer::new: beta must be finite and > 0")
  }
  if !@numeric.is_finite(reg) || reg < 0.0 {
    raise @numeric.InvalidInput("AndersonMixer::new: reg must be finite and >= 0")
  }
  let m_clamped = if m < 0 { 0 } else { m }
  {
    m: m_clamped,
    beta,
    reg,
    count: 0,
    head: 0,
    dim: -1,
    x_hist: [],
    r_hist: [],
    dxs: [],
    drs: [],
    r_curr: [],
  }
}

///|
/// Clear all stored iteration history.
pub fn AndersonMixer::reset(self : AndersonMixer) -> Unit {
  self.count = 0
  self.head = 0
  self.dim = -1
}

///|
/// Advance one Anderson mixing step given current input `x_in` and fixed-point output `f_out = g(x_in)`.
/// Returns the next trial iterate `x_next`.
/// Raises `@numeric.InvalidDimension` if `f_out.length() != x_in.length()` or if `x_in.length()`
/// does not match stored history dimensions.
pub fn AndersonMixer::step(
  self : AndersonMixer,
  x_in : Array[Double],
  f_out : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = x_in.length()
  if f_out.length() != n {
    raise @numeric.InvalidDimension(
      "AndersonMixer::step: f_out length (\{f_out.length()}) != x_in length (\{n})",
    )
  }
  if self.count > 0 && self.dim != n {
    raise @numeric.InvalidDimension(
      "AndersonMixer::step: vector length (\{n}) does not match history dimension (\{self.dim}); call reset() first",
    )
  }
  if n == 0 {
    self.dim = 0
    return []
  }
  if self.dim != n {
    self.dim = n
    if self.r_curr.length() != n {
      self.r_curr = FixedArray::make(n, 0.0)
      if self.m > 0 {
        self.x_hist = FixedArray::makei(self.m, fn(_) { FixedArray::make(n, 0.0) })
        self.r_hist = FixedArray::makei(self.m, fn(_) { FixedArray::make(n, 0.0) })
        self.dxs = FixedArray::makei(self.m, fn(_) { FixedArray::make(n, 0.0) })
        self.drs = FixedArray::makei(self.m, fn(_) { FixedArray::make(n, 0.0) })
      }
    }
  }
  let r_curr = self.r_curr
  for i = 0; i < n; i = i + 1 {
    r_curr.unsafe_set(i, f_out.unsafe_get(i) - x_in.unsafe_get(i))
  }
  let k = self.count
  let mut x_next : Array[Double]? = None
  if k > 0 && self.m > 0 {
    let m = self.m
    // Form differences dx_j = x_curr - x_hist[slot], dr_j = r_curr - r_hist[slot] into scratch
    for j = 0; j < k; j = j + 1 {
      let slot = (self.head + j) % m
      let xj = self.x_hist.unsafe_get(slot)
      let rj = self.r_hist.unsafe_get(slot)
      let dxj = self.dxs.unsafe_get(j)
      let drj = self.drs.unsafe_get(j)
      for i = 0; i < n; i = i + 1 {
        dxj.unsafe_set(i, x_in.unsafe_get(i) - xj.unsafe_get(i))
        drj.unsafe_set(i, r_curr.unsafe_get(i) - rj.unsafe_get(i))
      }
    }
    // Normal equations: (dR^T * dR + reg * scale * I) * gamma = dR^T * r_curr
    let gram = @matrix.Matrix::zeros(k, k) catch {
      _ => abort("unreachable")
    }
    let rhs = Array::make(k, 0.0)
    let mut max_diag = 0.0
    for i = 0; i < k; i = i + 1 {
      let dri = self.drs.unsafe_get(i)
      rhs.unsafe_set(i, vec_dot_fixed(dri, r_curr, n))
      for j = i; j < k; j = j + 1 {
        let v = vec_dot_fixed(dri, self.drs.unsafe_get(j), n)
        gram.unsafe_set(i, j, v)
        gram.unsafe_set(j, i, v)
        if i == j && v > max_diag {
          max_diag = v
        }
      }
    }
    if max_diag > 1.0e-300 {
      let diag_reg = self.reg * max_diag
      for i = 0; i < k; i = i + 1 {
        gram.unsafe_set(i, i, gram.unsafe_get(i, i) + diag_reg)
      }
      let gamma_opt : Array[Double]? = Some(@linalg.solve(gram, rhs)) catch {
        _ => None
      }
      match gamma_opt {
        Some(gamma) => {
          let mut valid = true
          for j = 0; j < k; j = j + 1 {
            if !@numeric.is_finite(gamma.unsafe_get(j)) {
              valid = false
              break
            }
          }
          if valid {
            let beta = self.beta
            let out = Array::makei(n, fn(i) {
              x_in.unsafe_get(i) + beta * r_curr.unsafe_get(i)
            })
            for j = 0; j < k; j = j + 1 {
              let gj = gamma.unsafe_get(j)
              let dxj = self.dxs.unsafe_get(j)
              let drj = self.drs.unsafe_get(j)
              for i = 0; i < n; i = i + 1 {
                out.unsafe_set(
                  i,
                  out.unsafe_get(i) -
                    gj * (dxj.unsafe_get(i) + beta * drj.unsafe_get(i)),
                )
              }
            }
            x_next = Some(out)
          }
        }
        None => ()
      }
    }
  }
  // Store current (x_in, r_curr) in ring buffer of capacity m
  if self.m > 0 {
    let slot = if self.count < self.m {
      let s = (self.head + self.count) % self.m
      self.count += 1
      s
    } else {
      let s = self.head
      self.head = (self.head + 1) % self.m
      s
    }
    let xs = self.x_hist.unsafe_get(slot)
    let rs = self.r_hist.unsafe_get(slot)
    for i = 0; i < n; i = i + 1 {
      xs.unsafe_set(i, x_in.unsafe_get(i))
      rs.unsafe_set(i, r_curr.unsafe_get(i))
    }
  }
  match x_next {
    Some(v) => v
    None =>
      Array::makei(n, fn(i) {
        x_in.unsafe_get(i) + self.beta * r_curr.unsafe_get(i)
      })
  }
}

///|
/// Fixed-point solver `x = g(x)` accelerated with Anderson Type-II / Pulay DIIS mixing.
pub fn anderson_mixing(
  g : (Array[Double]) -> Array[Double],
  x0 : Array[Double],
  m? : Int = 6,
  beta? : Double = 0.5,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 200,
) -> MixingResult raise @numeric.NumericError {
  if !@numeric.is_finite(tol) || tol < 0.0 {
    raise @numeric.InvalidInput("anderson_mixing: tol must be finite and >= 0")
  }
  let mixer = AndersonMixer::new(m~, beta~)
  let mut x = x0.copy()
  let mut res_norm = 0.0
  let mut iters = 0
  let mut converged = false
  for it = 1; it <= max_iter; it = it + 1 {
    iters = it
    let fx = g(x.copy())
    let n = x.length()
    if fx.length() != n {
      raise @numeric.InvalidDimension(
        "anderson_mixing: g(x) returned length \{fx.length()}, expected \{n}",
      )
    }
    let mut sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = fx.unsafe_get(i) - x.unsafe_get(i)
      sq += d * d
    }
    res_norm = sq.sqrt()
    if res_norm <= tol {
      x = fx
      converged = true
      break
    }
    x = mixer.step(x, fx)
  }
  { x, residual_norm: res_norm, iterations: iters, converged }
}

///|
/// Stateful Johnson (1988) modified Broyden's second method mixer (standard in VASP / Quantum ESPRESSO).
pub struct BroydenMixer {
  beta : Double
  w0 : Double
  max_history : Int
  priv mut has_prev : Bool
  priv mut dim : Int
  priv mut count : Int
  priv mut head : Int
  priv mut x_prev : FixedArray[Double]
  priv mut f_prev : FixedArray[Double]
  priv mut r_curr : FixedArray[Double]
  priv mut df_hat : FixedArray[FixedArray[Double]]
  priv mut u_vecs : FixedArray[FixedArray[Double]]
  priv gram : FixedArray[Double]
}

///|
/// Create a new `BroydenMixer` with linear mixing weight `beta` (default `0.5`, finite and > 0),
/// Johnson metric weight `w0` (default `0.01`, finite and >= 0), and history limit `max_history` (default `8`).
pub fn BroydenMixer::new(
  beta? : Double = 0.5,
  w0? : Double = 0.01,
  max_history? : Int = 8,
) -> BroydenMixer raise @numeric.NumericError {
  if !@numeric.is_finite(beta) || beta <= 0.0 {
    raise @numeric.InvalidInput("BroydenMixer::new: beta must be finite and > 0")
  }
  if !@numeric.is_finite(w0) || w0 < 0.0 {
    raise @numeric.InvalidInput("BroydenMixer::new: w0 must be finite and >= 0")
  }
  let mh = if max_history < 0 { 0 } else { max_history }
  {
    beta,
    w0,
    max_history: mh,
    has_prev: false,
    dim: -1,
    count: 0,
    head: 0,
    x_prev: [],
    f_prev: [],
    r_curr: [],
    df_hat: [],
    u_vecs: [],
    gram: FixedArray::make(mh * mh, 0.0),
  }
}

///|
/// Clear all stored Broyden history.
pub fn BroydenMixer::reset(self : BroydenMixer) -> Unit {
  self.has_prev = false
  self.dim = -1
  self.count = 0
  self.head = 0
}

///|
/// Advance one modified Broyden step given current input `x_in` and fixed-point output `f_out = g(x_in)`.
/// Returns the next trial iterate `x_next`.
/// Raises `@numeric.InvalidDimension` if `f_out.length() != x_in.length()` or if `x_in.length()`
/// does not match stored history dimensions.
pub fn BroydenMixer::step(
  self : BroydenMixer,
  x_in : Array[Double],
  f_out : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = x_in.length()
  if f_out.length() != n {
    raise @numeric.InvalidDimension(
      "BroydenMixer::step: f_out length (\{f_out.length()}) != x_in length (\{n})",
    )
  }
  if self.has_prev && self.dim != n {
    raise @numeric.InvalidDimension(
      "BroydenMixer::step: vector length (\{n}) does not match history dimension (\{self.dim}); call reset() first",
    )
  }
  if n == 0 {
    self.dim = 0
    self.has_prev = true
    return []
  }
  if self.dim != n {
    self.dim = n
    if self.r_curr.length() != n {
      self.x_prev = FixedArray::make(n, 0.0)
      self.f_prev = FixedArray::make(n, 0.0)
      self.r_curr = FixedArray::make(n, 0.0)
      if self.max_history > 0 {
        self.df_hat = FixedArray::makei(self.max_history, fn(_) {
          FixedArray::make(n, 0.0)
        })
        self.u_vecs = FixedArray::makei(self.max_history, fn(_) {
          FixedArray::make(n, 0.0)
        })
      }
    }
  }
  let x_prev = self.x_prev
  let f_prev = self.f_prev
  let r_curr = self.r_curr
  let beta = self.beta
  if !self.has_prev || self.max_history == 0 {
    self.has_prev = true
    let out = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let xi = x_in.unsafe_get(i)
      let ri = f_out.unsafe_get(i) - xi
      x_prev.unsafe_set(i, xi)
      f_prev.unsafe_set(i, ri)
      out.unsafe_set(i, xi + beta * ri)
    }
    return out
  }
  // Pass 1: compute r_curr and ||df||^2
  let mut df_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let xi = x_in.unsafe_get(i)
    let ri = f_out.unsafe_get(i) - xi
    r_curr.unsafe_set(i, ri)
    let dfi = ri - f_prev.unsafe_get(i)
    df_sq += dfi * dfi
  }
  let df_norm = df_sq.sqrt()
  let mh = self.max_history
  if df_norm > 1.0e-300 {
    let inv_n = 1.0 / df_norm
    let slot_new = if self.count < mh {
      let s = (self.head + self.count) % mh
      self.count += 1
      s
    } else {
      let s = self.head
      self.head = (self.head + 1) % mh
      s
    }
    let df_unit = self.df_hat.unsafe_get(slot_new)
    let u_k = self.u_vecs.unsafe_get(slot_new)
    // Pass 2: fused dx, df, df_unit, u_k, x_prev, f_prev update
    for i = 0; i < n; i = i + 1 {
      let xi = x_in.unsafe_get(i)
      let ri = r_curr.unsafe_get(i)
      let df_u = (ri - f_prev.unsafe_get(i)) * inv_n
      let dx_s = (xi - x_prev.unsafe_get(i)) * inv_n
      df_unit.unsafe_set(i, df_u)
      u_k.unsafe_set(i, beta * df_u + dx_s)
      x_prev.unsafe_set(i, xi)
      f_prev.unsafe_set(i, ri)
    }
    // Incrementally update ONLY row/col slot_new of cached Gram matrix (O(k*n))
    let gram = self.gram
    let k = self.count
    for j = 0; j < k; j = j + 1 {
      let sj = (self.head + j) % mh
      let v = vec_dot_fixed(df_unit, self.df_hat.unsafe_get(sj), n)
      gram.unsafe_set(slot_new * mh + sj, v)
      gram.unsafe_set(sj * mh + slot_new, v)
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      x_prev.unsafe_set(i, x_in.unsafe_get(i))
      f_prev.unsafe_set(i, r_curr.unsafe_get(i))
    }
  }
  let k = self.count
  let out = Array::makei(n, fn(i) {
    x_in.unsafe_get(i) + beta * r_curr.unsafe_get(i)
  })
  if k == 0 {
    return out
  }
  // Assemble (w0^2 * I + A) from cached Gram matrix and compute c_i = df_hat[i] . r_curr
  let a_mat = @matrix.Matrix::zeros(k, k) catch { _ => abort("unreachable") }
  let c_vec = Array::make(k, 0.0)
  let w0_sq = self.w0 * self.w0
  let gram = self.gram
  for i = 0; i < k; i = i + 1 {
    let si = (self.head + i) % mh
    c_vec.unsafe_set(i, vec_dot_fixed(self.df_hat.unsafe_get(si), r_curr, n))
    let row_off = si * mh
    for j = i; j < k; j = j + 1 {
      let sj = (self.head + j) % mh
      let mut v = gram.unsafe_get(row_off + sj)
      if i == j {
        v += w0_sq
      }
      a_mat.unsafe_set(i, j, v)
      a_mat.unsafe_set(j, i, v)
    }
  }
  let gamma_opt : Array[Double]? = Some(@linalg.solve(a_mat, c_vec)) catch {
    _ => None
  }
  match gamma_opt {
    Some(gamma) => {
      let mut valid = true
      for j = 0; j < k; j = j + 1 {
        if !@numeric.is_finite(gamma.unsafe_get(j)) {
          valid = false
          break
        }
      }
      if valid {
        for j = 0; j < k; j = j + 1 {
          let gj = gamma.unsafe_get(j)
          let sj = (self.head + j) % mh
          let uj = self.u_vecs.unsafe_get(sj)
          for i = 0; i < n; i = i + 1 {
            out.unsafe_set(i, out.unsafe_get(i) - gj * uj.unsafe_get(i))
          }
        }
      }
    }
    None => ()
  }
  out
}

///|
/// Fixed-point solver `x = g(x)` accelerated with Johnson's modified Broyden's second method.
pub fn broyden_mixing(
  g : (Array[Double]) -> Array[Double],
  x0 : Array[Double],
  beta? : Double = 0.5,
  w0? : Double = 0.01,
  max_history? : Int = 8,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 200,
) -> MixingResult raise @numeric.NumericError {
  if !@numeric.is_finite(tol) || tol < 0.0 {
    raise @numeric.InvalidInput("broyden_mixing: tol must be finite and >= 0")
  }
  let mixer = BroydenMixer::new(beta~, w0~, max_history~)
  let mut x = x0.copy()
  let mut res_norm = 0.0
  let mut iters = 0
  let mut converged = false
  for it = 1; it <= max_iter; it = it + 1 {
    iters = it
    let fx = g(x.copy())
    let n = x.length()
    if fx.length() != n {
      raise @numeric.InvalidDimension(
        "broyden_mixing: g(x) returned length \{fx.length()}, expected \{n}",
      )
    }
    let mut sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = fx.unsafe_get(i) - x.unsafe_get(i)
      sq += d * d
    }
    res_norm = sq.sqrt()
    if res_norm <= tol {
      x = fx
      converged = true
      break
    }
    x = mixer.step(x, fx)
  }
  { x, residual_norm: res_norm, iterations: iters, converged }
}

///|
/// Kerker reciprocal-space density-mixing preconditioner suppressing long-wavelength
/// charge sloshing in metallic plane-wave DFT:
/// `out[k] = residual_g[k] * (alpha * g2[k] / (g2[k] + q0^2))` (with `0` at `g2 <= 0`).
pub fn kerker_precondition(
  residual_g : Array[@complex.Complex],
  g2 : Array[Double],
  q0? : Double = 1.5,
  alpha? : Double = 0.8,
) -> Array[@complex.Complex] {
  let n = residual_g.length()
  let ng = g2.length()
  let q0_sq = q0 * q0
  Array::makei(n, fn(i) {
    let g2i = if i < ng { g2.unsafe_get(i) } else { 0.0 }
    if g2i <= 0.0 {
      @complex.Complex::zero()
    } else {
      let weight = alpha * g2i / (g2i + q0_sq)
      residual_g.unsafe_get(i).scale(weight)
    }
  })
}
