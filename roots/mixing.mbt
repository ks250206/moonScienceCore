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
fn vec_dot(a : Array[Double], b : Array[Double]) -> Double {
  let n = a.length()
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += a.unsafe_get(i) * b.unsafe_get(i)
  }
  s
}

///|
fn vec_norm2(a : Array[Double]) -> Double {
  vec_dot(a, a).sqrt()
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
  priv x_hist : Array[Array[Double]]
  priv r_hist : Array[Array[Double]]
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
  { m: m_clamped, beta, reg, x_hist: [], r_hist: [] }
}

///|
/// Clear all stored iteration history.
pub fn AndersonMixer::reset(self : AndersonMixer) -> Unit {
  self.x_hist.clear()
  self.r_hist.clear()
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
  if self.x_hist.length() > 0 && self.x_hist.unsafe_get(0).length() != n {
    raise @numeric.InvalidDimension(
      "AndersonMixer::step: vector length (\{n}) does not match history dimension (\{self.x_hist.unsafe_get(0).length()}); call reset() first",
    )
  }
  let r_curr = Array::makei(n, fn(i) { f_out.unsafe_get(i) - x_in.unsafe_get(i) })
  let k = self.x_hist.length()
  let mut x_next : Array[Double]? = None
  if k > 0 && self.m > 0 {
    // Form differences dx_j = x_curr - x_hist[j], dr_j = r_curr - r_hist[j]
    let dxs = Array::makei(k, fn(j) {
      let xj = self.x_hist.unsafe_get(j)
      Array::makei(n, fn(i) { x_in.unsafe_get(i) - xj.unsafe_get(i) })
    })
    let drs = Array::makei(k, fn(j) {
      let rj = self.r_hist.unsafe_get(j)
      Array::makei(n, fn(i) { r_curr.unsafe_get(i) - rj.unsafe_get(i) })
    })
    // Normal equations: (dR^T * dR + reg * scale * I) * gamma = dR^T * r_curr
    let gram = @matrix.Matrix::zeros(k, k) catch {
      _ => abort("unreachable")
    }
    let rhs = Array::make(k, 0.0)
    let mut max_diag = 0.0
    for i = 0; i < k; i = i + 1 {
      let dri = drs.unsafe_get(i)
      rhs.unsafe_set(i, vec_dot(dri, r_curr))
      for j = i; j < k; j = j + 1 {
        let v = vec_dot(dri, drs.unsafe_get(j))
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
            let out = Array::makei(n, fn(i) {
              x_in.unsafe_get(i) + self.beta * r_curr.unsafe_get(i)
            })
            for j = 0; j < k; j = j + 1 {
              let gj = gamma.unsafe_get(j)
              let dxj = dxs.unsafe_get(j)
              let drj = drs.unsafe_get(j)
              for i = 0; i < n; i = i + 1 {
                out.unsafe_set(
                  i,
                  out.unsafe_get(i) -
                    gj * (dxj.unsafe_get(i) + self.beta * drj.unsafe_get(i)),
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
  // Store current (x_in, r_curr) in rolling window of size <= m
  if self.m > 0 {
    if self.x_hist.length() >= self.m {
      ignore(self.x_hist.remove(0))
      ignore(self.r_hist.remove(0))
    }
    self.x_hist.push(x_in.copy())
    self.r_hist.push(r_curr)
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
  priv mut x_prev : Array[Double]
  priv mut f_prev : Array[Double]
  priv df_hat : Array[Array[Double]]
  priv u_vecs : Array[Array[Double]]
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
    x_prev: [],
    f_prev: [],
    df_hat: [],
    u_vecs: [],
  }
}

///|
/// Clear all stored Broyden history.
pub fn BroydenMixer::reset(self : BroydenMixer) -> Unit {
  self.has_prev = false
  self.x_prev = []
  self.f_prev = []
  self.df_hat.clear()
  self.u_vecs.clear()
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
  if self.has_prev && self.x_prev.length() != n {
    raise @numeric.InvalidDimension(
      "BroydenMixer::step: vector length (\{n}) does not match history dimension (\{self.x_prev.length()}); call reset() first",
    )
  }
  let r_curr = Array::makei(n, fn(i) { f_out.unsafe_get(i) - x_in.unsafe_get(i) })
  if !self.has_prev || self.max_history == 0 {
    self.has_prev = true
    self.x_prev = x_in.copy()
    self.f_prev = r_curr
    return Array::makei(n, fn(i) {
      x_in.unsafe_get(i) + self.beta * r_curr.unsafe_get(i)
    })
  }
  // Compute normalized secant pair from previous step
  let dx = Array::makei(n, fn(i) { x_in.unsafe_get(i) - self.x_prev.unsafe_get(i) })
  let df = Array::makei(n, fn(i) { r_curr.unsafe_get(i) - self.f_prev.unsafe_get(i) })
  let df_norm = vec_norm2(df)
  if df_norm > 1.0e-300 {
    let inv_n = 1.0 / df_norm
    let df_unit = Array::makei(n, fn(i) { df.unsafe_get(i) * inv_n })
    let u_k = Array::makei(n, fn(i) {
      self.beta * df_unit.unsafe_get(i) + dx.unsafe_get(i) * inv_n
    })
    if self.df_hat.length() >= self.max_history {
      ignore(self.df_hat.remove(0))
      ignore(self.u_vecs.remove(0))
    }
    self.df_hat.push(df_unit)
    self.u_vecs.push(u_k)
  }
  self.x_prev = x_in.copy()
  self.f_prev = r_curr
  let k = self.df_hat.length()
  let out = Array::makei(n, fn(i) {
    x_in.unsafe_get(i) + self.beta * r_curr.unsafe_get(i)
  })
  if k == 0 {
    return out
  }
  // Build (w0^2 * I + A) where A_{ij} = df_hat[i] . df_hat[j], c_i = df_hat[i] . r_curr
  let a_mat = @matrix.Matrix::zeros(k, k) catch { _ => abort("unreachable") }
  let c_vec = Array::make(k, 0.0)
  let w0_sq = self.w0 * self.w0
  for i = 0; i < k; i = i + 1 {
    let dfi = self.df_hat.unsafe_get(i)
    c_vec.unsafe_set(i, vec_dot(dfi, r_curr))
    for j = i; j < k; j = j + 1 {
      let mut v = vec_dot(dfi, self.df_hat.unsafe_get(j))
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
          let uj = self.u_vecs.unsafe_get(j)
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
