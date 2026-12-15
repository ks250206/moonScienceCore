///|
/// Matrix-free large-scale eigenvalue solvers for electronic structure / DFT / quantum mechanics:
/// - `lobpcg`: Real symmetric matrix-free LOBPCG (Knyazev / Ortho-LOBPCG with `[X, W, P]` subspace,
///   double-MGS orthonormalization, optional preconditioner, and soft-locking)
/// - `ComplexSparseEighResult`: Result type for complex Hermitian matrix-free eigensolvers
/// - `lobpcg_complex`: Complex Hermitian matrix-free LOBPCG with `[X, W, P]` subspace & soft-locking
/// - `davidson_complex`: Preconditioned Block Davidson solver for standard `H * psi = e * psi`
///   and generalized `H * psi = e * S * psi` complex Hermitian eigenproblems with subspace restart.

///|
/// Result of a complex Hermitian matrix-free eigenvalue solver (`davidson_complex`, `lobpcg_complex`).
#derive(Debug)
pub struct ComplexSparseEighResult {
  eigenvalues : Array[Double]
  eigenvectors : @matrix.ComplexMatrix
  iterations : Int
  converged : Bool
}

///|
fn apply_real_op(
  op : (Array[Double]) -> Array[Double] raise @numeric.NumericError,
  v : Array[Double],
  n : Int,
  msg : String,
) -> Array[Double] raise @numeric.NumericError {
  let out = op(v.copy())
  if out.length() != n {
    raise @numeric.InvalidDimension(msg)
  }
  out.copy()
}

///|
fn apply_complex_op(
  op : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  v : Array[@complex.Complex],
  n : Int,
  msg : String,
) -> Array[@complex.Complex] raise @numeric.NumericError {
  let out = op(v.copy())
  if out.length() != n {
    raise @numeric.InvalidDimension(msg)
  }
  out.copy()
}

///|
fn real_dot(a : Array[Double], b : Array[Double]) -> Double {
  let n = a.length()
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += a.unsafe_get(i) * b.unsafe_get(i)
  }
  s
}

///|
fn real_norm2(a : Array[Double]) -> Double {
  real_dot(a, a).sqrt()
}

///|
fn make_deterministic_real_vec(n : Int, seed : Int) -> Array[Double] {
  let buf = FixedArray::make(n, 0.0)
  fill_deterministic_unit_vec(buf, 0, n, seed)
  Array::makei(n, fn(i) { buf.unsafe_get(i) })
}

///|
fn make_deterministic_complex_vec(n : Int, seed : Int) -> Array[@complex.Complex] {
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  fill_deterministic_unit_vec(re, 0, n, seed * 2 + 17)
  fill_deterministic_unit_vec(im, 0, n, seed * 2 + 91)
  let mut sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let r = re.unsafe_get(i)
    let m = im.unsafe_get(i)
    sq += r * r + m * m
  }
  let inv = if sq > 0.0 { 1.0 / sq.sqrt() } else { 1.0 }
  Array::makei(n, fn(i) {
    @complex.Complex::new(re.unsafe_get(i) * inv, im.unsafe_get(i) * inv)
  })
}

///|
/// Hermitian inner product `<u, v> = sum_i conj(u_i) * v_i`.
fn complex_dot(
  u : Array[@complex.Complex],
  v : Array[@complex.Complex],
) -> @complex.Complex {
  let n = u.length()
  let mut re = 0.0
  let mut im = 0.0
  for i = 0; i < n; i = i + 1 {
    let ui = u.unsafe_get(i)
    let vi = v.unsafe_get(i)
    re += ui.re * vi.re + ui.im * vi.im
    im += ui.re * vi.im - ui.im * vi.re
  }
  @complex.Complex::new(re, im)
}

///|
fn complex_norm2(u : Array[@complex.Complex]) -> Double {
  let n = u.length()
  let mut sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let ui = u.unsafe_get(i)
    sq += ui.re * ui.re + ui.im * ui.im
  }
  sq.sqrt()
}

///|
/// Double-MGS orthonormalization of real vector `v` against `basis`.
/// Returns `true` if the residual norm exceeds `drop_tol * orig_norm` (and normalizes `v` in place).
fn ortho_real_vec(
  v : Array[Double],
  basis : Array[Array[Double]],
  drop_tol : Double,
) -> Bool {
  let n = v.length()
  let orig_norm = real_norm2(v)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < basis.length(); b = b + 1 {
      let q = basis.unsafe_get(b)
      let h = real_dot(q, v)
      if h != 0.0 {
        for i = 0; i < n; i = i + 1 {
          v.unsafe_set(i, v.unsafe_get(i) - h * q.unsafe_get(i))
        }
      }
    }
  }
  let nrm = real_norm2(v)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-15 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v.unsafe_set(i, v.unsafe_get(i) * inv)
  }
  true
}

///|
/// Double-MGS orthonormalization of real paired vector `(v, av)` against paired orthonormal basis
/// `(basis, a_basis)`, keeping `av = A * v` synchronized with zero extra matvecs.
fn ortho_real_paired(
  v : Array[Double],
  av : Array[Double],
  basis : Array[Array[Double]],
  a_basis : Array[Array[Double]],
  drop_tol : Double,
) -> Bool {
  let n = v.length()
  let orig_norm = real_norm2(v)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < basis.length(); b = b + 1 {
      let q = basis.unsafe_get(b)
      let aq = a_basis.unsafe_get(b)
      let h = real_dot(q, v)
      if h != 0.0 {
        for i = 0; i < n; i = i + 1 {
          v.unsafe_set(i, v.unsafe_get(i) - h * q.unsafe_get(i))
          av.unsafe_set(i, av.unsafe_get(i) - h * aq.unsafe_get(i))
        }
      }
    }
  }
  let nrm = real_norm2(v)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-14 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v.unsafe_set(i, v.unsafe_get(i) * inv)
    av.unsafe_set(i, av.unsafe_get(i) * inv)
  }
  true
}

///|
/// Double-MGS orthonormalization of complex vector `v` against `basis`.
fn ortho_complex_vec(
  v : Array[@complex.Complex],
  basis : Array[Array[@complex.Complex]],
  drop_tol : Double,
) -> Bool {
  let n = v.length()
  let orig_norm = complex_norm2(v)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < basis.length(); b = b + 1 {
      let q = basis.unsafe_get(b)
      let h = complex_dot(q, v)
      if h.re != 0.0 || h.im != 0.0 {
        for i = 0; i < n; i = i + 1 {
          let qi = q.unsafe_get(i)
          let vi = v.unsafe_get(i)
          v.unsafe_set(
            i,
            @complex.Complex::new(
              vi.re - (h.re * qi.re - h.im * qi.im),
              vi.im - (h.re * qi.im + h.im * qi.re),
            ),
          )
        }
      }
    }
  }
  let nrm = complex_norm2(v)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-15 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    let vi = v.unsafe_get(i)
    v.unsafe_set(i, @complex.Complex::new(vi.re * inv, vi.im * inv))
  }
  true
}

///|
/// Double-MGS orthonormalization of complex paired vector `(v, av)` against paired orthonormal basis
/// `(basis, a_basis)`, keeping `av = A * v` synchronized with zero extra matvecs.
fn ortho_complex_paired(
  v : Array[@complex.Complex],
  av : Array[@complex.Complex],
  basis : Array[Array[@complex.Complex]],
  a_basis : Array[Array[@complex.Complex]],
  drop_tol : Double,
) -> Bool {
  let n = v.length()
  let orig_norm = complex_norm2(v)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < basis.length(); b = b + 1 {
      let q = basis.unsafe_get(b)
      let aq = a_basis.unsafe_get(b)
      let h = complex_dot(q, v)
      if h.re != 0.0 || h.im != 0.0 {
        for i = 0; i < n; i = i + 1 {
          let qi = q.unsafe_get(i)
          let aqi = aq.unsafe_get(i)
          let vi = v.unsafe_get(i)
          let avi = av.unsafe_get(i)
          v.unsafe_set(
            i,
            @complex.Complex::new(
              vi.re - (h.re * qi.re - h.im * qi.im),
              vi.im - (h.re * qi.im + h.im * qi.re),
            ),
          )
          av.unsafe_set(
            i,
            @complex.Complex::new(
              avi.re - (h.re * aqi.re - h.im * aqi.im),
              avi.im - (h.re * aqi.im + h.im * aqi.re),
            ),
          )
        }
      }
    }
  }
  let nrm = complex_norm2(v)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-14 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    let vi = v.unsafe_get(i)
    let avi = av.unsafe_get(i)
    v.unsafe_set(i, @complex.Complex::new(vi.re * inv, vi.im * inv))
    av.unsafe_set(i, @complex.Complex::new(avi.re * inv, avi.im * inv))
  }
  true
}

///|
/// Double-MGS orthonormalization of complex triplet `(v, hv, sv)` against orthonormal basis
/// `(basis, h_basis, s_basis)` for generalized Davidson restarts (zero extra matvecs).
fn ortho_complex_triplet(
  v : Array[@complex.Complex],
  hv : Array[@complex.Complex],
  sv : Array[@complex.Complex],
  basis : Array[Array[@complex.Complex]],
  h_basis : Array[Array[@complex.Complex]],
  s_basis : Array[Array[@complex.Complex]],
  drop_tol : Double,
) -> Bool {
  let n = v.length()
  let orig_norm = complex_norm2(v)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < basis.length(); b = b + 1 {
      let q = basis.unsafe_get(b)
      let hq = h_basis.unsafe_get(b)
      let sq = s_basis.unsafe_get(b)
      let h = complex_dot(q, v)
      if h.re != 0.0 || h.im != 0.0 {
        for i = 0; i < n; i = i + 1 {
          let qi = q.unsafe_get(i)
          let hqi = hq.unsafe_get(i)
          let sqi = sq.unsafe_get(i)
          let vi = v.unsafe_get(i)
          let hvi = hv.unsafe_get(i)
          let svi = sv.unsafe_get(i)
          v.unsafe_set(
            i,
            @complex.Complex::new(
              vi.re - (h.re * qi.re - h.im * qi.im),
              vi.im - (h.re * qi.im + h.im * qi.re),
            ),
          )
          hv.unsafe_set(
            i,
            @complex.Complex::new(
              hvi.re - (h.re * hqi.re - h.im * hqi.im),
              hvi.im - (h.re * hqi.im + h.im * hqi.re),
            ),
          )
          sv.unsafe_set(
            i,
            @complex.Complex::new(
              svi.re - (h.re * sqi.re - h.im * sqi.im),
              svi.im - (h.re * sqi.im + h.im * sqi.re),
            ),
          )
        }
      }
    }
  }
  let nrm = complex_norm2(v)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-14 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    let vi = v.unsafe_get(i)
    let hvi = hv.unsafe_get(i)
    let svi = sv.unsafe_get(i)
    v.unsafe_set(i, @complex.Complex::new(vi.re * inv, vi.im * inv))
    hv.unsafe_set(i, @complex.Complex::new(hvi.re * inv, hvi.im * inv))
    sv.unsafe_set(i, @complex.Complex::new(svi.re * inv, svi.im * inv))
  }
  true
}

///|
/// Matrix-free real symmetric LOBPCG (Knyazev / Ortho-LOBPCG) computing the `k` smallest
/// algebraic eigenpairs of a symmetric linear operator `matvec` of dimension `n`.
///
/// Maintains a strictly orthonormal `[X, W, P]` subspace (avoiding singular Gram matrices),
/// applies optional preconditioning `precond`, and soft-locks converged eigenpairs.
pub fn lobpcg(
  matvec : (Array[Double]) -> Array[Double] raise @numeric.NumericError,
  n : Int,
  k : Int,
  precond? : (Array[Double]) -> Array[Double] raise @numeric.NumericError,
  x0? : @matrix.Matrix,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 200,
) -> SparseEighResult raise @numeric.NumericError {
  if n < 1 || k < 1 || k > n {
    raise @numeric.InvalidDimension(
      "lobpcg: requires n >= 1 and 1 <= k <= n (got n=\{n}, k=\{k})",
    )
  }
  if tol <= 0.0 || max_iter < 1 {
    raise @numeric.InvalidInput("lobpcg: requires tol > 0 and max_iter >= 1")
  }
  // Initialize orthonormal X (k columns)
  let x_cols : Array[Array[Double]] = []
  let mut seed = 101
  match x0 {
    Some(mat) => {
      if mat.rows() != n || mat.cols() != k {
        raise @numeric.InvalidDimension(
          "lobpcg: x0 must have shape \{n}x\{k}, got \{mat.rows()}x\{mat.cols()}",
        )
      }
      for j = 0; j < k; j = j + 1 {
        let col = mat.get_col(j)
        if ortho_real_vec(col, x_cols, 1.0e-12) {
          x_cols.push(col)
        } else {
          let mut tries = 0
          while tries < 64 {
            let rv = make_deterministic_real_vec(n, seed)
            seed += 1
            if ortho_real_vec(rv, x_cols, 1.0e-12) {
              x_cols.push(rv)
              break
            }
            tries += 1
          }
        }
      }
      // Guarantee x_cols has full rank k before indexing
      let mut fill_tries = 0
      while x_cols.length() < k && fill_tries < 4 * n + 64 {
        let rv = make_deterministic_real_vec(n, seed)
        seed += 1
        if ortho_real_vec(rv, x_cols, 1.0e-12) {
          x_cols.push(rv)
        }
        fill_tries += 1
      }
      if x_cols.length() < k {
        raise @numeric.NumericalInstability(
          "lobpcg: failed to build an orthonormal initial basis of size \{k}",
        )
      }
    }
    None =>
      while x_cols.length() < k {
        let rv = make_deterministic_real_vec(n, seed)
        seed += 1
        if ortho_real_vec(rv, x_cols, 1.0e-12) {
          x_cols.push(rv)
        }
      }
  }
  // Initial AX and Rayleigh-Ritz on X
  let mut ax_cols : Array[Array[Double]] = []
  for j = 0; j < k; j = j + 1 {
    ax_cols.push(
      apply_real_op(
        matvec,
        x_cols.unsafe_get(j),
        n,
        "lobpcg: matvec returned wrong length",
      ),
    )
  }
  let h0 = @matrix.Matrix::zeros(k, k)
  for i = 0; i < k; i = i + 1 {
    for j = i; j < k; j = j + 1 {
      let v = real_dot(x_cols.unsafe_get(i), ax_cols.unsafe_get(j))
      h0.unsafe_set(i, j, v)
      h0.unsafe_set(j, i, v)
    }
  }
  let eig0 = @linalg.eigh(h0)
  let mut vals = eig0.eigenvalues
  let c0 = eig0.eigenvectors
  let mut x_curr : Array[Array[Double]] = Array::makei(k, fn(j) {
    let v = Array::make(n, 0.0)
    for r = 0; r < k; r = r + 1 {
      let crj = c0.unsafe_get(r, j)
      let xr = x_cols.unsafe_get(r)
      for i = 0; i < n; i = i + 1 {
        v.unsafe_set(i, v.unsafe_get(i) + crj * xr.unsafe_get(i))
      }
    }
    v
  })
  ax_cols = Array::makei(k, fn(j) {
    let v = Array::make(n, 0.0)
    for r = 0; r < k; r = r + 1 {
      let crj = c0.unsafe_get(r, j)
      let axr = ax_cols.unsafe_get(r)
      for i = 0; i < n; i = i + 1 {
        v.unsafe_set(i, v.unsafe_get(i) + crj * axr.unsafe_get(i))
      }
    }
    v
  })
  let mut p_cols : Array[Array[Double]] = []
  let mut ap_cols : Array[Array[Double]] = []
  let mut converged = false
  let mut n_iter = 0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    n_iter = iter
    // Compute residuals and identify unconverged (active) eigenpairs (soft-locking)
    let active_res : Array[Array[Double]] = []
    for j = 0; j < k; j = j + 1 {
      let xj = x_curr.unsafe_get(j)
      let axj = ax_cols.unsafe_get(j)
      let lam = vals.unsafe_get(j)
      let r = Array::makei(n, fn(i) { axj.unsafe_get(i) - lam * xj.unsafe_get(i) })
      let rn = real_norm2(r)
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if rn > thr {
        active_res.push(r)
      }
    }
    if active_res.length() == 0 {
      converged = true
      break
    }
    // Build orthonormal search basis S = [X, W_orth, P_orth] and AS = [AX, AW_orth, AP_orth]
    let basis : Array[Array[Double]] = []
    let a_basis : Array[Array[Double]] = []
    for j = 0; j < k; j = j + 1 {
      basis.push(x_curr.unsafe_get(j))
      a_basis.push(ax_cols.unsafe_get(j))
    }
    // Precondition and orthogonalize active residuals W against [X, W_orth]
    let mut nw = 0
    for idx = 0; idx < active_res.length(); idx = idx + 1 {
      if basis.length() >= n {
        break
      }
      let r = active_res.unsafe_get(idx)
      let w = match precond {
        Some(m_inv) =>
          apply_real_op(
            m_inv,
            r,
            n,
            "lobpcg: precond returned wrong length",
          )
        None => r
      }
      if ortho_real_vec(w, basis, 1.0e-12) {
        let aw = apply_real_op(
          matvec,
          w,
          n,
          "lobpcg: matvec returned wrong length",
        )
        basis.push(w)
        a_basis.push(aw)
        nw += 1
      }
    }
    // Orthogonalize previous conjugate directions P against [X, W_orth, P_orth] (zero extra matvecs)
    let mut np = 0
    for idx = 0; idx < p_cols.length(); idx = idx + 1 {
      if basis.length() >= n {
        break
      }
      let pv = p_cols.unsafe_get(idx).copy()
      let apv = ap_cols.unsafe_get(idx).copy()
      if ortho_real_paired(pv, apv, basis, a_basis, 1.0e-6) {
        basis.push(pv)
        a_basis.push(apv)
        np += 1
      }
    }
    let m = basis.length()
    if nw == 0 && np == 0 {
      // Try injecting a fresh random direction orthogonal to X if subspace < n
      if m < n {
        let rv = make_deterministic_real_vec(n, seed)
        seed += 1
        if ortho_real_vec(rv, basis, 1.0e-12) {
          let arv = apply_real_op(
            matvec,
            rv,
            n,
            "lobpcg: matvec returned wrong length",
          )
          basis.push(rv)
          a_basis.push(arv)
          nw += 1
        }
      }
      if nw == 0 {
        break
      }
    }
    let m_eff = basis.length()
    // Projected symmetric Rayleigh-Ritz matrix H_sub = S^T * AS
    let h_sub = @matrix.Matrix::zeros(m_eff, m_eff)
    for i = 0; i < m_eff; i = i + 1 {
      let bi = basis.unsafe_get(i)
      for j = i; j < m_eff; j = j + 1 {
        let v = real_dot(bi, a_basis.unsafe_get(j))
        h_sub.unsafe_set(i, j, v)
        h_sub.unsafe_set(j, i, v)
      }
    }
    let rr = @linalg.eigh(h_sub)
    let c_mat = rr.eigenvectors
    vals = Array::makei(k, fn(j) { rr.eigenvalues.unsafe_get(j) })
    // Update P_new = W_orth * C_W + P_orth * C_P and X_new = X * C_X + P_new
    let next_x : Array[Array[Double]] = []
    let next_ax : Array[Array[Double]] = []
    let next_p : Array[Array[Double]] = []
    let next_ap : Array[Array[Double]] = []
    for j = 0; j < k; j = j + 1 {
      let pj = Array::make(n, 0.0)
      let apj = Array::make(n, 0.0)
      for r = k; r < m_eff; r = r + 1 {
        let crj = c_mat.unsafe_get(r, j)
        if crj != 0.0 {
          let br = basis.unsafe_get(r)
          let abr = a_basis.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            pj.unsafe_set(i, pj.unsafe_get(i) + crj * br.unsafe_get(i))
            apj.unsafe_set(i, apj.unsafe_get(i) + crj * abr.unsafe_get(i))
          }
        }
      }
      let xj = pj.copy()
      let axj = apj.copy()
      for r = 0; r < k; r = r + 1 {
        let crj = c_mat.unsafe_get(r, j)
        if crj != 0.0 {
          let br = basis.unsafe_get(r)
          let abr = a_basis.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            xj.unsafe_set(i, xj.unsafe_get(i) + crj * br.unsafe_get(i))
            axj.unsafe_set(i, axj.unsafe_get(i) + crj * abr.unsafe_get(i))
          }
        }
      }
      next_x.push(xj)
      next_ax.push(axj)
      if real_norm2(pj) > 1.0e-14 {
        next_p.push(pj)
        next_ap.push(apj)
      }
    }
    x_curr = next_x
    ax_cols = next_ax
    p_cols = next_p
    ap_cols = next_ap
    // Periodic exact refresh of AX every 25 iterations to eliminate accumulated rounding drift
    if iter % 25 == 0 {
      let clean_x : Array[Array[Double]] = []
      let clean_ax : Array[Array[Double]] = []
      for j = 0; j < k; j = j + 1 {
        let xj = x_curr.unsafe_get(j).copy()
        ignore(ortho_real_vec(xj, clean_x, 0.0))
        clean_x.push(xj)
        clean_ax.push(
          apply_real_op(
            matvec,
            xj,
            n,
            "lobpcg: matvec returned wrong length",
          ),
        )
      }
      x_curr = clean_x
      ax_cols = clean_ax
    }
  }
  // Check convergence on the final updated iterate (in case convergence occurred on iter == max_iter)
  if !converged {
    let mut all_ok = true
    for j = 0; j < k; j = j + 1 {
      let xj = x_curr.unsafe_get(j)
      let axj = ax_cols.unsafe_get(j)
      let lam = vals.unsafe_get(j)
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let d = axj.unsafe_get(i) - lam * xj.unsafe_get(i)
        sq += d * d
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        all_ok = false
        break
      }
    }
    converged = all_ok
  }
  // Pack eigenvectors as n x k Matrix
  let vecs = @matrix.Matrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let xj = x_curr.unsafe_get(j)
    for i = 0; i < n; i = i + 1 {
      vecs.unsafe_set(i, j, xj.unsafe_get(i))
    }
  }
  { values: vals, vectors: vecs, n_iter, converged }
}

///|
/// Matrix-free complex Hermitian LOBPCG computing the `k` smallest eigenvalues and
/// orthonormal eigenvectors of a complex Hermitian operator `matvec` of dimension `n`.
pub fn lobpcg_complex(
  matvec : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  n : Int,
  k : Int,
  precond? : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 200,
) -> ComplexSparseEighResult raise @numeric.NumericError {
  if n < 1 || k < 1 || k > n {
    raise @numeric.InvalidDimension(
      "lobpcg_complex: requires n >= 1 and 1 <= k <= n (got n=\{n}, k=\{k})",
    )
  }
  if tol <= 0.0 || max_iter < 1 {
    raise @numeric.InvalidInput(
      "lobpcg_complex: requires tol > 0 and max_iter >= 1",
    )
  }
  // Initial orthonormal complex basis X (k columns)
  let x_cols : Array[Array[@complex.Complex]] = []
  let mut seed = 313
  while x_cols.length() < k {
    let rv = make_deterministic_complex_vec(n, seed)
    seed += 1
    if ortho_complex_vec(rv, x_cols, 1.0e-12) {
      x_cols.push(rv)
    }
  }
  let mut ax_cols : Array[Array[@complex.Complex]] = []
  for j = 0; j < k; j = j + 1 {
    ax_cols.push(
      apply_complex_op(
        matvec,
        x_cols.unsafe_get(j),
        n,
        "lobpcg_complex: matvec returned wrong length",
      ),
    )
  }
  let h0 = @matrix.ComplexMatrix::zeros(k, k)
  for i = 0; i < k; i = i + 1 {
    let diag = complex_dot(x_cols.unsafe_get(i), ax_cols.unsafe_get(i))
    h0.unsafe_set_parts(i, i, diag.re, 0.0)
    for j = i + 1; j < k; j = j + 1 {
      let hij = complex_dot(x_cols.unsafe_get(i), ax_cols.unsafe_get(j))
      h0.unsafe_set_parts(i, j, hij.re, hij.im)
      h0.unsafe_set_parts(j, i, hij.re, -hij.im)
    }
  }
  let eig0 = @linalg.eigh_complex(h0)
  let mut vals = eig0.values
  let c0 = eig0.vectors
  let mut x_curr : Array[Array[@complex.Complex]] = Array::makei(k, fn(j) {
    let v = Array::make(n, @complex.Complex::zero())
    for r = 0; r < k; r = r + 1 {
      let cr = c0.unsafe_get_re(r, j)
      let ci = c0.unsafe_get_im(r, j)
      let xr = x_cols.unsafe_get(r)
      for i = 0; i < n; i = i + 1 {
        let vi = v.unsafe_get(i)
        let xri = xr.unsafe_get(i)
        v.unsafe_set(
          i,
          @complex.Complex::new(
            vi.re + cr * xri.re - ci * xri.im,
            vi.im + cr * xri.im + ci * xri.re,
          ),
        )
      }
    }
    v
  })
  ax_cols = Array::makei(k, fn(j) {
    let v = Array::make(n, @complex.Complex::zero())
    for r = 0; r < k; r = r + 1 {
      let cr = c0.unsafe_get_re(r, j)
      let ci = c0.unsafe_get_im(r, j)
      let axr = ax_cols.unsafe_get(r)
      for i = 0; i < n; i = i + 1 {
        let vi = v.unsafe_get(i)
        let axri = axr.unsafe_get(i)
        v.unsafe_set(
          i,
          @complex.Complex::new(
            vi.re + cr * axri.re - ci * axri.im,
            vi.im + cr * axri.im + ci * axri.re,
          ),
        )
      }
    }
    v
  })
  let mut p_cols : Array[Array[@complex.Complex]] = []
  let mut ap_cols : Array[Array[@complex.Complex]] = []
  let mut converged = false
  let mut iterations = 0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    iterations = iter
    let active_res : Array[Array[@complex.Complex]] = []
    for j = 0; j < k; j = j + 1 {
      let xj = x_curr.unsafe_get(j)
      let axj = ax_cols.unsafe_get(j)
      let lam = vals.unsafe_get(j)
      let r = Array::makei(n, fn(i) {
        let xi = xj.unsafe_get(i)
        let axi = axj.unsafe_get(i)
        @complex.Complex::new(axi.re - lam * xi.re, axi.im - lam * xi.im)
      })
      let rn = complex_norm2(r)
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if rn > thr {
        active_res.push(r)
      }
    }
    if active_res.length() == 0 {
      converged = true
      break
    }
    let basis : Array[Array[@complex.Complex]] = []
    let a_basis : Array[Array[@complex.Complex]] = []
    for j = 0; j < k; j = j + 1 {
      basis.push(x_curr.unsafe_get(j))
      a_basis.push(ax_cols.unsafe_get(j))
    }
    let mut nw = 0
    for idx = 0; idx < active_res.length(); idx = idx + 1 {
      if basis.length() >= n {
        break
      }
      let r = active_res.unsafe_get(idx)
      let w = match precond {
        Some(m_inv) =>
          apply_complex_op(
            m_inv,
            r,
            n,
            "lobpcg_complex: precond returned wrong length",
          )
        None => r
      }
      if ortho_complex_vec(w, basis, 1.0e-12) {
        let aw = apply_complex_op(
          matvec,
          w,
          n,
          "lobpcg_complex: matvec returned wrong length",
        )
        basis.push(w)
        a_basis.push(aw)
        nw += 1
      }
    }
    let mut np = 0
    for idx = 0; idx < p_cols.length(); idx = idx + 1 {
      if basis.length() >= n {
        break
      }
      let pv = p_cols.unsafe_get(idx).copy()
      let apv = ap_cols.unsafe_get(idx).copy()
      if ortho_complex_paired(pv, apv, basis, a_basis, 1.0e-6) {
        basis.push(pv)
        a_basis.push(apv)
        np += 1
      }
    }
    if nw == 0 && np == 0 {
      if basis.length() < n {
        let rv = make_deterministic_complex_vec(n, seed)
        seed += 1
        if ortho_complex_vec(rv, basis, 1.0e-12) {
          let arv = apply_complex_op(
            matvec,
            rv,
            n,
            "lobpcg_complex: matvec returned wrong length",
          )
          basis.push(rv)
          a_basis.push(arv)
          nw += 1
        }
      }
      if nw == 0 {
        break
      }
    }
    let m_eff = basis.length()
    let h_sub = @matrix.ComplexMatrix::zeros(m_eff, m_eff)
    for i = 0; i < m_eff; i = i + 1 {
      let bi = basis.unsafe_get(i)
      let diag = complex_dot(bi, a_basis.unsafe_get(i))
      h_sub.unsafe_set_parts(i, i, diag.re, 0.0)
      for j = i + 1; j < m_eff; j = j + 1 {
        let hij = complex_dot(bi, a_basis.unsafe_get(j))
        h_sub.unsafe_set_parts(i, j, hij.re, hij.im)
        h_sub.unsafe_set_parts(j, i, hij.re, -hij.im)
      }
    }
    let rr = @linalg.eigh_complex(h_sub)
    let c_mat = rr.vectors
    vals = Array::makei(k, fn(j) { rr.values.unsafe_get(j) })
    let next_x : Array[Array[@complex.Complex]] = []
    let next_ax : Array[Array[@complex.Complex]] = []
    let next_p : Array[Array[@complex.Complex]] = []
    let next_ap : Array[Array[@complex.Complex]] = []
    for j = 0; j < k; j = j + 1 {
      let pj = Array::make(n, @complex.Complex::zero())
      let apj = Array::make(n, @complex.Complex::zero())
      for r = k; r < m_eff; r = r + 1 {
        let cr = c_mat.unsafe_get_re(r, j)
        let ci = c_mat.unsafe_get_im(r, j)
        if cr != 0.0 || ci != 0.0 {
          let br = basis.unsafe_get(r)
          let abr = a_basis.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            let pji = pj.unsafe_get(i)
            let apji = apj.unsafe_get(i)
            let bri = br.unsafe_get(i)
            let abri = abr.unsafe_get(i)
            pj.unsafe_set(
              i,
              @complex.Complex::new(
                pji.re + cr * bri.re - ci * bri.im,
                pji.im + cr * bri.im + ci * bri.re,
              ),
            )
            apj.unsafe_set(
              i,
              @complex.Complex::new(
                apji.re + cr * abri.re - ci * abri.im,
                apji.im + cr * abri.im + ci * abri.re,
              ),
            )
          }
        }
      }
      let xj = pj.copy()
      let axj = apj.copy()
      for r = 0; r < k; r = r + 1 {
        let cr = c_mat.unsafe_get_re(r, j)
        let ci = c_mat.unsafe_get_im(r, j)
        if cr != 0.0 || ci != 0.0 {
          let br = basis.unsafe_get(r)
          let abr = a_basis.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            let xji = xj.unsafe_get(i)
            let axji = axj.unsafe_get(i)
            let bri = br.unsafe_get(i)
            let abri = abr.unsafe_get(i)
            xj.unsafe_set(
              i,
              @complex.Complex::new(
                xji.re + cr * bri.re - ci * bri.im,
                xji.im + cr * bri.im + ci * bri.re,
              ),
            )
            axj.unsafe_set(
              i,
              @complex.Complex::new(
                axji.re + cr * abri.re - ci * abri.im,
                axji.im + cr * abri.im + ci * abri.re,
              ),
            )
          }
        }
      }
      next_x.push(xj)
      next_ax.push(axj)
      if complex_norm2(pj) > 1.0e-14 {
        next_p.push(pj)
        next_ap.push(apj)
      }
    }
    x_curr = next_x
    ax_cols = next_ax
    p_cols = next_p
    ap_cols = next_ap
    if iter % 25 == 0 {
      let clean_x : Array[Array[@complex.Complex]] = []
      let clean_ax : Array[Array[@complex.Complex]] = []
      for j = 0; j < k; j = j + 1 {
        let xj = x_curr.unsafe_get(j).copy()
        ignore(ortho_complex_vec(xj, clean_x, 0.0))
        clean_x.push(xj)
        clean_ax.push(
          apply_complex_op(
            matvec,
            xj,
            n,
            "lobpcg_complex: matvec returned wrong length",
          ),
        )
      }
      x_curr = clean_x
      ax_cols = clean_ax
    }
  }
  if !converged {
    let mut all_ok = true
    for j = 0; j < k; j = j + 1 {
      let xj = x_curr.unsafe_get(j)
      let axj = ax_cols.unsafe_get(j)
      let lam = vals.unsafe_get(j)
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let xi = xj.unsafe_get(i)
        let axi = axj.unsafe_get(i)
        let dre = axi.re - lam * xi.re
        let dim = axi.im - lam * xi.im
        sq += dre * dre + dim * dim
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        all_ok = false
        break
      }
    }
    converged = all_ok
  }
  let vecs = @matrix.ComplexMatrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let xj = x_curr.unsafe_get(j)
    for i = 0; i < n; i = i + 1 {
      let v = xj.unsafe_get(i)
      vecs.unsafe_set_parts(i, j, v.re, v.im)
    }
  }
  { eigenvalues: vals, eigenvectors: vecs, iterations, converged }
}

///|
/// Preconditioned complex Hermitian Block Davidson solver for standard `H * psi = e * psi`
/// and generalized `H * psi = e * S * psi` (when `b_matvec` is provided) eigenproblems.
///
/// Uses diagonal preconditioning `(diag_h[i] - e_j)^{-1}` (standard in plane-wave DFT and
/// configuration-interaction quantum chemistry) with automatic subspace collapse/restart
/// when the trial basis exceeds `max_subspace`.
pub fn davidson_complex(
  matvec : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  diag_h : Array[Double],
  n : Int,
  k : Int,
  b_matvec? : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  max_subspace? : Int = 0,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 200,
) -> ComplexSparseEighResult raise @numeric.NumericError {
  if n < 1 || k < 1 || k > n {
    raise @numeric.InvalidDimension(
      "davidson_complex: requires n >= 1 and 1 <= k <= n (got n=\{n}, k=\{k})",
    )
  }
  if diag_h.length() != n {
    raise @numeric.InvalidDimension(
      "davidson_complex: diag_h length (\{diag_h.length()}) != n (\{n})",
    )
  }
  if tol <= 0.0 || max_iter < 1 {
    raise @numeric.InvalidInput(
      "davidson_complex: requires tol > 0 and max_iter >= 1",
    )
  }
  let max_sub = if max_subspace <= 0 {
    let target = if 4 * k > k + 20 { 4 * k } else { k + 20 }
    if target < n { target } else { n }
  } else {
    let min_sub = if 2 * k < n { 2 * k } else { n }
    let capped = if max_subspace < min_sub { min_sub } else { max_subspace }
    if capped < n { capped } else { n }
  }
  // Pick k indices with smallest diagonal entries of H as initial trial basis
  let chosen = Array::make(n, false)
  let init_idx : Array[Int] = []
  for _j = 0; _j < k; _j = _j + 1 {
    let mut best_i = -1
    let mut best_v = 1.0e308
    for i = 0; i < n; i = i + 1 {
      if !chosen.unsafe_get(i) {
        let di = diag_h.unsafe_get(i)
        if best_i < 0 || di < best_v {
          best_i = i
          best_v = di
        }
      }
    }
    chosen.unsafe_set(best_i, true)
    init_idx.push(best_i)
  }
  let mut v_basis : Array[Array[@complex.Complex]] = []
  let mut hv_basis : Array[Array[@complex.Complex]] = []
  let mut sv_basis : Array[Array[@complex.Complex]] = []
  let is_gen = match b_matvec {
    Some(_) => true
    None => false
  }
  for j = 0; j < k; j = j + 1 {
    let e_vec = Array::make(n, @complex.Complex::zero())
    e_vec.unsafe_set(init_idx.unsafe_get(j), @complex.Complex::one())
    v_basis.push(e_vec)
    hv_basis.push(
      apply_complex_op(
        matvec,
        e_vec,
        n,
        "davidson_complex: matvec returned wrong length",
      ),
    )
    match b_matvec {
      Some(s_mv) =>
        sv_basis.push(
          apply_complex_op(
            s_mv,
            e_vec,
            n,
            "davidson_complex: b_matvec returned wrong length",
          ),
        )
      None => ()
    }
  }
  // Scale-relative Davidson preconditioner floor (adapts to Hamiltonian energy scale)
  let mut diag_scale = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = diag_h.unsafe_get(i).abs()
    if d > diag_scale {
      diag_scale = d
    }
  }
  let precond_floor = if 1.0e-4 * diag_scale > 1.0e-12 {
    1.0e-4 * diag_scale
  } else {
    1.0e-12
  }
  let mut vals = Array::make(k, 0.0)
  let mut ritz_x : Array[Array[@complex.Complex]] = v_basis.copy()
  let mut converged = false
  let mut iterations = 0
  let mut seed = 701
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    iterations = iter
    let m = v_basis.length()
    // Build projected Hermitian H_sub = V^H * HV (and S_sub = V^H * SV if generalized)
    let h_sub = @matrix.ComplexMatrix::zeros(m, m)
    for i = 0; i < m; i = i + 1 {
      let vi = v_basis.unsafe_get(i)
      let d = complex_dot(vi, hv_basis.unsafe_get(i))
      h_sub.unsafe_set_parts(i, i, d.re, 0.0)
      for j = i + 1; j < m; j = j + 1 {
        let hij = complex_dot(vi, hv_basis.unsafe_get(j))
        h_sub.unsafe_set_parts(i, j, hij.re, hij.im)
        h_sub.unsafe_set_parts(j, i, hij.re, -hij.im)
      }
    }
    let rr = match b_matvec {
      Some(_) => {
        let s_sub = @matrix.ComplexMatrix::zeros(m, m)
        for i = 0; i < m; i = i + 1 {
          let vi = v_basis.unsafe_get(i)
          let d = complex_dot(vi, sv_basis.unsafe_get(i))
          s_sub.unsafe_set_parts(i, i, d.re, 0.0)
          for j = i + 1; j < m; j = j + 1 {
            let sij = complex_dot(vi, sv_basis.unsafe_get(j))
            s_sub.unsafe_set_parts(i, j, sij.re, sij.im)
            s_sub.unsafe_set_parts(j, i, sij.re, -sij.im)
          }
        }
        @linalg.eigh_complex_generalized(h_sub, s_sub)
      }
      None => @linalg.eigh_complex(h_sub)
    }
    let c_mat = rr.vectors
    vals = Array::makei(k, fn(j) { rr.values.unsafe_get(j) })
    // Form lowest k Ritz vectors X, HX (and SX if generalized)
    let next_x : Array[Array[@complex.Complex]] = []
    let next_hx : Array[Array[@complex.Complex]] = []
    let next_sx : Array[Array[@complex.Complex]] = []
    for j = 0; j < k; j = j + 1 {
      let xj = Array::make(n, @complex.Complex::zero())
      let hxj = Array::make(n, @complex.Complex::zero())
      let sxj = if is_gen {
        Array::make(n, @complex.Complex::zero())
      } else {
        []
      }
      for r = 0; r < m; r = r + 1 {
        let cr = c_mat.unsafe_get_re(r, j)
        let ci = c_mat.unsafe_get_im(r, j)
        if cr != 0.0 || ci != 0.0 {
          let vr = v_basis.unsafe_get(r)
          let hvr = hv_basis.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            let xji = xj.unsafe_get(i)
            let hxji = hxj.unsafe_get(i)
            let vri = vr.unsafe_get(i)
            let hvri = hvr.unsafe_get(i)
            xj.unsafe_set(
              i,
              @complex.Complex::new(
                xji.re + cr * vri.re - ci * vri.im,
                xji.im + cr * vri.im + ci * vri.re,
              ),
            )
            hxj.unsafe_set(
              i,
              @complex.Complex::new(
                hxji.re + cr * hvri.re - ci * hvri.im,
                hxji.im + cr * hvri.im + ci * hvri.re,
              ),
            )
          }
          if is_gen {
            let svr = sv_basis.unsafe_get(r)
            for i = 0; i < n; i = i + 1 {
              let sxji = sxj.unsafe_get(i)
              let svri = svr.unsafe_get(i)
              sxj.unsafe_set(
                i,
                @complex.Complex::new(
                  sxji.re + cr * svri.re - ci * svri.im,
                  sxji.im + cr * svri.im + ci * svri.re,
                ),
              )
            }
          }
        }
      }
      next_x.push(xj)
      next_hx.push(hxj)
      if is_gen {
        next_sx.push(sxj)
      }
    }
    ritz_x = next_x
    // Compute residuals and preconditioned correction vectors for unconverged pairs
    let corrections : Array[Array[@complex.Complex]] = []
    for j = 0; j < k; j = j + 1 {
      let lam = vals.unsafe_get(j)
      let hxj = next_hx.unsafe_get(j)
      let rhs_j = if is_gen { next_sx.unsafe_get(j) } else { next_x.unsafe_get(j) }
      let r = Array::makei(n, fn(i) {
        let hxi = hxj.unsafe_get(i)
        let ri = rhs_j.unsafe_get(i)
        @complex.Complex::new(hxi.re - lam * ri.re, hxi.im - lam * ri.im)
      })
      let rn = complex_norm2(r)
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if rn > thr {
        // Diagonal Davidson preconditioner: t_i = -r_i / (diag_h[i] - lam) with scale-aware floor
        let t_vec = Array::makei(n, fn(i) {
          let diff = diag_h.unsafe_get(i) - lam
          let denom = if diff.abs() < precond_floor {
            if diff >= 0.0 { precond_floor } else { -precond_floor }
          } else {
            diff
          }
          let ri = r.unsafe_get(i)
          @complex.Complex::new(-ri.re / denom, -ri.im / denom)
        })
        corrections.push(t_vec)
      }
    }
    if corrections.length() == 0 {
      converged = true
      break
    }
    // Subspace restart (collapse to current k Ritz vectors) if adding corrections exceeds max_sub
    if m + corrections.length() > max_sub && m > k {
      let new_v : Array[Array[@complex.Complex]] = []
      let new_hv : Array[Array[@complex.Complex]] = []
      let new_sv : Array[Array[@complex.Complex]] = []
      for j = 0; j < k; j = j + 1 {
        let xj = next_x.unsafe_get(j).copy()
        let hxj = next_hx.unsafe_get(j).copy()
        if is_gen {
          let sxj = next_sx.unsafe_get(j).copy()
          if ortho_complex_triplet(xj, hxj, sxj, new_v, new_hv, new_sv, 1.0e-12) {
            new_v.push(xj)
            new_hv.push(hxj)
            new_sv.push(sxj)
          }
        } else if ortho_complex_paired(xj, hxj, new_v, new_hv, 1.0e-12) {
          new_v.push(xj)
          new_hv.push(hxj)
        }
      }
      // Guarantee restart basis retains at least k orthonormal vectors
      let mut fill_tries = 0
      while new_v.length() < k && fill_tries < 4 * n + 64 {
        let rv = make_deterministic_complex_vec(n, seed)
        seed += 1
        if ortho_complex_vec(rv, new_v, 1.0e-12) {
          new_v.push(rv)
          new_hv.push(
            apply_complex_op(
              matvec,
              rv,
              n,
              "davidson_complex: matvec returned wrong length",
            ),
          )
          match b_matvec {
            Some(s_mv) =>
              new_sv.push(
                apply_complex_op(
                  s_mv,
                  rv,
                  n,
                  "davidson_complex: b_matvec returned wrong length",
                ),
              )
            None => ()
          }
        }
        fill_tries += 1
      }
      if new_v.length() < k {
        raise @numeric.NumericalInstability(
          "davidson_complex: failed to maintain orthonormal basis of size \{k} on restart",
        )
      }
      v_basis = new_v
      hv_basis = new_hv
      sv_basis = new_sv
    }
    // Expand subspace with orthogonalized correction vectors
    let mut added = 0
    for c_idx = 0; c_idx < corrections.length(); c_idx = c_idx + 1 {
      if v_basis.length() >= n || v_basis.length() >= max_sub {
        break
      }
      let t_vec = corrections.unsafe_get(c_idx)
      if ortho_complex_vec(t_vec, v_basis, 1.0e-12) {
        let hv = apply_complex_op(
          matvec,
          t_vec,
          n,
          "davidson_complex: matvec returned wrong length",
        )
        v_basis.push(t_vec)
        hv_basis.push(hv)
        match b_matvec {
          Some(s_mv) =>
            sv_basis.push(
              apply_complex_op(
                s_mv,
                t_vec,
                n,
                "davidson_complex: b_matvec returned wrong length",
              ),
            )
          None => ()
        }
        added += 1
      }
    }
    if added == 0 && v_basis.length() < n {
      let rv = make_deterministic_complex_vec(n, seed)
      seed += 1
      if ortho_complex_vec(rv, v_basis, 1.0e-12) {
        v_basis.push(rv)
        hv_basis.push(
          apply_complex_op(
            matvec,
            rv,
            n,
            "davidson_complex: matvec returned wrong length",
          ),
        )
        match b_matvec {
          Some(s_mv) =>
            sv_basis.push(
              apply_complex_op(
                s_mv,
                rv,
                n,
                "davidson_complex: b_matvec returned wrong length",
              ),
            )
          None => ()
        }
      } else {
        break
      }
    }
  }
  let vecs = @matrix.ComplexMatrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let xj = ritz_x.unsafe_get(j)
    for i = 0; i < n; i = i + 1 {
      let v = xj.unsafe_get(i)
      vecs.unsafe_set_parts(i, j, v.re, v.im)
    }
  }
  { eigenvalues: vals, eigenvectors: vecs, iterations, converged }
}
