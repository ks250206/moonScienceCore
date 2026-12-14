///|
/// Large-scale sparse eigenvalue and singular value solvers:
/// - `eigsh`: Thick-restarted Lanczos with full double MGS reorthogonalization and optional
///   shift-invert mode (`sigma?`) via `sparse_lu` for interior / smallest eigenvalues.
/// - `svds`: Thick-restarted Golub-Kahan-Lanczos bidiagonalization for largest `k` singular triplets.

///|
/// Eigenvalue selection criterion for `eigsh`.
#derive(Eq, Debug)
pub(all) enum EigenWhich {
  LargestAlgebraic
  SmallestAlgebraic
  LargestMagnitude
  SmallestMagnitude
}

///|
/// Result of sparse symmetric eigenvalue decomposition `eigsh`.
#derive(Debug)
pub struct SparseEighResult {
  values : Array[Double]
  vectors : @matrix.Matrix
  n_iter : Int
  converged : Bool
}

///|
/// Result of sparse truncated singular value decomposition `svds`.
#derive(Debug)
pub struct SparseSvdResult {
  u : @matrix.Matrix
  s : Array[Double]
  vt : @matrix.Matrix
  n_iter : Int
  converged : Bool
}

///|
fn vec_dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    s += a.unsafe_get(i) * b.unsafe_get(i)
  }
  s
}

///|
fn vec_norm(a : Array[Double]) -> Double {
  vec_dot(a, a).sqrt()
}

///|
/// Deterministic pseudo-random starting vector (avoids zero overlap with symmetric modes).
fn deterministic_unit_vec(n : Int, seed : Int) -> Array[Double] {
  let v = Array::make(n, 0.0)
  let mut state = (seed.to_uint64() * 0x9E3779B97F4A7C15UL) ^ 0xBF58476D1CE4E5B9UL
  if state == 0UL {
    state = 0x9E3779B97F4A7C15UL
  }
  for i = 0; i < n; i = i + 1 {
    state = state ^ (state >> 12)
    state = state ^ (state << 25)
    state = state ^ (state >> 27)
    let x = ((state * 0x2545F4914F6CDD1DUL) >> 11).to_double() * (1.0 / 9007199254740992.0)
    v[i] = x - 0.5
  }
  let nrm = vec_norm(v)
  if nrm > 0.0 {
    for i = 0; i < n; i = i + 1 {
      v[i] = v[i] / nrm
    }
  } else if n > 0 {
    v[0] = 1.0
  }
  v
}

///|
/// Double Modified Gram-Schmidt orthogonalization of `w` against basis `q[0..count-1]`.
fn orthogonalize_against(
  w : Array[Double],
  basis : Array[Array[Double]],
  count : Int,
) -> Unit {
  let n = w.length()
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for j = 0; j < count; j = j + 1 {
      let qj = basis[j]
      let h = vec_dot(qj, w)
      for i = 0; i < n; i = i + 1 {
        w.unsafe_set(i, w.unsafe_get(i) - h * qj.unsafe_get(i))
      }
    }
  }
}

///|
/// Selects `k` eigenvalue indices according to `which` from ascending-sorted eigenvalues `vals`.
fn select_eigh_indices(
  vals : Array[Double],
  k : Int,
  which : EigenWhich,
) -> Array[Int] {
  let m = vals.length()
  let idx = Array::makei(m, fn(i) { i })
  match which {
    SmallestAlgebraic => ()
    LargestAlgebraic =>
      // Sort descending
      for i = 0; i < m; i = i + 1 {
        for j = i + 1; j < m; j = j + 1 {
          if vals[idx[j]] > vals[idx[i]] {
            let t = idx[i]
            idx[i] = idx[j]
            idx[j] = t
          }
        }
      }
    LargestMagnitude =>
      for i = 0; i < m; i = i + 1 {
        for j = i + 1; j < m; j = j + 1 {
          if vals[idx[j]].abs() > vals[idx[i]].abs() {
            let t = idx[i]
            idx[i] = idx[j]
            idx[j] = t
          }
        }
      }
    SmallestMagnitude =>
      for i = 0; i < m; i = i + 1 {
        for j = i + 1; j < m; j = j + 1 {
          if vals[idx[j]].abs() < vals[idx[i]].abs() {
            let t = idx[i]
            idx[i] = idx[j]
            idx[j] = t
          }
        }
      }
  }
  let out : Array[Int] = []
  let lim = @cmp.minimum(k, m)
  for i = 0; i < lim; i = i + 1 {
    out.push(idx[i])
  }
  out
}

///|
/// Builds `A - sigma * I` as a `CsrMatrix`.
fn csr_shift_identity(
  a : CsrMatrix,
  sigma : Double,
) -> CsrMatrix raise @numeric.NumericError {
  let n = a.rows
  let coo = CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    let mut has_diag = false
    for p = a.indptr[i]; p < a.indptr[i + 1]; p = p + 1 {
      let col = a.indices[p]
      let v = a.values[p]
      if col == i {
        has_diag = true
        coo.push(i, col, v - sigma)
      } else {
        coo.push(i, col, v)
      }
    }
    if !has_diag {
      coo.push(i, i, -sigma)
    }
  }
  coo.to_csr()
}

///|
/// Computes `k` extreme or interior eigenvalues and eigenvectors of a real symmetric sparse matrix `A`.
/// - When `sigma` is `None`, runs thick-restarted Lanczos directly on `A` selecting by `which`.
/// - When `sigma` is `Some(s)`, factorizes `A - s * I` via `sparse_lu` and runs shift-invert
///   Lanczos to accurately find the `k` eigenvalues closest to `s`.
/// Returned eigenvalues are sorted in ascending algebraic order; columns of `vectors` (`n x k`) are orthonormal.
pub fn eigsh(
  a : CsrMatrix,
  k : Int,
  which? : EigenWhich = EigenWhich::LargestAlgebraic,
  sigma? : Double,
  ncv? : Int,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 200,
) -> SparseEighResult raise @numeric.NumericError {
  let n = a.rows
  if n != a.cols || n == 0 {
    raise @numeric.InvalidDimension("eigsh: matrix must be non-empty and square")
  }
  if k <= 0 || k > n {
    raise @numeric.InvalidInput("eigsh: k must satisfy 1 <= k <= n")
  }
  // Small matrices or requesting all/nearly-all eigenvalues: direct dense eigh
  if n <= 32 || k >= n - 1 {
    let dense = a.to_dense()
    let eig = @linalg.eigh(dense)
    let picked = match sigma {
      Some(s) => {
        let idx = Array::makei(n, fn(i) { i })
        for i = 0; i < n; i = i + 1 {
          for j = i + 1; j < n; j = j + 1 {
            if (eig.eigenvalues[idx[j]] - s).abs() < (eig.eigenvalues[idx[i]] - s).abs() {
              let t = idx[i]
              idx[i] = idx[j]
              idx[j] = t
            }
          }
        }
        let out : Array[Int] = []
        for i = 0; i < k; i = i + 1 {
          out.push(idx[i])
        }
        out
      }
      None => select_eigh_indices(eig.eigenvalues, k, which)
    }
    // Sort picked indices by ascending eigenvalue
    for i = 0; i < k; i = i + 1 {
      for j = i + 1; j < k; j = j + 1 {
        if eig.eigenvalues[picked[j]] < eig.eigenvalues[picked[i]] {
          let t = picked[i]
          picked[i] = picked[j]
          picked[j] = t
        }
      }
    }
    let vals = Array::makei(k, fn(j) { eig.eigenvalues[picked[j]] })
    let vecs = @matrix.Matrix::zeros(n, k)
    for j = 0; j < k; j = j + 1 {
      let col = picked[j]
      for i = 0; i < n; i = i + 1 {
        vecs.unsafe_set(i, j, eig.eigenvectors.unsafe_get(i, col))
      }
    }
    return { values: vals, vectors: vecs, n_iter: 1, converged: true }
  }

  let (op, eff_which, is_shift_invert) : (
    (Array[Double]) -> Array[Double] raise @numeric.NumericError,
    EigenWhich,
    Bool,
  ) = match sigma {
    Some(s) => {
      let shifted = csr_shift_identity(a, s)
      let lu = sparse_lu(shifted)
      ((v) => lu.solve(v), EigenWhich::LargestMagnitude, true)
    }
    None => ((v) => a.mat_vec(v), which, false)
  }

  let m_sub = match ncv {
    Some(v) => @cmp.minimum(n, @cmp.maximum(k + 4, v))
    None => @cmp.minimum(n, @cmp.maximum(2 * k + 10, 24))
  }
  let keep = @cmp.minimum(m_sub - 2, @cmp.maximum(k + 2, k))

  let basis : Array[Array[Double]] = []
  basis.push(deterministic_unit_vec(n, 1))
  let mut start_col = 0
  let mut converged = false
  let mut n_iter = 0
  let mut best_vals = Array::make(k, 0.0)
  let mut best_vecs : Array[Array[Double]] = Array::makei(k, fn(_) { Array::make(n, 0.0) })

  for restart = 0; restart < max_iter; restart = restart + 1 {
    n_iter = restart + 1
    // Expand Krylov subspace from basis[0..start_col] up to m_sub vectors
    let mut m_act = basis.length()
    let mut seed_counter = restart * 17 + 3
    while m_act < m_sub {
      let w = op(basis[m_act - 1])
      let w_in = vec_norm(w)
      orthogonalize_against(w, basis, m_act)
      let nrm = vec_norm(w)
      if nrm <= 1.0e-13 * @cmp.maximum(1.0e-300, w_in) {
        // Invariant subspace reached: inject fresh orthogonal vector if needed
        let fresh = deterministic_unit_vec(n, seed_counter)
        seed_counter += 1
        orthogonalize_against(fresh, basis, m_act)
        let fnrm = vec_norm(fresh)
        if fnrm <= 1.0e-12 {
          break
        }
        for i = 0; i < n; i = i + 1 {
          fresh[i] = fresh[i] / fnrm
        }
        basis.push(fresh)
      } else {
        for i = 0; i < n; i = i + 1 {
          w[i] = w[i] / nrm
        }
        basis.push(w)
      }
      m_act += 1
    }
    // Form exact symmetric Rayleigh-Ritz projected matrix H = Q^T * Op(Q)
    let op_q : Array[Array[Double]] = Array::makei(m_act, (j) => op(basis[j]))
    let mut op_scale = 0.0
    for j = 0; j < m_act; j = j + 1 {
      let nq = vec_norm(op_q[j])
      if nq > op_scale { op_scale = nq }
    }
    let h_mat = @matrix.Matrix::zeros(m_act, m_act)
    for i = 0; i < m_act; i = i + 1 {
      for j = i; j < m_act; j = j + 1 {
        let val = vec_dot(basis[i], op_q[j])
        h_mat.unsafe_set(i, j, val)
        h_mat.unsafe_set(j, i, val)
      }
    }
    let eig = @linalg.eigh(h_mat)
    let chosen = select_eigh_indices(eig.eigenvalues, k, eff_which)
    // Reconstruct Ritz vectors and check scale-invariant residuals against Op
    let mut max_rel_res = 0.0
    let mut worst_r = 0
    let ritz_vecs : Array[Array[Double]] = []
    let ritz_vals : Array[Double] = []
    for idx_pos = 0; idx_pos < k; idx_pos = idx_pos + 1 {
      let c = chosen[idx_pos]
      let mu = eig.eigenvalues[c]
      let rv = Array::make(n, 0.0)
      let op_rv = Array::make(n, 0.0)
      for j = 0; j < m_act; j = j + 1 {
        let coeff = eig.eigenvectors.unsafe_get(j, c)
        let qj = basis[j]
        let oqj = op_q[j]
        for i = 0; i < n; i = i + 1 {
          rv.unsafe_set(i, rv.unsafe_get(i) + coeff * qj.unsafe_get(i))
          op_rv.unsafe_set(i, op_rv.unsafe_get(i) + coeff * oqj.unsafe_get(i))
        }
      }
      let mut res_sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let d = op_rv.unsafe_get(i) - mu * rv.unsafe_get(i)
        res_sq += d * d
      }
      let denom = @cmp.maximum(mu.abs(), @cmp.maximum(1.0e-300, op_scale * 1.0e-14))
      let rel = res_sq.sqrt() / denom
      if rel > max_rel_res {
        max_rel_res = rel
        worst_r = idx_pos
      }
      ritz_vecs.push(rv)
      ritz_vals.push(mu)
    }
    best_vals = ritz_vals
    best_vecs = ritz_vecs
    if max_rel_res <= tol || m_act >= n || op_scale == 0.0 {
      converged = true
      break
    }
    // Thick restart: keep `keep` best Ritz vectors + worst unconverged residual direction
    let keep_idx = select_eigh_indices(eig.eigenvalues, @cmp.minimum(keep, m_act - 1), eff_which)
    let next_basis : Array[Array[Double]] = []
    for c in keep_idx {
      let rv = Array::make(n, 0.0)
      for j = 0; j < m_act; j = j + 1 {
        let coeff = eig.eigenvectors.unsafe_get(j, c)
        let qj = basis[j]
        for i = 0; i < n; i = i + 1 {
          rv.unsafe_set(i, rv.unsafe_get(i) + coeff * qj.unsafe_get(i))
        }
      }
      orthogonalize_against(rv, next_basis, next_basis.length())
      let nrm = vec_norm(rv)
      if nrm > 1.0e-13 {
        for i = 0; i < n; i = i + 1 {
          rv[i] = rv[i] / nrm
        }
        next_basis.push(rv)
      }
    }
    // Append normalized residual of the worst unconverged Ritz pair to drive convergence
    let c0 = chosen[worst_r]
    let mu0 = eig.eigenvalues[c0]
    let res0 = Array::make(n, 0.0)
    for j = 0; j < m_act; j = j + 1 {
      let coeff = eig.eigenvectors.unsafe_get(j, c0)
      let qj = basis[j]
      let oqj = op_q[j]
      for i = 0; i < n; i = i + 1 {
        res0.unsafe_set(i, res0.unsafe_get(i) + coeff * (oqj.unsafe_get(i) - mu0 * qj.unsafe_get(i)))
      }
    }
    orthogonalize_against(res0, next_basis, next_basis.length())
    let rnrm = vec_norm(res0)
    if rnrm > 1.0e-13 * @cmp.maximum(1.0e-300, op_scale) {
      for i = 0; i < n; i = i + 1 {
        res0[i] = res0[i] / rnrm
      }
      next_basis.push(res0)
    } else {
      let fresh = deterministic_unit_vec(n, restart + 99)
      orthogonalize_against(fresh, next_basis, next_basis.length())
      let fnrm = vec_norm(fresh)
      if fnrm > 1.0e-13 {
        for i = 0; i < n; i = i + 1 {
          fresh[i] = fresh[i] / fnrm
        }
        next_basis.push(fresh)
      }
    }
    basis.clear()
    for v in next_basis {
      basis.push(v)
    }
    start_col = basis.length()
    ignore(start_col)
  }

  // Convert shift-invert eigenvalues back via Rayleigh quotient of A for full accuracy
  let final_vals = Array::make(k, 0.0)
  for j = 0; j < k; j = j + 1 {
    if is_shift_invert {
      let av = a.mat_vec(best_vecs[j])
      final_vals[j] = vec_dot(best_vecs[j], av)
    } else {
      final_vals[j] = best_vals[j]
    }
  }
  // Sort output ascending by eigenvalue
  let order = Array::makei(k, fn(i) { i })
  for i = 0; i < k; i = i + 1 {
    for j = i + 1; j < k; j = j + 1 {
      if final_vals[order[j]] < final_vals[order[i]] {
        let t = order[i]
        order[i] = order[j]
        order[j] = t
      }
    }
  }
  let sorted_vals = Array::makei(k, fn(j) { final_vals[order[j]] })
  let vecs_mat = @matrix.Matrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let v = best_vecs[order[j]]
    for i = 0; i < n; i = i + 1 {
      vecs_mat.unsafe_set(i, j, v[i])
    }
  }
  { values: sorted_vals, vectors: vecs_mat, n_iter, converged }
}

///|
/// Computes the `k` largest singular values and singular vectors (`A ≈ U * diag(s) * V^T`)
/// of a sparse `m x n` matrix via thick-restarted Golub-Kahan-Lanczos bidiagonalization
/// with full two-sided reorthogonalization.
pub fn svds(
  a : CsrMatrix,
  k : Int,
  ncv? : Int,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 200,
) -> SparseSvdResult raise @numeric.NumericError {
  let m = a.rows
  let n = a.cols
  let min_dim = @cmp.minimum(m, n)
  if min_dim == 0 {
    raise @numeric.InvalidDimension("svds: empty matrix")
  }
  if k <= 0 || k > min_dim {
    raise @numeric.InvalidInput("svds: k must satisfy 1 <= k <= min(m, n)")
  }
  // Direct dense SVD for small matrices or full rank request
  if min_dim <= 32 || k >= min_dim - 1 {
    let dense = a.to_dense()
    let res = @linalg.svd(dense)
    let u = @matrix.Matrix::zeros(m, k)
    let vt = @matrix.Matrix::zeros(k, n)
    let s = Array::makei(k, fn(j) { res.s[j] })
    for j = 0; j < k; j = j + 1 {
      for i = 0; i < m; i = i + 1 {
        u.unsafe_set(i, j, res.u.unsafe_get(i, j))
      }
      for i = 0; i < n; i = i + 1 {
        vt.unsafe_set(j, i, res.vt.unsafe_get(j, i))
      }
    }
    return { u, s, vt, n_iter: 1, converged: true }
  }
  let at = a.transpose()
  let m_sub = match ncv {
    Some(v) => @cmp.minimum(min_dim, @cmp.maximum(k + 4, v))
    None => @cmp.minimum(min_dim, @cmp.maximum(2 * k + 10, 24))
  }
  let keep = @cmp.minimum(m_sub - 2, @cmp.maximum(k + 2, k))

  let v_basis : Array[Array[Double]] = []
  let u_basis : Array[Array[Double]] = []
  v_basis.push(deterministic_unit_vec(n, 7))

  let mut converged = false
  let mut n_iter = 0
  let mut best_s = Array::make(k, 0.0)
  let mut best_u : Array[Array[Double]] = Array::makei(k, fn(_) { Array::make(m, 0.0) })
  let mut best_v : Array[Array[Double]] = Array::makei(k, fn(_) { Array::make(n, 0.0) })

  for restart = 0; restart < max_iter; restart = restart + 1 {
    n_iter = restart + 1
    let mut seed_c = restart * 23 + 11
    // Expand Golub-Kahan subspace until v_basis and u_basis both have m_sub vectors
    while u_basis.length() < m_sub {
      let j = u_basis.length()
      if j >= v_basis.length() {
        let fresh_v = deterministic_unit_vec(n, seed_c)
        seed_c += 1
        orthogonalize_against(fresh_v, v_basis, v_basis.length())
        let vn = vec_norm(fresh_v)
        if vn <= 1.0e-12 {
          break
        }
        for i = 0; i < n; i = i + 1 {
          fresh_v[i] = fresh_v[i] / vn
        }
        v_basis.push(fresh_v)
      }
      // u_j = A * v_j, orthogonalized against u_basis
      let uj = a.mat_vec(v_basis[j])
      let uj_in = vec_norm(uj)
      orthogonalize_against(uj, u_basis, u_basis.length())
      let un = vec_norm(uj)
      if un <= 1.0e-13 * @cmp.maximum(1.0e-300, uj_in) {
        let fresh_u = deterministic_unit_vec(m, seed_c)
        seed_c += 1
        orthogonalize_against(fresh_u, u_basis, u_basis.length())
        let fnrm = vec_norm(fresh_u)
        if fnrm <= 1.0e-12 {
          break
        }
        for i = 0; i < m; i = i + 1 {
          fresh_u[i] = fresh_u[i] / fnrm
        }
        u_basis.push(fresh_u)
      } else {
        for i = 0; i < m; i = i + 1 {
          uj[i] = uj[i] / un
        }
        u_basis.push(uj)
      }
      // Next right vector v_{j+1} = A^T * u_j, orthogonalized against v_basis
      if v_basis.length() < m_sub {
        let vj = at.mat_vec(u_basis[j])
        let vj_in = vec_norm(vj)
        orthogonalize_against(vj, v_basis, v_basis.length())
        let vn = vec_norm(vj)
        if vn > 1.0e-13 * @cmp.maximum(1.0e-300, vj_in) {
          for i = 0; i < n; i = i + 1 {
            vj[i] = vj[i] / vn
          }
          v_basis.push(vj)
        }
      }
    }
    let mu = u_basis.length()
    let mv = v_basis.length()
    let av_list : Array[Array[Double]] = Array::makei(mv, (j) => a.mat_vec(v_basis[j]))
    let mut a_scale = 0.0
    for j = 0; j < mv; j = j + 1 {
      let nj = vec_norm(av_list[j])
      if nj > a_scale { a_scale = nj }
    }
    // Projected matrix B = U^T * A * V (mu x mv)
    let b_proj = @matrix.Matrix::zeros(mu, mv)
    for i = 0; i < mu; i = i + 1 {
      for j = 0; j < mv; j = j + 1 {
        b_proj.unsafe_set(i, j, vec_dot(u_basis[i], av_list[j]))
      }
    }
    let svd_b = @linalg.svd(b_proj)
    let mut max_rel_res = 0.0
    let mut worst_r = 0
    let cur_s : Array[Double] = []
    let cur_u : Array[Array[Double]] = []
    let cur_v : Array[Array[Double]] = []
    let cur_res_v : Array[Array[Double]] = []
    for r = 0; r < k; r = r + 1 {
      let sr = svd_b.s[r]
      let ur = Array::make(m, 0.0)
      for i = 0; i < mu; i = i + 1 {
        let c = svd_b.u.unsafe_get(i, r)
        let ui = u_basis[i]
        for p = 0; p < m; p = p + 1 {
          ur.unsafe_set(p, ur.unsafe_get(p) + c * ui.unsafe_get(p))
        }
      }
      let vr = Array::make(n, 0.0)
      let avr = Array::make(m, 0.0)
      for j = 0; j < mv; j = j + 1 {
        let c = svd_b.vt.unsafe_get(r, j)
        let vj = v_basis[j]
        let avj = av_list[j]
        for p = 0; p < n; p = p + 1 {
          vr.unsafe_set(p, vr.unsafe_get(p) + c * vj.unsafe_get(p))
        }
        for p = 0; p < m; p = p + 1 {
          avr.unsafe_set(p, avr.unsafe_get(p) + c * avj.unsafe_get(p))
        }
      }
      // Check both ||A v_r - s_r u_r|| and ||A^T u_r - s_r v_r|| (scale-invariant)
      let mut res_u_sq = 0.0
      for p = 0; p < m; p = p + 1 {
        let d = avr.unsafe_get(p) - sr * ur.unsafe_get(p)
        res_u_sq += d * d
      }
      let atur = at.mat_vec(ur)
      let mut res_v_sq = 0.0
      for p = 0; p < n; p = p + 1 {
        let d = atur.unsafe_get(p) - sr * vr.unsafe_get(p)
        atur.unsafe_set(p, d)
        res_v_sq += d * d
      }
      let denom = @cmp.maximum(sr, @cmp.maximum(1.0e-300, a_scale * 1.0e-14))
      let rel = (res_u_sq + res_v_sq).sqrt() / denom
      if rel > max_rel_res {
        max_rel_res = rel
        worst_r = r
      }
      cur_s.push(sr)
      cur_u.push(ur)
      cur_v.push(vr)
      cur_res_v.push(atur)
    }
    best_s = cur_s
    best_u = cur_u
    best_v = cur_v
    if max_rel_res <= tol || mu >= min_dim || a_scale == 0.0 {
      converged = true
      break
    }
    // Thick restart: keep top `keep` Ritz left/right singular vectors + worst unconverged residual
    let n_keep = @cmp.minimum(keep, @cmp.minimum(mu, mv) - 1)
    let next_u : Array[Array[Double]] = []
    let next_v : Array[Array[Double]] = []
    for r = 0; r < n_keep; r = r + 1 {
      let ur = Array::make(m, 0.0)
      for i = 0; i < mu; i = i + 1 {
        let c = svd_b.u.unsafe_get(i, r)
        let ui = u_basis[i]
        for p = 0; p < m; p = p + 1 {
          ur.unsafe_set(p, ur.unsafe_get(p) + c * ui.unsafe_get(p))
        }
      }
      orthogonalize_against(ur, next_u, next_u.length())
      let un = vec_norm(ur)
      if un > 1.0e-13 {
        for p = 0; p < m; p = p + 1 { ur[p] = ur[p] / un }
        next_u.push(ur)
      }
      let vr = Array::make(n, 0.0)
      for j = 0; j < mv; j = j + 1 {
        let c = svd_b.vt.unsafe_get(r, j)
        let vj = v_basis[j]
        for p = 0; p < n; p = p + 1 {
          vr.unsafe_set(p, vr.unsafe_get(p) + c * vj.unsafe_get(p))
        }
      }
      orthogonalize_against(vr, next_v, next_v.length())
      let vn = vec_norm(vr)
      if vn > 1.0e-13 {
        for p = 0; p < n; p = p + 1 { vr[p] = vr[p] / vn }
        next_v.push(vr)
      }
    }
    // Append residual direction A^T u_worst - s_worst v_worst to v_basis
    let res_dir = cur_res_v[worst_r]
    orthogonalize_against(res_dir, next_v, next_v.length())
    let rn = vec_norm(res_dir)
    if rn > 1.0e-13 {
      for p = 0; p < n; p = p + 1 { res_dir[p] = res_dir[p] / rn }
      next_v.push(res_dir)
    } else {
      let fresh_v = deterministic_unit_vec(n, restart * 31 + 17)
      orthogonalize_against(fresh_v, next_v, next_v.length())
      let fnrm = vec_norm(fresh_v)
      if fnrm > 1.0e-13 {
        for p = 0; p < n; p = p + 1 { fresh_v[p] = fresh_v[p] / fnrm }
        next_v.push(fresh_v)
      }
    }
    u_basis.clear()
    for v in next_u { u_basis.push(v) }
    v_basis.clear()
    for v in next_v { v_basis.push(v) }
  }

  let u_mat = @matrix.Matrix::zeros(m, k)
  let vt_mat = @matrix.Matrix::zeros(k, n)
  for r = 0; r < k; r = r + 1 {
    for i = 0; i < m; i = i + 1 {
      u_mat.unsafe_set(i, r, best_u[r][i])
    }
    for j = 0; j < n; j = j + 1 {
      vt_mat.unsafe_set(r, j, best_v[r][j])
    }
  }
  { u: u_mat, s: best_s, vt: vt_mat, n_iter, converged }
}
