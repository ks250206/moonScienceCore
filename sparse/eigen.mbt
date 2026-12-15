///|
/// Large-scale sparse eigenvalue and singular value solvers:
/// - `eigsh`: True Wu-Simon Thick-Restart Lanczos with arrowhead-tridiagonal projection,
///   flat `FixedArray` basis storage, double MGS reorthogonalization, and optional
///   shift-invert mode (`sigma?`) via `sparse_lu`.
/// - `svds`: True Baglama-Reichel Thick-Restart Golub-Kahan-Lanczos bidiagonalization (IRLBA)
///   maintaining the projected bidiagonal/arrowhead matrix directly from recurrence coefficients.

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
/// Deterministic pseudo-random unit vector written into `buf[off .. off + n]`.
fn fill_deterministic_unit_vec(
  buf : FixedArray[Double],
  off : Int,
  n : Int,
  seed : Int,
) -> Unit {
  let mut state = (seed.to_uint64() * 0x9E3779B97F4A7C15UL) ^ 0xBF58476D1CE4E5B9UL
  if state == 0UL {
    state = 0x9E3779B97F4A7C15UL
  }
  let mut sq = 0.0
  for i = 0; i < n; i = i + 1 {
    state = state ^ (state >> 12)
    state = state ^ (state << 25)
    state = state ^ (state >> 27)
    let x = ((state * 0x2545F4914F6CDD1DUL) >> 11).to_double() *
      (1.0 / 9007199254740992.0) - 0.5
    buf.unsafe_set(off + i, x)
    sq += x * x
  }
  let nrm = sq.sqrt()
  if nrm > 0.0 {
    let inv = 1.0 / nrm
    for i = 0; i < n; i = i + 1 {
      buf.unsafe_set(off + i, buf.unsafe_get(off + i) * inv)
    }
  } else if n > 0 {
    buf.unsafe_set(off, 1.0)
  }
}

///|
/// Double Modified Gram-Schmidt orthogonalization of `w[0..n]` against flat basis
/// columns `basis[j*n .. (j+1)*n]` for `j = 0 .. count - 1`.
fn orthogonalize_flat(
  w : FixedArray[Double],
  basis : FixedArray[Double],
  count : Int,
  n : Int,
) -> Unit {
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for j = 0; j < count; j = j + 1 {
      let off = j * n
      let h = dot_slice(w, basis, off, n)
      if h != 0.0 {
        for i = 0; i < n; i = i + 1 {
          w.unsafe_set(i, w.unsafe_get(i) - h * basis.unsafe_get(off + i))
        }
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
      for i = 0; i < m; i = i + 1 {
        for j = i + 1; j < m; j = j + 1 {
          if vals.unsafe_get(idx.unsafe_get(j)) > vals.unsafe_get(idx.unsafe_get(i)) {
            let t = idx.unsafe_get(i)
            idx.unsafe_set(i, idx.unsafe_get(j))
            idx.unsafe_set(j, t)
          }
        }
      }
    LargestMagnitude =>
      for i = 0; i < m; i = i + 1 {
        for j = i + 1; j < m; j = j + 1 {
          if vals.unsafe_get(idx.unsafe_get(j)).abs() >
            vals.unsafe_get(idx.unsafe_get(i)).abs() {
            let t = idx.unsafe_get(i)
            idx.unsafe_set(i, idx.unsafe_get(j))
            idx.unsafe_set(j, t)
          }
        }
      }
    SmallestMagnitude =>
      for i = 0; i < m; i = i + 1 {
        for j = i + 1; j < m; j = j + 1 {
          if vals.unsafe_get(idx.unsafe_get(j)).abs() <
            vals.unsafe_get(idx.unsafe_get(i)).abs() {
            let t = idx.unsafe_get(i)
            idx.unsafe_set(i, idx.unsafe_get(j))
            idx.unsafe_set(j, t)
          }
        }
      }
  }
  let lim = @cmp.minimum(k, m)
  let out = Array::make(lim, 0)
  for i = 0; i < lim; i = i + 1 {
    out.unsafe_set(i, idx.unsafe_get(i))
  }
  out
}

///|
/// Builds `A - sigma * I` as a `CsrMatrix` in a single O(n + nnz) sorted-row merge pass
/// (zero COO intermediate, zero sorting).
fn csr_shift_identity(a : CsrMatrix, sigma : Double) -> CsrMatrix {
  let n = a.rows
  let indptr = Array::make(n + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  let a_ptr = a.indptr
  let a_idx = a.indices
  let a_val = a.values
  for i = 0; i < n; i = i + 1 {
    let mut p = a_ptr.unsafe_get(i)
    let end = a_ptr.unsafe_get(i + 1)
    while p < end && a_idx.unsafe_get(p) < i {
      indices.push(a_idx.unsafe_get(p))
      values.push(a_val.unsafe_get(p))
      p += 1
    }
    if p < end && a_idx.unsafe_get(p) == i {
      let v = a_val.unsafe_get(p) - sigma
      if v != 0.0 {
        indices.push(i)
        values.push(v)
      }
      p += 1
    } else if sigma != 0.0 {
      indices.push(i)
      values.push(-sigma)
    }
    while p < end {
      indices.push(a_idx.unsafe_get(p))
      values.push(a_val.unsafe_get(p))
      p += 1
    }
    indptr.unsafe_set(i + 1, indices.length())
  }
  { rows: n, cols: n, indptr, indices, values }
}

///|
/// Computes `k` extreme or interior eigenvalues and eigenvectors of a real symmetric sparse matrix `A`.
/// - When `sigma` is `None`, runs Wu-Simon Thick-Restart Lanczos directly on `A` selecting by `which`,
///   and returns eigenvalues sorted in ascending algebraic order.
/// - When `sigma` is `Some(s)`, factorizes `A - s * I` once via `sparse_lu` and runs shift-invert
///   Thick-Restart Lanczos on `(A - s * I)^-1` (`LargestMagnitude`), refines eigenvalues via
///   Rayleigh quotients `v^T A v`, verifies `||A v - lambda v||`, and returns eigenvalues sorted
///   by `|lambda - s|` ascending.
/// Columns of `vectors` (`n x k`) are orthonormal.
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
            let vi = eig.eigenvalues[idx[i]]
            let vj = eig.eigenvalues[idx[j]]
            let di = (vi - s).abs()
            let dj = (vj - s).abs()
            if dj < di || (dj == di && vj < vi) {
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
      None => {
        let out = select_eigh_indices(eig.eigenvalues, k, which)
        for i = 0; i < k; i = i + 1 {
          for j = i + 1; j < k; j = j + 1 {
            if eig.eigenvalues[out[j]] < eig.eigenvalues[out[i]] {
              let t = out[i]
              out[i] = out[j]
              out[j] = t
            }
          }
        }
        out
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

  let (lu_opt, eff_which, is_shift_invert) : (SparseLuFactor?, EigenWhich, Bool) = match sigma {
    Some(s) => {
      let shifted = csr_shift_identity(a, s)
      let lu = sparse_lu(shifted)
      (Some(lu), EigenWhich::LargestMagnitude, true)
    }
    None => (None, which, false)
  }

  let m_sub = match ncv {
    Some(v) => @cmp.minimum(n, @cmp.maximum(k + 4, v))
    None => @cmp.minimum(n, @cmp.maximum(2 * k + 10, 24))
  }
  let keep = @cmp.minimum(m_sub - 2, @cmp.maximum(k + 2, k))

  // Flat contiguous basis storage: q_buf[j*n .. (j+1)*n] for j = 0..m_sub
  let q_buf = FixedArray::make((m_sub + 1) * n, 0.0)
  let q_tmp = FixedArray::make(keep * n, 0.0)
  let c_rot = FixedArray::make(keep * m_sub, 0.0)
  let w = FixedArray::make(n, 0.0)
  let lu_work = FixedArray::make(n, 0.0)
  let h_mat = @matrix.Matrix::zeros(m_sub, m_sub)

  let apply_op_into = fn(src : FixedArray[Double], src_off : Int, dst : FixedArray[Double]) -> Unit {
    match lu_opt {
      Some(lu) => sparse_lu_solve_into(lu, src, src_off, lu_work, dst)
      None => csr_mat_vec_slice_into(a, src, src_off, dst)
    }
  }

  fill_deterministic_unit_vec(q_buf, 0, n, 1)
  let mut p_start = 0
  let mut converged = false
  let mut n_iter = 0
  let mut op_scale = 0.0
  let best_vals = Array::make(k, 0.0)
  let best_vecs = FixedArray::make(k * n, 0.0)

  for restart = 0; restart < max_iter; restart = restart + 1 {
    n_iter = restart + 1
    let mut seed_counter = restart * 17 + 3
    let mut m_act = m_sub
    let mut beta_last = 0.0
    // Expand Thick-Restart Lanczos from column p_start up to m_sub - 1
    for j = p_start; j < m_sub; j = j + 1 {
      apply_op_into(q_buf, j * n, w)
      let w_in = norm2_fixed(w, n)
      if w_in > op_scale {
        op_scale = w_in
      }
      let alpha_j = dot_slice(w, q_buf, j * n, n)
      h_mat.unsafe_set(j, j, alpha_j)
      orthogonalize_flat(w, q_buf, j + 1, n)
      let beta_j = norm2_fixed(w, n)
      if j + 1 < m_sub {
        if beta_j <= 1.0e-13 * @cmp.maximum(1.0e-300, w_in) {
          h_mat.unsafe_set(j, j + 1, 0.0)
          h_mat.unsafe_set(j + 1, j, 0.0)
          // Inject fresh orthogonal vector for invariant subspace continuation
          let mut injected = false
          for _try = 0; _try < 4; _try = _try + 1 {
            fill_deterministic_unit_vec(w, 0, n, seed_counter)
            seed_counter += 1
            orthogonalize_flat(w, q_buf, j + 1, n)
            let fnrm = norm2_fixed(w, n)
            if fnrm > 1.0e-12 {
              let inv_f = 1.0 / fnrm
              let dst_off = (j + 1) * n
              for i = 0; i < n; i = i + 1 {
                q_buf.unsafe_set(dst_off + i, w.unsafe_get(i) * inv_f)
              }
              injected = true
              break
            }
          }
          if !injected {
            m_act = j + 1
            beta_last = 0.0
            break
          }
        } else {
          h_mat.unsafe_set(j, j + 1, beta_j)
          h_mat.unsafe_set(j + 1, j, beta_j)
          let inv_b = 1.0 / beta_j
          let dst_off = (j + 1) * n
          for i = 0; i < n; i = i + 1 {
            q_buf.unsafe_set(dst_off + i, w.unsafe_get(i) * inv_b)
          }
        }
      } else {
        if beta_j > 1.0e-13 * @cmp.maximum(1.0e-300, w_in) {
          beta_last = beta_j
          let inv_b = 1.0 / beta_j
          let dst_off = m_sub * n
          for i = 0; i < n; i = i + 1 {
            q_buf.unsafe_set(dst_off + i, w.unsafe_get(i) * inv_b)
          }
        } else {
          beta_last = 0.0
        }
      }
    }
    // Eigendecompose small projected symmetric matrix H[0..m_act, 0..m_act]
    let h_solve = if m_act == m_sub {
      h_mat
    } else {
      let hs = @matrix.Matrix::zeros(m_act, m_act)
      for i = 0; i < m_act; i = i + 1 {
        for j = 0; j < m_act; j = j + 1 {
          hs.unsafe_set(i, j, h_mat.unsafe_get(i, j))
        }
      }
      hs
    }
    let eig = @linalg.eigh(h_solve)
    let chosen = select_eigh_indices(eig.eigenvalues, k, eff_which)
    // Exact scale-invariant Lanczos residual norm: ||Op*y_c - theta_c*y_c|| = beta_last * |S[m_act-1, c]|
    let mut max_rel_res = 0.0
    for idx_pos = 0; idx_pos < k; idx_pos = idx_pos + 1 {
      let c = chosen.unsafe_get(idx_pos)
      let mu = eig.eigenvalues.unsafe_get(c)
      let res_norm = beta_last * eig.eigenvectors.unsafe_get(m_act - 1, c).abs()
      let denom = @cmp.maximum(mu.abs(), @cmp.maximum(1.0e-300, op_scale * 1.0e-14))
      let rel = res_norm / denom
      if rel > max_rel_res {
        max_rel_res = rel
      }
    }
    let forced_done = m_act >= n || op_scale == 0.0 || restart + 1 >= max_iter
    let op_converged = max_rel_res <= tol
    if op_converged || forced_done {
      // Reconstruct the k Ritz vectors via fast GEMM
      for idx_pos = 0; idx_pos < k; idx_pos = idx_pos + 1 {
        let c = chosen.unsafe_get(idx_pos)
        best_vals.unsafe_set(idx_pos, eig.eigenvalues.unsafe_get(c))
        let row_off = idx_pos * m_act
        for j = 0; j < m_act; j = j + 1 {
          c_rot.unsafe_set(row_off + j, eig.eigenvectors.unsafe_get(j, c))
        }
      }
      @matrix.dgemm_raw(k, n, m_act, 1.0, c_rot, q_buf, 0.0, best_vecs)
      if is_shift_invert && max_rel_res > 1.0e-14 {
        // Verify true residual ||A*v - lambda*v|| <= tol * max(1, |lambda|) on A
        let mut a_ok = true
        for j = 0; j < k; j = j + 1 {
          let off = j * n
          let mut vn_sq = 0.0
          for i = 0; i < n; i = i + 1 {
            let vi = best_vecs.unsafe_get(off + i)
            vn_sq += vi * vi
          }
          let vn = vn_sq.sqrt()
          if vn > 0.0 {
            let inv_vn = 1.0 / vn
            for i = 0; i < n; i = i + 1 {
              best_vecs.unsafe_set(off + i, best_vecs.unsafe_get(off + i) * inv_vn)
            }
          }
          csr_mat_vec_slice_into(a, best_vecs, off, w)
          let rq = dot_slice(w, best_vecs, off, n)
          let mut r_sq = 0.0
          for i = 0; i < n; i = i + 1 {
            let di = w.unsafe_get(i) - rq * best_vecs.unsafe_get(off + i)
            r_sq += di * di
          }
          let res_a = r_sq.sqrt()
          if res_a > tol * @cmp.maximum(1.0, rq.abs()) {
            a_ok = false
            break
          }
        }
        if a_ok {
          converged = true
          break
        }
        if forced_done {
          if m_act >= n || op_scale == 0.0 {
            converged = true
          }
          break
        }
      } else {
        if op_converged || m_act >= n || op_scale == 0.0 {
          converged = true
        }
        break
      }
    }
    // Wu-Simon Thick Restart: rotate top `p_keep` Ritz vectors into q_buf[0..p_keep-1] via GEMM,
    // place normalized residual vector at q_buf[p_keep], and set arrowhead H_new directly!
    let p_keep = @cmp.minimum(keep, m_act - 1)
    let keep_idx = select_eigh_indices(eig.eigenvalues, p_keep, eff_which)
    for r = 0; r < p_keep; r = r + 1 {
      let c = keep_idx.unsafe_get(r)
      let row_off = r * m_act
      for j = 0; j < m_act; j = j + 1 {
        c_rot.unsafe_set(row_off + j, eig.eigenvectors.unsafe_get(j, c))
      }
    }
    @matrix.dgemm_raw(p_keep, n, m_act, 1.0, c_rot, q_buf, 0.0, q_tmp)
    // Copy rotated Ritz vectors back into q_buf[0..p_keep-1]
    let copy_len = p_keep * n
    for i = 0; i < copy_len; i = i + 1 {
      q_buf.unsafe_set(i, q_tmp.unsafe_get(i))
    }
    // Place residual vector q_{m_sub} into slot p_keep (or inject fresh orthogonal vector if beta_last == 0)
    let p_off = p_keep * n
    if beta_last > 0.0 {
      let res_off = m_sub * n
      for i = 0; i < n; i = i + 1 {
        w.unsafe_set(i, q_buf.unsafe_get(res_off + i))
      }
      orthogonalize_flat(w, q_buf, p_keep, n)
      let wn = norm2_fixed(w, n)
      if wn > 1.0e-13 {
        let inv_w = 1.0 / wn
        for i = 0; i < n; i = i + 1 {
          q_buf.unsafe_set(p_off + i, w.unsafe_get(i) * inv_w)
        }
      } else {
        beta_last = 0.0
      }
    }
    if beta_last == 0.0 {
      fill_deterministic_unit_vec(w, 0, n, restart * 29 + 99)
      orthogonalize_flat(w, q_buf, p_keep, n)
      let wn = norm2_fixed(w, n)
      if wn > 1.0e-13 {
        let inv_w = 1.0 / wn
        for i = 0; i < n; i = i + 1 {
          q_buf.unsafe_set(p_off + i, w.unsafe_get(i) * inv_w)
        }
      }
    }
    // Reset H to exact arrowhead matrix on [0..p_keep]
    for i = 0; i < m_sub; i = i + 1 {
      for j = 0; j < m_sub; j = j + 1 {
        h_mat.unsafe_set(i, j, 0.0)
      }
    }
    for r = 0; r < p_keep; r = r + 1 {
      let c = keep_idx.unsafe_get(r)
      h_mat.unsafe_set(r, r, eig.eigenvalues.unsafe_get(c))
      let coup = beta_last * eig.eigenvectors.unsafe_get(m_act - 1, c)
      h_mat.unsafe_set(r, p_keep, coup)
      h_mat.unsafe_set(p_keep, r, coup)
    }
    p_start = p_keep
  }

  // Convert shift-invert eigenvalues back via Rayleigh quotient v^T A v (handling small mu safely)
  let final_vals = Array::make(k, 0.0)
  for j = 0; j < k; j = j + 1 {
    if is_shift_invert {
      let off = j * n
      let mut vn_sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let vi = best_vecs.unsafe_get(off + i)
        vn_sq += vi * vi
      }
      let vn = vn_sq.sqrt()
      if vn > 0.0 {
        let inv_vn = 1.0 / vn
        for i = 0; i < n; i = i + 1 {
          best_vecs.unsafe_set(off + i, best_vecs.unsafe_get(off + i) * inv_vn)
        }
        csr_mat_vec_slice_into(a, best_vecs, off, w)
        final_vals.unsafe_set(j, dot_slice(w, best_vecs, off, n))
      } else {
        let mu = best_vals.unsafe_get(j)
        let s = match sigma {
          Some(sv) => sv
          None => 0.0
        }
        final_vals.unsafe_set(j, if mu.abs() > 1.0e-300 { s + 1.0 / mu } else { s })
      }
    } else {
      final_vals.unsafe_set(j, best_vals.unsafe_get(j))
    }
  }
  // Sort output: by |lambda - sigma| ascending in shift-invert mode, else ascending algebraic
  let order = Array::makei(k, fn(i) { i })
  match sigma {
    Some(s) =>
      for i = 0; i < k; i = i + 1 {
        for j = i + 1; j < k; j = j + 1 {
          let vi = final_vals.unsafe_get(order.unsafe_get(i))
          let vj = final_vals.unsafe_get(order.unsafe_get(j))
          let di = (vi - s).abs()
          let dj = (vj - s).abs()
          if dj < di || (dj == di && vj < vi) {
            let t = order.unsafe_get(i)
            order.unsafe_set(i, order.unsafe_get(j))
            order.unsafe_set(j, t)
          }
        }
      }
    None =>
      for i = 0; i < k; i = i + 1 {
        for j = i + 1; j < k; j = j + 1 {
          if final_vals.unsafe_get(order.unsafe_get(j)) <
            final_vals.unsafe_get(order.unsafe_get(i)) {
            let t = order.unsafe_get(i)
            order.unsafe_set(i, order.unsafe_get(j))
            order.unsafe_set(j, t)
          }
        }
      }
  }
  let sorted_vals = Array::makei(k, fn(j) { final_vals.unsafe_get(order.unsafe_get(j)) })
  let vecs_mat = @matrix.Matrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let off = order.unsafe_get(j) * n
    for i = 0; i < n; i = i + 1 {
      vecs_mat.unsafe_set(i, j, best_vecs.unsafe_get(off + i))
    }
  }
  { values: sorted_vals, vectors: vecs_mat, n_iter, converged }
}

///|
/// Computes the `k` largest singular values and singular vectors (`A ≈ U * diag(s) * V^T`)
/// of a sparse `m x n` matrix via Baglama-Reichel Thick-Restart Golub-Kahan-Lanczos
/// bidiagonalization (IRLBA) with flat `FixedArray` basis storage and full two-sided reorthogonalization.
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

  // Flat contiguous basis storage: u_buf[j*m..], v_buf[j*n..] (slot m_sub in v_buf stores v_res)
  let u_buf = FixedArray::make(m_sub * m, 0.0)
  let v_buf = FixedArray::make((m_sub + 1) * n, 0.0)
  let u_tmp = FixedArray::make(keep * m, 0.0)
  let v_tmp = FixedArray::make(keep * n, 0.0)
  let c_u = FixedArray::make(keep * m_sub, 0.0)
  let c_v = FixedArray::make(keep * m_sub, 0.0)
  let w_u = FixedArray::make(m, 0.0)
  let w_v = FixedArray::make(n, 0.0)
  let b_proj = @matrix.Matrix::zeros(m_sub, m_sub)

  fill_deterministic_unit_vec(v_buf, 0, n, 7)
  let mut p_start = 0
  let mut converged = false
  let mut n_iter = 0
  let mut a_scale = 0.0
  let best_s = Array::make(k, 0.0)
  let u_mat = @matrix.Matrix::zeros(m, k)
  let vt_mat = @matrix.Matrix::zeros(k, n)

  for restart = 0; restart < max_iter; restart = restart + 1 {
    n_iter = restart + 1
    let mut seed_c = restart * 23 + 11
    let mut m_act = m_sub
    let mut f_norm = 0.0
    // Expand Golub-Kahan bidiagonalization from p_start up to m_sub - 1:
    // Maintains exact identities: A * V = U * B,  A^T * U = V * B^T + f * e_m^T
    for j = p_start; j < m_sub; j = j + 1 {
      csr_mat_vec_slice_into(a, v_buf, j * n, w_u)
      let wn = norm2_fixed(w_u, m)
      if wn > a_scale {
        a_scale = wn
      }
      orthogonalize_flat(w_u, u_buf, j, m)
      let alpha_j = norm2_fixed(w_u, m)
      if alpha_j <= 1.0e-13 * @cmp.maximum(1.0e-300, wn) {
        b_proj.unsafe_set(j, j, 0.0)
        let mut injected = false
        for _try = 0; _try < 4; _try = _try + 1 {
          fill_deterministic_unit_vec(w_u, 0, m, seed_c)
          seed_c += 1
          orthogonalize_flat(w_u, u_buf, j, m)
          let fnrm = norm2_fixed(w_u, m)
          if fnrm > 1.0e-12 {
            let inv_f = 1.0 / fnrm
            let u_off = j * m
            for i = 0; i < m; i = i + 1 {
              u_buf.unsafe_set(u_off + i, w_u.unsafe_get(i) * inv_f)
            }
            injected = true
            break
          }
        }
        if !injected {
          m_act = j
          f_norm = 0.0
          break
        }
      } else {
        b_proj.unsafe_set(j, j, alpha_j)
        let inv_a = 1.0 / alpha_j
        let u_off = j * m
        for i = 0; i < m; i = i + 1 {
          u_buf.unsafe_set(u_off + i, w_u.unsafe_get(i) * inv_a)
        }
      }
      // Right step: r = A^T * u_j - alpha_j * v_j (orthogonalized against v_0..v_j)
      csr_mat_vec_slice_into(at, u_buf, j * m, w_v)
      let vn_in = norm2_fixed(w_v, n)
      orthogonalize_flat(w_v, v_buf, j + 1, n)
      let beta_j = norm2_fixed(w_v, n)
      if j + 1 < m_sub {
        if beta_j <= 1.0e-13 * @cmp.maximum(1.0e-300, vn_in) {
          b_proj.unsafe_set(j, j + 1, 0.0)
          let mut injected = false
          for _try = 0; _try < 4; _try = _try + 1 {
            fill_deterministic_unit_vec(w_v, 0, n, seed_c)
            seed_c += 1
            orthogonalize_flat(w_v, v_buf, j + 1, n)
            let fnrm = norm2_fixed(w_v, n)
            if fnrm > 1.0e-12 {
              let inv_f = 1.0 / fnrm
              let v_off = (j + 1) * n
              for i = 0; i < n; i = i + 1 {
                v_buf.unsafe_set(v_off + i, w_v.unsafe_get(i) * inv_f)
              }
              injected = true
              break
            }
          }
          if !injected {
            m_act = j + 1
            f_norm = 0.0
            break
          }
        } else {
          b_proj.unsafe_set(j, j + 1, beta_j)
          let inv_b = 1.0 / beta_j
          let v_off = (j + 1) * n
          for i = 0; i < n; i = i + 1 {
            v_buf.unsafe_set(v_off + i, w_v.unsafe_get(i) * inv_b)
          }
        }
      } else {
        if beta_j > 1.0e-13 * @cmp.maximum(1.0e-300, vn_in) {
          f_norm = beta_j
          let inv_b = 1.0 / beta_j
          let v_off = m_sub * n
          for i = 0; i < n; i = i + 1 {
            v_buf.unsafe_set(v_off + i, w_v.unsafe_get(i) * inv_b)
          }
        } else {
          f_norm = 0.0
        }
      }
    }
    let b_solve = if m_act == m_sub {
      b_proj
    } else {
      let bs = @matrix.Matrix::zeros(m_act, m_act)
      for i = 0; i < m_act; i = i + 1 {
        for j = 0; j < m_act; j = j + 1 {
          bs.unsafe_set(i, j, b_proj.unsafe_get(i, j))
        }
      }
      bs
    }
    let svd_b = @linalg.svd(b_solve)
    // Exact IRLBA residual: ||A*v_r - s_r*u_r|| = 0, ||A^T*u_r - s_r*v_r|| = f_norm * |P[m_act-1, r]|
    let mut max_rel_res = 0.0
    for r = 0; r < k; r = r + 1 {
      let sr = svd_b.s.unsafe_get(r)
      let res_r = f_norm * svd_b.u.unsafe_get(m_act - 1, r).abs()
      let denom = @cmp.maximum(sr, @cmp.maximum(1.0e-300, a_scale * 1.0e-14))
      let rel = res_r / denom
      if rel > max_rel_res {
        max_rel_res = rel
      }
    }
    let done = max_rel_res <= tol || m_act >= min_dim || a_scale == 0.0 || restart + 1 >= max_iter
    if done {
      for r = 0; r < k; r = r + 1 {
        best_s.unsafe_set(r, svd_b.s.unsafe_get(r))
        let row_off = r * m_act
        for i = 0; i < m_act; i = i + 1 {
          c_u.unsafe_set(row_off + i, svd_b.u.unsafe_get(i, r))
          c_v.unsafe_set(row_off + i, svd_b.vt.unsafe_get(r, i))
        }
      }
      @matrix.dgemm_raw(k, m, m_act, 1.0, c_u, u_buf, 0.0, u_tmp)
      @matrix.dgemm_raw(k, n, m_act, 1.0, c_v, v_buf, 0.0, vt_mat.raw_data())
      for r = 0; r < k; r = r + 1 {
        let u_off = r * m
        for p = 0; p < m; p = p + 1 {
          u_mat.unsafe_set(p, r, u_tmp.unsafe_get(u_off + p))
        }
      }
      if max_rel_res <= tol || m_act >= min_dim || a_scale == 0.0 {
        converged = true
      }
      break
    }
    // Baglama-Reichel Thick Restart: rotate top p_keep left/right singular vectors via GEMM
    // and augment B with exact residual couplings B[r, p_keep] = f_norm * P[m_act-1, r]
    let p_keep = @cmp.minimum(keep, m_act - 1)
    for r = 0; r < p_keep; r = r + 1 {
      let row_off = r * m_act
      for i = 0; i < m_act; i = i + 1 {
        c_u.unsafe_set(row_off + i, svd_b.u.unsafe_get(i, r))
        c_v.unsafe_set(row_off + i, svd_b.vt.unsafe_get(r, i))
      }
    }
    @matrix.dgemm_raw(p_keep, m, m_act, 1.0, c_u, u_buf, 0.0, u_tmp)
    @matrix.dgemm_raw(p_keep, n, m_act, 1.0, c_v, v_buf, 0.0, v_tmp)
    for i = 0; i < p_keep * m; i = i + 1 {
      u_buf.unsafe_set(i, u_tmp.unsafe_get(i))
    }
    for i = 0; i < p_keep * n; i = i + 1 {
      v_buf.unsafe_set(i, v_tmp.unsafe_get(i))
    }
    // Place normalized right residual v_res at slot p_keep
    let v_p_off = p_keep * n
    if f_norm > 0.0 {
      let res_off = m_sub * n
      for p = 0; p < n; p = p + 1 {
        w_v.unsafe_set(p, v_buf.unsafe_get(res_off + p))
      }
      orthogonalize_flat(w_v, v_buf, p_keep, n)
      let wn = norm2_fixed(w_v, n)
      if wn > 1.0e-13 {
        let inv_w = 1.0 / wn
        for p = 0; p < n; p = p + 1 {
          v_buf.unsafe_set(v_p_off + p, w_v.unsafe_get(p) * inv_w)
        }
      } else {
        f_norm = 0.0
      }
    }
    if f_norm == 0.0 {
      fill_deterministic_unit_vec(w_v, 0, n, restart * 31 + 17)
      orthogonalize_flat(w_v, v_buf, p_keep, n)
      let wn = norm2_fixed(w_v, n)
      if wn > 1.0e-13 {
        let inv_w = 1.0 / wn
        for p = 0; p < n; p = p + 1 {
          v_buf.unsafe_set(v_p_off + p, w_v.unsafe_get(p) * inv_w)
        }
      }
    }
    // Reset projected matrix B to diagonal + residual column p_keep
    for i = 0; i < m_sub; i = i + 1 {
      for j = 0; j < m_sub; j = j + 1 {
        b_proj.unsafe_set(i, j, 0.0)
      }
    }
    for r = 0; r < p_keep; r = r + 1 {
      b_proj.unsafe_set(r, r, svd_b.s.unsafe_get(r))
      b_proj.unsafe_set(r, p_keep, f_norm * svd_b.u.unsafe_get(m_act - 1, r))
    }
    p_start = p_keep
  }

  { u: u_mat, s: best_s, vt: vt_mat, n_iter, converged }
}
