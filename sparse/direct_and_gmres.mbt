///|
/// Sparse direct linear solvers (Gilbert-Peierls Sparse LU with partial pivoting & fill-reducing
/// ordering, up-looking CSparse Sparse Cholesky with Minimum-Degree/RCM ordering),
/// IC(0)-PCG, and ILU(0)-preconditioned GMRES.

///|
/// Convert a CSR matrix to CSC format in O(m + n + nnz) via direct 2-pass counting scatter
/// (auto-sorted, zero COO intermediate, zero sorting).
pub fn CsrMatrix::to_csc(self : CsrMatrix) -> CscMatrix raise @numeric.NumericError {
  if self.rows < 0 || self.cols < 0 {
    raise @numeric.InvalidDimension("CsrMatrix::to_csc: negative dimensions")
  }
  let (indptr, indices, values) = csr_transpose_raw(self)
  { rows: self.rows, cols: self.cols, indptr, indices, values }
}

///|
/// Right-preconditioned restarted `ILU(0)-GMRES(m)` for stiff non-symmetric sparse systems.
pub fn gmres_ilu(
  a : CsrMatrix,
  b : Array[Double],
  x0? : Array[Double],
  restart? : Int = 30,
  tol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n {
    raise @numeric.InvalidDimension("sparse::gmres_ilu: dimension mismatch")
  }
  let precond = ilu0(a)
  let m = @cmp.minimum(restart, n)
  let x = match x0 {
    Some(v) => to_fixed_double(v)
    None => FixedArray::make(n, 0.0)
  }
  let b_buf = to_fixed_double(b)
  let b_norm = @cmp.maximum(1.0e-30, norm2_fixed(b_buf, n))
  let tol_b = tol * b_norm
  // Reusable flat workspaces across all restarts (zero per-restart / per-iter allocations)
  let v_buf = FixedArray::make((m + 1) * n, 0.0)
  let z_buf = FixedArray::make(m * n, 0.0)
  let h_buf = FixedArray::make((m + 1) * m, 0.0)
  let cs = FixedArray::make(m, 0.0)
  let sn = FixedArray::make(m, 0.0)
  let g = FixedArray::make(m + 1, 0.0)
  let y_sol = FixedArray::make(m, 0.0)
  let w = FixedArray::make(n, 0.0)
  let work = FixedArray::make(n, 0.0)
  let mut total_iter = 0
  let mut r_norm = 0.0
  while total_iter < max_iter {
    a.mat_vec_into(x, w)
    let mut r_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let ri = b_buf.unsafe_get(i) - w.unsafe_get(i)
      w.unsafe_set(i, ri)
      r_sq += ri * ri
    }
    r_norm = r_sq.sqrt()
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
    let inv_r = 1.0 / r_norm
    for i = 0; i < n; i = i + 1 {
      v_buf.unsafe_set(i, w.unsafe_get(i) * inv_r)
    }
    g.unsafe_set(0, r_norm)
    for i = 1; i <= m; i = i + 1 {
      g.unsafe_set(i, 0.0)
    }
    let mut k_done = 0
    for j = 0; j < m; j = j + 1 {
      total_iter += 1
      let j_off = j * n
      ilu0_apply_slice_into(precond, v_buf, j_off, work, z_buf, j_off)
      csr_mat_vec_slice_into(a, z_buf, j_off, w)
      for i = 0; i <= j; i = i + 1 {
        let vi_off = i * n
        let hij = dot_slice(w, v_buf, vi_off, n)
        h_buf.unsafe_set(i * m + j, hij)
        for idx = 0; idx < n; idx = idx + 1 {
          w.unsafe_set(idx, w.unsafe_get(idx) - hij * v_buf.unsafe_get(vi_off + idx))
        }
      }
      let h_next = norm2_fixed(w, n)
      h_buf.unsafe_set((j + 1) * m + j, h_next)
      let v_next_off = (j + 1) * n
      if h_next > 1.0e-15 {
        let inv_h = 1.0 / h_next
        for idx = 0; idx < n; idx = idx + 1 {
          v_buf.unsafe_set(v_next_off + idx, w.unsafe_get(idx) * inv_h)
        }
      } else {
        for idx = 0; idx < n; idx = idx + 1 {
          v_buf.unsafe_set(v_next_off + idx, 0.0)
        }
      }
      for i = 0; i < j; i = i + 1 {
        let p0 = i * m + j
        let p1 = (i + 1) * m + j
        let hi0 = h_buf.unsafe_get(p0)
        let hi1 = h_buf.unsafe_get(p1)
        let csi = cs.unsafe_get(i)
        let sni = sn.unsafe_get(i)
        h_buf.unsafe_set(p0, csi * hi0 + sni * hi1)
        h_buf.unsafe_set(p1, -sni * hi0 + csi * hi1)
      }
      let pj0 = j * m + j
      let pj1 = (j + 1) * m + j
      let hjj = h_buf.unsafe_get(pj0)
      let hj1 = h_buf.unsafe_get(pj1)
      let denom = (hjj * hjj + hj1 * hj1).sqrt()
      let (csj, snj) = if denom > 1.0e-30 {
        (hjj / denom, hj1 / denom)
      } else {
        (1.0, 0.0)
      }
      cs.unsafe_set(j, csj)
      sn.unsafe_set(j, snj)
      h_buf.unsafe_set(pj0, csj * hjj + snj * hj1)
      h_buf.unsafe_set(pj1, 0.0)
      let gj = g.unsafe_get(j)
      g.unsafe_set(j, csj * gj)
      g.unsafe_set(j + 1, -snj * gj)
      k_done = j + 1
      r_norm = g.unsafe_get(j + 1).abs()
      if r_norm <= tol_b || total_iter >= max_iter {
        break
      }
    }
    for i = k_done - 1; i >= 0; i = i - 1 {
      let mut s = g.unsafe_get(i)
      let row_off = i * m
      for j = i + 1; j < k_done; j = j + 1 {
        s -= h_buf.unsafe_get(row_off + j) * y_sol.unsafe_get(j)
      }
      let hii = h_buf.unsafe_get(row_off + i)
      y_sol.unsafe_set(i, if hii.abs() > 1.0e-30 { s / hii } else { 0.0 })
    }
    for j = 0; j < k_done; j = j + 1 {
      let yj = y_sol.unsafe_get(j)
      let zj_off = j * n
      for idx = 0; idx < n; idx = idx + 1 {
        x.unsafe_set(idx, x.unsafe_get(idx) + yj * z_buf.unsafe_get(zj_off + idx))
      }
    }
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
  }
  { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: total_iter, converged: false }
}

///|
/// Builds deduplicated undirected adjacency CSR `(g_ptr, g_idx)` of `A + A^T` (no self-loops)
/// in O(n + nnz) using flat `FixedArray`s.
fn build_sym_graph(a : CsrMatrix) -> (FixedArray[Int], FixedArray[Int]) {
  let n = a.rows
  let indptr = a.indptr
  let indices = a.indices
  let raw_deg = FixedArray::make(n + 1, 0)
  for i = 0; i < n; i = i + 1 {
    let end = indptr.unsafe_get(i + 1)
    for k = indptr.unsafe_get(i); k < end; k = k + 1 {
      let j = indices.unsafe_get(k)
      if i != j {
        raw_deg.unsafe_set(i + 1, raw_deg.unsafe_get(i + 1) + 1)
        raw_deg.unsafe_set(j + 1, raw_deg.unsafe_get(j + 1) + 1)
      }
    }
  }
  for i = 0; i < n; i = i + 1 {
    raw_deg.unsafe_set(i + 1, raw_deg.unsafe_get(i + 1) + raw_deg.unsafe_get(i))
  }
  let total_raw = raw_deg.unsafe_get(n)
  let raw_idx = FixedArray::make(total_raw, 0)
  let cur = raw_deg.copy()
  for i = 0; i < n; i = i + 1 {
    let end = indptr.unsafe_get(i + 1)
    for k = indptr.unsafe_get(i); k < end; k = k + 1 {
      let j = indices.unsafe_get(k)
      if i != j {
        let pi = cur.unsafe_get(i)
        cur.unsafe_set(i, pi + 1)
        raw_idx.unsafe_set(pi, j)
        let pj = cur.unsafe_get(j)
        cur.unsafe_set(j, pj + 1)
        raw_idx.unsafe_set(pj, i)
      }
    }
  }
  // Deduplicate in-place into compact CSR
  let mark = FixedArray::make(n, -1)
  let g_ptr = FixedArray::make(n + 1, 0)
  let mut write_pos = 0
  for i = 0; i < n; i = i + 1 {
    let lo = raw_deg.unsafe_get(i)
    let hi = raw_deg.unsafe_get(i + 1)
    for p = lo; p < hi; p = p + 1 {
      let v = raw_idx.unsafe_get(p)
      if mark.unsafe_get(v) != i {
        mark.unsafe_set(v, i)
        raw_idx.unsafe_set(write_pos, v)
        write_pos += 1
      }
    }
    g_ptr.unsafe_set(i + 1, write_pos)
  }
  let g_idx = FixedArray::make(write_pos, 0)
  for p = 0; p < write_pos; p = p + 1 {
    g_idx.unsafe_set(p, raw_idx.unsafe_get(p))
  }
  (g_ptr, g_idx)
}

///|
/// Reverse Cuthill-McKee (RCM) symmetric fill-reducing ordering for a square CSR matrix.
/// Returns `perm` where the reordered matrix is `B[i, j] = A[perm[i], perm[j]]`.
pub fn rcm_ordering(a : CsrMatrix) -> Array[Int] {
  let n = a.rows
  if n == 0 {
    return []
  }
  let (g_ptr, g_idx) = build_sym_graph(a)
  let deg = FixedArray::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    deg.unsafe_set(i, g_ptr.unsafe_get(i + 1) - g_ptr.unsafe_get(i))
  }
  let visited = FixedArray::make(n, false)
  let order = FixedArray::make(n, 0)
  let queue = FixedArray::make(n, 0)
  let nbr_buf = FixedArray::make(n, 0)
  let mut ord_len = 0
  // George-Liu pseudo-peripheral helper scratch
  let dist = FixedArray::make(n, -1)
  let pp_q = FixedArray::make(n, 0)
  let mut pp_stamp = 0
  let pp_vis = FixedArray::make(n, 0)
  while ord_len < n {
    // Pick unvisited node with minimum degree
    let mut start = -1
    let mut best_deg = n + 1
    for i = 0; i < n; i = i + 1 {
      if !visited.unsafe_get(i) && deg.unsafe_get(i) < best_deg {
        best_deg = deg.unsafe_get(i)
        start = i
      }
    }
    if start < 0 {
      break
    }
    // 2 rounds of George-Liu pseudo-peripheral refinement for tighter bandwidth
    for _pp = 0; _pp < 2; _pp = _pp + 1 {
      pp_stamp += 1
      pp_vis.unsafe_set(start, pp_stamp)
      dist.unsafe_set(start, 0)
      pp_q.unsafe_set(0, start)
      let mut qh = 0
      let mut qt = 1
      let mut max_d = 0
      let mut far_node = start
      let mut far_deg = deg.unsafe_get(start)
      while qh < qt {
        let u = pp_q.unsafe_get(qh)
        qh += 1
        let du = dist.unsafe_get(u)
        if du > max_d || (du == max_d && deg.unsafe_get(u) < far_deg) {
          max_d = du
          far_node = u
          far_deg = deg.unsafe_get(u)
        }
        let end = g_ptr.unsafe_get(u + 1)
        for p = g_ptr.unsafe_get(u); p < end; p = p + 1 {
          let v = g_idx.unsafe_get(p)
          if pp_vis.unsafe_get(v) != pp_stamp {
            pp_vis.unsafe_set(v, pp_stamp)
            dist.unsafe_set(v, du + 1)
            pp_q.unsafe_set(qt, v)
            qt += 1
          }
        }
      }
      if far_node == start {
        break
      }
      start = far_node
    }
    visited.unsafe_set(start, true)
    queue.unsafe_set(0, start)
    let mut head = 0
    let mut tail = 1
    while head < tail {
      let u = queue.unsafe_get(head)
      head += 1
      order.unsafe_set(ord_len, u)
      ord_len += 1
      let mut nc = 0
      let end = g_ptr.unsafe_get(u + 1)
      for p = g_ptr.unsafe_get(u); p < end; p = p + 1 {
        let v = g_idx.unsafe_get(p)
        if !visited.unsafe_get(v) {
          visited.unsafe_set(v, true)
          nbr_buf.unsafe_set(nc, v)
          nc += 1
        }
      }
      // Insertion sort unvisited neighbors by ascending degree
      for i = 1; i < nc; i = i + 1 {
        let kv = nbr_buf.unsafe_get(i)
        let kd = deg.unsafe_get(kv)
        let mut j = i - 1
        while j >= 0 && deg.unsafe_get(nbr_buf.unsafe_get(j)) > kd {
          nbr_buf.unsafe_set(j + 1, nbr_buf.unsafe_get(j))
          j -= 1
        }
        nbr_buf.unsafe_set(j + 1, kv)
      }
      for i = 0; i < nc; i = i + 1 {
        queue.unsafe_set(tail, nbr_buf.unsafe_get(i))
        tail += 1
      }
    }
  }
  let rev = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    rev.unsafe_set(i, order.unsafe_get(n - 1 - i))
  }
  rev
}

///|
/// Exact Quotient-Graph Minimum Degree (MD) fill-reducing ordering on the symmetric pattern `A + A^T`.
/// Uses O(1) degree-bucket linked lists and clique element absorption; falls back to fast RCM
/// for very large or dense graphs.
fn min_degree_ordering(a : CsrMatrix) -> Array[Int] {
  let n = a.rows
  if n == 0 {
    return []
  }
  if n > 3000 || a.values.length() > n * 50 {
    return rcm_ordering(a)
  }
  let (g_ptr, g_idx) = build_sym_graph(a)
  // Per-node active variable neighbors and adjacent eliminated elements
  let var_adj : Array[Array[Int]] = Array::makei(n, fn(i) {
    let lo = g_ptr.unsafe_get(i)
    let hi = g_ptr.unsafe_get(i + 1)
    let len = hi - lo
    let arr = Array::make(len, 0)
    for k = 0; k < len; k = k + 1 {
      arr.unsafe_set(k, g_idx.unsafe_get(lo + k))
    }
    arr
  })
  let el_adj : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let elem_vars : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let elim = FixedArray::make(n, false)
  let absorbed = FixedArray::make(n, false)
  // Degree bucket doubly-linked lists
  let head = FixedArray::make(n, -1)
  let next_b = FixedArray::make(n, -1)
  let prev_b = FixedArray::make(n, -1)
  let deg = FixedArray::make(n, 0)
  let mut min_deg = n
  for i = n - 1; i >= 0; i = i - 1 {
    let d = var_adj.unsafe_get(i).length()
    let dc = if d >= n { n - 1 } else { d }
    deg.unsafe_set(i, dc)
    let h = head.unsafe_get(dc)
    next_b.unsafe_set(i, h)
    prev_b.unsafe_set(i, -1)
    if h >= 0 {
      prev_b.unsafe_set(h, i)
    }
    head.unsafe_set(dc, i)
    if dc < min_deg {
      min_deg = dc
    }
  }
  let remove_node = fn(u : Int) -> Unit {
    let d = deg.unsafe_get(u)
    let pv = prev_b.unsafe_get(u)
    let nx = next_b.unsafe_get(u)
    if pv >= 0 {
      next_b.unsafe_set(pv, nx)
    } else {
      head.unsafe_set(d, nx)
    }
    if nx >= 0 {
      prev_b.unsafe_set(nx, pv)
    }
    prev_b.unsafe_set(u, -1)
    next_b.unsafe_set(u, -1)
  }
  let insert_node = fn(u : Int, d_in : Int) -> Unit {
    let d = if d_in >= n { n - 1 } else { d_in }
    deg.unsafe_set(u, d)
    let h = head.unsafe_get(d)
    next_b.unsafe_set(u, h)
    prev_b.unsafe_set(u, -1)
    if h >= 0 {
      prev_b.unsafe_set(h, u)
    }
    head.unsafe_set(d, u)
    if d < min_deg {
      min_deg = d
    }
  }
  let perm = Array::make(n, 0)
  let in_reach = FixedArray::make(n, -1)
  let mark = FixedArray::make(n, 0)
  let mut mark_tag = 0
  for step = 0; step < n; step = step + 1 {
    while min_deg < n && head.unsafe_get(min_deg) < 0 {
      min_deg += 1
    }
    let p = head.unsafe_get(min_deg)
    remove_node(p)
    elim.unsafe_set(p, true)
    perm.unsafe_set(step, p)
    // Collect active reachable clique `reach` around pivot p
    let reach : Array[Int] = []
    let vp = var_adj.unsafe_get(p)
    for k = 0; k < vp.length(); k = k + 1 {
      let v = vp.unsafe_get(k)
      if !elim.unsafe_get(v) && in_reach.unsafe_get(v) != step {
        in_reach.unsafe_set(v, step)
        reach.push(v)
      }
    }
    let ep = el_adj.unsafe_get(p)
    for k = 0; k < ep.length(); k = k + 1 {
      let e = ep.unsafe_get(k)
      if absorbed.unsafe_get(e) {
        continue
      }
      absorbed.unsafe_set(e, true)
      let ev = elem_vars.unsafe_get(e)
      for q = 0; q < ev.length(); q = q + 1 {
        let v = ev.unsafe_get(q)
        if !elim.unsafe_get(v) && in_reach.unsafe_get(v) != step {
          in_reach.unsafe_set(v, step)
          reach.push(v)
        }
      }
    }
    elem_vars.unsafe_set(p, reach)
    let r_len = reach.length()
    // Update each neighbor u in reach: prune absorbed elements & reach-covered edges, update degree
    for ri = 0; ri < r_len; ri = ri + 1 {
      let u = reach.unsafe_get(ri)
      remove_node(u)
      mark_tag += 1
      mark.unsafe_set(u, mark_tag)
      // Filter var_adj[u] in-place
      let vu = var_adj.unsafe_get(u)
      let mut vw = 0
      let mut new_deg = r_len - 1
      for k = 0; k < vu.length(); k = k + 1 {
        let v = vu.unsafe_get(k)
        if !elim.unsafe_get(v) && in_reach.unsafe_get(v) != step {
          if mark.unsafe_get(v) != mark_tag {
            mark.unsafe_set(v, mark_tag)
            vu.unsafe_set(vw, v)
            vw += 1
            new_deg += 1
          }
        }
      }
      vu.truncate(vw)
      // Mark all vertices in reach so element scans don't double-count reach
      for rj = 0; rj < r_len; rj = rj + 1 {
        mark.unsafe_set(reach.unsafe_get(rj), mark_tag)
      }
      // Filter el_adj[u] in-place & count external element neighbors
      let eu = el_adj.unsafe_get(u)
      let mut ew = 0
      for k = 0; k < eu.length(); k = k + 1 {
        let e = eu.unsafe_get(k)
        if !absorbed.unsafe_get(e) {
          eu.unsafe_set(ew, e)
          ew += 1
          let ev = elem_vars.unsafe_get(e)
          for q = 0; q < ev.length(); q = q + 1 {
            let v = ev.unsafe_get(q)
            if !elim.unsafe_get(v) && mark.unsafe_get(v) != mark_tag {
              mark.unsafe_set(v, mark_tag)
              new_deg += 1
            }
          }
        }
      }
      eu.truncate(ew)
      eu.push(p)
      insert_node(u, new_deg)
    }
  }
  perm
}

///|
/// Sparse Cholesky factorization `P * A * P^T = L * L^T` for symmetric positive definite CSR matrices.
#derive(Debug)
pub struct SparseCholeskyFactor {
  n : Int
  perm : Array[Int]
  l : CscMatrix
}

///|
/// Compute exact sparse Cholesky factorization `P * A * P^T = L * L^T`
/// using Davis's up-looking CSparse Cholesky (`etree` + exact symbolic column counts +
/// flat CSC numerical factorization, zero rescanning, zero per-column allocations)
/// with optional Minimum-Degree fill-reducing ordering.
pub fn sparse_cholesky(
  a : CsrMatrix,
  reorder? : Bool = true,
) -> SparseCholeskyFactor raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse_cholesky: matrix must be square")
  }
  let perm = if reorder && n > 8 {
    min_degree_ordering(a)
  } else {
    Array::makei(n, fn(i) { i })
  }
  let inv_perm = FixedArray::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    inv_perm.unsafe_set(perm.unsafe_get(i), i)
  }
  // 1. Build lower-triangle CSR of B = P * A * P^T (entries nr >= nc) via 2-pass counting scatter
  let b_ptr = FixedArray::make(n + 1, 0)
  let a_ptr = a.indptr
  let a_idx = a.indices
  let a_val = a.values
  for orig_r = 0; orig_r < n; orig_r = orig_r + 1 {
    let nr = inv_perm.unsafe_get(orig_r)
    let end = a_ptr.unsafe_get(orig_r + 1)
    for k = a_ptr.unsafe_get(orig_r); k < end; k = k + 1 {
      let nc = inv_perm.unsafe_get(a_idx.unsafe_get(k))
      if nr >= nc {
        b_ptr.unsafe_set(nr + 1, b_ptr.unsafe_get(nr + 1) + 1)
      }
    }
  }
  for r = 0; r < n; r = r + 1 {
    b_ptr.unsafe_set(r + 1, b_ptr.unsafe_get(r + 1) + b_ptr.unsafe_get(r))
  }
  let b_nnz = b_ptr.unsafe_get(n)
  let b_col = FixedArray::make(b_nnz, 0)
  let b_val = FixedArray::make(b_nnz, 0.0)
  let b_cur = b_ptr.copy()
  for orig_r = 0; orig_r < n; orig_r = orig_r + 1 {
    let nr = inv_perm.unsafe_get(orig_r)
    let end = a_ptr.unsafe_get(orig_r + 1)
    for k = a_ptr.unsafe_get(orig_r); k < end; k = k + 1 {
      let nc = inv_perm.unsafe_get(a_idx.unsafe_get(k))
      if nr >= nc {
        let pos = b_cur.unsafe_get(nr)
        b_cur.unsafe_set(nr, pos + 1)
        b_col.unsafe_set(pos, nc)
        b_val.unsafe_set(pos, a_val.unsafe_get(k))
      }
    }
  }
  // 2. Elimination tree (cs_etree with path compression) in O(nnz * alpha(n))
  let parent = FixedArray::make(n, -1)
  let ancestor = FixedArray::make(n, -1)
  for k = 0; k < n; k = k + 1 {
    let end = b_ptr.unsafe_get(k + 1)
    for p = b_ptr.unsafe_get(k); p < end; p = p + 1 {
      let mut i = b_col.unsafe_get(p)
      if i >= k {
        continue
      }
      while i != -1 && i < k {
        let inext = ancestor.unsafe_get(i)
        ancestor.unsafe_set(i, k)
        if inext == -1 {
          parent.unsafe_set(i, k)
        }
        i = inext
      }
    }
  }
  // 3. Exact symbolic column counts of L in O(nnz(L))
  let col_nnz = FixedArray::make(n, 1)
  let mark = FixedArray::make(n, -1)
  for k = 0; k < n; k = k + 1 {
    mark.unsafe_set(k, k)
    let end = b_ptr.unsafe_get(k + 1)
    for p = b_ptr.unsafe_get(k); p < end; p = p + 1 {
      let mut i = b_col.unsafe_get(p)
      while i != -1 && i < k && mark.unsafe_get(i) != k {
        mark.unsafe_set(i, k)
        col_nnz.unsafe_set(i, col_nnz.unsafe_get(i) + 1)
        i = parent.unsafe_get(i)
      }
    }
  }
  let l_indptr = Array::make(n + 1, 0)
  for j = 0; j < n; j = j + 1 {
    l_indptr.unsafe_set(j + 1, l_indptr.unsafe_get(j) + col_nnz.unsafe_get(j))
  }
  let l_nnz = l_indptr.unsafe_get(n)
  let l_indices = Array::make(l_nnz, 0)
  let l_values = Array::make(l_nnz, 0.0)
  let cur = FixedArray::make(n, 0)
  for j = 0; j < n; j = j + 1 {
    cur.unsafe_set(j, l_indptr.unsafe_get(j))
  }
  // 4. Up-looking numerical Cholesky directly into flat CSC buffers (auto-sorted!)
  let x = FixedArray::make(n, 0.0)
  let stack = FixedArray::make(n, 0)
  let path = FixedArray::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    mark.unsafe_set(i, -1)
  }
  for k = 0; k < n; k = k + 1 {
    let mut top = n
    mark.unsafe_set(k, k)
    let mut d = 0.0
    let end = b_ptr.unsafe_get(k + 1)
    for p = b_ptr.unsafe_get(k); p < end; p = p + 1 {
      let j = b_col.unsafe_get(p)
      let v = b_val.unsafe_get(p)
      if j == k {
        d += v
      } else {
        x.unsafe_set(j, x.unsafe_get(j) + v)
        let mut len = 0
        let mut i = j
        while i != -1 && i < k && mark.unsafe_get(i) != k {
          mark.unsafe_set(i, k)
          path.unsafe_set(len, i)
          len += 1
          i = parent.unsafe_get(i)
        }
        while len > 0 {
          len -= 1
          top -= 1
          stack.unsafe_set(top, path.unsafe_get(len))
        }
      }
    }
    for s = top; s < n; s = s + 1 {
      let i = stack.unsafe_get(s)
      let xi = x.unsafe_get(i)
      x.unsafe_set(i, 0.0)
      let p_start = l_indptr.unsafe_get(i)
      let p_end = cur.unsafe_get(i)
      let lki = xi / l_values.unsafe_get(p_start)
      for q = p_start + 1; q < p_end; q = q + 1 {
        let r = l_indices.unsafe_get(q)
        x.unsafe_set(r, x.unsafe_get(r) - l_values.unsafe_get(q) * lki)
      }
      d -= lki * lki
      l_indices.unsafe_set(p_end, k)
      l_values.unsafe_set(p_end, lki)
      cur.unsafe_set(i, p_end + 1)
    }
    if d <= 0.0 {
      raise @numeric.NotPositiveDefinite(
        "sparse_cholesky: non-positive pivot \{d} at column \{k}",
      )
    }
    let pk = l_indptr.unsafe_get(k)
    l_indices.unsafe_set(pk, k)
    l_values.unsafe_set(pk, d.sqrt())
    cur.unsafe_set(k, pk + 1)
  }
  let l : CscMatrix = { rows: n, cols: n, indptr: l_indptr, indices: l_indices, values: l_values }
  { n, perm, l }
}

///|
/// Solve `A * x = b` using a precomputed `SparseCholeskyFactor`.
pub fn SparseCholeskyFactor::solve(
  self : SparseCholeskyFactor,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = self.n
  if b.length() != n {
    raise @numeric.InvalidDimension("SparseCholeskyFactor::solve: RHS length mismatch")
  }
  let perm = self.perm
  let l_ptr = self.l.indptr
  let l_idx = self.l.indices
  let l_val = self.l.values
  // Permute RHS: y[i] = b[perm[i]]
  let y = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    y.unsafe_set(i, b.unsafe_get(perm.unsafe_get(i)))
  }
  // Forward solve L * y = pb (column-oriented on lower-triangular CSC)
  for j = 0; j < n; j = j + 1 {
    let p_start = l_ptr.unsafe_get(j)
    let p_end = l_ptr.unsafe_get(j + 1)
    let yj = y.unsafe_get(j) / l_val.unsafe_get(p_start)
    y.unsafe_set(j, yj)
    if yj != 0.0 {
      for p = p_start + 1; p < p_end; p = p + 1 {
        let r = l_idx.unsafe_get(p)
        y.unsafe_set(r, y.unsafe_get(r) - l_val.unsafe_get(p) * yj)
      }
    }
  }
  // Backward solve L^T * z = y (in-place in y)
  for j = n - 1; j >= 0; j = j - 1 {
    let p_start = l_ptr.unsafe_get(j)
    let p_end = l_ptr.unsafe_get(j + 1)
    let mut s = y.unsafe_get(j)
    for p = p_start + 1; p < p_end; p = p + 1 {
      s -= l_val.unsafe_get(p) * y.unsafe_get(l_idx.unsafe_get(p))
    }
    y.unsafe_set(j, s / l_val.unsafe_get(p_start))
  }
  // Unpermute: x[perm[i]] = y[i]
  let x = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    x.unsafe_set(perm.unsafe_get(i), y.unsafe_get(i))
  }
  x
}

///|
/// Convenience direct solver for SPD sparse systems via `sparse_cholesky`.
pub fn sparse_cholesky_solve(
  a : CsrMatrix,
  b : Array[Double],
  reorder? : Bool = true,
) -> Array[Double] raise @numeric.NumericError {
  sparse_cholesky(a, reorder~).solve(b)
}

///|
/// Sparse LU factorization `P * A * Q = L * U` with partial pivoting (Gilbert-Peierls)
/// and fill-reducing column ordering `Q`.
#derive(Debug)
pub struct SparseLuFactor {
  n : Int
  perm : Array[Int]
  col_perm : FixedArray[Int]
  l : CscMatrix
  u : CscMatrix
  u_diag : Array[Double]
  inv_u_diag : FixedArray[Double]
}

///|
/// Zero-allocation iterative DFS on the directed graph of L columns to find reachable
/// pivoted steps in reverse topological order (standard Gilbert-Peierls reachability).
fn dfs_reach(
  start_row : Int,
  p_inv : FixedArray[Int],
  l_raw_rows : Array[Int],
  l_col_start : FixedArray[Int],
  l_col_end : FixedArray[Int],
  visited : FixedArray[Int],
  stamp : Int,
  stack_row : FixedArray[Int],
  stack_pos : FixedArray[Int],
  topo_rev : FixedArray[Int],
  topo_len_in : Int,
) -> Int {
  if visited.unsafe_get(start_row) == stamp {
    return topo_len_in
  }
  let mut topo_len = topo_len_in
  let mut sp = 0
  stack_row.unsafe_set(0, start_row)
  stack_pos.unsafe_set(0, -1)
  visited.unsafe_set(start_row, stamp)
  while sp >= 0 {
    let r = stack_row.unsafe_get(sp)
    let step = p_inv.unsafe_get(r)
    if step < 0 {
      sp -= 1
      continue
    }
    let mut pos = stack_pos.unsafe_get(sp)
    if pos < 0 {
      pos = l_col_start.unsafe_get(step)
    }
    let end = l_col_end.unsafe_get(step)
    if pos < end {
      stack_pos.unsafe_set(sp, pos + 1)
      let next_r = l_raw_rows.unsafe_get(pos)
      if visited.unsafe_get(next_r) != stamp {
        visited.unsafe_set(next_r, stamp)
        sp += 1
        stack_row.unsafe_set(sp, next_r)
        stack_pos.unsafe_set(sp, -1)
      }
    } else {
      sp -= 1
      topo_rev.unsafe_set(topo_len, step)
      topo_len += 1
    }
  }
  topo_len
}

///|
/// Compute exact sparse LU factorization `P * A * Q = L * U` with partial pivoting
/// using the Gilbert-Peierls left-looking algorithm with fill-reducing column ordering,
/// zero-allocation DFS reachability, and flat `FixedArray` workspaces.
pub fn sparse_lu(a : CsrMatrix) -> SparseLuFactor raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse_lu: matrix must be square")
  }
  // Fill-reducing column permutation Q on symmetric pattern A + A^T
  let col_perm = FixedArray::make(n, 0)
  let inv_col_perm = FixedArray::make(n, 0)
  if n > 16 {
    let ord = min_degree_ordering(a)
    for j = 0; j < n; j = j + 1 {
      let c = ord.unsafe_get(j)
      col_perm.unsafe_set(j, c)
      inv_col_perm.unsafe_set(c, j)
    }
  } else {
    for j = 0; j < n; j = j + 1 {
      col_perm.unsafe_set(j, j)
      inv_col_perm.unsafe_set(j, j)
    }
  }
  // Build column-permuted CSC of B = A * Q directly in 2-pass scatter
  let a_ptr = a.indptr
  let a_idx = a.indices
  let a_val = a.values
  let c_ptr = FixedArray::make(n + 1, 0)
  for r = 0; r < n; r = r + 1 {
    let end = a_ptr.unsafe_get(r + 1)
    for k = a_ptr.unsafe_get(r); k < end; k = k + 1 {
      if a_val.unsafe_get(k) != 0.0 {
        let nc = inv_col_perm.unsafe_get(a_idx.unsafe_get(k))
        c_ptr.unsafe_set(nc + 1, c_ptr.unsafe_get(nc + 1) + 1)
      }
    }
  }
  for j = 0; j < n; j = j + 1 {
    c_ptr.unsafe_set(j + 1, c_ptr.unsafe_get(j + 1) + c_ptr.unsafe_get(j))
  }
  let c_nnz = c_ptr.unsafe_get(n)
  let c_idx = FixedArray::make(c_nnz, 0)
  let c_val = FixedArray::make(c_nnz, 0.0)
  let c_cur = c_ptr.copy()
  for r = 0; r < n; r = r + 1 {
    let end = a_ptr.unsafe_get(r + 1)
    for k = a_ptr.unsafe_get(r); k < end; k = k + 1 {
      let v = a_val.unsafe_get(k)
      if v != 0.0 {
        let nc = inv_col_perm.unsafe_get(a_idx.unsafe_get(k))
        let pos = c_cur.unsafe_get(nc)
        c_cur.unsafe_set(nc, pos + 1)
        c_idx.unsafe_set(pos, r)
        c_val.unsafe_set(pos, v)
      }
    }
  }

  let perm = Array::make(n, -1)
  let p_inv = FixedArray::make(n, -1)
  // Flat storage for strictly below-diagonal L columns during factorization (original row indices)
  let l_raw_rows : Array[Int] = []
  let l_raw_vals : Array[Double] = []
  let l_col_start = FixedArray::make(n, 0)
  let l_col_end = FixedArray::make(n, 0)
  // Flat CSC for strictly above-diagonal U columns (pivoted row indices, sorted)
  let u_indptr = Array::make(n + 1, 0)
  let u_indices : Array[Int] = []
  let u_values : Array[Double] = []
  let u_diag = Array::make(n, 0.0)
  let inv_u_diag = FixedArray::make(n, 0.0)

  // Hoisted reusable FixedArray scratch buffers (zero allocations inside column loop!)
  let x = FixedArray::make(n, 0.0)
  let visited = FixedArray::make(n, -1)
  let touched_mark = FixedArray::make(n, -1)
  let touched = FixedArray::make(n, 0)
  let topo_rev = FixedArray::make(n, 0)
  let stack_row = FixedArray::make(n, 0)
  let stack_pos = FixedArray::make(n, 0)
  let tmp_rows = FixedArray::make(n, 0)
  let tmp_vals = FixedArray::make(n, 0.0)

  for j = 0; j < n; j = j + 1 {
    let mut touched_len = 0
    let mut topo_len = 0
    let c_start = c_ptr.unsafe_get(j)
    let c_end = c_ptr.unsafe_get(j + 1)
    // 1. Symbolic reachability in L from nonzeros of column j of A*Q
    for p = c_start; p < c_end; p = p + 1 {
      let r = c_idx.unsafe_get(p)
      if touched_mark.unsafe_get(r) != j {
        touched_mark.unsafe_set(r, j)
        touched.unsafe_set(touched_len, r)
        touched_len += 1
      }
      x.unsafe_set(r, c_val.unsafe_get(p))
      if p_inv.unsafe_get(r) >= 0 {
        topo_len = dfs_reach(
          r, p_inv, l_raw_rows, l_col_start, l_col_end, visited, j, stack_row,
          stack_pos, topo_rev, topo_len,
        )
      }
    }
    // 2. Sparse triangular solve L * x = b_j in topological order (reverse of topo_rev)
    for t = topo_len - 1; t >= 0; t = t - 1 {
      let k = topo_rev.unsafe_get(t)
      let piv_r = perm.unsafe_get(k)
      let xk = x.unsafe_get(piv_r)
      if xk != 0.0 {
        let l_start = l_col_start.unsafe_get(k)
        let l_end = l_col_end.unsafe_get(k)
        for idx = l_start; idx < l_end; idx = idx + 1 {
          let r = l_raw_rows.unsafe_get(idx)
          if touched_mark.unsafe_get(r) != j {
            touched_mark.unsafe_set(r, j)
            touched.unsafe_set(touched_len, r)
            touched_len += 1
          }
          x.unsafe_set(r, x.unsafe_get(r) - l_raw_vals.unsafe_get(idx) * xk)
        }
      }
    }
    // 3. Partial pivoting over touched unpivoted rows
    let mut piv_r = -1
    let mut max_abs = 0.0
    for ti = 0; ti < touched_len; ti = ti + 1 {
      let r = touched.unsafe_get(ti)
      if p_inv.unsafe_get(r) < 0 {
        let av = x.unsafe_get(r).abs()
        if av > max_abs {
          max_abs = av
          piv_r = r
        }
      }
    }
    if piv_r < 0 || max_abs <= 1.0e-30 {
      raise @numeric.SingularMatrix("sparse_lu: zero pivot at column \{j}")
    }
    perm.unsafe_set(j, piv_r)
    p_inv.unsafe_set(piv_r, j)
    let piv_val = x.unsafe_get(piv_r)
    let inv_piv = 1.0 / piv_val
    u_diag.unsafe_set(j, piv_val)
    inv_u_diag.unsafe_set(j, inv_piv)
    // 4. Split touched entries into U (pivoted rows < j) and L (unpivoted rows)
    let mut u_cnt = 0
    l_col_start.unsafe_set(j, l_raw_rows.length())
    for ti = 0; ti < touched_len; ti = ti + 1 {
      let r = touched.unsafe_get(ti)
      let v = x.unsafe_get(r)
      x.unsafe_set(r, 0.0)
      if r == piv_r || v == 0.0 {
        continue
      }
      let pr = p_inv.unsafe_get(r)
      if pr >= 0 {
        tmp_rows.unsafe_set(u_cnt, pr)
        tmp_vals.unsafe_set(u_cnt, v)
        u_cnt += 1
      } else {
        l_raw_rows.push(r)
        l_raw_vals.push(v * inv_piv)
      }
    }
    l_col_end.unsafe_set(j, l_raw_rows.length())
    if u_cnt > 1 {
      sort_slice_pairs(tmp_rows, tmp_vals, 0, u_cnt)
    }
    for k = 0; k < u_cnt; k = k + 1 {
      u_indices.push(tmp_rows.unsafe_get(k))
      u_values.push(tmp_vals.unsafe_get(k))
    }
    u_indptr.unsafe_set(j + 1, u_indices.length())
  }
  // Pack L (remapped into pivoted row indices, sorted ascending) into CSC without tuples
  let l_nnz = l_raw_rows.length()
  let l_indptr = Array::make(n + 1, 0)
  let l_indices = Array::make(l_nnz, 0)
  let l_values = Array::make(l_nnz, 0.0)
  let mut l_write = 0
  for j = 0; j < n; j = j + 1 {
    let lo = l_col_start.unsafe_get(j)
    let hi = l_col_end.unsafe_get(j)
    let cnt = hi - lo
    for k = 0; k < cnt; k = k + 1 {
      tmp_rows.unsafe_set(k, p_inv.unsafe_get(l_raw_rows.unsafe_get(lo + k)))
      tmp_vals.unsafe_set(k, l_raw_vals.unsafe_get(lo + k))
    }
    if cnt > 1 {
      sort_slice_pairs(tmp_rows, tmp_vals, 0, cnt)
    }
    for k = 0; k < cnt; k = k + 1 {
      l_indices.unsafe_set(l_write, tmp_rows.unsafe_get(k))
      l_values.unsafe_set(l_write, tmp_vals.unsafe_get(k))
      l_write += 1
    }
    l_indptr.unsafe_set(j + 1, l_write)
  }
  let l : CscMatrix = {
    rows: n,
    cols: n,
    indptr: l_indptr,
    indices: l_indices,
    values: l_values,
  }
  let u : CscMatrix = {
    rows: n,
    cols: n,
    indptr: u_indptr,
    indices: u_indices,
    values: u_values,
  }
  { n, perm, col_perm, l, u, u_diag, inv_u_diag }
}

///|
/// Zero-allocation sparse LU solve `A * out = b` on `FixedArray[Double]` workspaces.
fn sparse_lu_solve_into(
  fac : SparseLuFactor,
  b : FixedArray[Double],
  b_off : Int,
  y : FixedArray[Double],
  out : FixedArray[Double],
) -> Unit {
  let n = fac.n
  let perm = fac.perm
  let col_perm = fac.col_perm
  let l_ptr = fac.l.indptr
  let l_idx = fac.l.indices
  let l_val = fac.l.values
  let u_ptr = fac.u.indptr
  let u_idx = fac.u.indices
  let u_val = fac.u.values
  let inv_u_diag = fac.inv_u_diag
  for i = 0; i < n; i = i + 1 {
    y.unsafe_set(i, b.unsafe_get(b_off + perm.unsafe_get(i)))
  }
  for j = 0; j < n; j = j + 1 {
    let yj = y.unsafe_get(j)
    if yj != 0.0 {
      let end = l_ptr.unsafe_get(j + 1)
      for p = l_ptr.unsafe_get(j); p < end; p = p + 1 {
        let r = l_idx.unsafe_get(p)
        y.unsafe_set(r, y.unsafe_get(r) - l_val.unsafe_get(p) * yj)
      }
    }
  }
  for j = n - 1; j >= 0; j = j - 1 {
    let xj = y.unsafe_get(j) * inv_u_diag.unsafe_get(j)
    y.unsafe_set(j, xj)
    if xj != 0.0 {
      let end = u_ptr.unsafe_get(j + 1)
      for p = u_ptr.unsafe_get(j); p < end; p = p + 1 {
        let r = u_idx.unsafe_get(p)
        y.unsafe_set(r, y.unsafe_get(r) - u_val.unsafe_get(p) * xj)
      }
    }
  }
  for j = 0; j < n; j = j + 1 {
    out.unsafe_set(col_perm.unsafe_get(j), y.unsafe_get(j))
  }
}

///|
/// Solve `A * x = b` using a precomputed `SparseLuFactor` (`P * A * Q = L * U`).
pub fn SparseLuFactor::solve(
  self : SparseLuFactor,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = self.n
  if b.length() != n {
    raise @numeric.InvalidDimension("SparseLuFactor::solve: RHS length mismatch")
  }
  let perm = self.perm
  let col_perm = self.col_perm
  let l_ptr = self.l.indptr
  let l_idx = self.l.indices
  let l_val = self.l.values
  let u_ptr = self.u.indptr
  let u_idx = self.u.indices
  let u_val = self.u.values
  let inv_u_diag = self.inv_u_diag
  let y = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    y.unsafe_set(i, b.unsafe_get(perm.unsafe_get(i)))
  }
  // Forward solve L * y = P * b (unit diagonal, strictly lower CSC)
  for j = 0; j < n; j = j + 1 {
    let yj = y.unsafe_get(j)
    if yj != 0.0 {
      let end = l_ptr.unsafe_get(j + 1)
      for p = l_ptr.unsafe_get(j); p < end; p = p + 1 {
        let r = l_idx.unsafe_get(p)
        y.unsafe_set(r, y.unsafe_get(r) - l_val.unsafe_get(p) * yj)
      }
    }
  }
  // Backward solve U * z = y
  for j = n - 1; j >= 0; j = j - 1 {
    let xj = y.unsafe_get(j) * inv_u_diag.unsafe_get(j)
    y.unsafe_set(j, xj)
    if xj != 0.0 {
      let end = u_ptr.unsafe_get(j + 1)
      for p = u_ptr.unsafe_get(j); p < end; p = p + 1 {
        let r = u_idx.unsafe_get(p)
        y.unsafe_set(r, y.unsafe_get(r) - u_val.unsafe_get(p) * xj)
      }
    }
  }
  // Unpermute columns: x[col_perm[j]] = z[j]
  let x = Array::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    x.unsafe_set(col_perm.unsafe_get(j), y.unsafe_get(j))
  }
  x
}

///|
/// Convenience direct solver for general non-symmetric sparse systems via `sparse_lu`.
pub fn sparse_lu_solve(
  a : CsrMatrix,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  sparse_lu(a).solve(b)
}

///|
/// Zero-fill Incomplete Cholesky `IC(0)` preconditioner (`A ~= L * L^T`) preserving
/// the lower-triangular sparsity pattern of a symmetric positive definite CSR matrix.
#derive(Debug)
pub struct Ic0Preconditioner {
  n : Int
  l_indptr : FixedArray[Int]
  l_indices : FixedArray[Int]
  l_values : FixedArray[Double]
  l_diag : FixedArray[Double]
  inv_diag : FixedArray[Double]
  lt_indptr : FixedArray[Int]
  lt_indices : FixedArray[Int]
  lt_values : FixedArray[Double]
}

///|
/// Computes the zero-fill Incomplete Cholesky `IC(0)` preconditioner for SPD CSR matrix `a`
/// using O(1) column-position lookup and precomputed inverse diagonal entries.
/// Uses safe diagonal damping fallback if a non-M-matrix encounters a tiny pivot.
pub fn ic0(a : CsrMatrix) -> Ic0Preconditioner raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse::ic0: matrix must be square")
  }
  let a_ptr = a.indptr
  let a_idx = a.indices
  let a_val = a.values
  // Extract strictly lower entries + diagonal of A
  let l_indptr = FixedArray::make(n + 1, 0)
  let l_diag = FixedArray::make(n, 0.0)
  let inv_diag = FixedArray::make(n, 0.0)
  let mut lower_nnz = 0
  for i = 0; i < n; i = i + 1 {
    let end = a_ptr.unsafe_get(i + 1)
    for p = a_ptr.unsafe_get(i); p < end; p = p + 1 {
      let c = a_idx.unsafe_get(p)
      if c < i {
        lower_nnz += 1
      } else if c == i {
        l_diag.unsafe_set(i, a_val.unsafe_get(p))
        break
      }
    }
    l_indptr.unsafe_set(i + 1, lower_nnz)
  }
  let l_indices = FixedArray::make(lower_nnz, 0)
  let l_values = FixedArray::make(lower_nnz, 0.0)
  let mut pos = 0
  for i = 0; i < n; i = i + 1 {
    let end = a_ptr.unsafe_get(i + 1)
    for p = a_ptr.unsafe_get(i); p < end; p = p + 1 {
      let c = a_idx.unsafe_get(p)
      if c < i {
        l_indices.unsafe_set(pos, c)
        l_values.unsafe_set(pos, a_val.unsafe_get(p))
        pos += 1
      } else {
        break
      }
    }
  }
  // Row-by-row IC(0) factorization using O(1) iw column-position lookup
  let iw = FixedArray::make(n, -1)
  for i = 0; i < n; i = i + 1 {
    let i_start = l_indptr.unsafe_get(i)
    let i_end = l_indptr.unsafe_get(i + 1)
    for q = i_start; q < i_end; q = q + 1 {
      iw.unsafe_set(l_indices.unsafe_get(q), q)
    }
    let mut diag_val = l_diag.unsafe_get(i)
    let orig_diag = diag_val
    for p = i_start; p < i_end; p = p + 1 {
      let k = l_indices.unsafe_get(p)
      let mut s = l_values.unsafe_get(p)
      let k_end = l_indptr.unsafe_get(k + 1)
      // Every entry c in row k satisfies c < k, so iw[c] (if >= 0) is strictly < p (already finalized)
      for pk = l_indptr.unsafe_get(k); pk < k_end; pk = pk + 1 {
        let pi = iw.unsafe_get(l_indices.unsafe_get(pk))
        if pi >= 0 {
          s -= l_values.unsafe_get(pi) * l_values.unsafe_get(pk)
        }
      }
      let lik = s * inv_diag.unsafe_get(k)
      l_values.unsafe_set(p, lik)
      diag_val -= lik * lik
    }
    for q = i_start; q < i_end; q = q + 1 {
      iw.unsafe_set(l_indices.unsafe_get(q), -1)
    }
    let safe_diag = if diag_val > 1.0e-12 * @cmp.maximum(1.0, orig_diag.abs()) {
      diag_val.sqrt()
    } else {
      @cmp.maximum(1.0e-12, 0.1 * orig_diag.abs()).sqrt()
    }
    l_diag.unsafe_set(i, safe_diag)
    inv_diag.unsafe_set(i, 1.0 / safe_diag)
  }
  // Build CSR of L^T (strictly upper) via 2-pass counting scatter for O(nnz(L)) backward solve
  let lt_indptr = FixedArray::make(n + 1, 0)
  for p = 0; p < lower_nnz; p = p + 1 {
    let col = l_indices.unsafe_get(p)
    lt_indptr.unsafe_set(col + 1, lt_indptr.unsafe_get(col + 1) + 1)
  }
  for i = 0; i < n; i = i + 1 {
    lt_indptr.unsafe_set(i + 1, lt_indptr.unsafe_get(i + 1) + lt_indptr.unsafe_get(i))
  }
  let lt_indices = FixedArray::make(lower_nnz, 0)
  let lt_values = FixedArray::make(lower_nnz, 0.0)
  let cur = lt_indptr.copy()
  for i = 0; i < n; i = i + 1 {
    let end = l_indptr.unsafe_get(i + 1)
    for p = l_indptr.unsafe_get(i); p < end; p = p + 1 {
      let col = l_indices.unsafe_get(p)
      let dst = cur.unsafe_get(col)
      cur.unsafe_set(col, dst + 1)
      lt_indices.unsafe_set(dst, i)
      lt_values.unsafe_set(dst, l_values.unsafe_get(p))
    }
  }
  { n, l_indptr, l_indices, l_values, l_diag, inv_diag, lt_indptr, lt_indices, lt_values }
}

///|
/// Zero-allocation IC(0) preconditioner apply `out = (L * L^T)^-1 * r` on `FixedArray[Double]`,
/// using precomputed inverse diagonals (zero divisions!).
pub fn ic0_apply_into(
  precond : Ic0Preconditioner,
  r : FixedArray[Double],
  y_work : FixedArray[Double],
  out : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let n = precond.n
  if r.length() < n || y_work.length() < n || out.length() < n {
    raise @numeric.InvalidDimension("sparse::ic0_apply_into: workspace buffer too small")
  }
  let l_indptr = precond.l_indptr
  let l_indices = precond.l_indices
  let l_values = precond.l_values
  let inv_diag = precond.inv_diag
  let lt_indptr = precond.lt_indptr
  let lt_indices = precond.lt_indices
  let lt_values = precond.lt_values
  for i = 0; i < n; i = i + 1 {
    let mut s = r.unsafe_get(i)
    let end = l_indptr.unsafe_get(i + 1)
    for p = l_indptr.unsafe_get(i); p < end; p = p + 1 {
      s -= l_values.unsafe_get(p) * y_work.unsafe_get(l_indices.unsafe_get(p))
    }
    y_work.unsafe_set(i, s * inv_diag.unsafe_get(i))
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y_work.unsafe_get(i)
    let end = lt_indptr.unsafe_get(i + 1)
    for p = lt_indptr.unsafe_get(i); p < end; p = p + 1 {
      s -= lt_values.unsafe_get(p) * out.unsafe_get(lt_indices.unsafe_get(p))
    }
    out.unsafe_set(i, s * inv_diag.unsafe_get(i))
  }
}

///|
/// Applies the `IC(0)` preconditioner `M^-1 * r = (L * L^T)^-1 * r`.
pub fn Ic0Preconditioner::apply(
  self : Ic0Preconditioner,
  r : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = self.n
  if r.length() != n {
    raise @numeric.InvalidDimension("Ic0Preconditioner::apply: length mismatch")
  }
  let r_buf = to_fixed_double(r)
  let y_work = FixedArray::make(n, 0.0)
  let x_buf = FixedArray::make(n, 0.0)
  ic0_apply_into(self, r_buf, y_work, x_buf)
  from_fixed_double(x_buf, n)
}

///|
/// Zero-allocation PCG using a precomputed `Ic0Preconditioner` (ideal for multi-step PDE solves).
pub fn cg_with_ic0(
  a : CsrMatrix,
  precond : Ic0Preconditioner,
  b : Array[Double],
  x0? : Array[Double],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 2000,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n || precond.n != n {
    raise @numeric.InvalidDimension("sparse::cg_with_ic0: dimension mismatch")
  }
  let x = match x0 {
    Some(v) => to_fixed_double(v)
    None => FixedArray::make(n, 0.0)
  }
  let b_buf = to_fixed_double(b)
  let r = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let p = FixedArray::make(n, 0.0)
  let ap = FixedArray::make(n, 0.0)
  let work = FixedArray::make(n, 0.0)
  a.mat_vec_into(x, ap)
  let mut r_sq = 0.0
  for i = 0; i < n; i = i + 1 {
    let ri = b_buf.unsafe_get(i) - ap.unsafe_get(i)
    r.unsafe_set(i, ri)
    r_sq += ri * ri
  }
  let b_norm = @cmp.maximum(1.0e-30, norm2_fixed(b_buf, n))
  let tol_b = tol * b_norm
  let mut r_norm = r_sq.sqrt()
  if r_norm <= tol_b {
    return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: 0, converged: true }
  }
  ic0_apply_into(precond, r, work, z)
  for i = 0; i < n; i = i + 1 {
    p.unsafe_set(i, z.unsafe_get(i))
  }
  let mut rz = dot_fixed(r, z, n)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    a.mat_vec_into(p, ap)
    let pap = dot_fixed(p, ap, n)
    if pap.abs() <= 1.0e-30 {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: false }
    }
    let alpha = rz / pap
    let mut r_sq_new = 0.0
    for i = 0; i < n; i = i + 1 {
      x.unsafe_set(i, x.unsafe_get(i) + alpha * p.unsafe_get(i))
      let ri = r.unsafe_get(i) - alpha * ap.unsafe_get(i)
      r.unsafe_set(i, ri)
      r_sq_new += ri * ri
    }
    r_norm = r_sq_new.sqrt()
    if r_norm <= tol_b {
      return { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: iter, converged: true }
    }
    ic0_apply_into(precond, r, work, z)
    let rz_new = dot_fixed(r, z, n)
    let beta = rz_new / rz
    for i = 0; i < n; i = i + 1 {
      p.unsafe_set(i, z.unsafe_get(i) + beta * p.unsafe_get(i))
    }
    rz = rz_new
  }
  { x: from_fixed_double(x, n), residual_norm: r_norm, n_iter: max_iter, converged: false }
}

///|
/// Incomplete-Cholesky `IC(0)` Preconditioned Conjugate Gradient (`IC(0)-PCG`)
/// for large SPD sparse systems (FEM stiffness matrices, 2D/3D Poisson/Laplacians).
pub fn cg_ic0(
  a : CsrMatrix,
  b : Array[Double],
  x0? : Array[Double],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 2000,
) -> IterativeResult raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n || b.length() != n {
    raise @numeric.InvalidDimension("sparse::cg_ic0: dimension mismatch")
  }
  let precond = ic0(a)
  cg_with_ic0(a, precond, b, x0?, tol~, max_iter~)
}
