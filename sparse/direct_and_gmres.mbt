///|
/// Sparse direct linear solvers (Gilbert-Peierls Sparse LU with partial pivoting,
/// RCM-reordered Sparse Cholesky) and ILU(0)-preconditioned GMRES.

///|
/// Convert a CSR matrix to CSC format.
pub fn CsrMatrix::to_csc(self : CsrMatrix) -> CscMatrix raise @numeric.NumericError {
  let coo = CooMatrix::new(self.rows, self.cols)
  for r = 0; r < self.rows; r = r + 1 {
    for k = self.indptr[r]; k < self.indptr[r + 1]; k = k + 1 {
      coo.push(r, self.indices[k], self.values[k])
    }
  }
  coo.to_csc()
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
    Some(v) => v.copy()
    None => Array::make(n, 0.0)
  }
  let b_norm = @cmp.maximum(1.0e-30, norm2(b))
  let mut total_iter = 0
  let mut r_norm = 0.0
  while total_iter < max_iter {
    let ax = a.mat_vec(x)
    let r = Array::makei(n, fn(i) { b[i] - ax[i] })
    r_norm = norm2(r)
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
    let v_basis : Array[Array[Double]] = [r.map(fn(v) { v / r_norm })]
    let z_basis : Array[Array[Double]] = []
    let h = Array::makei(m + 1, fn(_) { Array::make(m, 0.0) })
    let cs = Array::make(m, 0.0)
    let sn = Array::make(m, 0.0)
    let g = Array::make(m + 1, 0.0)
    g[0] = r_norm
    let mut k_done = 0
    for j = 0; j < m; j = j + 1 {
      total_iter += 1
      let zj = precond.apply(v_basis[j])
      z_basis.push(zj)
      let w = a.mat_vec(zj)
      for i = 0; i <= j; i = i + 1 {
        let hij = dot(w, v_basis[i])
        h[i][j] = hij
        for idx = 0; idx < n; idx = idx + 1 {
          w[idx] -= hij * v_basis[i][idx]
        }
      }
      let h_next = norm2(w)
      h[j + 1][j] = h_next
      if h_next > 1.0e-15 {
        v_basis.push(w.map(fn(v) { v / h_next }))
      } else {
        v_basis.push(Array::make(n, 0.0))
      }
      for i = 0; i < j; i = i + 1 {
        let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j]
        h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j]
        h[i][j] = tmp
      }
      let denom = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt()
      if denom > 1.0e-30 {
        cs[j] = h[j][j] / denom
        sn[j] = h[j + 1][j] / denom
      } else {
        cs[j] = 1.0
        sn[j] = 0.0
      }
      h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j]
      h[j + 1][j] = 0.0
      let g_next = -sn[j] * g[j]
      g[j] = cs[j] * g[j]
      g[j + 1] = g_next
      k_done = j + 1
      r_norm = g[j + 1].abs()
      if r_norm <= tol * b_norm || total_iter >= max_iter {
        break
      }
    }
    let y = Array::make(k_done, 0.0)
    for i = k_done - 1; i >= 0; i = i - 1 {
      let mut s = g[i]
      for j = i + 1; j < k_done; j = j + 1 {
        s -= h[i][j] * y[j]
      }
      y[i] = if h[i][i].abs() > 1.0e-30 { s / h[i][i] } else { 0.0 }
    }
    for j = 0; j < k_done; j = j + 1 {
      for idx = 0; idx < n; idx = idx + 1 {
        x[idx] += y[j] * z_basis[j][idx]
      }
    }
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: total_iter, converged: true }
    }
  }
  { x, residual_norm: r_norm, n_iter: total_iter, converged: false }
}

///|
/// Reverse Cuthill-McKee (RCM) symmetric fill-reducing ordering for a square CSR matrix.
/// Returns `perm` where the reordered matrix is `B[i, j] = A[perm[i], perm[j]]`.
pub fn rcm_ordering(a : CsrMatrix) -> Array[Int] {
  let n = a.rows
  if n == 0 {
    return []
  }
  // Build undirected adjacency graph from A + A^T
  let adj : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  for i = 0; i < n; i = i + 1 {
    for k = a.indptr[i]; k < a.indptr[i + 1]; k = k + 1 {
      let j = a.indices[k]
      if i != j {
        adj[i].push(j)
        adj[j].push(i)
      }
    }
  }
  // Deduplicate adjacency lists
  for i = 0; i < n; i = i + 1 {
    let nbrs = adj[i]
    nbrs.sort_by(fn(u, v) { u - v })
    let dedup : Array[Int] = []
    for v in nbrs {
      if dedup.is_empty() || dedup[dedup.length() - 1] != v {
        dedup.push(v)
      }
    }
    adj[i] = dedup
  }
  let deg = Array::makei(n, fn(i) { adj[i].length() })
  let visited = Array::make(n, false)
  let order : Array[Int] = []
  while order.length() < n {
    // Pick unvisited node with minimum degree
    let mut start = -1
    let mut best_deg = n + 1
    for i = 0; i < n; i = i + 1 {
      if !visited[i] && deg[i] < best_deg {
        best_deg = deg[i]
        start = i
      }
    }
    if start < 0 {
      break
    }
    visited[start] = true
    let queue : Array[Int] = [start]
    let mut head = 0
    while head < queue.length() {
      let u = queue[head]
      head += 1
      order.push(u)
      let unvisited_nbrs : Array[Int] = []
      for v in adj[u] {
        if !visited[v] {
          visited[v] = true
          unvisited_nbrs.push(v)
        }
      }
      unvisited_nbrs.sort_by(fn(x, y) { deg[x] - deg[y] })
      for v in unvisited_nbrs {
        queue.push(v)
      }
    }
  }
  // Reverse for RCM
  let rev = Array::makei(n, fn(i) { order[n - 1 - i] })
  rev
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
/// using left-looking column-by-column elimination with optional RCM fill-reducing ordering.
pub fn sparse_cholesky(
  a : CsrMatrix,
  reorder? : Bool = true,
) -> SparseCholeskyFactor raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse_cholesky: matrix must be square")
  }
  let perm = if reorder {
    rcm_ordering(a)
  } else {
    Array::makei(n, fn(i) { i })
  }
  let inv_perm = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    inv_perm[perm[i]] = i
  }
  // Build lower-triangle CSC of B = P * A * P^T (only entries r >= c)
  let col_entries : Array[Array[(Int, Double)]] = Array::makei(n, fn(_) { [] })
  for orig_r = 0; orig_r < n; orig_r = orig_r + 1 {
    let nr = inv_perm[orig_r]
    for k = a.indptr[orig_r]; k < a.indptr[orig_r + 1]; k = k + 1 {
      let orig_c = a.indices[k]
      let nc = inv_perm[orig_c]
      if nr >= nc {
        col_entries[nc].push((nr, a.values[k]))
      }
    }
  }
  // Left-looking sparse Cholesky
  let l_col_rows : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let l_col_vals : Array[Array[Double]] = Array::makei(n, fn(_) { [] })
  // For each row r, store list of (col k < r, value L[r, k])
  let row_deps : Array[Array[(Int, Double)]] = Array::makei(n, fn(_) { [] })
  let w = Array::make(n, 0.0)
  let mark = Array::make(n, -1)
  let touched : Array[Int] = []
  for j = 0; j < n; j = j + 1 {
    touched.clear()
    // Scatter column j of lower triangle of B
    for entry in col_entries[j] {
      let r = entry.0
      if mark[r] != j {
        mark[r] = j
        touched.push(r)
      }
      w[r] += entry.1
    }
    // Subtract L[:, k] * L[j, k] for all k < j with L[j, k] != 0
    for dep in row_deps[j] {
      let k = dep.0
      let ljk = dep.1
      let rows_k = l_col_rows[k]
      let vals_k = l_col_vals[k]
      for idx = 0; idx < rows_k.length(); idx = idx + 1 {
        let r = rows_k[idx]
        if r >= j {
          if mark[r] != j {
            mark[r] = j
            touched.push(r)
          }
          w[r] -= vals_k[idx] * ljk
        }
      }
    }
    let diag = w[j]
    if diag <= 0.0 {
      raise @numeric.NotPositiveDefinite(
        "sparse_cholesky: non-positive pivot \{diag} at column \{j}",
      )
    }
    let ljj = diag.sqrt()
    let inv_ljj = 1.0 / ljj
    touched.sort_by(fn(u, v) { u - v })
    let cur_rows = l_col_rows[j]
    let cur_vals = l_col_vals[j]
    for r in touched {
      let v = w[r]
      w[r] = 0.0
      if r == j {
        cur_rows.push(j)
        cur_vals.push(ljj)
      } else if r > j && v.abs() > 1.0e-15 * ljj {
        let lrj = v * inv_ljj
        cur_rows.push(r)
        cur_vals.push(lrj)
        row_deps[r].push((j, lrj))
      }
    }
  }
  // Pack L into CSC
  let indptr = Array::make(n + 1, 0)
  let indices : Array[Int] = []
  let values : Array[Double] = []
  for j = 0; j < n; j = j + 1 {
    let rs = l_col_rows[j]
    let vs = l_col_vals[j]
    for idx = 0; idx < rs.length(); idx = idx + 1 {
      indices.push(rs[idx])
      values.push(vs[idx])
    }
    indptr[j + 1] = indices.length()
  }
  let l : CscMatrix = { rows: n, cols: n, indptr, indices, values }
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
  // Permute RHS: pb[i] = b[perm[i]]
  let y = Array::makei(n, fn(i) { b[self.perm[i]] })
  // Forward solve L * y = pb (column-oriented on lower-triangular CSC)
  for j = 0; j < n; j = j + 1 {
    let p_start = self.l.indptr[j]
    let p_end = self.l.indptr[j + 1]
    // Diagonal entry is first entry in column j (sorted rows, r >= j)
    let ljj = self.l.values[p_start]
    let yj = y[j] / ljj
    y[j] = yj
    for p = p_start + 1; p < p_end; p = p + 1 {
      y[self.l.indices[p]] -= self.l.values[p] * yj
    }
  }
  // Backward solve L^T * z = y
  let z = Array::make(n, 0.0)
  for j = n - 1; j >= 0; j = j - 1 {
    let p_start = self.l.indptr[j]
    let p_end = self.l.indptr[j + 1]
    let mut s = y[j]
    for p = p_start + 1; p < p_end; p = p + 1 {
      s -= self.l.values[p] * z[self.l.indices[p]]
    }
    z[j] = s / self.l.values[p_start]
  }
  // Unpermute: x[perm[i]] = z[i]
  let x = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    x[self.perm[i]] = z[i]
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
/// Sparse LU factorization `P * A = L * U` with partial pivoting (Gilbert-Peierls).
#derive(Debug)
pub struct SparseLuFactor {
  n : Int
  perm : Array[Int]
  l : CscMatrix
  u : CscMatrix
  u_diag : Array[Double]
}

///|
/// Iterative DFS on the directed graph of L columns to find reachable pivoted steps
/// in reverse topological order (standard Gilbert-Peierls reachability).
fn dfs_reach(
  start_row : Int,
  p_inv : Array[Int],
  l_col_rows : Array[Array[Int]],
  visited : Array[Int],
  stamp : Int,
  topo_rev : Array[Int],
) -> Unit {
  if visited[start_row] == stamp {
    return
  }
  // Iterative DFS stack: (orig_row, next_neighbor_idx)
  let stack_row : Array[Int] = [start_row]
  let stack_pos : Array[Int] = [0]
  visited[start_row] = stamp
  while !stack_row.is_empty() {
    let top = stack_row.length() - 1
    let r = stack_row[top]
    let step = p_inv[r]
    if step < 0 {
      // Unpivoted row has no outgoing edges in L
      let _ = stack_row.pop()
      let _ = stack_pos.pop()
      continue
    }
    let pos = stack_pos[top]
    let col_rows = l_col_rows[step]
    if pos < col_rows.length() {
      stack_pos[top] = pos + 1
      let next_r = col_rows[pos]
      if visited[next_r] != stamp {
        visited[next_r] = stamp
        stack_row.push(next_r)
        stack_pos.push(0)
      }
    } else {
      let _ = stack_row.pop()
      let _ = stack_pos.pop()
      topo_rev.push(step)
    }
  }
}

///|
/// Compute exact sparse LU factorization `P * A = L * U` with partial pivoting
/// using the Gilbert-Peierls left-looking algorithm on CSC columns.
pub fn sparse_lu(a : CsrMatrix) -> SparseLuFactor raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse_lu: matrix must be square")
  }
  let csc = a.to_csc()
  let perm = Array::make(n, -1)
  let p_inv = Array::make(n, -1)
  // L stores strictly below-diagonal entries in original row indices during factorization
  let l_col_rows : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let l_col_vals : Array[Array[Double]] = Array::makei(n, fn(_) { [] })
  // U stores strictly above-diagonal entries in pivoted row indices; diagonal in u_diag
  let u_col_rows : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
  let u_col_vals : Array[Array[Double]] = Array::makei(n, fn(_) { [] })
  let u_diag = Array::make(n, 0.0)
  let x = Array::make(n, 0.0)
  let visited = Array::make(n, -1)
  let touched_mark = Array::make(n, -1)
  let touched : Array[Int] = []
  let topo_rev : Array[Int] = []
  for j = 0; j < n; j = j + 1 {
    touched.clear()
    topo_rev.clear()
    let c_start = csc.indptr[j]
    let c_end = csc.indptr[j + 1]
    // 1. Symbolic reachability in L from nonzeros of column j of A
    for p = c_start; p < c_end; p = p + 1 {
      let r = csc.indices[p]
      if touched_mark[r] != j {
        touched_mark[r] = j
        touched.push(r)
      }
      x[r] = csc.values[p]
      if p_inv[r] >= 0 {
        dfs_reach(r, p_inv, l_col_rows, visited, j, topo_rev)
      }
    }
    // 2. Sparse triangular solve L * x = a_j in topological order (reverse of topo_rev)
    for t = topo_rev.length() - 1; t >= 0; t = t - 1 {
      let k = topo_rev[t]
      let piv_r = perm[k]
      let xk = x[piv_r]
      if xk != 0.0 {
        let rows_k = l_col_rows[k]
        let vals_k = l_col_vals[k]
        for idx = 0; idx < rows_k.length(); idx = idx + 1 {
          let r = rows_k[idx]
          if touched_mark[r] != j {
            touched_mark[r] = j
            touched.push(r)
          }
          x[r] -= vals_k[idx] * xk
        }
      }
    }
    // 3. Partial pivoting over touched unpivoted rows
    let mut piv_r = -1
    let mut max_abs = 0.0
    for r in touched {
      if p_inv[r] < 0 {
        let av = x[r].abs()
        if av > max_abs {
          max_abs = av
          piv_r = r
        }
      }
    }
    if piv_r < 0 || max_abs <= 1.0e-30 {
      raise @numeric.SingularMatrix("sparse_lu: zero pivot at column \{j}")
    }
    perm[j] = piv_r
    p_inv[piv_r] = j
    let piv_val = x[piv_r]
    u_diag[j] = piv_val
    // 4. Split touched entries into U (pivoted rows < j) and L (unpivoted rows)
    let u_entries : Array[(Int, Double)] = []
    let cur_l_rows = l_col_rows[j]
    let cur_l_vals = l_col_vals[j]
    for r in touched {
      let v = x[r]
      x[r] = 0.0
      if r == piv_r {
        continue
      }
      if v == 0.0 {
        continue
      }
      let pr = p_inv[r]
      if pr >= 0 {
        u_entries.push((pr, v))
      } else {
        cur_l_rows.push(r)
        cur_l_vals.push(v / piv_val)
      }
    }
    u_entries.sort_by(fn(p1, p2) { p1.0 - p2.0 })
    let cur_u_rows = u_col_rows[j]
    let cur_u_vals = u_col_vals[j]
    for e in u_entries {
      cur_u_rows.push(e.0)
      cur_u_vals.push(e.1)
    }
  }
  // Pack L (remapped into pivoted row indices, sorted ascending) and U into CSC
  let l_indptr = Array::make(n + 1, 0)
  let l_indices : Array[Int] = []
  let l_values : Array[Double] = []
  let u_indptr = Array::make(n + 1, 0)
  let u_indices : Array[Int] = []
  let u_values : Array[Double] = []
  for j = 0; j < n; j = j + 1 {
    let l_pairs : Array[(Int, Double)] = []
    let rs = l_col_rows[j]
    let vs = l_col_vals[j]
    for idx = 0; idx < rs.length(); idx = idx + 1 {
      l_pairs.push((p_inv[rs[idx]], vs[idx]))
    }
    l_pairs.sort_by(fn(p1, p2) { p1.0 - p2.0 })
    for e in l_pairs {
      l_indices.push(e.0)
      l_values.push(e.1)
    }
    l_indptr[j + 1] = l_indices.length()
    let urs = u_col_rows[j]
    let uvs = u_col_vals[j]
    for idx = 0; idx < urs.length(); idx = idx + 1 {
      u_indices.push(urs[idx])
      u_values.push(uvs[idx])
    }
    u_indptr[j + 1] = u_indices.length()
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
  { n, perm, l, u, u_diag }
}

///|
/// Solve `A * x = b` using a precomputed `SparseLuFactor` (`P * A = L * U`).
pub fn SparseLuFactor::solve(
  self : SparseLuFactor,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = self.n
  if b.length() != n {
    raise @numeric.InvalidDimension("SparseLuFactor::solve: RHS length mismatch")
  }
  // y = P * b
  let y = Array::makei(n, fn(i) { b[self.perm[i]] })
  // Forward solve L * y = P * b (unit diagonal, strictly lower CSC)
  for j = 0; j < n; j = j + 1 {
    let yj = y[j]
    if yj != 0.0 {
      for p = self.l.indptr[j]; p < self.l.indptr[j + 1]; p = p + 1 {
        y[self.l.indices[p]] -= self.l.values[p] * yj
      }
    }
  }
  // Backward solve U * x = y (strictly upper CSC + u_diag)
  let x = y
  for j = n - 1; j >= 0; j = j - 1 {
    let xj = x[j] / self.u_diag[j]
    x[j] = xj
    if xj != 0.0 {
      for p = self.u.indptr[j]; p < self.u.indptr[j + 1]; p = p + 1 {
        x[self.u.indices[p]] -= self.u.values[p] * xj
      }
    }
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
  lt_indptr : FixedArray[Int]
  lt_indices : FixedArray[Int]
  lt_values : FixedArray[Double]
}

///|
/// Computes the zero-fill Incomplete Cholesky `IC(0)` preconditioner for SPD CSR matrix `a`.
/// Uses safe diagonal damping fallback if a non-M-matrix encounters a tiny pivot.
pub fn ic0(a : CsrMatrix) -> Ic0Preconditioner raise @numeric.NumericError {
  let n = a.rows
  if a.cols != n {
    raise @numeric.InvalidDimension("sparse::ic0: matrix must be square")
  }
  // Extract strictly lower entries + diagonal of A
  let l_indptr = FixedArray::make(n + 1, 0)
  let l_diag = FixedArray::make(n, 0.0)
  let mut lower_nnz = 0
  for i = 0; i < n; i = i + 1 {
    for p = a.indptr.unsafe_get(i); p < a.indptr.unsafe_get(i + 1); p = p + 1 {
      let c = a.indices.unsafe_get(p)
      if c < i {
        lower_nnz += 1
      } else if c == i {
        l_diag.unsafe_set(i, a.values.unsafe_get(p))
        break
      }
    }
    l_indptr.unsafe_set(i + 1, lower_nnz)
  }
  let l_indices = FixedArray::make(lower_nnz, 0)
  let l_values = FixedArray::make(lower_nnz, 0.0)
  let mut pos = 0
  for i = 0; i < n; i = i + 1 {
    for p = a.indptr.unsafe_get(i); p < a.indptr.unsafe_get(i + 1); p = p + 1 {
      let c = a.indices.unsafe_get(p)
      if c < i {
        l_indices.unsafe_set(pos, c)
        l_values.unsafe_set(pos, a.values.unsafe_get(p))
        pos += 1
      } else {
        break
      }
    }
  }
  // Row-by-row IC(0) factorization
  for i = 0; i < n; i = i + 1 {
    let i_start = l_indptr.unsafe_get(i)
    let i_end = l_indptr.unsafe_get(i + 1)
    let mut diag_val = l_diag.unsafe_get(i)
    let orig_diag = diag_val
    for p = i_start; p < i_end; p = p + 1 {
      let k = l_indices.unsafe_get(p)
      let mut s = l_values.unsafe_get(p)
      // Two-pointer dot product of row i (< k) and row k (< k)
      let mut pi = i_start
      let mut pk = l_indptr.unsafe_get(k)
      let k_end = l_indptr.unsafe_get(k + 1)
      while pi < p && pk < k_end {
        let ci = l_indices.unsafe_get(pi)
        let ck = l_indices.unsafe_get(pk)
        if ci == ck {
          s -= l_values.unsafe_get(pi) * l_values.unsafe_get(pk)
          pi += 1
          pk += 1
        } else if ci < ck {
          pi += 1
        } else {
          pk += 1
        }
      }
      let lik = s / l_diag.unsafe_get(k)
      l_values.unsafe_set(p, lik)
      diag_val -= lik * lik
    }
    let safe_diag = if diag_val > 1.0e-12 * @cmp.maximum(1.0, orig_diag.abs()) {
      diag_val.sqrt()
    } else {
      @cmp.maximum(1.0e-12, 0.1 * orig_diag.abs()).sqrt()
    }
    l_diag.unsafe_set(i, safe_diag)
  }
  // Build CSR of L^T (strictly upper) via 2-pass counting sort for O(nnz(L)) backward solve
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
    for p = l_indptr.unsafe_get(i); p < l_indptr.unsafe_get(i + 1); p = p + 1 {
      let col = l_indices.unsafe_get(p)
      let dst = cur.unsafe_get(col)
      cur.unsafe_set(col, dst + 1)
      lt_indices.unsafe_set(dst, i)
      lt_values.unsafe_set(dst, l_values.unsafe_get(p))
    }
  }
  { n, l_indptr, l_indices, l_values, l_diag, lt_indptr, lt_indices, lt_values }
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
  let y = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = r.unsafe_get(i)
    for p = self.l_indptr.unsafe_get(i); p < self.l_indptr.unsafe_get(i + 1); p = p + 1 {
      s -= self.l_values.unsafe_get(p) * y.unsafe_get(self.l_indices.unsafe_get(p))
    }
    y.unsafe_set(i, s / self.l_diag.unsafe_get(i))
  }
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y.unsafe_get(i)
    for p = self.lt_indptr.unsafe_get(i); p < self.lt_indptr.unsafe_get(i + 1); p = p + 1 {
      s -= self.lt_values.unsafe_get(p) * x.unsafe_get(self.lt_indices.unsafe_get(p))
    }
    x.unsafe_set(i, s / self.l_diag.unsafe_get(i))
  }
  x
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
  let x = match x0 {
    Some(v) => v.copy()
    None => Array::make(n, 0.0)
  }
  let ax = a.mat_vec(x)
  let r = Array::makei(n, fn(i) { b.unsafe_get(i) - ax.unsafe_get(i) })
  let b_norm = @cmp.maximum(1.0e-30, norm2(b))
  let mut r_norm = norm2(r)
  if r_norm <= tol * b_norm {
    return { x, residual_norm: r_norm, n_iter: 0, converged: true }
  }
  let mut z = precond.apply(r)
  let p = z.copy()
  let mut rz = dot(r, z)
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    let ap = a.mat_vec(p)
    let pap = dot(p, ap)
    if pap.abs() <= 1.0e-30 {
      return { x, residual_norm: r_norm, n_iter: iter, converged: false }
    }
    let alpha = rz / pap
    for i = 0; i < n; i = i + 1 {
      x.unsafe_set(i, x.unsafe_get(i) + alpha * p.unsafe_get(i))
      r.unsafe_set(i, r.unsafe_get(i) - alpha * ap.unsafe_get(i))
    }
    r_norm = norm2(r)
    if r_norm <= tol * b_norm {
      return { x, residual_norm: r_norm, n_iter: iter, converged: true }
    }
    z = precond.apply(r)
    let rz_new = dot(r, z)
    let beta = rz_new / rz
    for i = 0; i < n; i = i + 1 {
      p.unsafe_set(i, z.unsafe_get(i) + beta * p.unsafe_get(i))
    }
    rz = rz_new
  }
  { x, residual_norm: r_norm, n_iter: max_iter, converged: false }
}
