///|
/// Lawson-Hanson Active-Set Non-Negative Least Squares (NNLS):
/// solves `min_{x} ||A * x - b||_2` subject to `x[j] >= 0` for all `j not in free_cols`.
/// Supports optional unconstrained variables `free_cols` (e.g. `free_cols=[0]` for EIS DRT R_inf).
/// Scale-invariant via column and RHS equilibration, with SVD fallback for ill-conditioned
/// passive subproblems and anti-cycling protection.

///|
/// Result of Non-Negative Least Squares (`nnls`).
#derive(Debug)
pub struct NnlsResult {
  x : Array[Double]
  residual_norm : Double
  n_iter : Int
  converged : Bool
}

///|
/// Solves a small symmetric positive-definite system `M * z = rhs` (size `k x k`)
/// via in-place Cholesky decomposition into preallocated buffers `(l, y, z)` with scale-relative pivot test.
fn nnls_solve_spd_into(
  m_in : FixedArray[Double],
  rhs : FixedArray[Double],
  k : Int,
  l : FixedArray[Double],
  y : FixedArray[Double],
  z : FixedArray[Double],
) -> Bool {
  if k == 0 {
    return true
  }
  let mut max_diag = 0.0
  for i = 0; i < k; i = i + 1 {
    let d = m_in.unsafe_get(i * k + i)
    if d > max_diag {
      max_diag = d
    }
  }
  if max_diag <= 0.0 || !@numeric.is_finite(max_diag) {
    return false
  }
  let piv_floor = @cmp.maximum(1.0e-12 * max_diag, 1.0e-300)
  for i = 0; i < k; i = i + 1 {
    let ri = i * k
    for j = 0; j <= i; j = j + 1 {
      let rj = j * k
      let mut s = m_in.unsafe_get(ri + j)
      for p = 0; p < j; p = p + 1 {
        s -= l.unsafe_get(ri + p) * l.unsafe_get(rj + p)
      }
      if i == j {
        if s <= piv_floor || !@numeric.is_finite(s) {
          return false
        }
        l.unsafe_set(ri + i, s.sqrt())
      } else {
        l.unsafe_set(ri + j, s / l.unsafe_get(rj + j))
      }
    }
  }
  for i = 0; i < k; i = i + 1 {
    let ri = i * k
    let mut s = rhs.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      s -= l.unsafe_get(ri + j) * y.unsafe_get(j)
    }
    y.unsafe_set(i, s / l.unsafe_get(ri + i))
  }
  for i = k - 1; i >= 0; i = i - 1 {
    let mut s = y.unsafe_get(i)
    for j = i + 1; j < k; j = j + 1 {
      s -= l.unsafe_get(j * k + i) * z.unsafe_get(j)
    }
    z.unsafe_set(i, s / l.unsafe_get(i * k + i))
  }
  true
}

///|
/// Fallback direct solver for ill-conditioned passive subproblems `A_hat[:, pidx] * z ≈ b_hat`
/// via SVD least squares (avoids squaring condition number in `A^T A`).
fn nnls_solve_sub_svd(
  a_hat : FixedArray[Double],
  b_hat : Array[Double],
  rows : Int,
  cols : Int,
  pidx : Array[Int],
) -> FixedArray[Double]? {
  let k = pidx.length()
  if k == 0 {
    return Some(FixedArray::make(0, 0.0))
  }
  try {
    let sub = @matrix.Matrix::zeros(rows, k)
    let sraw = sub.raw_data()
    for r = 0; r < rows; r = r + 1 {
      let roff = r * cols
      let soff = r * k
      for j = 0; j < k; j = j + 1 {
        sraw.unsafe_set(soff + j, a_hat.unsafe_get(roff + pidx[j]))
      }
    }
    let sol = @linalg.lstsq(sub, b_hat)
    let out = FixedArray::make(k, 0.0)
    for j = 0; j < k; j = j + 1 {
      let v = sol.x[j]
      if !@numeric.is_finite(v) {
        return None
      }
      out.unsafe_set(j, v)
    }
    Some(out)
  } catch {
    _ => None
  }
}

///|
/// Solves `min ||A * x - b||_2` subject to `x[j] >= 0` for all columns not listed in `free_cols`.
/// Equilibrates column norms and RHS norm so tolerances are completely scale-invariant.
pub fn nnls(
  a : @matrix.Matrix,
  b : Array[Double],
  free_cols? : Array[Int] = [],
  tol? : Double = 1.0e-10,
  max_iter? : Int = 0,
) -> NnlsResult raise @numeric.NumericError {
  let rows = a.rows()
  let cols = a.cols()
  if b.length() != rows {
    raise @numeric.InvalidDimension(
      "nnls: A has \{rows} rows but b has length \{b.length()}",
    )
  }
  if cols == 0 {
    let mut bn = 0.0
    for v in b {
      bn += v * v
    }
    return { x: [], residual_norm: bn.sqrt(), n_iter: 0, converged: true }
  }
  let is_free = FixedArray::make(cols, false)
  for fc in free_cols {
    if fc < 0 || fc >= cols {
      raise @numeric.InvalidInput("nnls: free column index \{fc} out of range")
    }
    is_free.unsafe_set(fc, true)
  }

  let a_raw = a.raw_data()
  // Equilibrate b and every non-zero column of A to unit 2-norm for complete scale invariance
  let mut b_sq = 0.0
  for r = 0; r < rows; r = r + 1 {
    let br = b.unsafe_get(r)
    if !@numeric.is_finite(br) {
      raise @numeric.InvalidInput("nnls: b contains NaN or Inf")
    }
    b_sq += br * br
  }
  let b_norm = b_sq.sqrt()
  if b_norm == 0.0 {
    return {
      x: Array::make(cols, 0.0),
      residual_norm: 0.0,
      n_iter: 0,
      converged: true,
    }
  }
  let b_hat = Array::makei(rows, fn(r) { b.unsafe_get(r) / b_norm })
  let col_norms = FixedArray::make(cols, 0.0)
  for j = 0; j < cols; j = j + 1 {
    let mut csq = 0.0
    for r = 0; r < rows; r = r + 1 {
      let v = a_raw.unsafe_get(r * cols + j)
      if !@numeric.is_finite(v) {
        raise @numeric.InvalidInput("nnls: A contains NaN or Inf")
      }
      csq += v * v
    }
    col_norms.unsafe_set(j, csq.sqrt())
  }
  let a_hat = FixedArray::make(rows * cols, 0.0)
  for j = 0; j < cols; j = j + 1 {
    let cn = col_norms.unsafe_get(j)
    if cn > 0.0 {
      let inv_cn = 1.0 / cn
      for r = 0; r < rows; r = r + 1 {
        a_hat.unsafe_set(r * cols + j, a_raw.unsafe_get(r * cols + j) * inv_cn)
      }
    }
  }

  // Precompute normalized H = A_hat^T A_hat (unit diagonal on active cols) and g0 = A_hat^T b_hat
  let h = FixedArray::make(cols * cols, 0.0)
  let g0 = FixedArray::make(cols, 0.0)
  for r = 0; r < rows; r = r + 1 {
    let br = b_hat.unsafe_get(r)
    let roff = r * cols
    for j = 0; j < cols; j = j + 1 {
      let arj = a_hat.unsafe_get(roff + j)
      if arj == 0.0 {
        continue
      }
      g0.unsafe_set(j, g0.unsafe_get(j) + arj * br)
      let hrow = j * cols
      for k = j; k < cols; k = k + 1 {
        let ark = a_hat.unsafe_get(roff + k)
        if ark != 0.0 {
          h.unsafe_set(hrow + k, h.unsafe_get(hrow + k) + arj * ark)
        }
      }
    }
  }
  for j = 0; j < cols; j = j + 1 {
    for k = 0; k < j; k = k + 1 {
      h.unsafe_set(j * cols + k, h.unsafe_get(k * cols + j))
    }
  }

  // Because ||A_hat[:,j]||_2 = 1 and ||b_hat||_2 = 1, |g0[j]| <= 1, so g_tol = tol is exact & scale-invariant
  let g_tol = tol
  let limit = if max_iter > 0 { max_iter } else { @cmp.maximum(30, 5 * cols) }

  // Reusable Cholesky & passive-set buffers allocated once
  let m_sub = FixedArray::make(cols * cols, 0.0)
  let r_sub = FixedArray::make(cols, 0.0)
  let l_buf = FixedArray::make(cols * cols, 0.0)
  let y_buf = FixedArray::make(cols, 0.0)
  let z_sub = FixedArray::make(cols, 0.0)
  let pidx : Array[Int] = Array(capacity=cols)

  let solve_passive_into = fn(p : Array[Int]) -> Bool {
    let k = p.length()
    for ii = 0; ii < k; ii = ii + 1 {
      let ci = p[ii]
      r_sub.unsafe_set(ii, g0.unsafe_get(ci))
      let ci_off = ci * cols
      let ii_off = ii * k
      for jj = 0; jj <= ii; jj = jj + 1 {
        let v = h.unsafe_get(ci_off + p[jj])
        m_sub.unsafe_set(ii_off + jj, v)
        m_sub.unsafe_set(jj * k + ii, v)
      }
    }
    if nnls_solve_spd_into(m_sub, r_sub, k, l_buf, y_buf, z_sub) {
      true
    } else {
      match nnls_solve_sub_svd(a_hat, b_hat, rows, cols, p) {
        Some(v) => {
          for ii = 0; ii < k; ii = ii + 1 {
            z_sub.unsafe_set(ii, v.unsafe_get(ii))
          }
          true
        }
        None => false
      }
    }
  }

  // Passive set P: non-zero free columns start passive and remain passive permanently
  let passive = FixedArray::make(cols, false)
  let blocked = FixedArray::make(cols, false)
  let x = FixedArray::make(cols, 0.0)
  let mut n_free = 0
  for j = 0; j < cols; j = j + 1 {
    if is_free.unsafe_get(j) && col_norms.unsafe_get(j) > 0.0 {
      passive.unsafe_set(j, true)
      pidx.push(j)
      n_free += 1
    }
  }

  // Solve initial unconstrained subproblem on free columns if any
  if n_free > 0 {
    if solve_passive_into(pidx) {
      for ii = 0; ii < n_free; ii = ii + 1 {
        x.unsafe_set(pidx[ii], z_sub.unsafe_get(ii))
      }
    }
  }

  let mut iter = 0
  let mut converged = false

  while iter < limit {
    // Dual gradient w = A_hat^T (b_hat - A_hat x) = g0 - H * x summing ONLY over passive columns O(cols * k)
    let k_cur = pidx.length()
    let mut best_col = -1
    let mut best_w = g_tol
    for j = 0; j < cols; j = j + 1 {
      if passive.unsafe_get(j) ||
        blocked.unsafe_get(j) ||
        col_norms.unsafe_get(j) == 0.0 {
        continue
      }
      let hrow = j * cols
      let mut hx = 0.0
      for pp = 0; pp < k_cur; pp = pp + 1 {
        let col_p = pidx[pp]
        hx += h.unsafe_get(hrow + col_p) * x.unsafe_get(col_p)
      }
      let wj = g0.unsafe_get(j) - hx
      if wj > best_w {
        best_w = wj
        best_col = j
      }
    }
    if best_col < 0 {
      converged = true
      break
    }
    passive.unsafe_set(best_col, true)
    pidx.push(best_col)
    iter += 1

    // Inner loop: solve passive subproblem and enforce x[j] >= 0 for non-free variables
    let mut inner_guard = 0
    let mut made_progress = false
    while inner_guard < cols + 5 {
      inner_guard += 1
      let k = pidx.length()
      if !solve_passive_into(pidx) {
        passive.unsafe_set(best_col, false)
        blocked.unsafe_set(best_col, true)
        // Rebuild pidx without best_col
        pidx.clear()
        for j = 0; j < cols; j = j + 1 {
          if passive.unsafe_get(j) {
            pidx.push(j)
          }
        }
        break
      }
      let mut all_feasible = true
      let mut new_col_nonpos = false
      for ii = 0; ii < k; ii = ii + 1 {
        let ci = pidx[ii]
        if !is_free.unsafe_get(ci) && z_sub.unsafe_get(ii) <= 0.0 {
          all_feasible = false
          if ci == best_col {
            new_col_nonpos = true
          }
        }
      }
      if all_feasible {
        for ii = 0; ii < k; ii = ii + 1 {
          x.unsafe_set(pidx[ii], z_sub.unsafe_get(ii))
        }
        made_progress = true
        break
      }
      if new_col_nonpos && inner_guard == 1 {
        // Newly added column immediately wants <= 0: reject & block to prevent cycling
        passive.unsafe_set(best_col, false)
        blocked.unsafe_set(best_col, true)
        ignore(pidx.pop())
        break
      }
      // Step along x -> z_sub to the first boundary hit
      let mut alpha = 2.0
      let mut drop_idx = -1
      for ii = 0; ii < k; ii = ii + 1 {
        let ci = pidx[ii]
        if !is_free.unsafe_get(ci) {
          let zi = z_sub.unsafe_get(ii)
          if zi <= 0.0 {
            let xi = x.unsafe_get(ci)
            let denom = xi - zi
            if denom > 0.0 {
              let ratio = xi / denom
              if ratio < alpha {
                alpha = ratio
                drop_idx = ci
              }
            }
          }
        }
      }
      if alpha > 1.0 {
        alpha = 1.0
      }
      let mut max_x = 0.0
      for ii = 0; ii < k; ii = ii + 1 {
        let ax = z_sub.unsafe_get(ii).abs()
        if ax > max_x {
          max_x = ax
        }
      }
      let zero_cut = 1.0e-14 * @cmp.maximum(1.0, max_x)
      for ii = 0; ii < k; ii = ii + 1 {
        let ci = pidx[ii]
        let updated = x.unsafe_get(ci) +
          alpha * (z_sub.unsafe_get(ii) - x.unsafe_get(ci))
        if !is_free.unsafe_get(ci) && (ci == drop_idx || updated <= zero_cut) {
          x.unsafe_set(ci, 0.0)
          passive.unsafe_set(ci, false)
        } else {
          x.unsafe_set(ci, updated)
        }
      }
      pidx.clear()
      for j = 0; j < cols; j = j + 1 {
        if passive.unsafe_get(j) {
          pidx.push(j)
        }
      }
      made_progress = true
    }
    if made_progress {
      for j = 0; j < cols; j = j + 1 {
        blocked.unsafe_set(j, false)
      }
    }
  }

  // Unscale x_out[j] = x[j] * b_norm / col_norms[j]
  let x_out = Array::makei(cols, fn(j) {
    let cn = col_norms.unsafe_get(j)
    if cn > 0.0 {
      x.unsafe_get(j) * b_norm / cn
    } else {
      0.0
    }
  })
  let mut rsq = 0.0
  for r = 0; r < rows; r = r + 1 {
    let roff = r * cols
    let mut ax = 0.0
    for j = 0; j < cols; j = j + 1 {
      ax += a_raw.unsafe_get(roff + j) * x_out.unsafe_get(j)
    }
    let d = ax - b.unsafe_get(r)
    rsq += d * d
  }
  { x: x_out, residual_norm: rsq.sqrt(), n_iter: iter, converged }
}
