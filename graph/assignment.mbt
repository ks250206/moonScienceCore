///|
/// Exact `O(n^3)` rectangular linear sum assignment solver (Jonker-Volgenant / Hungarian
/// shortest-augmenting-path algorithm), matching `scipy.optimize.linear_sum_assignment`.
/// Essential for crystal structure matching, atom-to-site assignment, and particle tracking.

///|
/// Result of optimal bipartite matching `linear_sum_assignment`.
#derive(Debug)
pub struct AssignmentResult {
  row_ind : Array[Int]
  col_ind : Array[Int]
  total_cost : Double
}

///|
/// Solves the rectangular linear sum assignment problem on an `nr x nc` cost matrix `cost`:
/// finds `k = min(nr, nc)` disjoint pairs `(row_ind[i], col_ind[i])` minimizing (or maximizing
/// when `maximize=true`) `sum_i cost[row_ind[i], col_ind[i]]`.
pub fn linear_sum_assignment(
  cost : @matrix.Matrix,
  maximize? : Bool = false,
) -> AssignmentResult raise @numeric.NumericError {
  let nr = cost.rows()
  let nc = cost.cols()
  if nr == 0 || nc == 0 {
    return { row_ind: [], col_ind: [], total_cost: 0.0 }
  }
  // Ensure n <= m by transposing if necessary, and pack contiguous signed costs into flat FixedArray
  let transposed = nr > nc
  let n = if transposed { nc } else { nr }
  let m = if transposed { nr } else { nc }
  let sign = if maximize { -1.0 } else { 1.0 }
  let c_flat = FixedArray::make(n * m, 0.0)
  if !transposed {
    let raw = cost.raw_data()
    let total = n * m
    for idx = 0; idx < total; idx = idx + 1 {
      let v = sign * raw.unsafe_get(idx)
      if !@numeric.is_finite(v) {
        raise @numeric.InvalidInput("linear_sum_assignment: cost matrix contains NaN or Inf")
      }
      c_flat.unsafe_set(idx, v)
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      let row_off = i * m
      for j = 0; j < m; j = j + 1 {
        let v = sign * cost.unsafe_get(j, i)
        if !@numeric.is_finite(v) {
          raise @numeric.InvalidInput("linear_sum_assignment: cost matrix contains NaN or Inf")
        }
        c_flat.unsafe_set(row_off + j, v)
      }
    }
  }

  // 1-indexed duals and matching arrays:
  // u[1..n], v[1..m], p[j] = row assigned to column j (1-based, 0 if unassigned)
  let u = FixedArray::make(n + 1, 0.0)
  let v = FixedArray::make(m + 1, 0.0)
  let p = FixedArray::make(m + 1, 0)
  let row_assigned = FixedArray::make(n + 1, 0)
  let inf = 1.0 / 0.0

  if n == m {
    // Jonker-Volgenant (1987) Column Reduction + Reduction Transfer + Augmenting Row Reduction
    let matches = FixedArray::make(n + 1, 0)
    for j = n; j >= 1; j = j - 1 {
      let col = j - 1
      let mut min_c = c_flat.unsafe_get(col)
      let mut i_min = 1
      for i = 2; i <= n; i = i + 1 {
        let val = c_flat.unsafe_get((i - 1) * m + col)
        if val < min_c {
          min_c = val
          i_min = i
        }
      }
      v.unsafe_set(j, min_c)
      let mc = matches.unsafe_get(i_min) + 1
      matches.unsafe_set(i_min, mc)
      if row_assigned.unsafe_get(i_min) == 0 {
        row_assigned.unsafe_set(i_min, j)
        p.unsafe_set(j, i_min)
      }
    }
    // Reduction transfer for uniquely matched rows
    if n > 1 {
      for i = 1; i <= n; i = i + 1 {
        if matches.unsafe_get(i) == 1 {
          let j1 = row_assigned.unsafe_get(i)
          let row_off = (i - 1) * m
          let mut min_val = inf
          for j = 1; j <= m; j = j + 1 {
            if j != j1 {
              let rc = c_flat.unsafe_get(row_off + j - 1) - v.unsafe_get(j)
              if rc < min_val {
                min_val = rc
              }
            }
          }
          v.unsafe_set(j1, v.unsafe_get(j1) - min_val)
        }
      }
    }
    // Augmenting row reduction (2 passes)
    let free_rows = FixedArray::make(n, 0)
    let mut num_free = 0
    for i = 1; i <= n; i = i + 1 {
      if row_assigned.unsafe_get(i) == 0 {
        free_rows.unsafe_set(num_free, i)
        num_free += 1
      }
    }
    if n > 1 && num_free > 0 {
      for _pass = 0; _pass < 2; _pass = _pass + 1 {
        let mut next_free = 0
        for fi = 0; fi < num_free; fi = fi + 1 {
          let mut cur_i = free_rows.unsafe_get(fi)
          let mut steps = 0
          let mut unassigned = true
          while steps < n {
            steps += 1
            let row_off = (cur_i - 1) * m
            let mut u1 = c_flat.unsafe_get(row_off) - v.unsafe_get(1)
            let mut j1 = 1
            let mut u2 = inf
            let mut j2 = 1
            for j = 2; j <= m; j = j + 1 {
              let rc = c_flat.unsafe_get(row_off + j - 1) - v.unsafe_get(j)
              if rc < u2 {
                if rc < u1 {
                  u2 = u1
                  j2 = j1
                  u1 = rc
                  j1 = j
                } else {
                  u2 = rc
                  j2 = j
                }
              }
            }
            let mut i0 = p.unsafe_get(j1)
            if u1 < u2 {
              v.unsafe_set(j1, v.unsafe_get(j1) - (u2 - u1))
            } else if i0 != 0 {
              // Tie between j1 and j2: prefer j2 if it is unassigned or try swapping
              j1 = j2
              i0 = p.unsafe_get(j2)
            }
            if i0 == 0 {
              p.unsafe_set(j1, cur_i)
              row_assigned.unsafe_set(cur_i, j1)
              unassigned = false
              break
            } else if u1 < u2 {
              p.unsafe_set(j1, cur_i)
              row_assigned.unsafe_set(cur_i, j1)
              row_assigned.unsafe_set(i0, 0)
              cur_i = i0
            } else {
              break
            }
          }
          if unassigned {
            free_rows.unsafe_set(next_free, cur_i)
            next_free += 1
          }
        }
        num_free = next_free
        if num_free == 0 {
          break
        }
      }
    }
    // Recover explicit row duals u[i] consistent with v[j] for shortest augmenting path
    for i = 1; i <= n; i = i + 1 {
      let j_asgn = row_assigned.unsafe_get(i)
      let row_off = (i - 1) * m
      if j_asgn != 0 {
        u.unsafe_set(i, c_flat.unsafe_get(row_off + j_asgn - 1) - v.unsafe_get(j_asgn))
      } else {
        let mut min_rc = c_flat.unsafe_get(row_off) - v.unsafe_get(1)
        for j = 2; j <= m; j = j + 1 {
          let rc = c_flat.unsafe_get(row_off + j - 1) - v.unsafe_get(j)
          if rc < min_rc {
            min_rc = rc
          }
        }
        u.unsafe_set(i, min_rc)
      }
    }
  } else {
    // Rectangular case (n < m): v[j] = 0 for all unmatched columns; row reduction + greedy match
    for i = 1; i <= n; i = i + 1 {
      let row_off = (i - 1) * m
      let mut min_c = c_flat.unsafe_get(row_off)
      let mut j_min = 1
      for j = 2; j <= m; j = j + 1 {
        let val = c_flat.unsafe_get(row_off + j - 1)
        if val < min_c || (val == min_c && p.unsafe_get(j) == 0 && p.unsafe_get(j_min) != 0) {
          min_c = val
          j_min = j
        }
      }
      u.unsafe_set(i, min_c)
      if p.unsafe_get(j_min) == 0 {
        p.unsafe_set(j_min, i)
        row_assigned.unsafe_set(i, j_min)
      }
    }
  }

  // Hoisted workspaces for shortest augmenting path (zero per-row allocations)
  let way = FixedArray::make(m + 1, 0)
  let minv = FixedArray::make(m + 1, inf)
  let used = FixedArray::make(m + 1, false)

  for i = 1; i <= n; i = i + 1 {
    if row_assigned.unsafe_get(i) != 0 {
      continue
    }
    p.unsafe_set(0, i)
    let mut j0 = 0
    for j = 0; j <= m; j = j + 1 {
      minv.unsafe_set(j, inf)
      used.unsafe_set(j, false)
    }
    while true {
      used.unsafe_set(j0, true)
      let i0 = p.unsafe_get(j0)
      let row_off = (i0 - 1) * m - 1
      let ui0 = u.unsafe_get(i0)
      let mut delta = inf
      let mut j1 = 0
      for j = 1; j <= m; j = j + 1 {
        if !used.unsafe_get(j) {
          let cur = c_flat.unsafe_get(row_off + j) - ui0 - v.unsafe_get(j)
          let mv = minv.unsafe_get(j)
          let nv = if cur < mv {
            minv.unsafe_set(j, cur)
            way.unsafe_set(j, j0)
            cur
          } else {
            mv
          }
          if nv < delta {
            delta = nv
            j1 = j
          }
        }
      }
      for j = 0; j <= m; j = j + 1 {
        if used.unsafe_get(j) {
          let pj = p.unsafe_get(j)
          u.unsafe_set(pj, u.unsafe_get(pj) + delta)
          v.unsafe_set(j, v.unsafe_get(j) - delta)
        } else {
          minv.unsafe_set(j, minv.unsafe_get(j) - delta)
        }
      }
      j0 = j1
      if p.unsafe_get(j0) == 0 {
        break
      }
    }
    while true {
      let j1 = way.unsafe_get(j0)
      let pj1 = p.unsafe_get(j1)
      p.unsafe_set(j0, pj1)
      row_assigned.unsafe_set(pj1, j0)
      j0 = j1
      if j0 == 0 {
        break
      }
    }
  }

  // Extract 0-based assignments sorted by row index
  let row_ind = Array::make(n, 0)
  let col_ind = Array::make(n, 0)
  let mut total_cost = 0.0
  if !transposed {
    for i = 0; i < n; i = i + 1 {
      let j = row_assigned.unsafe_get(i + 1) - 1
      row_ind.unsafe_set(i, i)
      col_ind.unsafe_set(i, j)
      total_cost += cost.unsafe_get(i, j)
    }
  } else {
    // Pairs are (orig_row = j, orig_col = i); sort by orig_row ascending
    let pairs : Array[(Int, Int)] = Array::makei(n, fn(i) {
      (row_assigned.unsafe_get(i + 1) - 1, i)
    })
    pairs.sort_by(fn(a, b) { a.0 - b.0 })
    for idx = 0; idx < n; idx = idx + 1 {
      let pr = pairs.unsafe_get(idx)
      row_ind.unsafe_set(idx, pr.0)
      col_ind.unsafe_set(idx, pr.1)
      total_cost += cost.unsafe_get(pr.0, pr.1)
    }
  }
  { row_ind, col_ind, total_cost }
}
