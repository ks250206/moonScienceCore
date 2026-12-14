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
  // Ensure n_rows <= n_cols by transposing if necessary
  let transposed = nr > nc
  let n = if transposed { nc } else { nr }
  let m = if transposed { nr } else { nc }
  let sign = if maximize { -1.0 } else { 1.0 }
  let get_c = fn(i : Int, j : Int) -> Double {
    let v = if transposed {
      cost.unsafe_get(j, i)
    } else {
      cost.unsafe_get(i, j)
    }
    sign * v
  }
  // Verify finite entries
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < m; j = j + 1 {
      if !@numeric.is_finite(get_c(i, j)) {
        raise @numeric.InvalidInput("linear_sum_assignment: cost matrix contains NaN or Inf")
      }
    }
  }
  // 1-indexed Hungarian / Jonker-Volgenant shortest augmenting path (O(n^2 * m))
  let u = Array::make(n + 1, 0.0)
  let v = Array::make(m + 1, 0.0)
  let p = Array::make(m + 1, 0) // p[j] = row assigned to column j (1-based)
  let way = Array::make(m + 1, 0)
  let inf = 1.0 / 0.0

  for i = 1; i <= n; i = i + 1 {
    p[0] = i
    let mut j0 = 0
    let minv = Array::make(m + 1, inf)
    let used = Array::make(m + 1, false)
    while true {
      used[j0] = true
      let i0 = p[j0]
      let mut delta = inf
      let mut j1 = 0
      for j = 1; j <= m; j = j + 1 {
        if !used[j] {
          let cur = get_c(i0 - 1, j - 1) - u[i0] - v[j]
          if cur < minv[j] {
            minv[j] = cur
            way[j] = j0
          }
          if minv[j] < delta {
            delta = minv[j]
            j1 = j
          }
        }
      }
      for j = 0; j <= m; j = j + 1 {
        if used[j] {
          u[p[j]] = u[p[j]] + delta
          v[j] = v[j] - delta
        } else {
          minv[j] = minv[j] - delta
        }
      }
      j0 = j1
      if p[j0] == 0 {
        break
      }
    }
    while true {
      let j1 = way[j0]
      p[j0] = p[j1]
      j0 = j1
      if j0 == 0 {
        break
      }
    }
  }

  // Extract 0-based assignments sorted by row index
  let row_to_col = Array::make(n, -1)
  for j = 1; j <= m; j = j + 1 {
    if p[j] > 0 {
      row_to_col[p[j] - 1] = j - 1
    }
  }
  let row_ind : Array[Int] = []
  let col_ind : Array[Int] = []
  let mut total_cost = 0.0
  if !transposed {
    for i = 0; i < n; i = i + 1 {
      let j = row_to_col[i]
      row_ind.push(i)
      col_ind.push(j)
      total_cost += cost.unsafe_get(i, j)
    }
  } else {
    // Pairs are (orig_row = j, orig_col = i); sort by orig_row ascending
    let pairs : Array[(Int, Int)] = Array::makei(n, fn(i) { (row_to_col[i], i) })
    pairs.sort_by(fn(a, b) { a.0 - b.0 })
    for pr in pairs {
      row_ind.push(pr.0)
      col_ind.push(pr.1)
      total_cost += cost.unsafe_get(pr.0, pr.1)
    }
  }
  { row_ind, col_ind, total_cost }
}
