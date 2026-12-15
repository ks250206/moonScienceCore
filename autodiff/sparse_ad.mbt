///|
/// Sparse and matrix-free automatic differentiation:
/// - `jvp`: Single-pass forward-mode Jacobian-vector product `(f(x), J(x) * v)`
/// - `vjp`: Single-pass reverse-mode vector-Jacobian product `(f(x), w^T * J(x))`
/// - `graph_color_columns`: Greedy distance-2 column coloring (Curtis-Powell-Reid)
/// - `sparse_jacobian`: Compressed sparse Jacobian evaluation in `n_colors` forward passes

///|
/// Forward-mode Jacobian-vector product returning `(f(x), J(x) * v)` in a single evaluation of `f`.
pub fn jvp(
  f : (Array[Dual]) -> Array[Dual],
  x : Array[Double],
  v : Array[Double],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n = x.length()
  if v.length() != n {
    raise @numeric.InvalidDimension("jvp: x and v must have equal length")
  }
  let dual_x = Array::makei(n, fn(i) { Dual::new(x[i], v[i]) })
  let res = f(dual_x)
  let m = res.length()
  let vals = Array::makei(m, fn(i) { res[i].val })
  let ders = Array::makei(m, fn(i) { res[i].der })
  (vals, ders)
}

///|
/// Reverse-mode vector-Jacobian product returning `(f(x), w^T * J(x))` in a single reverse sweep.
pub fn vjp(
  f : (Tape, Array[Var]) -> Array[Var],
  x : Array[Double],
  w : Array[Double],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let tape = Tape::new()
  let n = x.length()
  let vars = Array::makei(n, fn(i) { tape.variable(x[i]) })
  let outs = f(tape, vars)
  let m = outs.length()
  if w.length() != m {
    raise @numeric.InvalidDimension("vjp: w length must match output length")
  }
  let vals = Array::makei(m, fn(i) { outs[i].val })
  if m == 0 {
    return (vals, Array::make(n, 0.0))
  }
  // Form scalar objective s = sum_i w[i] * outs[i] and backpropagate once
  let mut acc = tape.scale(outs[0], w[0])
  for i = 1; i < m; i = i + 1 {
    if w[i] != 0.0 {
      acc = tape.add(acc, tape.scale(outs[i], w[i]))
    }
  }
  let grads_all = tape.backward(acc)
  let vjp_out = Array::makei(n, fn(i) { grads_all[vars[i].id] })
  (vals, vjp_out)
}

///|
/// Greedy distance-2 column graph coloring (Curtis-Powell-Reid) for sparse Jacobian compression.
/// Two columns `c1` and `c2` conflict if they share at least one row in `row_pattern`.
/// Returns `(n_colors, colors)` where `colors[j]` in `0 .. n_colors - 1` is the color of column `j`.
/// Uses two-hop bipartite traversal (`col_to_rows` + `row_pattern`) with timestamped `forbidden`
/// marks to avoid materializing `O(M * k^2)` conflict edges.
pub fn graph_color_columns(
  n_cols : Int,
  row_pattern : Array[Array[Int]],
) -> (Int, Array[Int]) raise @numeric.NumericError {
  if n_cols < 0 {
    raise @numeric.InvalidInput("graph_color_columns: n_cols must be >= 0")
  }
  let m = row_pattern.length()
  let col_to_rows : Array[Array[Int]] = Array::makei(n_cols, fn(_) { [] })
  for r = 0; r < m; r = r + 1 {
    let row = row_pattern.unsafe_get(r)
    let k = row.length()
    for a = 0; a < k; a = a + 1 {
      let ca = row.unsafe_get(a)
      if ca < 0 || ca >= n_cols {
        raise @numeric.OutOfRange("graph_color_columns: column index out of range")
      }
      col_to_rows.unsafe_get(ca).push(r)
    }
  }
  let colors = Array::make(n_cols, -1)
  let forbidden = FixedArray::make(n_cols, -1)
  let mut max_color = 0
  for col = 0; col < n_cols; col = col + 1 {
    let rows = col_to_rows.unsafe_get(col)
    let nr = rows.length()
    for ri = 0; ri < nr; ri = ri + 1 {
      let row = row_pattern.unsafe_get(rows.unsafe_get(ri))
      let k = row.length()
      for a = 0; a < k; a = a + 1 {
        let nb = row.unsafe_get(a)
        let c = colors.unsafe_get(nb)
        if c >= 0 {
          forbidden.unsafe_set(c, col)
        }
      }
    }
    let mut picked = 0
    while picked < n_cols && forbidden.unsafe_get(picked) == col {
      picked += 1
    }
    colors.unsafe_set(col, picked)
    if picked + 1 > max_color {
      max_color = picked + 1
    }
  }
  (max_color, colors)
}

///|
/// Computes the exact sparse Jacobian `J(x)` as a `@sparse.CsrMatrix` using compressed forward-mode
/// automatic differentiation with distance-2 column coloring (`row_pattern[i]` lists the nonzero
/// column indices in row `i`). Evaluates `f` only `n_colors` times instead of `x.length()` times!
pub fn sparse_jacobian(
  f : (Array[Dual]) -> Array[Dual],
  x : Array[Double],
  row_pattern : Array[Array[Int]],
) -> (Array[Double], @sparse.CsrMatrix) raise @numeric.NumericError {
  let n = x.length()
  let m = row_pattern.length()
  if m == 0 || n == 0 {
    raise @numeric.InvalidDimension("sparse_jacobian: empty dimensions")
  }
  // Deduplicate columns per row so duplicate pattern entries are never double-counted in CSR
  let clean_pattern : Array[Array[Int]] = Array::makei(m, fn(r) {
    let raw_row = row_pattern[r].copy()
    raw_row.sort()
    let dedup : Array[Int] = []
    for c in raw_row {
      if dedup.is_empty() || dedup[dedup.length() - 1] != c {
        dedup.push(c)
      }
    }
    dedup
  })
  let (n_colors, colors) = graph_color_columns(n, clean_pattern)
  // Bucket columns and (row, col) nonzero entries by color once for O(nnz) scatter
  let color_cols : Array[Array[Int]] = Array::makei(n_colors, fn(_) { [] })
  for j = 0; j < n; j = j + 1 {
    color_cols.unsafe_get(colors.unsafe_get(j)).push(j)
  }
  let color_rows : Array[Array[Int]] = Array::makei(n_colors, fn(_) { [] })
  let color_entry_cols : Array[Array[Int]] = Array::makei(n_colors, fn(_) { [] })
  for row = 0; row < m; row = row + 1 {
    let cols_r = clean_pattern.unsafe_get(row)
    for k = 0; k < cols_r.length(); k = k + 1 {
      let col = cols_r.unsafe_get(k)
      let c = colors.unsafe_get(col)
      color_rows.unsafe_get(c).push(row)
      color_entry_cols.unsafe_get(c).push(col)
    }
  }
  let coo = @sparse.CooMatrix::new(m, n)
  let mut f_val : Array[Double] = []
  let dual_x = Array::makei(n, fn(i) { Dual::const_val(x[i]) })

  for color = 0; color < n_colors; color = color + 1 {
    let cols_c = color_cols.unsafe_get(color)
    for k = 0; k < cols_c.length(); k = k + 1 {
      let j = cols_c.unsafe_get(k)
      dual_x.unsafe_set(j, Dual::var_val(x.unsafe_get(j)))
    }
    let res = f(dual_x)
    for k = 0; k < cols_c.length(); k = k + 1 {
      let j = cols_c.unsafe_get(k)
      dual_x.unsafe_set(j, Dual::const_val(x.unsafe_get(j)))
    }
    if res.length() != m {
      raise @numeric.InvalidDimension("sparse_jacobian: output length does not match row_pattern")
    }
    if color == 0 {
      f_val = Array::makei(m, fn(i) { res.unsafe_get(i).val })
    }
    let r_bucket = color_rows.unsafe_get(color)
    let c_bucket = color_entry_cols.unsafe_get(color)
    let nb = r_bucket.length()
    for k = 0; k < nb; k = k + 1 {
      let row = r_bucket.unsafe_get(k)
      let col = c_bucket.unsafe_get(k)
      coo.push(row, col, res.unsafe_get(row).der)
    }
  }
  if f_val.is_empty() {
    let res = f(dual_x)
    f_val = Array::makei(res.length(), fn(i) { res[i].val })
  }
  (f_val, coo.to_csr())
}
