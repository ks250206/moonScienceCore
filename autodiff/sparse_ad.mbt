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
pub fn graph_color_columns(
  n_cols : Int,
  row_pattern : Array[Array[Int]],
) -> (Int, Array[Int]) raise @numeric.NumericError {
  if n_cols < 0 {
    raise @numeric.InvalidInput("graph_color_columns: n_cols must be >= 0")
  }
  // Build column adjacency list: c1 ~ c2 iff both appear in some row of row_pattern
  let adj : Array[Array[Int]] = Array::makei(n_cols, fn(_) { [] })
  for row in row_pattern {
    let k = row.length()
    for a = 0; a < k; a = a + 1 {
      let ca = row[a]
      if ca < 0 || ca >= n_cols {
        raise @numeric.OutOfRange("graph_color_columns: column index out of range")
      }
      for b = a + 1; b < k; b = b + 1 {
        let cb = row[b]
        if cb < 0 || cb >= n_cols {
          raise @numeric.OutOfRange("graph_color_columns: column index out of range")
        }
        adj[ca].push(cb)
        adj[cb].push(ca)
      }
    }
  }
  let colors = Array::make(n_cols, -1)
  let forbidden = Array::make(n_cols, -1)
  let mut max_color = 0
  for col = 0; col < n_cols; col = col + 1 {
    for nb in adj[col] {
      let c = colors[nb]
      if c >= 0 {
        forbidden[c] = col
      }
    }
    let mut picked = 0
    while picked < n_cols && forbidden[picked] == col {
      picked += 1
    }
    colors[col] = picked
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
  let coo = @sparse.CooMatrix::new(m, n)
  let mut f_val : Array[Double] = []
  let seed_v = Array::make(n, 0.0)

  for color = 0; color < n_colors; color = color + 1 {
    for j = 0; j < n; j = j + 1 {
      seed_v[j] = if colors[j] == color { 1.0 } else { 0.0 }
    }
    let (vals, ders) = jvp(f, x, seed_v)
    if vals.length() != m {
      raise @numeric.InvalidDimension("sparse_jacobian: output length does not match row_pattern")
    }
    if color == 0 {
      f_val = vals
    }
    for row = 0; row < m; row = row + 1 {
      for col in clean_pattern[row] {
        if colors[col] == color {
          coo.push(row, col, ders[row])
        }
      }
    }
  }
  if f_val.is_empty() {
    let dual_x = Array::makei(n, fn(i) { Dual::const_val(x[i]) })
    let res = f(dual_x)
    f_val = Array::makei(res.length(), fn(i) { res[i].val })
  }
  (f_val, coo.to_csr())
}
