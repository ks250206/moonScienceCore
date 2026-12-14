///|
test "jvp, vjp, graph coloring, and sparse_jacobian" {
  // Tridiagonal nonlinear map F_i(x) = x_i^2 - x_{i-1} * x_i + 2 * x_{i+1}
  let n = 12
  let f_dual = fn(x : Array[@autodiff.Dual]) -> Array[@autodiff.Dual] {
    Array::makei(n, fn(i) {
      let mut term = x[i] * x[i]
      if i > 0 {
        term = term - x[i - 1] * x[i]
      }
      if i + 1 < n {
        term = term + x[i + 1].scale(2.0)
      }
      term
    })
  }
  let x0 = Array::makei(n, fn(i) { (i + 1).to_double() * 0.3 })
  let pattern : Array[Array[Int]] = Array::makei(n, fn(i) {
    let row : Array[Int] = []
    if i > 0 { row.push(i - 1) }
    row.push(i)
    if i + 1 < n { row.push(i + 1) }
    row
  })
  // Tridiagonal graph coloring uses at most 3 colors (independent of n!)
  let (n_colors, _) = @autodiff.graph_color_columns(n, pattern)
  assert_eq(n_colors, 3)

  let (f_sp, j_csr) = @autodiff.sparse_jacobian(f_dual, x0, pattern)
  let (f_dn, j_dn) = @autodiff.forward_jacobian(f_dual, x0)
  for i = 0; i < n; i = i + 1 {
    assert_true((f_sp[i] - f_dn[i]).abs() < 1.0e-14)
  }
  let j_sp_dense = j_csr.to_dense()
  assert_true(j_sp_dense.sub(j_dn).frobenius_norm() < 1.0e-13)

  // Verify jvp and vjp consistency: w^T (J v) == (w^T J) v
  let v = Array::makei(n, fn(i) { (i % 3).to_double() - 1.0 })
  let w = Array::makei(n, fn(i) { (i + 2).to_double() * 0.25 })
  let (_, jv) = @autodiff.jvp(f_dual, x0, v)
  let f_tape = fn(tape : @autodiff.Tape, vars : Array[@autodiff.Var]) -> Array[@autodiff.Var] {
    Array::makei(n, fn(i) {
      let mut term = tape.mul(vars[i], vars[i])
      if i > 0 {
        term = tape.sub(term, tape.mul(vars[i - 1], vars[i]))
      }
      if i + 1 < n {
        term = tape.add(term, tape.scale(vars[i + 1], 2.0))
      }
      term
    })
  }
  let (_, wtj) = @autodiff.vjp(f_tape, x0, w)
  let mut lhs = 0.0
  let mut rhs = 0.0
  for i = 0; i < n; i = i + 1 {
    lhs += w[i] * jv[i]
    rhs += wtj[i] * v[i]
  }
  assert_true((lhs - rhs).abs() < 1.0e-12)
}
