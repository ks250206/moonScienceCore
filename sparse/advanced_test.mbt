///|
test "sparse: transpose, add_scaled, SpGEMM mat_mul, and ILU(0)-BiCGSTAB" {
  let n = 30
  let coo = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 4.0)
    if i > 0 { coo.push(i, i - 1, -2.5) }
    if i < n - 1 { coo.push(i, i + 1, -0.5) }
    if i + 3 < n { coo.push(i, i + 3, -0.2) }
  }
  let a = coo.to_csr()
  let at = a.transpose()
  assert_true(at.to_dense().approx_eq(a.to_dense().transpose(), atol=1.0e-12))

  // SpGEMM A * A^T matches dense multiplication
  let aat = a.mat_mul(at)
  assert_true(
    aat.to_dense().approx_eq(a.to_dense().mat_mul(at.to_dense()), atol=1.0e-11),
  )

  // Sparse linear combination 2*A - A == A
  let diff = a.add_scaled(a, alpha=2.0, beta=-1.0)
  assert_true(diff.to_dense().approx_eq(a.to_dense(), atol=1.0e-12))

  // ILU(0)-preconditioned BiCGSTAB converges rapidly on non-symmetric system
  let x_true = Array::makei(n, fn(i) { (i + 1).to_double() * 0.1 })
  let b = a.mat_vec(x_true)
  let res = @sparse.bicgstab_ilu(a, b, tol=1.0e-11)
  assert_true(res.converged)
  assert_true(res.n_iter < 20)
  assert_true(@numeric.all_close(res.x, x_true, rtol=1.0e-9, atol=1.0e-9))
}
