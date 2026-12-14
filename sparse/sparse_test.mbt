///|
test "COO/CSR/CSC conversions and CG, BiCGSTAB, GMRES solvers" {
  // 20x20 1D Poisson SPD matrix (diag=2, off=-1)
  let n = 20
  let coo = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 2.0)
    if i > 0 { coo.push(i, i - 1, -1.0) }
    if i < n - 1 { coo.push(i, i + 1, -1.0) }
  }
  let csr = coo.to_csr()
  let csc = coo.to_csc()
  let x_true = Array::makei(n, fn(i) { (i + 1).to_double() })
  let b = csr.mat_vec(x_true)
  assert_true(@numeric.all_close(csc.mat_vec(x_true), b, atol=1.0e-12))

  let res_cg = @sparse.cg(csr, b, tol=1.0e-11)
  assert_true(res_cg.converged)
  assert_true(@numeric.all_close(res_cg.x, x_true, rtol=1.0e-8, atol=1.0e-8))

  // Non-symmetric advection-diffusion matrix for BiCGSTAB and GMRES
  let coo_ns = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo_ns.push(i, i, 3.0)
    if i > 0 { coo_ns.push(i, i - 1, -1.4) }
    if i < n - 1 { coo_ns.push(i, i + 1, -0.6) }
  }
  let a_ns = coo_ns.to_csr()
  let b_ns = a_ns.mat_vec(x_true)
  let res_bi = @sparse.bicgstab(a_ns, b_ns, tol=1.0e-11)
  assert_true(res_bi.converged)
  assert_true(@numeric.all_close(res_bi.x, x_true, rtol=1.0e-8, atol=1.0e-8))

  let res_gm = @sparse.gmres(a_ns, b_ns, restart=10, tol=1.0e-11)
  assert_true(res_gm.converged)
  assert_true(@numeric.all_close(res_gm.x, x_true, rtol=1.0e-8, atol=1.0e-8))
}
