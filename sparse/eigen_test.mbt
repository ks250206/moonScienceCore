///|
test "sparse eigsh on 1D Laplacian (largest, smallest, shift-invert) and svds" {
  // 1D Dirichlet Laplacian on n = 60 interior points:
  // Exact eigenvalues: lambda_m = 2 - 2 * cos(m * pi / (n + 1)), m = 1..n
  let n = 60
  let coo = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 2.0)
    if i > 0 { coo.push(i, i - 1, -1.0) }
    if i + 1 < n { coo.push(i, i + 1, -1.0) }
  }
  let a = coo.to_csr()
  let pi = @numeric.PI
  let np1 = (n + 1).to_double()

  // Largest 3 eigenvalues
  let res_la = @sparse.eigsh(a, 3, which=@sparse.EigenWhich::LargestAlgebraic, tol=1.0e-10)
  assert_true(res_la.converged)
  let exp_top1 = 2.0 - 2.0 * @math.cos(n.to_double() * pi / np1)
  let exp_top2 = 2.0 - 2.0 * @math.cos((n - 1).to_double() * pi / np1)
  assert_true((res_la.values[2] - exp_top1).abs() < 1.0e-8)
  assert_true((res_la.values[1] - exp_top2).abs() < 1.0e-8)

  // Smallest 3 eigenvalues via shift-invert around sigma = 0.0
  let res_si = @sparse.eigsh(a, 3, sigma=0.0, tol=1.0e-10)
  assert_true(res_si.converged)
  for m = 1; m <= 3; m = m + 1 {
    let expected = 2.0 - 2.0 * @math.cos(m.to_double() * pi / np1)
    assert_true((res_si.values[m - 1] - expected).abs() < 1.0e-8)
  }

  // Sparse SVD on 60x45 sparse rectangular matrix
  let coo_r = @sparse.CooMatrix::new(60, 45)
  for i = 0; i < 45; i = i + 1 {
    coo_r.push(i, i, (i + 1).to_double() * 0.5)
    if i + 1 < 45 {
      coo_r.push(i + 1, i, 0.25)
    }
    if i + 15 < 60 {
      coo_r.push(i + 15, i, -0.3)
    }
  }
  let ar = coo_r.to_csr()
  let sv = @sparse.svds(ar, 3, tol=1.0e-9)
  assert_true(sv.converged)
  let dense_sv = @linalg.svd(ar.to_dense())
  for i = 0; i < 3; i = i + 1 {
    assert_true((sv.s[i] - dense_sv.s[i]).abs() < 1.0e-7)
  }
}
