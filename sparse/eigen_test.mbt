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

///|
fn check_eigh_residuals_and_ortho(
  a : @sparse.CsrMatrix,
  res : @sparse.SparseEighResult,
  sigma : Double,
  expected_all : Array[Double],
  res_tol : Double,
) -> Unit raise {
  let n = a.rows
  let k = res.values.length()
  assert_true(res.converged)
  assert_eq(res.vectors.rows(), n)
  assert_eq(res.vectors.cols(), k)
  // Check |lambda - sigma| ascending order
  for j = 0; j + 1 < k; j = j + 1 {
    let d0 = (res.values[j] - sigma).abs()
    let d1 = (res.values[j + 1] - sigma).abs()
    assert_true(d0 <= d1 + 1.0e-10)
  }
  // Sort reference eigenvalues by |lambda - sigma| ascending
  let ref_vals = expected_all.copy()
  for i = 0; i < ref_vals.length(); i = i + 1 {
    for j = i + 1; j < ref_vals.length(); j = j + 1 {
      let di = (ref_vals[i] - sigma).abs()
      let dj = (ref_vals[j] - sigma).abs()
      if dj < di || (dj == di && ref_vals[j] < ref_vals[i]) {
        let tmp = ref_vals[i]
        ref_vals[i] = ref_vals[j]
        ref_vals[j] = tmp
      }
    }
  }
  for j = 0; j < k; j = j + 1 {
    assert_true((res.values[j] - ref_vals[j]).abs() < 1.0e-10)
  }
  // Check ||A v_j - lambda_j v_j||_2 < res_tol
  for j = 0; j < k; j = j + 1 {
    let v = Array::makei(n, fn(i) { res.vectors.unsafe_get(i, j) })
    let av = a.mat_vec(v)
    let lam = res.values[j]
    let mut r_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let diff = av[i] - lam * v[i]
      r_sq += diff * diff
    }
    assert_true(r_sq.sqrt() < res_tol)
  }
  // Check orthonormality V^T * V == I_k
  let vtv = res.vectors.transpose().mat_mul(res.vectors)
  assert_true(vtv.approx_eq(@matrix.Matrix::identity(k), atol=1.0e-10))
}

///|
test "sparse eigsh shift-invert interior eigenvalues on 1D Poisson" {
  let n = 60
  let coo = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 2.0)
    if i > 0 { coo.push(i, i - 1, -1.0) }
    if i + 1 < n { coo.push(i, i + 1, -1.0) }
  }
  let a = coo.to_csr()
  let dense_eig = @linalg.eigh(a.to_dense())
  let sigma = 1.75
  let res = @sparse.eigsh(a, 5, sigma~, tol=1.0e-11)
  check_eigh_residuals_and_ortho(a, res, sigma, dense_eig.eigenvalues, 1.0e-10)
}

///|
test "sparse eigsh shift-invert interior eigenvalues on 2D Poisson with degeneracies" {
  // 8x8 2D Dirichlet Laplacian (n = 64) has interior eigenvalues with multiplicity 2
  let nx = 8
  let ny = 8
  let n = nx * ny
  let coo = @sparse.CooMatrix::new(n, n)
  for iy = 0; iy < ny; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let idx = iy * nx + ix
      coo.push(idx, idx, 4.0)
      if ix > 0 { coo.push(idx, idx - 1, -1.0) }
      if ix + 1 < nx { coo.push(idx, idx + 1, -1.0) }
      if iy > 0 { coo.push(idx, idx - nx, -1.0) }
      if iy + 1 < ny { coo.push(idx, idx + nx, -1.0) }
    }
  }
  let a = coo.to_csr()
  let dense_eig = @linalg.eigh(a.to_dense())
  let sigma = 3.55
  let res = @sparse.eigsh(a, 6, sigma~, tol=1.0e-11)
  check_eigh_residuals_and_ortho(a, res, sigma, dense_eig.eigenvalues, 1.0e-10)
}

///|
test "sparse eigsh shift-invert on symmetric matrix with missing diagonal entries" {
  // Symmetric off-diagonal matrix (no diagonal entries stored in CSR!)
  let n = 50
  let coo = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    if i + 1 < n {
      let w = 1.0 + 0.05 * i.to_double()
      coo.push(i, i + 1, w)
      coo.push(i + 1, i, w)
    }
    if i + 3 < n {
      coo.push(i, i + 3, -0.4)
      coo.push(i + 3, i, -0.4)
    }
  }
  let a = coo.to_csr()
  let dense_eig = @linalg.eigh(a.to_dense())
  let sigma = 0.75
  let res = @sparse.eigsh(a, 4, sigma~, tol=1.0e-11)
  check_eigh_residuals_and_ortho(a, res, sigma, dense_eig.eigenvalues, 1.0e-10)

  // Also test small matrix (dense fallback path) for identical |lambda - sigma| ordering
  let ns = 16
  let coo_s = @sparse.CooMatrix::new(ns, ns)
  for i = 0; i < ns; i = i + 1 {
    if i + 1 < ns {
      coo_s.push(i, i + 1, 1.5)
      coo_s.push(i + 1, i, 1.5)
    }
  }
  let a_small = coo_s.to_csr()
  let dense_small = @linalg.eigh(a_small.to_dense())
  let sigma_s = 0.65
  let res_small = @sparse.eigsh(a_small, 4, sigma=sigma_s, tol=1.0e-11)
  check_eigh_residuals_and_ortho(
    a_small,
    res_small,
    sigma_s,
    dense_small.eigenvalues,
    1.0e-10,
  )
}
