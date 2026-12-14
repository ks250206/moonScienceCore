///|
test "LU, solve, det, inv, and Cholesky" {
  let a = @matrix.Matrix::from_rows([
    [4.0, 2.0, 1.0],
    [2.0, 5.0, 3.0],
    [1.0, 3.0, 6.0],
  ])
  let b = [1.0, 2.0, 3.0]
  let x = @linalg.solve(a, b)
  assert_true(@numeric.all_close(a.mat_vec(x), b, rtol=1.0e-12, atol=1.0e-12))

  let a_inv = @linalg.inv(a)
  assert_true(
    a.mat_mul(a_inv).approx_eq(@matrix.Matrix::identity(3), atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(@linalg.det(a), 67.0, rtol=1.0e-12))

  let chol = @linalg.cholesky(a)
  assert_true(
    chol.l.mat_mul(chol.l.transpose()).approx_eq(a, rtol=1.0e-12, atol=1.0e-12),
  )
  let xc = @linalg.cholesky_solve(chol, b)
  assert_true(@numeric.all_close(xc, x, rtol=1.0e-12, atol=1.0e-12))
}

///|
test "QR, SVD, pseudoinverse, lstsq, and cond" {
  let a = @matrix.Matrix::from_rows([
    [1.0, 1.0],
    [1.0, 2.0],
    [1.0, 3.0],
    [1.0, 4.0],
  ])
  let qr_res = @linalg.qr(a)
  assert_true(qr_res.q.mat_mul(qr_res.r).approx_eq(a, rtol=1.0e-12, atol=1.0e-12))
  assert_true(
    qr_res.q
    .transpose()
    .mat_mul(qr_res.q)
    .approx_eq(@matrix.Matrix::identity(2), atol=1.0e-12),
  )

  let svd_res = @linalg.svd(a)
  let s_mat = @matrix.Matrix::diag(svd_res.s)
  let rec = svd_res.u.mat_mul(s_mat).mat_mul(svd_res.vt)
  assert_true(rec.approx_eq(a, rtol=1.0e-12, atol=1.0e-12))
  assert_true(svd_res.s[0] >= svd_res.s[1])

  // Linear fit y = 1 + 2*x via lstsq
  let y = [3.0, 5.0, 7.0, 9.0]
  let ls = @linalg.lstsq(a, y)
  assert_eq(ls.rank, 2)
  assert_true(@numeric.approx_eq(ls.x[0], 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(ls.x[1], 2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(ls.residual_norm, 0.0, atol=1.0e-12))

  // Wide matrix SVD and Moore-Penrose pinv: A * A^+ * A == A
  let w = a.transpose()
  let wp = @linalg.pinv(w)
  assert_true(w.mat_mul(wp).mat_mul(w).approx_eq(w, rtol=1.0e-11, atol=1.0e-11))
}

///|
test "Symmetric eigh and general complex eig_values" {
  let sym = @matrix.Matrix::from_rows([
    [3.0, 1.0, 0.0],
    [1.0, 3.0, 1.0],
    [0.0, 1.0, 3.0],
  ])
  let eig = @linalg.eigh(sym)
  // Exact eigenvalues: 3 - sqrt(2), 3, 3 + sqrt(2)
  assert_true(@numeric.approx_eq(eig.eigenvalues[0], 3.0 - @numeric.SQRT_2, rtol=1.0e-12))
  assert_true(@numeric.approx_eq(eig.eigenvalues[1], 3.0, rtol=1.0e-12))
  assert_true(@numeric.approx_eq(eig.eigenvalues[2], 3.0 + @numeric.SQRT_2, rtol=1.0e-12))
  let v = eig.eigenvectors
  assert_true(
    v.mat_mul(@matrix.Matrix::diag(eig.eigenvalues)).mat_mul(v.transpose()).approx_eq(
      sym,
      rtol=1.0e-12,
      atol=1.0e-12,
    ),
  )

  // Non-symmetric rotation+scaling matrix with complex conjugate eigenvalues 2 +/- 3i and real 5
  let nonsym = @matrix.Matrix::from_rows([
    [2.0, -3.0, 0.0],
    [3.0, 2.0, 0.0],
    [1.0, 0.0, 5.0],
  ])
  let evals = @linalg.eig_values(nonsym)
  assert_eq(evals.length(), 3)
  let mut found_real5 = false
  let mut found_pos = false
  let mut found_neg = false
  for ev in evals {
    if ev.approx_eq(@complex.Complex::from_real(5.0), atol=1.0e-10) {
      found_real5 = true
    } else if ev.approx_eq(@complex.Complex::new(2.0, 3.0), atol=1.0e-10) {
      found_pos = true
    } else if ev.approx_eq(@complex.Complex::new(2.0, -3.0), atol=1.0e-10) {
      found_neg = true
    }
  }
  assert_true(found_real5 && found_pos && found_neg)
}

///|
test "O(N) tridiagonal and symmetric pentadiagonal solvers" {
  // Pentadiagonal Whittaker matrix W + lambda * D2^T * D2 for n = 8
  let n = 8
  let d0 = [2.0, 6.0, 7.0, 7.0, 7.0, 7.0, 6.0, 2.0]
  let d1 = [-2.0, -4.0, -4.0, -4.0, -4.0, -4.0, -2.0]
  let d2 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  let rhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let x_fast = @linalg.solve_symmetric_pentadiagonal(d0, d1, d2, rhs)
  // Build dense matrix to compare
  let dense = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    dense.unsafe_set(i, i, d0[i])
    if i < n - 1 {
      dense.unsafe_set(i, i + 1, d1[i])
      dense.unsafe_set(i + 1, i, d1[i])
    }
    if i < n - 2 {
      dense.unsafe_set(i, i + 2, d2[i])
      dense.unsafe_set(i + 2, i, d2[i])
    }
  }
  let x_dense = @linalg.solve(dense, rhs)
  assert_true(@numeric.all_close(x_fast, x_dense, rtol=1.0e-11, atol=1.0e-11))
}
