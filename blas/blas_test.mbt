///|
test "blas: mat_mul, dgemm, solve, cholesky, qr, eigh, svd parity with pure linalg" {
  let a = @matrix.Matrix::from_fn(8, 6, fn(i, j) {
    1.0 / (i + j + 1).to_double() + (if i == j { 2.0 } else { 0.0 })
  })
  let b = @matrix.Matrix::from_fn(6, 5, fn(i, j) {
    ((i * 3 + j * 7) % 11).to_double() * 0.25 - 1.0
  })

  // mat_mul matches Pure MoonBit
  let c_blas = @blas.mat_mul(a, b)
  let c_pure = a.mat_mul(b)
  assert_true(c_blas.approx_eq(c_pure, rtol=1.0e-12, atol=1.0e-12))

  // in-place dgemm: C = 2*A*B + 0.5*C0
  let c_acc = @matrix.Matrix::from_fn(8, 5, fn(i, j) { (i + j).to_double() * 0.1 })
  let c_ref = c_acc.copy()
  @blas.dgemm(2.0, a, b, 0.5, c_acc)
  for i = 0; i < 8; i = i + 1 {
    for j = 0; j < 5; j = j + 1 {
      let expected = 2.0 * c_pure.get(i, j) + 0.5 * c_ref.get(i, j)
      assert_true(@numeric.approx_eq(c_acc.get(i, j), expected, rtol=1.0e-12, atol=1.0e-12))
    }
  }

  // solve
  let sq = @matrix.Matrix::from_fn(10, 10, fn(i, j) {
    if i == j { 8.0 } else { 1.0 / ((i - j).abs() + 1).to_double() }
  })
  let rhs = Array::makei(10, fn(i) { (i + 1).to_double() * 0.3 })
  let x_blas = @blas.solve(sq, rhs)
  let x_pure = @linalg.solve(sq, rhs)
  for i = 0; i < 10; i = i + 1 {
    assert_true(@numeric.approx_eq(x_blas[i], x_pure[i], rtol=1.0e-11, atol=1.0e-11))
  }

  // cholesky: L * L^T == sq
  let chol = @blas.cholesky(sq)
  let recon_chol = chol.l.mat_mul(chol.l.transpose())
  assert_true(recon_chol.approx_eq(sq, rtol=1.0e-11, atol=1.0e-11))

  // qr: Q * R == a, Q^T * Q == I
  let qr_res = @blas.qr(a)
  let recon_qr = qr_res.q.mat_mul(qr_res.r)
  assert_true(recon_qr.approx_eq(a, rtol=1.0e-11, atol=1.0e-11))
  let qtq = qr_res.q.transpose().mat_mul(qr_res.q)
  assert_true(
    qtq.approx_eq(@matrix.Matrix::identity(6), rtol=1.0e-11, atol=1.0e-11),
  )

  // eigh: eigenvalues match @linalg.eigh and A * V == V * diag(w)
  let eig_blas = @blas.eigh(sq)
  let eig_pure = @linalg.eigh(sq)
  for i = 0; i < 10; i = i + 1 {
    assert_true(
      @numeric.approx_eq(
        eig_blas.eigenvalues[i],
        eig_pure.eigenvalues[i],
        rtol=1.0e-11,
        atol=1.0e-11,
      ),
    )
  }
  let av = sq.mat_mul(eig_blas.eigenvectors)
  let v_diag = @matrix.Matrix::from_fn(10, 10, fn(i, j) {
    eig_blas.eigenvectors.unsafe_get(i, j) * eig_blas.eigenvalues[j]
  })
  assert_true(av.approx_eq(v_diag, rtol=1.0e-11, atol=1.0e-11))

  // svd: singular values match @linalg.svd and U * diag(s) * Vt == a
  let svd_blas = @blas.svd(a)
  let svd_pure = @linalg.svd(a)
  for i = 0; i < 6; i = i + 1 {
    assert_true(
      @numeric.approx_eq(svd_blas.s[i], svd_pure.s[i], rtol=1.0e-11, atol=1.0e-11),
    )
  }
  let us = @matrix.Matrix::from_fn(8, 6, fn(i, j) {
    svd_blas.u.unsafe_get(i, j) * svd_blas.s[j]
  })
  let recon_svd = us.mat_mul(svd_blas.vt)
  assert_true(recon_svd.approx_eq(a, rtol=1.0e-11, atol=1.0e-11))
}

///|
test "blas: toggle set_enabled switches cleanly to pure-moonbit fallback" {
  let prev = @blas.is_enabled()
  @blas.set_enabled(false)
  assert_false(@blas.is_available())
  assert_eq(@blas.backend_name(), "pure-moonbit")
  let a = @matrix.Matrix::identity(4)
  let b = @matrix.Matrix::identity(4)
  let c = @blas.mat_mul(a, b)
  assert_true(c.approx_eq(a))
  assert_false(@blas.load("/nonexistent/path/to/libopenblas.so"))
  @blas.set_enabled(prev)
}

///|
test "blas: dgemm safely handles aliased C == A or C == B" {
  let a = @matrix.Matrix::from_rows([[2.0, 1.0], [0.0, 3.0]])
  let b = @matrix.Matrix::from_rows([[1.0, 4.0], [2.0, 5.0]])
  let expected = a.mat_mul(b)
  let c1 = a.copy()
  @blas.dgemm(1.0, c1, b, 0.0, c1)
  assert_true(c1.approx_eq(expected, rtol=1.0e-12, atol=1.0e-12))
  let c2 = b.copy()
  @blas.dgemm(1.0, a, c2, 0.0, c2)
  assert_true(c2.approx_eq(expected, rtol=1.0e-12, atol=1.0e-12))

  // Also test pure fallback (set_enabled(false)) with aliasing and non-zero beta
  let prev = @blas.is_enabled()
  @blas.set_enabled(false)
  let c3 = a.copy()
  @blas.dgemm(2.0, c3, b, 0.5, c3)
  let expected3 = expected.scale(2.0).add(a.scale(0.5))
  assert_true(c3.approx_eq(expected3, rtol=1.0e-12, atol=1.0e-12))
  let big_a = @matrix.Matrix::from_fn(36, 32, fn(i, j) { ((i + j) % 7 - 3).to_double() * 0.2 })
  let big_b = @matrix.Matrix::from_fn(32, 30, fn(i, j) { ((i * 2 - j) % 5 - 2).to_double() * 0.2 })
  let big_pure = @blas.mat_mul(big_a, big_b)
  @blas.set_enabled(prev)
  let big_fast = @blas.mat_mul(big_a, big_b)
  assert_true(big_fast.approx_eq(big_pure, rtol=1.0e-12, atol=1.0e-12))
}
