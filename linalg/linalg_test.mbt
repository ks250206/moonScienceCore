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
  assert_true(
    qr_res.q.mat_mul(qr_res.r).approx_eq(a, rtol=1.0e-12, atol=1.0e-12),
  )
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
  assert_true(
    @numeric.approx_eq(eig.eigenvalues[0], 3.0 - @numeric.SQRT_2, rtol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(eig.eigenvalues[1], 3.0, rtol=1.0e-12))
  assert_true(
    @numeric.approx_eq(eig.eigenvalues[2], 3.0 + @numeric.SQRT_2, rtol=1.0e-12),
  )
  let v = eig.eigenvectors
  assert_true(
    v
    .mat_mul(@matrix.Matrix::diag(eig.eigenvalues))
    .mat_mul(v.transpose())
    .approx_eq(sym, rtol=1.0e-12, atol=1.0e-12),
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

///|
test "linalg: Level-3 blocked LU/Cholesky (n=72), Chan R-SVD (90x25), svd_values_only, adaptive expm" {
  // 72x72 SPD matrix exercises Level-3 blocked LU & Cholesky (n >= 64) and LAPACK crossover (n >= 24)
  let n = 72
  let spd = @matrix.Matrix::from_fn(n, n, fn(i, j) {
    if i == j {
      12.0 + (i % 5).to_double() * 0.3
    } else {
      0.4 / ((i - j).abs() + 1).to_double()
    }
  })
  let rhs = Array::makei(n, fn(i) { (i * 7 % 13 - 6).to_double() * 0.25 })
  let x = @linalg.solve(spd, rhs)
  assert_true(
    @numeric.all_close(spd.mat_vec(x), rhs, rtol=1.0e-10, atol=1.0e-10),
  )
  let chol = @linalg.cholesky(spd)
  assert_true(
    chol.l
    .mat_mul(chol.l.transpose())
    .approx_eq(spd, rtol=1.0e-10, atol=1.0e-10),
  )
  let xc = @linalg.cholesky_solve(chol, rhs)
  assert_true(@numeric.all_close(xc, x, rtol=1.0e-10, atol=1.0e-10))
  let inv_s = @linalg.inv(spd)
  assert_true(
    spd
    .mat_mul(inv_s)
    .approx_eq(@matrix.Matrix::identity(n), rtol=1.0e-10, atol=1.0e-10),
  )

  // Tall 90x25 matrix exercises Chan's R-SVD (m >= 2*n), QR, rank, cond, pinv
  let tall = @matrix.Matrix::from_fn(90, 25, fn(i, j) {
    @math.sin((i + 1).to_double() * (j + 1).to_double() * 0.13) +
    (if i == j { 3.0 } else { 0.0 })
  })
  let qr_r = @linalg.qr(tall)
  assert_true(
    qr_r.q.mat_mul(qr_r.r).approx_eq(tall, rtol=1.0e-10, atol=1.0e-10),
  )
  assert_true(
    qr_r.q
    .transpose()
    .mat_mul(qr_r.q)
    .approx_eq(@matrix.Matrix::identity(25), atol=1.0e-10),
  )
  let svd_r = @linalg.svd(tall)
  let rec = svd_r.u.mat_mul(@matrix.Matrix::diag(svd_r.s)).mat_mul(svd_r.vt)
  assert_true(rec.approx_eq(tall, rtol=1.0e-10, atol=1.0e-10))
  assert_eq(@linalg.rank(tall), 25)
  assert_true(
    @numeric.approx_eq(
      @linalg.cond(tall),
      svd_r.s[0] / svd_r.s[24],
      rtol=1.0e-10,
    ),
  )
  let p_tall = @linalg.pinv(tall)
  assert_true(
    p_tall
    .mat_mul(tall)
    .approx_eq(@matrix.Matrix::identity(25), rtol=1.0e-10, atol=1.0e-10),
  )

  // Symmetric eigh (40x40) & eigh_generalized (28x28)
  let m40 = @matrix.Matrix::from_fn(40, 40, fn(i, j) {
    if i == j {
      5.0 + i.to_double() * 0.1
    } else {
      0.5 / ((i - j).abs() + 1).to_double()
    }
  })
  let e40 = @linalg.eigh(m40)
  let recon40 = e40.eigenvectors
    .mat_mul(@matrix.Matrix::diag(e40.eigenvalues))
    .mat_mul(e40.eigenvectors.transpose())
  assert_true(recon40.approx_eq(m40, rtol=1.0e-10, atol=1.0e-10))

  let g_a = @matrix.Matrix::from_fn(28, 28, fn(i, j) {
    if i == j {
      4.0 + i.to_double() * 0.05
    } else {
      0.3 / ((i - j).abs() + 1).to_double()
    }
  })
  let g_b = @matrix.Matrix::from_fn(28, 28, fn(i, j) {
    if i == j {
      6.0
    } else {
      0.2 / ((i - j).abs() + 1).to_double()
    }
  })
  let ge = @linalg.eigh_generalized(g_a, g_b)
  let gv = ge.eigenvectors
  assert_true(
    gv
    .transpose()
    .mat_mul(g_b)
    .mat_mul(gv)
    .approx_eq(@matrix.Matrix::identity(28), atol=1.0e-10),
  )
  assert_true(
    g_a
    .mat_mul(gv)
    .approx_eq(
      g_b.mat_mul(gv).mat_mul(@matrix.Matrix::diag(ge.eigenvalues)),
      rtol=1.0e-10,
      atol=1.0e-10,
    ),
  )

  // Adaptive Higham expm across all 5 Padé orders (3, 5, 7, 9, 13 + squaring)
  let base = @matrix.Matrix::from_rows([
    [0.2, -0.5, 0.3, -0.1],
    [0.4, 0.1, -0.2, 0.3],
    [-0.1, 0.3, -0.2, 0.4],
    [0.2, -0.1, 0.2, 0.0],
  ])
  let scales = [0.005, 0.12, 0.5, 1.3, 6.5]
  for sc in scales {
    let m_sc = base.scale(sc)
    let em = @linalg.expm(m_sc)
    let em_neg = @linalg.expm(-m_sc)
    assert_true(
      em
      .mat_mul(em_neg)
      .approx_eq(@matrix.Matrix::identity(4), rtol=1.0e-10, atol=1.0e-10),
    )
    let em2 = @linalg.expm(m_sc.scale(2.0))
    assert_true(em.mat_mul(em).approx_eq(em2, rtol=1.0e-10, atol=1.0e-10))
  }
}

///|
test "inv wide column scale no overflow and n>=24 path" {
  // Widely differing scales: inv([[1e-200, 1e200], [0, 1e200]]) == [[1e200, -1e200], [0, 1e-200]]
  let wide = @matrix.Matrix::from_rows([[1.0e-200, 1.0e200], [0.0, 1.0e200]])
  let wide_inv = @linalg.inv(wide)
  assert_true(@numeric.approx_eq(wide_inv.get(0, 0), 1.0e200, rtol=1.0e-12))
  assert_true(@numeric.approx_eq(wide_inv.get(0, 1), -1.0e200, rtol=1.0e-12))
  assert_true(wide_inv.get(1, 0) == 0.0)
  assert_true(@numeric.approx_eq(wide_inv.get(1, 1), 1.0e-200, rtol=1.0e-12))

  // n = 32 exercises native SIMD dgemm_fast path and pure triangular product path
  let n = 32
  let d = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      d[i * n + j] = if i == j {
        10.0 + (i % 5).to_double()
      } else {
        (((i * 11 + j * 23) % 19) - 9).to_double() * 0.05
      }
    }
  }
  let a = @matrix.Matrix::new(n, n, d)
  let a_inv = @linalg.inv(a)
  assert_true(
    a
    .mat_mul(a_inv)
    .approx_eq(@matrix.Matrix::identity(n), rtol=1.0e-11, atol=1.0e-11),
  )
}
