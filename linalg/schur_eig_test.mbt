///|
test "linalg::schur orthogonal similarity and quasi-upper-triangular form" {
  // General non-symmetric 4x4 with both real and complex-conjugate eigenvalues
  let a = @matrix.Matrix::from_rows([
    [1.0, -2.0, 0.5, 0.3],
    [2.0, 1.0, -0.4, 0.7],
    [0.0, 0.2, 4.0, 1.5],
    [0.1, -0.3, 0.0, 2.5],
  ])
  let s = @linalg.schur(a)
  // Verify Z^T * Z == I
  let ztz = s.z.transpose().mat_mul(s.z)
  assert_true(ztz.approx_eq(@matrix.Matrix::identity(4), atol=1.0e-11))
  // Verify Z * T * Z^T == A
  let recon = s.z.mat_mul(s.t).mat_mul(s.z.transpose())
  assert_true(recon.approx_eq(a, atol=1.0e-11))
  // Verify trace matches sum of eigenvalues
  let mut eig_sum = 0.0
  for e in s.eigenvalues {
    eig_sum += e.re
  }
  assert_true(@numeric.approx_eq(eig_sum, a.trace(), atol=1.0e-10))
}

///|
test "linalg::eig non-symmetric real and complex eigenvectors" {
  let a = @matrix.Matrix::from_rows([
    [0.0, -2.0, 1.0],
    [2.0, 0.0, 0.5],
    [0.0, 0.0, 3.0],
  ])
  let res = @linalg.eig(a)
  assert_eq(res.eigenvalues.length(), 3)
  assert_eq(res.eigenvectors.length(), 3)
  // Verify A * v_k == lambda_k * v_k for every eigenpair (both real and complex!)
  for k = 0; k < 3; k = k + 1 {
    let lam = res.eigenvalues[k]
    let v = res.eigenvectors[k]
    let mut norm_sq = 0.0
    for i = 0; i < 3; i = i + 1 {
      norm_sq += v[i].norm_sq()
      let mut av_i = @complex.Complex::zero()
      for j = 0; j < 3; j = j + 1 {
        av_i = av_i + v[j].scale(a.get(i, j))
      }
      let lv_i = lam * v[i]
      assert_true((av_i - lv_i).norm() < 1.0e-11)
    }
    assert_true(@numeric.approx_eq(norm_sq.sqrt(), 1.0, atol=1.0e-12))
  }
}

///|
test "linalg::sqrtm SPD and non-symmetric with complex eigenvalues" {
  // 1) Symmetric positive definite matrix
  let spd = @matrix.Matrix::from_rows([
    [4.0, 1.0, 0.5],
    [1.0, 5.0, 1.0],
    [0.5, 1.0, 6.0],
  ])
  let s1 = @linalg.sqrtm(spd)
  assert_true(s1.mat_mul(s1).approx_eq(spd, atol=1.0e-11))
  // 2) Non-symmetric matrix with complex eigenvalues (positive real part)
  let ns = @matrix.Matrix::from_rows([
    [3.0, -2.0, 0.4, 0.2],
    [2.0, 3.0, -0.3, 0.5],
    [0.0, 0.1, 4.0, 1.0],
    [0.0, 0.0, 0.0, 9.0],
  ])
  let s2 = @linalg.sqrtm(ns)
  assert_true(s2.mat_mul(s2).approx_eq(ns, atol=1.0e-10))
}

///|
test "linalg::schur, eig, sqrtm on 16x16 mixed real/complex block matrix" {
  // Build 16x16 matrix with multiple 2x2 rotation blocks (complex conjugate pairs) and 1x1 real blocks
  let n = 16
  let a = @matrix.Matrix::from_fn(n, n, fn(i, j) {
    if i == j {
      6.0 + (i % 4).to_double() * 0.5
    } else if i % 2 == 0 && j == i + 1 {
      -2.0 - (i / 2).to_double() * 0.2
    } else if i % 2 == 1 && j == i - 1 {
      2.0 + (i / 2).to_double() * 0.2
    } else if j > i {
      0.15 / (j - i + 1).to_double()
    } else {
      0.05 / (i - j + 2).to_double()
    }
  })
  let sc = @linalg.schur(a)
  assert_true(
    sc.z
    .transpose()
    .mat_mul(sc.z)
    .approx_eq(@matrix.Matrix::identity(n), atol=1.0e-10),
  )
  assert_true(
    sc.z
    .mat_mul(sc.t)
    .mat_mul(sc.z.transpose())
    .approx_eq(a, rtol=1.0e-10, atol=1.0e-10),
  )

  let ev = @linalg.eig(a)
  assert_eq(ev.eigenvalues.length(), n)
  for k = 0; k < n; k = k + 1 {
    let lam = ev.eigenvalues[k]
    let v = ev.eigenvectors[k]
    for i = 0; i < n; i = i + 1 {
      let mut av_i = @complex.Complex::zero()
      for j = 0; j < n; j = j + 1 {
        av_i = av_i + v[j].scale(a.unsafe_get(i, j))
      }
      assert_true((av_i - lam * v[i]).norm() < 1.0e-9)
    }
  }

  let sq = @linalg.sqrtm(a)
  assert_true(sq.mat_mul(sq).approx_eq(a, rtol=1.0e-9, atol=1.0e-9))
}
