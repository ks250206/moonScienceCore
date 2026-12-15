///|
test "complex solve, inv, det, qr, eigh, svd" {
  let c = @complex.Complex::new
  let a = @matrix.ComplexMatrix::from_rows([
    [c(2.0, 1.0), c(1.0, -1.0), c(0.5, 0.2)],
    [c(-1.0, 2.0), c(3.0, 0.5), c(1.0, 1.0)],
    [c(0.0, -1.0), c(2.0, 2.0), c(4.0, -0.5)],
  ])
  let b = [c(1.0, 0.0), c(2.0, -1.0), c(-0.5, 3.0)]
  let x = @linalg.solve_complex(a, b)
  let ax = a.mat_vec(x)
  for i = 0; i < 3; i = i + 1 {
    assert_true((ax[i].re - b[i].re).abs() < 1.0e-12)
    assert_true((ax[i].im - b[i].im).abs() < 1.0e-12)
  }

  let ainv = @linalg.inv_complex(a)
  let prod = a.mat_mul(ainv)
  let eye3 = @matrix.ComplexMatrix::identity(3)
  assert_true(prod.sub(eye3).frobenius_norm() < 1.0e-12)

  // Thin QR on tall 4x3 complex matrix
  let tall = @matrix.ComplexMatrix::from_rows([
    [c(1.0, 1.0), c(2.0, -1.0), c(0.5, 0.0)],
    [c(0.0, 2.0), c(1.0, 3.0), c(-1.0, 2.0)],
    [c(3.0, -1.0), c(0.0, 1.0), c(2.0, -2.0)],
    [c(-1.0, 0.5), c(2.0, 0.0), c(1.0, 1.5)],
  ])
  let qr = @linalg.qr_complex(tall)
  assert_true(qr.q.mat_mul(qr.r).sub(tall).frobenius_norm() < 1.0e-12)
  assert_true(qr.q.adjoint().mat_mul(qr.q).sub(eye3).frobenius_norm() < 1.0e-12)

  // Hermitian 4x4 tight-binding / spin Hamiltonian eigendecomposition
  let h = @matrix.ComplexMatrix::from_rows([
    [c(2.0, 0.0), c(0.5, -1.2), c(0.0, 0.3), c(-0.4, 0.8)],
    [c(0.5, 1.2), c(-1.0, 0.0), c(1.1, -0.5), c(0.2, 0.0)],
    [c(0.0, -0.3), c(1.1, 0.5), c(3.0, 0.0), c(-0.7, -0.9)],
    [c(-0.4, -0.8), c(0.2, 0.0), c(-0.7, 0.9), c(0.5, 0.0)],
  ])
  let eig = @linalg.eigh_complex(h)
  let eye4 = @matrix.ComplexMatrix::identity(4)
  // V^H V = I
  assert_true(
    eig.vectors.adjoint().mat_mul(eig.vectors).sub(eye4).frobenius_norm() <
    1.0e-12,
  )
  // H * V = V * diag(values)
  let hv = h.mat_mul(eig.vectors)
  for col = 0; col < 4; col = col + 1 {
    let lam = eig.values[col]
    for row = 0; row < 4; row = row + 1 {
      let lhs = hv.get(row, col)
      let vr = eig.vectors.get(row, col)
      assert_true((lhs.re - lam * vr.re).abs() < 1.0e-11)
      assert_true((lhs.im - lam * vr.im).abs() < 1.0e-11)
    }
  }
  // Trace preservation: sum(values) == Re(trace(H)) = 4.5
  let mut sum_ev = 0.0
  for v in eig.values {
    sum_ev += v
  }
  assert_true((sum_ev - 4.5).abs() < 1.0e-12)

  // Complex SVD on tall 4x3 and wide 3x4 matrices
  let sv = @linalg.svd_complex(tall)
  assert_eq(sv.s.length(), 3)
  assert_true(sv.u.adjoint().mat_mul(sv.u).sub(eye3).frobenius_norm() < 1.0e-12)
  assert_true(
    sv.vh.mat_mul(sv.vh.adjoint()).sub(eye3).frobenius_norm() < 1.0e-12,
  )
  let diag_s = @matrix.ComplexMatrix::zeros(3, 3)
  for i = 0; i < 3; i = i + 1 {
    diag_s.unsafe_set_parts(i, i, sv.s[i], 0.0)
  }
  let recon = sv.u.mat_mul(diag_s).mat_mul(sv.vh)
  assert_true(recon.sub(tall).frobenius_norm() < 1.0e-12)

  let wide = tall.adjoint()
  let svw = @linalg.svd_complex(wide)
  assert_eq(svw.s.length(), 3)
  for i = 0; i < 3; i = i + 1 {
    assert_true((svw.s[i] - sv.s[i]).abs() < 1.0e-12)
  }

  // Generalized Hermitian eigendecomposition H V = S V diag(w), V^H S V = I
  let s_ov = @matrix.ComplexMatrix::from_rows([
    [c(2.0, 0.0), c(0.2, -0.1), c(0.0, 0.0), c(0.1, 0.05)],
    [c(0.2, 0.1), c(2.5, 0.0), c(-0.15, 0.1), c(0.0, 0.0)],
    [c(0.0, 0.0), c(-0.15, -0.1), c(1.8, 0.0), c(0.1, -0.1)],
    [c(0.1, -0.05), c(0.0, 0.0), c(0.1, 0.1), c(2.2, 0.0)],
  ])
  let geig = @linalg.eigh_complex_generalized(h, s_ov)
  assert_true(
    geig.vectors
    .adjoint()
    .mat_mul(s_ov)
    .mat_mul(geig.vectors)
    .sub(eye4)
    .frobenius_norm() <
    1.0e-11,
  )
  let hgv = h.mat_mul(geig.vectors)
  let sgv = s_ov.mat_mul(geig.vectors)
  for col = 0; col < 4; col = col + 1 {
    let lam = geig.values[col]
    for row = 0; row < 4; row = row + 1 {
      let lhs = hgv.get(row, col)
      let rhs = sgv.get(row, col)
      assert_true((lhs.re - lam * rhs.re).abs() < 1.0e-10)
      assert_true((lhs.im - lam * rhs.im).abs() < 1.0e-10)
    }
  }

  // Complex pinv & lstsq on tall overdetermined system
  let p_tall = @linalg.pinv_complex(tall)
  assert_true(p_tall.mat_mul(tall).sub(eye3).frobenius_norm() < 1.0e-11)
  let x_true = [c(1.0, -0.5), c(-2.0, 1.0), c(0.5, 0.5)]
  let b_tall = tall.mat_vec(x_true)
  let x_ls = @linalg.lstsq_complex(tall, b_tall)
  for i = 0; i < 3; i = i + 1 {
    assert_true((x_ls[i].re - x_true[i].re).abs() < 1.0e-11)
    assert_true((x_ls[i].im - x_true[i].im).abs() < 1.0e-11)
  }

  // Tall 1000x2 thin QR and thin SVD verifying O(m*n) accumulation & accuracy
  let m_tall = 1000
  let tall_big = @matrix.ComplexMatrix::zeros(m_tall, 2)
  for i = 0; i < m_tall; i = i + 1 {
    let t = i.to_double() * 0.01
    tall_big.unsafe_set_parts(i, 0, @math.cos(t), @math.sin(t))
    tall_big.unsafe_set_parts(i, 1, @math.sin(2.0 * t), -@math.cos(2.0 * t))
  }
  let eye2 = @matrix.ComplexMatrix::identity(2)
  let qr_big = @linalg.qr_complex(tall_big)
  assert_eq(qr_big.q.rows(), m_tall)
  assert_eq(qr_big.q.cols(), 2)
  assert_true(
    qr_big.q.adjoint().mat_mul(qr_big.q).sub(eye2).frobenius_norm() < 1.0e-11,
  )
  assert_true(
    qr_big.q.mat_mul(qr_big.r).sub(tall_big).frobenius_norm() < 1.0e-10,
  )
  let sv_big = @linalg.svd_complex(tall_big)
  assert_eq(sv_big.u.rows(), m_tall)
  assert_eq(sv_big.u.cols(), 2)
  assert_eq(sv_big.s.length(), 2)
  assert_true(
    sv_big.u.adjoint().mat_mul(sv_big.u).sub(eye2).frobenius_norm() < 1.0e-11,
  )
  let s_big = @matrix.ComplexMatrix::zeros(2, 2)
  s_big.unsafe_set_parts(0, 0, sv_big.s[0], 0.0)
  s_big.unsafe_set_parts(1, 1, sv_big.s[1], 0.0)
  assert_true(
    sv_big.u.mat_mul(s_big).mat_mul(sv_big.vh).sub(tall_big).frobenius_norm() <
    1.0e-10,
  )
}

///|
test "complex eigh, svd, qr, generalized eigh, pinv on 20x20 and 28x14 matrices" {
  let n = 20
  let h = @matrix.ComplexMatrix::zeros(n, n)
  let s_ov = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    h.unsafe_set_parts(i, i, 2.0 + i.to_double() * 0.3, 0.0)
    s_ov.unsafe_set_parts(i, i, 5.0 + (i % 3).to_double() * 0.2, 0.0)
    for j = i + 1; j < n; j = j + 1 {
      let d = (j - i + 1).to_double()
      let hr = @math.cos((i + j).to_double()) / d
      let hi = @math.sin((i * 2 + j).to_double()) / d
      h.unsafe_set_parts(i, j, hr, hi)
      h.unsafe_set_parts(j, i, hr, -hi)
      let sr = 0.2 / d
      let si = 0.1 * @math.sin((i + j).to_double()) / d
      s_ov.unsafe_set_parts(i, j, sr, si)
      s_ov.unsafe_set_parts(j, i, sr, -si)
    }
  }
  let eye_n = @matrix.ComplexMatrix::identity(n)
  let eig = @linalg.eigh_complex(h)
  assert_true(
    eig.vectors.adjoint().mat_mul(eig.vectors).sub(eye_n).frobenius_norm() <
    1.0e-10,
  )
  let diag_w = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    diag_w.unsafe_set_parts(i, i, eig.values[i], 0.0)
  }
  assert_true(
    h.mat_mul(eig.vectors).sub(eig.vectors.mat_mul(diag_w)).frobenius_norm() <
    1.0e-10,
  )

  let geig = @linalg.eigh_complex_generalized(h, s_ov)
  assert_true(
    geig.vectors
    .adjoint()
    .mat_mul(s_ov)
    .mat_mul(geig.vectors)
    .sub(eye_n)
    .frobenius_norm() <
    1.0e-10,
  )
  let diag_gw = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    diag_gw.unsafe_set_parts(i, i, geig.values[i], 0.0)
  }
  assert_true(
    h
    .mat_mul(geig.vectors)
    .sub(s_ov.mat_mul(geig.vectors).mat_mul(diag_gw))
    .frobenius_norm() <
    1.0e-9,
  )

  let m = 28
  let k = 14
  let rect = @matrix.ComplexMatrix::zeros(m, k)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      rect.unsafe_set_parts(
        i,
        j,
        @math.cos((i * 3 + j * 5).to_double() * 0.2) +
        (if i == j { 2.0 } else { 0.0 }),
        @math.sin((i * 2 - j * 7).to_double() * 0.2),
      )
    }
  }
  let eye_k = @matrix.ComplexMatrix::identity(k)
  let sv = @linalg.svd_complex(rect)
  assert_true(
    sv.u.adjoint().mat_mul(sv.u).sub(eye_k).frobenius_norm() < 1.0e-10,
  )
  assert_true(
    sv.vh.mat_mul(sv.vh.adjoint()).sub(eye_k).frobenius_norm() < 1.0e-10,
  )
  let ds = @matrix.ComplexMatrix::zeros(k, k)
  for i = 0; i < k; i = i + 1 {
    ds.unsafe_set_parts(i, i, sv.s[i], 0.0)
  }
  assert_true(
    sv.u.mat_mul(ds).mat_mul(sv.vh).sub(rect).frobenius_norm() < 1.0e-10,
  )
  let p_rect = @linalg.pinv_complex(rect)
  assert_true(p_rect.mat_mul(rect).sub(eye_k).frobenius_norm() < 1.0e-10)
}

///|
test "blocked Level-3 thresholds (n=70): real/complex LU, TRSM, QR, Cholesky, Eigh" {
  let n = 70
  let ar = @matrix.Matrix::zeros(n, n)
  let ac = @matrix.ComplexMatrix::zeros(n, n)
  let hpd = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let vr = @math.sin((i * 5 + j * 3 + 1).to_double() * 0.13) * 0.15 +
        (if i == j { 12.0 } else { 0.0 })
      let vi = @math.cos((i * 7 - j * 2 + 1).to_double() * 0.11) * 0.12
      ar.unsafe_set(i, j, vr)
      ac.unsafe_set_parts(i, j, vr, vi)
    }
  }
  for i = 0; i < n; i = i + 1 {
    hpd.unsafe_set_parts(i, i, 20.0 + 0.1 * i.to_double(), 0.0)
    for j = i + 1; j < n; j = j + 1 {
      let d = (j - i).to_double()
      let rr = 0.2 * @math.cos(0.3 * (i + j).to_double()) / (1.0 + d)
      let ri = 0.2 * @math.sin(0.3 * (i - j).to_double()) / (1.0 + d)
      hpd.unsafe_set_parts(i, j, rr, ri)
      hpd.unsafe_set_parts(j, i, rr, -ri)
    }
  }
  // Real blocked LU + blocked TRSM inv + Compact-WY QR
  let eye_r = @matrix.Matrix::identity(n)
  let ar_inv = @linalg.inv(ar)
  assert_true(ar.mat_mul(ar_inv).sub(eye_r).frobenius_norm() < 1.0e-10)
  let qr_r = @linalg.qr(ar)
  assert_true(
    qr_r.q.transpose().mat_mul(qr_r.q).sub(eye_r).frobenius_norm() < 1.0e-10,
  )
  assert_true(qr_r.q.mat_mul(qr_r.r).sub(ar).frobenius_norm() < 1.0e-10)
  // Complex blocked LU + blocked TRSM inv_complex + Compact-WY qr_complex
  let eye_c = @matrix.ComplexMatrix::identity(n)
  let ac_inv = @linalg.inv_complex(ac)
  assert_true(ac.mat_mul(ac_inv).sub(eye_c).frobenius_norm() < 1.0e-10)
  let qr_c = @linalg.qr_complex(ac)
  assert_true(
    qr_c.q.adjoint().mat_mul(qr_c.q).sub(eye_c).frobenius_norm() < 1.0e-10,
  )
  assert_true(qr_c.q.mat_mul(qr_c.r).sub(ac).frobenius_norm() < 1.0e-10)
  // Complex blocked Cholesky + lower-triangle eigh_complex
  let lc = @linalg.cholesky_complex(hpd)
  assert_true(lc.mat_mul(lc.adjoint()).sub(hpd).frobenius_norm() < 1.0e-10)
  let ec = @linalg.eigh_complex(hpd)
  assert_true(
    ec.vectors.adjoint().mat_mul(ec.vectors).sub(eye_c).frobenius_norm() <
    1.0e-9,
  )
  let diag_e = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    diag_e.unsafe_set_parts(i, i, ec.values[i], 0.0)
  }
  assert_true(
    hpd.mat_mul(ec.vectors).sub(ec.vectors.mat_mul(diag_e)).frobenius_norm() <
    1.0e-9,
  )
}
