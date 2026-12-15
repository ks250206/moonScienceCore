///|
fn reconstruct_svd(res : @linalg.SvdResult) -> @matrix.Matrix raise {
  let k = res.s.length()
  let m = res.u.rows()
  let us = @matrix.Matrix::zeros(m, k)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      us.unsafe_set(i, j, res.u.unsafe_get(i, j) * res.s[j])
    }
  }
  us.mat_mul(res.vt)
}

///|
test "linalg::rsvd exact recovery on tall, wide, and square low-rank matrices" {
  // Tall 60 x 40 rank-5 matrix
  let m = 60
  let n = 40
  let r = 5
  let u_fac = @matrix.Matrix::from_fn(m, r, fn(i, j) {
    @math.sin((i + 1).to_double() * (j + 1).to_double() * 0.13)
  })
  let v_fac = @matrix.Matrix::from_fn(r, n, fn(i, j) {
    @math.cos((i + 2).to_double() * (j + 1).to_double() * 0.17) *
    (r - i).to_double()
  })
  let a_tall = u_fac.mat_mul(v_fac)
  let exact_tall = @linalg.svd(a_tall)
  let r_tall = @linalg.rsvd(a_tall, r, oversampling=8, n_iter=2, seed=42UL)
  assert_eq(r_tall.u.rows(), m)
  assert_eq(r_tall.u.cols(), r)
  assert_eq(r_tall.s.length(), r)
  assert_eq(r_tall.vt.rows(), r)
  assert_eq(r_tall.vt.cols(), n)
  for k = 0; k < r; k = k + 1 {
    assert_true((r_tall.s[k] - exact_tall.s[k]).abs() < 1.0e-10)
  }
  assert_true(
    r_tall.u
    .transpose()
    .mat_mul(r_tall.u)
    .approx_eq(@matrix.Matrix::identity(r), atol=1.0e-11),
  )
  assert_true(
    r_tall.vt
    .mat_mul(r_tall.vt.transpose())
    .approx_eq(@matrix.Matrix::identity(r), atol=1.0e-11),
  )
  let recon_tall = reconstruct_svd(r_tall)
  assert_true(recon_tall.approx_eq(a_tall, atol=1.0e-10))

  // Wide 35 x 65 rank-4 matrix
  let mw = 35
  let nw = 65
  let rw = 4
  let a_wide = @matrix.Matrix::from_fn(mw, rw, fn(i, j) {
    @math.cos((i + 1).to_double() * 0.21 + (j + 1).to_double())
  }).mat_mul(
    @matrix.Matrix::from_fn(rw, nw, fn(i, j) {
      @math.sin((j + 1).to_double() * 0.11 * (i + 1).to_double())
    }),
  )
  let exact_wide = @linalg.svd(a_wide)
  let r_wide = @linalg.rsvd(a_wide, rw, oversampling=6, n_iter=2, seed=123UL)
  assert_eq(r_wide.u.rows(), mw)
  assert_eq(r_wide.u.cols(), rw)
  assert_eq(r_wide.vt.rows(), rw)
  assert_eq(r_wide.vt.cols(), nw)
  for k = 0; k < rw; k = k + 1 {
    assert_true((r_wide.s[k] - exact_wide.s[k]).abs() < 1.0e-10)
  }
  assert_true(reconstruct_svd(r_wide).approx_eq(a_wide, atol=1.0e-10))

  // Determinism check: identical seed produces identical factors
  let r_wide2 = @linalg.rsvd(a_wide, rw, oversampling=6, n_iter=2, seed=123UL)
  assert_true(r_wide.u.approx_eq(r_wide2.u, atol=0.0))
  assert_true(r_wide.vt.approx_eq(r_wide2.vt, atol=0.0))
}

///|
test "linalg::rsvd power iterations on decaying spectrum and input validation" {
  // 50 x 50 matrix with moderate singular value decay s_k = 1 / (k + 1)
  let n = 50
  let q1 = @linalg.qr(
    @matrix.Matrix::from_fn(n, n, fn(i, j) {
      @math.sin((i + 1).to_double() * (j + 2).to_double() * 0.37)
    }),
  ).q
  let q2 = @linalg.qr(
    @matrix.Matrix::from_fn(n, n, fn(i, j) {
      @math.cos((i + 3).to_double() * (j + 1).to_double() * 0.29)
    }),
  ).q
  let d = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    let sv = if i < 6 {
      10.0 / (i + 1).to_double()
    } else {
      0.05 / (i - 4).to_double()
    }
    d.unsafe_set(i, i, sv)
  }
  let a = q1.mat_mul(d).mat_mul(q2.transpose())
  let exact = @linalg.svd(a)
  let approx = @linalg.rsvd(a, 6, oversampling=10, n_iter=3, seed=7UL)
  for k = 0; k < 6; k = k + 1 {
    assert_true((approx.s[k] - exact.s[k]).abs() < 1.0e-6)
  }

  // Full rank with oversampling = 0 and n_iter = 0 recovers matrix exactly
  let small = @matrix.Matrix::from_rows([
    [3.0, 1.0, 2.0],
    [0.5, -2.0, 4.0],
    [1.5, 2.5, -1.0],
  ])
  let full_r = @linalg.rsvd(small, 3, oversampling=0, n_iter=0, seed=99UL)
  assert_true(reconstruct_svd(full_r).approx_eq(small, atol=1.0e-10))

  // Validation errors
  let mut caught = false
  try {
    let _ = @linalg.rsvd(small, 0)
  } catch {
    @numeric.InvalidInput(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    let _ = @linalg.rsvd(small, 4)
  } catch {
    @numeric.InvalidInput(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    let _ = @linalg.rsvd(small, 2, oversampling=-1)
  } catch {
    @numeric.InvalidInput(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    let _ = @linalg.rsvd(small, 2, n_iter=-1)
  } catch {
    @numeric.InvalidInput(_) => caught = true
    _ => ()
  }
  assert_true(caught)
}

///|
fn assert_qz_invariants(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  res : @linalg.QzResult,
  tol : Double,
) -> Unit raise {
  let n = a.rows()
  assert_eq(res.s.rows(), n)
  assert_eq(res.s.cols(), n)
  assert_eq(res.t.rows(), n)
  assert_eq(res.t.cols(), n)
  assert_eq(res.q.rows(), n)
  assert_eq(res.q.cols(), n)
  assert_eq(res.z.rows(), n)
  assert_eq(res.z.cols(), n)
  assert_eq(res.alpha_re.length(), n)
  assert_eq(res.alpha_im.length(), n)
  assert_eq(res.beta.length(), n)
  if n == 0 {
    return
  }
  let id = @matrix.Matrix::identity(n)
  let qtq_err = res.q.transpose().mat_mul(res.q).sub(id).frobenius_norm()
  let ztz_err = res.z.transpose().mat_mul(res.z).sub(id).frobenius_norm()
  assert_true(qtq_err < tol)
  assert_true(ztz_err < tol)

  let recon_a = res.q.mat_mul(res.s).mat_mul(res.z.transpose())
  let recon_b = res.q.mat_mul(res.t).mat_mul(res.z.transpose())
  let a_scale = @cmp.maximum(1.0, a.frobenius_norm())
  let b_scale = @cmp.maximum(1.0, b.frobenius_norm())
  assert_true(recon_a.sub(a).frobenius_norm() < tol * a_scale)
  assert_true(recon_b.sub(b).frobenius_norm() < tol * b_scale)

  // Verify T is upper triangular
  for i = 1; i < n; i = i + 1 {
    for j = 0; j < i; j = j + 1 {
      assert_true(res.t.unsafe_get(i, j).abs() < tol * b_scale)
    }
  }
  // Verify S is quasi-upper-triangular (zeros below subdiagonal, no 2 consecutive subdiagonals)
  for i = 2; i < n; i = i + 1 {
    for j = 0; j < i - 1; j = j + 1 {
      assert_true(res.s.unsafe_get(i, j).abs() < tol * a_scale)
    }
  }
  for i = 1; i + 1 < n; i = i + 1 {
    let sub1 = res.s.unsafe_get(i, i - 1).abs()
    let sub2 = res.s.unsafe_get(i + 1, i).abs()
    assert_true(!(sub1 > 1.0e-11 * a_scale && sub2 > 1.0e-11 * a_scale))
  }
}

///|
fn assert_eigenvalues_match(
  got : Array[@complex.Complex],
  expected : Array[@complex.Complex],
  tol : Double,
) -> Unit raise {
  let n = got.length()
  assert_eq(n, expected.length())
  let used = Array::make(n, false)
  for i = 0; i < n; i = i + 1 {
    let mut best_idx = -1
    let mut best_dist = 1.0e300
    for j = 0; j < n; j = j + 1 {
      if !used[j] {
        let d = (got[i] - expected[j]).norm()
        if d < best_dist {
          best_dist = d
          best_idx = j
        }
      }
    }
    assert_true(best_idx >= 0 && best_dist < tol)
    used[best_idx] = true
  }
}

///|
test "linalg::qz with real eigenvalues and complex conjugate pairs" {
  // 1. 4x4 pair with strictly real eigenvalues (verify S becomes fully upper triangular)
  let a1 = @matrix.Matrix::from_rows([
    [3.0, 1.0, 0.5, -0.2],
    [0.2, 5.0, 1.1, 0.4],
    [0.1, -0.3, 2.0, 0.9],
    [0.0, 0.2, -0.1, 7.0],
  ])
  let b1 = @matrix.Matrix::from_rows([
    [2.0, 0.3, -0.1, 0.2],
    [0.1, 1.5, 0.2, -0.1],
    [-0.2, 0.1, 3.0, 0.4],
    [0.0, -0.1, 0.2, 2.5],
  ])
  let res1 = @linalg.qz(a1, b1)
  assert_qz_invariants(a1, b1, res1, 1.0e-10)
  // All eigenvalues are real => no nonzero subdiagonal entries in S
  for i = 1; i < 4; i = i + 1 {
    assert_true(res1.s.unsafe_get(i, i - 1).abs() < 1.0e-10)
    assert_true(res1.alpha_im[i].abs() < 1.0e-12)
  }
  let ref1 = @linalg.eig_values(@linalg.inv(b1).mat_mul(a1))
  let got1 = Array::makei(4, fn(i) {
    @complex.Complex::new(res1.alpha_re[i] / res1.beta[i], res1.alpha_im[i] / res1.beta[i])
  })
  assert_eigenvalues_match(got1, ref1, 1.0e-10)

  // 2. 6x6 non-symmetric pair with both complex conjugate pairs and real eigenvalues
  let a2 = @matrix.Matrix::from_rows([
    [1.0, -3.0, 0.5, 0.2, -0.1, 0.4],
    [3.0, 1.0, -0.4, 0.7, 0.3, -0.2],
    [0.2, 0.1, 2.0, -2.5, 0.6, 0.1],
    [-0.1, 0.3, 2.5, 2.0, -0.5, 0.2],
    [0.4, -0.2, 0.1, 0.3, 5.0, 1.2],
    [0.1, 0.2, -0.3, 0.1, 0.2, -4.0],
  ])
  let b2 = @matrix.Matrix::from_rows([
    [2.0, 0.4, -0.2, 0.1, 0.3, -0.1],
    [-0.3, 1.8, 0.5, -0.2, 0.1, 0.2],
    [0.1, -0.2, 2.5, 0.3, -0.4, 0.1],
    [0.2, 0.1, -0.1, 1.7, 0.2, -0.3],
    [-0.1, 0.3, 0.2, -0.1, 3.0, 0.5],
    [0.1, -0.1, 0.3, 0.2, -0.2, 2.2],
  ])
  let res2 = @linalg.qz(a2, b2)
  assert_qz_invariants(a2, b2, res2, 1.0e-10)
  let ref2 = @linalg.eig_values(@linalg.inv(b2).mat_mul(a2))
  let got2 = Array::makei(6, fn(i) {
    @complex.Complex::new(res2.alpha_re[i] / res2.beta[i], res2.alpha_im[i] / res2.beta[i])
  })
  assert_eigenvalues_match(got2, ref2, 1.0e-10)
  // Verify at least one complex conjugate pair was detected
  let mut has_complex = false
  for i = 0; i < 6; i = i + 1 {
    if res2.alpha_im[i].abs() > 0.1 {
      has_complex = true
    }
  }
  assert_true(has_complex)
}

///|
test "linalg::qz with repeated eigenvalues, cyclic shifts, and singular B (infinite eigenvalues)" {
  // 1. Repeated eigenvalues (including a 2x2 Jordan-like block rotated by orthogonal similarity)
  let q_sim = @linalg.qr(
    @matrix.Matrix::from_rows([
      [1.0, 2.0, -1.0, 0.5],
      [0.5, -1.0, 2.0, 1.0],
      [-1.0, 0.5, 1.0, -2.0],
      [2.0, -0.5, 0.5, 1.5],
    ]),
  ).q
  let z_sim = @linalg.qr(
    @matrix.Matrix::from_rows([
      [2.0, -1.0, 0.5, 1.0],
      [1.0, 1.5, -2.0, 0.5],
      [-0.5, 2.0, 1.0, -1.0],
      [0.5, -0.5, 1.5, 2.0],
    ]),
  ).q
  let s_true = @matrix.Matrix::from_rows([
    [4.0, 1.0, 0.5, -0.3],
    [0.0, 4.0, 0.8, 0.2],
    [0.0, 0.0, 4.0, 0.6],
    [0.0, 0.0, 0.0, 6.0],
  ])
  let t_true = @matrix.Matrix::from_rows([
    [2.0, 0.3, -0.2, 0.1],
    [0.0, 2.0, 0.4, -0.2],
    [0.0, 0.0, 2.0, 0.5],
    [0.0, 0.0, 0.0, 2.0],
  ])
  let a_rep = q_sim.mat_mul(s_true).mat_mul(z_sim.transpose())
  let b_rep = q_sim.mat_mul(t_true).mat_mul(z_sim.transpose())
  let res_rep = @linalg.qz(a_rep, b_rep)
  assert_qz_invariants(a_rep, b_rep, res_rep, 1.0e-10)
  let got_rep = Array::makei(4, fn(i) {
    @complex.Complex::new(
      res_rep.alpha_re[i] / res_rep.beta[i],
      res_rep.alpha_im[i] / res_rep.beta[i],
    )
  })
  let exp_rep = [
    @complex.Complex::from_real(2.0),
    @complex.Complex::from_real(2.0),
    @complex.Complex::from_real(2.0),
    @complex.Complex::from_real(3.0),
  ]
  assert_eigenvalues_match(got_rep, exp_rep, 1.0e-5)

  // 2. Singular B with rank n - 1 (one infinite eigenvalue) and rank n - 2 (two infinite eigenvalues)
  let t_sing1 = @matrix.Matrix::from_rows([
    [2.0, 0.5, -0.3, 0.1],
    [0.0, 0.0, 1.2, -0.4],
    [0.0, 0.0, 3.0, 0.7],
    [0.0, 0.0, 0.0, 1.5],
  ])
  let s_sing1 = @matrix.Matrix::from_rows([
    [4.0, 0.8, -0.2, 0.5],
    [0.0, 5.0, 0.4, -0.1],
    [0.0, 0.0, 9.0, 0.3],
    [0.0, 0.0, 0.0, -3.0],
  ])
  let a_sing1 = q_sim.mat_mul(s_sing1).mat_mul(z_sim.transpose())
  let b_sing1 = q_sim.mat_mul(t_sing1).mat_mul(z_sim.transpose())
  let res_sing1 = @linalg.qz(a_sing1, b_sing1)
  assert_qz_invariants(a_sing1, b_sing1, res_sing1, 1.0e-10)
  let mut inf_cnt = 0
  let finite_eigs : Array[@complex.Complex] = []
  for i = 0; i < 4; i = i + 1 {
    if res_sing1.beta[i] == 0.0 {
      inf_cnt += 1
      assert_true(res_sing1.alpha_re[i].abs() > 1.0e-10)
    } else {
      finite_eigs.push(
        @complex.Complex::new(
          res_sing1.alpha_re[i] / res_sing1.beta[i],
          res_sing1.alpha_im[i] / res_sing1.beta[i],
        ),
      )
    }
  }
  assert_eq(inf_cnt, 1)
  assert_eigenvalues_match(
    finite_eigs,
    [
      @complex.Complex::from_real(2.0),
      @complex.Complex::from_real(3.0),
      @complex.Complex::from_real(-2.0),
    ],
    1.0e-9,
  )

  // Two infinite eigenvalues (rank-2 B)
  let t_sing2 = @matrix.Matrix::from_rows([
    [0.0, 1.0, 0.5, -0.2],
    [0.0, 2.0, -0.3, 0.4],
    [0.0, 0.0, 0.0, 1.5],
    [0.0, 0.0, 0.0, 4.0],
  ])
  let a_sing2 = q_sim.mat_mul(s_sing1).mat_mul(z_sim.transpose())
  let b_sing2 = q_sim.mat_mul(t_sing2).mat_mul(z_sim.transpose())
  let res_sing2 = @linalg.qz(a_sing2, b_sing2)
  assert_qz_invariants(a_sing2, b_sing2, res_sing2, 1.0e-10)
  let mut inf_cnt2 = 0
  for i = 0; i < 4; i = i + 1 {
    if res_sing2.beta[i] == 0.0 {
      inf_cnt2 += 1
    }
  }
  assert_eq(inf_cnt2, 2)

  // 3. Cyclic 4x4 permutation matrix (stress-tests exceptional shifts!)
  let perm = @matrix.Matrix::from_rows([
    [0.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
  ])
  let id4 = @matrix.Matrix::identity(4)
  let res_perm = @linalg.qz(perm, id4)
  assert_qz_invariants(perm, id4, res_perm, 1.0e-10)
  let got_perm = Array::makei(4, fn(i) {
    @complex.Complex::new(
      res_perm.alpha_re[i] / res_perm.beta[i],
      res_perm.alpha_im[i] / res_perm.beta[i],
    )
  })
  assert_eigenvalues_match(
    got_perm,
    [
      @complex.Complex::from_real(1.0),
      @complex.Complex::from_real(-1.0),
      @complex.Complex::new(0.0, 1.0),
      @complex.Complex::new(0.0, -1.0),
    ],
    1.0e-10,
  )

  // 4. Edge cases: 1x1, 0x0, B = 0, dimension mismatch
  let res_1 = @linalg.qz(
    @matrix.Matrix::from_rows([[6.0]]),
    @matrix.Matrix::from_rows([[-2.0]]),
  )
  assert_qz_invariants(
    @matrix.Matrix::from_rows([[6.0]]),
    @matrix.Matrix::from_rows([[-2.0]]),
    res_1,
    1.0e-12,
  )
  assert_true((res_1.alpha_re[0] / res_1.beta[0] - -3.0).abs() < 1.0e-12)
  assert_true(res_1.beta[0] > 0.0)

  let res_0 = @linalg.qz(@matrix.Matrix::zeros(0, 0), @matrix.Matrix::zeros(0, 0))
  assert_eq(res_0.beta.length(), 0)

  let res_b0 = @linalg.qz(a_rep, @matrix.Matrix::zeros(4, 4))
  assert_qz_invariants(a_rep, @matrix.Matrix::zeros(4, 4), res_b0, 1.0e-10)
  for i = 0; i < 4; i = i + 1 {
    assert_eq(res_b0.beta[i], 0.0)
  }

  let mut caught_dim = false
  try {
    let _ = @linalg.qz(@matrix.Matrix::zeros(3, 3), @matrix.Matrix::zeros(4, 4))
  } catch {
    @numeric.InvalidDimension(_) => caught_dim = true
    _ => ()
  }
  assert_true(caught_dim)
}

///|
test "linalg::qz stress test on 12x12 mixed pair, 2x2 blocks, A=0, and scaled pairs" {
  // 1. 12x12 general non-symmetric pair with mixed real & complex eigenvalues
  let n = 12
  let a12 = @matrix.Matrix::from_fn(n, n, fn(i, j) {
    if i == j {
      (i - 5).to_double() * 0.7
    } else if i % 2 == 0 && j == i + 1 {
      -2.5 - 0.3 * i.to_double()
    } else if i % 2 == 1 && j == i - 1 {
      2.5 + 0.3 * (i - 1).to_double()
    } else {
      0.2 * @math.sin((i + 1).to_double() * (j + 2).to_double())
    }
  })
  let b12 = @matrix.Matrix::from_fn(n, n, fn(i, j) {
    if i == j {
      3.0 + 0.25 * (i % 4).to_double()
    } else {
      0.15 * @math.cos((i + 2).to_double() * (j + 1).to_double())
    }
  })
  let res12 = @linalg.qz(a12, b12)
  assert_qz_invariants(a12, b12, res12, 1.0e-10)
  let ref12 = @linalg.eig_values(@linalg.inv(b12).mat_mul(a12))
  let got12 = Array::makei(n, fn(i) {
    @complex.Complex::new(
      res12.alpha_re[i] / res12.beta[i],
      res12.alpha_im[i] / res12.beta[i],
    )
  })
  assert_eigenvalues_match(got12, ref12, 1.0e-9)

  // 2. 6x6 pair with T[0, 0] == 0 and T[2, 2] == 0 inside an unreduced Hessenberg S
  let s_hess = @matrix.Matrix::from_rows([
    [1.0, 2.0, -1.0, 0.5, 0.3, -0.2],
    [1.5, 0.5, 1.2, -0.4, 0.2, 0.7],
    [0.0, 2.1, -0.8, 1.3, -0.5, 0.4],
    [0.0, 0.0, 1.7, 2.2, 0.9, -0.6],
    [0.0, 0.0, 0.0, 1.4, -1.1, 1.8],
    [0.0, 0.0, 0.0, 0.0, 1.9, 0.6],
  ])
  let t_mid0 = @matrix.Matrix::from_rows([
    [0.0, 1.1, 0.3, -0.2, 0.4, 0.1],
    [0.0, 2.0, -0.5, 0.7, -0.1, 0.2],
    [0.0, 0.0, 0.0, 1.5, 0.6, -0.3],
    [0.0, 0.0, 0.0, 2.5, -0.4, 0.8],
    [0.0, 0.0, 0.0, 0.0, 1.8, 0.5],
    [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
  ])
  let res_mid0 = @linalg.qz(s_hess, t_mid0)
  assert_qz_invariants(s_hess, t_mid0, res_mid0, 1.0e-10)
  let mut inf_mid = 0
  for i = 0; i < 6; i = i + 1 {
    if res_mid0.beta[i] == 0.0 {
      inf_mid += 1
    }
  }
  assert_eq(inf_mid, 2)

  // 3. Direct 2x2 real & complex blocks
  let a2r = @matrix.Matrix::from_rows([[2.0, 1.0], [1.0, 3.0]])
  let b2r = @matrix.Matrix::from_rows([[1.0, 0.2], [0.0, 2.0]])
  let res2r = @linalg.qz(a2r, b2r)
  assert_qz_invariants(a2r, b2r, res2r, 1.0e-11)
  assert_true(res2r.s.unsafe_get(1, 0).abs() < 1.0e-11)

  let a2c = @matrix.Matrix::from_rows([[1.0, -4.0], [4.0, 1.0]])
  let b2c = @matrix.Matrix::from_rows([[2.0, 0.5], [0.0, 2.0]])
  let res2c = @linalg.qz(a2c, b2c)
  assert_qz_invariants(a2c, b2c, res2c, 1.0e-11)
  assert_true(res2c.alpha_im[0].abs() > 1.0)
  assert_true((res2c.alpha_im[0] + res2c.alpha_im[1]).abs() < 1.0e-12)

  // 4. A = 0 with nonsingular B
  let z4 = @matrix.Matrix::zeros(4, 4)
  let b4 = @matrix.Matrix::from_rows([
    [2.0, 1.0, 0.0, 0.5],
    [-1.0, 3.0, 0.5, 0.0],
    [0.2, -0.3, 4.0, 1.0],
    [0.0, 0.4, -0.5, 2.5],
  ])
  let res_a0 = @linalg.qz(z4, b4)
  assert_qz_invariants(z4, b4, res_a0, 1.0e-11)
  for i = 0; i < 4; i = i + 1 {
    assert_true(res_a0.alpha_re[i].abs() < 1.0e-12)
    assert_true(res_a0.beta[i] > 0.0)
  }

  // 5. Large-vs-small scale pair (A ~ 1e5, B ~ 1e-4)
  let a_sc = a2r.scale(1.0e5)
  let b_sc = b2r.scale(1.0e-4)
  let res_sc = @linalg.qz(a_sc, b_sc)
  assert_qz_invariants(a_sc, b_sc, res_sc, 1.0e-10)
}
