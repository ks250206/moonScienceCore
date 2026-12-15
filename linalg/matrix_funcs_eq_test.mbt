///|
fn assert_mfe_close(actual : Double, expected : Double, tol : Double) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort(
      "expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})",
    )
  }
}

///|
fn assert_mat_close(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  tol : Double,
) -> Unit {
  let diff = a.sub(b) catch { _ => abort("shape mismatch") }
  let err = diff.frobenius_norm()
  let scale = 1.0 + b.frobenius_norm()
  if !@numeric.is_finite(err) || !(err <= tol * scale) {
    abort("matrix mismatch: frobenius err=\{err}, tol=\{tol * scale}")
  }
}

///|
fn assert_cmat_close(
  a : @matrix.ComplexMatrix,
  b : @matrix.ComplexMatrix,
  tol : Double,
) -> Unit {
  let diff = a.sub(b) catch { _ => abort("complex shape mismatch") }
  let err = diff.frobenius_norm()
  let scale = 1.0 + b.frobenius_norm()
  if !@numeric.is_finite(err) || !(err <= tol * scale) {
    abort("complex matrix mismatch: frobenius err=\{err}, tol=\{tol * scale}")
  }
}

///|
test "logm SPD, orthogonal-perturbed, and general non-symmetric matrices" {
  // 1. SPD matrix
  let spd = @matrix.Matrix::from_rows([
    [4.0, 1.2, -0.5, 0.3],
    [1.2, 3.5, 0.8, -0.4],
    [-0.5, 0.8, 2.8, 0.6],
    [0.3, -0.4, 0.6, 5.0],
  ])
  let l_spd = @linalg.logm(spd)
  assert_mat_close(@linalg.expm(l_spd), spd, 1.0e-12)
  assert_mat_close(l_spd, l_spd.transpose(), 1.0e-13)

  // 2. Orthogonal rotation + perturbation (complex conjugate eigenvalues)
  let th = 1.15
  let c = @math.cos(th)
  let s = @math.sin(th)
  let rot = @matrix.Matrix::from_rows([
    [c, -s, 0.0],
    [s, c, 0.0],
    [0.0, 0.0, 2.5],
  ])
  let l_rot = @linalg.logm(rot)
  assert_mfe_close(l_rot.get(0, 0), 0.0, 1.0e-12)
  assert_mfe_close(l_rot.get(0, 1), -th, 1.0e-12)
  assert_mfe_close(l_rot.get(1, 0), th, 1.0e-12)
  assert_mfe_close(l_rot.get(2, 2), @math.ln(2.5), 1.0e-12)
  assert_mat_close(@linalg.expm(l_rot), rot, 1.0e-12)

  // 3. General non-symmetric 4x4 with both real and complex eigenvalues
  let gen = @matrix.Matrix::from_rows([
    [2.5, -1.8, 0.7, -0.3],
    [1.4, 2.2, -0.9, 0.5],
    [0.2, 0.4, 3.1, -1.2],
    [-0.1, 0.3, 0.8, 2.9],
  ])
  let l_gen = @linalg.logm(gen)
  assert_mat_close(@linalg.expm(l_gen), gen, 1.0e-11)

  // 4. Orthogonal-perturbed 4x4 matrix (e.g. near-rotation with non-normal upper coupling)
  let orth_pert = @matrix.Matrix::from_rows([
    [0.6, -0.8, 0.35, -0.2],
    [0.8, 0.6, -0.15, 0.4],
    [0.0, 0.0, 1.8, -0.9],
    [0.0, 0.0, 0.9, 1.8],
  ])
  let l_op = @linalg.logm(orth_pert)
  assert_mat_close(@linalg.expm(l_op), orth_pert, 1.0e-11)

  // 5. Complex-conjugate eigenvalues extremely close to the negative real axis (cancellation-safe sqrt)
  let near_neg = @matrix.Matrix::from_rows([[-1.0, -1.0e-8], [1.0e-8, -1.0]])
  let l_near = @linalg.logm(near_neg)
  assert_mat_close(@linalg.expm(l_near), near_neg, 1.0e-11)
}

///|
test "polar and polar_complex decompositions" {
  // Real tall 5x3 matrix
  let a_tall = @matrix.Matrix::from_rows([
    [1.2, -0.5, 0.8],
    [0.3, 2.1, -1.1],
    [-0.9, 0.7, 1.5],
    [1.4, 0.2, -0.6],
    [-0.4, 1.3, 0.9],
  ])
  let (u_t, p_t) = @linalg.polar(a_tall)
  assert_mat_close(u_t.mat_mul(p_t), a_tall, 1.0e-12)
  assert_mat_close(
    u_t.transpose().mat_mul(u_t),
    @matrix.Matrix::identity(3),
    1.0e-12,
  )
  assert_mat_close(p_t, p_t.transpose(), 1.0e-13)
  let e_pt = @linalg.eigh(p_t)
  for ev in e_pt.eigenvalues {
    if ev < -1.0e-12 {
      abort("polar P not PSD: \{ev}")
    }
  }

  // Real square 3x3 matrix (Kabsch / Löwdin style)
  let a_sq = @matrix.Matrix::from_rows([
    [2.0, -1.0, 0.5],
    [1.2, 1.8, -0.7],
    [-0.4, 0.9, 2.3],
  ])
  let (u_s, p_s) = @linalg.polar(a_sq)
  assert_mat_close(u_s.mat_mul(p_s), a_sq, 1.0e-12)
  assert_mat_close(
    u_s.transpose().mat_mul(u_s),
    @matrix.Matrix::identity(3),
    1.0e-12,
  )

  // Real wide 3x5 matrix
  let a_wide = a_tall.transpose()
  let (u_w, p_w) = @linalg.polar(a_wide)
  assert_mat_close(u_w.mat_mul(p_w), a_wide, 1.0e-12)
  assert_mat_close(
    u_w.mat_mul(u_w.transpose()),
    @matrix.Matrix::identity(3),
    1.0e-12,
  )
  assert_mat_close(p_w, p_w.transpose(), 1.0e-13)

  // Complex 4x3 tall matrix
  let ac = @matrix.ComplexMatrix::from_rows([
    [
      @complex.Complex::new(1.0, 0.5),
      @complex.Complex::new(-0.3, 1.2),
      @complex.Complex::new(0.4, -0.7),
    ],
    [
      @complex.Complex::new(0.8, -0.9),
      @complex.Complex::new(1.5, 0.2),
      @complex.Complex::new(-0.6, 0.5),
    ],
    [
      @complex.Complex::new(-1.1, 0.3),
      @complex.Complex::new(0.4, -0.8),
      @complex.Complex::new(1.3, 0.6),
    ],
    [
      @complex.Complex::new(0.2, 1.1),
      @complex.Complex::new(-0.7, 0.4),
      @complex.Complex::new(0.9, -1.0),
    ],
  ])
  let (uc, pc) = @linalg.polar_complex(ac)
  assert_cmat_close(uc.mat_mul(pc), ac, 1.0e-12)
  assert_cmat_close(
    uc.adjoint().mat_mul(uc),
    @matrix.ComplexMatrix::identity(3),
    1.0e-12,
  )
  if !pc.is_hermitian(tol=1.0e-12) {
    abort("polar_complex P is not Hermitian")
  }
  let ec = @linalg.eigh_complex(pc)
  for ev in ec.values {
    if ev < -1.0e-12 {
      abort("polar_complex P not PSD: \{ev}")
    }
  }
}

///|
test "solve_sylvester, solve_lyapunov, and solve_discrete_lyapunov" {
  // Sylvester A*X + X*B = Q with complex eigenvalues in both A (4x4) and B (3x3)
  let a = @matrix.Matrix::from_rows([
    [-1.2, 2.3, 0.5, -0.4],
    [-2.3, -1.2, 0.8, 0.3],
    [0.1, -0.2, -2.5, 1.1],
    [0.3, 0.4, -0.7, -1.9],
  ])
  let b = @matrix.Matrix::from_rows([
    [-0.8, 1.5, 0.2],
    [-1.5, -0.8, -0.4],
    [0.3, 0.1, -3.0],
  ])
  let q_syl = @matrix.Matrix::from_rows([
    [1.0, -2.0, 0.5],
    [0.7, 1.3, -1.1],
    [-0.9, 0.4, 2.2],
    [1.5, -0.6, 0.8],
  ])
  let x_syl = @linalg.solve_sylvester(a, b, q_syl)
  let res_syl = a.mat_mul(x_syl).add(x_syl.mat_mul(b)).sub(q_syl)
  assert_mfe_close(res_syl.frobenius_norm(), 0.0, 1.0e-12)

  // Continuous Lyapunov A*X + X*A^T = Q
  let q_lyap = @matrix.Matrix::from_rows([
    [2.0, 0.5, -0.3, 0.1],
    [0.5, 3.0, 0.4, -0.2],
    [-0.3, 0.4, 1.5, 0.6],
    [0.1, -0.2, 0.6, 2.5],
  ])
  let x_lyap = @linalg.solve_lyapunov(a, q_lyap)
  let res_lyap = a
    .mat_mul(x_lyap)
    .add(x_lyap.mat_mul(a.transpose()))
    .sub(q_lyap)
  assert_mfe_close(res_lyap.frobenius_norm(), 0.0, 1.0e-12)
  assert_mat_close(x_lyap, x_lyap.transpose(), 1.0e-12)

  // Discrete Lyapunov A*X*A^T - X + Q = 0 (including complex eigenvalues and one near -1)
  let ad = @matrix.Matrix::from_rows([
    [0.5, -0.6, 0.2, -0.1],
    [0.6, 0.5, -0.1, 0.15],
    [0.05, -0.05, -0.95, 0.1],
    [-0.08, 0.04, 0.0, 0.4],
  ])
  let x_dlyap = @linalg.solve_discrete_lyapunov(ad, q_lyap)
  let res_dlyap = ad
    .mat_mul(x_dlyap)
    .mat_mul(ad.transpose())
    .sub(x_dlyap)
    .add(q_lyap)
  assert_mfe_close(res_dlyap.frobenius_norm(), 0.0, 1.0e-12)
  assert_mat_close(x_dlyap, x_dlyap.transpose(), 1.0e-12)
}

///|
test "solve_care and solve_dare Riccati equations" {
  // 1. CARE analytic double integrator: A=[[0,1],[0,0]], B=[[0],[1]], Q=I, R=[[1]]
  // Exact solution: P = [[sqrt(3), 1], [1, sqrt(3)]]
  let a2 = @matrix.Matrix::from_rows([[0.0, 1.0], [0.0, 0.0]])
  let b2 = @matrix.Matrix::from_rows([[0.0], [1.0]])
  let q2 = @matrix.Matrix::identity(2)
  let r1 = @matrix.Matrix::identity(1)
  let p2 = @linalg.solve_care(a2, b2, q2, r1)
  let s3 = 3.0.sqrt()
  assert_mfe_close(p2.get(0, 0), s3, 1.0e-12)
  assert_mfe_close(p2.get(0, 1), 1.0, 1.0e-12)
  assert_mfe_close(p2.get(1, 0), 1.0, 1.0e-12)
  assert_mfe_close(p2.get(1, 1), s3, 1.0e-12)

  // 2. General 4x4 unstable CARE with 2 inputs and complex eigenvalues
  let a4 = @matrix.Matrix::from_rows([
    [0.5, 1.5, 0.2, 0.0],
    [-1.5, 0.5, 0.0, 0.3],
    [0.0, 0.1, -0.4, 1.0],
    [0.2, 0.0, 0.0, 0.8],
  ])
  let b4 = @matrix.Matrix::from_rows([
    [1.0, 0.0],
    [0.2, 0.5],
    [0.0, 1.0],
    [0.5, -0.3],
  ])
  let q4 = @matrix.Matrix::from_rows([
    [2.0, 0.2, 0.0, 0.0],
    [0.2, 1.5, 0.1, 0.0],
    [0.0, 0.1, 3.0, -0.2],
    [0.0, 0.0, -0.2, 1.0],
  ])
  let r2 = @matrix.Matrix::from_rows([[1.5, 0.2], [0.2, 0.8]])
  let p_care = @linalg.solve_care(a4, b4, q4, r2)
  let g4 = b4.mat_mul(@linalg.solve_matrix(r2, b4.transpose()))
  let res_care = a4
    .transpose()
    .mat_mul(p_care)
    .add(p_care.mat_mul(a4))
    .sub(p_care.mat_mul(g4).mat_mul(p_care))
    .add(q4)
  assert_mfe_close(res_care.frobenius_norm(), 0.0, 1.0e-11)
  assert_mat_close(p_care, p_care.transpose(), 1.0e-13)
  // Verify closed-loop A - G*P is Hurwitz stable (all Re(lambda) < 0)
  let cl_care = a4.sub(g4.mat_mul(p_care))
  for ev in @linalg.eig_values(cl_care) {
    if !(ev.re < 0.0) {
      abort("CARE closed-loop eigenvalue not stable: \{ev.re}")
    }
  }

  // 3. DARE on 4x4 unstable discrete system with 2 inputs
  let ad4 = @matrix.Matrix::from_rows([
    [1.1, 0.4, 0.1, 0.0],
    [-0.3, 1.05, 0.0, 0.2],
    [0.0, 0.1, 0.85, 0.3],
    [0.15, 0.0, -0.1, 1.2],
  ])
  let p_dare = @linalg.solve_dare(ad4, b4, q4, r2)
  let s_dare = r2.add(b4.transpose().mat_mul(p_dare).mat_mul(b4))
  let k_dare = @linalg.solve_matrix(
    s_dare,
    b4.transpose().mat_mul(p_dare).mat_mul(ad4),
  )
  let res_dare = ad4
    .transpose()
    .mat_mul(p_dare)
    .mat_mul(ad4)
    .sub(p_dare)
    .sub(ad4.transpose().mat_mul(p_dare).mat_mul(b4).mat_mul(k_dare))
    .add(q4)
  assert_mfe_close(res_dare.frobenius_norm(), 0.0, 1.0e-11)
  assert_mat_close(p_dare, p_dare.transpose(), 1.0e-13)
  // Verify closed-loop Ad - B*K is Schur stable (all |lambda| < 1)
  let cl_dare = ad4.sub(b4.mat_mul(k_dare))
  for ev in @linalg.eig_values(cl_dare) {
    if !(ev.norm() < 1.0) {
      abort(
        "DARE closed-loop eigenvalue not Schur stable: |lambda|=\{ev.norm()}",
      )
    }
  }
}
