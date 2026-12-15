///|
test "linalg: solve_matrix, eigh_generalized, expm, and null_space" {
  // Multi-RHS solve_matrix
  let a = @matrix.Matrix::from_rows([[3.0, 1.0], [1.0, 2.0]])
  let b = @matrix.Matrix::from_rows([[5.0, 1.0], [5.0, 0.0]])
  let x = @linalg.solve_matrix(a, b)
  assert_true(a.mat_mul(x).approx_eq(b, atol=1.0e-12))

  // Generalized symmetric eigenproblem A*v = lam*B*v
  let ga = @matrix.Matrix::from_rows([[6.0, 2.0], [2.0, 4.0]])
  let gb = @matrix.Matrix::from_rows([[2.0, 0.5], [0.5, 2.0]])
  let ge = @linalg.eigh_generalized(ga, gb)
  let v = ge.eigenvectors
  // Verify B-orthonormality: V^T * B * V = I and A * V = B * V * diag(w)
  assert_true(
    v
    .transpose()
    .mat_mul(gb)
    .mat_mul(v)
    .approx_eq(@matrix.Matrix::identity(2), atol=1.0e-11),
  )
  assert_true(
    ga
    .mat_mul(v)
    .approx_eq(
      gb.mat_mul(v).mat_mul(@matrix.Matrix::diag(ge.eigenvalues)),
      atol=1.0e-11,
    ),
  )

  // Matrix exponential of 2D skew-symmetric generator [[0, -theta], [theta, 0]] == rotation matrix!
  let theta = 0.7
  let gen = @matrix.Matrix::from_rows([[0.0, -theta], [theta, 0.0]])
  let rot = @linalg.expm(gen)
  let expected_rot = @matrix.Matrix::from_rows([
    [@math.cos(theta), -@math.sin(theta)],
    [@math.sin(theta), @math.cos(theta)],
  ])
  assert_true(rot.approx_eq(expected_rot, atol=1.0e-12))

  // Null space of rank-1 matrix [[1, 2, 3], [2, 4, 6]] has dimension 2
  let r1 = @matrix.Matrix::from_rows([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
  let ns = @linalg.null_space(r1)
  assert_eq(ns.shape(), (3, 2))
  assert_true(
    r1.mat_mul(ns).approx_eq(@matrix.Matrix::zeros(2, 2), atol=1.0e-11),
  )
}

///|
test "linalg: error paths for singular and non-SPD matrices" {
  let sing = @matrix.Matrix::from_rows([[1.0, 2.0], [2.0, 4.0]])
  assert_true(@numeric.approx_eq(@linalg.det(sing), 0.0, atol=1.0e-12))
  let lu_failed = try {
    ignore(@linalg.lu(sing))
    false
  } catch {
    @numeric.SingularMatrix(_) => true
    _ => false
  }
  assert_true(lu_failed)

  let non_spd = @matrix.Matrix::from_rows([[1.0, 2.0], [2.0, 1.0]])
  let chol_failed = try {
    ignore(@linalg.cholesky(non_spd))
    false
  } catch {
    @numeric.NotPositiveDefinite(_) => true
    _ => false
  }
  assert_true(chol_failed)
}
