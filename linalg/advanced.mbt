///|
/// Advanced dense linear algebra: multi-RHS solve, generalized symmetric eigenproblem,
/// and Padé(6,6) scaling-and-squaring matrix exponential `expm`.

///|
/// Solves `A * X = B` for multiple right-hand side columns `B` (`n x k`) using a single LU factorization.
pub fn solve_matrix(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || b.rows() != a.rows() {
    raise @numeric.InvalidDimension("solve_matrix: incompatible shapes")
  }
  let n = a.rows()
  let k = b.cols()
  let fac = lu(a)
  let out = @matrix.Matrix::zeros(n, k)
  for col = 0; col < k; col = col + 1 {
    let rhs = b.get_col(col)
    let x = lu_solve(fac, rhs)
    for row = 0; row < n; row = row + 1 {
      out.unsafe_set(row, col, x[row])
    }
  }
  out
}

///|
/// Generalized symmetric eigenvalue decomposition `A * v = lambda * B * v` for symmetric `A`
/// and symmetric positive definite `B`. Reduces via Cholesky `B = L * L^T` to standard
/// symmetric problem `(L^-1 A L^-T) y = lambda y`, returning ascending eigenvalues and
/// B-orthonormal eigenvectors (`V^T * B * V = I`).
pub fn eigh_generalized(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> EighResult raise @numeric.NumericError {
  if !a.is_square() || !b.is_square() || a.rows() != b.rows() {
    raise @numeric.InvalidDimension("eigh_generalized: A and B must be square of equal size")
  }
  let n = a.rows()
  let chol = cholesky(b)
  let l_inv = inv(chol.l)
  let c_mat = l_inv.mat_mul(a).mat_mul(l_inv.transpose())
  let std_eig = eigh(c_mat)
  let vecs = l_inv.transpose().mat_mul(std_eig.eigenvectors)
  for j = 0; j < n; j = j + 1 {
    let mut max_i = 0
    for i = 1; i < n; i = i + 1 {
      if vecs.unsafe_get(i, j).abs() > vecs.unsafe_get(max_i, j).abs() {
        max_i = i
      }
    }
    if vecs.unsafe_get(max_i, j) < 0.0 {
      for i = 0; i < n; i = i + 1 {
        vecs.unsafe_set(i, j, -vecs.unsafe_get(i, j))
      }
    }
  }
  { eigenvalues: std_eig.eigenvalues, eigenvectors: vecs }
}

///|
/// Matrix exponential `exp(A)` via Higham scaling-and-squaring with diagonal Padé(6,6) approximant.
pub fn expm(a : @matrix.Matrix) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("expm: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let norm_a = a.norm_1()
  let mut s = 0
  let mut scale = 1.0
  while norm_a / scale > 0.5 {
    s += 1
    scale *= 2.0
  }
  let a1 = a.scale(1.0 / scale)
  let eye = @matrix.Matrix::identity(n)
  let a2 = a1.mat_mul(a1)
  let a4 = a2.mat_mul(a2)
  let a6 = a4.mat_mul(a2)
  let b0 = 1.0
  let b1 = 0.5
  let b2 = 5.0 / 44.0
  let b3 = 1.0 / 66.0
  let b4 = 1.0 / 792.0
  let b5 = 1.0 / 15840.0
  let b6 = 1.0 / 665280.0
  let u_even = eye.scale(b1).add(a2.scale(b3)).add(a4.scale(b5))
  let u = a1.mat_mul(u_even)
  let v = eye.scale(b0).add(a2.scale(b2)).add(a4.scale(b4)).add(a6.scale(b6))
  let mut r = solve_matrix(v.sub(u), v.add(u))
  for _i = 0; _i < s; _i = _i + 1 {
    r = r.mat_mul(r)
  }
  r
}
