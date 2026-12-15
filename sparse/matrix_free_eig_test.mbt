///|
fn assert_mfeig_close(actual : Double, expected : Double, tol : Double) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort(
      "expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})",
    )
  }
}

///|
test "lobpcg real symmetric matrix-free with and without preconditioner" {
  let n = 36
  let k = 5
  // Tridiagonal 1D quantum harmonic oscillator Hamiltonian:
  // H_{ii} = 2.0 + 0.05 * (i - n/2)^2, H_{i,i+1} = H_{i+1,i} = -1.0
  let diag = Array::makei(n, fn(i) {
    let d = (i - n / 2).to_double()
    2.0 + 0.05 * d * d
  })
  let h_dense = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    h_dense.unsafe_set(i, i, diag[i])
    if i + 1 < n {
      h_dense.unsafe_set(i, i + 1, -1.0)
      h_dense.unsafe_set(i + 1, i, -1.0)
    }
  }
  let ref_eig = @linalg.eigh(h_dense)
  let mv = fn(v : Array[Double]) -> Array[Double] raise @numeric.NumericError {
    if v.length() != n {
      raise @numeric.InvalidDimension("bad len")
    }
    Array::makei(n, fn(i) {
      let mut s = diag[i] * v[i]
      if i > 0 {
        s -= v[i - 1]
      }
      if i + 1 < n {
        s -= v[i + 1]
      }
      s
    })
  }
  let precond = fn(r : Array[Double]) -> Array[Double] raise @numeric.NumericError {
    if r.length() != n {
      raise @numeric.InvalidDimension("bad len")
    }
    Array::makei(n, fn(i) { r[i] / diag[i] })
  }
  // Without preconditioner
  let res_plain = @sparse.lobpcg(mv, n, k, tol=1.0e-9, max_iter=200)
  if !res_plain.converged {
    abort("lobpcg (unpreconditioned) did not converge in \{res_plain.n_iter} iters")
  }
  for j = 0; j < k; j = j + 1 {
    assert_mfeig_close(res_plain.values[j], ref_eig.eigenvalues[j], 1.0e-8)
  }
  // With Jacobi preconditioner and explicit x0
  let x0 = @matrix.Matrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    x0.unsafe_set(n / 2 - 2 + j, j, 1.0)
  }
  let res_pre = @sparse.lobpcg(mv, n, k, precond~, x0~, tol=1.0e-9, max_iter=200)
  if !res_pre.converged {
    abort("lobpcg (preconditioned) did not converge in \{res_pre.n_iter} iters")
  }
  for j = 0; j < k; j = j + 1 {
    assert_mfeig_close(res_pre.values[j], ref_eig.eigenvalues[j], 1.0e-8)
    let vj = res_pre.vectors.get_col(j)
    let avj = mv(vj)
    let mut rsq = 0.0
    for i = 0; i < n; i = i + 1 {
      let diff = avj[i] - res_pre.values[j] * vj[i]
      rsq += diff * diff
    }
    assert_mfeig_close(rsq.sqrt(), 0.0, 1.0e-8)
  }
  // Verify V^T * V == I_k
  let vtv = res_pre.vectors.transpose().mat_mul(res_pre.vectors)
  for i = 0; i < k; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      assert_mfeig_close(vtv.get(i, j), if i == j { 1.0 } else { 0.0 }, 1.0e-12)
    }
  }
}

///|
test "lobpcg_complex and davidson_complex standard Hermitian eigenproblem" {
  let n = 28
  let k = 4
  // Plane-wave-like diagonally dominant complex Hermitian matrix:
  // H_{ii} = 0.4 * (i + 1)^1.6, H_{ij} = 0.25 * exp(i * 0.7 * (i - j)) / (1 + |i - j|^2)
  let h_mat = @matrix.ComplexMatrix::zeros(n, n)
  let diag_h = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let di = 0.4 * @math.pow((i + 1).to_double(), 1.6)
    diag_h[i] = di
    h_mat.unsafe_set_parts(i, i, di, 0.0)
    for j = i + 1; j < n; j = j + 1 {
      let d = (j - i).to_double()
      let amp = 0.25 / (1.0 + d * d)
      let ang = 0.7 * d
      let re = amp * @math.cos(ang)
      let im = amp * @math.sin(ang)
      h_mat.unsafe_set_parts(i, j, re, im)
      h_mat.unsafe_set_parts(j, i, re, -im)
    }
  }
  let ref_eig = @linalg.eigh_complex(h_mat)
  let h_mv = fn(v : Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError {
    h_mat.mat_vec(v)
  }
  let precond = fn(r : Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError {
    if r.length() != n {
      raise @numeric.InvalidDimension("bad len")
    }
    Array::makei(n, fn(i) { r[i].scale(1.0 / diag_h[i]) })
  }
  // 1. lobpcg_complex
  let res_lob = @sparse.lobpcg_complex(h_mv, n, k, precond~, tol=1.0e-9, max_iter=200)
  if !res_lob.converged {
    abort("lobpcg_complex did not converge in \{res_lob.iterations} iters")
  }
  for j = 0; j < k; j = j + 1 {
    assert_mfeig_close(res_lob.eigenvalues[j], ref_eig.values[j], 1.0e-8)
  }
  let vhv_lob = res_lob.eigenvectors.adjoint().mat_mul(res_lob.eigenvectors)
  for i = 0; i < k; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      let z = vhv_lob.get(i, j)
      assert_mfeig_close(z.re, if i == j { 1.0 } else { 0.0 }, 1.0e-11)
      assert_mfeig_close(z.im, 0.0, 1.0e-11)
    }
  }
  // 2. davidson_complex with forced subspace restart (max_subspace = 10)
  let res_dav = @sparse.davidson_complex(
    h_mv,
    diag_h,
    n,
    k,
    max_subspace=10,
    tol=1.0e-9,
    max_iter=200,
  )
  if !res_dav.converged {
    abort("davidson_complex did not converge in \{res_dav.iterations} iters")
  }
  for j = 0; j < k; j = j + 1 {
    assert_mfeig_close(res_dav.eigenvalues[j], ref_eig.values[j], 1.0e-8)
    // Verify eigenvector residual ||H v - e v||
    let vj = Array::makei(n, i => res_dav.eigenvectors.get(i, j))
    let hvj = h_mv(vj)
    let mut rsq = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = hvj[i] - vj[i].scale(res_dav.eigenvalues[j])
      rsq += d.norm_sq()
    }
    assert_mfeig_close(rsq.sqrt(), 0.0, 1.0e-8)
  }
}

///|
test "davidson_complex generalized Hermitian eigenproblem H * psi = e * S * psi" {
  let n = 20
  let k = 4
  // Build Hermitian H and Hermitian positive definite overlap S
  let h_mat = @matrix.ComplexMatrix::zeros(n, n)
  let s_mat = @matrix.ComplexMatrix::zeros(n, n)
  let diag_h = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let di = 1.0 + 0.6 * (i * i).to_double() / 4.0
    diag_h[i] = di
    h_mat.unsafe_set_parts(i, i, di, 0.0)
    s_mat.unsafe_set_parts(i, i, 1.2 + 0.02 * i.to_double(), 0.0)
    for j = i + 1; j < n; j = j + 1 {
      let d = (j - i).to_double()
      let h_amp = 0.3 / (1.0 + d * d)
      let h_re = h_amp * @math.cos(0.5 * d)
      let h_im = h_amp * @math.sin(0.5 * d)
      h_mat.unsafe_set_parts(i, j, h_re, h_im)
      h_mat.unsafe_set_parts(j, i, h_re, -h_im)
      if j - i <= 2 {
        let s_amp = 0.12 / d
        let s_re = s_amp * @math.cos(0.4 * d)
        let s_im = s_amp * @math.sin(0.4 * d)
        s_mat.unsafe_set_parts(i, j, s_re, s_im)
        s_mat.unsafe_set_parts(j, i, s_re, -s_im)
      }
    }
  }
  let ref_gen = @linalg.eigh_complex_generalized(h_mat, s_mat)
  let h_mv = fn(v : Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError {
    h_mat.mat_vec(v)
  }
  let s_mv = fn(v : Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError {
    s_mat.mat_vec(v)
  }
  let res = @sparse.davidson_complex(
    h_mv,
    diag_h,
    n,
    k,
    b_matvec=s_mv,
    max_subspace=10,
    tol=1.0e-9,
    max_iter=200,
  )
  if !res.converged {
    abort("generalized davidson_complex did not converge in \{res.iterations} iters")
  }
  for j = 0; j < k; j = j + 1 {
    assert_mfeig_close(res.eigenvalues[j], ref_gen.values[j], 1.0e-8)
    let vj = Array::makei(n, i => res.eigenvectors.get(i, j))
    let hvj = h_mv(vj)
    let svj = s_mv(vj)
    let mut rsq = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = hvj[i] - svj[i].scale(res.eigenvalues[j])
      rsq += d.norm_sq()
    }
    assert_mfeig_close(rsq.sqrt(), 0.0, 1.0e-8)
  }
  // Verify S-orthonormality V^H * S * V == I_k
  let vhsv = res.eigenvectors.adjoint().mat_mul(s_mat).mat_mul(res.eigenvectors)
  for i = 0; i < k; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      let z = vhsv.get(i, j)
      assert_mfeig_close(z.re, if i == j { 1.0 } else { 0.0 }, 1.0e-10)
      assert_mfeig_close(z.im, 0.0, 1.0e-10)
    }
  }
}
