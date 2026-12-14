///|
test "sparse::gmres_ilu accelerates stiff non-symmetric advection-diffusion solve" {
  let n = 40
  let coo = @sparse.CooMatrix::new(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, 4.0)
    if i > 0 {
      coo.push(i, i - 1, -2.5)
    }
    if i < n - 1 {
      coo.push(i, i + 1, -0.5)
    }
    if i + 4 < n {
      coo.push(i, i + 4, -0.2)
    }
  }
  let a = coo.to_csr()
  let x_true = Array::makei(n, fn(i) { (i + 1).to_double() * 0.1 })
  let b = a.mat_vec(x_true)
  let res = @sparse.gmres_ilu(a, b, restart=20, tol=1.0e-12)
  assert_true(res.converged)
  for i = 0; i < n; i = i + 1 {
    assert_true(@numeric.approx_eq(res.x[i], x_true[i], atol=1.0e-10))
  }
}

///|
test "sparse::sparse_cholesky exact SPD 2D Laplacian solve with RCM reordering" {
  // 6x6 2D Poisson 5-point stencil (36 unknowns)
  let nx = 6
  let n = nx * nx
  let coo = @sparse.CooMatrix::new(n, n)
  for iy = 0; iy < nx; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = iy * nx + ix
      coo.push(id, id, 4.0)
      if ix > 0 {
        coo.push(id, id - 1, -1.0)
      }
      if ix + 1 < nx {
        coo.push(id, id + 1, -1.0)
      }
      if iy > 0 {
        coo.push(id, id - nx, -1.0)
      }
      if iy + 1 < nx {
        coo.push(id, id + nx, -1.0)
      }
    }
  }
  let a = coo.to_csr()
  let x_true = Array::makei(n, fn(i) {
    (i + 1).to_double() * 0.1 - 0.15 * (i % 5).to_double()
  })
  let b = a.mat_vec(x_true)
  let fac = @sparse.sparse_cholesky(a, reorder=true)
  let x = fac.solve(b)
  for i = 0; i < n; i = i + 1 {
    assert_true(@numeric.approx_eq(x[i], x_true[i], atol=1.0e-12))
  }
  // Also verify without reordering
  let x2 = @sparse.sparse_cholesky_solve(a, b, reorder=false)
  for i = 0; i < n; i = i + 1 {
    assert_true(@numeric.approx_eq(x2[i], x_true[i], atol=1.0e-12))
  }
}

///|
test "sparse::sparse_lu partial pivoting on non-symmetric matrix with zero diagonal" {
  // Includes zero diagonal entries requiring row pivoting
  let coo = @sparse.CooMatrix::new(5, 5)
  coo.push(0, 1, 2.0)
  coo.push(0, 4, -1.0)
  coo.push(1, 0, 3.0)
  coo.push(1, 2, 1.5)
  coo.push(2, 2, 4.0)
  coo.push(2, 3, -2.0)
  coo.push(3, 1, -1.0)
  coo.push(3, 3, 5.0)
  coo.push(3, 4, 2.0)
  coo.push(4, 0, 1.0)
  coo.push(4, 2, -0.5)
  coo.push(4, 4, 3.0)
  let a = coo.to_csr()
  let x_true = [1.5, -2.0, 0.75, 3.25, -0.5]
  let b = a.mat_vec(x_true)
  let fac = @sparse.sparse_lu(a)
  let x = fac.solve(b)
  for i = 0; i < 5; i = i + 1 {
    assert_true(@numeric.approx_eq(x[i], x_true[i], atol=1.0e-12))
  }
  // Verify multi-RHS reuse
  let x_true2 = [-1.0, 4.0, 2.0, -3.0, 1.0]
  let x2 = fac.solve(a.mat_vec(x_true2))
  for i = 0; i < 5; i = i + 1 {
    assert_true(@numeric.approx_eq(x2[i], x_true2[i], atol=1.0e-12))
  }
}
