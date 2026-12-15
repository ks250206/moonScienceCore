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

///|
test "sparse: large sparse_lu with fill-reducing ordering, SpGEMM quicksort, and Cholesky" {
  // 8x8 2D non-symmetric advection-diffusion (n=64 > 16 -> exercises min_degree_ordering + col_perm)
  let nx = 8
  let n = nx * nx
  let coo = @sparse.CooMatrix::new(n, n)
  for iy = 0; iy < nx; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = iy * nx + ix
      coo.push(id, id, 4.5)
      if ix > 0 { coo.push(id, id - 1, -1.6) }
      if ix + 1 < nx { coo.push(id, id + 1, -0.4) }
      if iy > 0 { coo.push(id, id - nx, -1.3) }
      if iy + 1 < nx { coo.push(id, id + nx, -0.7) }
    }
  }
  let a = coo.to_csr()
  let x_true = Array::makei(n, fn(i) { (i + 1).to_double() * 0.05 - 1.2 })
  let b = a.mat_vec(x_true)
  let lu_fac = @sparse.sparse_lu(a)
  let x_lu = lu_fac.solve(b)
  for i = 0; i < n; i = i + 1 {
    assert_true(@numeric.approx_eq(x_lu[i], x_true[i], atol=1.0e-11))
  }

  // Dense-row SpGEMM (> 40 nnz/row -> exercises hybrid quicksort path of sort_slice_ints & sort_slice_pairs)
  let m = 48
  let coo_d = @sparse.CooMatrix::new(m, m)
  for i = 0; i < m; i = i + 1 {
    for j = m - 1; j >= 0; j = j - 1 {
      if (i + j) % 2 == 0 || i == j {
        coo_d.push(i, j, ((i + 1) * (j + 1) % 7 + 1).to_double() * 0.25)
      }
    }
  }
  let ad = coo_d.to_csr()
  let ad_t = ad.transpose()
  let prod = ad.mat_mul(ad_t)
  assert_true(prod.to_dense().approx_eq(ad.to_dense().mat_mul(ad_t.to_dense()), atol=1.0e-10))
  // Verify SPD Cholesky on A * A^T + I
  let id_coo = @sparse.CooMatrix::new(m, m)
  for i = 0; i < m; i = i + 1 {
    id_coo.push(i, i, 1.0)
  }
  let spd = prod.add_scaled(id_coo.to_csr(), alpha=1.0, beta=1.0)
  let xv = Array::makei(m, fn(i) { (i - 20).to_double() * 0.1 })
  let bv = spd.mat_vec(xv)
  let xc = @sparse.sparse_cholesky_solve(spd, bv, reorder=true)
  for i = 0; i < m; i = i + 1 {
    assert_true(@numeric.approx_eq(xc[i], xv[i], atol=1.0e-10))
  }
  // Bounds safety on mat_vec_into, ic0_apply_into, ilu0_apply_into
  let tiny = FixedArray::make(1, 0.0)
  let bad_mv = try {
    spd.mat_vec_into(tiny, tiny)
    false
  } catch {
    _ => true
  }
  assert_true(bad_mv)
  let ic = @sparse.ic0(spd)
  let bad_ic = try {
    @sparse.ic0_apply_into(ic, tiny, tiny, tiny)
    false
  } catch {
    _ => true
  }
  assert_true(bad_ic)
  let ilu = @sparse.ilu0(spd)
  let bad_ilu = try {
    @sparse.ilu0_apply_into(ilu, tiny, tiny, tiny)
    false
  } catch {
    _ => true
  }
  assert_true(bad_ilu)
}
