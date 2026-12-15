///|
test "Descriptive stats, distributions, linregress, PCA, and hypothesis tests" {
  // Normal CDF/PPF roundtrip: P(Z <= 1.959964) ~= 0.975
  assert_true(
    @numeric.approx_eq(@stats.normal_cdf(1.959963984540054), 0.975, atol=1.0e-7),
  )
  assert_true(
    @numeric.approx_eq(@stats.normal_ppf(0.975), 1.959963984540054, atol=1.0e-7),
  )

  // Linear regression y = 3*x + 2
  let xs = [1.0, 2.0, 3.0, 4.0, 5.0]
  let ys = xs.map(fn(t) { 3.0 * t + 2.0 })
  let lr = @stats.linregress(xs, ys)
  assert_true(@numeric.approx_eq(lr.slope, 3.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(lr.intercept, 2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(lr.r_value, 1.0, atol=1.0e-12))

  // PCA on collinear 2D points along y = 2x: 1st component explains 100% variance
  let data = @matrix.Matrix::from_rows([
    [-2.0, -4.0],
    [-1.0, -2.0],
    [0.0, 0.0],
    [1.0, 2.0],
    [2.0, 4.0],
  ])
  let p = @stats.pca(data, n_components=2)
  assert_true(
    @numeric.approx_eq(p.explained_variance_ratio[0], 1.0, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(p.explained_variance_ratio[1], 0.0, atol=1.0e-12),
  )

  // Welch t-test detects clear difference between shifted groups
  let g1 = [1.0, 1.1, 0.9, 1.05, 0.95]
  let g2 = [5.0, 5.1, 4.9, 5.05, 4.95]
  let tt = @stats.ttest_ind(g1, g2)
  assert_true(tt.p_value < 1.0e-5)

  // Quickselect quantile parity across edge cases & duplicates
  let q_data = [5.0, 1.0, 3.0, 3.0, 9.0, 2.0, 7.0, 3.0, 8.0]
  assert_true(
    @numeric.approx_eq(@stats.quantile(q_data, 0.0), 1.0, atol=1.0e-14),
  )
  assert_true(
    @numeric.approx_eq(@stats.quantile(q_data, 0.25), 3.0, atol=1.0e-14),
  )
  assert_true(
    @numeric.approx_eq(@stats.quantile(q_data, 0.5), 3.0, atol=1.0e-14),
  )
  assert_true(
    @numeric.approx_eq(@stats.quantile(q_data, 0.75), 7.0, atol=1.0e-14),
  )
  assert_true(
    @numeric.approx_eq(@stats.quantile(q_data, 1.0), 9.0, atol=1.0e-14),
  )

  // Tall PCA (n >= 4 * p) eigh fast path matches cov_matrix total variance & projection
  let tall_rows : Array[Array[Double]] = []
  for i = 0; i < 40; i = i + 1 {
    let t = i.to_double() * 0.25
    tall_rows.push([t, 2.0 * t + @math.sin(t), -t + 0.5 * @math.cos(t)])
  }
  let tall_m = @matrix.Matrix::from_rows(tall_rows)
  let tall_pca = @stats.pca(tall_m, n_components=2)
  let cov = @stats.cov_matrix(tall_m)
  let tr_cov = cov.get(0, 0) + cov.get(1, 1) + cov.get(2, 2)
  let ratio_sum = tall_pca.explained_variance_ratio[0] +
    tall_pca.explained_variance_ratio[1]
  assert_true(ratio_sum > 0.99 && ratio_sum <= 1.0 + 1.0e-12)
  assert_true(
    tall_pca.explained_variance[0] + tall_pca.explained_variance[1] <=
    tr_cov + 1.0e-10,
  )
}

///|
test "PCA dual Gram (n < p), nullspace completion, transform, and row helpers" {
  // 20 x 63 wide feature matrix (n < p) exercising dual Gram fast path
  let n = 20
  let p = 63
  let rows : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let t = (i + 1).to_double() * 0.37
    let row = Array::make(p, 0.0)
    for j = 0; j < p; j = j + 1 {
      let f = (j + 1).to_double() * 0.19
      row[j] = @math.sin(t * f) +
        0.5 * @math.cos(0.7 * t - 0.3 * f) +
        0.02 * ((i * 7 + j * 13) % 11).to_double()
    }
    rows.push(row)
  }
  let x = @matrix.Matrix::from_rows(rows)

  // Compare against explicit 63 x 63 covariance eigendecomposition
  let cov = @stats.cov_matrix(x)
  let eig_cov = @linalg.eigh(cov)
  let mut total_cov_var = 0.0
  for j = 0; j < p; j = j + 1 {
    let ev = eig_cov.eigenvalues[j]
    if ev > 0.0 {
      total_cov_var += ev
    }
  }

  let k = 15
  let res = @stats.pca(x, n_components=k)
  for c = 0; c < k; c = c + 1 {
    let ref_ev = eig_cov.eigenvalues[p - 1 - c]
    assert_true(
      @numeric.approx_eq(res.explained_variance[c], ref_ev, atol=1.0e-10),
    )
    assert_true(
      @numeric.approx_eq(
        res.explained_variance_ratio[c],
        ref_ev / total_cov_var,
        atol=1.0e-10,
      ),
    )
    // Deterministic largest-magnitude sign canonicalization
    let mut max_abs = -1.0
    let mut max_val = 0.0
    for j = 0; j < p; j = j + 1 {
      let v = res.components.get(c, j)
      if v.abs() > max_abs {
        max_abs = v.abs()
        max_val = v
      }
    }
    assert_true(max_val >= 0.0)
  }

  // Orthonormality of components: V V^T = I_k
  for a = 0; a < k; a = a + 1 {
    for b = 0; b < k; b = b + 1 {
      let mut dot = 0.0
      for j = 0; j < p; j = j + 1 {
        dot += res.components.get(a, j) * res.components.get(b, j)
      }
      let target = if a == b { 1.0 } else { 0.0 }
      assert_true(@numeric.approx_eq(dot, target, atol=1.0e-11))
    }
  }

  // PcaResult::transform and PcaResult::transform_row match fitted scores
  let proj = res.transform(x)
  for i = 0; i < n; i = i + 1 {
    let row_proj = res.transform_row(rows[i])
    assert_eq(row_proj.length(), k)
    for c = 0; c < k; c = c + 1 {
      assert_true(
        @numeric.approx_eq(
          proj.get(i, c),
          res.transformed.get(i, c),
          atol=1.0e-12,
        ),
      )
      assert_true(
        @numeric.approx_eq(row_proj[c], res.transformed.get(i, c), atol=1.0e-12),
      )
    }
  }

  // Full-rank reconstruction on centered 20 x 63 data (rank <= n - 1 = 19)
  let res_full = @stats.pca(x, n_components=n - 1)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < p; j = j + 1 {
      let mut recon = res_full.mean[j]
      for c = 0; c < n - 1; c = c + 1 {
        recon += res_full.transformed.get(i, c) * res_full.components.get(c, j)
      }
      assert_true(@numeric.approx_eq(recon, x.get(i, j), atol=1.0e-10))
    }
  }

  // Nullspace completion when n_components > rank (n = 5, p = 10, k = 7)
  let small_rows : Array[Array[Double]] = []
  for i = 0; i < 5; i = i + 1 {
    let t = (i + 1).to_double()
    let row = Array::make(10, 0.0)
    for j = 0; j < 10; j = j + 1 {
      row[j] = @math.sin(t * (j + 1).to_double() * 0.4)
    }
    small_rows.push(row)
  }
  let small_x = @matrix.Matrix::from_rows(small_rows)
  let res_ns = @stats.pca(small_x, n_components=7)
  assert_eq(res_ns.components.rows(), 7)
  assert_eq(res_ns.components.cols(), 10)
  for c = 4; c < 7; c = c + 1 {
    assert_true(
      @numeric.approx_eq(res_ns.explained_variance[c], 0.0, atol=1.0e-12),
    )
    assert_true(
      @numeric.approx_eq(res_ns.explained_variance_ratio[c], 0.0, atol=1.0e-12),
    )
  }
  for a = 0; a < 7; a = a + 1 {
    for b = 0; b < 7; b = b + 1 {
      let mut dot = 0.0
      for j = 0; j < 10; j = j + 1 {
        dot += res_ns.components.get(a, j) * res_ns.components.get(b, j)
      }
      let target = if a == b { 1.0 } else { 0.0 }
      assert_true(@numeric.approx_eq(dot, target, atol=1.0e-11))
    }
  }

  // Primal path (n >= p) with transform_row and reconstruction
  let sq_rows : Array[Array[Double]] = []
  for i = 0; i < 12; i = i + 1 {
    let t = (i + 1).to_double() * 0.3
    let row = Array::make(8, 0.0)
    for j = 0; j < 8; j = j + 1 {
      row[j] = @math.cos(t * (j + 1).to_double() * 0.5) + 0.1 * t
    }
    sq_rows.push(row)
  }
  let sq_x = @matrix.Matrix::from_rows(sq_rows)
  let sq_pca = @stats.pca(sq_x)
  let sq_proj = sq_pca.transform(sq_x)
  for i = 0; i < 12; i = i + 1 {
    let r = sq_pca.transform_row(sq_rows[i])
    for c = 0; c < 8; c = c + 1 {
      assert_true(@numeric.approx_eq(r[c], sq_proj.get(i, c), atol=1.0e-12))
    }
    for j = 0; j < 8; j = j + 1 {
      let mut recon = sq_pca.mean[j]
      for c = 0; c < 8; c = c + 1 {
        recon += sq_pca.transformed.get(i, c) * sq_pca.components.get(c, j)
      }
      assert_true(@numeric.approx_eq(recon, sq_x.get(i, j), atol=1.0e-10))
    }
  }

  // StandardScaler::transform_row matches StandardScaler::transform bit-for-bit (incl. constant col)
  let sc_rows = [
    [1.3, 5.0, 10.7],
    [2.9, 5.0, 21.1],
    [3.7, 5.0, 33.9],
    [4.1, 5.0, 47.3],
    [5.8, 5.0, 61.2],
  ]
  let sc_m = @matrix.Matrix::from_rows(sc_rows)
  let scaler = @stats.StandardScaler::fit(sc_m)
  let sc_all = scaler.transform(sc_m)
  for i = 0; i < sc_rows.length(); i = i + 1 {
    let scaled_row = scaler.transform_row(sc_rows[i])
    assert_eq(scaled_row.length(), 3)
    for j = 0; j < 3; j = j + 1 {
      assert_eq(
        scaled_row[j].reinterpret_as_uint64(),
        sc_all.get(i, j).reinterpret_as_uint64(),
      )
    }
  }

  // Dimension mismatch errors on transform / transform_row helpers
  let mut mismatch_errors = 0
  ignore(res.transform(@matrix.Matrix::from_rows([[1.0, 2.0]]))) catch {
    _ => mismatch_errors += 1
  }
  ignore(res.transform_row([1.0, 2.0])) catch {
    _ => mismatch_errors += 1
  }
  ignore(scaler.transform_row([1.0, 2.0])) catch {
    _ => mismatch_errors += 1
  }
  assert_eq(mismatch_errors, 3)
}

///|
test "PCA scale invariance (8 x 20 scaled by 1e-13) and NaN/Inf rejection" {
  let n = 8
  let p = 20
  let scale = 1.0e-13
  let rows_unscaled : Array[Array[Double]] = []
  let rows_scaled : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let t = (i + 1).to_double() * 0.43
    let r_u = Array::make(p, 0.0)
    let r_s = Array::make(p, 0.0)
    for j = 0; j < p; j = j + 1 {
      let f = (j + 1).to_double() * 0.29
      let v = @math.sin(t * f) +
        0.7 * @math.cos(0.5 * t + 0.4 * f) +
        0.05 * ((i * 5 + j * 11) % 7).to_double()
      r_u[j] = v
      r_s[j] = v * scale
    }
    rows_unscaled.push(r_u)
    rows_scaled.push(r_s)
  }
  let x_u = @matrix.Matrix::from_rows(rows_unscaled)
  let x_s = @matrix.Matrix::from_rows(rows_scaled)
  let k = n - 1
  let pca_u = @stats.pca(x_u, n_components=k)
  let pca_s = @stats.pca(x_s, n_components=k)
  for c = 0; c < k; c = c + 1 {
    assert_true(
      @numeric.approx_eq(
        pca_s.explained_variance_ratio[c],
        pca_u.explained_variance_ratio[c],
        atol=1.0e-10,
      ),
    )
    for j = 0; j < p; j = j + 1 {
      assert_true(
        @numeric.approx_eq(
          pca_s.components.get(c, j),
          pca_u.components.get(c, j),
          atol=1.0e-10,
        ),
      )
    }
  }
  // Verify orthonormality of scaled components: V V^T = I_k
  for a = 0; a < k; a = a + 1 {
    for b = 0; b < k; b = b + 1 {
      let mut dot = 0.0
      for j = 0; j < p; j = j + 1 {
        dot += pca_s.components.get(a, j) * pca_s.components.get(b, j)
      }
      let target = if a == b { 1.0 } else { 0.0 }
      assert_true(@numeric.approx_eq(dot, target, atol=1.0e-10))
    }
  }

  // Primal path scale invariance (20 x 8 scaled by 1e-13)
  let pca_pu = @stats.pca(x_u.transpose(), n_components=k)
  let pca_ps = @stats.pca(x_s.transpose(), n_components=k)
  for c = 0; c < k; c = c + 1 {
    assert_true(
      @numeric.approx_eq(
        pca_ps.explained_variance_ratio[c],
        pca_pu.explained_variance_ratio[c],
        atol=1.0e-10,
      ),
    )
  }

  // NaN and Inf inputs raise InvalidInput
  let nan_m = @matrix.Matrix::from_rows([[1.0, 2.0], [0.0 / 0.0, 4.0]])
  let mut nan_invalid = false
  ignore(@stats.pca(nan_m)) catch {
    @numeric.InvalidInput(_) => nan_invalid = true
    _ => ()
  }
  assert_true(nan_invalid)

  let inf_m = @matrix.Matrix::from_rows([[1.0, 1.0 / 0.0], [3.0, 4.0]])
  let mut inf_invalid = false
  ignore(@stats.pca(inf_m)) catch {
    @numeric.InvalidInput(_) => inf_invalid = true
    _ => ()
  }
  assert_true(inf_invalid)
}

///|
test "pca dual path preserves small nonzero principal components (1e-7 feature scale)" {
  // Centered 3x4 wide matrix: PC1 = [1,0,0,0] with var = 1.0, PC2 = [0,0,1,0] with var = 3e-14
  let x = @matrix.Matrix::from_rows([
    [1.0, 0.0, 1.0e-7, 0.0],
    [-1.0, 0.0, 1.0e-7, 0.0],
    [0.0, 0.0, -2.0e-7, 0.0],
  ])
  let res = @stats.pca(x, n_components=2)
  assert_true((res.explained_variance[0] - 1.0).abs() < 1.0e-12)
  assert_true((res.explained_variance[1] - 3.0e-14).abs() < 1.0e-18)
  // Second component must align with feature index 2 (not constant feature index 1)
  assert_true(res.components.get(1, 2).abs() > 1.0 - 1.0e-6)
  assert_true(res.components.get(1, 1).abs() < 1.0e-12)
}
