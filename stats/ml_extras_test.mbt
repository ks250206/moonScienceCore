///|
test "stats: numerically stable math primitives" {
  // Overflow-safe logsumexp / softmax / log_softmax
  let big = [1000.0, 1001.0, 1002.0]
  let lse = @stats.logsumexp(big)
  let expected_lse = 1002.0 + @math.ln(@math.exp(-2.0) + @math.exp(-1.0) + 1.0)
  assert_true(@numeric.approx_eq(lse, expected_lse, atol=1.0e-12))

  let sm = @stats.softmax(big)
  assert_eq(sm.length(), 3)
  assert_true(@numeric.approx_eq(sm[0] + sm[1] + sm[2], 1.0, atol=1.0e-12))
  assert_true(sm[2] > sm[1] && sm[1] > sm[0])

  let lsm = @stats.log_softmax(big)
  for i = 0; i < 3; i = i + 1 {
    assert_true(@numeric.approx_eq(@math.exp(lsm[i]), sm[i], atol=1.0e-12))
  }

  // Sigmoid & softplus extremes
  assert_true(@numeric.approx_eq(@stats.sigmoid(0.0), 0.5, atol=1.0e-12))
  assert_true(@numeric.approx_eq(@stats.sigmoid(500.0), 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(@stats.sigmoid(-500.0), 0.0, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(@stats.softplus(0.0), @numeric.LN_2, atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(@stats.softplus(500.0), 500.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(@stats.softplus(-500.0), 0.0, atol=1.0e-12))

  // Cross-entropy and KL divergence
  let logits = [2.0, 0.5, -1.0]
  let probs = @stats.softmax(logits)
  let ce = @stats.cross_entropy(logits, probs)
  let mut entropy = 0.0
  for p in probs {
    entropy -= p * @math.ln(p)
  }
  assert_true(@numeric.approx_eq(ce, entropy, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(@stats.kl_divergence(probs, probs), 0.0, atol=1.0e-12),
  )
  let q = [0.5, 0.3, 0.2]
  let kl = @stats.kl_divergence(probs, q)
  assert_true(kl > 0.0)
}

///|
test "stats::nmf spectral unmixing and non-negativity" {
  // Synthetic 2-component spectral mixture: 12 spectra x 20 wavelength bins
  let m = 12
  let n = 20
  let w_true = @matrix.Matrix::zeros(m, 2)
  for i = 0; i < m; i = i + 1 {
    let frac = (i.to_double() + 0.5) / m.to_double()
    w_true.set_in_place(i, 0, frac)
    w_true.set_in_place(i, 1, 1.0 - frac)
  }
  let h_true = @matrix.Matrix::zeros(2, n)
  for j = 0; j < n; j = j + 1 {
    let x = j.to_double()
    let peak1 = @math.exp(-0.5 * (x - 5.0) * (x - 5.0) / 4.0)
    let peak2 = @math.exp(-0.5 * (x - 14.0) * (x - 14.0) / 5.0)
    h_true.set_in_place(0, j, peak1)
    h_true.set_in_place(1, j, peak2)
  }
  let v = w_true.mat_mul(h_true)
  let res = @stats.nmf(v, 2, max_iter=300, tol=1.0e-8, seed=7UL)
  assert_eq(res.w.rows(), m)
  assert_eq(res.w.cols(), 2)
  assert_eq(res.h.rows(), 2)
  assert_eq(res.h.cols(), n)
  assert_true(res.reconstruction_err < 1.0e-3)
  // Verify W >= 0 and H >= 0
  for i = 0; i < m; i = i + 1 {
    for k = 0; k < 2; k = k + 1 {
      assert_true(res.w.get(i, k) >= 0.0)
    }
  }
  for k = 0; k < 2; k = k + 1 {
    for j = 0; j < n; j = j + 1 {
      assert_true(res.h.get(k, j) >= 0.0)
    }
  }
  // Reject negative entries
  let bad = @matrix.Matrix::from_rows([[1.0, -0.1], [0.2, 0.3]])
  let mut rejected = false
  try {
    let _ = @stats.nmf(bad, 1)
  } catch {
    _ => rejected = true
  }
  assert_true(rejected)
}

///|
test "stats::fast_ica separates mixed non-Gaussian sources" {
  let n = 400
  let s1 = Array::make(n, 0.0)
  let s2 = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let t = i.to_double() / 50.0
    // Sine wave and periodic sawtooth wave (super/sub-Gaussian independent sources)
    s1[i] = @math.sin(2.0 * t)
    let phase = t * 0.7 - @math.floor(t * 0.7)
    s2[i] = 2.0 * phase - 1.0
  }
  // Mixing matrix A = [[1.0, 0.6], [0.4, 1.2]]
  let x_data = FixedArray::make(n * 2, 0.0)
  for i = 0; i < n; i = i + 1 {
    x_data[i * 2] = 1.0 * s1[i] + 0.6 * s2[i] + 0.5
    x_data[i * 2 + 1] = 0.4 * s1[i] + 1.2 * s2[i] - 0.3
  }
  let x = @matrix.Matrix::from_fixed(n, 2, x_data)
  let ica = @stats.fast_ica(x, 2, max_iter=200, tol=1.0e-6, seed=123UL)
  assert_eq(ica.sources.rows(), n)
  assert_eq(ica.sources.cols(), 2)
  assert_eq(ica.mixing.rows(), 2)
  assert_eq(ica.mixing.cols(), 2)
  assert_eq(ica.unmixing.rows(), 2)
  assert_eq(ica.unmixing.cols(), 2)
  // Verify reconstruction: S * A^T + mean ~= X
  let recon = ica.sources.mat_mul(ica.mixing.transpose())
  let mut max_err = 0.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < 2; j = j + 1 {
      let e = (recon.get(i, j) + ica.mean[j] - x.get(i, j)).abs()
      if e > max_err {
        max_err = e
      }
    }
  }
  assert_true(max_err < 1.0e-9)
  // Verify each estimated component matches one true source up to sign/permutation
  let c0 = ica.sources.get_col(0)
  let c1 = ica.sources.get_col(1)
  let r00 = @stats.pearson_r(c0, s1).abs()
  let r01 = @stats.pearson_r(c0, s2).abs()
  let r10 = @stats.pearson_r(c1, s1).abs()
  let r11 = @stats.pearson_r(c1, s2).abs()
  let match_direct = r00 > 0.98 && r11 > 0.98
  let match_swapped = r01 > 0.98 && r10 > 0.98
  assert_true(match_direct || match_swapped)
}

///|
test "stats::krr_fit nonlinear regression" {
  let n = 25
  let x_rows : Array[Array[Double]] = []
  let y : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let xi = -3.0 + 6.0 * i.to_double() / (n - 1).to_double()
    x_rows.push([xi])
    y.push(@math.sin(xi))
  }
  let x = @matrix.Matrix::from_rows(x_rows)
  let model = @stats.krr_fit(x, y, @spatial.KernelKind::Rbf(1.0), alpha=1.0e-3)
  let x_test = @matrix.Matrix::from_rows([[-1.5], [0.0], [1.5], [2.2]])
  let preds = model.predict(x_test)
  let y_test = [@math.sin(-1.5), @math.sin(0.0), @math.sin(1.5), @math.sin(2.2)]
  assert_true(@stats.r2_score(y_test, preds) > 0.999)
  assert_true(@stats.rmse_score(y_test, preds) < 0.02)
}

///|
test "stats::logistic_regression_fit binary and multinomial" {
  // Binary linearly separable dataset
  let x_bin = @matrix.Matrix::from_rows([
    [-2.5, -1.0],
    [-2.0, -0.5],
    [-1.8, 0.2],
    [-1.2, -1.5],
    [-1.5, 0.5],
    [1.5, 0.8],
    [2.0, 1.2],
    [2.4, -0.3],
    [1.8, 1.5],
    [2.2, 0.4],
  ])
  let y_bin = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
  let bin_model = @stats.logistic_regression_fit(x_bin, y_bin, alpha=0.1)
  assert_eq(bin_model.n_classes, 2)
  assert_true(bin_model.converged)
  let bin_probs = bin_model.predict_proba(x_bin)
  assert_eq(bin_probs.rows(), 10)
  assert_eq(bin_probs.cols(), 2)
  for i = 0; i < 10; i = i + 1 {
    assert_true(
      @numeric.approx_eq(
        bin_probs.get(i, 0) + bin_probs.get(i, 1),
        1.0,
        atol=1.0e-12,
      ),
    )
  }
  let bin_pred = bin_model.predict(x_bin)
  assert_true(@stats.accuracy_score(y_bin, bin_pred) == 1.0)

  // 3-class multinomial dataset
  let x_multi = @matrix.Matrix::from_rows([
    [-3.0, 0.0],
    [-2.5, 0.5],
    [-2.8, -0.4],
    [-2.2, 0.1],
    [0.0, 3.0],
    [0.4, 2.6],
    [-0.3, 2.8],
    [0.2, 2.4],
    [3.0, -1.0],
    [2.6, -0.6],
    [2.8, -1.3],
    [2.4, -0.8],
  ])
  let y_multi = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
  let multi_model = @stats.logistic_regression_fit(x_multi, y_multi, alpha=0.1)
  assert_eq(multi_model.n_classes, 3)
  assert_true(multi_model.converged)
  let m_probs = multi_model.predict_proba(x_multi)
  assert_eq(m_probs.cols(), 3)
  for i = 0; i < 12; i = i + 1 {
    let s = m_probs.get(i, 0) + m_probs.get(i, 1) + m_probs.get(i, 2)
    assert_true(@numeric.approx_eq(s, 1.0, atol=1.0e-12))
  }
  let m_pred = multi_model.predict(x_multi)
  assert_true(@stats.accuracy_score(y_multi, m_pred) == 1.0)
}

///|
test "stats: scalers, cross-validation, and evaluation metrics" {
  let x = @matrix.Matrix::from_rows([
    [1.0, 10.0],
    [2.0, 20.0],
    [3.0, 30.0],
    [4.0, 40.0],
    [5.0, 50.0],
  ])
  // StandardScaler
  let std_s = @stats.StandardScaler::fit(x)
  let x_std = std_s.transform(x)
  assert_true(
    @numeric.approx_eq(@stats.mean(x_std.get_col(0)), 0.0, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(
      @stats.std_dev(x_std.get_col(0), ddof=0),
      1.0,
      atol=1.0e-12,
    ),
  )
  let x_std_inv = std_s.inverse_transform(x_std)
  assert_true(x_std_inv.approx_eq(x, atol=1.0e-11))

  // MinMaxScaler
  let mm_s = @stats.MinMaxScaler::fit(x, feature_min=-1.0, feature_max=1.0)
  let x_mm = mm_s.transform(x)
  assert_true(@numeric.approx_eq(x_mm.get(0, 0), -1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(x_mm.get(4, 1), 1.0, atol=1.0e-12))
  assert_true(mm_s.inverse_transform(x_mm).approx_eq(x, atol=1.0e-11))

  // RobustScaler
  let rob_s = @stats.RobustScaler::fit(x)
  let x_rob = rob_s.transform(x)
  assert_true(@numeric.approx_eq(x_rob.get(2, 0), 0.0, atol=1.0e-12))
  assert_true(rob_s.inverse_transform(x_rob).approx_eq(x, atol=1.0e-11))

  // KFold & StratifiedKFold
  let folds = @stats.kfold_split(10, 3, shuffle=true, seed=99UL)
  assert_eq(folds.length(), 3)
  let seen = Array::make(10, 0)
  for pair in folds {
    let (tr, te) = pair
    assert_eq(tr.length() + te.length(), 10)
    for idx in te {
      seen[idx] = seen[idx] + 1
    }
  }
  for c in seen {
    assert_eq(c, 1)
  }

  let labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
  let sfolds = @stats.stratified_kfold_split(labels, 3, seed=5UL)
  assert_eq(sfolds.length(), 3)
  for pair in sfolds {
    let (_, te) = pair
    assert_eq(te.length(), 4)
    let mut c0 = 0
    let mut c1 = 0
    for idx in te {
      if labels[idx] == 0 {
        c0 += 1
      } else {
        c1 += 1
      }
    }
    assert_eq(c0, 2)
    assert_eq(c1, 2)
  }

  // Metrics
  assert_true(
    @numeric.approx_eq(
      @stats.mae_score([1.0, 2.0, 3.0], [1.5, 2.5, 2.5]),
      0.5,
      atol=1.0e-12,
    ),
  )
  assert_true(
    @numeric.approx_eq(
      @stats.rmse_score([1.0, 2.0], [2.0, 4.0]),
      2.5.sqrt(),
      atol=1.0e-12,
    ),
  )
  assert_true(
    @numeric.approx_eq(
      @stats.f1_score([1, 1, 0, 0], [1, 0, 1, 0]),
      0.5,
      atol=1.0e-12,
    ),
  )
  let cm = @stats.confusion_matrix([0, 0, 1, 1, 2], [0, 1, 1, 2, 2], 3)
  assert_eq(cm[0][0], 1)
  assert_eq(cm[0][1], 1)
  assert_eq(cm[1][1], 1)
  assert_eq(cm[1][2], 1)
  assert_eq(cm[2][2], 1)
  // Perfect separation ROC-AUC == 1.0, ties handled cleanly
  assert_true(
    @numeric.approx_eq(
      @stats.roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]),
      1.0,
      atol=1.0e-12,
    ),
  )
  assert_true(
    @numeric.approx_eq(
      @stats.roc_auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]),
      0.5,
      atol=1.0e-12,
    ),
  )
}

///|
test "stats: multivariate log-densities" {
  // mvnormal matches product of independent 1D normals
  let cov = @matrix.Matrix::from_rows([[4.0, 0.0], [0.0, 9.0]])
  let lp_mvn = @stats.mvnormal_logpdf([2.0, -3.0], [0.0, 0.0], cov)
  let lp_1d = @math.ln(@stats.normal_pdf(2.0, mu=0.0, sigma=2.0)) +
    @math.ln(@stats.normal_pdf(-3.0, mu=0.0, sigma=3.0))
  assert_true(@numeric.approx_eq(lp_mvn, lp_1d, atol=1.0e-12))

  // dirichlet([x, 1-x], [a, b]) == log beta_pdf(x, a, b)
  let lp_dir = @stats.dirichlet_logpdf([0.3, 0.7], [2.5, 4.0])
  let lp_beta = @math.ln(@stats.beta_pdf(0.3, 2.5, 4.0))
  assert_true(@numeric.approx_eq(lp_dir, lp_beta, atol=1.0e-12))

  // 1D Wishart W_1(df, [[s]]) == Gamma(shape=df/2, scale=2*s)
  let lp_w1 = @stats.wishart_logpdf(
    @matrix.Matrix::from_rows([[3.5]]),
    6.0,
    @matrix.Matrix::from_rows([[1.5]]),
  )
  let lp_g = @math.ln(@stats.gamma_pdf(3.5, 3.0, scale=3.0))
  assert_true(@numeric.approx_eq(lp_w1, lp_g, atol=1.0e-12))

  // 2D Wishart finite and matches known value at X = I, S = I, df = 4
  let eye2 = @matrix.Matrix::identity(2)
  let lp_w2 = @stats.wishart_logpdf(eye2, 4.0, eye2)
  // 0.5*(4-3)*0 - 0.5*2 - 0.5*4*2*ln(2) - 0 - (0.5*ln(pi) + lgamma(2) + lgamma(1.5))
  let expected_w2 = -1.0 -
    4.0 * @numeric.LN_2 -
    (0.5 * @math.ln(@numeric.PI) + @special.lgamma(2.0) + @special.lgamma(1.5))
  assert_true(@numeric.approx_eq(lp_w2, expected_w2, atol=1.0e-12))

  // mvstudent_t converges to mvnormal as df -> infinity
  let corr_cov = @matrix.Matrix::from_rows([[2.0, 0.5], [0.5, 1.5]])
  let lp_t_hi = @stats.mvstudent_t_logpdf(
    [1.0, -0.5],
    [0.2, 0.1],
    corr_cov,
    1.0e6,
  )
  let lp_n = @stats.mvnormal_logpdf([1.0, -0.5], [0.2, 0.1], corr_cov)
  assert_true(@numeric.approx_eq(lp_t_hi, lp_n, atol=1.0e-4))
}

///|
test "stats: OnlineStats Welford + Chan merge and EmaTracker" {
  let xs = [2.5, 4.0, 6.5, 8.0, 10.0, 12.5, 15.0, 17.5]
  let st_all = @stats.OnlineStats::new()
  for x in xs {
    st_all.update(x)
  }
  assert_eq(st_all.count(), 8)
  assert_true(@numeric.approx_eq(st_all.mean(), @stats.mean(xs), atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(st_all.variance(), @stats.variance(xs), atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(st_all.std(), @stats.std_dev(xs), atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(st_all.min(), 2.5, atol=1.0e-12))
  assert_true(@numeric.approx_eq(st_all.max(), 17.5, atol=1.0e-12))

  // Chan's parallel merge on split streams matches single-pass exactly
  let part_a = @stats.OnlineStats::new()
  let part_b = @stats.OnlineStats::new()
  for i = 0; i < 3; i = i + 1 {
    part_a.update(xs[i])
  }
  for i = 3; i < 8; i = i + 1 {
    part_b.update(xs[i])
  }
  let merged = part_a.merge(part_b)
  assert_eq(merged.count(), 8)
  assert_true(@numeric.approx_eq(merged.mean(), st_all.mean(), atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(merged.variance(), st_all.variance(), atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(merged.min(), 2.5, atol=1.0e-12))
  assert_true(@numeric.approx_eq(merged.max(), 17.5, atol=1.0e-12))

  // EmaTracker
  let ema = @stats.EmaTracker::new(0.2)
  ema.update(10.0)
  assert_true(@numeric.approx_eq(ema.mean(), 10.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(ema.variance(), 0.0, atol=1.0e-12))
  ema.update(20.0)
  assert_true(@numeric.approx_eq(ema.mean(), 12.0, atol=1.0e-12))
  // Finch formula: (1 - 0.2) * (0 + 10 * 2) = 16.0
  assert_true(@numeric.approx_eq(ema.variance(), 16.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(ema.std(), 4.0, atol=1.0e-12))
}
