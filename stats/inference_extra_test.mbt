///|
test "stats: adjust_pvalues_bh and adjust_pvalues_holm match exact references" {
  // Unsorted input verifying order restoration
  let ps = [0.04, 0.01, 0.03, 0.2, 0.005]
  let bh = @stats.adjust_pvalues_bh(ps)
  let bh_expected = [0.05, 0.025, 0.05, 0.2, 0.025]
  assert_true(@numeric.all_close(bh, bh_expected, atol=1.0e-12))

  let holm = @stats.adjust_pvalues_holm(ps)
  let holm_expected = [0.09, 0.04, 0.09, 0.2, 0.025]
  assert_true(@numeric.all_close(holm, holm_expected, atol=1.0e-12))

  // Backward cumulative minimum test for BH
  let ps2 = [0.03, 0.04, 0.042, 0.8]
  let bh2 = @stats.adjust_pvalues_bh(ps2)
  assert_true(@numeric.all_close(bh2, [0.056, 0.056, 0.056, 0.8], atol=1.0e-12))

  // Dominance property: p_i <= bh_i <= holm_i <= 1.0
  let holm2 = @stats.adjust_pvalues_holm(ps2)
  for i = 0; i < ps2.length(); i = i + 1 {
    assert_true(ps2[i] <= bh2[i] + 1.0e-15)
    assert_true(bh2[i] <= holm2[i] + 1.0e-15)
    assert_true(holm2[i] <= 1.0)
  }

  // Ties handling
  let tied = [0.01, 0.05, 0.01]
  let bh_tied = @stats.adjust_pvalues_bh(tied)
  assert_true(@numeric.all_close(bh_tied, [0.015, 0.05, 0.015], atol=1.0e-12))
  let holm_tied = @stats.adjust_pvalues_holm(tied)
  assert_true(@numeric.all_close(holm_tied, [0.03, 0.05, 0.03], atol=1.0e-12))

  // Upper clamping at 1.0 and boundary values 0.0 / 1.0
  let clamp_ps = [0.0, 0.6, 0.9, 1.0]
  let bh_c = @stats.adjust_pvalues_bh(clamp_ps)
  assert_true(@numeric.approx_eq(bh_c[0], 0.0, atol=1.0e-12))
  assert_true(bh_c[1] <= 1.0 && bh_c[2] <= 1.0 && bh_c[3] == 1.0)
  let holm_c = @stats.adjust_pvalues_holm(clamp_ps)
  assert_true(@numeric.approx_eq(holm_c[0], 0.0, atol=1.0e-12))
  assert_true(holm_c[1] == 1.0 && holm_c[2] == 1.0 && holm_c[3] == 1.0)

  // Empty array
  assert_eq(@stats.adjust_pvalues_bh([]).length(), 0)
  assert_eq(@stats.adjust_pvalues_holm([]).length(), 0)
}

///|
test "stats: adjust_pvalues_bh and adjust_pvalues_holm reject out-of-range inputs" {
  let bad_inputs = [[-0.01, 0.5], [0.2, 1.01], [0.1, 0.0 / 0.0]]
  for bad in bad_inputs {
    let mut bh_err = false
    try {
      let _ = @stats.adjust_pvalues_bh(bad)
    } catch {
      @numeric.OutOfRange(_) => bh_err = true
      _ => ()
    }
    assert_true(bh_err)

    let mut holm_err = false
    try {
      let _ = @stats.adjust_pvalues_holm(bad)
    } catch {
      @numeric.OutOfRange(_) => holm_err = true
      _ => ()
    }
    assert_true(holm_err)
  }
}

///|
test "stats: bootstrap_bca_ci on skewed exponential data shifts right vs symmetric CI" {
  let rng = @random.Rng::new(12345UL)
  let n = 40
  let data : Array[Double] = []
  for _i = 0; _i < n; _i = _i + 1 {
    data.push(rng.exponential(rate=1.0))
  }
  let sample_mean = fn(xs : Array[Double]) -> Double {
    let mut s = 0.0
    for v in xs {
      s += v
    }
    s / xs.length().to_double()
  }
  let res = @stats.bootstrap_bca_ci(
    data,
    sample_mean,
    alpha=0.05,
    n_resamples=2000,
    seed=42UL,
  )
  assert_true(@numeric.approx_eq(res.estimate, sample_mean(data), atol=1.0e-12))
  assert_true(res.lower < res.estimate && res.estimate < res.upper)
  // Right-skewed exponential mean has positive acceleration and right-shifted CI
  assert_true(res.acceleration > 0.0)
  let sym_half = 1.959963984540054 *
    @stats.std_dev(data) /
    n.to_double().sqrt()
  let sym_lower = res.estimate - sym_half
  let sym_upper = res.estimate + sym_half
  assert_true(res.upper > sym_upper)
  assert_true(res.lower > sym_lower)
  assert_true(res.upper - res.estimate > res.estimate - res.lower)
  assert_true(Show::to_string(res).contains("BcaCiResult"))
}

///|
test "stats: bootstrap_bca_ci on symmetric data, degenerate constant data, and invalid inputs" {
  let sym = [
    7.0, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 13.0,
  ]
  let sample_mean = fn(xs : Array[Double]) -> Double {
    let mut s = 0.0
    for v in xs {
      s += v
    }
    s / xs.length().to_double()
  }
  let res = @stats.bootstrap_bca_ci(
    sym,
    sample_mean,
    alpha=0.05,
    n_resamples=2000,
    seed=7UL,
  )
  assert_true(@numeric.approx_eq(res.estimate, 10.0, atol=1.0e-12))
  assert_true(res.lower < 10.0 && 10.0 < res.upper)
  // Perfectly symmetric data has exact zero jackknife acceleration
  assert_true(res.acceleration.abs() < 1.0e-12)
  assert_true(res.bias_z0.abs() < 0.1)
  let left_w = res.estimate - res.lower
  let right_w = res.upper - res.estimate
  assert_true((left_w - right_w).abs() / (left_w + right_w) < 0.1)

  // Constant data produces degenerate [theta_hat, theta_hat]
  let deg = @stats.bootstrap_bca_ci(
    [5.0, 5.0, 5.0, 5.0, 5.0],
    sample_mean,
    n_resamples=200,
    seed=1UL,
  )
  assert_true(deg.estimate == 5.0 && deg.lower == 5.0 && deg.upper == 5.0)
  assert_true(deg.bias_z0 == 0.0 && deg.acceleration == 0.0)

  // Validation errors
  let mut err_n = false
  try {
    let _ = @stats.bootstrap_bca_ci([1.0, 2.0], sample_mean)
  } catch {
    @numeric.InvalidInput(_) => err_n = true
    _ => ()
  }
  assert_true(err_n)

  let mut err_a = false
  try {
    let _ = @stats.bootstrap_bca_ci([1.0, 2.0, 3.0], sample_mean, alpha=1.0)
  } catch {
    @numeric.OutOfRange(_) => err_a = true
    _ => ()
  }
  assert_true(err_a)

  let mut err_b = false
  try {
    let _ = @stats.bootstrap_bca_ci([1.0, 2.0, 3.0], sample_mean, n_resamples=50)
  } catch {
    @numeric.OutOfRange(_) => err_b = true
    _ => ()
  }
  assert_true(err_b)
}
