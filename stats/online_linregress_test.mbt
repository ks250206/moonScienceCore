///|
test "OnlineLinRegress: normal noisy data matches linregress to < 1e-12" {
  let xs = [
    -3.2, -2.5, -1.7, -0.8, 0.1, 0.9, 1.6, 2.4, 3.1, 4.0, 4.8, 5.5, 6.2, 7.1, 8.0,
  ]
  let ys = [
    -9.12, -7.61, -5.33, -3.45, -0.92, 1.04, 2.58, 4.89, 6.31, 8.85, 10.52, 12.63,
    14.08, 16.59, 18.61,
  ]
  let olr = @stats.OnlineLinRegress::new()
  for i = 0; i < xs.length(); i = i + 1 {
    olr.update(xs[i], ys[i])
  }
  assert_eq(olr.count(), xs.length())
  let expected = @stats.linregress(xs, ys)
  let got = olr.finish()
  assert_true(@numeric.approx_eq(got.slope, expected.slope, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(got.intercept, expected.intercept, atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(got.r_value, expected.r_value, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got.p_value, expected.p_value, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got.std_err, expected.std_err, atol=1.0e-12))

  assert_true(@numeric.approx_eq(olr.slope(), expected.slope, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(olr.intercept(), expected.intercept, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(
      olr.r_squared(),
      expected.r_value * expected.r_value,
      atol=1.0e-12,
    ),
  )
  match olr.try_fit() {
    Some((s, b, r2)) => {
      assert_true(@numeric.approx_eq(s, expected.slope, atol=1.0e-12))
      assert_true(@numeric.approx_eq(b, expected.intercept, atol=1.0e-12))
      assert_true(
        @numeric.approx_eq(
          r2,
          expected.r_value * expected.r_value,
          atol=1.0e-12,
        ),
      )
    }
    None => fail("try_fit should return Some for valid data")
  }
}

///|
test "OnlineLinRegress: exact collinear, large offset (x + 1e7), and reset" {
  // Exact collinear with non-integer x
  let xs_col = [1.1, 2.3, 3.7, 5.2, 6.8, 8.4]
  let ys_col = xs_col.map(fn(x) { -1.75 * x + 4.2 })
  let olr = @stats.OnlineLinRegress::new()
  for i = 0; i < xs_col.length(); i = i + 1 {
    olr.update(xs_col[i], ys_col[i])
  }
  let exp_col = @stats.linregress(xs_col, ys_col)
  let got_col = olr.finish()
  assert_true(@numeric.approx_eq(got_col.slope, exp_col.slope, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(got_col.intercept, exp_col.intercept, atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(got_col.r_value, -1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got_col.p_value, 0.0, atol=1.0e-12))
  // Single-pass ss_res = m2_y - slope * c_xy has O(sqrt(eps)) * |slope| floor (~2.6e-8)
  // under FMA contraction (-O3 -march=native) on exact collinear data.
  assert_true(@numeric.approx_eq(got_col.std_err, 0.0, atol=1.0e-7))
  assert_true(@numeric.approx_eq(olr.r_squared(), 1.0, atol=1.0e-12))

  // Reset and reuse on large-offset data (x + 1e7)
  olr.reset()
  assert_eq(olr.count(), 0)
  assert_true(olr.try_fit() is None)

  let offset = 1.0e7
  let base_x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let xs_big = base_x.map(fn(t) { t + offset })
  let ys_big = [5.1, 7.4, 10.2, 12.6, 15.1, 17.5, 20.3, 22.4]
  for i = 0; i < xs_big.length(); i = i + 1 {
    olr.update(xs_big[i], ys_big[i])
  }
  let exp_big = @stats.linregress(xs_big, ys_big)
  let got_big = olr.finish()
  assert_true(@numeric.approx_eq(got_big.slope, exp_big.slope, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(
      got_big.intercept,
      exp_big.intercept,
      rtol=1.0e-12,
      atol=1.0e-12,
    ),
  )
  assert_true(
    @numeric.approx_eq(got_big.r_value, exp_big.r_value, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(got_big.p_value, exp_big.p_value, atol=1.0e-12),
  )
  assert_true(
    @numeric.approx_eq(got_big.std_err, exp_big.std_err, atol=1.0e-12),
  )

  // Exact linear relation with large offset (x + 1e7)
  olr.reset()
  let ys_big_exact = base_x.map(fn(t) { 2.5 * t + 3.0 })
  for i = 0; i < xs_big.length(); i = i + 1 {
    olr.update(xs_big[i], ys_big_exact[i])
  }
  let exp_big_ex = @stats.linregress(xs_big, ys_big_exact)
  let got_big_ex = olr.finish()
  assert_true(@numeric.approx_eq(got_big_ex.slope, 2.5, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(got_big_ex.intercept, exp_big_ex.intercept, atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(got_big_ex.r_value, 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got_big_ex.std_err, 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got_big_ex.p_value, 0.0, atol=1.0e-12))
}

///|
test "OnlineLinRegress: constant-y, constant-x, and small-sample edge cases" {
  // Constant y: r_squared = 1.0, finish() matches linregress()
  let xs = [1.0, 2.0, 3.0, 4.0, 5.0]
  let ys_const = [7.5, 7.5, 7.5, 7.5, 7.5]
  let olr_cy = @stats.OnlineLinRegress::new()
  for i = 0; i < xs.length(); i = i + 1 {
    olr_cy.update(xs[i], ys_const[i])
  }
  assert_true(@numeric.approx_eq(olr_cy.slope(), 0.0, atol=1.0e-14))
  assert_true(@numeric.approx_eq(olr_cy.intercept(), 7.5, atol=1.0e-14))
  assert_true(@numeric.approx_eq(olr_cy.r_squared(), 1.0, atol=1.0e-14))
  match olr_cy.try_fit() {
    Some((s, b, r2)) => {
      assert_true(@numeric.approx_eq(s, 0.0, atol=1.0e-14))
      assert_true(@numeric.approx_eq(b, 7.5, atol=1.0e-14))
      assert_true(@numeric.approx_eq(r2, 1.0, atol=1.0e-14))
    }
    None => fail("constant-y should still produce Some from try_fit")
  }
  let exp_cy = @stats.linregress(xs, ys_const)
  let got_cy = olr_cy.finish()
  assert_true(@numeric.approx_eq(got_cy.slope, exp_cy.slope, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(got_cy.intercept, exp_cy.intercept, atol=1.0e-12),
  )
  assert_true(@numeric.approx_eq(got_cy.r_value, exp_cy.r_value, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got_cy.p_value, exp_cy.p_value, atol=1.0e-12))
  assert_true(@numeric.approx_eq(got_cy.std_err, exp_cy.std_err, atol=1.0e-12))

  // Constant x: try_fit is None, raising methods error
  let olr_cx = @stats.OnlineLinRegress::new()
  for i = 0; i < 4; i = i + 1 {
    olr_cx.update(3.0, i.to_double())
  }
  assert_true(olr_cx.try_fit() is None)
  let mut err_count = 0
  ignore(olr_cx.slope()) catch {
    _ => err_count += 1
  }
  ignore(olr_cx.intercept()) catch {
    _ => err_count += 1
  }
  ignore(olr_cx.r_squared()) catch {
    _ => err_count += 1
  }
  ignore(olr_cx.finish()) catch {
    _ => err_count += 1
  }
  assert_eq(err_count, 4)

  // Small-sample boundaries: n = 0, 1, 2
  let olr_small = @stats.OnlineLinRegress::new()
  assert_true(olr_small.try_fit() is None)
  olr_small.update(1.0, 3.0)
  assert_true(olr_small.try_fit() is None)
  olr_small.update(3.0, 7.0)
  match olr_small.try_fit() {
    Some((s, b, r2)) => {
      assert_true(@numeric.approx_eq(s, 2.0, atol=1.0e-14))
      assert_true(@numeric.approx_eq(b, 1.0, atol=1.0e-14))
      assert_true(@numeric.approx_eq(r2, 1.0, atol=1.0e-14))
    }
    None => fail("n=2 with distinct x should yield Some")
  }
  let mut finish_failed_at_2 = false
  ignore(olr_small.finish()) catch {
    @numeric.InvalidDimension(_) => finish_failed_at_2 = true
    _ => ()
  }
  assert_true(finish_failed_at_2)
}

///|
test "OnlineLinRegress: shifted-data accuracy (x = 1e9 + 0.01 * i), 1e-7 noise std_err, and NaN/Inf rejection" {
  // 1. Large offset x = 1e9 + 0.01 * i: < 1e-12 relative error on slope and std_err
  let n = 20
  let xs_huge = Array::make(n, 0.0)
  let xs_shifted = Array::make(n, 0.0)
  let ys_huge = Array::make(n, 0.0)
  let olr_huge = @stats.OnlineLinRegress::new()
  for i = 0; i < n; i = i + 1 {
    let x = 1.0e9 + 0.01 * i.to_double()
    xs_huge[i] = x
    let sx = x - xs_huge[0]
    xs_shifted[i] = sx
    let y = 3.25 * sx + 1.5 + 0.004 * @math.sin(1.3 * i.to_double())
    ys_huge[i] = y
    olr_huge.update(x, y)
  }
  let ref_huge = @stats.linregress(xs_shifted, ys_huge)
  let got_huge = olr_huge.finish()
  assert_true(
    (got_huge.slope - ref_huge.slope).abs() / ref_huge.slope.abs() < 1.0e-12,
  )
  assert_true(
    (got_huge.std_err - ref_huge.std_err).abs() / ref_huge.std_err.abs() <
    1.0e-12,
  )
  assert_true(
    @numeric.approx_eq(got_huge.r_value, ref_huge.r_value, atol=1.0e-12),
  )

  // 2. Near-exact data (y = 2x + 1 + 1e-7 noise): non-zero std_err matches linregress
  let n_small = 12
  let xs_near = Array::make(n_small, 0.0)
  let ys_near = Array::make(n_small, 0.0)
  let olr_near = @stats.OnlineLinRegress::new()
  for i = 0; i < n_small; i = i + 1 {
    let x = i.to_double() * 0.1
    let noise = if i % 2 == 0 { 1.0e-7 } else { -1.0e-7 }
    let y = 2.0 * x + 1.0 + noise
    xs_near[i] = x
    ys_near[i] = y
    olr_near.update(x, y)
  }
  let ref_near = @stats.linregress(xs_near, ys_near)
  let got_near = olr_near.finish()
  assert_true(got_near.std_err > 0.0)
  assert_true(
    (got_near.std_err - ref_near.std_err).abs() / ref_near.std_err < 1.0e-2,
  )
  assert_true(@numeric.approx_eq(got_near.slope, ref_near.slope, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(got_near.intercept, ref_near.intercept, atol=1.0e-12),
  )

  // Also test 1 - r^2 < 1e-15 (above the single-pass eps floor) where the old short-circuit zeroed std_err
  let xs_ultra = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  let ys_ultra = Array::make(6, 0.0)
  let olr_ultra = @stats.OnlineLinRegress::new()
  for i = 0; i < 6; i = i + 1 {
    let x = xs_ultra[i]
    let noise = if i % 2 == 0 { 0.9e-7 } else { -0.9e-7 }
    let y = 2.0 * x + 1.0 + noise
    ys_ultra[i] = y
    olr_ultra.update(x, y)
  }
  let ref_ultra = @stats.linregress(xs_ultra, ys_ultra)
  let got_ultra = olr_ultra.finish()
  assert_true(1.0 - ref_ultra.r_value * ref_ultra.r_value < 1.0e-15)
  assert_true(got_ultra.std_err > 0.0)
  assert_true(
    (got_ultra.std_err - ref_ultra.std_err).abs() / ref_ultra.std_err < 0.35,
  )

  // 3. NaN / Inf rejection and reset recovery
  let olr_nan = @stats.OnlineLinRegress::new()
  olr_nan.update(1.0, 3.0)
  olr_nan.update(2.0, 5.0)
  olr_nan.update(3.0, 7.0)
  olr_nan.update(0.0 / 0.0, 9.0)
  assert_eq(olr_nan.count(), 3)
  assert_true(olr_nan.try_fit() is None)
  let mut nan_errs = 0
  ignore(olr_nan.slope()) catch {
    @numeric.InvalidInput(_) => nan_errs += 1
    _ => ()
  }
  ignore(olr_nan.intercept()) catch {
    @numeric.InvalidInput(_) => nan_errs += 1
    _ => ()
  }
  ignore(olr_nan.r_squared()) catch {
    @numeric.InvalidInput(_) => nan_errs += 1
    _ => ()
  }
  ignore(olr_nan.finish()) catch {
    @numeric.InvalidInput(_) => nan_errs += 1
    _ => ()
  }
  assert_eq(nan_errs, 4)

  // Inf in y also triggers non-finite guard
  olr_nan.reset()
  olr_nan.update(1.0, 1.0)
  olr_nan.update(2.0, 1.0 / 0.0)
  olr_nan.update(3.0, 3.0)
  assert_true(olr_nan.try_fit() is None)
  let mut inf_err = false
  ignore(olr_nan.finish()) catch {
    @numeric.InvalidInput(_) => inf_err = true
    _ => ()
  }
  assert_true(inf_err)

  // reset() clears has_non_finite and allows clean reuse
  olr_nan.reset()
  olr_nan.update(1.0, 3.0)
  olr_nan.update(2.0, 5.0)
  olr_nan.update(3.0, 7.0)
  assert_true(olr_nan.try_fit() is Some(_))
  let recovered = olr_nan.finish()
  assert_true(@numeric.approx_eq(recovered.slope, 2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(recovered.intercept, 1.0, atol=1.0e-12))
}
