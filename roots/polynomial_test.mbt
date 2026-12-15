///|
test "polynomial algebra, poly_fit, poly_roots, and chebyshev approximation" {
  // (x - 1)(x - 2)(x^2 + 1) = (x^2 - 3x + 2)(x^2 + 1) = x^4 - 3x^3 + 3x^2 - 3x + 2
  let p = [2.0, -3.0, 3.0, -3.0, 1.0]
  assert_true((@roots.poly_eval(p, 1.0)).abs() < 1.0e-14)
  assert_true((@roots.poly_eval(p, 2.0)).abs() < 1.0e-14)

  // Division: p / (x - 1) = x^3 - 2x^2 + x - 2, rem = 0
  let (q, rem) = @roots.poly_div(p, [-1.0, 1.0])
  assert_true(rem[0].abs() < 1.0e-13)
  let prod = @roots.poly_mul(q, [-1.0, 1.0])
  for i = 0; i < p.length(); i = i + 1 {
    assert_true((prod[i] - p[i]).abs() < 1.0e-13)
  }

  // Roots of p: {1, 2, +i, -i}
  let rs = @roots.poly_roots(p)
  assert_eq(rs.length(), 4)
  for r in rs {
    let val = @roots.poly_eval_complex(p, r)
    assert_true(val.norm() < 1.0e-12)
  }

  // Polynomial least-squares fit
  let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  let ys = Array::makei(xs.length(), fn(i) {
    let x = xs[i]
    1.5 - 2.0 * x + 0.5 * x * x
  })
  let fitted = @roots.poly_fit(xs, ys, 2)
  assert_true((fitted[0] - 1.5).abs() < 1.0e-11)
  assert_true((fitted[1] + 2.0).abs() < 1.0e-11)
  assert_true((fitted[2] - 0.5).abs() < 1.0e-11)

  // Chebyshev approximation of exp(x) on [0, 2] to ~1e-13
  let cheb = @roots.chebyshev_fit(fn(x) { @math.exp(x) }, 16, a=0.0, b=2.0)
  let approx = @roots.chebyshev_eval(cheb, 1.23, a=0.0, b=2.0)
  assert_true((approx - @math.exp(1.23)).abs() < 1.0e-12)
}

///|
test "poly_roots preserves finite normalization for subnormal leading coefficients" {
  let rs = @roots.poly_roots([-1.0e-310, 1.0e-310])
  assert_eq(rs.length(), 1)
  assert_true((rs[0].re - 1.0).abs() < 1.0e-12)
  assert_true(rs[0].im.abs() < 1.0e-12)
}
