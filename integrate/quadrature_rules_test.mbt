///|
fn assert_quad_close(actual : Double, expected : Double, tol : Double) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort(
      "expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})",
    )
  }
}

///|
test "gauss_laguerre_nodes and gauss_laguerre" {
  // Exact for polynomials up to degree 2n - 1 with weight x^alpha * e^{-x}
  // int_0^inf x^k * e^{-x} dx = k!
  let n = 8
  let mut fact = 1.0
  for k = 0; k <= 12; k = k + 1 {
    if k > 0 {
      fact *= k.to_double()
    }
    let kf = k.to_double()
    let val = @integrate.gauss_laguerre(fn(x) { @math.pow(x, kf) }, n)
    assert_quad_close(val, fact, 1.0e-12)
  }
  // Generalized Laguerre alpha = 2.5: int_0^inf x^(2.5 + 3) e^{-x} dx = Gamma(6.5)
  let val_gen = @integrate.gauss_laguerre(
    fn(x) { x * x * x },
    6,
    alpha=2.5,
  )
  assert_quad_close(val_gen, @special.gamma(6.5), 1.0e-12)
  // Check nodes strictly positive and ascending, weights positive and sum to Gamma(alpha+1)
  let (xs, ws) = @integrate.gauss_laguerre_nodes(10, alpha=1.5)
  let mut wsum = 0.0
  for i = 0; i < 10; i = i + 1 {
    if !(xs[i] > 0.0) || !(ws[i] > 0.0) {
      abort("gauss_laguerre_nodes: expected positive nodes and weights")
    }
    if i > 0 && !(xs[i] > xs[i - 1]) {
      abort("gauss_laguerre_nodes: nodes not strictly ascending")
    }
    wsum += ws[i]
  }
  assert_quad_close(wsum, @special.gamma(2.5), 1.0e-13)
}

///|
test "gauss_hermite_nodes and gauss_hermite" {
  // Exact moments: int_{-inf}^inf x^{2k} e^{-x^2} dx = sqrt(pi) * (2k-1)!! / 2^k
  let n = 10
  let mut dfact = 1.0
  let mut pow2 = 1.0
  for k = 0; k <= 8; k = k + 1 {
    if k > 0 {
      dfact *= (2 * k - 1).to_double()
      pow2 *= 2.0
    }
    let exact = @numeric.SQRT_PI * dfact / pow2
    let exp_k = (2 * k).to_double()
    let val = @integrate.gauss_hermite(fn(x) { @math.pow(x, exp_k) }, n)
    assert_quad_close(val, exact, 1.0e-12)
    // Odd moment vanishes (scale tolerance by adjacent even moment magnitude)
    let odd_val = @integrate.gauss_hermite(
      fn(x) { @math.pow(x, exp_k + 1.0) },
      n,
    )
    assert_quad_close(odd_val, 0.0, 1.0e-12 * (1.0 + exact))
  }
  // Smooth function: int_{-inf}^inf cos(x) e^{-x^2} dx = sqrt(pi) * exp(-1/4)
  let val_cos = @integrate.gauss_hermite(fn(x) { @math.cos(x) }, 12)
  assert_quad_close(val_cos, @numeric.SQRT_PI * @math.exp(-0.25), 1.0e-14)
}

///|
test "clenshaw_curtis_nodes and clenshaw_curtis" {
  // Exact for polynomials up to degree n - 1 (even degree n for odd n)
  let (xs, ws) = @integrate.clenshaw_curtis_nodes(17)
  assert_quad_close(xs[0], -1.0, 1.0e-15)
  assert_quad_close(xs[16], 1.0, 1.0e-15)
  let mut wsum = 0.0
  for w in ws {
    wsum += w
  }
  assert_quad_close(wsum, 2.0, 1.0e-14)
  // Smooth integral: int_0^pi sin(x) dx = 2
  assert_quad_close(
    @integrate.clenshaw_curtis(fn(x) { @math.sin(x) }, 0.0, @numeric.PI, 25),
    2.0,
    1.0e-14,
  )
  // Exponential: int_{-1}^2 exp(x) dx = exp(2) - exp(-1)
  assert_quad_close(
    @integrate.clenshaw_curtis(fn(x) { @math.exp(x) }, -1.0, 2.0, 25),
    @math.exp(2.0) - @math.exp(-1.0),
    1.0e-14,
  )
  // Even n (odd m) uncached symmetry + recurrence check
  assert_quad_close(
    @integrate.clenshaw_curtis(fn(x) { @math.exp(x) }, -1.0, 2.0, 24),
    @math.exp(2.0) - @math.exp(-1.0),
    1.0e-14,
  )
  // Cache mutation isolation check: mutating returned node/weight arrays must not corrupt cache
  let (gh_x, gh_w) = @integrate.gauss_hermite_nodes(16)
  gh_x[0] = 999.0
  gh_w[0] = -999.0
  assert_quad_close(
    @integrate.gauss_hermite(fn(x) { @math.cos(x) }, 16),
    @numeric.SQRT_PI * @math.exp(-0.25),
    1.0e-14,
  )
  let (gl_x, gl_w) = @integrate.gauss_laguerre_nodes(16)
  gl_x[0] = 999.0
  gl_w[0] = -999.0
  assert_quad_close(
    @integrate.gauss_laguerre(fn(x) { x * x }, 16),
    2.0,
    1.0e-12,
  )
  let (cc_x, cc_w) = @integrate.clenshaw_curtis_nodes(17)
  cc_x[0] = 999.0
  cc_w[0] = -999.0
  assert_quad_close(
    @integrate.clenshaw_curtis(fn(x) { x * x }, -1.0, 1.0, 17),
    2.0 / 3.0,
    1.0e-14,
  )
}

///|
test "lebedev_grid all 11 orders spherical harmonic exactness" {
  let orders_and_degrees : Array[(Int, Int)] = [
    (6, 3),
    (14, 5),
    (26, 7),
    (38, 9),
    (50, 11),
    (74, 13),
    (86, 15),
    (110, 17),
    (146, 19),
    (170, 21),
    (194, 23),
  ]
  for pair in orders_and_degrees {
    let (order, l_max) = pair
    let grid = @integrate.lebedev_grid(order)
    if grid.length() != order {
      abort("lebedev_grid(\{order}): expected \{order} points, got \{grid.length()}")
    }
    // 1. Unit sphere check and sum(weight) == 4 * pi
    let mut w_sum = 0.0
    for p in grid {
      let r2 = p.x * p.x + p.y * p.y + p.z * p.z
      assert_quad_close(r2, 1.0, 1.0e-14)
      w_sum += p.weight
    }
    assert_quad_close(w_sum, 4.0 * @numeric.PI, 1.0e-13)
    // 2. integrate_sphere_lebedev(1) == 4 * pi
    let area = @integrate.integrate_sphere_lebedev(fn(_x, _y, _z) { 1.0 }, order~)
    assert_quad_close(area, 4.0 * @numeric.PI, 1.0e-13)
    // 3. Every spherical harmonic Y_l^m (1 <= l <= l_max) integrates to 0.0 (< 1e-13)
    for l = 1; l <= l_max; l = l + 1 {
      for m = -l; m <= l; m = m + 1 {
        let mut sum_re = 0.0
        let mut sum_im = 0.0
        for p in grid {
          let theta = @math.acos(@numeric.clamp(p.z, -1.0, 1.0))
          let phi = @math.atan2(p.y, p.x)
          let y = @special.spherical_harmonic(l, m, theta, phi)
          sum_re += p.weight * y.re
          sum_im += p.weight * y.im
        }
        assert_quad_close(sum_re, 0.0, 1.0e-13)
        assert_quad_close(sum_im, 0.0, 1.0e-13)
      }
    }
    // 4. Every |Y_l^m|^2 (2*l <= l_max) integrates to 1.0 (< 1e-13),
    //    and real_spherical_harmonic^2 integrates to 1.0
    let l_sq_max = l_max / 2
    for l = 0; l <= l_sq_max; l = l + 1 {
      for m = -l; m <= l; m = m + 1 {
        let mut norm_sq_c = 0.0
        let mut norm_sq_r = 0.0
        for p in grid {
          let theta = @math.acos(@numeric.clamp(p.z, -1.0, 1.0))
          let phi = @math.atan2(p.y, p.x)
          let yc = @special.spherical_harmonic(l, m, theta, phi)
          norm_sq_c += p.weight * yc.norm_sq()
          let yr = @special.real_spherical_harmonic(l, m, theta, phi)
          norm_sq_r += p.weight * yr * yr
        }
        assert_quad_close(norm_sq_c, 1.0, 1.0e-13)
        assert_quad_close(norm_sq_r, 1.0, 1.0e-13)
      }
    }
  }
}
