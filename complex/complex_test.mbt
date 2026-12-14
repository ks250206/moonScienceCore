///|
test "complex arithmetic and overflow-safe division" {
  let a = @complex.Complex::new(3.0, 4.0)
  let b = @complex.Complex::new(1.0, -2.0)
  assert_true((a + b).approx_eq(@complex.Complex::new(4.0, 2.0)))
  assert_true((a - b).approx_eq(@complex.Complex::new(2.0, 6.0)))
  assert_true((a * b).approx_eq(@complex.Complex::new(11.0, -2.0)))
  assert_true((a / b).approx_eq(@complex.Complex::new(-1.0, 2.0)))
  assert_true(@numeric.approx_eq(a.norm(), 5.0))
  // Overflow-safe division for large magnitude
  let big_a = @complex.Complex::new(1.0e200, 2.0e200)
  let big_b = @complex.Complex::new(1.0e200, -1.0e200)
  let q = big_a / big_b
  assert_true(q.approx_eq(@complex.Complex::new(-0.5, 1.5)))
}

///|
test "complex transcendental identities" {
  // Euler's identity: exp(i*pi) + 1 = 0
  let euler = @complex.Complex::new(0.0, @numeric.PI).exp() +
    @complex.Complex::one()
  assert_true(euler.approx_eq(@complex.Complex::zero(), atol=1.0e-14))
  // sqrt(z)^2 == z in all four quadrants
  let qs = [
    @complex.Complex::new(3.0, 4.0),
    @complex.Complex::new(-3.0, 4.0),
    @complex.Complex::new(-3.0, -4.0),
    @complex.Complex::new(3.0, -4.0),
  ]
  for z in qs {
    let s = z.sqrt()
    assert_true((s * s).approx_eq(z, rtol=1.0e-12, atol=1.0e-12))
    assert_true(s.re >= 0.0)
  }
  // sin^2(z) + cos^2(z) = 1
  let z = @complex.Complex::new(1.2, -0.7)
  let pyth = z.sin() * z.sin() + z.cos() * z.cos()
  assert_true(pyth.approx_eq(@complex.Complex::one(), rtol=1.0e-12, atol=1.0e-12))
  // sin(asin(z)) == z, tan(atan(z)) == z
  let w = @complex.Complex::new(0.4, 0.3)
  assert_true(w.asin().sin().approx_eq(w, rtol=1.0e-12, atol=1.0e-12))
  assert_true(w.acos().cos().approx_eq(w, rtol=1.0e-12, atol=1.0e-12))
  assert_true(w.atan().tan().approx_eq(w, rtol=1.0e-12, atol=1.0e-12))
  // exp(ln(z)) == z
  assert_true(z.ln().exp().approx_eq(z, rtol=1.0e-12, atol=1.0e-12))
}

///|
test "complex: tanh and tan are overflow-safe for large arguments (high-freq EIS Warburg)" {
  let pos = @complex.Complex::new(1800.0, 1800.0).tanh()
  assert_true(pos.is_finite())
  assert_true(@numeric.approx_eq(pos.re, 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(pos.im, 0.0, atol=1.0e-12))
  let neg = @complex.Complex::new(-1800.0, 500.0).tanh()
  assert_true(neg.is_finite())
  assert_true(@numeric.approx_eq(neg.re, -1.0, atol=1.0e-12))
  let tp = @complex.Complex::new(1.0, 1800.0).tan()
  assert_true(tp.is_finite())
  assert_true(@numeric.approx_eq(tp.im, 1.0, atol=1.0e-12))
}
