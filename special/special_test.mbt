///|
test "erf, erfc, erfcx, and erfinv accuracy against reference values" {
  // Reference values from scipy.special / mpmath
  assert_true(@numeric.approx_eq(@special.erf(0.0), 0.0, atol=1.0e-15))
  assert_true(
    @numeric.approx_eq(
      @special.erf(1.0),
      0.84270079294971486934,
      rtol=1.0e-14,
      atol=1.0e-14,
    ),
  )
  assert_true(
    @numeric.approx_eq(
      @special.erf(2.5),
      0.99959304798255504106,
      rtol=1.0e-14,
      atol=1.0e-14,
    ),
  )
  assert_true(
    @numeric.approx_eq(
      @special.erfc(3.0),
      2.20904969985854413728e-5,
      rtol=1.0e-13,
      atol=1.0e-15,
    ),
  )
  assert_true(
    @numeric.approx_eq(
      @special.erfcx(10.0),
      0.056140992743820263,
      rtol=1.0e-13,
      atol=1.0e-15,
    ),
  )
  // Round-trip erfinv(erf(x)) == x
  for x in [-2.0, -0.5, 0.0, 0.3, 1.5, 3.0] {
    let y = @special.erf(x)
    assert_true(@numeric.approx_eq(@special.erfinv(y), x, rtol=1.0e-12, atol=1.0e-12))
  }
}

///|
test "Faddeeva wofz and Voigt profile" {
  // w(0) = 1
  assert_true(
    @special.wofz(@complex.Complex::zero()).approx_eq(
      @complex.Complex::one(),
      atol=1.0e-12,
    ),
  )
  // On imaginary axis: w(i*y) = erfcx(y)
  for y in [0.1, 1.0, 3.5, 10.0, 20.0] {
    let w = @special.wofz(@complex.Complex::new(0.0, y))
    assert_true(
      @numeric.approx_eq(w.re, @special.erfcx(y), rtol=1.0e-11, atol=1.0e-12),
    )
    assert_true(@numeric.approx_eq(w.im, 0.0, atol=1.0e-12))
  }
  // On real axis: Re(w(x)) = exp(-x^2)
  for x in [0.5, 1.5, 3.0] {
    let w = @special.wofz(@complex.Complex::new(x, 0.0))
    assert_true(
      @numeric.approx_eq(w.re, @math.exp(-x * x), rtol=1.0e-11, atol=1.0e-12),
    )
  }
  // Complex reference value: w(1 + i) ~= 0.3047442052569126 + 0.2082189382028316i
  let w11 = @special.wofz(@complex.Complex::new(1.0, 1.0))
  assert_true(@numeric.approx_eq(w11.re, 0.3047442052569126, rtol=1.0e-11))
  assert_true(@numeric.approx_eq(w11.im, 0.2082189382028316, rtol=1.0e-11))
  // Voigt profile integrates to 1
  let xs = @numeric.linspace(-40.0, 40.0, 4001)
  let ys : Array[Double] = []
  for x in xs {
    ys.push(@special.voigt_profile(x, 1.2, 0.8))
  }
  let area = @numeric.trapz(ys, xs)
  assert_true(@numeric.approx_eq(area, 1.0, rtol=1.0e-2, atol=1.0e-2))
}

///|
test "Gamma, Beta, incomplete functions, Bessel, and Legendre" {
  // Gamma(0.5) = sqrt(pi), Gamma(5) = 24
  assert_true(@numeric.approx_eq(@special.gamma(0.5), @numeric.SQRT_PI, rtol=1.0e-13))
  assert_true(@numeric.approx_eq(@special.gamma(5.0), 24.0, rtol=1.0e-13))
  assert_true(@numeric.approx_eq(@special.beta(2.0, 3.0), 1.0 / 12.0, rtol=1.0e-13))
  // P(1, x) = 1 - exp(-x)
  assert_true(
    @numeric.approx_eq(@special.gammainc(1.0, 2.0), 1.0 - @math.exp(-2.0), rtol=1.0e-13),
  )
  // P(a, x) + Q(a, x) = 1
  assert_true(
    @numeric.approx_eq(
      @special.gammainc(3.5, 4.2) + @special.gammaincc(3.5, 4.2),
      1.0,
      rtol=1.0e-13,
    ),
  )
  // I_x(1, 1) = x, I_0.5(a, a) = 0.5
  assert_true(@numeric.approx_eq(@special.betainc(1.0, 1.0, 0.37), 0.37, rtol=1.0e-13))
  assert_true(@numeric.approx_eq(@special.betainc(2.5, 2.5, 0.5), 0.5, rtol=1.0e-13))
  // Bessel J0(0) = 1, J0(2.404825557695773) ~= 0, J1(1.0) ~= 0.4400505857449335
  assert_true(@numeric.approx_eq(@special.bessel_j0(0.0), 1.0, atol=1.0e-9))
  assert_true(@numeric.approx_eq(@special.bessel_j0(2.404825557695773), 0.0, atol=1.0e-7))
  assert_true(@numeric.approx_eq(@special.bessel_j1(1.0), 0.4400505857449335, rtol=1.0e-7))
  // J2(2.0) ~= 0.3528340286156377
  assert_true(@numeric.approx_eq(@special.bessel_jn(2, 2.0), 0.3528340286156377, rtol=1.0e-7))
  // Legendre P_3(x) = 0.5*(5x^3 - 3x)
  let x = 0.6
  assert_true(
    @numeric.approx_eq(@special.legendre_p(3, x), 0.5 * (5.0 * x * x * x - 3.0 * x), rtol=1.0e-14),
  )
  // Bessel Y2(2.0) ~= -0.6174081041906827, K0(1.0) ~= 0.4210244382407083, K1(1.0) ~= 0.6019072301972346
  assert_true(@numeric.approx_eq(@special.bessel_yn(2, 2.0), -0.6174081041906827, rtol=1.0e-6))
  assert_true(@numeric.approx_eq(@special.bessel_k0(1.0), 0.4210244382407083, rtol=1.0e-6))
  assert_true(@numeric.approx_eq(@special.bessel_k1(1.0), 0.6019072301972346, rtol=1.0e-6))
  assert_true(@numeric.approx_eq(@special.factorial(10), 3628800.0))
  assert_true(@numeric.approx_eq(@special.binomial(10, 3), 120.0))
}
