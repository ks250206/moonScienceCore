///|
test "SciPy / mpmath golden reference table for special functions & error paths" {
  // Golden values verified against mpmath (50 digits) & scipy.special
  // erf(0.5) = 0.52049987781304653768
  assert_true(@numeric.approx_eq(@special.erf(0.5), 0.5204998778130465, rtol=1.0e-14))
  // erfc(4.5) = 1.9661604415428876e-10
  assert_true(@numeric.approx_eq(@special.erfc(4.5), 1.9661604415428876e-10, rtol=1.0e-12))
  // erfcx(5.0) = 0.11070463773306864
  assert_true(@numeric.approx_eq(@special.erfcx(5.0), 0.11070463773306864, rtol=1.0e-13))
  // digamma(1.0) = -gamma_Euler = -0.57721566490153286
  assert_true(@numeric.approx_eq(@special.digamma(1.0), -0.57721566490153286, rtol=1.0e-12))
  // digamma(2.5) = 0.7031566406452432
  assert_true(@numeric.approx_eq(@special.digamma(2.5), 0.7031566406452432, rtol=1.0e-12))
  // gammainc(2.5, 3.0) = 0.6937810815867264
  assert_true(@numeric.approx_eq(@special.gammainc(2.5, 3.0), 0.6937810815867264, rtol=1.0e-12))
  // betainc(2.0, 3.0, 0.4) = 0.5248
  assert_true(@numeric.approx_eq(@special.betainc(2.0, 3.0, 0.4), 0.5248, rtol=1.0e-13))
  // voigt_profile(0.0, 1.0, 1.0) = erfcx(1/sqrt(2)) / sqrt(2*pi) = 0.2087092805202863
  assert_true(@numeric.approx_eq(@special.voigt_profile(0.0, 1.0, 1.0), 0.2087092805202863, rtol=1.0e-11))
  // Bessel I0(2.0) = 2.2795853023360673, I1(2.0) = 1.590636854637329
  assert_true(@numeric.approx_eq(@special.bessel_i0(2.0), 2.2795853023360673, rtol=1.0e-6))
  assert_true(@numeric.approx_eq(@special.bessel_i1(2.0), 1.590636854637329, rtol=1.0e-6))
  // Chebyshev T_4(0.5) = cos(4 * pi/3) = -0.5, Hermite H_3(1.5) = 8*1.5^3 - 12*1.5 = 9.0
  assert_true(@numeric.approx_eq(@special.chebyshev_t(4, 0.5), -0.5, atol=1.0e-14))
  assert_true(@numeric.approx_eq(@special.hermite_h(3, 1.5), 9.0, atol=1.0e-13))

  // OutOfRange error paths
  let bad_erfinv = try { ignore(@special.erfinv(1.5)); false } catch { @numeric.OutOfRange(_) => true; _ => false }
  let bad_k0 = try { ignore(@special.bessel_k0(0.0)); false } catch { @numeric.OutOfRange(_) => true; _ => false }
  let bad_beta = try { ignore(@special.betainc(1.0, 1.0, -0.1)); false } catch { @numeric.OutOfRange(_) => true; _ => false }
  assert_true(bad_erfinv && bad_k0 && bad_beta)
}
