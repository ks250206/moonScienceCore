///|
fn assert_rel_close(
  actual : Double,
  expected : Double,
  tol : Double,
) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort("expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})")
  }
}

///|
test "bessel y0 y1 i0 i1 k0 k1 double precision" {
  // Reference values from scipy.special (17-digit)
  assert_rel_close(@special.bessel_y0(0.1), -1.5342386513503667, 1.0e-13)
  assert_rel_close(@special.bessel_y0(1.0), 0.08825696421567697, 1.0e-13)
  assert_rel_close(@special.bessel_y0(8.0), 0.22352148938756622, 1.0e-13)
  assert_rel_close(@special.bessel_y0(25.0), -0.12724943226800614, 1.0e-13)

  assert_rel_close(@special.bessel_y1(0.1), -6.4589510947020274, 1.0e-13)
  assert_rel_close(@special.bessel_y1(1.0), -0.7812128213002888, 1.0e-13)
  assert_rel_close(@special.bessel_y1(8.0), -0.15806046173124746, 1.0e-13)
  assert_rel_close(@special.bessel_y1(25.0), -0.098829964783237551, 1.0e-13)

  assert_rel_close(@special.bessel_i0(0.1), 1.0025015629340956, 1.0e-13)
  assert_rel_close(@special.bessel_i0(1.0), 1.2660658777520082, 1.0e-13)
  assert_rel_close(@special.bessel_i0(8.0), 427.56411572180474, 1.0e-13)
  assert_rel_close(@special.bessel_i0(25.0), 5774560606.4663105, 1.0e-13)

  assert_rel_close(@special.bessel_i1(0.1), 0.050062526047092694, 1.0e-13)
  assert_rel_close(@special.bessel_i1(1.0), 0.56515910399248515, 1.0e-13)
  assert_rel_close(@special.bessel_i1(8.0), 399.87313678255992, 1.0e-13)
  assert_rel_close(@special.bessel_i1(25.0), 5657865129.8787022, 1.0e-13)

  assert_rel_close(@special.bessel_k0(0.1), 2.4270690247020164, 1.0e-13)
  assert_rel_close(@special.bessel_k0(1.0), 0.42102443824070823, 1.0e-13)
  assert_rel_close(@special.bessel_k0(8.0), 0.00014647070522281542, 1.0e-12)
  assert_rel_close(@special.bessel_k0(25.0), 3.4641615622131143e-12, 1.0e-11)

  assert_rel_close(@special.bessel_k1(0.1), 9.853844780870606, 1.0e-13)
  assert_rel_close(@special.bessel_k1(1.0), 0.60190723019723458, 1.0e-13)
  assert_rel_close(@special.bessel_k1(8.0), 0.00015536921180500112, 1.0e-12)
  assert_rel_close(@special.bessel_k1(25.0), 3.5327780731999337e-12, 1.0e-11)

  // General integer order I_n and K_n (recurrence identity: I_{n-1} - I_{n+1} = 2n/x * I_n, K_{n+1} - K_{n-1} = 2n/x * K_n)
  let i2 = @special.bessel_in(2, 2.5)
  let i3 = @special.bessel_in(3, 2.5)
  let i4 = @special.bessel_in(4, 2.5)
  assert_rel_close(i2 - i4, (6.0 / 2.5) * i3, 1.0e-13)
  assert_rel_close(@special.bessel_in(-3, 2.5), i3, 1.0e-14)
  let k2 = @special.bessel_kn(2, 2.5)
  let k3 = @special.bessel_kn(3, 2.5)
  let k4 = @special.bessel_kn(4, 2.5)
  assert_rel_close(k4 - k2, (6.0 / 2.5) * k3, 1.0e-13)
  assert_rel_close(@special.bessel_kn(-3, 2.5), k3, 1.0e-14)
}

///|
test "spherical bessel and harmonics" {
  assert_rel_close(@special.spherical_jn(0, 0.1), 0.99833416646828155, 1.0e-13)
  assert_rel_close(@special.spherical_jn(1, 1.5), 0.39617297071222229, 1.0e-13)
  assert_rel_close(@special.spherical_jn(5, 0.1), 9.6163102329164501e-10, 1.0e-12)
  assert_rel_close(@special.spherical_jn(5, 10.0), -0.055534511621452162, 1.0e-13)

  assert_rel_close(@special.spherical_yn(0, 0.1), -9.9500416527802571, 1.0e-13)
  assert_rel_close(@special.spherical_yn(2, 1.5), -1.3457126936204509, 1.0e-13)
  assert_rel_close(@special.spherical_yn(5, 10.0), 0.093833541678691818, 1.0e-13)

  let y21 = @special.spherical_harmonic(2, 1, 0.7, 1.2)
  assert_rel_close(y21.re, -0.13793285913076953, 1.0e-13)
  assert_rel_close(y21.im, -0.3547842273577298, 1.0e-13)

  let y3m2 = @special.spherical_harmonic(3, -2, 1.1, 0.5)
  assert_rel_close(y3m2.re, 0.19893372113071786, 1.0e-13)
  assert_rel_close(y3m2.im, -0.30982091398332412, 1.0e-13)

  let y40 = @special.spherical_harmonic(4, 0, 0.4, 0.0)
  assert_rel_close(y40.re, 0.28974860846522815, 1.0e-13)
  assert_rel_close(y40.im, 0.0, 1.0e-14)
}

///|
test "debye fermi_dirac lambert_w" {
  assert_rel_close(@special.debye(1, 0.1), 0.97527775000472328, 1.0e-13)
  assert_rel_close(@special.debye(1, 5.0), 0.32087619770014614, 1.0e-13)
  assert_rel_close(@special.debye(3, 0.1), 0.96299994048721105, 1.0e-13)
  assert_rel_close(@special.debye(3, 1.0), 0.67441556407781467, 1.0e-13)
  assert_rel_close(@special.debye(3, 5.0), 0.11759741179993397, 1.0e-13)
  assert_rel_close(@special.debye(3, 20.0), 0.0024352200674805482, 1.0e-13)

  assert_rel_close(@special.fermi_dirac(-0.5, -5.0), 0.0067060199892682087, 1.0e-11)
  assert_rel_close(@special.fermi_dirac(-0.5, 0.0), 0.60489864342163036, 1.0e-11)
  assert_rel_close(@special.fermi_dirac(-0.5, 10.0), 3.5527792395366173, 1.0e-10)
  assert_rel_close(@special.fermi_dirac(0.5, -5.0), 0.0067219543145059131, 1.0e-11)
  assert_rel_close(@special.fermi_dirac(0.5, 0.0), 0.76514702462540796, 1.0e-11)
  assert_rel_close(@special.fermi_dirac(0.5, 2.0), 2.8237212774015843, 1.0e-11)
  assert_rel_close(@special.fermi_dirac(0.5, 10.0), 24.084656964637652, 1.0e-10)
  assert_rel_close(@special.fermi_dirac(0.5, 20.0), 67.491512221658922, 1.0e-10)
  assert_rel_close(@special.fermi_dirac(1.5, 10.0), 101.00510084332601, 1.0e-10)

  assert_rel_close(@special.lambert_w0(-0.3), -0.48940222718021492, 1.0e-14)
  assert_rel_close(@special.lambert_w0(0.0), 0.0, 1.0e-15)
  assert_rel_close(@special.lambert_w0(1.0), 0.56714329040978384, 1.0e-14)
  assert_rel_close(@special.lambert_w0(1.01), 0.5707515713308675, 1.0e-14)
  assert_rel_close(@special.lambert_w0(10.0), 1.7455280027406994, 1.0e-14)
  assert_rel_close(@special.lambert_w0(100.0), 3.3856301402900502, 1.0e-14)
  assert_rel_close(@special.lambert_wm1(-0.35), -1.3497172521922494, 1.0e-14)
  assert_rel_close(@special.lambert_wm1(-0.2), -2.5426413577735265, 1.0e-14)
  assert_rel_close(@special.lambert_wm1(-0.01), -6.4727751243940048, 1.0e-14)
}

///|
test "special optimizations: Bessel Wronskians, large args, wofz staged CF, FD Sommerfeld/underflow, Debye asymptotic" {
  // 1. Exact Bessel Wronskian identities across all piecewise boundaries
  // J1(x)*Y0(x) - J0(x)*Y1(x) == 2/(pi*x) and I0(x)*K1(x) + I1(x)*K0(x) == 1/x
  for x in [0.05, 0.5, 1.99, 2.01, 3.99, 4.01, 7.99, 8.01, 15.99, 16.01, 25.0, 50.0, 100.0] {
    let w_jy = @special.bessel_j1(x) * @special.bessel_y0(x) -
      @special.bessel_j0(x) * @special.bessel_y1(x)
    assert_rel_close(w_jy, 2.0 / (@numeric.PI * x), 1.0e-12)
    let w_ik = @special.bessel_i0(x) * @special.bessel_k1(x) +
      @special.bessel_i1(x) * @special.bessel_k0(x)
    assert_rel_close(w_ik, 1.0 / x, 1.0e-12)
  }
  // Large-argument stability: K0(300.0) and I2(100.0)
  let k0_300 = @special.bessel_k0(300.0)
  assert_true((k0_300 - 3.7236948548891435e-132).abs() <= 1.0e-12 * 3.7236948548891435e-132)
  assert_rel_close(@special.bessel_in(2, 100.0), 1.0523843193243101e+42, 1.0e-12)

  // 2. wofz Goertzel/Knuth Horner and staged CF across all thresholds
  let w1 = @special.wofz(@complex.Complex::new(1.2, 0.7))
  assert_rel_close(w1.re, 2.8074027400360063e-01, 1.0e-13)
  assert_rel_close(w1.im, 2.9185091013063558e-01, 1.0e-13)
  let w2 = @special.wofz(@complex.Complex::new(-0.5, 2.3))
  assert_rel_close(w2.re, 2.1934705130341670e-01, 1.0e-13)
  assert_rel_close(w2.im, -4.1427673583089603e-02, 1.0e-13)
  let w7 = @special.wofz(@complex.Complex::new(7.5, 0.5))
  assert_rel_close(w7.re, 5.1307415850637347e-03, 1.0e-13)
  assert_rel_close(w7.im, 7.5560863957172805e-02, 1.0e-13)
  let w11 = @special.wofz(@complex.Complex::new(11.0, 1.0))
  assert_rel_close(w11.re, 4.6819016496544574e-03, 1.0e-13)
  assert_rel_close(w11.im, 5.1073556390130607e-02, 1.0e-13)
  let w16 = @special.wofz(@complex.Complex::new(16.0, 2.0))
  assert_rel_close(w16.re, 4.3646732899166735e-03, 1.0e-13)
  assert_rel_close(w16.im, 3.4782336158260818e-02, 1.0e-13)
  let w30 = @special.wofz(@complex.Complex::new(30.0, 3.0))
  assert_rel_close(w30.re, 1.8650520396340047e-03, 1.0e-13)
  assert_rel_close(w30.im, 1.8629969686364465e-02, 1.0e-13)
  // voigt_profile_array matches voigt_profile exactly
  let v_xs = [-20.0, -5.0, -1.0, 0.0, 1.2, 8.0, 25.0]
  let v_arr = @special.voigt_profile_array(v_xs, 0.8, 0.5)
  for i = 0; i < v_xs.length(); i = i + 1 {
    assert_rel_close(v_arr[i], @special.voigt_profile(v_xs[i], 0.8, 0.5), 1.0e-14)
  }

  // 3. Fermi-Dirac: underflow safety, j=0 closed form, Sommerfeld expansion
  let fd_tiny = @special.fermi_dirac(0.5, -700.0)
  assert_true(@numeric.is_finite(fd_tiny) && fd_tiny == @math.exp(-700.0))
  assert_rel_close(@special.fermi_dirac(0.0, 0.0), @numeric.LN_2, 1.0e-14)
  assert_rel_close(@special.fermi_dirac(0.0, 5.0), @math.ln(1.0 + @math.exp(5.0)), 1.0e-14)
  assert_rel_close(@special.fermi_dirac(0.5, 30.0), 1.2377734775009046e+02, 1.0e-12)
  assert_rel_close(@special.fermi_dirac(-0.5, 35.0), 6.6733321717933327e+00, 1.0e-12)
  assert_rel_close(@special.fermi_dirac(1.0, 30.0), 450.0 + @numeric.PI * @numeric.PI / 6.0, 1.0e-13)
  assert_rel_close(@special.fermi_dirac(2.0, 30.0), 4500.0 + 30.0 * @numeric.PI * @numeric.PI / 6.0, 1.0e-13)
  // Singular j -> -1 regime (j = -0.9) verified against 50-digit mpmath across eta = 1 boundary
  assert_rel_close(@special.fermi_dirac(-0.9, 0.5), 0.6606917218361782, 1.0e-12)
  assert_rel_close(@special.fermi_dirac(-0.9, 1.0), 0.7901478263982508, 1.0e-12)
  assert_rel_close(@special.fermi_dirac(-0.9, 1.0001), 0.7901720480812495, 1.0e-12)
  assert_rel_close(@special.fermi_dirac(-0.9, 10.0), 1.3211370575498447, 1.0e-12)
  assert_rel_close(@special.fermi_dirac(-0.9, 25.0), 1.449937769322047, 1.0e-12)

  // 4. Debye Bernoulli (small x) and asymptotic (large x)
  assert_rel_close(@special.debye(3, 100.0), 1.9481818206800481e-05, 1.0e-13)
  assert_rel_close(@special.debye(1, 50.0), (@numeric.PI * @numeric.PI / 6.0) / 50.0, 1.0e-13)
}
