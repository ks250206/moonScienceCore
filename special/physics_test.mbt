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
