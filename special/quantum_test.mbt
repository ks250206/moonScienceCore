///|
fn assert_q_close(actual : Double, expected : Double, tol : Double) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort(
      "expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})",
    )
  }
}

///|
test "real_spherical_harmonic analytical values and orthonormality" {
  let theta = 0.91
  let phi = 1.37
  let st = @math.sin(theta)
  let ct = @math.cos(theta)
  let x = st * @math.cos(phi)
  let y = st * @math.sin(phi)
  let z = ct
  let inv_4pi = 1.0 / (4.0 * @numeric.PI)
  // s orbital
  assert_q_close(
    @special.real_spherical_harmonic(0, 0, theta, phi),
    inv_4pi.sqrt(),
    1.0e-14,
  )
  // p orbitals: m=1 -> x, m=-1 -> y, m=0 -> z
  let p_pre = (3.0 * inv_4pi).sqrt()
  assert_q_close(
    @special.real_spherical_harmonic(1, 1, theta, phi),
    p_pre * x,
    1.0e-14,
  )
  assert_q_close(
    @special.real_spherical_harmonic(1, -1, theta, phi),
    p_pre * y,
    1.0e-14,
  )
  assert_q_close(
    @special.real_spherical_harmonic(1, 0, theta, phi),
    p_pre * z,
    1.0e-14,
  )
  // d orbitals
  assert_q_close(
    @special.real_spherical_harmonic(2, 0, theta, phi),
    (5.0 / (16.0 * @numeric.PI)).sqrt() * (3.0 * z * z - 1.0),
    1.0e-14,
  )
  assert_q_close(
    @special.real_spherical_harmonic(2, 1, theta, phi),
    (15.0 * inv_4pi).sqrt() * x * z,
    1.0e-14,
  )
  assert_q_close(
    @special.real_spherical_harmonic(2, -1, theta, phi),
    (15.0 * inv_4pi).sqrt() * y * z,
    1.0e-14,
  )
  assert_q_close(
    @special.real_spherical_harmonic(2, 2, theta, phi),
    (15.0 / (16.0 * @numeric.PI)).sqrt() * (x * x - y * y),
    1.0e-14,
  )
  assert_q_close(
    @special.real_spherical_harmonic(2, -2, theta, phi),
    (15.0 * inv_4pi).sqrt() * x * y,
    1.0e-14,
  )
  // Verify relation to complex spherical_harmonic for l = 3
  for m = 1; m <= 3; m = m + 1 {
    let yc = @special.spherical_harmonic(3, m, theta, phi)
    let sign = if (m & 1) != 0 { -1.0 } else { 1.0 }
    assert_q_close(
      @special.real_spherical_harmonic(3, m, theta, phi),
      @numeric.SQRT_2 * sign * yc.re,
      1.0e-13,
    )
    assert_q_close(
      @special.real_spherical_harmonic(3, -m, theta, phi),
      @numeric.SQRT_2 * sign * yc.im,
      1.0e-13,
    )
  }
  // Orthonormality check on 2D product grid (Gauss-Legendre in cos(theta) via midpoint? Use 24-pt Simpson/trapezoidal in phi & 16-pt GL in u = cos(theta))
  // Exact 8-point Gauss-Legendre on [-1, 1] integrates degree <= 15 polynomials in cos(theta) exactly (good up to l <= 7)
  let gl_u : Array[Double] = [
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
  ]
  let gl_w : Array[Double] = [
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
  ]
  let n_phi = 16
  let dphi = @numeric.TAU / n_phi.to_double()
  let pairs : Array[(Int, Int)] = [
    (0, 0), (1, -1), (1, 0), (1, 1), (2, -2), (2, 0), (2, 1), (2, 2), (3, -2), (3, 3),
  ]
  for a = 0; a < pairs.length(); a = a + 1 {
    let (l1, m1) = pairs[a]
    for b = a; b < pairs.length(); b = b + 1 {
      let (l2, m2) = pairs[b]
      let mut integral = 0.0
      for iu = 0; iu < gl_u.length(); iu = iu + 1 {
        let th = @math.acos(gl_u[iu])
        let wu = gl_w[iu]
        for ip = 0; ip < n_phi; ip = ip + 1 {
          let ph = ip.to_double() * dphi
          integral += wu *
            dphi *
            @special.real_spherical_harmonic(l1, m1, th, ph) *
            @special.real_spherical_harmonic(l2, m2, th, ph)
        }
      }
      let expected = if a == b { 1.0 } else { 0.0 }
      assert_q_close(integral, expected, 1.0e-13)
    }
  }
}

///|
test "assoc_laguerre_l exact formulas and recurrence" {
  let alpha = 2.5
  let x = 1.7
  // Exact closed forms
  assert_q_close(@special.assoc_laguerre_l(0, alpha, x), 1.0, 1.0e-15)
  assert_q_close(
    @special.assoc_laguerre_l(1, alpha, x),
    1.0 + alpha - x,
    1.0e-14,
  )
  let l2_exact = 0.5 * x * x - (alpha + 2.0) * x + 0.5 * (alpha + 1.0) * (alpha + 2.0)
  assert_q_close(@special.assoc_laguerre_l(2, alpha, x), l2_exact, 1.0e-14)
  let l3_exact = -x * x * x / 6.0 +
    0.5 * (alpha + 3.0) * x * x -
    0.5 * (alpha + 2.0) * (alpha + 3.0) * x +
    (alpha + 1.0) * (alpha + 2.0) * (alpha + 3.0) / 6.0
  assert_q_close(@special.assoc_laguerre_l(3, alpha, x), l3_exact, 1.0e-13)
  // Identity: L_n^{(alpha)}(x) = L_n^{(alpha+1)}(x) - L_{n-1}^{(alpha+1)}(x)
  for n = 1; n <= 8; n = n + 1 {
    let lhs = @special.assoc_laguerre_l(n, 1.5, 3.2)
    let rhs = @special.assoc_laguerre_l(n, 2.5, 3.2) -
      @special.assoc_laguerre_l(n - 1, 2.5, 3.2)
    assert_q_close(lhs, rhs, 1.0e-12)
  }
}

///|
test "boys_fn accuracy across all regimes" {
  // T = 0 exact
  for m = 0; m <= 12; m = m + 1 {
    assert_q_close(@special.boys_fn(m, 0.0), 1.0 / (2 * m + 1).to_double(), 1.0e-15)
  }
  // Exact F_0(T) = sqrt(pi)/(2*sqrt(T)) * erf(sqrt(T))
  let ts : Array[Double] = [1.0e-6, 0.01, 0.5, 2.5, 10.0, 29.5, 30.5, 50.0, 200.0, 600.0]
  for t in ts {
    let f0_ref = 0.5 * @numeric.SQRT_PI * @special.erf(t.sqrt()) / t.sqrt()
    assert_q_close(@special.boys_fn(0, t), f0_ref, 1.0e-14)
  }
  // Downward recurrence identity: (2m+1)*F_m(T) - 2*T*F_{m+1}(T) = exp(-T)
  let check_ts : Array[Double] = [1.0e-4, 0.3, 3.7, 15.0, 29.9, 30.1, 45.0, 120.0]
  for t in check_ts {
    let emt = @math.exp(-t)
    for m = 0; m <= 15; m = m + 1 {
      let fm = @special.boys_fn(m, t)
      let fmp1 = @special.boys_fn(m + 1, t)
      let lhs = (2 * m + 1).to_double() * fm - 2.0 * t * fmp1
      // Relative to (2m+1)*fm
      let scale = (2 * m + 1).to_double() * fm
      assert_q_close((lhs - emt) / scale, 0.0, 1.0e-13)
    }
  }
  // Cross-check continuity across regime boundary T = m + 30
  let f5_left = @special.boys_fn(5, 34.999999)
  let f5_right = @special.boys_fn(5, 35.000001)
  // Derivative dF_m/dT = -F_{m+1}(T)
  let df5 = -@special.boys_fn(6, 35.0)
  assert_q_close((f5_right - f5_left) / 2.0e-6, df5, 1.0e-6)
  // Direct high-order Gauss-Legendre integral verification on [0, 1] for F_4(3.2)
  let gl_x : Array[Double] = [
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
  ]
  let gl_w : Array[Double] = [
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
  ]
  let mut quad_val = 0.0
  for seg = 0; seg < 4; seg = seg + 1 {
    let a = 0.25 * seg.to_double()
    let b = a + 0.25
    let mid = 0.5 * (a + b)
    let half = 0.5 * (b - a)
    for i = 0; i < gl_x.length(); i = i + 1 {
      let u = mid + half * gl_x[i]
      let u2 = u * u
      quad_val += half * gl_w[i] * u2 * u2 * u2 * u2 * @math.exp(-3.2 * u2)
    }
  }
  assert_q_close(@special.boys_fn(4, 3.2), quad_val, 1.0e-14)
  // Large (m, T) regime 3 check (m = 10, T = 600 vs asymptotic (2m-1)!!*sqrt(pi)/(2^(m+1)*T^(m+1/2)))
  let mut dfact = 1.0
  for k = 1; k <= 19; k = k + 2 {
    dfact *= k.to_double()
  }
  let asymp = dfact * @numeric.SQRT_PI / (@math.pow(2.0, 11.0) * @math.pow(600.0, 10.5))
  assert_q_close(@special.boys_fn(10, 600.0) / asymp, 1.0, 1.0e-14)
}

///|
test "wigner_3j clebsch_gordan and gaunt_coeff" {
  // Known exact 3j values (integer & half-integer)
  assert_q_close(@special.wigner_3j(1.0, 1.0, 2.0, 0.0, 0.0, 0.0), (2.0 / 15.0).sqrt(), 1.0e-14)
  assert_q_close(@special.wigner_3j(2.0, 2.0, 2.0, 0.0, 0.0, 0.0), -(2.0 / 35.0).sqrt(), 1.0e-14)
  assert_q_close(@special.wigner_3j(0.5, 0.5, 1.0, 0.5, -0.5, 0.0), 1.0 / 6.0.sqrt(), 1.0e-14)
  assert_q_close(@special.wigner_3j(0.5, 0.5, 0.0, 0.5, -0.5, 0.0), 1.0 / 2.0.sqrt(), 1.0e-14)
  assert_q_close(@special.wigner_3j(1.5, 1.5, 2.0, 0.5, 0.5, -1.0), 0.0, 1.0e-14)
  assert_q_close(@special.wigner_3j(1.5, 1.5, 2.0, 1.5, -0.5, -1.0), -1.0 / 10.0.sqrt(), 1.0e-14)
  // Selection rules -> 0
  assert_q_close(@special.wigner_3j(1.0, 1.0, 1.0, 0.0, 0.0, 0.0), 0.0, 1.0e-15)
  assert_q_close(@special.wigner_3j(1.0, 1.0, 3.0, 0.0, 0.0, 0.0), 0.0, 1.0e-15)
  assert_q_close(@special.wigner_3j(1.0, 1.0, 2.0, 1.0, 0.0, 0.0), 0.0, 1.0e-15)

  // Clebsch-Gordan: spin-1/2 + spin-1/2 singlet & triplet
  assert_q_close(@special.clebsch_gordan(0.5, 0.5, 0.5, -0.5, 1.0, 0.0), 1.0 / 2.0.sqrt(), 1.0e-14)
  assert_q_close(@special.clebsch_gordan(0.5, -0.5, 0.5, 0.5, 1.0, 0.0), 1.0 / 2.0.sqrt(), 1.0e-14)
  assert_q_close(@special.clebsch_gordan(0.5, 0.5, 0.5, -0.5, 0.0, 0.0), 1.0 / 2.0.sqrt(), 1.0e-14)
  assert_q_close(@special.clebsch_gordan(0.5, -0.5, 0.5, 0.5, 0.0, 0.0), -1.0 / 2.0.sqrt(), 1.0e-14)

  // Unitarity of Clebsch-Gordan for j1 = 3/2, j2 = 1: sum_{m1,m2} <j1 m1 j2 m2 | J M> <j1 m1 j2 m2 | J' M> = delta_{J, J'}
  let j1 = 1.5
  let j2 = 1.0
  let js : Array[Double] = [0.5, 1.5, 2.5]
  let m_tot = 0.5
  for a = 0; a < js.length(); a = a + 1 {
    for b = 0; b < js.length(); b = b + 1 {
      let mut s = 0.0
      let m1s : Array[Double] = [-1.5, -0.5, 0.5, 1.5]
      for m1 in m1s {
        let m2 = m_tot - m1
        if m2.abs() <= j2 + 1.0e-9 {
          s += @special.clebsch_gordan(j1, m1, j2, m2, js[a], m_tot) *
            @special.clebsch_gordan(j1, m1, j2, m2, js[b], m_tot)
        }
      }
      assert_q_close(s, if a == b { 1.0 } else { 0.0 }, 1.0e-13)
    }
  }

  // Gaunt coefficients vs direct numerical spherical integral of Y_{l1}^{m1} Y_{l2}^{m2} Y_{l3}^{m3}
  let gl_u : Array[Double] = [
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
  ]
  let gl_w : Array[Double] = [
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
  ]
  let n_phi = 16
  let dphi = @numeric.TAU / n_phi.to_double()
  let cases : Array[(Int, Int, Int, Int, Int, Int)] = [
    (0, 0, 0, 0, 0, 0),
    (1, 1, 1, -1, 2, 0),
    (2, 1, 2, -2, 2, 1),
    (2, 1, 3, -2, 3, 1),
    (1, 0, 2, 1, 3, -1),
  ]
  for c in cases {
    let (l1, m1, l2, m2, l3, m3) = c
    let g_val = @special.gaunt_coeff(l1, m1, l2, m2, l3, m3)
    let mut num_re = 0.0
    let mut num_im = 0.0
    for iu = 0; iu < gl_u.length(); iu = iu + 1 {
      let th = @math.acos(gl_u[iu])
      let wu = gl_w[iu]
      for ip = 0; ip < n_phi; ip = ip + 1 {
        let ph = ip.to_double() * dphi
        let prod = @special.spherical_harmonic(l1, m1, th, ph) *
          @special.spherical_harmonic(l2, m2, th, ph) *
          @special.spherical_harmonic(l3, m3, th, ph)
        num_re += wu * dphi * prod.re
        num_im += wu * dphi * prod.im
      }
    }
    assert_q_close(g_val, num_re, 1.0e-13)
    assert_q_close(num_im, 0.0, 1.0e-13)
  }

  // Large-j cancellation-free Wigner 3j regression checks (verified against 50-digit mpmath)
  assert_q_close(
    @special.wigner_3j(40.0, 35.0, 25.0, 7.0, -3.0, -4.0),
    0.011186176174346554,
    1.0e-15,
  )
  assert_q_close(
    @special.wigner_3j(60.0, 60.0, 60.0, 0.0, 0.0, 0.0),
    0.010020579535799245,
    1.0e-15,
  )
  assert_q_close(
    @special.wigner_3j(80.0, 80.0, 80.0, 1.0, -1.0, 0.0),
    -0.0037655407925478693,
    1.0e-15,
  )
  assert_q_close(
    @special.wigner_3j(100.0, 100.0, 100.0, 0.0, 0.0, 0.0),
    0.006032391313465684,
    1.0e-15,
  )

  // Int64 fast-path orthogonality check for moderate j (a1,a2,a3 <= 20):
  // sum_{j3} (2*j3 + 1) * wigner_3j(j1, j2, j3, m1, m2, -(m1+m2))^2 = 1
  let mut norm_sq = 0.0
  for j3 = 4; j3 <= 16; j3 = j3 + 1 {
    let w = @special.wigner_3j(10.0, 6.0, j3.to_double(), 3.0, -1.0, -2.0)
    norm_sq += (2 * j3 + 1).to_double() * w * w
  }
  assert_q_close(norm_sq, 1.0, 1.0e-13)

  // High-l spherical harmonic check across l <= 40 / l > 40 boundary
  let y_c20 = @special.spherical_harmonic(20, 7, 1.1, 0.8)
  let y_r20 = @special.real_spherical_harmonic(20, 7, 1.1, 0.8)
  assert_q_close(y_r20, -@numeric.SQRT_2 * y_c20.re, 1.0e-13)
  let y_c45 = @special.spherical_harmonic(45, -12, 1.1, 0.8)
  let y_r45 = @special.real_spherical_harmonic(45, -12, 1.1, 0.8)
  assert_q_close(y_r45, -@numeric.SQRT_2 * y_c45.im, 1.0e-13)
}
