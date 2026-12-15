///|
/// Reference Lorentz oscillator complex dielectric function:
/// `eps(x) = eps_inf + amp / (x0^2 - x^2 - i * gamma * x)`.
fn lorentz_eps(
  x : Double,
  eps_inf : Double,
  amp : Double,
  x0 : Double,
  gamma : Double,
) -> (Double, Double) {
  let d = x0 * x0 - x * x
  let g = gamma * x
  let denom = d * d + g * g
  (eps_inf + amp * d / denom, amp * g / denom)
}

///|
/// Independent O(n^2) reference implementation of the exact singularity-subtracted
/// composite trapezoidal Kramers–Kronig transform on an ascending grid `(xs, gs)`.
fn direct_kk_reference(
  xs : Array[Double],
  gs : Array[Double],
  offset : Double,
) -> Array[Double] {
  let n = xs.length()
  let a = xs[0]
  let b = xs[n - 1]
  let a2 = a * a
  let b2 = b * b
  let weights = Array::make(n, 0.0)
  weights[0] = 0.5 * (xs[1] - xs[0])
  for j = 1; j < n - 1; j = j + 1 {
    weights[j] = 0.5 * (xs[j + 1] - xs[j - 1])
  }
  weights[n - 1] = 0.5 * (xs[n - 1] - xs[n - 2])

  let derivs = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    if i >= 2 && i <= n - 3 {
      let h = xs[i + 1] - xs[i]
      let tol = 1.0e-7 * h
      if (xs[i] - xs[i - 1] - h).abs() <= tol &&
        (xs[i - 1] - xs[i - 2] - h).abs() <= tol &&
        (xs[i + 2] - xs[i + 1] - h).abs() <= tol {
        derivs[i] = (-gs[i + 2] + 8.0 * gs[i + 1] - 8.0 * gs[i - 1] + gs[i - 2]) /
          (12.0 * h)
        continue
      }
    }
    if i == 0 {
      let h0 = xs[1] - xs[0]
      let h1 = xs[2] - xs[1]
      let d0 = (gs[1] - gs[0]) / h0
      let d1 = (gs[2] - gs[1]) / h1
      derivs[i] = d0 - h0 / (h0 + h1) * (d1 - d0)
    } else if i == n - 1 {
      let h0 = xs[n - 2] - xs[n - 3]
      let h1 = xs[n - 1] - xs[n - 2]
      let d0 = (gs[n - 2] - gs[n - 3]) / h0
      let d1 = (gs[n - 1] - gs[n - 2]) / h1
      derivs[i] = d1 + h1 / (h0 + h1) * (d1 - d0)
    } else {
      let hl = xs[i] - xs[i - 1]
      let hr = xs[i + 1] - xs[i]
      derivs[i] = (
          hl * (gs[i + 1] - gs[i]) / hr + hr * (gs[i] - gs[i - 1]) / hl
        ) /
        (hl + hr)
    }
  }

  let out = Array::make(n, 0.0)
  let two_over_pi = 2.0 / @numeric.PI
  let inv_pi = 1.0 / @numeric.PI
  for i = 0; i < n; i = i + 1 {
    let e = xs[i]
    let e2 = e * e
    let gi = gs[i]
    let mut integral = 0.0
    for j = 0; j < n; j = j + 1 {
      let val = if j == i {
        if e == 0.0 {
          derivs[i]
        } else {
          0.5 * derivs[i]
        }
      } else {
        let xj = xs[j]
        xj * (gs[j] - gi) / (xj * xj - e2)
      }
      integral += weights[j] * val
    }
    let boundary = if gi == 0.0 {
      0.0
    } else if i > 0 && i < n - 1 {
      gi * inv_pi * @math.ln((b2 - e2) / (e2 - a2))
    } else if i == 0 {
      if e == 0.0 {
        0.0
      } else {
        let h0 = xs[1] - xs[0]
        let a_ext = if a > h0 { a - h0 } else { 0.0 }
        let denom = e2 - a_ext * a_ext
        if denom > 0.0 {
          gi * inv_pi * @math.ln((b2 - e2) / denom)
        } else {
          0.0
        }
      }
    } else {
      let h_last = xs[n - 1] - xs[n - 2]
      let b_ext = b + h_last
      gi * inv_pi * @math.ln((b_ext * b_ext - e2) / (e2 - a2))
    }
    out[i] = offset + two_over_pi * integral + boundary
  }
  out
}

///|
fn assert_invalid_input(
  x : Array[Double],
  imag_y : Array[Double],
  offset~ : Double = 0.0,
) -> Unit raise Error {
  let mut got_invalid_input = false
  try {
    let _ = @fft.kramers_kronig(x, imag_y, offset~)
  } catch {
    @numeric.InvalidInput(_) => got_invalid_input = true
    _ => fail("expected @numeric.InvalidInput")
  }
  assert_true(got_invalid_input)
}

///|
test "kramers_kronig Lorentzian oscillator analytical accuracy in interior" {
  let eps_inf = 2.25
  let amp = 12.0
  let x0 = 3.0
  let gamma = 0.6
  let n = 1025
  let x_max = 40.0
  let h = x_max / (n - 1).to_double()
  let xs = Array::makei(n, fn(i) { i.to_double() * h })
  let eps1_exact = Array::make(n, 0.0)
  let eps2 = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let (e1, e2) = lorentz_eps(xs[i], eps_inf, amp, x0, gamma)
    eps1_exact[i] = e1
    eps2[i] = e2
  }

  let eps1_kk = @fft.kramers_kronig(xs, eps2, offset=eps_inf)
  let eps1_zero_offset = @fft.kramers_kronig(xs, eps2)
  assert_eq(eps1_kk.length(), n)

  // Verify accuracy across the resonance interior [0.5, 8.0] and at DC (x = 0)
  let mut max_interior_err = 0.0
  for i = 0; i < n; i = i + 1 {
    // Check default offset = 0.0 linearity everywhere
    assert_true((eps1_kk[i] - (eps1_zero_offset[i] + eps_inf)).abs() < 1.0e-12)
    if xs[i] <= 8.0 {
      let err = (eps1_kk[i] - eps1_exact[i]).abs()
      if err > max_interior_err {
        max_interior_err = err
      }
    }
  }
  assert_true(max_interior_err < 1.0e-3)
}

///|
test "kramers_kronig exact FFT vs direct equivalence across sizes and x0" {
  let sizes = [64, 128, 512, 513]
  let starts = [0.0, 0.75]
  for n in sizes {
    for x0_start in starts {
      let span = 12.0
      let h = span / (n - 1).to_double()
      let xs = Array::makei(n, fn(i) { x0_start + i.to_double() * h })
      // Smooth multi-peak spectrum with non-zero endpoint values when x0_start > 0
      let gs = Array::makei(n, fn(i) {
        let x = xs[i]
        let (_, l1) = lorentz_eps(x, 0.0, 8.0, 3.2, 0.5)
        let (_, l2) = lorentz_eps(x, 0.0, 5.0, 7.4, 0.9)
        l1 + l2 + 0.15 * @math.exp(-0.2 * x)
      })
      let offset = 1.75
      let kk_fft = @fft.kramers_kronig(xs, gs, offset~)
      let kk_dir = direct_kk_reference(xs, gs, offset)
      assert_eq(kk_fft.length(), n)
      let mut max_diff = 0.0
      for i = 0; i < n; i = i + 1 {
        let diff = (kk_fft[i] - kk_dir[i]).abs()
        if diff > max_diff {
          max_diff = diff
        }
      }
      assert_true(max_diff < 1.0e-11)
    }
  }

  // Also verify small-grid (n < 64) direct path matches reference identically
  for n in [3, 15, 63] {
    let h = 10.0 / (n - 1).to_double()
    let xs = Array::makei(n, fn(i) { 0.25 + i.to_double() * h })
    let gs = Array::makei(n, fn(i) {
      let (_, e2) = lorentz_eps(xs[i], 0.0, 6.0, 4.0, 0.8)
      e2
    })
    let kk = @fft.kramers_kronig(xs, gs, offset=1.0)
    let ref_kk = direct_kk_reference(xs, gs, 1.0)
    for i = 0; i < n; i = i + 1 {
      assert_true((kk[i] - ref_kk[i]).abs() < 1.0e-13)
    }
  }
}

///|
test "kramers_kronig non-uniform grid accuracy and descending-order invariance" {
  // 1. Non-uniform grid with n = 160 and n = 320 (>= 64, must dispatch to direct path)
  // Dense around the resonance x0 = 3.0 and stretched toward x_max = 35.0
  let eps_inf = 1.5
  let amp = 10.0
  let x0 = 3.0
  let gamma = 0.7
  let n_coarse = 160
  let xs_coarse = Array::makei(n_coarse, fn(i) {
    let t = i.to_double() / (n_coarse - 1).to_double()
    35.0 * (0.25 * t + 0.75 * t * t)
  })
  let eps2_coarse = Array::makei(n_coarse, fn(i) {
    let (_, e2) = lorentz_eps(xs_coarse[i], eps_inf, amp, x0, gamma)
    e2
  })
  let kk_coarse = @fft.kramers_kronig(xs_coarse, eps2_coarse, offset=eps_inf)
  let mut err_coarse = 0.0
  for i = 0; i < n_coarse; i = i + 1 {
    if xs_coarse[i] >= 0.5 && xs_coarse[i] <= 8.0 {
      let (e1, _) = lorentz_eps(xs_coarse[i], eps_inf, amp, x0, gamma)
      let err = (kk_coarse[i] - e1).abs()
      if err > err_coarse {
        err_coarse = err
      }
    }
  }

  let n_nu = 320
  let xs_nu = Array::makei(n_nu, fn(i) {
    let t = i.to_double() / (n_nu - 1).to_double()
    35.0 * (0.25 * t + 0.75 * t * t)
  })
  let eps1_exact = Array::make(n_nu, 0.0)
  let eps2_nu = Array::make(n_nu, 0.0)
  for i = 0; i < n_nu; i = i + 1 {
    let (e1, e2) = lorentz_eps(xs_nu[i], eps_inf, amp, x0, gamma)
    eps1_exact[i] = e1
    eps2_nu[i] = e2
  }
  let kk_nu = @fft.kramers_kronig(xs_nu, eps2_nu, offset=eps_inf)
  let ref_nu = direct_kk_reference(xs_nu, eps2_nu, eps_inf)
  let mut max_interior_err = 0.0
  for i = 0; i < n_nu; i = i + 1 {
    assert_true((kk_nu[i] - ref_nu[i]).abs() < 1.0e-12)
    if xs_nu[i] >= 0.5 && xs_nu[i] <= 8.0 {
      let err = (kk_nu[i] - eps1_exact[i]).abs()
      if err > max_interior_err {
        max_interior_err = err
      }
    }
  }
  // Peak-to-peak resonance swing is ~4.76; error < 1e-2 (< 0.2%) with O(h^2) convergence
  assert_true(max_interior_err < 1.0e-2)
  assert_true(max_interior_err < 0.3 * err_coarse)

  // 2. Descending-order invariance on non-uniform grid (direct path)
  let xs_nu_desc = Array::makei(n_nu, fn(i) { xs_nu[n_nu - 1 - i] })
  let eps2_nu_desc = Array::makei(n_nu, fn(i) { eps2_nu[n_nu - 1 - i] })
  let kk_nu_desc = @fft.kramers_kronig(xs_nu_desc, eps2_nu_desc, offset=eps_inf)
  for i = 0; i < n_nu; i = i + 1 {
    assert_true((kk_nu_desc[i] - kk_nu[n_nu - 1 - i]).abs() < 1.0e-13)
  }

  // 3. Descending-order invariance on uniform grid with n = 128 (FFT path)
  let n_u = 128
  let xs_u = Array::makei(n_u, fn(i) { 0.5 + 0.1 * i.to_double() })
  let ys_u = Array::makei(n_u, fn(i) {
    let (_, e2) = lorentz_eps(xs_u[i], 0.0, 9.0, 4.5, 0.6)
    e2
  })
  let kk_u_asc = @fft.kramers_kronig(xs_u, ys_u, offset=2.0)
  let xs_u_desc = Array::makei(n_u, fn(i) { xs_u[n_u - 1 - i] })
  let ys_u_desc = Array::makei(n_u, fn(i) { ys_u[n_u - 1 - i] })
  let kk_u_desc = @fft.kramers_kronig(xs_u_desc, ys_u_desc, offset=2.0)
  for i = 0; i < n_u; i = i + 1 {
    assert_true((kk_u_desc[i] - kk_u_asc[n_u - 1 - i]).abs() < 1.0e-13)
  }
}

///|
test "kramers_kronig input validation errors" {
  // n < 3
  assert_invalid_input([], [])
  assert_invalid_input([1.0], [0.5])
  assert_invalid_input([0.0, 1.0], [0.0, 0.5])

  // Mismatched lengths
  assert_invalid_input([0.0, 1.0, 2.0, 3.0], [0.1, 0.2, 0.3])
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, 0.2, 0.3, 0.4])

  // Negative x (ascending and descending)
  assert_invalid_input([-0.1, 0.5, 1.0, 2.0], [0.0, 0.1, 0.2, 0.1])
  assert_invalid_input([2.0, 1.0, 0.5, -0.1], [0.1, 0.2, 0.1, 0.0])

  // Non-monotonic x (duplicates, unsorted, constant)
  assert_invalid_input([0.0, 1.0, 1.0, 2.0], [0.0, 0.1, 0.2, 0.1])
  assert_invalid_input([2.0, 1.0, 1.0, 0.0], [0.1, 0.2, 0.1, 0.0])
  assert_invalid_input([0.0, 2.0, 1.0, 3.0], [0.0, 0.1, 0.2, 0.1])
  assert_invalid_input([3.0, 1.0, 2.0, 0.0], [0.1, 0.2, 0.1, 0.0])
  assert_invalid_input([1.0, 1.0, 1.0], [0.1, 0.2, 0.1])

  // NaN and +/-Infinity in x, imag_y, and offset
  let nan = 0.0 / 0.0
  let pos_inf = 1.0 / 0.0
  let neg_inf = -1.0 / 0.0
  assert_invalid_input([nan, 1.0, 2.0], [0.1, 0.2, 0.1])
  assert_invalid_input([0.0, nan, 2.0], [0.1, 0.2, 0.1])
  assert_invalid_input([0.0, 1.0, pos_inf], [0.1, 0.2, 0.1])
  assert_invalid_input([neg_inf, 1.0, 2.0], [0.1, 0.2, 0.1])
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, nan, 0.1])
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, pos_inf, 0.1])
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, neg_inf, 0.1])
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, 0.2, 0.1], offset=nan)
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, 0.2, 0.1], offset=pos_inf)
  assert_invalid_input([0.0, 1.0, 2.0], [0.1, 0.2, 0.1], offset=neg_inf)
}
