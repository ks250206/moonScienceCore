///|
fn assert_mix_close(actual : Double, expected : Double, tol : Double) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort(
      "expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})",
    )
  }
}

///|
test "anderson_mixing and AndersonMixer converge on coupled nonlinear SCF-like map" {
  // Coupled nonlinear fixed-point problem x = g(x) where direct Picard iteration oscillates/diverges:
  // g_i(x) = b_i - sum_j A_{ij} * x_j + 0.1 * sin(x_i)
  let g = fn(x : Array[Double]) -> Array[Double] {
    [
      1.0 - 0.8 * x[0] - 0.35 * x[1] + 0.1 * @math.sin(x[2]),
      0.5 - 0.25 * x[0] - 0.7 * x[1] + 0.15 * @math.cos(x[3]),
      -0.3 + 0.2 * x[1] - 0.6 * x[2] - 0.2 * x[3] + 0.05 * x[0] * x[0],
      0.8 - 0.15 * x[0] + 0.1 * x[2] - 0.9 * x[3],
    ]
  }
  let res = @roots.anderson_mixing(
    g,
    [0.0, 0.0, 0.0, 0.0],
    m=6,
    beta=0.4,
    tol=1.0e-12,
    max_iter=100,
  )
  if !res.converged {
    abort(
      "anderson_mixing did not converge: residual=\{res.residual_norm}, iters=\{res.iterations}",
    )
  }
  if res.iterations > 30 {
    abort("anderson_mixing took too many iterations: \{res.iterations}")
  }
  let gx = g(res.x)
  for i = 0; i < 4; i = i + 1 {
    assert_mix_close(gx[i], res.x[i], 1.0e-11)
  }
  // Test stateful AndersonMixer + reset
  let mixer = @roots.AndersonMixer::new(m=5, beta=0.4, reg=1.0e-12)
  let x1 = mixer.step([0.0, 0.0, 0.0, 0.0], g([0.0, 0.0, 0.0, 0.0]))
  mixer.reset()
  let x1_after_reset = mixer.step([0.0, 0.0, 0.0, 0.0], g([0.0, 0.0, 0.0, 0.0]))
  for i = 0; i < 4; i = i + 1 {
    assert_mix_close(x1[i], x1_after_reset[i], 1.0e-15)
  }
}

///|
test "broyden_mixing and BroydenMixer converge rapidly on nonlinear system" {
  let g = fn(x : Array[Double]) -> Array[Double] {
    [
      1.0 - 0.8 * x[0] - 0.35 * x[1] + 0.1 * @math.sin(x[2]),
      0.5 - 0.25 * x[0] - 0.7 * x[1] + 0.15 * @math.cos(x[3]),
      -0.3 + 0.2 * x[1] - 0.6 * x[2] - 0.2 * x[3] + 0.05 * x[0] * x[0],
      0.8 - 0.15 * x[0] + 0.1 * x[2] - 0.9 * x[3],
    ]
  }
  let res_a = @roots.anderson_mixing(g, [0.0, 0.0, 0.0, 0.0], tol=1.0e-12)
  let res_b = @roots.broyden_mixing(
    g,
    [0.0, 0.0, 0.0, 0.0],
    beta=0.4,
    w0=0.01,
    max_history=8,
    tol=1.0e-12,
    max_iter=100,
  )
  if !res_b.converged {
    abort(
      "broyden_mixing did not converge: residual=\{res_b.residual_norm}, iters=\{res_b.iterations}",
    )
  }
  if res_b.iterations > 40 {
    abort("broyden_mixing took too many iterations: \{res_b.iterations}")
  }
  let gx = g(res_b.x)
  for i = 0; i < 4; i = i + 1 {
    assert_mix_close(gx[i], res_b.x[i], 1.0e-11)
    assert_mix_close(res_b.x[i], res_a.x[i], 1.0e-10)
  }
  // Test stateful BroydenMixer + reset
  let bmix = @roots.BroydenMixer::new(beta=0.3, w0=0.01, max_history=6)
  let y1 = bmix.step([0.1, -0.2, 0.3, 0.4], g([0.1, -0.2, 0.3, 0.4]))
  bmix.reset()
  let y1_reset = bmix.step([0.1, -0.2, 0.3, 0.4], g([0.1, -0.2, 0.3, 0.4]))
  for i = 0; i < 4; i = i + 1 {
    assert_mix_close(y1[i], y1_reset[i], 1.0e-15)
  }
}

///|
test "kerker_precondition suppresses G=0 and small-G charge sloshing" {
  let res_g : Array[@complex.Complex] = [
    @complex.Complex::new(2.0, -1.0),
    @complex.Complex::new(1.0, 0.5),
    @complex.Complex::new(-0.5, 1.5),
    @complex.Complex::new(3.0, -2.0),
  ]
  let g2 : Array[Double] = [0.0, 0.1, 2.25, 1000.0]
  let out = @roots.kerker_precondition(res_g, g2, q0=1.5, alpha=0.8)
  // G = 0 strictly zeroed (charge conservation)
  assert_mix_close(out[0].re, 0.0, 1.0e-15)
  assert_mix_close(out[0].im, 0.0, 1.0e-15)
  // Small G: 0.8 * 0.1 / (0.1 + 2.25) = 0.08 / 2.35
  let w1 = 0.8 * 0.1 / 2.35
  assert_mix_close(out[1].re, 1.0 * w1, 1.0e-14)
  assert_mix_close(out[1].im, 0.5 * w1, 1.0e-14)
  // G^2 = q0^2: factor = 0.5 * alpha = 0.4
  assert_mix_close(out[2].re, -0.5 * 0.4, 1.0e-14)
  assert_mix_close(out[2].im, 1.5 * 0.4, 1.0e-14)
  // Large G: factor approaches alpha = 0.8
  let w3 = 0.8 * 1000.0 / 1002.25
  assert_mix_close(out[3].re, 3.0 * w3, 1.0e-14)
  assert_mix_close(out[3].im, -2.0 * w3, 1.0e-14)
}

///|
test "AndersonMixer and BroydenMixer validate lengths and parameters" {
  // Invalid beta rejected
  let bad_a = try {
    ignore(@roots.AndersonMixer::new(beta=0.0))
    false
  } catch {
    _ => true
  }
  assert_true(bad_a)
  let bad_b = try {
    ignore(@roots.BroydenMixer::new(beta=-0.5))
    false
  } catch {
    _ => true
  }
  assert_true(bad_b)

  // Length mismatch in step raises InvalidDimension instead of OOB read
  let am = @roots.AndersonMixer::new(m=4, beta=0.5)
  ignore(am.step([1.0, 2.0], [1.1, 1.9]))
  let mismatch_f = try {
    ignore(am.step([1.0, 2.0], [1.0]))
    false
  } catch {
    _ => true
  }
  assert_true(mismatch_f)
  let mismatch_hist = try {
    ignore(am.step([1.0, 2.0, 3.0], [1.1, 2.1, 3.1]))
    false
  } catch {
    _ => true
  }
  assert_true(mismatch_hist)

  let bm = @roots.BroydenMixer::new(beta=0.5)
  ignore(bm.step([1.0, 2.0], [1.1, 1.9]))
  let bm_mismatch = try {
    ignore(bm.step([1.0, 2.0, 3.0], [1.1, 2.1, 3.1]))
    false
  } catch {
    _ => true
  }
  assert_true(bm_mismatch)
}

///|
test "AndersonMixer and BroydenMixer handle empty vectors safely" {
  let am = @roots.AndersonMixer::new(m=4, beta=0.5)
  let a1 = am.step([], [])
  let a2 = am.step([], [])
  assert_eq(a1.length(), 0)
  assert_eq(a2.length(), 0)
  let bm = @roots.BroydenMixer::new(beta=0.5, max_history=4)
  let b1 = bm.step([], [])
  let b2 = bm.step([], [])
  assert_eq(b1.length(), 0)
  assert_eq(b2.length(), 0)
}
