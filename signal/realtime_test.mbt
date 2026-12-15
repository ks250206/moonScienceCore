///|
/// Helper: evaluate cascaded SOS frequency response magnitude |H(e^{j*2*pi*f/fs})|.
fn sos_mag_at(
  sections : Array[@signal.SosSection],
  freq : Double,
  fs : Double,
) -> Double {
  let w = @numeric.TAU * freq / fs
  let z1 = @complex.Complex::new(@math.cos(w), -@math.sin(w))
  let z2 = z1 * z1
  let mut h = @complex.Complex::one()
  for sec in sections {
    let num = @complex.Complex::from_real(sec.b0) +
      z1.scale(sec.b1) +
      z2.scale(sec.b2)
    let den = @complex.Complex::one() + z1.scale(sec.a1) + z2.scale(sec.a2)
    h = h * (num / den)
  }
  h.norm()
}

///|
test "Butterworth SOS high-order stability (orders 5, 8, 10, 12) and all 4 filter kinds" {
  let fs = 1000.0
  let inv_sqrt2 = 1.0 / @numeric.SQRT_2

  // High-order LowPass: order 8, 10, 12, and odd order 5
  for order in [5, 8, 10, 12] {
    let sos = @signal.butterworth_sos(order, 100.0, fs, kind=@signal.LowPass)
    assert_eq(sos.length(), (order + 1) / 2)
    // Unity gain at DC
    assert_true(@numeric.approx_eq(sos_mag_at(sos, 0.0, fs), 1.0, atol=1.0e-12))
    // Exact -3.01 dB (1/sqrt(2)) at cutoff frequency
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos, 100.0, fs), inv_sqrt2, atol=1.0e-10),
    )
    // Strong stopband attenuation at 350 Hz
    assert_true(sos_mag_at(sos, 350.0, fs) < 1.0e-3)
  }
  // Order 12 stopband attenuation is extreme and finite (no polynomial blowup)
  let sos12 = @signal.butterworth_sos(12, 100.0, fs, kind=@signal.LowPass)
  let atten12 = sos_mag_at(sos12, 350.0, fs)
  assert_true(@numeric.is_finite(atten12) && atten12 < 1.0e-7)

  // HighPass order 8 & 5
  for order in [5, 8] {
    let sos_hp = @signal.butterworth_sos(order, 150.0, fs, kind=@signal.HighPass)
    assert_true(sos_mag_at(sos_hp, 0.0, fs) < 1.0e-12)
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_hp, 150.0, fs), inv_sqrt2, atol=1.0e-10),
    )
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_hp, 499.0, fs), 1.0, atol=1.0e-4),
    )
  }

  // BandPass order 4 (4 sections) & odd order 5 (5 sections)
  for order in [4, 5] {
    let sos_bp = @signal.butterworth_sos(
      order,
      80.0,
      fs,
      kind=@signal.BandPass,
      high_cutoff=220.0,
    )
    assert_eq(sos_bp.length(), order)
    assert_true(sos_mag_at(sos_bp, 0.0, fs) < 1.0e-12)
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_bp, 80.0, fs), inv_sqrt2, atol=1.0e-10),
    )
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_bp, 220.0, fs), inv_sqrt2, atol=1.0e-10),
    )
    // Passband center near geometric mean ~ 140 Hz
    assert_true(sos_mag_at(sos_bp, 140.0, fs) > 0.99)
    // Reject low and high out-of-band frequencies
    assert_true(sos_mag_at(sos_bp, 15.0, fs) < 1.0e-3)
    assert_true(sos_mag_at(sos_bp, 420.0, fs) < 1.0e-3)
  }

  // BandStop (Notch) order 4 & 5
  for order in [4, 5] {
    let sos_bs = @signal.butterworth_sos(
      order,
      100.0,
      fs,
      kind=@signal.BandStop,
      high_cutoff=200.0,
    )
    assert_eq(sos_bs.length(), order)
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_bs, 0.0, fs), 1.0, atol=1.0e-12),
    )
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_bs, 100.0, fs), inv_sqrt2, atol=1.0e-10),
    )
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_bs, 200.0, fs), inv_sqrt2, atol=1.0e-10),
    )
    assert_true(
      @numeric.approx_eq(sos_mag_at(sos_bs, 450.0, fs), 1.0, atol=1.0e-3),
    )
    // Exact center notch frequency from bilinear geometric mean
    let w1 = 2.0 * @math.tan(@numeric.PI * 100.0 / fs)
    let w2 = 2.0 * @math.tan(@numeric.PI * 200.0 / fs)
    let f_notch = fs * @math.atan(0.5 * (w1 * w2).sqrt()) / @numeric.PI
    assert_true(sos_mag_at(sos_bs, f_notch, fs) < 1.0e-12)
  }
}

///|
test "Streaming SosFilter::step equals batch sosfilt, reset, and zero-phase sosfiltfilt" {
  let fs = 500.0
  let sos = @signal.butterworth_sos(8, 40.0, fs, kind=@signal.LowPass)
  let n = 400
  let x = Array::makei(n, fn(i) {
    let t = i.to_double() / fs
    @math.sin(@numeric.TAU * 10.0 * t) + 0.7 * @math.sin(@numeric.TAU * 140.0 * t)
  })
  // Streaming step-by-step == batch sosfilt
  let batch = @signal.sosfilt(sos, x)
  let flt = @signal.SosFilter::new(sos)
  let streamed = Array::makei(n, fn(i) { flt.step(x[i]) })
  assert_true(@numeric.all_close(batch, streamed, rtol=1.0e-14, atol=1.0e-14))

  // Reset reproduces identical output and chunked filter_array continues seamlessly
  flt.reset()
  let part1 = flt.filter_array(Array::makei(150, fn(i) { x[i] }))
  let part2 = flt.filter_array(Array::makei(n - 150, fn(i) { x[150 + i] }))
  for i = 0; i < 150; i = i + 1 {
    assert_true(@numeric.approx_eq(part1[i], batch[i], atol=1.0e-14))
  }
  for i = 0; i < n - 150; i = i + 1 {
    assert_true(@numeric.approx_eq(part2[i], batch[150 + i], atol=1.0e-14))
  }

  // Zero-phase sosfiltfilt recovers 10 Hz sine with zero phase lag and suppresses 140 Hz
  let zp = @signal.sosfiltfilt(sos, x)
  for i = 60; i < n - 60; i = i + 1 {
    let t = i.to_double() / fs
    let clean = @math.sin(@numeric.TAU * 10.0 * t)
    assert_true((zp[i] - clean).abs() < 1.0e-3)
  }

  // Constant signal preserved to machine precision by steady-state zi initialization
  let dc = Array::make(120, 7.25)
  let dc_out = @signal.sosfiltfilt(sos, dc)
  for v in dc_out {
    assert_true(@numeric.approx_eq(v, 7.25, atol=1.0e-11))
  }
}

///|
test "Digital Lock-In Amplifier recovers amplitude and phase buried in noise" {
  let fs = 2000.0
  let f_ref = 100.0
  let true_amp = 2.5
  let true_phase = 0.72
  let n = 4000
  // Signal = A*cos(2*pi*f_ref*t + phi) + strong out-of-band tones + deterministic broadband noise
  let mut state : UInt64 = 123456789UL
  let sig = Array::makei(n, fn(i) {
    let t = i.to_double() / fs
    state = state * 6364136223846793005UL + 1442695040888963407UL
    let u = ((state >> 33).to_double() / 2147483648.0) - 1.0 // in [-1, 1]
    true_amp * @math.cos(@numeric.TAU * f_ref * t + true_phase) +
    4.0 * @math.sin(@numeric.TAU * 23.0 * t) +
    3.5 * @math.cos(@numeric.TAU * 317.0 * t) +
    1.5 * u
  })

  // Batch lock-in demodulation
  let res = @signal.lock_in_demodulate(sig, f_ref, fs, 5.0, lpf_order=4)
  assert_eq(res.amplitude.length(), n)
  let mid = n / 2
  assert_true((res.amplitude[mid] - true_amp).abs() < 0.08)
  assert_true((res.phase[mid] - true_phase).abs() < 0.04)

  // Streaming LockInAmplifier recovers the same steady-state amplitude and phase
  let lia = @signal.LockInAmplifier::new(f_ref, fs, 5.0, lpf_order=4)
  let mut last : @signal.LockInSample = {
    i_ch: 0.0,
    q_ch: 0.0,
    amplitude: 0.0,
    phase: 0.0,
  }
  for i = 0; i < n; i = i + 1 {
    last = lia.step(sig[i])
  }
  assert_true((last.amplitude - true_amp).abs() < 0.08)
  assert_true((last.phase - true_phase).abs() < 0.04)

  // Reset produces identical output on replay
  lia.reset()
  let mut last2 : @signal.LockInSample = {
    i_ch: 0.0,
    q_ch: 0.0,
    amplitude: 0.0,
    phase: 0.0,
  }
  for i = 0; i < n; i = i + 1 {
    last2 = lia.step(sig[i])
  }
  assert_true(@numeric.approx_eq(last.amplitude, last2.amplitude, atol=1.0e-14))
  assert_true(@numeric.approx_eq(last.phase, last2.phase, atol=1.0e-14))
}

///|
test "Hampel filter batch and streaming outlier rejection" {
  let n = 60
  let clean = Array::makei(n, fn(i) { @math.sin(0.15 * i.to_double()) })
  let noisy = clean.copy()
  noisy[12] = 15.0
  noisy[30] = -20.0
  noisy[47] = 12.5

  let (filtered, spikes) = @signal.hampel_filter(noisy, half_window=3, n_sigma=3.0)
  assert_eq(spikes.length(), 3)
  assert_eq(spikes[0], 12)
  assert_eq(spikes[1], 30)
  assert_eq(spikes[2], 47)
  // Spikes replaced close to clean signal; non-spikes untouched
  assert_true((filtered[12] - clean[12]).abs() < 0.2)
  assert_true((filtered[30] - clean[30]).abs() < 0.2)
  assert_true((filtered[47] - clean[47]).abs() < 0.2)
  assert_true(@numeric.approx_eq(filtered[20], noisy[20], atol=1.0e-15))

  // Constant signal with single spike (MAD == 0 edge case)
  let flat = Array::make(15, 5.0)
  flat[7] = 99.0
  let (flat_clean, flat_spikes) = @signal.hampel_filter(flat, half_window=2)
  assert_eq(flat_spikes, [7])
  assert_true(@numeric.approx_eq(flat_clean[7], 5.0, atol=1.0e-15))

  // Streaming HampelFilter
  let hf = @signal.HampelFilter::new(5, n_sigma=3.0)
  let detected : Array[Int] = []
  for i = 0; i < n; i = i + 1 {
    let (v, is_sp) = hf.step(noisy[i])
    if is_sp {
      detected.push(i)
      assert_true((v - clean[i]).abs() < 0.5)
    }
  }
  assert_eq(detected, [12, 30, 47])
  hf.reset()
  let (v0, sp0) = hf.step(42.0)
  assert_true(!sp0 && @numeric.approx_eq(v0, 42.0))
}

///|
test "2D DCT-II Poisson phase unwrapping recovers ramps and Gaussian domes to < 1e-10" {
  let rows = 32
  let cols = 40
  let wrap = fn(a : Double) -> Double {
    let mut w = a - @numeric.TAU * ((a + @numeric.PI) / @numeric.TAU).floor()
    if w > @numeric.PI {
      w -= @numeric.TAU
    } else if w < -@numeric.PI {
      w += @numeric.TAU
    }
    w
  }

  // Case 1: 2D linear ramp spanning multiple 2*pi wraps
  let true_ramp = @matrix.Matrix::from_fn(rows, cols, fn(i, j) {
    0.45 * i.to_double() + 0.35 * j.to_double() - 0.5
  })
  let wrapped_ramp = @matrix.Matrix::from_fn(rows, cols, fn(i, j) {
    wrap(true_ramp.unsafe_get(i, j))
  })
  let unwrapped_ramp = @signal.unwrap_phase_2d(wrapped_ramp)
  let offset_r = true_ramp.unsafe_get(0, 0) - unwrapped_ramp.unsafe_get(0, 0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let err = (
        unwrapped_ramp.unsafe_get(i, j) +
        offset_r -
        true_ramp.unsafe_get(i, j)
      ).abs()
      assert_true(err < 1.0e-10)
    }
  }

  // Case 2: Smooth 2D Gaussian dome + gentle ramp spanning > 4*pi
  let true_gauss = @matrix.Matrix::from_fn(rows, cols, fn(i, j) {
    let di = i.to_double() - 15.5
    let dj = j.to_double() - 19.5
    12.0 * @math.exp(-(di * di + dj * dj) / 55.0) +
    0.18 * i.to_double() -
    0.12 * j.to_double()
  })
  let wrapped_gauss = @matrix.Matrix::from_fn(rows, cols, fn(i, j) {
    wrap(true_gauss.unsafe_get(i, j))
  })
  let unwrapped_gauss = @signal.unwrap_phase_2d(wrapped_gauss)
  let offset_g = true_gauss.unsafe_get(0, 0) - unwrapped_gauss.unsafe_get(0, 0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let err = (
        unwrapped_gauss.unsafe_get(i, j) +
        offset_g -
        true_gauss.unsafe_get(i, j)
      ).abs()
      assert_true(err < 1.0e-10)
    }
  }
}

///|
test "sosfiltfilt raises on input shorter than or equal to padlen" {
  let sos3 = @signal.butterworth_sos(3, 50.0, 200.0, kind=@signal.FilterKind::LowPass)
  // Order 3: 2 sections, 1 trailing zero -> ntaps = 4, padlen = 12 -> len <= 12 must raise
  let short_err = try {
    ignore(@signal.sosfiltfilt(sos3, [1.0, 2.0]))
    false
  } catch {
    _ => true
  }
  assert_true(short_err)
  let ok = @signal.sosfiltfilt(sos3, Array::make(16, 1.0))
  assert_eq(ok.length(), 16)
  assert_true(@numeric.approx_eq(ok[8], 1.0, atol=1.0e-12))
}

///|
test "unwrap_phase_2d non-power-of-2 odd/even dims and HampelFilter edge cases" {
  // Odd x even non-power-of-2 phase unwrapping (15 x 18) exercises Bluestein DctPlan1D
  let rows = 15
  let cols = 18
  let true_phi = @matrix.Matrix::from_fn(rows, cols, fn(i, j) {
    0.7 * i.to_double() - 0.55 * j.to_double() +
    2.5 * @math.exp(-0.04 * ((i - 7).to_double() * (i - 7).to_double() +
      (j - 9).to_double() * (j - 9).to_double()))
  })
  let wrapped = @matrix.Matrix::from_fn(rows, cols, fn(i, j) {
    let a = true_phi.unsafe_get(i, j)
    let tau = @numeric.TAU
    let pi = @numeric.PI
    a - tau * ((a + pi) / tau).floor()
  })
  let unwrapped = @signal.unwrap_phase_2d(wrapped)
  let off = true_phi.unsafe_get(0, 0) - unwrapped.unsafe_get(0, 0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      assert_true((unwrapped.unsafe_get(i, j) + off - true_phi.unsafe_get(i, j)).abs() < 1.0e-10)
    }
  }
  // HampelFilter even window (6), MAD == 0 (constant + single spike), and reset()
  let hf = @signal.HampelFilter::new(6, n_sigma=3.0)
  for _i = 0; _i < 6; _i = _i + 1 {
    let (_, sp) = hf.step(5.0)
    assert_true(!sp)
  }
  let (v_sp, is_sp) = hf.step(12.0)
  assert_true(is_sp)
  assert_true(@numeric.approx_eq(v_sp, 5.0, atol=1.0e-12))
  hf.reset()
  let (v0, sp0) = hf.step(100.0)
  assert_true(!sp0)
  assert_true(@numeric.approx_eq(v0, 100.0, atol=1.0e-12))
}

///|
test "HampelFilter recovers cleanly after transient NaN" {
  let hf = @signal.HampelFilter::new(3, n_sigma=3.0)
  let seq = [1.0, 0.0 / 0.0, 4.0, 6.0, 6.0]
  let mut last = hf.step(seq[0])
  for i = 1; i < seq.length(); i = i + 1 {
    last = hf.step(seq[i])
  }
  // Window is now [4.0, 6.0, 6.0] -> exact median is 6.0, MAD is 0.0 (not a spike)
  let (val5, spike5) = last
  assert_true(!spike5)
  assert_true((val5 - 6.0).abs() < 1.0e-12)
  // Next spike 100.0 against [6.0, 6.0, 100.0] must be replaced by median 6.0
  let (val6, spike6) = hf.step(100.0)
  assert_true(spike6)
  assert_true((val6 - 6.0).abs() < 1.0e-12)
}
