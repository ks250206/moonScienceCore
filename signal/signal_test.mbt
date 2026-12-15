///|
test "Savitzky-Golay smoothing and derivative + Gaussian/Median filters" {
  let x = @numeric.linspace(0.0, 10.0, 101)
  let dx = x[1] - x[0]
  // Quadratic y = 2*x^2 - 3*x + 1 is preserved EXACTLY by polyorder >= 2
  let y = x.map(fn(t) { 2.0 * t * t - 3.0 * t + 1.0 })
  let ys = @signal.savgol_filter(y, 11, 2)
  for i = 5; i < 95; i = i + 1 {
    assert_true(@numeric.approx_eq(ys[i], y[i], atol=1.0e-10))
  }
  // First derivative dy/dx = 4*x - 3
  let dy = @signal.savgol_filter(y, 11, 2, deriv=1, delta=dx)
  for i = 5; i < 95; i = i + 1 {
    assert_true(@numeric.approx_eq(dy[i], 4.0 * x[i] - 3.0, atol=1.0e-9))
  }
  // Median filter removes a single impulse spike
  let spiky = Array::make(21, 5.0)
  spiky[10] = 100.0
  let med = @signal.median_filter1d(spiky, 5)
  assert_true(@numeric.approx_eq(med[10], 5.0))
}

///|
test "Baseline correction: ALS, arPLS, airPLS, SNIP, Shirley, Tougaard" {
  let x = @numeric.linspace(0.0, 100.0, 201)
  // Smooth baseline + two Gaussian peaks
  let true_bg = x.map(fn(t) { 10.0 + 0.15 * t + 0.0005 * t * t })
  let sig = Array::makei(x.length(), fn(i) {
    true_bg[i] +
    @signal.gaussian(x[i], 80.0, 35.0, 3.0) +
    @signal.gaussian(x[i], 50.0, 70.0, 4.0)
  })
  let als = @signal.baseline_als(sig, lam=1.0e5, p=0.005)
  assert_true(als.converged)
  assert_true((als.baseline[10] - true_bg[10]).abs() < 1.0)
  assert_true((als.baseline[100] - true_bg[100]).abs() < 1.5)

  let arpls = @signal.baseline_arpls(sig, lam=1.0e5)
  assert_true((arpls.baseline[100] - true_bg[100]).abs() < 2.0)

  let airpls = @signal.baseline_airpls(sig, lam=1.0e5)
  assert_true((airpls.baseline[100] - true_bg[100]).abs() < 2.0)

  let snip = @signal.baseline_snip(sig, max_half_window=25)
  assert_true((snip.baseline[100] - true_bg[100]).abs() < 2.5)

  // XPS-like Shirley step + peak
  let xps_x = @numeric.linspace(280.0, 292.0, 121)
  let xps_y = xps_x.map(fn(e) {
    let step = 5.0 + 15.0 / (1.0 + @math.exp(-(e - 285.0) * 2.0))
    step + @signal.gaussian(e, 100.0, 285.0, 0.7)
  })
  let sh = @signal.baseline_shirley(xps_x, xps_y)
  assert_true(sh.converged)
  assert_true(@numeric.approx_eq(sh.baseline[0], xps_y[0], atol=1.0e-6))
  assert_true(@numeric.approx_eq(sh.baseline[120], xps_y[120], atol=1.0e-6))
  // Shirley background should be monotonically increasing across peak
  assert_true(sh.baseline[60] > sh.baseline[10] && sh.baseline[110] > sh.baseline[60])

  let tg = @signal.baseline_tougaard(xps_x, xps_y)
  assert_true(@numeric.approx_eq(tg.baseline[0], xps_y[0], atol=1.0e-6))
  assert_true(@numeric.approx_eq(tg.baseline[120], xps_y[120], atol=1.0e-4))
}

///|
test "Peak detection with prominence and FWHM" {
  let x = @numeric.linspace(0.0, 100.0, 1001)
  let dx = x[1] - x[0]
  // Two Gaussians with sigma = 2.0 (FWHM = 2*sqrt(2*ln2)*2.0 ~= 4.7096 -> 47.1 samples)
  let y = x.map(fn(t) {
    @signal.gaussian(t, 20.0, 30.0, 2.0) + @signal.gaussian(t, 12.0, 70.0, 3.0)
  })
  let peaks = @signal.find_peaks(y, prominence=0.5, distance=50)
  assert_eq(peaks.length(), 2)
  assert_eq(peaks[0].index, 300)
  assert_eq(peaks[1].index, 700)
  let fwhm1 = peaks[0].width * dx
  let expected_fwhm1 = 2.0 * (2.0 * @numeric.LN_2).sqrt() * 2.0
  assert_true(@numeric.approx_eq(fwhm1, expected_fwhm1, rtol=1.0e-2))
}

///|
test "Direct vs FFT convolution, Butterworth filtfilt, Welch PSD, and Haar/DB4 wavelets" {
  let a = Array::makei(32, fn(i) { @math.sin(0.3 * i.to_double()) })
  let b = [0.25, 0.5, 0.25, 0.1, -0.1]
  let c_dir = @signal.convolve(a, b, mode=@signal.ConvolveMode::Full)
  let c_fft = @signal.fft_convolve(a, b, mode=@signal.ConvolveMode::Full)
  assert_true(@numeric.all_close(c_dir, c_fft, rtol=1.0e-11, atol=1.0e-11))

  // Butterworth lowpass removes high-frequency component (fs = 100 Hz, f_low = 2 Hz, f_high = 35 Hz)
  let fs = 100.0
  let n = 512
  let low = Array::makei(n, fn(i) {
    @math.sin(@numeric.TAU * 2.0 * i.to_double() / fs)
  })
  let mixed = Array::makei(n, fn(i) {
    low[i] + 0.5 * @math.sin(@numeric.TAU * 35.0 * i.to_double() / fs)
  })
  let (bf, af) = @signal.butter_lowpass(4, 0.2) // cutoff = 10 Hz
  let filtered = @signal.filtfilt(bf, af, mixed)
  // Check interior matches pure 2 Hz sine closely
  let mut max_err = 0.0
  for i = 80; i < n - 80; i = i + 1 {
    let e = (filtered[i] - low[i]).abs()
    if e > max_err {
      max_err = e
    }
  }
  assert_true(max_err < 0.05)

  // Welch PSD peak frequency at 10 Hz
  let sig10 = Array::makei(512, fn(i) {
    @math.sin(@numeric.TAU * 10.0 * i.to_double() / fs)
  })
  let (freqs, psd) = @signal.welch(sig10, fs~, nperseg=128)
  let mut peak_k = 0
  for k = 1; k < psd.length(); k = k + 1 {
    if psd[k] > psd[peak_k] {
      peak_k = k
    }
  }
  assert_true((freqs[peak_k] - 10.0).abs() < 1.5)

  // Exact wavelet roundtrip for Haar and Daubechies-4
  let w_in = Array::makei(16, fn(i) { (i * i % 11).to_double() - 3.5 })
  let (ha, hd) = @signal.dwt_haar(w_in)
  assert_true(@numeric.all_close(@signal.idwt_haar(ha, hd), w_in, atol=1.0e-12))
  let (da, dd) = @signal.dwt_db4(w_in)
  assert_true(@numeric.all_close(@signal.idwt_db4(da, dd), w_in, atol=1.0e-12))

  // Multi-level Haar DWT roundtrip
  let dec = @signal.wavedec_haar(w_in, 3)
  assert_eq(dec.length(), 4)
  assert_true(@numeric.all_close(@signal.waverec_haar(dec), w_in, atol=1.0e-12))

  // Butterworth bandpass keeps 10 Hz and attenuates 1 Hz + 40 Hz
  let (bb, ab) = @signal.butter_bandpass(2, 0.12, 0.30) // 6..15 Hz at fs=100
  let s_bp = Array::makei(512, fn(i) {
    let t = i.to_double() / fs
    @math.sin(@numeric.TAU * 10.0 * t) +
    0.8 * @math.sin(@numeric.TAU * 1.0 * t) +
    0.8 * @math.sin(@numeric.TAU * 40.0 * t)
  })
  let out_bp = @signal.filtfilt(bb, ab, s_bp)
  let mut err_bp = 0.0
  for i = 100; i < 400; i = i + 1 {
    let expected = @math.sin(@numeric.TAU * 10.0 * i.to_double() / fs)
    let e = (out_bp[i] - expected).abs()
    if e > err_bp { err_bp = e }
  }
  assert_true(err_bp < 0.15)

  // Morlet CWT & Periodogram
  let morlet = @signal.cwt_morlet(sig10, [4.0, 8.0])
  assert_eq(morlet.length(), 2)
  assert_eq(morlet[0].length(), 512)
  let (pf, pp) = @signal.periodogram(sig10, fs~)
  assert_eq(pf.length(), pp.length())
}

///|
test "signal: savgol_filter deriv=1 is exact at edges (mode=interp) & 3-param Tougaard" {
  // Quadratic y(x) = 2*x^2 - 3*x + 5 on uniform grid dx = 0.5 -> dy/dx = 4*x - 3
  let n = 21
  let dx = 0.5
  let y = Array::makei(n, fn(i) {
    let x = i.to_double() * dx
    2.0 * x * x - 3.0 * x + 5.0
  })
  let dy = @signal.savgol_filter(y, 7, 2, deriv=1, delta=dx)
  for i = 0; i < n; i = i + 1 {
    let x = i.to_double() * dx
    let expected = 4.0 * x - 3.0
    assert_true(@numeric.approx_eq(dy[i], expected, rtol=1.0e-9, atol=1.0e-9))
  }

  // 3-parameter Tougaard polymer cross-section K(T) = B*T / ((C - T^2)^2 + D*T^2)
  // For C=551, D=436, the kernel peaks sharply around T ~ 21 eV; verify it is much larger
  // than the 2-parameter (C + T^2)^2 form at T = 22 eV.
  let xs = @numeric.linspace(280.0, 320.0, 81)
  let ys = xs.map(fn(e) {
    if e >= 285.0 && e <= 287.0 { 100.0 } else { 0.0 }
  })
  let tg3 = @signal.baseline_tougaard(xs, ys, b=1000.0, c=551.0, d=436.0)
  let tg2 = @signal.baseline_tougaard(xs, ys, b=1000.0, c=551.0, d=0.0)
  // At E = 308 eV (T ~ 22 eV past peak at 286 eV), 3-param (C - T^2)^2 + D*T^2 >> 2-param (C + T^2)^2
  assert_true(tg3.baseline[56] > 3.0 * tg2.baseline[56])
}

///|
test "signal: savgol_filter_xy on non-uniform grid and baseline_shirley endpoint_avg/smart" {
  // Non-uniform x grid: y(x) = 3*x^2 - 2*x + 1 -> dy/dx = 6*x - 2
  let xs = [0.0, 0.15, 0.4, 0.65, 1.0, 1.45, 1.8, 2.3, 2.7, 3.0]
  let ys = xs.map(fn(x) { 3.0 * x * x - 2.0 * x + 1.0 })
  let sm = @signal.savgol_filter_xy(xs, ys, 5, 2, deriv=0)
  let dy = @signal.savgol_filter_xy(xs, ys, 5, 2, deriv=1)
  for i = 0; i < xs.length(); i = i + 1 {
    assert_true(@numeric.approx_eq(sm[i], ys[i], rtol=1.0e-9, atol=1.0e-9))
    assert_true(@numeric.approx_eq(dy[i], 6.0 * xs[i] - 2.0, rtol=1.0e-8, atol=1.0e-8))
  }
  // Smart Shirley clamps background <= y
  let be = @numeric.linspace(280.0, 292.0, 61)
  let iy = be.map(fn(e) {
    10.0 + (if e > 286.0 { 5.0 } else { 0.0 }) + @signal.gaussian(e, 30.0, 285.0, 0.6)
  })
  let sh = @signal.baseline_shirley(be, iy, endpoint_avg=3, smart=true)
  assert_true(sh.converged)
  for i = 0; i < be.length(); i = i + 1 {
    assert_true(sh.baseline[i] <= iy[i] + 1.0e-9)
  }
}

///|
test "signal fast-paths: large convolve/correlate/autocorrelate, FFT CWT, Tougaard, ModPoly, RL, monotonic find_peaks, median1d" {
  // 1. Large convolve/correlate/autocorrelate (N >= 64 triggers FFT path) vs direct sums
  let na = 85
  let nb = 70
  let a = Array::makei(na, fn(i) { @math.sin(0.23 * i.to_double()) + 0.05 * (i % 7).to_double() })
  let b = Array::makei(nb, fn(j) { @math.cos(0.31 * j.to_double()) - 0.1 })
  let conv_got = @signal.convolve(a, b, mode=@signal.ConvolveMode::Full)
  let conv_ref = Array::make(na + nb - 1, 0.0)
  for i = 0; i < na; i = i + 1 {
    for j = 0; j < nb; j = j + 1 {
      conv_ref[i + j] += a[i] * b[j]
    }
  }
  assert_true(@numeric.all_close(conv_got, conv_ref, rtol=1.0e-11, atol=1.0e-11))
  let corr_got = @signal.correlate(a, b, mode=@signal.ConvolveMode::Same)
  let b_rev = Array::makei(nb, fn(j) { b[nb - 1 - j] })
  let corr_ref = @signal.fft_convolve(a, b_rev, mode=@signal.ConvolveMode::Same)
  assert_true(@numeric.all_close(corr_got, corr_ref, rtol=1.0e-11, atol=1.0e-11))
  let ac_got = @signal.autocorrelate(a, normalize=false)
  for lag = 0; lag < na; lag = lag + 1 {
    let mut s = 0.0
    for i = 0; i < na - lag; i = i + 1 {
      s += a[i + lag] * a[i]
    }
    assert_true(@numeric.approx_eq(ac_got[lag], s, rtol=1.0e-11, atol=1.0e-11))
  }

  // 2. CWT Morlet & Ricker on large width (m >= 48 -> FFT path) vs direct convolution
  let sig = Array::makei(128, fn(i) { @math.sin(0.19 * i.to_double()) + 0.5 * @math.cos(0.47 * i.to_double()) })
  let m_cwt = @signal.cwt_morlet(sig, [6.0, 10.0], w0=5.0)
  let r_cwt = @signal.cwt_ricker(sig, [6.0, 10.0])
  let pi_neg025 = @math.pow(@numeric.PI, -0.25)
  let pi_pos025 = @math.pow(@numeric.PI, 0.25)
  for si = 0; si < 2; si = si + 1 {
    let w = if si == 0 { 6.0 } else { 10.0 }
    let m = @cmp.minimum(128, @cmp.maximum(3, (10.0 * w).to_int() | 1))
    let mid = 0.5 * (m - 1).to_double()
    let wr = Array::makei(m, fn(i) {
      let t = (i.to_double() - mid) / w
      (pi_neg025 / w.sqrt()) * @math.exp(-0.5 * t * t) * @math.cos(5.0 * t)
    })
    let wi = Array::makei(m, fn(i) {
      let t = (i.to_double() - mid) / w
      -(pi_neg025 / w.sqrt()) * @math.exp(-0.5 * t * t) * @math.sin(5.0 * t)
    })
    let cr_ref = @signal.fft_convolve(sig, wr, mode=@signal.ConvolveMode::Same)
    let ci_ref = @signal.fft_convolve(sig, wi, mode=@signal.ConvolveMode::Same)
    for i = 0; i < 128; i = i + 1 {
      assert_true((m_cwt[si][i].re - cr_ref[i]).abs() < 1.0e-11)
      assert_true((m_cwt[si][i].im - ci_ref[i]).abs() < 1.0e-11)
    }
    let rk = Array::makei(m, fn(i) {
      let t = (i.to_double() - mid) / w
      (2.0 / ((3.0 * w).sqrt() * pi_pos025)) * (1.0 - t * t) * @math.exp(-0.5 * t * t)
    })
    let rk_ref = @signal.fft_convolve(sig, rk, mode=@signal.ConvolveMode::Same)
    assert_true(@numeric.all_close(r_cwt[si], rk_ref, rtol=1.0e-11, atol=1.0e-11))
  }

  // 3. Tougaard FFT fast path (uniform N=81) vs exact O(N^2) trapezoidal integral
  let tx = @numeric.linspace(280.0, 320.0, 81)
  let ty = tx.map(fn(e) { 5.0 + @signal.gaussian(e, 100.0, 290.0, 1.5) })
  let tg = @signal.baseline_tougaard(tx, ty, b=1200.0, c=1643.0, d=0.0)
  for i = 1; i < 81; i = i + 1 {
    let mut acc = 0.0
    for j = 0; j < i; j = j + 1 {
      let t0 = tx[i] - tx[j]
      let t1 = tx[i] - tx[j + 1]
      let k0 = if t0 > 0.0 { t0 / ((1643.0 + t0 * t0) * (1643.0 + t0 * t0)) } else { 0.0 }
      let k1 = if t1 > 0.0 { t1 / ((1643.0 + t1 * t1) * (1643.0 + t1 * t1)) } else { 0.0 }
      acc += 0.5 * ((ty[j] - ty[0]) * k0 + (ty[j + 1] - ty[0]) * k1) * (tx[j + 1] - tx[j])
    }
    let expected = ty[0] + 1200.0 * acc
    assert_true(@numeric.approx_eq(tg.baseline[i], expected, rtol=1.0e-11, atol=1.0e-11))
  }

  // 4. ModPoly baseline recovery & ALS on tiny n=3, 4
  let mx = @numeric.linspace(0.0, 10.0, 101)
  let mbg = mx.map(fn(t) { 3.0 + 0.5 * t - 0.02 * t * t })
  let msig = Array::makei(101, fn(i) { mbg[i] + @signal.gaussian(mx[i], 25.0, 5.0, 0.5) })
  let mp = @signal.baseline_modpoly(mx, msig, poly_order=2)
  assert_true(mp.converged)
  assert_true((mp.baseline[50] - mbg[50]).abs() < 0.6)
  // Exact polynomial input is preserved to machine precision by ModPoly
  let mp_exact = @signal.baseline_modpoly(mx, mbg, poly_order=2)
  assert_true(@numeric.all_close(mp_exact.baseline, mbg, rtol=1.0e-12, atol=1.0e-12))
  let als3 = @signal.baseline_als([1.0, 2.0, 1.0], lam=10.0, p=0.1)
  assert_eq(als3.baseline.length(), 3)
  let als4 = @signal.baseline_als([1.0, 3.0, 2.0, 1.0], lam=10.0, p=0.1)
  assert_eq(als4.baseline.length(), 4)

  // 5. find_peaks monotonic-stack path (P > 16 peaks) vs brute-force prominence & bases
  let pn = 400
  let py = Array::makei(pn, fn(i) {
    let t = i.to_double()
    @math.sin(0.6 * t) + 0.4 * @math.sin(0.13 * t) + 0.2 * @math.cos(0.07 * t)
  })
  let peaks = @signal.find_peaks(py, distance=4)
  assert_true(peaks.length() > 20)
  for pk in peaks {
    let idx = pk.index
    let h = py[idx]
    let mut lmin = h
    let mut lbase = idx
    let mut l = idx - 1
    while l >= 0 {
      if py[l] < lmin { lmin = py[l]; lbase = l }
      if py[l] > h { break }
      l -= 1
    }
    let mut rmin = h
    let mut rbase = idx
    let mut r = idx + 1
    while r < pn {
      if py[r] < rmin { rmin = py[r]; rbase = r }
      if py[r] > h { break }
      r += 1
    }
    assert_eq(pk.left_base, lbase)
    assert_eq(pk.right_base, rbase)
    assert_true(@numeric.approx_eq(pk.prominence, h - @cmp.maximum(lmin, rmin), atol=1.0e-12))
  }

  // 6. median_filter1d sliding sorted window (K=3, 5, 7, 11) vs naive sort
  let m1_in = Array::makei(40, fn(i) { @math.sin(1.3 * i.to_double()) * (i % 5).to_double() })
  for k in [3, 5, 7, 11] {
    let got = @signal.median_filter1d(m1_in, k)
    let half = k / 2
    for i = 0; i < 40; i = i + 1 {
      let win = Array::makei(k, fn(d) {
        m1_in[@cmp.maximum(0, @cmp.minimum(39, i + d - half))]
      })
      win.sort_by(fn(u, v) { if u < v { -1 } else if u > v { 1 } else { 0 } })
      assert_true((got[i] - win[half]).abs() < 1.0e-14)
    }
  }

  // 7. Richardson-Lucy with large PSF (m=19 -> FFT path) and STFT pow2
  let psf19 = Array::makei(19, fn(i) {
    let d = (i - 9).to_double()
    @math.exp(-0.15 * d * d)
  })
  let clean = Array::makei(64, fn(i) { if i == 32 { 10.0 } else { 0.1 } })
  let obs = @signal.convolve(clean, psf19, mode=@signal.ConvolveMode::Same)
  let rec = @signal.deconvolve_richardson_lucy(obs, psf19, iterations=10)
  assert_true(rec[32] > rec[20] && rec[32] > rec[44])
  let frames = @signal.stft(sig, nperseg=64, noverlap=32)
  assert_eq(frames.length(), 3)
  assert_eq(frames[0].length(), 33)
}
