///|
/// Scientific signal processing (Part 2): convolution, correlation, deconvolution
/// (Wiener, Richardson-Lucy), FIR/IIR/Butterworth filters, Welch PSD, STFT, and wavelets.

///|
/// Output sizing mode for 1D convolution and correlation.
#derive(Eq, Debug)
pub(all) enum ConvolveMode {
  Full
  Same
  Valid
}

///|
/// Direct 1D discrete convolution `a * b`.
pub fn convolve(
  a : Array[Double],
  b : Array[Double],
  mode? : ConvolveMode = ConvolveMode::Full,
) -> Array[Double] {
  let na = a.length()
  let nb = b.length()
  if na == 0 || nb == 0 {
    return []
  }
  let full_len = na + nb - 1
  let full = Array::make(full_len, 0.0)
  for i = 0; i < na; i = i + 1 {
    let ai = a[i]
    for j = 0; j < nb; j = j + 1 {
      full[i + j] += ai * b[j]
    }
  }
  slice_convolve(full, na, nb, mode)
}

///|
fn slice_convolve(
  full : Array[Double],
  na : Int,
  nb : Int,
  mode : ConvolveMode,
) -> Array[Double] {
  match mode {
    Full => full
    Same => {
      let start = (nb - 1) / 2
      Array::makei(na, fn(i) { full[start + i] })
    }
    Valid => {
      let valid_len = @cmp.maximum(na, nb) - @cmp.minimum(na, nb) + 1
      let start = @cmp.minimum(na, nb) - 1
      Array::makei(valid_len, fn(i) { full[start + i] })
    }
  }
}

///|
/// O(N log N) 1D convolution using FFT zero-padding.
pub fn fft_convolve(
  a : Array[Double],
  b : Array[Double],
  mode? : ConvolveMode = ConvolveMode::Full,
) -> Array[Double] raise @numeric.NumericError {
  let na = a.length()
  let nb = b.length()
  if na == 0 || nb == 0 {
    return []
  }
  let full_len = na + nb - 1
  let n_fft = @fft.next_pow2(full_len)
  let pa = Array::make(n_fft, 0.0)
  let pb = Array::make(n_fft, 0.0)
  for i = 0; i < na; i = i + 1 {
    pa[i] = a[i]
  }
  for j = 0; j < nb; j = j + 1 {
    pb[j] = b[j]
  }
  let fa = @fft.rfft(pa)
  let fb = @fft.rfft(pb)
  let prod = Array::makei(fa.length(), fn(k) { fa[k] * fb[k] })
  let time = @fft.irfft(prod, n=n_fft)
  let full = Array::makei(full_len, fn(i) { time[i] })
  slice_convolve(full, na, nb, mode)
}

///|
/// Discrete cross-correlation of 1D sequences `a` and `b`.
pub fn correlate(
  a : Array[Double],
  b : Array[Double],
  mode? : ConvolveMode = ConvolveMode::Full,
) -> Array[Double] {
  let nb = b.length()
  let b_rev = Array::makei(nb, fn(i) { b[nb - 1 - i] })
  convolve(a, b_rev, mode~)
}

///|
/// Autocorrelation of a 1D signal (for non-negative lags `0 .. N-1`).
pub fn autocorrelate(
  x : Array[Double],
  normalize? : Bool = true,
) -> Array[Double] {
  let n = x.length()
  if n == 0 {
    return []
  }
  let full = correlate(x, x, mode=ConvolveMode::Full)
  let out = Array::makei(n, fn(lag) { full[n - 1 + lag] })
  if normalize && out[0].abs() > 1.0e-30 {
    let r0 = out[0]
    for i = 0; i < n; i = i + 1 {
      out[i] /= r0
    }
  }
  out
}

///|
/// Frequency-domain Wiener deconvolution: `X_hat = conj(H) / (|H|^2 + nsr) * Y`.
pub fn deconvolve_wiener(
  observed : Array[Double],
  psf : Array[Double],
  noise_to_signal : Double,
) -> Array[Double] raise @numeric.NumericError {
  let n = observed.length()
  let m = psf.length()
  if n == 0 || m == 0 {
    raise @numeric.InvalidInput("deconvolve_wiener: empty input")
  }
  let n_fft = @fft.next_pow2(n + m - 1)
  let y_pad = Array::make(n_fft, 0.0)
  for i = 0; i < n; i = i + 1 {
    y_pad[i] = observed[i]
  }
  // Center PSF around index 0 (wrap negative lags to end of FFT buffer)
  let h_pad = Array::make(n_fft, 0.0)
  let half = m / 2
  for i = 0; i < m; i = i + 1 {
    let idx = (i - half + n_fft) % n_fft
    h_pad[idx] = psf[i]
  }
  let fy = @fft.rfft(y_pad)
  let fh = @fft.rfft(h_pad)
  let fx = Array::makei(fy.length(), fn(k) {
    let hk = fh[k]
    let denom = hk.norm_sq() + noise_to_signal
    if denom <= 1.0e-30 {
      @complex.Complex::zero()
    } else {
      (fy[k] * hk.conj()).scale(1.0 / denom)
    }
  })
  let rec = @fft.irfft(fx, n=n_fft)
  Array::makei(n, fn(i) { rec[i] })
}

///|
/// Iterative non-negative Richardson-Lucy deconvolution.
pub fn deconvolve_richardson_lucy(
  observed : Array[Double],
  psf : Array[Double],
  iterations? : Int = 30,
) -> Array[Double] raise @numeric.NumericError {
  let n = observed.length()
  let m = psf.length()
  if n == 0 || m == 0 {
    raise @numeric.InvalidInput("deconvolve_richardson_lucy: empty input")
  }
  // Normalize PSF
  let mut psf_sum = 0.0
  for v in psf {
    psf_sum += v
  }
  if psf_sum <= 0.0 {
    raise @numeric.InvalidInput("deconvolve_richardson_lucy: PSF sum must be positive")
  }
  let h = Array::makei(m, fn(i) { psf[i] / psf_sum })
  let h_flip = Array::makei(m, fn(i) { h[m - 1 - i] })
  // Initialize with positive mean
  let mut mean = 0.0
  for v in observed {
    mean += @cmp.maximum(0.0, v)
  }
  mean = @cmp.maximum(1.0e-12, mean / n.to_double())
  let mut est = Array::make(n, mean)
  for _it = 0; _it < iterations; _it = _it + 1 {
    let blurred = convolve(est, h, mode=ConvolveMode::Same)
    let ratio = Array::makei(n, fn(i) {
      if blurred[i] > 1.0e-15 {
        @cmp.maximum(0.0, observed[i]) / blurred[i]
      } else {
        0.0
      }
    })
    let corr = convolve(ratio, h_flip, mode=ConvolveMode::Same)
    est = Array::makei(n, fn(i) { @cmp.maximum(0.0, est[i] * corr[i]) })
  }
  est
}

///|
/// Direct Form II Transposed causal FIR/IIR linear digital filter:
/// `a[0]*y[n] = sum_k b[k]*x[n-k] - sum_{j>=1} a[j]*y[n-j]`.
pub fn lfilter(
  b : Array[Double],
  a : Array[Double],
  x : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if b.is_empty() || a.is_empty() {
    raise @numeric.InvalidInput("lfilter: filter coefficients must be non-empty")
  }
  let a0 = a[0]
  if a0.abs() <= 1.0e-30 {
    raise @numeric.InvalidInput("lfilter: a[0] must be non-zero")
  }
  let n_filt = @cmp.maximum(b.length(), a.length())
  let bn = Array::makei(n_filt, fn(i) { if i < b.length() { b[i] / a0 } else { 0.0 } })
  let an = Array::makei(n_filt, fn(i) { if i < a.length() { a[i] / a0 } else { 0.0 } })
  let z = Array::make(n_filt, 0.0)
  let nx = x.length()
  let y = Array::make(nx, 0.0)
  for n = 0; n < nx; n = n + 1 {
    let xn = x[n]
    let yn = bn[0] * xn + z[0]
    y[n] = yn
    for k = 1; k < n_filt; k = k + 1 {
      z[k - 1] = bn[k] * xn + z[k] - an[k] * yn
    }
  }
  y
}

///|
/// Zero-phase forward-backward digital filter (matches `scipy.signal.filtfilt` concept)
/// using odd-symmetric reflection padding to suppress edge transients.
pub fn filtfilt(
  b : Array[Double],
  a : Array[Double],
  x : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = x.length()
  if n == 0 {
    return []
  }
  let padlen = @cmp.minimum(n - 1, 3 * @cmp.maximum(b.length(), a.length()))
  let padded = Array::make(n + 2 * padlen, 0.0)
  // Odd reflection at left edge: 2*x[0] - x[padlen - i]
  for i = 0; i < padlen; i = i + 1 {
    padded[i] = 2.0 * x[0] - x[padlen - i]
  }
  for i = 0; i < n; i = i + 1 {
    padded[padlen + i] = x[i]
  }
  // Odd reflection at right edge: 2*x[n-1] - x[n-2-i]
  for i = 0; i < padlen; i = i + 1 {
    padded[padlen + n + i] = 2.0 * x[n - 1] - x[n - 2 - i]
  }
  let fwd = lfilter(b, a, padded)
  let total = fwd.length()
  let rev = Array::makei(total, fn(i) { fwd[total - 1 - i] })
  let bwd = lfilter(b, a, rev)
  Array::makei(n, fn(i) { bwd[total - 1 - (padlen + i)] })
}

///|
/// Multiplies complex polynomial `poly` (descending or ascending powers) by `(z - root)`.
fn poly_mul_linear(
  poly : Array[@complex.Complex],
  root : @complex.Complex,
) -> Array[@complex.Complex] {
  let n = poly.length()
  let out = Array::make(n + 1, @complex.Complex::zero())
  for i = 0; i < n; i = i + 1 {
    out[i] = out[i] + poly[i]
    out[i + 1] = out[i + 1] - poly[i] * root
  }
  out
}

///|
/// Designs an Nth-order digital Butterworth lowpass IIR filter `(b, a)` via bilinear transform.
/// `cutoff` is the normalized critical frequency in `(0, 1)` where `1.0` is Nyquist.
pub fn butter_lowpass(
  order : Int,
  cutoff : Double,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  if order < 1 {
    raise @numeric.InvalidInput("butter_lowpass: order must be >= 1")
  }
  if cutoff <= 0.0 || cutoff >= 1.0 {
    raise @numeric.OutOfRange("butter_lowpass: cutoff must be strictly in (0, 1)")
  }
  // Pre-warped analog frequency (with fs = 2)
  let warped = 2.0 * @math.tan(0.5 * @numeric.PI * cutoff)
  // Digital poles via bilinear transform: z_k = (2 + s_k) / (2 - s_k)
  let mut den : Array[@complex.Complex] = [@complex.Complex::one()]
  let mut num : Array[@complex.Complex] = [@complex.Complex::one()]
  let minus_one = @complex.Complex::from_real(-1.0)
  for k = 0; k < order; k = k + 1 {
    let theta = @numeric.PI * (2 * k + order + 1).to_double() / (2 * order).to_double()
    let sk = @complex.Complex::new(warped * @math.cos(theta), warped * @math.sin(theta))
    let two = @complex.Complex::from_real(2.0)
    let zk = (two + sk) / (two - sk)
    den = poly_mul_linear(den, zk)
    num = poly_mul_linear(num, minus_one)
  }
  // Normalize DC gain H(z=1) = 1
  let mut num_sum = 0.0
  let mut den_sum = 0.0
  for c in num {
    num_sum += c.re
  }
  for c in den {
    den_sum += c.re
  }
  let gain = den_sum / num_sum
  let b = Array::makei(num.length(), fn(i) { num[i].re * gain })
  let a = Array::makei(den.length(), fn(i) { den[i].re })
  (b, a)
}

///|
/// Designs an Nth-order digital Butterworth highpass IIR filter `(b, a)` via bilinear transform.
/// `cutoff` is the normalized critical frequency in `(0, 1)` where `1.0` is Nyquist.
pub fn butter_highpass(
  order : Int,
  cutoff : Double,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  if order < 1 {
    raise @numeric.InvalidInput("butter_highpass: order must be >= 1")
  }
  if cutoff <= 0.0 || cutoff >= 1.0 {
    raise @numeric.OutOfRange("butter_highpass: cutoff must be strictly in (0, 1)")
  }
  let warped = 2.0 * @math.tan(0.5 * @numeric.PI * cutoff)
  let mut den : Array[@complex.Complex] = [@complex.Complex::one()]
  let mut num : Array[@complex.Complex] = [@complex.Complex::one()]
  let plus_one = @complex.Complex::one()
  for k = 0; k < order; k = k + 1 {
    let theta = @numeric.PI * (2 * k + order + 1).to_double() / (2 * order).to_double()
    let pk = @complex.Complex::new(@math.cos(theta), @math.sin(theta))
    // Highpass transformation: s = warped / pk
    let sk = @complex.Complex::from_real(warped) / pk
    let two = @complex.Complex::from_real(2.0)
    let zk = (two + sk) / (two - sk)
    den = poly_mul_linear(den, zk)
    num = poly_mul_linear(num, plus_one)
  }
  // Normalize Nyquist gain H(z=-1) = 1
  let mut num_nyq = 0.0
  let mut den_nyq = 0.0
  for i = 0; i < num.length(); i = i + 1 {
    let sgn = if i % 2 == 0 { 1.0 } else { -1.0 }
    num_nyq += sgn * num[i].re
    den_nyq += sgn * den[i].re
  }
  let gain = den_nyq / num_nyq
  let b = Array::makei(num.length(), fn(i) { num[i].re * gain })
  let a = Array::makei(den.length(), fn(i) { den[i].re })
  (b, a)
}

///|
/// Windowed-sinc FIR lowpass filter design (`cutoff in (0, 1)`, Nyquist = 1.0) using Hamming window.
pub fn firwin_lowpass(
  numtaps : Int,
  cutoff : Double,
) -> Array[Double] raise @numeric.NumericError {
  if numtaps < 1 {
    raise @numeric.InvalidInput("firwin_lowpass: numtaps must be >= 1")
  }
  if cutoff <= 0.0 || cutoff >= 1.0 {
    raise @numeric.OutOfRange("firwin_lowpass: cutoff must be in (0, 1)")
  }
  let win = @fft.hamming_window(numtaps)
  let mid = 0.5 * (numtaps - 1).to_double()
  let h = Array::make(numtaps, 0.0)
  let mut sum = 0.0
  for i = 0; i < numtaps; i = i + 1 {
    let m = i.to_double() - mid
    let sinc = if m.abs() < 1.0e-12 {
      cutoff
    } else {
      @math.sin(@numeric.PI * cutoff * m) / (@numeric.PI * m)
    }
    h[i] = sinc * win[i]
    sum += h[i]
  }
  for i = 0; i < numtaps; i = i + 1 {
    h[i] /= sum
  }
  h
}

///|
/// Welch's method for one-sided Power Spectral Density (PSD) estimation.
/// Returns `(frequencies, psd)` for real input `x` sampled at rate `fs`.
pub fn welch(
  x : Array[Double],
  fs? : Double = 1.0,
  nperseg? : Int = 256,
  noverlap? : Int,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n = x.length()
  if n == 0 || fs <= 0.0 {
    raise @numeric.InvalidInput("welch: invalid signal or sampling frequency")
  }
  let seg_len = @cmp.minimum(n, nperseg)
  let overlap = match noverlap {
    Some(v) => v
    None => seg_len / 2
  }
  if overlap < 0 || overlap >= seg_len {
    raise @numeric.InvalidInput("welch: requires 0 <= noverlap < nperseg")
  }
  let step = seg_len - overlap
  let win = @fft.hann_window(seg_len)
  let mut win_pow = 0.0
  for w in win {
    win_pow += w * w
  }
  let n_bins = seg_len / 2 + 1
  let psd = Array::make(n_bins, 0.0)
  let mut n_segs = 0
  let mut start = 0
  while start + seg_len <= n {
    let seg = Array::make(seg_len, 0.0)
    // Detrend mean per segment
    let mut mean = 0.0
    for i = 0; i < seg_len; i = i + 1 {
      mean += x[start + i]
    }
    mean /= seg_len.to_double()
    for i = 0; i < seg_len; i = i + 1 {
      seg[i] = (x[start + i] - mean) * win[i]
    }
    let spec = @fft.rfft(seg)
    for k = 0; k < n_bins; k = k + 1 {
      psd[k] += spec[k].norm_sq()
    }
    n_segs += 1
    start += step
  }
  let scale = 1.0 / (fs * win_pow * n_segs.to_double())
  for k = 0; k < n_bins; k = k + 1 {
    let factor = if k == 0 || (seg_len % 2 == 0 && k == n_bins - 1) {
      1.0
    } else {
      2.0
    }
    psd[k] *= scale * factor
  }
  let freqs = @fft.rfft_freq(seg_len, d=1.0 / fs)
  (freqs, psd)
}

///|
/// Short-Time Fourier Transform (STFT) with Hann window.
/// Returns a time-frame array where each frame is the `rfft` spectrum of length `nperseg/2 + 1`.
pub fn stft(
  x : Array[Double],
  nperseg? : Int = 256,
  noverlap? : Int,
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  let n = x.length()
  if n == 0 {
    return []
  }
  let seg_len = @cmp.minimum(n, nperseg)
  let overlap = match noverlap {
    Some(v) => v
    None => seg_len / 2
  }
  if overlap < 0 || overlap >= seg_len {
    raise @numeric.InvalidInput("stft: requires 0 <= noverlap < nperseg")
  }
  let step = seg_len - overlap
  let win = @fft.hann_window(seg_len)
  let frames : Array[Array[@complex.Complex]] = []
  let mut start = 0
  while start + seg_len <= n {
    let seg = Array::makei(seg_len, fn(i) { x[start + i] * win[i] })
    frames.push(@fft.rfft(seg))
    start += step
  }
  frames
}

///|
/// Single-level Haar Discrete Wavelet Transform (DWT). Returns `(approx, detail)`.
pub fn dwt_haar(
  x : Array[Double],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n = x.length()
  if n < 2 || n % 2 != 0 {
    raise @numeric.InvalidDimension("dwt_haar: input length must be even and >= 2")
  }
  let half = n / 2
  let inv_s2 = 1.0 / @numeric.SQRT_2
  let approx = Array::makei(half, fn(i) { (x[2 * i] + x[2 * i + 1]) * inv_s2 })
  let detail = Array::makei(half, fn(i) { (x[2 * i] - x[2 * i + 1]) * inv_s2 })
  (approx, detail)
}

///|
/// Inverse Haar Discrete Wavelet Transform (IDWT).
pub fn idwt_haar(
  approx : Array[Double],
  detail : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let half = approx.length()
  if half != detail.length() {
    raise @numeric.InvalidDimension("idwt_haar: approx and detail length mismatch")
  }
  let inv_s2 = 1.0 / @numeric.SQRT_2
  let out = Array::make(2 * half, 0.0)
  for i = 0; i < half; i = i + 1 {
    out[2 * i] = (approx[i] + detail[i]) * inv_s2
    out[2 * i + 1] = (approx[i] - detail[i]) * inv_s2
  }
  out
}

///|
/// Single-level Daubechies-4 (db2 / D4) orthogonal DWT with periodic boundary.
/// Returns `(approx, detail)`.
pub fn dwt_db4(
  x : Array[Double],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n = x.length()
  if n < 4 || n % 2 != 0 {
    raise @numeric.InvalidDimension("dwt_db4: input length must be even and >= 4")
  }
  let s3 = (3.0).sqrt()
  let denom = 4.0 * @numeric.SQRT_2
  let h0 = (1.0 + s3) / denom
  let h1 = (3.0 + s3) / denom
  let h2 = (3.0 - s3) / denom
  let h3 = (1.0 - s3) / denom
  let g0 = h3
  let g1 = -h2
  let g2 = h1
  let g3 = -h0
  let half = n / 2
  let approx = Array::make(half, 0.0)
  let detail = Array::make(half, 0.0)
  for i = 0; i < half; i = i + 1 {
    let i0 = 2 * i
    let i1 = (2 * i + 1) % n
    let i2 = (2 * i + 2) % n
    let i3 = (2 * i + 3) % n
    approx[i] = h0 * x[i0] + h1 * x[i1] + h2 * x[i2] + h3 * x[i3]
    detail[i] = g0 * x[i0] + g1 * x[i1] + g2 * x[i2] + g3 * x[i3]
  }
  (approx, detail)
}

///|
/// Exact inverse Daubechies-4 (db2 / D4) orthogonal IDWT with periodic boundary.
pub fn idwt_db4(
  approx : Array[Double],
  detail : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let half = approx.length()
  if half < 2 || half != detail.length() {
    raise @numeric.InvalidDimension("idwt_db4: approx and detail length mismatch")
  }
  let s3 = (3.0).sqrt()
  let denom = 4.0 * @numeric.SQRT_2
  let h0 = (1.0 + s3) / denom
  let h1 = (3.0 + s3) / denom
  let h2 = (3.0 - s3) / denom
  let h3 = (1.0 - s3) / denom
  let g0 = h3
  let g1 = -h2
  let g2 = h1
  let g3 = -h0
  let n = 2 * half
  let out = Array::make(n, 0.0)
  for i = 0; i < half; i = i + 1 {
    let a = approx[i]
    let d = detail[i]
    out[2 * i] += h0 * a + g0 * d
    out[(2 * i + 1) % n] += h1 * a + g1 * d
    out[(2 * i + 2) % n] += h2 * a + g2 * d
    out[(2 * i + 3) % n] += h3 * a + g3 * d
  }
  out
}

///|
/// Designs a 2*`order`-th order digital Butterworth bandpass IIR filter `(b, a)` via bilinear transform.
/// `lowcut` and `highcut` are normalized frequencies in `(0, 1)` with `lowcut < highcut` (Nyquist = 1.0).
pub fn butter_bandpass(
  order : Int,
  lowcut : Double,
  highcut : Double,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  if order < 1 {
    raise @numeric.InvalidInput("butter_bandpass: order must be >= 1")
  }
  if lowcut <= 0.0 || highcut >= 1.0 || lowcut >= highcut {
    raise @numeric.OutOfRange(
      "butter_bandpass: requires 0 < lowcut < highcut < 1",
    )
  }
  let w1 = 2.0 * @math.tan(0.5 * @numeric.PI * lowcut)
  let w2 = 2.0 * @math.tan(0.5 * @numeric.PI * highcut)
  let bw = w2 - w1
  let w0_sq = w1 * w2
  let two = @complex.Complex::from_real(2.0)
  let mut den : Array[@complex.Complex] = [@complex.Complex::one()]
  let mut num : Array[@complex.Complex] = [@complex.Complex::one()]
  // Map each lowpass prototype pole p_k -> 2 bandpass poles: s = 0.5*bw*p_k +/- sqrt((0.5*bw*p_k)^2 - w0^2)
  for k = 0; k < order; k = k + 1 {
    let theta = @numeric.PI * (2 * k + order + 1).to_double() / (2 * order).to_double()
    let pk = @complex.Complex::new(@math.cos(theta), @math.sin(theta))
    let half_bwp = pk.scale(0.5 * bw)
    let disc = (half_bwp * half_bwp - @complex.Complex::from_real(w0_sq)).sqrt()
    let s_plus = half_bwp + disc
    let s_minus = half_bwp - disc
    let z_plus = (two + s_plus) / (two - s_plus)
    let z_minus = (two + s_minus) / (two - s_minus)
    den = poly_mul_linear(den, z_plus)
    den = poly_mul_linear(den, z_minus)
    // Bandpass digital zeros: `order` zeros at z = +1 and `order` zeros at z = -1
    num = poly_mul_linear(num, @complex.Complex::one())
    num = poly_mul_linear(num, @complex.Complex::from_real(-1.0))
  }
  // Normalize gain to 1.0 at geometric center frequency w_center = 2*atan(sqrt(w0_sq)/2)
  let omega_c = 2.0 * @math.atan(0.5 * w0_sq.sqrt())
  let z_c = @complex.Complex::new(@math.cos(omega_c), @math.sin(omega_c))
  let mut num_val = @complex.Complex::zero()
  let mut den_val = @complex.Complex::zero()
  for c in num {
    num_val = num_val * z_c + c
  }
  for c in den {
    den_val = den_val * z_c + c
  }
  let gain = (den_val / num_val).norm()
  let b = Array::makei(num.length(), fn(i) { num[i].re * gain })
  let a = Array::makei(den.length(), fn(i) { den[i].re })
  (b, a)
}

///|
/// Periodogram one-sided Power Spectral Density (PSD) estimate (rectangular window).
pub fn periodogram(
  x : Array[Double],
  fs? : Double = 1.0,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n = x.length()
  if n == 0 || fs <= 0.0 {
    raise @numeric.InvalidInput("periodogram: invalid signal or sampling frequency")
  }
  let spec = @fft.rfft(x)
  let m = spec.length()
  let scale = 1.0 / (fs * n.to_double())
  let psd = Array::makei(m, fn(k) {
    let factor = if k == 0 || (n % 2 == 0 && k == m - 1) { 1.0 } else { 2.0 }
    spec[k].norm_sq() * scale * factor
  })
  (@fft.rfft_freq(n, d=1.0 / fs), psd)
}

///|
/// Multi-level Haar DWT decomposition returning `[cA_L, cD_L, cD_{L-1}, ..., cD_1]`.
pub fn wavedec_haar(
  x : Array[Double],
  level : Int,
) -> Array[Array[Double]] raise @numeric.NumericError {
  if level < 1 {
    raise @numeric.InvalidInput("wavedec_haar: level must be >= 1")
  }
  let details : Array[Array[Double]] = []
  let mut curr = x.copy()
  for _l = 0; _l < level; _l = _l + 1 {
    let (a, d) = dwt_haar(curr)
    details.push(d)
    curr = a
  }
  let out : Array[Array[Double]] = [curr]
  for i = details.length() - 1; i >= 0; i = i - 1 {
    out.push(details[i])
  }
  out
}

///|
/// Multi-level inverse Haar DWT reconstructing from `[cA_L, cD_L, ..., cD_1]`.
pub fn waverec_haar(
  coeffs : Array[Array[Double]],
) -> Array[Double] raise @numeric.NumericError {
  if coeffs.length() < 2 {
    raise @numeric.InvalidInput("waverec_haar: requires at least [cA, cD]")
  }
  let mut curr = coeffs[0]
  for i = 1; i < coeffs.length(); i = i + 1 {
    curr = idwt_haar(curr, coeffs[i])
  }
  curr
}

///|
/// Complex Continuous Wavelet Transform (CWT) using the Morlet wavelet across `widths`.
pub fn cwt_morlet(
  x : Array[Double],
  widths : Array[Double],
  w0? : Double = 5.0,
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  let n = x.length()
  let out : Array[Array[@complex.Complex]] = []
  let pi_neg025 = @math.pow(@numeric.PI, -0.25)
  for a in widths {
    if a <= 0.0 {
      raise @numeric.InvalidInput("cwt_morlet: width must be positive")
    }
    let m = @cmp.minimum(n, @cmp.maximum(3, (10.0 * a).to_int() | 1))
    let mid = 0.5 * (m - 1).to_double()
    let norm = pi_neg025 / a.sqrt()
    let wr = Array::make(m, 0.0)
    let wi = Array::make(m, 0.0)
    for i = 0; i < m; i = i + 1 {
      let t = (i.to_double() - mid) / a
      let env = norm * @math.exp(-0.5 * t * t)
      wr[i] = env * @math.cos(w0 * t)
      wi[i] = -env * @math.sin(w0 * t)
    }
    let cr = convolve(x, wr, mode=ConvolveMode::Same)
    let ci = convolve(x, wi, mode=ConvolveMode::Same)
    out.push(Array::makei(n, fn(i) { @complex.Complex::new(cr[i], ci[i]) }))
  }
  out
}

///|
/// Continuous Wavelet Transform (CWT) using the Ricker (Mexican hat) wavelet across `widths`.
pub fn cwt_ricker(
  x : Array[Double],
  widths : Array[Double],
) -> Array[Array[Double]] raise @numeric.NumericError {
  let n = x.length()
  let out : Array[Array[Double]] = []
  for a in widths {
    if a <= 0.0 {
      raise @numeric.InvalidInput("cwt_ricker: width must be positive")
    }
    let m = @cmp.minimum(n, @cmp.maximum(3, (10.0 * a).to_int() | 1))
    let mid = 0.5 * (m - 1).to_double()
    let norm = 2.0 / ((3.0 * a).sqrt() * @math.pow(@numeric.PI, 0.25))
    let wavelet = Array::makei(m, fn(i) {
      let t = (i.to_double() - mid) / a
      let t2 = t * t
      norm * (1.0 - t2) * @math.exp(-0.5 * t2)
    })
    out.push(convolve(x, wavelet, mode=ConvolveMode::Same))
  }
  out
}
