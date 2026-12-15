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
fn is_pow2_sig(n : Int) -> Bool {
  n > 0 && (n & (n - 1)) == 0
}

///|
/// Precompute quarter-wave unpack twiddles `cos/sin(-2*pi*k/n_fft)` for `k = 0 .. n_fft/4 - 1`.
fn build_rfft_twiddles(n_fft : Int) -> (FixedArray[Double], FixedArray[Double]) {
  let q = if n_fft >= 4 { n_fft >> 2 } else { 1 }
  let tw_c = FixedArray::make(q, 1.0)
  let tw_s = FixedArray::make(q, 0.0)
  if n_fft >= 4 {
    let ang_step = -@numeric.TAU / n_fft.to_double()
    let sc = @math.cos(ang_step)
    let ss = @math.sin(ang_step)
    let mut cr = 1.0
    let mut ci = 0.0
    for k = 1; k < q; k = k + 1 {
      if (k & 63) == 0 {
        let a = ang_step * k.to_double()
        cr = @math.cos(a)
        ci = @math.sin(a)
      } else {
        let ncr = cr * sc - ci * ss
        ci = cr * ss + ci * sc
        cr = ncr
      }
      tw_c.unsafe_set(k, cr)
      tw_s.unsafe_set(k, ci)
    }
  }
  (tw_c, tw_s)
}

///|
/// Zero-boxed-Complex forward real FFT for power-of-2 `n_fft >= 4`:
/// transforms `src[0..n_fft-1]` into `n_fft/2 + 1` bins `(out_re, out_im)` using `plan_half` (size `n_fft/2`).
fn rfft_pow2_split(
  plan_half : @fft.FftPlan,
  tw_c : FixedArray[Double],
  tw_s : FixedArray[Double],
  src : FixedArray[Double],
  n_fft : Int,
  out_re : FixedArray[Double],
  out_im : FixedArray[Double],
  work_re : FixedArray[Double],
  work_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let m = n_fft >> 1
  for k = 0; k < m; k = k + 1 {
    work_re.unsafe_set(k, src.unsafe_get(2 * k))
    work_im.unsafe_set(k, src.unsafe_get(2 * k + 1))
  }
  plan_half.transform_split_in_place(work_re, work_im, inverse=false)
  let z0r = work_re.unsafe_get(0)
  let z0i = work_im.unsafe_get(0)
  out_re.unsafe_set(0, z0r + z0i)
  out_im.unsafe_set(0, 0.0)
  out_re.unsafe_set(m, z0r - z0i)
  out_im.unsafe_set(m, 0.0)
  let half_m = m >> 1
  for k = 1; k < half_m; k = k + 1 {
    let mk = m - k
    let zkr = work_re.unsafe_get(k)
    let zki = work_im.unsafe_get(k)
    let zmr = work_re.unsafe_get(mk)
    let zmi = work_im.unsafe_get(mk)
    let er = 0.5 * (zkr + zmr)
    let ei = 0.5 * (zki - zmi)
    let or_ = 0.5 * (zki + zmi)
    let oi = 0.5 * (zmr - zkr)
    let wr = tw_c.unsafe_get(k)
    let wi = tw_s.unsafe_get(k)
    let wor = wr * or_ - wi * oi
    let woi = wr * oi + wi * or_
    out_re.unsafe_set(k, er + wor)
    out_im.unsafe_set(k, ei + woi)
    out_re.unsafe_set(mk, er - wor)
    out_im.unsafe_set(mk, -(ei - woi))
  }
  out_re.unsafe_set(half_m, work_re.unsafe_get(half_m))
  out_im.unsafe_set(half_m, -work_im.unsafe_get(half_m))
}

///|
/// Zero-boxed-Complex inverse real FFT for power-of-2 `n_fft >= 4`:
/// transforms `n_fft/2 + 1` Hermitian bins `(spec_re, spec_im)` into `out[0..n_fft-1]`.
fn irfft_pow2_split(
  plan_half : @fft.FftPlan,
  tw_c : FixedArray[Double],
  tw_s : FixedArray[Double],
  spec_re : FixedArray[Double],
  spec_im : FixedArray[Double],
  n_fft : Int,
  out : FixedArray[Double],
  work_re : FixedArray[Double],
  work_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let m = n_fft >> 1
  let x0r = spec_re.unsafe_get(0)
  let xmr = spec_re.unsafe_get(m)
  work_re.unsafe_set(0, 0.5 * (x0r + xmr))
  work_im.unsafe_set(0, 0.5 * (x0r - xmr))
  let half_m = m >> 1
  for k = 1; k < half_m; k = k + 1 {
    let mk = m - k
    let xkr = spec_re.unsafe_get(k)
    let xki = spec_im.unsafe_get(k)
    let xmr_ = spec_re.unsafe_get(mk)
    let xmi_ = spec_im.unsafe_get(mk)
    let er = 0.5 * (xkr + xmr_)
    let ei = 0.5 * (xki - xmi_)
    let dr = 0.5 * (xkr - xmr_)
    let di = 0.5 * (xki + xmi_)
    let wr = tw_c.unsafe_get(k)
    let wi = -tw_s.unsafe_get(k)
    let or_ = wr * dr - wi * di
    let oi = wr * di + wi * dr
    work_re.unsafe_set(k, er - oi)
    work_im.unsafe_set(k, ei + or_)
    work_re.unsafe_set(mk, er + oi)
    work_im.unsafe_set(mk, -ei + or_)
  }
  work_re.unsafe_set(half_m, spec_re.unsafe_get(half_m))
  work_im.unsafe_set(half_m, -spec_im.unsafe_get(half_m))
  plan_half.transform_split_in_place(work_re, work_im, inverse=true)
  for k = 0; k < m; k = k + 1 {
    out.unsafe_set(2 * k, work_re.unsafe_get(k))
    out.unsafe_set(2 * k + 1, work_im.unsafe_get(k))
  }
}

///|
fn slice_convolve_fixed(
  full : FixedArray[Double],
  na : Int,
  nb : Int,
  mode : ConvolveMode,
) -> Array[Double] {
  match mode {
    Full => {
      let full_len = na + nb - 1
      Array::makei(full_len, fn(i) { full.unsafe_get(i) })
    }
    Same => {
      let start = (nb - 1) / 2
      Array::makei(na, fn(i) { full.unsafe_get(start + i) })
    }
    Valid => {
      let valid_len = @cmp.maximum(na, nb) - @cmp.minimum(na, nb) + 1
      let start = @cmp.minimum(na, nb) - 1
      Array::makei(valid_len, fn(i) { full.unsafe_get(start + i) })
    }
  }
}

///|
/// Split-buffer FFT 1D linear convolution (or correlation when `reverse_b=true`).
fn fft_convolve_split_impl(
  a : Array[Double],
  b : Array[Double],
  mode : ConvolveMode,
  reverse_b : Bool,
) -> Array[Double] raise @numeric.NumericError {
  let na = a.length()
  let nb = b.length()
  if na == 0 || nb == 0 {
    return []
  }
  let full_len = na + nb - 1
  let mut n_fft = @fft.next_pow2(full_len)
  if n_fft < 4 {
    n_fft = 4
  }
  let m = n_fft >> 1
  let n_bins = m + 1
  let plan_half = @fft.FftPlan::new(m)
  let (tw_c, tw_s) = build_rfft_twiddles(n_fft)
  let buf = FixedArray::make(n_fft, 0.0)
  for i = 0; i < na; i = i + 1 {
    buf.unsafe_set(i, a.unsafe_get(i))
  }
  let fa_re = FixedArray::make(n_bins, 0.0)
  let fa_im = FixedArray::make(n_bins, 0.0)
  let fb_re = FixedArray::make(n_bins, 0.0)
  let fb_im = FixedArray::make(n_bins, 0.0)
  let work_re = FixedArray::make(m, 0.0)
  let work_im = FixedArray::make(m, 0.0)
  rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fa_re, fa_im, work_re, work_im)
  for i = 0; i < n_fft; i = i + 1 {
    buf.unsafe_set(i, 0.0)
  }
  if reverse_b {
    for j = 0; j < nb; j = j + 1 {
      buf.unsafe_set(j, b.unsafe_get(nb - 1 - j))
    }
  } else {
    for j = 0; j < nb; j = j + 1 {
      buf.unsafe_set(j, b.unsafe_get(j))
    }
  }
  rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fb_re, fb_im, work_re, work_im)
  for k = 0; k < n_bins; k = k + 1 {
    let ar = fa_re.unsafe_get(k)
    let ai = fa_im.unsafe_get(k)
    let br = fb_re.unsafe_get(k)
    let bi = fb_im.unsafe_get(k)
    fa_re.unsafe_set(k, ar * br - ai * bi)
    fa_im.unsafe_set(k, ar * bi + ai * br)
  }
  irfft_pow2_split(plan_half, tw_c, tw_s, fa_re, fa_im, n_fft, buf, work_re, work_im)
  slice_convolve_fixed(buf, na, nb, mode)
}

///|
/// 1D discrete convolution `a * b`.
/// Automatically dispatches to split-buffer O(N log N) FFT convolution when `min(na, nb) >= 64`.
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
  if @cmp.minimum(na, nb) >= 64 {
    try {
      return fft_convolve_split_impl(a, b, mode, false)
    } catch {
      _ => ()
    }
  }
  let full_len = na + nb - 1
  let full = FixedArray::make(full_len, 0.0)
  for i = 0; i < na; i = i + 1 {
    let ai = a.unsafe_get(i)
    for j = 0; j < nb; j = j + 1 {
      full.unsafe_set(i + j, full.unsafe_get(i + j) + ai * b.unsafe_get(j))
    }
  }
  slice_convolve_fixed(full, na, nb, mode)
}

///|
/// O(N log N) 1D convolution using split-buffer real FFT zero-padding.
pub fn fft_convolve(
  a : Array[Double],
  b : Array[Double],
  mode? : ConvolveMode = ConvolveMode::Full,
) -> Array[Double] raise @numeric.NumericError {
  fft_convolve_split_impl(a, b, mode, false)
}

///|
/// Discrete cross-correlation of 1D sequences `a` and `b`.
/// Automatically dispatches to split-buffer O(N log N) FFT correlation when `min(na, nb) >= 64`.
pub fn correlate(
  a : Array[Double],
  b : Array[Double],
  mode? : ConvolveMode = ConvolveMode::Full,
) -> Array[Double] {
  let na = a.length()
  let nb = b.length()
  if na == 0 || nb == 0 {
    return []
  }
  if @cmp.minimum(na, nb) >= 64 {
    try {
      return fft_convolve_split_impl(a, b, mode, true)
    } catch {
      _ => ()
    }
  }
  let full_len = na + nb - 1
  let full = FixedArray::make(full_len, 0.0)
  let nb1 = nb - 1
  for i = 0; i < na; i = i + 1 {
    let ai = a.unsafe_get(i)
    for j = 0; j < nb; j = j + 1 {
      full.unsafe_set(
        i + j,
        full.unsafe_get(i + j) + ai * b.unsafe_get(nb1 - j),
      )
    }
  }
  slice_convolve_fixed(full, na, nb, mode)
}

///|
/// Autocorrelation of a 1D signal (for non-negative lags `0 .. N-1`).
/// Uses O(N log N) `irfft(|rfft(x_pad)|^2)` when `n >= 64`.
pub fn autocorrelate(
  x : Array[Double],
  normalize? : Bool = true,
) -> Array[Double] {
  let n = x.length()
  if n == 0 {
    return []
  }
  let out = Array::make(n, 0.0)
  let mut used_fft = false
  if n >= 64 {
    try {
      let mut n_fft = @fft.next_pow2(2 * n - 1)
      if n_fft < 4 {
        n_fft = 4
      }
      let m = n_fft >> 1
      let n_bins = m + 1
      let plan_half = @fft.FftPlan::new(m)
      let (tw_c, tw_s) = build_rfft_twiddles(n_fft)
      let buf = FixedArray::make(n_fft, 0.0)
      for i = 0; i < n; i = i + 1 {
        buf.unsafe_set(i, x.unsafe_get(i))
      }
      let fx_re = FixedArray::make(n_bins, 0.0)
      let fx_im = FixedArray::make(n_bins, 0.0)
      let work_re = FixedArray::make(m, 0.0)
      let work_im = FixedArray::make(m, 0.0)
      rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fx_re, fx_im, work_re, work_im)
      for k = 0; k < n_bins; k = k + 1 {
        let re = fx_re.unsafe_get(k)
        let im = fx_im.unsafe_get(k)
        fx_re.unsafe_set(k, re * re + im * im)
        fx_im.unsafe_set(k, 0.0)
      }
      irfft_pow2_split(plan_half, tw_c, tw_s, fx_re, fx_im, n_fft, buf, work_re, work_im)
      for lag = 0; lag < n; lag = lag + 1 {
        out.unsafe_set(lag, buf.unsafe_get(lag))
      }
      used_fft = true
    } catch {
      _ => ()
    }
  }
  if !used_fft {
    for lag = 0; lag < n; lag = lag + 1 {
      let mut acc = 0.0
      let limit = n - lag
      for i = 0; i < limit; i = i + 1 {
        acc += x.unsafe_get(i + lag) * x.unsafe_get(i)
      }
      out.unsafe_set(lag, acc)
    }
  }
  if normalize && out.unsafe_get(0).abs() > 1.0e-30 {
    let inv_r0 = 1.0 / out.unsafe_get(0)
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, out.unsafe_get(i) * inv_r0)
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
  let mut n_fft = @fft.next_pow2(n + m - 1)
  if n_fft < 4 {
    n_fft = 4
  }
  let mh = n_fft >> 1
  let n_bins = mh + 1
  let plan_half = @fft.FftPlan::new(mh)
  let (tw_c, tw_s) = build_rfft_twiddles(n_fft)
  let buf = FixedArray::make(n_fft, 0.0)
  for i = 0; i < n; i = i + 1 {
    buf.unsafe_set(i, observed.unsafe_get(i))
  }
  let fy_re = FixedArray::make(n_bins, 0.0)
  let fy_im = FixedArray::make(n_bins, 0.0)
  let fh_re = FixedArray::make(n_bins, 0.0)
  let fh_im = FixedArray::make(n_bins, 0.0)
  let work_re = FixedArray::make(mh, 0.0)
  let work_im = FixedArray::make(mh, 0.0)
  rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fy_re, fy_im, work_re, work_im)
  for i = 0; i < n_fft; i = i + 1 {
    buf.unsafe_set(i, 0.0)
  }
  // Center PSF around index 0 (wrap negative lags to end of FFT buffer)
  let half = m / 2
  for i = 0; i < m; i = i + 1 {
    let idx = (i - half + n_fft) % n_fft
    buf.unsafe_set(idx, psf.unsafe_get(i))
  }
  rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fh_re, fh_im, work_re, work_im)
  for k = 0; k < n_bins; k = k + 1 {
    let hkr = fh_re.unsafe_get(k)
    let hki = fh_im.unsafe_get(k)
    let denom = hkr * hkr + hki * hki + noise_to_signal
    if denom <= 1.0e-30 {
      fy_re.unsafe_set(k, 0.0)
      fy_im.unsafe_set(k, 0.0)
    } else {
      let ykr = fy_re.unsafe_get(k)
      let yki = fy_im.unsafe_get(k)
      let inv_d = 1.0 / denom
      // fy * conj(fh) = (ykr + i yki)*(hkr - i hki) = (ykr*hkr + yki*hki) + i*(yki*hkr - ykr*hki)
      fy_re.unsafe_set(k, (ykr * hkr + yki * hki) * inv_d)
      fy_im.unsafe_set(k, (yki * hkr - ykr * hki) * inv_d)
    }
  }
  irfft_pow2_split(plan_half, tw_c, tw_s, fy_re, fy_im, n_fft, buf, work_re, work_im)
  Array::makei(n, fn(i) { buf.unsafe_get(i) })
}

///|
/// Iterative non-negative Richardson-Lucy deconvolution.
/// Precomputes `H_hat` and `H_flip_hat` once via `FftPlan` for medium/large PSFs and
/// reuses all scratch buffers in-place with zero per-iteration allocations.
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
  let mut psf_sum = 0.0
  for v in psf {
    psf_sum += v
  }
  if psf_sum <= 0.0 {
    raise @numeric.InvalidInput("deconvolve_richardson_lucy: PSF sum must be positive")
  }
  let inv_psf = 1.0 / psf_sum
  let obs_pos = FixedArray::make(n, 0.0)
  let mut mean = 0.0
  for i = 0; i < n; i = i + 1 {
    let v = @cmp.maximum(0.0, observed.unsafe_get(i))
    obs_pos.unsafe_set(i, v)
    mean += v
  }
  mean = @cmp.maximum(1.0e-12, mean / n.to_double())
  let est = FixedArray::make(n, mean)
  let start = (m - 1) / 2
  if m >= 16 {
    let mut n_fft = @fft.next_pow2(n + m - 1)
    if n_fft < 4 {
      n_fft = 4
    }
    let mh = n_fft >> 1
    let n_bins = mh + 1
    let plan_half = @fft.FftPlan::new(mh)
    let (tw_c, tw_s) = build_rfft_twiddles(n_fft)
    let buf = FixedArray::make(n_fft, 0.0)
    let h_re = FixedArray::make(n_bins, 0.0)
    let h_im = FixedArray::make(n_bins, 0.0)
    let hf_re = FixedArray::make(n_bins, 0.0)
    let hf_im = FixedArray::make(n_bins, 0.0)
    let f_re = FixedArray::make(n_bins, 0.0)
    let f_im = FixedArray::make(n_bins, 0.0)
    let work_re = FixedArray::make(mh, 0.0)
    let work_im = FixedArray::make(mh, 0.0)
    // Precompute H_hat once
    for i = 0; i < m; i = i + 1 {
      buf.unsafe_set(i, psf.unsafe_get(i) * inv_psf)
    }
    rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, h_re, h_im, work_re, work_im)
    // Precompute H_flip_hat once
    for i = 0; i < m; i = i + 1 {
      buf.unsafe_set(i, psf.unsafe_get(m - 1 - i) * inv_psf)
    }
    rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, hf_re, hf_im, work_re, work_im)
    for _it = 0; _it < iterations; _it = _it + 1 {
      // blurred = convolve(est, h, Same)
      for i = 0; i < n; i = i + 1 {
        buf.unsafe_set(i, est.unsafe_get(i))
      }
      for i = n; i < n_fft; i = i + 1 {
        buf.unsafe_set(i, 0.0)
      }
      rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, f_re, f_im, work_re, work_im)
      for k = 0; k < n_bins; k = k + 1 {
        let fr = f_re.unsafe_get(k)
        let fi = f_im.unsafe_get(k)
        let hr = h_re.unsafe_get(k)
        let hi = h_im.unsafe_get(k)
        f_re.unsafe_set(k, fr * hr - fi * hi)
        f_im.unsafe_set(k, fr * hi + fi * hr)
      }
      irfft_pow2_split(plan_half, tw_c, tw_s, f_re, f_im, n_fft, buf, work_re, work_im)
      // ratio = obs_pos / blurred (in-place into buf[0..n-1], zero [n..n_fft-1])
      for i = 0; i < n; i = i + 1 {
        let bl = buf.unsafe_get(start + i)
        buf.unsafe_set(i, if bl > 1.0e-15 { obs_pos.unsafe_get(i) / bl } else { 0.0 })
      }
      for i = n; i < n_fft; i = i + 1 {
        buf.unsafe_set(i, 0.0)
      }
      // corr = convolve(ratio, h_flip, Same)
      rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, f_re, f_im, work_re, work_im)
      for k = 0; k < n_bins; k = k + 1 {
        let fr = f_re.unsafe_get(k)
        let fi = f_im.unsafe_get(k)
        let hr = hf_re.unsafe_get(k)
        let hi = hf_im.unsafe_get(k)
        f_re.unsafe_set(k, fr * hr - fi * hi)
        f_im.unsafe_set(k, fr * hi + fi * hr)
      }
      irfft_pow2_split(plan_half, tw_c, tw_s, f_re, f_im, n_fft, buf, work_re, work_im)
      for i = 0; i < n; i = i + 1 {
        est.unsafe_set(i, @cmp.maximum(0.0, est.unsafe_get(i) * buf.unsafe_get(start + i)))
      }
    }
  } else {
    let h = FixedArray::makei(m, fn(i) { psf.unsafe_get(i) * inv_psf })
    let h_flip = FixedArray::makei(m, fn(i) { h.unsafe_get(m - 1 - i) })
    let full_len = n + m - 1
    let full = FixedArray::make(full_len, 0.0)
    let ratio = FixedArray::make(n, 0.0)
    for _it = 0; _it < iterations; _it = _it + 1 {
      for i = 0; i < full_len; i = i + 1 {
        full.unsafe_set(i, 0.0)
      }
      for i = 0; i < n; i = i + 1 {
        let ei = est.unsafe_get(i)
        for j = 0; j < m; j = j + 1 {
          full.unsafe_set(i + j, full.unsafe_get(i + j) + ei * h.unsafe_get(j))
        }
      }
      for i = 0; i < n; i = i + 1 {
        let bl = full.unsafe_get(start + i)
        ratio.unsafe_set(i, if bl > 1.0e-15 { obs_pos.unsafe_get(i) / bl } else { 0.0 })
      }
      for i = 0; i < full_len; i = i + 1 {
        full.unsafe_set(i, 0.0)
      }
      for i = 0; i < n; i = i + 1 {
        let ri = ratio.unsafe_get(i)
        for j = 0; j < m; j = j + 1 {
          full.unsafe_set(
            i + j,
            full.unsafe_get(i + j) + ri * h_flip.unsafe_get(j),
          )
        }
      }
      for i = 0; i < n; i = i + 1 {
        est.unsafe_set(
          i,
          @cmp.maximum(0.0, est.unsafe_get(i) * full.unsafe_get(start + i)),
        )
      }
    }
  }
  Array::makei(n, fn(i) { est.unsafe_get(i) })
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
  let inv_a0 = 1.0 / a0
  let bn = FixedArray::makei(n_filt, fn(i) {
    if i < b.length() { b.unsafe_get(i) * inv_a0 } else { 0.0 }
  })
  let an = FixedArray::makei(n_filt, fn(i) {
    if i < a.length() { a.unsafe_get(i) * inv_a0 } else { 0.0 }
  })
  let z = FixedArray::make(n_filt, 0.0)
  let bn0 = bn.unsafe_get(0)
  let nx = x.length()
  let y = Array::make(nx, 0.0)
  if n_filt == 1 {
    for n = 0; n < nx; n = n + 1 {
      y.unsafe_set(n, bn0 * x.unsafe_get(n))
    }
    return y
  }
  for n = 0; n < nx; n = n + 1 {
    let xn = x.unsafe_get(n)
    let yn = bn0 * xn + z.unsafe_get(0)
    y.unsafe_set(n, yn)
    for k = 1; k < n_filt; k = k + 1 {
      z.unsafe_set(
        k - 1,
        bn.unsafe_get(k) * xn + z.unsafe_get(k) - an.unsafe_get(k) * yn,
      )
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
  let warped = 2.0 * @math.tan(0.5 * @numeric.PI * cutoff)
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
    let sk = @complex.Complex::from_real(warped) / pk
    let two = @complex.Complex::from_real(2.0)
    let zk = (two + sk) / (two - sk)
    den = poly_mul_linear(den, zk)
    num = poly_mul_linear(num, plus_one)
  }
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
/// Reuses a single `FftPlan` + split `FixedArray` scratch with zero Complex boxing on power-of-2 segments.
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
  let inv_seg = 1.0 / seg_len.to_double()
  if seg_len >= 4 && is_pow2_sig(seg_len) {
    let m = seg_len >> 1
    let half_m = m >> 1
    let plan_half = @fft.FftPlan::new(m)
    let (tw_c, tw_s) = build_rfft_twiddles(seg_len)
    let work_re = FixedArray::make(m, 0.0)
    let work_im = FixedArray::make(m, 0.0)
    while start + seg_len <= n {
      let mut mean = 0.0
      for i = 0; i < seg_len; i = i + 1 {
        mean += x.unsafe_get(start + i)
      }
      mean *= inv_seg
      for k = 0; k < m; k = k + 1 {
        let i0 = 2 * k
        let i1 = i0 + 1
        work_re.unsafe_set(k, (x.unsafe_get(start + i0) - mean) * win.unsafe_get(i0))
        work_im.unsafe_set(k, (x.unsafe_get(start + i1) - mean) * win.unsafe_get(i1))
      }
      plan_half.transform_split_in_place(work_re, work_im, inverse=false)
      let z0r = work_re.unsafe_get(0)
      let z0i = work_im.unsafe_get(0)
      let dc = z0r + z0i
      let nyq = z0r - z0i
      psd.unsafe_set(0, psd.unsafe_get(0) + dc * dc)
      psd.unsafe_set(m, psd.unsafe_get(m) + nyq * nyq)
      for k = 1; k < half_m; k = k + 1 {
        let mk = m - k
        let zkr = work_re.unsafe_get(k)
        let zki = work_im.unsafe_get(k)
        let zmr = work_re.unsafe_get(mk)
        let zmi = work_im.unsafe_get(mk)
        let er = 0.5 * (zkr + zmr)
        let ei = 0.5 * (zki - zmi)
        let or_ = 0.5 * (zki + zmi)
        let oi = 0.5 * (zmr - zkr)
        let wr = tw_c.unsafe_get(k)
        let wi = tw_s.unsafe_get(k)
        let wor = wr * or_ - wi * oi
        let woi = wr * oi + wi * or_
        let rk = er + wor
        let ik = ei + woi
        let rmk = er - wor
        let imk = -(ei - woi)
        psd.unsafe_set(k, psd.unsafe_get(k) + rk * rk + ik * ik)
        psd.unsafe_set(mk, psd.unsafe_get(mk) + rmk * rmk + imk * imk)
      }
      let q_r = work_re.unsafe_get(half_m)
      let q_i = work_im.unsafe_get(half_m)
      psd.unsafe_set(half_m, psd.unsafe_get(half_m) + q_r * q_r + q_i * q_i)
      n_segs += 1
      start += step
    }
  } else {
    let seg = Array::make(seg_len, 0.0)
    while start + seg_len <= n {
      let mut mean = 0.0
      for i = 0; i < seg_len; i = i + 1 {
        mean += x.unsafe_get(start + i)
      }
      mean *= inv_seg
      for i = 0; i < seg_len; i = i + 1 {
        seg.unsafe_set(i, (x.unsafe_get(start + i) - mean) * win.unsafe_get(i))
      }
      let spec = @fft.rfft(seg)
      for k = 0; k < n_bins; k = k + 1 {
        let z = spec.unsafe_get(k)
        psd.unsafe_set(k, psd.unsafe_get(k) + z.re * z.re + z.im * z.im)
      }
      n_segs += 1
      start += step
    }
  }
  let scale = 1.0 / (fs * win_pow * n_segs.to_double())
  for k = 0; k < n_bins; k = k + 1 {
    let factor = if k == 0 || (seg_len % 2 == 0 && k == n_bins - 1) {
      1.0
    } else {
      2.0
    }
    psd.unsafe_set(k, psd.unsafe_get(k) * scale * factor)
  }
  let freqs = @fft.rfft_freq(seg_len, d=1.0 / fs)
  (freqs, psd)
}

///|
/// Short-Time Fourier Transform (STFT) with Hann window.
/// Returns a time-frame array where each frame is the `rfft` spectrum of length `nperseg/2 + 1`.
/// Reuses a single `FftPlan` + split `FixedArray` scratch across all frames on power-of-2 segments.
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
  if seg_len >= 4 && is_pow2_sig(seg_len) {
    let m = seg_len >> 1
    let half_m = m >> 1
    let plan_half = @fft.FftPlan::new(m)
    let (tw_c, tw_s) = build_rfft_twiddles(seg_len)
    let work_re = FixedArray::make(m, 0.0)
    let work_im = FixedArray::make(m, 0.0)
    while start + seg_len <= n {
      for k = 0; k < m; k = k + 1 {
        let i0 = 2 * k
        let i1 = i0 + 1
        work_re.unsafe_set(k, x.unsafe_get(start + i0) * win.unsafe_get(i0))
        work_im.unsafe_set(k, x.unsafe_get(start + i1) * win.unsafe_get(i1))
      }
      plan_half.transform_split_in_place(work_re, work_im, inverse=false)
      let frame = Array::make(m + 1, @complex.Complex::zero())
      let z0r = work_re.unsafe_get(0)
      let z0i = work_im.unsafe_get(0)
      frame.unsafe_set(0, @complex.Complex::from_real(z0r + z0i))
      frame.unsafe_set(m, @complex.Complex::from_real(z0r - z0i))
      for k = 1; k < half_m; k = k + 1 {
        let mk = m - k
        let zkr = work_re.unsafe_get(k)
        let zki = work_im.unsafe_get(k)
        let zmr = work_re.unsafe_get(mk)
        let zmi = work_im.unsafe_get(mk)
        let er = 0.5 * (zkr + zmr)
        let ei = 0.5 * (zki - zmi)
        let or_ = 0.5 * (zki + zmi)
        let oi = 0.5 * (zmr - zkr)
        let wr = tw_c.unsafe_get(k)
        let wi = tw_s.unsafe_get(k)
        let wor = wr * or_ - wi * oi
        let woi = wr * oi + wi * or_
        frame.unsafe_set(k, @complex.Complex::new(er + wor, ei + woi))
        frame.unsafe_set(mk, @complex.Complex::new(er - wor, -(ei - woi)))
      }
      frame.unsafe_set(
        half_m,
        @complex.Complex::new(work_re.unsafe_get(half_m), -work_im.unsafe_get(half_m)),
      )
      frames.push(frame)
      start += step
    }
  } else {
    let seg = Array::make(seg_len, 0.0)
    while start + seg_len <= n {
      for i = 0; i < seg_len; i = i + 1 {
        seg.unsafe_set(i, x.unsafe_get(start + i) * win.unsafe_get(i))
      }
      frames.push(@fft.rfft(seg))
      start += step
    }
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
    num = poly_mul_linear(num, @complex.Complex::one())
    num = poly_mul_linear(num, @complex.Complex::from_real(-1.0))
  }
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
/// Zero-pads `x` once, computes `rfft(x)` once with `FftPlan`, and performs O(S * N log N)
/// frequency-domain convolution reusing split `FixedArray` buffers (exact match to time-domain `Same` convolution).
pub fn cwt_morlet(
  x : Array[Double],
  widths : Array[Double],
  w0? : Double = 5.0,
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  for a in widths {
    if a <= 0.0 {
      raise @numeric.InvalidInput("cwt_morlet: width must be positive")
    }
  }
  let n = x.length()
  if n == 0 {
    return Array::makei(widths.length(), fn(_) { [] })
  }
  let pi_neg025 = @math.pow(@numeric.PI, -0.25)
  let out : Array[Array[@complex.Complex]] = []
  let mut n_fft = @fft.next_pow2(2 * n - 1)
  if n_fft < 4 {
    n_fft = 4
  }
  let mut has_fft = false
  let mut plan_n_opt : @fft.FftPlan? = None
  let mut x_re = FixedArray::make(0, 0.0)
  let mut x_im = FixedArray::make(0, 0.0)
  let mut w_re = FixedArray::make(0, 0.0)
  let mut w_im = FixedArray::make(0, 0.0)
  for a in widths {
    let m = @cmp.minimum(n, @cmp.maximum(3, (10.0 * a).to_int() | 1))
    let mid = 0.5 * (m - 1).to_double()
    let norm = pi_neg025 / a.sqrt()
    let inv_a = 1.0 / a
    let start = (m - 1) / 2
    if m < 48 || n < 64 {
      let wr = FixedArray::make(m, 0.0)
      let wi = FixedArray::make(m, 0.0)
      for i = 0; i < m; i = i + 1 {
        let t = (i.to_double() - mid) * inv_a
        let env = norm * @math.exp(-0.5 * t * t)
        wr.unsafe_set(i, env * @math.cos(w0 * t))
        wi.unsafe_set(i, -env * @math.sin(w0 * t))
      }
      let full_len = n + m - 1
      let cr = FixedArray::make(full_len, 0.0)
      let ci = FixedArray::make(full_len, 0.0)
      for i = 0; i < n; i = i + 1 {
        let xi = x.unsafe_get(i)
        for j = 0; j < m; j = j + 1 {
          cr.unsafe_set(i + j, cr.unsafe_get(i + j) + xi * wr.unsafe_get(j))
          ci.unsafe_set(i + j, ci.unsafe_get(i + j) + xi * wi.unsafe_get(j))
        }
      }
      out.push(
        Array::makei(n, fn(i) {
          @complex.Complex::new(cr.unsafe_get(start + i), ci.unsafe_get(start + i))
        }),
      )
    } else {
      if !has_fft {
        let plan_n = @fft.FftPlan::new(n_fft)
        let mh = n_fft >> 1
        let n_bins = mh + 1
        let plan_half = @fft.FftPlan::new(mh)
        let (tw_c, tw_s) = build_rfft_twiddles(n_fft)
        let x_pad = FixedArray::make(n_fft, 0.0)
        for i = 0; i < n; i = i + 1 {
          x_pad.unsafe_set(i, x.unsafe_get(i))
        }
        x_re = FixedArray::make(n_fft, 0.0)
        x_im = FixedArray::make(n_fft, 0.0)
        let tmp_re = FixedArray::make(mh, 0.0)
        let tmp_im = FixedArray::make(mh, 0.0)
        rfft_pow2_split(plan_half, tw_c, tw_s, x_pad, n_fft, x_re, x_im, tmp_re, tmp_im)
        // Mirror Hermitian symmetry into upper half [n_bins .. n_fft - 1]
        for k = 1; k < n_bins - 1; k = k + 1 {
          x_re.unsafe_set(n_fft - k, x_re.unsafe_get(k))
          x_im.unsafe_set(n_fft - k, -x_im.unsafe_get(k))
        }
        w_re = FixedArray::make(n_fft, 0.0)
        w_im = FixedArray::make(n_fft, 0.0)
        plan_n_opt = Some(plan_n)
        has_fft = true
      }
      let plan_n = match plan_n_opt {
        Some(p) => p
        None => abort("unreachable")
      }
      for i = 0; i < m; i = i + 1 {
        let t = (i.to_double() - mid) * inv_a
        let env = norm * @math.exp(-0.5 * t * t)
        w_re.unsafe_set(i, env * @math.cos(w0 * t))
        w_im.unsafe_set(i, -env * @math.sin(w0 * t))
      }
      for i = m; i < n_fft; i = i + 1 {
        w_re.unsafe_set(i, 0.0)
        w_im.unsafe_set(i, 0.0)
      }
      plan_n.transform_split_in_place(w_re, w_im, inverse=false)
      for k = 0; k < n_fft; k = k + 1 {
        let xr = x_re.unsafe_get(k)
        let xi = x_im.unsafe_get(k)
        let wr = w_re.unsafe_get(k)
        let wi = w_im.unsafe_get(k)
        w_re.unsafe_set(k, xr * wr - xi * wi)
        w_im.unsafe_set(k, xr * wi + xi * wr)
      }
      plan_n.transform_split_in_place(w_re, w_im, inverse=true)
      out.push(
        Array::makei(n, fn(i) {
          @complex.Complex::new(w_re.unsafe_get(start + i), w_im.unsafe_get(start + i))
        }),
      )
    }
  }
  out
}

///|
/// Continuous Wavelet Transform (CWT) using the Ricker (Mexican hat) wavelet across `widths`.
/// Zero-pads `x` once, computes `rfft(x)` once with `FftPlan`, and performs O(S * N log N)
/// frequency-domain convolution reusing split `FixedArray` buffers (exact match to time-domain `Same` convolution).
pub fn cwt_ricker(
  x : Array[Double],
  widths : Array[Double],
) -> Array[Array[Double]] raise @numeric.NumericError {
  for a in widths {
    if a <= 0.0 {
      raise @numeric.InvalidInput("cwt_ricker: width must be positive")
    }
  }
  let n = x.length()
  if n == 0 {
    return Array::makei(widths.length(), fn(_) { [] })
  }
  let pi_pos025 = @math.pow(@numeric.PI, 0.25)
  let out : Array[Array[Double]] = []
  let mut n_fft = @fft.next_pow2(2 * n - 1)
  if n_fft < 4 {
    n_fft = 4
  }
  let mh = n_fft >> 1
  let n_bins = mh + 1
  let mut has_fft = false
  let mut plan_half_opt : @fft.FftPlan? = None
  let mut tw_c = FixedArray::make(0, 0.0)
  let mut tw_s = FixedArray::make(0, 0.0)
  let mut x_re = FixedArray::make(0, 0.0)
  let mut x_im = FixedArray::make(0, 0.0)
  let mut w_buf = FixedArray::make(0, 0.0)
  let mut w_re = FixedArray::make(0, 0.0)
  let mut w_im = FixedArray::make(0, 0.0)
  let mut work_re = FixedArray::make(0, 0.0)
  let mut work_im = FixedArray::make(0, 0.0)
  for a in widths {
    let m = @cmp.minimum(n, @cmp.maximum(3, (10.0 * a).to_int() | 1))
    let mid = 0.5 * (m - 1).to_double()
    let norm = 2.0 / ((3.0 * a).sqrt() * pi_pos025)
    let inv_a = 1.0 / a
    let start = (m - 1) / 2
    if m < 48 || n < 64 {
      let w = FixedArray::make(m, 0.0)
      for i = 0; i < m; i = i + 1 {
        let t = (i.to_double() - mid) * inv_a
        let t2 = t * t
        w.unsafe_set(i, norm * (1.0 - t2) * @math.exp(-0.5 * t2))
      }
      let full_len = n + m - 1
      let full = FixedArray::make(full_len, 0.0)
      for i = 0; i < n; i = i + 1 {
        let xi = x.unsafe_get(i)
        for j = 0; j < m; j = j + 1 {
          full.unsafe_set(i + j, full.unsafe_get(i + j) + xi * w.unsafe_get(j))
        }
      }
      out.push(Array::makei(n, fn(i) { full.unsafe_get(start + i) }))
    } else {
      if !has_fft {
        let plan_half = @fft.FftPlan::new(mh)
        let (tc, ts) = build_rfft_twiddles(n_fft)
        tw_c = tc
        tw_s = ts
        w_buf = FixedArray::make(n_fft, 0.0)
        for i = 0; i < n; i = i + 1 {
          w_buf.unsafe_set(i, x.unsafe_get(i))
        }
        x_re = FixedArray::make(n_bins, 0.0)
        x_im = FixedArray::make(n_bins, 0.0)
        w_re = FixedArray::make(n_bins, 0.0)
        w_im = FixedArray::make(n_bins, 0.0)
        work_re = FixedArray::make(mh, 0.0)
        work_im = FixedArray::make(mh, 0.0)
        rfft_pow2_split(plan_half, tw_c, tw_s, w_buf, n_fft, x_re, x_im, work_re, work_im)
        plan_half_opt = Some(plan_half)
        has_fft = true
      }
      let plan_half = match plan_half_opt {
        Some(p) => p
        None => abort("unreachable")
      }
      for i = 0; i < m; i = i + 1 {
        let t = (i.to_double() - mid) * inv_a
        let t2 = t * t
        w_buf.unsafe_set(i, norm * (1.0 - t2) * @math.exp(-0.5 * t2))
      }
      for i = m; i < n_fft; i = i + 1 {
        w_buf.unsafe_set(i, 0.0)
      }
      rfft_pow2_split(plan_half, tw_c, tw_s, w_buf, n_fft, w_re, w_im, work_re, work_im)
      for k = 0; k < n_bins; k = k + 1 {
        let xr = x_re.unsafe_get(k)
        let xi = x_im.unsafe_get(k)
        let wr = w_re.unsafe_get(k)
        let wi = w_im.unsafe_get(k)
        w_re.unsafe_set(k, xr * wr - xi * wi)
        w_im.unsafe_set(k, xr * wi + xi * wr)
      }
      irfft_pow2_split(plan_half, tw_c, tw_s, w_re, w_im, n_fft, w_buf, work_re, work_im)
      out.push(Array::makei(n, fn(i) { w_buf.unsafe_get(start + i) }))
    }
  }
  out
}
