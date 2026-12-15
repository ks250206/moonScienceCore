///|
/// Advanced 1D spectral analysis for non-uniformly sampled data:
/// - Lomb–Scargle periodogram (Townsend 2010 / Scargle 1982, matching `scipy.signal.lombscargle`)
/// - 1D Non-Uniform FFT Type 1 & Type 2 (Greengard–Lee / FINUFFT Gaussian-kernel oversampled gridding)

///|
/// Computes the Lomb–Scargle periodogram for unevenly sampled data `(t, y)` at the
/// requested `angular_freqs` (`w = 2 * pi * f`), following the exact Townsend (2010) /
/// Scargle (1982) formulation matching `scipy.signal.lombscargle`.
///
/// - `precenter`: when `true` (default), subtracts the sample mean of `y` before computing power.
/// - `normalize`: when `true`, divides power by `0.5 * sum(y_adj^2)` so a pure sinusoid reaches `1.0`.
pub fn lomb_scargle(
  t : Array[Double],
  y : Array[Double],
  angular_freqs : Array[Double],
  precenter? : Bool = true,
  normalize? : Bool = false,
) -> Array[Double] raise @numeric.NumericError {
  let n = t.length()
  if n != y.length() {
    raise @numeric.InvalidDimension(
      "signal::lomb_scargle: t and y must have the same length",
    )
  }
  if n < 2 {
    raise @numeric.InvalidInput(
      "signal::lomb_scargle: at least 2 data points are required",
    )
  }
  let n_freqs = angular_freqs.length()
  if n_freqs == 0 {
    raise @numeric.InvalidInput(
      "signal::lomb_scargle: angular_freqs must be non-empty",
    )
  }
  let n_d = n.to_double()
  let mut mean_y = 0.0
  if precenter {
    let mut sum_y = 0.0
    for i = 0; i < n; i = i + 1 {
      sum_y += y[i]
    }
    mean_y = sum_y / n_d
  }
  let yc = FixedArray::make(n, 0.0)
  let mut yy = 0.0
  for i = 0; i < n; i = i + 1 {
    let v = y[i] - mean_y
    yc.unsafe_set(i, v)
    yy += v * v
  }
  let norm_scale = if normalize {
    if yy > 0.0 {
      2.0 / yy
    } else {
      0.0
    }
  } else {
    1.0
  }
  let out = Array::make(n_freqs, 0.0)
  let eps_denom = 1.0e-30 * n_d
  let cancel_thresh = 1.0e-12 * n_d
  for k = 0; k < n_freqs; k = k + 1 {
    let w = angular_freqs[k]
    if w == 0.0 {
      let mut sum_yc = 0.0
      for i = 0; i < n; i = i + 1 {
        sum_yc += yc.unsafe_get(i)
      }
      let p0 = 0.5 * (sum_yc * sum_yc) / n_d
      out.unsafe_set(k, p0 * norm_scale)
      continue
    }
    let mut xc = 0.0
    let mut xs = 0.0
    let mut cc = 0.0
    let mut ss = 0.0
    let mut cs = 0.0
    for i = 0; i < n; i = i + 1 {
      let wt = w * t[i]
      let c = @math.cos(wt)
      let s = @math.sin(wt)
      let yi = yc.unsafe_get(i)
      xc += yi * c
      xs += yi * s
      cc += c * c
      ss += s * s
      cs += c * s
    }
    let w_tau = 0.5 * @math.atan2(2.0 * cs, cc - ss)
    let c_tau = @math.cos(w_tau)
    let s_tau = @math.sin(w_tau)
    let mut yc_tau = xc * c_tau + xs * s_tau
    let mut ys_tau = xs * c_tau - xc * s_tau
    let mut cc_tau = cc * c_tau * c_tau +
      2.0 * cs * c_tau * s_tau +
      ss * s_tau * s_tau
    let mut ss_tau = ss * c_tau * c_tau -
      2.0 * cs * c_tau * s_tau +
      cc * s_tau * s_tau
    // Fallback to direct shifted trig sums only in near-singular / severe-cancellation cases
    if cc_tau < cancel_thresh || ss_tau < cancel_thresh {
      yc_tau = 0.0
      ys_tau = 0.0
      cc_tau = 0.0
      ss_tau = 0.0
      for i = 0; i < n; i = i + 1 {
        let phase = w * t[i] - w_tau
        let c = @math.cos(phase)
        let s = @math.sin(phase)
        let yi = yc.unsafe_get(i)
        yc_tau += yi * c
        ys_tau += yi * s
        cc_tau += c * c
        ss_tau += s * s
      }
    }
    let mut p = 0.0
    if cc_tau > eps_denom {
      p += yc_tau * yc_tau / cc_tau
    }
    if ss_tau > eps_denom {
      p += ys_tau * ys_tau / ss_tau
    }
    out.unsafe_set(k, 0.5 * p * norm_scale)
  }
  out
}

///|
/// Computes Greengard–Lee oversampled Gaussian kernel parameters `(nf, m_sp, a)`
/// for oversampling factor `R = 2` and target relative accuracy `eps`.
fn nufft1d_params(
  n_modes : Int,
  eps : Double,
) -> (Int, Int, Double) raise @numeric.NumericError {
  if n_modes <= 0 {
    raise @numeric.InvalidInput(
      "signal::nufft1d: n_modes must be positive",
    )
  }
  if !(eps > 0.0 && eps < 1.0) {
    raise @numeric.InvalidInput(
      "signal::nufft1d: eps must be strictly between 0 and 1",
    )
  }
  let mut b = -@math.ln(eps) + 3.0
  if b < 6.0 {
    b = 6.0
  }
  if b > 36.0 {
    b = 36.0
  }
  let a = 2.0 * b
  let m_sp = (0.48 * b).ceil().to_int() + 1
  let min_from_modes = 2 * n_modes
  let min_from_spread = 4 * m_sp + 4
  let min_nf = if min_from_modes > min_from_spread {
    min_from_modes
  } else {
    min_from_spread
  }
  let mut nf = @fft.next_pow2(min_nf)
  if nf < 16 {
    nf = 16
  }
  (nf, m_sp, a)
}

///|
/// 1D Type 1 Non-Uniform Fast Fourier Transform (non-uniform sources to uniform modes).
///
/// Computes:
/// `f[idx] = sum_{j=0}^{M-1} c[j] * exp(i * sign * k * x[j])`
/// for `idx = 0 .. n_modes - 1`, where `k = idx - floor(n_modes / 2)` spans
/// `-floor(n_modes / 2) .. floor((n_modes - 1) / 2)` (standard FINUFFT ordering).
///
/// Uses Greengard–Lee oversampled Gaussian gridding (`R >= 2`), split-buffer FFT,
/// and exact Fourier Gaussian deconvolution.
pub fn nufft1d_type1(
  x : Array[Double],
  c_re : Array[Double],
  c_im : Array[Double],
  n_modes : Int,
  sign? : Int = -1,
  eps? : Double = 1.0e-12,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let m_pts = x.length()
  if m_pts != c_re.length() || m_pts != c_im.length() {
    raise @numeric.InvalidDimension(
      "signal::nufft1d_type1: x, c_re, and c_im must have equal length",
    )
  }
  if sign != 1 && sign != -1 {
    raise @numeric.InvalidInput(
      "signal::nufft1d_type1: sign must be +1 or -1",
    )
  }
  let (nf, m_sp, a) = nufft1d_params(n_modes, eps)
  if m_pts == 0 {
    return (Array::make(n_modes, 0.0), Array::make(n_modes, 0.0))
  }
  let nf_d = nf.to_double()
  let mask = nf - 1
  let inv_tau_2pi = 1.0 / @numeric.TAU
  let c_g = @numeric.PI * @numeric.PI / a
  let e2 = FixedArray::make(m_sp + 1, 1.0)
  for l = 1; l <= m_sp; l = l + 1 {
    let ld = l.to_double()
    e2.unsafe_set(l, @math.exp(-c_g * ld * ld))
  }
  let grid_re = FixedArray::make(nf, 0.0)
  let grid_im = FixedArray::make(nf, 0.0)
  for j = 0; j < m_pts; j = j + 1 {
    let cr = c_re[j]
    let ci = c_im[j]
    let t_turns = x[j] * inv_tau_2pi
    let frac = t_turns - t_turns.floor()
    let s = frac * nf_d
    let m0 = (s + 0.5).floor().to_int()
    let diff = s - m0.to_double()
    let e1 = @math.exp(-c_g * diff * diff)
    let e3 = @math.exp(2.0 * c_g * diff)
    let e3_inv = 1.0 / e3
    // l = 0
    let idx0 = (m0 + nf) & mask
    grid_re.unsafe_set(idx0, grid_re.unsafe_get(idx0) + cr * e1)
    grid_im.unsafe_set(idx0, grid_im.unsafe_get(idx0) + ci * e1)
    // l = +1..m_sp and -1..-m_sp using fast Greengard–Lee recurrence
    let mut pow_p = e1
    let mut pow_m = e1
    for l = 1; l <= m_sp; l = l + 1 {
      pow_p = pow_p * e3
      pow_m = pow_m * e3_inv
      let e2l = e2.unsafe_get(l)
      let wp = pow_p * e2l
      let wm = pow_m * e2l
      let idx_p = (m0 + l + nf) & mask
      grid_re.unsafe_set(idx_p, grid_re.unsafe_get(idx_p) + cr * wp)
      grid_im.unsafe_set(idx_p, grid_im.unsafe_get(idx_p) + ci * wp)
      let idx_m = (m0 - l + nf) & mask
      grid_re.unsafe_set(idx_m, grid_re.unsafe_get(idx_m) + cr * wm)
      grid_im.unsafe_set(idx_m, grid_im.unsafe_get(idx_m) + ci * wm)
    }
  }
  let (spec_re, spec_im) = if sign == -1 {
    @fft.fft_split(grid_re, grid_im)
  } else {
    @fft.ifft_split(grid_re, grid_im)
  }
  let base_scale = if sign == -1 {
    (@numeric.PI / a).sqrt()
  } else {
    nf_d * (@numeric.PI / a).sqrt()
  }
  let tau = a / (nf_d * nf_d)
  let half = n_modes / 2
  let out_re = Array::make(n_modes, 0.0)
  let out_im = Array::make(n_modes, 0.0)
  for idx = 0; idx < n_modes; idx = idx + 1 {
    let k = idx - half
    let kd = k.to_double()
    let deconv = base_scale * @math.exp(kd * kd * tau)
    let k_mod = (k + nf) & mask
    out_re.unsafe_set(idx, spec_re.unsafe_get(k_mod) * deconv)
    out_im.unsafe_set(idx, spec_im.unsafe_get(k_mod) * deconv)
  }
  (out_re, out_im)
}

///|
/// 1D Type 2 Non-Uniform Fast Fourier Transform (uniform modes to non-uniform targets).
///
/// Computes:
/// `c[j] = sum_{k=-floor(N/2)}^{floor((N-1)/2)} f[k + floor(N/2)] * exp(i * sign * k * x[j])`
/// at arbitrary non-uniform target coordinates `x[j]` (periodic modulo `2 * pi`).
pub fn nufft1d_type2(
  x : Array[Double],
  f_re : Array[Double],
  f_im : Array[Double],
  sign? : Int = 1,
  eps? : Double = 1.0e-12,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let n_modes = f_re.length()
  if n_modes != f_im.length() {
    raise @numeric.InvalidDimension(
      "signal::nufft1d_type2: f_re and f_im must have equal length",
    )
  }
  if sign != 1 && sign != -1 {
    raise @numeric.InvalidInput(
      "signal::nufft1d_type2: sign must be +1 or -1",
    )
  }
  let (nf, m_sp, a) = nufft1d_params(n_modes, eps)
  let m_pts = x.length()
  if m_pts == 0 {
    return ([], [])
  }
  let nf_d = nf.to_double()
  let mask = nf - 1
  let half = n_modes / 2
  let tau = a / (nf_d * nf_d)
  let base_scale = if sign == -1 {
    (@numeric.PI / a).sqrt()
  } else {
    nf_d * (@numeric.PI / a).sqrt()
  }
  let spec_re = FixedArray::make(nf, 0.0)
  let spec_im = FixedArray::make(nf, 0.0)
  for idx = 0; idx < n_modes; idx = idx + 1 {
    let k = idx - half
    let kd = k.to_double()
    let deconv = base_scale * @math.exp(kd * kd * tau)
    let k_mod = (k + nf) & mask
    spec_re.unsafe_set(k_mod, f_re[idx] * deconv)
    spec_im.unsafe_set(k_mod, f_im[idx] * deconv)
  }
  let (grid_re, grid_im) = if sign == -1 {
    @fft.fft_split(spec_re, spec_im)
  } else {
    @fft.ifft_split(spec_re, spec_im)
  }
  let inv_tau_2pi = 1.0 / @numeric.TAU
  let c_g = @numeric.PI * @numeric.PI / a
  let e2 = FixedArray::make(m_sp + 1, 1.0)
  for l = 1; l <= m_sp; l = l + 1 {
    let ld = l.to_double()
    e2.unsafe_set(l, @math.exp(-c_g * ld * ld))
  }
  let out_re = Array::make(m_pts, 0.0)
  let out_im = Array::make(m_pts, 0.0)
  for j = 0; j < m_pts; j = j + 1 {
    let t_turns = x[j] * inv_tau_2pi
    let frac = t_turns - t_turns.floor()
    let s = frac * nf_d
    let m0 = (s + 0.5).floor().to_int()
    let diff = s - m0.to_double()
    let e1 = @math.exp(-c_g * diff * diff)
    let e3 = @math.exp(2.0 * c_g * diff)
    let e3_inv = 1.0 / e3
    let idx0 = (m0 + nf) & mask
    let mut acc_re = grid_re.unsafe_get(idx0) * e1
    let mut acc_im = grid_im.unsafe_get(idx0) * e1
    let mut pow_p = e1
    let mut pow_m = e1
    for l = 1; l <= m_sp; l = l + 1 {
      pow_p = pow_p * e3
      pow_m = pow_m * e3_inv
      let e2l = e2.unsafe_get(l)
      let wp = pow_p * e2l
      let wm = pow_m * e2l
      let idx_p = (m0 + l + nf) & mask
      let idx_m = (m0 - l + nf) & mask
      acc_re += grid_re.unsafe_get(idx_p) * wp + grid_re.unsafe_get(idx_m) * wm
      acc_im += grid_im.unsafe_get(idx_p) * wp + grid_im.unsafe_get(idx_m) * wm
    }
    out_re.unsafe_set(j, acc_re)
    out_im.unsafe_set(j, acc_im)
  }
  (out_re, out_im)
}
