///|
/// Extended spectral transforms:
/// - `czt`: Bluestein Chirp Z-Transform (arbitrary zoom/contour spectrum)
/// - `dct` / `idct`: Type-II Discrete Cosine Transform and Type-III inverse (Makhoul length-N real FFT)
/// - `dst` / `idst`: Type-II Discrete Sine Transform and Type-III inverse (Makhoul length-N real FFT)
/// - `hilbert`: Analytic signal via Hilbert transform (`scipy.signal.hilbert` convention)
/// - `rfft2` / `irfft2`: 2D real-to-complex and complex-to-real FFT (`numpy.fft.rfft2` convention)

///|
/// Bluestein Chirp Z-Transform:
/// `X[k] = sum_{n=0}^{N-1} x[n] * a^{-n} * w^{n * k}` for `k = 0 .. m-1`.
/// Defaults match `scipy.signal.czt`: `m = x.length()`, `a = 1`, `w = exp(-2*pi*i / m)`.
pub fn czt(
  x : Array[@complex.Complex],
  m? : Int32,
  w? : @complex.Complex,
  a? : @complex.Complex,
) -> Array[@complex.Complex] raise @numeric.NumericError {
  let n = x.length()
  if n == 0 {
    return []
  }
  let m_out = match m {
    Some(v) =>
      if v <= 0 {
        raise @numeric.InvalidInput("czt: output length m must be > 0")
      } else {
        v
      }
    None => n
  }
  let a_val = match a {
    Some(v) =>
      if v.norm() == 0.0 {
        raise @numeric.InvalidInput("czt: starting point a must be non-zero")
      } else {
        v
      }
    None => @complex.Complex::one()
  }
  let (w_norm, w_theta) = match w {
    Some(v) => {
      let r = v.norm()
      if r == 0.0 {
        raise @numeric.InvalidInput("czt: ratio w must be non-zero")
      }
      (r, v.arg())
    }
    None => (1.0, -@numeric.TAU / m_out.to_double())
  }
  let is_unit_w = (w_norm - 1.0).abs() <= 1.0e-15
  let ln_r = if is_unit_w { 0.0 } else { @math.ln(w_norm) }
  let max_nm = if n > m_out { n } else { m_out }
  // Precompute w^{+0.5 * k^2} and w^{-0.5 * k^2} once (hoisting ln_r and theta)
  let ch_re = FixedArray::make(max_nm, 0.0)
  let ch_im = FixedArray::make(max_nm, 0.0)
  let chi_re = FixedArray::make(max_nm, 0.0)
  let chi_im = FixedArray::make(max_nm, 0.0)
  for k = 0; k < max_nm; k = k + 1 {
    let fk = k.to_double()
    let p = 0.5 * fk * fk
    let ang = w_theta * p
    let c = @math.cos(ang)
    let s = @math.sin(ang)
    if is_unit_w {
      ch_re.unsafe_set(k, c)
      ch_im.unsafe_set(k, s)
      chi_re.unsafe_set(k, c)
      chi_im.unsafe_set(k, -s)
    } else {
      let rp = @math.exp(p * ln_r)
      let inv_rp = 1.0 / rp
      ch_re.unsafe_set(k, rp * c)
      ch_im.unsafe_set(k, rp * s)
      chi_re.unsafe_set(k, inv_rp * c)
      chi_im.unsafe_set(k, -inv_rp * s)
    }
  }
  let l = next_pow2(n + m_out - 1)
  let plan = get_cached_plan(l)
  let br = plan.bitrev
  let y_re = FixedArray::make(l, 0.0)
  let y_im = FixedArray::make(l, 0.0)
  let v_re = FixedArray::make(l, 0.0)
  let v_im = FixedArray::make(l, 0.0)
  // y[idx] = x[idx] * a^{-idx} * w^{idx^2 / 2}, written directly bit-reversed
  let inv_a = @complex.Complex::one() / a_val
  let inv_ar = inv_a.re
  let inv_ai = inv_a.im
  let mut anr = 1.0
  let mut ani = 0.0
  for idx = 0; idx < n; idx = idx + 1 {
    let xi = x.unsafe_get(idx)
    // t = x[idx] * a^{-idx}
    let tr = xi.re * anr - xi.im * ani
    let ti = xi.re * ani + xi.im * anr
    let cr = ch_re.unsafe_get(idx)
    let ci = ch_im.unsafe_get(idx)
    let j = br.unsafe_get(idx)
    y_re.unsafe_set(j, tr * cr - ti * ci)
    y_im.unsafe_set(j, tr * ci + ti * cr)
    let nanr = anr * inv_ar - ani * inv_ai
    ani = anr * inv_ai + ani * inv_ar
    anr = nanr
  }
  // v[k] = w^{-k^2 / 2} for k = 0..m_out-1 and v[L - idx] = w^{-idx^2 / 2} for idx = 1..n-1
  for k = 0; k < m_out; k = k + 1 {
    let j = br.unsafe_get(k)
    v_re.unsafe_set(j, chi_re.unsafe_get(k))
    v_im.unsafe_set(j, chi_im.unsafe_get(k))
  }
  for idx = 1; idx < n; idx = idx + 1 {
    let j = br.unsafe_get(l - idx)
    v_re.unsafe_set(j, chi_re.unsafe_get(idx))
    v_im.unsafe_set(j, chi_im.unsafe_get(idx))
  }
  plan.exec_bitrev_split_fwd(y_re, y_im)
  plan.exec_bitrev_split_fwd(v_re, v_im)
  for i = 0; i < l; i = i + 1 {
    let yr = y_re.unsafe_get(i)
    let yi = y_im.unsafe_get(i)
    let vr = v_re.unsafe_get(i)
    let vi = v_im.unsafe_get(i)
    y_re.unsafe_set(i, yr * vr - yi * vi)
    y_im.unsafe_set(i, yr * vi + yi * vr)
  }
  plan.transform_split_unscaled(y_re, y_im, true)
  let inv_l = 1.0 / l.to_double()
  let out = Array::make(m_out, @complex.Complex::zero())
  for k = 0; k < m_out; k = k + 1 {
    let yr = y_re.unsafe_get(k) * inv_l
    let yi = y_im.unsafe_get(k) * inv_l
    let cr = ch_re.unsafe_get(k)
    let ci = ch_im.unsafe_get(k)
    out.unsafe_set(
      k,
      @complex.Complex::new(yr * cr - yi * ci, yr * ci + yi * cr),
    )
  }
  out
}

///|
/// Core Makhoul length-N DCT-II / DST-II using a single length-N real FFT
/// (which runs an N/2 split complex FFT for even N) and reset-every-64 twiddle recurrence.
fn dct_or_dst_impl(
  x : Array[Double],
  ortho : Bool,
  is_dst : Bool,
) -> Array[Double] {
  let n = x.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return if ortho { [x.unsafe_get(0)] } else { [2.0 * x.unsafe_get(0)] }
  }
  // Makhoul permutation:
  // v[m] = x[2m], v[N - 1 - m] = (+/-) x[2m + 1] (negative sign for DST-II)
  let v = FixedArray::make(n, 0.0)
  let even_cnt = (n + 1) >> 1
  let odd_cnt = n >> 1
  for m = 0; m < even_cnt; m = m + 1 {
    v.unsafe_set(m, x.unsafe_get(2 * m))
  }
  if is_dst {
    for m = 0; m < odd_cnt; m = m + 1 {
      v.unsafe_set(n - 1 - m, -x.unsafe_get(2 * m + 1))
    }
  } else {
    for m = 0; m < odd_cnt; m = m + 1 {
      v.unsafe_set(n - 1 - m, x.unsafe_get(2 * m + 1))
    }
  }
  let half = n / 2 + 1
  let spec_re = FixedArray::make(half, 0.0)
  let spec_im = FixedArray::make(half, 0.0)
  let work_len = if (n & 1) == 0 { n >> 1 } else { n }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  rfft_split_from_fixed(v, n, spec_re, spec_im, work_re, work_im)
  let out = Array::make(n, 0.0)
  let scale0 = if ortho { 2.0 / (4.0 * n.to_double()).sqrt() } else { 2.0 }
  let scalek = if ortho { 2.0 / (2.0 * n.to_double()).sqrt() } else { 2.0 }
  // k = 0
  let c0 = scale0 * spec_re.unsafe_get(0)
  if is_dst {
    out.unsafe_set(n - 1, c0)
  } else {
    out.unsafe_set(0, c0)
  }
  // k = 1 .. (n - 1) / 2 paired with (n - k)
  let ang_step = @numeric.PI / (2 * n).to_double()
  let step_c = @math.cos(ang_step)
  let step_s = @math.sin(ang_step)
  let mut ck = 1.0
  let mut sk = 0.0
  let pair_lim = (n - 1) / 2
  for k = 1; k <= pair_lim; k = k + 1 {
    if (k & 63) == 0 {
      let a = ang_step * k.to_double()
      ck = @math.cos(a)
      sk = @math.sin(a)
    } else {
      let nck = ck * step_c - sk * step_s
      sk = ck * step_s + sk * step_c
      ck = nck
    }
    let vr = spec_re.unsafe_get(k)
    let vi = spec_im.unsafe_get(k)
    let val_k = scalek * (ck * vr + sk * vi)
    let val_nk = scalek * (sk * vr - ck * vi)
    if is_dst {
      out.unsafe_set(n - 1 - k, val_k)
      out.unsafe_set(k - 1, val_nk)
    } else {
      out.unsafe_set(k, val_k)
      out.unsafe_set(n - k, val_nk)
    }
  }
  if (n & 1) == 0 {
    let mid = n >> 1
    let val_mid = scalek * (0.5 * @numeric.SQRT_2) * spec_re.unsafe_get(mid)
    if is_dst {
      out.unsafe_set(n - 1 - mid, val_mid)
    } else {
      out.unsafe_set(mid, val_mid)
    }
  }
  out
}

///|
/// Core Makhoul length-N IDCT-II (DCT-III) / IDST-II (DST-III) using a single length-N inverse real FFT.
fn idct_or_idst_impl(
  y : Array[Double],
  ortho : Bool,
  is_dst : Bool,
) -> Array[Double] {
  let n = y.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return if ortho { [y.unsafe_get(0)] } else { [0.5 * y.unsafe_get(0)] }
  }
  let half = n / 2 + 1
  let spec_re = FixedArray::make(half, 0.0)
  let spec_im = FixedArray::make(half, 0.0)
  let scale0 = if ortho { 0.5 * (4.0 * n.to_double()).sqrt() } else { 0.5 }
  let scalek = if ortho { 0.5 * (2.0 * n.to_double()).sqrt() } else { 0.5 }
  let y0 = if is_dst { y.unsafe_get(n - 1) } else { y.unsafe_get(0) }
  spec_re.unsafe_set(0, scale0 * y0)
  spec_im.unsafe_set(0, 0.0)
  let ang_step = @numeric.PI / (2 * n).to_double()
  let step_c = @math.cos(ang_step)
  let step_s = @math.sin(ang_step)
  let mut ck = 1.0
  let mut sk = 0.0
  let pair_lim = (n - 1) / 2
  for k = 1; k <= pair_lim; k = k + 1 {
    if (k & 63) == 0 {
      let a = ang_step * k.to_double()
      ck = @math.cos(a)
      sk = @math.sin(a)
    } else {
      let nck = ck * step_c - sk * step_s
      sk = ck * step_s + sk * step_c
      ck = nck
    }
    let yk = if is_dst {
      y.unsafe_get(n - 1 - k) * scalek
    } else {
      y.unsafe_get(k) * scalek
    }
    let ynk = if is_dst {
      y.unsafe_get(k - 1) * scalek
    } else {
      y.unsafe_get(n - k) * scalek
    }
    spec_re.unsafe_set(k, ck * yk + sk * ynk)
    spec_im.unsafe_set(k, sk * yk - ck * ynk)
  }
  if (n & 1) == 0 {
    let mid = n >> 1
    let ym = if is_dst { y.unsafe_get(n - 1 - mid) } else { y.unsafe_get(mid) }
    spec_re.unsafe_set(mid, scalek * @numeric.SQRT_2 * ym)
    spec_im.unsafe_set(mid, 0.0)
  }
  let work_len = if (n & 1) == 0 { n >> 1 } else { n }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  let v = FixedArray::make(n, 0.0)
  irfft_split_into_fixed(spec_re, spec_im, half, n, v, work_re, work_im)
  let out = Array::make(n, 0.0)
  let even_cnt = (n + 1) >> 1
  let odd_cnt = n >> 1
  for m = 0; m < even_cnt; m = m + 1 {
    out.unsafe_set(2 * m, v.unsafe_get(m))
  }
  if is_dst {
    for m = 0; m < odd_cnt; m = m + 1 {
      out.unsafe_set(2 * m + 1, -v.unsafe_get(n - 1 - m))
    }
  } else {
    for m = 0; m < odd_cnt; m = m + 1 {
      out.unsafe_set(2 * m + 1, v.unsafe_get(n - 1 - m))
    }
  }
  out
}

///|
/// Type-II Discrete Cosine Transform (DCT-II), matching `scipy.fft.dct(x, type=2)`.
/// `X[k] = 2 * sum_{n=0}^{N-1} x[n] * cos(pi * k * (2n + 1) / (2N))`.
/// When `ortho=true`, applies orthonormal scaling (`1/sqrt(4N)` for `k=0`, `1/sqrt(2N)` for `k>0`).
pub fn dct(x : Array[Double], ortho~ : Bool = false) -> Array[Double] {
  dct_or_dst_impl(x, ortho, false)
}

///|
/// Inverse Type-II Discrete Cosine Transform (DCT-III), exact inverse of `dct`.
/// Matches `scipy.fft.idct(y, type=2)`.
pub fn idct(y : Array[Double], ortho~ : Bool = false) -> Array[Double] {
  idct_or_idst_impl(y, ortho, false)
}

///|
/// Type-II Discrete Sine Transform (DST-II), matching `scipy.fft.dst(x, type=2)`.
/// `X[k] = 2 * sum_{n=0}^{N-1} x[n] * sin(pi * (k + 1) * (2n + 1) / (2N))`.
/// When `ortho=true`, applies orthonormal scaling (`1/sqrt(4N)` for `k=N-1`, `1/sqrt(2N)` otherwise).
pub fn dst(x : Array[Double], ortho~ : Bool = false) -> Array[Double] {
  dct_or_dst_impl(x, ortho, true)
}

///|
/// Inverse Type-II Discrete Sine Transform (DST-III), exact inverse of `dst`.
/// Matches `scipy.fft.idst(y, type=2)`.
pub fn idst(y : Array[Double], ortho~ : Bool = false) -> Array[Double] {
  idct_or_idst_impl(y, ortho, true)
}

///|
/// Analytic signal `x_a(t) = x(t) + i * H{x}(t)` via Hilbert transform in the frequency domain.
/// Matches `scipy.signal.hilbert(x)` for both even and odd lengths using split-buffer real FFT.
pub fn hilbert(x : Array[Double]) -> Array[@complex.Complex] {
  let n = x.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return [@complex.Complex::from_real(x.unsafe_get(0))]
  }
  let src = FixedArray::makei(n, fn(i) { x.unsafe_get(i) })
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  let work_len = if (n & 1) == 0 { n >> 1 } else { n }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  rfft_split_from_fixed(src, n, re, im, work_re, work_im)
  // Apply Hilbert multiplier: h[0] = 1, h[1..pos_end] = 2, h[n/2] = 1 (if even), rest = 0
  let pos_end = if (n & 1) == 0 { n >> 1 } else { (n + 1) >> 1 }
  for k = 1; k < pos_end; k = k + 1 {
    re.unsafe_set(k, 2.0 * re.unsafe_get(k))
    im.unsafe_set(k, 2.0 * im.unsafe_get(k))
  }
  // Bins > n/2 are already 0.0
  fft_split_general(re, im, n, true)
  let inv_n = 1.0 / n.to_double()
  Array::makei(n, fn(i) {
    @complex.Complex::new(re.unsafe_get(i) * inv_n, im.unsafe_get(i) * inv_n)
  })
}

///|
/// 2D real-to-complex FFT returning the non-redundant half-spectrum of shape `ny x (nx / 2 + 1)`.
/// Matches `numpy.fft.rfft2`. Uses flat split `FixedArray[Double]` buffers and reused plans.
pub fn rfft2(
  x : Array[Array[Double]],
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  let ny = x.length()
  if ny == 0 || x[0].is_empty() {
    raise @numeric.InvalidDimension("rfft2: empty input array")
  }
  let nx = x[0].length()
  for row in x {
    if row.length() != nx {
      raise @numeric.InvalidDimension("rfft2: ragged rows")
    }
  }
  let half = nx / 2 + 1
  let re = FixedArray::make(ny * half, 0.0)
  let im = FixedArray::make(ny * half, 0.0)
  // Step 1: split-buffer rfft along each row
  let row_src = FixedArray::make(nx, 0.0)
  let row_out_re = FixedArray::make(half, 0.0)
  let row_out_im = FixedArray::make(half, 0.0)
  let work_len = if (nx & 1) == 0 { nx >> 1 } else { nx }
  let row_work_re = FixedArray::make(work_len, 0.0)
  let row_work_im = FixedArray::make(work_len, 0.0)
  for r = 0; r < ny; r = r + 1 {
    let xr = x.unsafe_get(r)
    for c = 0; c < nx; c = c + 1 {
      row_src.unsafe_set(c, xr.unsafe_get(c))
    }
    rfft_split_from_fixed(
      row_src, nx, row_out_re, row_out_im, row_work_re, row_work_im,
    )
    let off = r * half
    for c = 0; c < half; c = c + 1 {
      re.unsafe_set(off + c, row_out_re.unsafe_get(c))
      im.unsafe_set(off + c, row_out_im.unsafe_get(c))
    }
  }
  // Step 2: 1D complex fft along each of the `half` columns reusing cached col plan
  let out : Array[Array[@complex.Complex]] = Array::makei(ny, fn(_) {
    Array::make(half, @complex.Complex::zero())
  })
  let col_plan : FftPlan? = if is_pow2(ny) {
    Some(get_cached_plan(ny))
  } else {
    None
  }
  let col_re = FixedArray::make(ny, 0.0)
  let col_im = FixedArray::make(ny, 0.0)
  for c = 0; c < half; c = c + 1 {
    match col_plan {
      Some(p) => {
        let br = p.bitrev
        for r = 0; r < ny; r = r + 1 {
          let j = br.unsafe_get(r)
          col_re.unsafe_set(j, re.unsafe_get(r * half + c))
          col_im.unsafe_set(j, im.unsafe_get(r * half + c))
        }
        p.exec_bitrev_split_fwd(col_re, col_im)
      }
      None => {
        for r = 0; r < ny; r = r + 1 {
          col_re.unsafe_set(r, re.unsafe_get(r * half + c))
          col_im.unsafe_set(r, im.unsafe_get(r * half + c))
        }
        fft_split_general(col_re, col_im, ny, false)
      }
    }
    for r = 0; r < ny; r = r + 1 {
      out
      .unsafe_get(r)
      .unsafe_set(
        c,
        @complex.Complex::new(col_re.unsafe_get(r), col_im.unsafe_get(r)),
      )
    }
  }
  out
}

///|
/// 2D complex-to-real inverse FFT, exact inverse of `rfft2`.
/// If `n_cols` is omitted, defaults to `2 * (spec[0].length() - 1)`.
/// Uses flat split `FixedArray[Double]` buffers and reused plans (zero boxed Complex intermediates).
pub fn irfft2(
  spec : Array[Array[@complex.Complex]],
  n_cols? : Int32,
) -> Array[Array[Double]] raise @numeric.NumericError {
  let ny = spec.length()
  if ny == 0 || spec[0].is_empty() {
    raise @numeric.InvalidDimension("irfft2: empty spectrum")
  }
  let half = spec[0].length()
  for row in spec {
    if row.length() != half {
      raise @numeric.InvalidDimension("irfft2: ragged rows")
    }
  }
  let nx = match n_cols {
    Some(v) => v
    None => if half > 1 { 2 * (half - 1) } else { 1 }
  }
  if nx <= 0 {
    raise @numeric.InvalidDimension("irfft2: output width must be positive")
  }
  // Step 1: 1D complex ifft along each column into flat split buffers
  let mid_re = FixedArray::make(ny * half, 0.0)
  let mid_im = FixedArray::make(ny * half, 0.0)
  let col_plan : FftPlan? = if is_pow2(ny) {
    Some(get_cached_plan(ny))
  } else {
    None
  }
  let col_re = FixedArray::make(ny, 0.0)
  let col_im = FixedArray::make(ny, 0.0)
  let inv_ny = 1.0 / ny.to_double()
  for c = 0; c < half; c = c + 1 {
    match col_plan {
      Some(p) => {
        let br = p.bitrev
        for r = 0; r < ny; r = r + 1 {
          let z = spec.unsafe_get(r).unsafe_get(c)
          let j = br.unsafe_get(r)
          col_re.unsafe_set(j, z.re)
          col_im.unsafe_set(j, z.im)
        }
        p.exec_bitrev_split_inv(col_re, col_im)
      }
      None => {
        for r = 0; r < ny; r = r + 1 {
          let z = spec.unsafe_get(r).unsafe_get(c)
          col_re.unsafe_set(r, z.re)
          col_im.unsafe_set(r, z.im)
        }
        fft_split_general(col_re, col_im, ny, true)
      }
    }
    for r = 0; r < ny; r = r + 1 {
      mid_re.unsafe_set(r * half + c, col_re.unsafe_get(r) * inv_ny)
      mid_im.unsafe_set(r * half + c, col_im.unsafe_get(r) * inv_ny)
    }
  }
  // Step 2: split-buffer irfft along each row
  let row_spec_re = FixedArray::make(half, 0.0)
  let row_spec_im = FixedArray::make(half, 0.0)
  let row_out = FixedArray::make(nx, 0.0)
  let work_len = if (nx & 1) == 0 && half >= (nx >> 1) + 1 {
    nx >> 1
  } else {
    nx
  }
  let row_work_re = FixedArray::make(work_len, 0.0)
  let row_work_im = FixedArray::make(work_len, 0.0)
  let out : Array[Array[Double]] = Array::makei(ny, fn(_) {
    Array::make(nx, 0.0)
  })
  for r = 0; r < ny; r = r + 1 {
    let off = r * half
    for c = 0; c < half; c = c + 1 {
      row_spec_re.unsafe_set(c, mid_re.unsafe_get(off + c))
      row_spec_im.unsafe_set(c, mid_im.unsafe_get(off + c))
    }
    irfft_split_into_fixed(
      row_spec_re, row_spec_im, half, nx, row_out, row_work_re, row_work_im,
    )
    let dst_row = out.unsafe_get(r)
    for c = 0; c < nx; c = c + 1 {
      dst_row.unsafe_set(c, row_out.unsafe_get(c))
    }
  }
  out
}
