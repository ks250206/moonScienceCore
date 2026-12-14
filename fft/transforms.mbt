///|
/// Extended spectral transforms:
/// - `czt`: Bluestein Chirp Z-Transform (arbitrary zoom/contour spectrum)
/// - `dct` / `idct`: Type-II Discrete Cosine Transform and Type-III inverse (O(N log N) via FFT)
/// - `dst` / `idst`: Type-II Discrete Sine Transform and Type-III inverse (O(N log N) via FFT)
/// - `hilbert`: Analytic signal via Hilbert transform (`scipy.signal.hilbert` convention)
/// - `rfft2` / `irfft2`: 2D real-to-complex and complex-to-real FFT (`numpy.fft.rfft2` convention)

///|
fn c_pow_int(z : @complex.Complex, exp : Int) -> @complex.Complex {
  let mut e = exp
  let mut base = z
  if e < 0 {
    base = @complex.Complex::one() / base
    e = -e
  }
  let mut acc = @complex.Complex::one()
  while e > 0 {
    if (e & 1) == 1 {
      acc = acc * base
    }
    base = base * base
    e = e >> 1
  }
  acc
}

///|
fn c_pow_real(z : @complex.Complex, p : Double) -> @complex.Complex {
  let r = z.norm()
  if r == 0.0 {
    return @complex.Complex::zero()
  }
  let theta = z.arg()
  let rp = @math.pow(r, p)
  let ang = theta * p
  @complex.Complex::new(rp * @math.cos(ang), rp * @math.sin(ang))
}

///|
/// Bluestein Chirp Z-Transform:
/// `X[k] = sum_{n=0}^{N-1} x[n] * a^{-n} * w^{n * k}` for `k = 0 .. m-1`.
/// Defaults match `scipy.signal.czt`: `m = x.length()`, `a = 1`, `w = exp(-2*pi*i / m)`.
pub fn czt(
  x : Array[@complex.Complex],
  m? : Int,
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
  let w_val = match w {
    Some(v) =>
      if v.norm() == 0.0 {
        raise @numeric.InvalidInput("czt: ratio w must be non-zero")
      } else {
        v
      }
    None => {
      let ang = -@numeric.TAU / m_out.to_double()
      @complex.Complex::new(@math.cos(ang), @math.sin(ang))
    }
  }
  let l = next_pow2(n + m_out - 1)
  let y = Array::make(l, @complex.Complex::zero())
  let v = Array::make(l, @complex.Complex::zero())
  // y[n] = x[n] * a^{-n} * w^{n^2 / 2}
  let inv_a = @complex.Complex::one() / a_val
  let mut a_neg_n = @complex.Complex::one()
  for idx = 0; idx < n; idx = idx + 1 {
    let fi = idx.to_double()
    let chirp = c_pow_real(w_val, 0.5 * fi * fi)
    y[idx] = x[idx] * a_neg_n * chirp
    a_neg_n = a_neg_n * inv_a
  }
  // v[k] = w^{-k^2 / 2} for k = 0..m_out-1, and wrap-around v[L - idx] = w^{-idx^2 / 2} for idx = 1..n-1
  for k = 0; k < m_out; k = k + 1 {
    let fk = k.to_double()
    v[k] = c_pow_real(w_val, -0.5 * fk * fk)
  }
  for idx = 1; idx < n; idx = idx + 1 {
    let fi = idx.to_double()
    v[l - idx] = c_pow_real(w_val, -0.5 * fi * fi)
  }
  let fy = fft(y)
  let fv = fft(v)
  let prod = Array::makei(l, fn(i) { fy[i] * fv[i] })
  let conv = ifft(prod)
  // X[k] = w^{k^2 / 2} * conv[k]
  let out = Array::make(m_out, @complex.Complex::zero())
  for k = 0; k < m_out; k = k + 1 {
    let fk = k.to_double()
    let chirp = c_pow_real(w_val, 0.5 * fk * fk)
    out[k] = conv[k] * chirp
  }
  ignore(c_pow_int)
  out
}

///|
/// Type-II Discrete Cosine Transform (DCT-II), matching `scipy.fft.dct(x, type=2)`.
/// `X[k] = 2 * sum_{n=0}^{N-1} x[n] * cos(pi * k * (2n + 1) / (2N))`.
/// When `ortho=true`, applies orthonormal scaling (`1/sqrt(4N)` for `k=0`, `1/sqrt(2N)` for `k>0`).
/// Computed in `O(N log N)` via FFT of an even-symmetric length-`2N` sequence.
pub fn dct(x : Array[Double], ortho? : Bool = false) -> Array[Double] {
  let n = x.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return if ortho { [x[0]] } else { [2.0 * x[0]] }
  }
  // Reorder input (Makhoul's length-N trick):
  // v[k] = x[2k] for k < ceil(N/2), v[N-1-k] = x[2k+1]
  // Actually use clean 2N symmetric extension (zero edge-case bugs for odd or even N!):
  // y[n] = x[n] for 0 <= n < N, y[2N - 1 - n] = x[n]
  // Then Re(exp(-i * pi * k / (2N)) * FFT(y)[k]) == DCT-II[k]!
  let m = 2 * n
  let buf = Array::make(m, @complex.Complex::zero())
  for i = 0; i < n; i = i + 1 {
    let c = @complex.Complex::from_real(x[i])
    buf[i] = c
    buf[m - 1 - i] = c
  }
  let spec = fft(buf)
  let out = Array::make(n, 0.0)
  let factor = -@numeric.PI / m.to_double()
  for k = 0; k < n; k = k + 1 {
    let ang = factor * k.to_double()
    let sk = spec[k]
    let val = sk.re * @math.cos(ang) - sk.im * @math.sin(ang)
    out[k] = if ortho {
      let s = if k == 0 {
        1.0 / (4.0 * n.to_double()).sqrt()
      } else {
        1.0 / (2.0 * n.to_double()).sqrt()
      }
      val * s
    } else {
      val
    }
  }
  out
}

///|
/// Inverse Type-II Discrete Cosine Transform (DCT-III), exact inverse of `dct`.
/// Matches `scipy.fft.idct(y, type=2)`.
pub fn idct(y : Array[Double], ortho? : Bool = false) -> Array[Double] {
  let n = y.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return if ortho { [y[0]] } else { [0.5 * y[0]] }
  }
  let m = 2 * n
  // Invert the 2N symmetric DFT spectrum directly:
  // Y[k] = exp(+i * pi * k / (2N)) * X_unscaled[k] for k = 0..N-1
  // Y[N] = 0
  // Y[2N - k] = conj(Y[k]) for k = 1..N-1 (Hermitian symmetry for real signal)
  // Note: for our symmetric extension y[2N-1-n]=x[n], FFT(y)[k] = exp(i*pi*k/(2N)) * DCT2[k]
  // and FFT(y)[2N-k] = -exp(-i*pi*k/(2N)) * DCT2[k] = conj(FFT(y)[k])? Wait:
  // Check: FFT(y)[2N - k] = conj(FFT(y)[k]) ALWAYS holds because y is real!
  // Let's verify k = N: sum x[n] (-1)^n + sum x[n] (-1)^{2N-1-n} = sum x[n] ((-1)^n - (-1)^n) = 0!
  let spec = Array::make(m, @complex.Complex::zero())
  let scale0 = if ortho { (4.0 * n.to_double()).sqrt() } else { 1.0 }
  let scalek = if ortho { (2.0 * n.to_double()).sqrt() } else { 1.0 }
  spec[0] = @complex.Complex::from_real(y[0] * scale0)
  let factor = @numeric.PI / m.to_double()
  for k = 1; k < n; k = k + 1 {
    let ang = factor * k.to_double()
    let mag = y[k] * scalek
    let c = @complex.Complex::new(mag * @math.cos(ang), mag * @math.sin(ang))
    spec[k] = c
    spec[m - k] = c.conj()
  }
  let time = ifft(spec)
  Array::makei(n, fn(i) { time[i].re })
}

///|
/// Type-II Discrete Sine Transform (DST-II), matching `scipy.fft.dst(x, type=2)`.
/// `X[k] = 2 * sum_{n=0}^{N-1} x[n] * sin(pi * (k + 1) * (2n + 1) / (2N))`.
/// When `ortho=true`, applies orthonormal scaling (`1/sqrt(4N)` for `k=N-1`, `1/sqrt(2N)` otherwise).
pub fn dst(x : Array[Double], ortho? : Bool = false) -> Array[Double] {
  let n = x.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return if ortho { [x[0]] } else { [2.0 * x[0]] }
  }
  // Odd-symmetric length-2N extension: y[n] = x[n], y[2N - 1 - n] = -x[n]
  // FFT(y)[k+1] = sum_{n=0}^{N-1} x[n] * (e^{-i pi (k+1) n / N} - e^{i pi (k+1) (n+1) / N})
  //             = -2i * e^{i pi (k+1) / (2N)} * sum x[n] sin(pi (k+1) (2n+1) / (2N))
  // So DST2[k] = Im(e^{-i pi (k+1) / (2N)} * FFT(y)[k+1]) * (-1)!
  let m = 2 * n
  let buf = Array::make(m, @complex.Complex::zero())
  for i = 0; i < n; i = i + 1 {
    buf[i] = @complex.Complex::from_real(x[i])
    buf[m - 1 - i] = @complex.Complex::from_real(-x[i])
  }
  let spec = fft(buf)
  let out = Array::make(n, 0.0)
  let factor = -@numeric.PI / m.to_double()
  for k = 0; k < n; k = k + 1 {
    let kp1 = k + 1
    let ang = factor * kp1.to_double()
    let sk = spec[kp1]
    // -Im(e^{i*ang} * sk) = -(sk.re * sin(ang) + sk.im * cos(ang))
    let val = -(sk.re * @math.sin(ang) + sk.im * @math.cos(ang))
    out[k] = if ortho {
      let s = if k == n - 1 {
        1.0 / (4.0 * n.to_double()).sqrt()
      } else {
        1.0 / (2.0 * n.to_double()).sqrt()
      }
      val * s
    } else {
      val
    }
  }
  out
}

///|
/// Inverse Type-II Discrete Sine Transform (DST-III), exact inverse of `dst`.
/// Matches `scipy.fft.idst(y, type=2)`.
pub fn idst(y : Array[Double], ortho? : Bool = false) -> Array[Double] {
  let n = y.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return if ortho { [y[0]] } else { [0.5 * y[0]] }
  }
  let m = 2 * n
  let spec = Array::make(m, @complex.Complex::zero())
  let scale_last = if ortho { (4.0 * n.to_double()).sqrt() } else { 1.0 }
  let scale_mid = if ortho { (2.0 * n.to_double()).sqrt() } else { 1.0 }
  let factor = @numeric.PI / m.to_double()
  // FFT(y)[kp1] = -i * exp(+i * pi * kp1 / (2N)) * DST2[kp1 - 1]
  // Note: -i * (cos a + i sin a) = (sin a - i cos a)
  for k = 0; k < n - 1; k = k + 1 {
    let kp1 = k + 1
    let ang = factor * kp1.to_double()
    let mag = y[k] * scale_mid
    let c = @complex.Complex::new(mag * @math.sin(ang), -mag * @math.cos(ang))
    spec[kp1] = c
    spec[m - kp1] = c.conj()
  }
  // At kp1 = N: ang = pi/2, sin(pi/2) = 1, cos(pi/2) = 0 -> real!
  spec[n] = @complex.Complex::from_real(y[n - 1] * scale_last)
  let time = ifft(spec)
  Array::makei(n, fn(i) { time[i].re })
}

///|
/// Analytic signal `x_a(t) = x(t) + i * H{x}(t)` via Hilbert transform in the frequency domain.
/// Matches `scipy.signal.hilbert(x)` for both even and odd lengths.
pub fn hilbert(x : Array[Double]) -> Array[@complex.Complex] {
  let n = x.length()
  if n == 0 {
    return []
  }
  let cx = Array::makei(n, fn(i) { @complex.Complex::from_real(x[i]) })
  let spec = fft(cx)
  let h = Array::make(n, 0.0)
  if n % 2 == 0 {
    h[0] = 1.0
    h[n / 2] = 1.0
    for i = 1; i < n / 2; i = i + 1 {
      h[i] = 2.0
    }
  } else {
    h[0] = 1.0
    for i = 1; i < (n + 1) / 2; i = i + 1 {
      h[i] = 2.0
    }
  }
  for i = 0; i < n; i = i + 1 {
    spec[i] = spec[i].scale(h[i])
  }
  ifft(spec)
}

///|
/// 2D real-to-complex FFT returning the non-redundant half-spectrum of shape `ny x (nx / 2 + 1)`.
/// Matches `numpy.fft.rfft2`.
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
  // Step 1: rfft along each row
  let row_spec : Array[Array[@complex.Complex]] = Array::makei(ny, fn(r) { rfft(x[r]) })
  // Step 2: 1D complex fft along each of the `half` columns
  let out : Array[Array[@complex.Complex]] = Array::makei(ny, fn(_) {
    Array::make(half, @complex.Complex::zero())
  })
  let col_buf = Array::make(ny, @complex.Complex::zero())
  for c = 0; c < half; c = c + 1 {
    for r = 0; r < ny; r = r + 1 {
      col_buf[r] = row_spec[r][c]
    }
    let col_fft = fft(col_buf)
    for r = 0; r < ny; r = r + 1 {
      out[r][c] = col_fft[r]
    }
  }
  out
}

///|
/// 2D complex-to-real inverse FFT, exact inverse of `rfft2`.
/// If `n_cols` is omitted, defaults to `2 * (spec[0].length() - 1)`.
pub fn irfft2(
  spec : Array[Array[@complex.Complex]],
  n_cols? : Int,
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
  // Step 1: 1D complex ifft along each column
  let mid : Array[Array[@complex.Complex]] = Array::makei(ny, fn(_) {
    Array::make(half, @complex.Complex::zero())
  })
  let col_buf = Array::make(ny, @complex.Complex::zero())
  for c = 0; c < half; c = c + 1 {
    for r = 0; r < ny; r = r + 1 {
      col_buf[r] = spec[r][c]
    }
    let col_ifft = ifft(col_buf)
    for r = 0; r < ny; r = r + 1 {
      mid[r][c] = col_ifft[r]
    }
  }
  // Step 2: irfft along each row
  let out : Array[Array[Double]] = []
  for r = 0; r < ny; r = r + 1 {
    out.push(irfft(mid[r], n=nx))
  }
  out
}
