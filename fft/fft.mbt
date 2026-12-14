///|
/// Fast Fourier Transform (FFT/IFFT, RFFT/IRFFT, 2D & 3D FFT) for arbitrary lengths.
/// Uses iterative Radix-2 Cooley-Tukey for powers of 2 and Bluestein's Chirp-Z transform
/// for arbitrary lengths (O(N log N) for all N >= 1).

///|
/// Returns the smallest power of 2 that is `>= n` (returns 1 for `n <= 1`).
pub fn next_pow2(n : Int) -> Int {
  if n <= 1 {
    return 1
  }
  let mut p = 1
  while p < n {
    p = p << 1
  }
  p
}

///|
fn is_pow2(n : Int) -> Bool {
  n > 0 && (n & (n - 1)) == 0
}

///|
/// Split-array unboxed Mixed Radix-4 / Radix-2 Cooley-Tukey FFT on contiguous
/// `FixedArray[Double]` (`re`, `im`) after base-2 bit-reversal.
/// - Cuts memory passes in half (`log4(N)` passes instead of `log2(N)`).
/// - Uses zero-multiply initial `len=4` (or `len=2`) stage.
/// - Precomputes a single quarter-wave twiddle table of size `N/4` (at most `N/4` cos/sin calls).
fn fft_radix2_split(
  re : FixedArray[Double],
  im : FixedArray[Double],
  n : Int,
  inverse : Bool,
) -> Unit {
  if n <= 1 {
    return
  }
  let sign = if inverse { 1.0 } else { -1.0 }
  // Determine whether log2(n) is even or odd
  let mut log2n = 0
  let mut tmp_n = n
  while tmp_n > 1 {
    tmp_n = tmp_n >> 1
    log2n += 1
  }
  let mut len = 1
  if (log2n & 1) == 1 {
    // Odd power of 2: start with zero-multiply Radix-2 stage (len = 2)
    let mut i = 0
    while i < n {
      let r0 = re.unsafe_get(i)
      let i0 = im.unsafe_get(i)
      let r1 = re.unsafe_get(i + 1)
      let i1 = im.unsafe_get(i + 1)
      re.unsafe_set(i, r0 + r1)
      im.unsafe_set(i, i0 + i1)
      re.unsafe_set(i + 1, r0 - r1)
      im.unsafe_set(i + 1, i0 - i1)
      i += 2
    }
    len = 2
  } else {
    // Even power of 2: fused zero-multiply Radix-4 stage (len = 4) in one memory pass
    let mut i = 0
    while i < n {
      let x0r = re.unsafe_get(i)
      let x0i = im.unsafe_get(i)
      let x1r = re.unsafe_get(i + 1)
      let x1i = im.unsafe_get(i + 1)
      let x2r = re.unsafe_get(i + 2)
      let x2i = im.unsafe_get(i + 2)
      let x3r = re.unsafe_get(i + 3)
      let x3i = im.unsafe_get(i + 3)
      let t0r = x0r + x1r
      let t0i = x0i + x1i
      let t1r = x0r - x1r
      let t1i = x0i - x1i
      let t2r = x2r + x3r
      let t2i = x2i + x3i
      let t3r = x2r - x3r
      let t3i = x2i - x3i
      // (sign * i) * t3 = (-sign * t3i) + i * (sign * t3r)
      let jt3r = -sign * t3i
      let jt3i = sign * t3r
      re.unsafe_set(i, t0r + t2r)
      im.unsafe_set(i, t0i + t2i)
      re.unsafe_set(i + 2, t0r - t2r)
      im.unsafe_set(i + 2, t0i - t2i)
      re.unsafe_set(i + 1, t1r + jt3r)
      im.unsafe_set(i + 1, t1i + jt3i)
      re.unsafe_set(i + 3, t1r - jt3r)
      im.unsafe_set(i + 3, t1i - jt3i)
      i += 4
    }
    len = 4
  }
  if len >= n {
    return
  }
  // Precompute quarter-turn twiddle table cos/sin(sign * 2*pi*k / n) for k = 0 .. n/4 - 1
  let q_n = n >> 2
  let cos_tbl = FixedArray::make(q_n, 0.0)
  let sin_tbl = FixedArray::make(q_n, 0.0)
  let base_ang = sign * @numeric.TAU / n.to_double()
  cos_tbl.unsafe_set(0, 1.0)
  sin_tbl.unsafe_set(0, 0.0)
  for k = 1; k < q_n; k = k + 1 {
    let a = base_ang * k.to_double()
    cos_tbl.unsafe_set(k, @math.cos(a))
    sin_tbl.unsafe_set(k, @math.sin(a))
  }
  // Remaining stages in pure Radix-4 (size = 4 * m, m = len)
  while len < n {
    let m = len
    let m2 = m << 1
    let m3 = m + m2
    let step_len = m << 2
    let tw_stride = n / step_len
    let mut base = 0
    while base < n {
      // k = 0: w1 = w2 = w3 = 1 (zero multiplications)
      let x0r = re.unsafe_get(base)
      let x0i = im.unsafe_get(base)
      let x1r = re.unsafe_get(base + m)
      let x1i = im.unsafe_get(base + m)
      let x2r = re.unsafe_get(base + m2)
      let x2i = im.unsafe_get(base + m2)
      let x3r = re.unsafe_get(base + m3)
      let x3i = im.unsafe_get(base + m3)
      let t0r = x0r + x1r
      let t0i = x0i + x1i
      let t1r = x0r - x1r
      let t1i = x0i - x1i
      let t2r = x2r + x3r
      let t2i = x2i + x3i
      let t3r = x2r - x3r
      let t3i = x2i - x3i
      let jt3r = -sign * t3i
      let jt3i = sign * t3r
      re.unsafe_set(base, t0r + t2r)
      im.unsafe_set(base, t0i + t2i)
      re.unsafe_set(base + m2, t0r - t2r)
      im.unsafe_set(base + m2, t0i - t2i)
      re.unsafe_set(base + m, t1r + jt3r)
      im.unsafe_set(base + m, t1i + jt3i)
      re.unsafe_set(base + m3, t1r - jt3r)
      im.unsafe_set(base + m3, t1i - jt3i)
      // k = 1 .. m - 1: fused Radix-4 butterfly with twiddles (w1, w2=w1^2, w3=w1*w2)
      let mut tw_idx = tw_stride
      for k = 1; k < m; k = k + 1 {
        let w1r = cos_tbl.unsafe_get(tw_idx)
        let w1i = sin_tbl.unsafe_get(tw_idx)
        tw_idx += tw_stride
        let w2r = w1r * w1r - w1i * w1i
        let w2i = 2.0 * w1r * w1i
        let w3r = w1r * w2r - w1i * w2i
        let w3i = w1r * w2i + w1i * w2r
        let p0 = base + k
        let p1 = p0 + m
        let p2 = p0 + m2
        let p3 = p0 + m3
        let a0r = re.unsafe_get(p0)
        let a0i = im.unsafe_get(p0)
        let r1 = re.unsafe_get(p1)
        let i1 = im.unsafe_get(p1)
        let a1r = r1 * w2r - i1 * w2i
        let a1i = r1 * w2i + i1 * w2r
        let r2 = re.unsafe_get(p2)
        let i2 = im.unsafe_get(p2)
        let a2r = r2 * w1r - i2 * w1i
        let a2i = r2 * w1i + i2 * w1r
        let r3 = re.unsafe_get(p3)
        let i3 = im.unsafe_get(p3)
        let a3r = r3 * w3r - i3 * w3i
        let a3i = r3 * w3i + i3 * w3r
        let u0r = a0r + a1r
        let u0i = a0i + a1i
        let u1r = a0r - a1r
        let u1i = a0i - a1i
        let u2r = a2r + a3r
        let u2i = a2i + a3i
        let u3r = a2r - a3r
        let u3i = a2i - a3i
        let ju3r = -sign * u3i
        let ju3i = sign * u3r
        re.unsafe_set(p0, u0r + u2r)
        im.unsafe_set(p0, u0i + u2i)
        re.unsafe_set(p2, u0r - u2r)
        im.unsafe_set(p2, u0i - u2i)
        re.unsafe_set(p1, u1r + ju3r)
        im.unsafe_set(p1, u1i + ju3i)
        re.unsafe_set(p3, u1r - ju3r)
        im.unsafe_set(p3, u1i - ju3i)
      }
      base += step_len
    }
    len = step_len
  }
}

///|
/// Unpack `src` into bit-reversed split `FixedArray[Double]` buffers `(re, im)`.
fn unpack_bit_reversed(
  src : Array[@complex.Complex],
) -> (FixedArray[Double], FixedArray[Double]) {
  let n = src.length()
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  let mut j = 0
  for i = 0; i < n; i = i + 1 {
    let z = src.unsafe_get(i)
    re.unsafe_set(j, z.re)
    im.unsafe_set(j, z.im)
    let mut bit = n >> 1
    while bit > 0 && (j & bit) != 0 {
      j = j ^ bit
      bit = bit >> 1
    }
    j = j ^ bit
  }
  (re, im)
}

///|
/// In-place Radix-2 Cooley-Tukey FFT (`inverse=false` for forward, `inverse=true` for backward, unscaled).
fn fft_radix2_raw(buf : Array[@complex.Complex], inverse : Bool) -> Unit {
  let n = buf.length()
  if n <= 1 {
    return
  }
  let (re, im) = unpack_bit_reversed(buf)
  fft_radix2_split(re, im, n, inverse)
  for i = 0; i < n; i = i + 1 {
    buf.unsafe_set(i, @complex.Complex::new(re.unsafe_get(i), im.unsafe_get(i)))
  }
}

///|
/// Bluestein's Chirp-Z transform for arbitrary length N in O(N log N).
fn fft_bluestein(
  input : Array[@complex.Complex],
  inverse : Bool,
) -> Array[@complex.Complex] {
  let n = input.length()
  let m = next_pow2(2 * n - 1)
  let sign = if inverse { 1.0 } else { -1.0 }
  let chirp = Array::make(n, @complex.Complex::zero())
  for k = 0; k < n; k = k + 1 {
    // Reduce k^2 mod 2n for phase accuracy at large N
    let kk = (k.to_int64() * k.to_int64() % (2 * n).to_int64()).to_double()
    let angle = sign * @numeric.PI * kk / n.to_double()
    chirp[k] = @complex.Complex::new(@math.cos(angle), @math.sin(angle))
  }
  let a = Array::make(m, @complex.Complex::zero())
  let b = Array::make(m, @complex.Complex::zero())
  for k = 0; k < n; k = k + 1 {
    a[k] = input[k] * chirp[k]
  }
  b[0] = chirp[0].conj()
  for k = 1; k < n; k = k + 1 {
    let c = chirp[k].conj()
    b[k] = c
    b[m - k] = c
  }
  fft_radix2_raw(a, false)
  fft_radix2_raw(b, false)
  for k = 0; k < m; k = k + 1 {
    a[k] = a[k] * b[k]
  }
  fft_radix2_raw(a, true)
  let inv_m = 1.0 / m.to_double()
  let out = Array::make(n, @complex.Complex::zero())
  for k = 0; k < n; k = k + 1 {
    out[k] = a[k].scale(inv_m) * chirp[k]
  }
  out
}

///|
/// In-place 1D forward FFT for power-of-2 length arrays (zero extra allocations).
pub fn fft_in_place(
  buf : Array[@complex.Complex],
) -> Unit raise @numeric.NumericError {
  if !is_pow2(buf.length()) {
    raise @numeric.InvalidDimension(
      "fft_in_place: length \{buf.length()} must be a power of 2 (use fft for arbitrary lengths)",
    )
  }
  fft_radix2_raw(buf, false)
}

///|
/// In-place 1D inverse FFT (with 1/N normalization) for power-of-2 length arrays.
pub fn ifft_in_place(
  buf : Array[@complex.Complex],
) -> Unit raise @numeric.NumericError {
  let n = buf.length()
  if !is_pow2(n) {
    raise @numeric.InvalidDimension(
      "ifft_in_place: length \{n} must be a power of 2 (use ifft for arbitrary lengths)",
    )
  }
  fft_radix2_raw(buf, true)
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    buf[i] = buf[i].scale(inv_n)
  }
}

///|
/// 1D forward Discrete Fourier Transform `X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*k*n/N)`.
/// Supports arbitrary lengths `N >= 0`.
pub fn fft(input : Array[@complex.Complex]) -> Array[@complex.Complex] {
  let n = input.length()
  if n <= 1 {
    return input.copy()
  }
  if is_pow2(n) {
    let (re, im) = unpack_bit_reversed(input)
    fft_radix2_split(re, im, n, false)
    return Array::makei(n, fn(i) {
      @complex.Complex::new(re.unsafe_get(i), im.unsafe_get(i))
    })
  }
  fft_bluestein(input, false)
}

///|
/// 1D inverse Discrete Fourier Transform `x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+2*pi*i*k*n/N)`.
/// Supports arbitrary lengths `N >= 0`.
pub fn ifft(input : Array[@complex.Complex]) -> Array[@complex.Complex] {
  let n = input.length()
  if n <= 1 {
    return input.copy()
  }
  if is_pow2(n) {
    let (re, im) = unpack_bit_reversed(input)
    fft_radix2_split(re, im, n, true)
    let inv_n = 1.0 / n.to_double()
    return Array::makei(n, fn(i) {
      @complex.Complex::new(re.unsafe_get(i) * inv_n, im.unsafe_get(i) * inv_n)
    })
  }
  let buf = fft_bluestein(input, true)
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    buf[i] = buf[i].scale(inv_n)
  }
  buf
}

///|
/// Real-input 1D FFT returning the `N/2 + 1` non-negative frequency bins.
/// For even lengths `N = 2M` with power-of-2 `M`, packs the real input into a half-length
/// `M`-point complex FFT (approx. 2x faster and half the memory).
pub fn rfft(input : Array[Double]) -> Array[@complex.Complex] {
  let n = input.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return [@complex.Complex::from_real(input.unsafe_get(0))]
  }
  let m = n / 2
  if (n & 1) == 0 && is_pow2(m) {
    // Half-length packed real FFT: z[k] = x[2k] + i * x[2k + 1]
    let re = FixedArray::make(m, 0.0)
    let im = FixedArray::make(m, 0.0)
    let mut j = 0
    for k = 0; k < m; k = k + 1 {
      re.unsafe_set(j, input.unsafe_get(2 * k))
      im.unsafe_set(j, input.unsafe_get(2 * k + 1))
      let mut bit = m >> 1
      while bit > 0 && (j & bit) != 0 {
        j = j ^ bit
        bit = bit >> 1
      }
      j = j ^ bit
    }
    fft_radix2_split(re, im, m, false)
    let out = Array::make(m + 1, @complex.Complex::zero())
    let z0r = re.unsafe_get(0)
    let z0i = im.unsafe_get(0)
    out.unsafe_set(0, @complex.Complex::from_real(z0r + z0i))
    out.unsafe_set(m, @complex.Complex::from_real(z0r - z0i))
    let ang_step = -@numeric.TAU / n.to_double()
    let half_m = m / 2
    for k = 1; k <= half_m; k = k + 1 {
      let mk = m - k
      let zkr = re.unsafe_get(k)
      let zki = im.unsafe_get(k)
      let zmr = re.unsafe_get(mk)
      let zmi = im.unsafe_get(mk)
      let er = 0.5 * (zkr + zmr)
      let ei = 0.5 * (zki - zmi)
      let or_ = 0.5 * (zki + zmi)
      let oi = 0.5 * (zmr - zkr)
      let a = ang_step * k.to_double()
      let wr = @math.cos(a)
      let wi = @math.sin(a)
      let wor = wr * or_ - wi * oi
      let woi = wr * oi + wi * or_
      out.unsafe_set(k, @complex.Complex::new(er + wor, ei + woi))
      if k != mk {
        out.unsafe_set(mk, @complex.Complex::new(er - wor, -(ei - woi)))
      }
    }
    return out
  }
  let c = Array::makei(n, fn(i) { @complex.Complex::from_real(input.unsafe_get(i)) })
  let full = fft(c)
  let out_len = m + 1
  Array::makei(out_len, fn(i) { full.unsafe_get(i) })
}

///|
/// Inverse of `rfft`, reconstructing a real signal of length `n` (defaults to `2*(len-1)`).
/// Uses half-length inverse packing for even power-of-2 output lengths (~2x faster).
pub fn irfft(
  spectrum : Array[@complex.Complex],
  n? : Int,
) -> Array[Double] raise @numeric.NumericError {
  let m_in = spectrum.length()
  if m_in == 0 {
    return []
  }
  let out_len = match n {
    Some(v) => v
    None => 2 * (m_in - 1)
  }
  if out_len <= 0 {
    raise @numeric.InvalidDimension("irfft: output length must be positive")
  }
  if out_len == 1 {
    return [spectrum.unsafe_get(0).re]
  }
  let half = out_len / 2
  if (out_len & 1) == 0 && is_pow2(half) && m_in >= half + 1 {
    // Pack Hermitian spectrum into half-length complex array Z[0..half-1]
    let z_re = FixedArray::make(half, 0.0)
    let z_im = FixedArray::make(half, 0.0)
    let x0r = spectrum.unsafe_get(0).re
    let xmr = spectrum.unsafe_get(half).re
    z_re.unsafe_set(0, 0.5 * (x0r + xmr))
    z_im.unsafe_set(0, 0.5 * (x0r - xmr))
    let ang_step = @numeric.TAU / out_len.to_double()
    for k = 1; k < half; k = k + 1 {
      let xk = spectrum.unsafe_get(k)
      let xmk = spectrum.unsafe_get(half - k)
      let er = 0.5 * (xk.re + xmk.re)
      let ei = 0.5 * (xk.im - xmk.im)
      let dr = 0.5 * (xk.re - xmk.re)
      let di = 0.5 * (xk.im + xmk.im)
      let a = ang_step * k.to_double()
      let wr = @math.cos(a)
      let wi = @math.sin(a)
      let or_ = wr * dr - wi * di
      let oi = wr * di + wi * dr
      // Z[k] = E_k + i * O_k = (er - oi) + i * (ei + or_)
      z_re.unsafe_set(k, er - oi)
      z_im.unsafe_set(k, ei + or_)
    }
    // Bit-reverse and run half-length inverse FFT
    let re = FixedArray::make(half, 0.0)
    let im = FixedArray::make(half, 0.0)
    let mut j = 0
    for k = 0; k < half; k = k + 1 {
      re.unsafe_set(j, z_re.unsafe_get(k))
      im.unsafe_set(j, z_im.unsafe_get(k))
      let mut bit = half >> 1
      while bit > 0 && (j & bit) != 0 {
        j = j ^ bit
        bit = bit >> 1
      }
      j = j ^ bit
    }
    fft_radix2_split(re, im, half, true)
    let inv_half = 1.0 / half.to_double()
    let out = Array::make(out_len, 0.0)
    for k = 0; k < half; k = k + 1 {
      out.unsafe_set(2 * k, re.unsafe_get(k) * inv_half)
      out.unsafe_set(2 * k + 1, im.unsafe_get(k) * inv_half)
    }
    return out
  }
  let full = Array::make(out_len, @complex.Complex::zero())
  let half_bins = out_len / 2 + 1
  let limit = if m_in < half_bins { m_in } else { half_bins }
  for i = 0; i < limit; i = i + 1 {
    full[i] = spectrum[i]
  }
  for i = 1; i < limit; i = i + 1 {
    let mirror = out_len - i
    if mirror >= half_bins && mirror < out_len {
      full[mirror] = spectrum[i].conj()
    }
  }
  let time = ifft(full)
  Array::makei(out_len, fn(i) { time[i].re })
}

///|
/// Fast 2D FFT / IFFT using reusable `FftPlan`s over contiguous flat `FixedArray[Double]`
/// buffers when both dimensions are powers of 2.
fn fft2_impl(
  grid : Array[Array[@complex.Complex]],
  inverse : Bool,
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  let rows = grid.length()
  if rows == 0 {
    return []
  }
  let cols = grid[0].length()
  for r = 0; r < rows; r = r + 1 {
    if grid[r].length() != cols {
      raise @numeric.InvalidDimension("fft2: ragged row \{r}")
    }
  }
  if is_pow2(rows) && is_pow2(cols) {
    let row_plan = FftPlan::new(cols)
    let col_plan = FftPlan::new(rows)
    // Flat row-major buffers for transformed rows (rows x cols)
    let re = FixedArray::make(rows * cols, 0.0)
    let im = FixedArray::make(rows * cols, 0.0)
    let r_re = FixedArray::make(cols, 0.0)
    let r_im = FixedArray::make(cols, 0.0)
    for r = 0; r < rows; r = r + 1 {
      let gr = grid.unsafe_get(r)
      for c = 0; c < cols; c = c + 1 {
        let z = gr.unsafe_get(c)
        r_re.unsafe_set(c, z.re)
        r_im.unsafe_set(c, z.im)
      }
      row_plan.transform_split_in_place(r_re, r_im, inverse~)
      let off = r * cols
      for c = 0; c < cols; c = c + 1 {
        re.unsafe_set(off + c, r_re.unsafe_get(c))
        im.unsafe_set(off + c, r_im.unsafe_get(c))
      }
    }
    // Transform columns reusing col_plan
    let out = Array::makei(rows, fn(_) {
      Array::make(cols, @complex.Complex::zero())
    })
    let c_re = FixedArray::make(rows, 0.0)
    let c_im = FixedArray::make(rows, 0.0)
    for c = 0; c < cols; c = c + 1 {
      for r = 0; r < rows; r = r + 1 {
        c_re.unsafe_set(r, re.unsafe_get(r * cols + c))
        c_im.unsafe_set(r, im.unsafe_get(r * cols + c))
      }
      col_plan.transform_split_in_place(c_re, c_im, inverse~)
      for r = 0; r < rows; r = r + 1 {
        out.unsafe_get(r).unsafe_set(
          c,
          @complex.Complex::new(c_re.unsafe_get(r), c_im.unsafe_get(r)),
        )
      }
    }
    return out
  }
  let row_done = Array::makei(rows, fn(r) {
    if inverse { ifft(grid[r]) } else { fft(grid[r]) }
  })
  let out = Array::makei(rows, fn(_) {
    Array::make(cols, @complex.Complex::zero())
  })
  let col_buf = Array::make(rows, @complex.Complex::zero())
  for c = 0; c < cols; c = c + 1 {
    for r = 0; r < rows; r = r + 1 {
      col_buf[r] = row_done[r][c]
    }
    let col_fft = if inverse { ifft(col_buf) } else { fft(col_buf) }
    for r = 0; r < rows; r = r + 1 {
      out[r][c] = col_fft[r]
    }
  }
  out
}

///|
/// 2D forward FFT over a rectangular grid `rows x cols`.
pub fn fft2(
  grid : Array[Array[@complex.Complex]],
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  fft2_impl(grid, false)
}

///|
/// 2D inverse FFT over a rectangular grid `rows x cols`.
pub fn ifft2(
  grid : Array[Array[@complex.Complex]],
) -> Array[Array[@complex.Complex]] raise @numeric.NumericError {
  fft2_impl(grid, true)
}

///|
/// 3D forward FFT over a `nx x ny x nz` volume.
pub fn fft3(
  vol : Array[Array[Array[@complex.Complex]]],
) -> Array[Array[Array[@complex.Complex]]] raise @numeric.NumericError {
  let nx = vol.length()
  if nx == 0 {
    return []
  }
  let ny = vol[0].length()
  if ny == 0 {
    return Array::makei(nx, fn(_) { [] })
  }
  let nz = vol[0][0].length()
  // 2D FFT on each x-slice (y, z)
  let slices : Array[Array[Array[@complex.Complex]]] = []
  for i = 0; i < nx; i = i + 1 {
    slices.push(fft2(vol[i]))
  }
  // 1D FFT along x-axis
  let out = Array::makei(nx, fn(_) {
    Array::makei(ny, fn(_) { Array::make(nz, @complex.Complex::zero()) })
  })
  let line = Array::make(nx, @complex.Complex::zero())
  for y = 0; y < ny; y = y + 1 {
    for z = 0; z < nz; z = z + 1 {
      for x = 0; x < nx; x = x + 1 {
        line[x] = slices[x][y][z]
      }
      let f = fft(line)
      for x = 0; x < nx; x = x + 1 {
        out[x][y][z] = f[x]
      }
    }
  }
  out
}

///|
/// 3D inverse FFT over a `nx x ny x nz` volume.
pub fn ifft3(
  vol : Array[Array[Array[@complex.Complex]]],
) -> Array[Array[Array[@complex.Complex]]] raise @numeric.NumericError {
  let nx = vol.length()
  if nx == 0 {
    return []
  }
  let ny = vol[0].length()
  if ny == 0 {
    return Array::makei(nx, fn(_) { [] })
  }
  let nz = vol[0][0].length()
  let slices : Array[Array[Array[@complex.Complex]]] = []
  for i = 0; i < nx; i = i + 1 {
    slices.push(ifft2(vol[i]))
  }
  let out = Array::makei(nx, fn(_) {
    Array::makei(ny, fn(_) { Array::make(nz, @complex.Complex::zero()) })
  })
  let line = Array::make(nx, @complex.Complex::zero())
  for y = 0; y < ny; y = y + 1 {
    for z = 0; z < nz; z = z + 1 {
      for x = 0; x < nx; x = x + 1 {
        line[x] = slices[x][y][z]
      }
      let f = ifft(line)
      for x = 0; x < nx; x = x + 1 {
        out[x][y][z] = f[x]
      }
    }
  }
  out
}

///|
/// Shifts zero-frequency component to the center of the spectrum.
pub fn[T] fft_shift(xs : Array[T]) -> Array[T] {
  let n = xs.length()
  if n <= 1 {
    return xs.copy()
  }
  let pivot = (n + 1) / 2
  Array::makei(n, fn(i) { xs[(i + pivot) % n] })
}

///|
/// Inverse of `fft_shift`.
pub fn[T] ifft_shift(xs : Array[T]) -> Array[T] {
  let n = xs.length()
  if n <= 1 {
    return xs.copy()
  }
  let pivot = n / 2
  Array::makei(n, fn(i) { xs[(i + pivot) % n] })
}

///|
/// Discrete Fourier Transform sample frequencies for length `n` and spacing `d`.
pub fn fft_freq(
  n : Int,
  d? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  if n <= 0 || d <= 0.0 {
    raise @numeric.InvalidInput("fft_freq: requires n > 0 and d > 0")
  }
  let scale = 1.0 / (n.to_double() * d)
  let half = (n - 1) / 2 + 1
  Array::makei(n, fn(i) {
    if i < half {
      i.to_double() * scale
    } else {
      (i - n).to_double() * scale
    }
  })
}

///|
/// Sample frequencies for `rfft` of length `n` and spacing `d`.
pub fn rfft_freq(
  n : Int,
  d? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  if n <= 0 || d <= 0.0 {
    raise @numeric.InvalidInput("rfft_freq: requires n > 0 and d > 0")
  }
  let scale = 1.0 / (n.to_double() * d)
  let m = n / 2 + 1
  Array::makei(m, fn(i) { i.to_double() * scale })
}

///|
/// Hann window of length `n`.
pub fn hann_window(n : Int) -> Array[Double] {
  if n <= 0 {
    return []
  }
  if n == 1 {
    return [1.0]
  }
  let denom = (n - 1).to_double()
  Array::makei(n, fn(i) {
    0.5 * (1.0 - @math.cos(@numeric.TAU * i.to_double() / denom))
  })
}

///|
/// Hamming window of length `n`.
pub fn hamming_window(n : Int) -> Array[Double] {
  if n <= 0 {
    return []
  }
  if n == 1 {
    return [1.0]
  }
  let denom = (n - 1).to_double()
  Array::makei(n, fn(i) {
    0.54 - 0.46 * @math.cos(@numeric.TAU * i.to_double() / denom)
  })
}

///|
/// Blackman window of length `n`.
pub fn blackman_window(n : Int) -> Array[Double] {
  if n <= 0 {
    return []
  }
  if n == 1 {
    return [1.0]
  }
  let denom = (n - 1).to_double()
  Array::makei(n, fn(i) {
    let t = @numeric.TAU * i.to_double() / denom
    0.42 - 0.5 * @math.cos(t) + 0.08 * @math.cos(2.0 * t)
  })
}

///|
/// Kaiser-Bessel window of length `n` with shape parameter `beta` (`beta=0` rectangular,
/// `beta=5` ~Hamming, `beta=8.6` ~Blackman).
pub fn kaiser_window(n : Int, beta : Double) -> Array[Double] {
  if n <= 0 {
    return []
  }
  if n == 1 {
    return [1.0]
  }
  let inv_i0 = 1.0 / @special.bessel_i0(beta)
  let half = 0.5 * (n - 1).to_double()
  Array::makei(n, fn(i) {
    let u = (i.to_double() - half) / half
    let arg = beta * (1.0 - u * u).abs().sqrt()
    @special.bessel_i0(arg) * inv_i0
  })
}
