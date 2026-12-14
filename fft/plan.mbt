///|
/// Reusable precomputed FFT plan (`FftPlan`) for power-of-2 sizes:
/// precomputes the bit-reversal table, quarter-wave twiddle tables (`cos`/`sin`),
/// and scratch `FixedArray[Double]` buffers once, enabling zero-allocation,
/// zero-trig-call repeated transforms (ideal for `fft2`, `fft3`, `welch`, `stft`).
pub struct FftPlan {
  n : Int
  log2n : Int
  bitrev : FixedArray[Int]
  cos_fwd : FixedArray[Double]
  sin_fwd : FixedArray[Double]
  work_re : FixedArray[Double]
  work_im : FixedArray[Double]
}

///|
/// Create a reusable `FftPlan` for power-of-2 length `n >= 1`.
pub fn FftPlan::new(n : Int) -> FftPlan raise @numeric.NumericError {
  if !is_pow2(n) {
    raise @numeric.InvalidDimension(
      "FftPlan::new: length \{n} must be a power of 2",
    )
  }
  let mut log2n = 0
  let mut tmp = n
  while tmp > 1 {
    tmp = tmp >> 1
    log2n += 1
  }
  let bitrev = FixedArray::make(n, 0)
  let mut j = 0
  for i = 0; i < n; i = i + 1 {
    bitrev.unsafe_set(i, j)
    let mut bit = n >> 1
    while bit > 0 && (j & bit) != 0 {
      j = j ^ bit
      bit = bit >> 1
    }
    j = j ^ bit
  }
  let q_n = if n >= 4 { n >> 2 } else { 1 }
  let cos_fwd = FixedArray::make(q_n, 1.0)
  let sin_fwd = FixedArray::make(q_n, 0.0)
  if n >= 4 {
    let base_ang = -@numeric.TAU / n.to_double()
    for k = 1; k < q_n; k = k + 1 {
      let a = base_ang * k.to_double()
      cos_fwd.unsafe_set(k, @math.cos(a))
      sin_fwd.unsafe_set(k, @math.sin(a))
    }
  }
  {
    n,
    log2n,
    bitrev,
    cos_fwd,
    sin_fwd,
    work_re: FixedArray::make(n, 0.0),
    work_im: FixedArray::make(n, 0.0),
  }
}

///|
/// Execute Radix-4 / Radix-2 split-array FFT on bit-reversed `(re, im)` using
/// the plan's precomputed quarter-wave twiddle tables (zero allocations, zero trig calls).
fn FftPlan::exec_bitrev_split(
  self : FftPlan,
  re : FixedArray[Double],
  im : FixedArray[Double],
  inverse : Bool,
) -> Unit {
  let n = self.n
  if n <= 1 {
    return
  }
  let sign = if inverse { 1.0 } else { -1.0 }
  let sin_sign = if inverse { -1.0 } else { 1.0 }
  let mut len = 1
  if (self.log2n & 1) == 1 {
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
  let cos_tbl = self.cos_fwd
  let sin_tbl = self.sin_fwd
  while len < n {
    let m = len
    let m2 = m << 1
    let m3 = m + m2
    let step_len = m << 2
    let tw_stride = n / step_len
    let mut base = 0
    while base < n {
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
      let mut tw_idx = tw_stride
      for k = 1; k < m; k = k + 1 {
        let w1r = cos_tbl.unsafe_get(tw_idx)
        let w1i = sin_sign * sin_tbl.unsafe_get(tw_idx)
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
/// Zero-allocation forward or inverse FFT on separate split `FixedArray[Double]` buffers `(re, im)` in-place.
pub fn FftPlan::transform_split_in_place(
  self : FftPlan,
  re : FixedArray[Double],
  im : FixedArray[Double],
  inverse? : Bool = false,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  if re.length() != n || im.length() != n {
    raise @numeric.InvalidDimension("FftPlan::transform_split_in_place: length mismatch")
  }
  let br = self.bitrev
  for i = 0; i < n; i = i + 1 {
    let j = br.unsafe_get(i)
    if i < j {
      let tr = re.unsafe_get(i)
      re.unsafe_set(i, re.unsafe_get(j))
      re.unsafe_set(j, tr)
      let ti = im.unsafe_get(i)
      im.unsafe_set(i, im.unsafe_get(j))
      im.unsafe_set(j, ti)
    }
  }
  self.exec_bitrev_split(re, im, inverse)
  if inverse {
    let inv_n = 1.0 / n.to_double()
    for i = 0; i < n; i = i + 1 {
      re.unsafe_set(i, re.unsafe_get(i) * inv_n)
      im.unsafe_set(i, im.unsafe_get(i) * inv_n)
    }
  }
}

///|
/// Forward FFT writing into `out` reusing the plan's precomputed tables and scratch buffers.
pub fn FftPlan::fft_into(
  self : FftPlan,
  input : Array[@complex.Complex],
  out : Array[@complex.Complex],
) -> Unit raise @numeric.NumericError {
  let n = self.n
  if input.length() != n || out.length() != n {
    raise @numeric.InvalidDimension("FftPlan::fft_into: length mismatch")
  }
  let br = self.bitrev
  let re = self.work_re
  let im = self.work_im
  for i = 0; i < n; i = i + 1 {
    let z = input.unsafe_get(i)
    let j = br.unsafe_get(i)
    re.unsafe_set(j, z.re)
    im.unsafe_set(j, z.im)
  }
  self.exec_bitrev_split(re, im, false)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, @complex.Complex::new(re.unsafe_get(i), im.unsafe_get(i)))
  }
}

///|
/// Inverse FFT (1/N normalized) writing into `out` using the plan's precomputed tables.
pub fn FftPlan::ifft_into(
  self : FftPlan,
  input : Array[@complex.Complex],
  out : Array[@complex.Complex],
) -> Unit raise @numeric.NumericError {
  let n = self.n
  if input.length() != n || out.length() != n {
    raise @numeric.InvalidDimension("FftPlan::ifft_into: length mismatch")
  }
  let br = self.bitrev
  let re = self.work_re
  let im = self.work_im
  for i = 0; i < n; i = i + 1 {
    let z = input.unsafe_get(i)
    let j = br.unsafe_get(i)
    re.unsafe_set(j, z.re)
    im.unsafe_set(j, z.im)
  }
  self.exec_bitrev_split(re, im, true)
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(
      i,
      @complex.Complex::new(re.unsafe_get(i) * inv_n, im.unsafe_get(i) * inv_n),
    )
  }
}
