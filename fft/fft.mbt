///|
/// Fast Fourier Transform (FFT/IFFT, RFFT/IRFFT, 2D & 3D FFT) for arbitrary lengths.
/// Uses cached Radix-4/Radix-2 Cooley-Tukey plans for powers of 2, Stockham mixed-radix
/// 2/3/4/5 for 5-smooth sizes, and split-buffer Bluestein Chirp-Z for arbitrary lengths
/// (O(N log N) for all N >= 1, zero boxed Complex intermediates).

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
fn is_5smooth(n : Int) -> Bool {
  if n <= 1 {
    return true
  }
  let mut x = n
  while (x & 1) == 0 {
    x = x >> 1
  }
  while x % 3 == 0 {
    x = x / 3
  }
  while x % 5 == 0 {
    x = x / 5
  }
  x == 1
}

///|
/// Stockham auto-sort mixed-radix 2/3/4/5 FFT on split `FixedArray[Double]` buffers `(re, im)`.
/// Unscaled on inverse; requires `is_5smooth(n)` and `n >= 2`.
fn fft_stockham_5smooth_split(
  re : FixedArray[Double],
  im : FixedArray[Double],
  n : Int,
  inverse : Bool,
) -> Unit {
  let sign = if inverse { 1.0 } else { -1.0 }
  let tmp_re = FixedArray::make(n, 0.0)
  let tmp_im = FixedArray::make(n, 0.0)
  let mut src_re = re
  let mut src_im = im
  let mut dst_re = tmp_re
  let mut dst_im = tmp_im
  let mut s = 1
  let mut rem = n
  let s3 = sign * 0.86602540378443864676372317075294
  let c5_1 = 0.30901699437494742410229341718282
  let c5_2 = -0.80901699437494742410229341718282
  let s5_1 = sign * 0.95105651629515357211643933337938
  let s5_2 = sign * 0.58778525229247312916870595463907
  while rem > 1 {
    let r = if rem % 4 == 0 {
      4
    } else if rem % 2 == 0 {
      2
    } else if rem % 3 == 0 {
      3
    } else {
      5
    }
    let m = rem / r
    let rs = r * s
    let ms = m * s
    let ang_step = sign * @numeric.TAU / rs.to_double()
    let step_c = @math.cos(ang_step)
    let step_s = @math.sin(ang_step)
    let mut w1r = 1.0
    let mut w1i = 0.0
    if r == 2 {
      for j = 0; j < s; j = j + 1 {
        if j > 0 {
          if (j & 63) == 0 {
            let a = ang_step * j.to_double()
            w1r = @math.cos(a)
            w1i = @math.sin(a)
          } else {
            let nr = w1r * step_c - w1i * step_s
            w1i = w1r * step_s + w1i * step_c
            w1r = nr
          }
        }
        for q = 0; q < m; q = q + 1 {
          let i0 = q * s + j
          let i1 = i0 + ms
          let a0r = src_re.unsafe_get(i0)
          let a0i = src_im.unsafe_get(i0)
          let x1r = src_re.unsafe_get(i1)
          let x1i = src_im.unsafe_get(i1)
          let a1r = x1r * w1r - x1i * w1i
          let a1i = x1r * w1i + x1i * w1r
          let o0 = q * rs + j
          let o1 = o0 + s
          dst_re.unsafe_set(o0, a0r + a1r)
          dst_im.unsafe_set(o0, a0i + a1i)
          dst_re.unsafe_set(o1, a0r - a1r)
          dst_im.unsafe_set(o1, a0i - a1i)
        }
      }
    } else if r == 4 {
      let ms2 = ms << 1
      let ms3 = ms + ms2
      let s2 = s << 1
      let s3_off = s + s2
      for j = 0; j < s; j = j + 1 {
        if j > 0 {
          if (j & 63) == 0 {
            let a = ang_step * j.to_double()
            w1r = @math.cos(a)
            w1i = @math.sin(a)
          } else {
            let nr = w1r * step_c - w1i * step_s
            w1i = w1r * step_s + w1i * step_c
            w1r = nr
          }
        }
        let w2r = w1r * w1r - w1i * w1i
        let w2i = 2.0 * w1r * w1i
        let w3r = w1r * w2r - w1i * w2i
        let w3i = w1r * w2i + w1i * w2r
        for q = 0; q < m; q = q + 1 {
          let i0 = q * s + j
          let a0r = src_re.unsafe_get(i0)
          let a0i = src_im.unsafe_get(i0)
          let x1r = src_re.unsafe_get(i0 + ms)
          let x1i = src_im.unsafe_get(i0 + ms)
          let x2r = src_re.unsafe_get(i0 + ms2)
          let x2i = src_im.unsafe_get(i0 + ms2)
          let x3r = src_re.unsafe_get(i0 + ms3)
          let x3i = src_im.unsafe_get(i0 + ms3)
          let a1r = x1r * w1r - x1i * w1i
          let a1i = x1r * w1i + x1i * w1r
          let a2r = x2r * w2r - x2i * w2i
          let a2i = x2r * w2i + x2i * w2r
          let a3r = x3r * w3r - x3i * w3i
          let a3i = x3r * w3i + x3i * w3r
          let t0r = a0r + a2r
          let t0i = a0i + a2i
          let t1r = a0r - a2r
          let t1i = a0i - a2i
          let t2r = a1r + a3r
          let t2i = a1i + a3i
          let t3r = a1r - a3r
          let t3i = a1i - a3i
          let jt3r = -sign * t3i
          let jt3i = sign * t3r
          let o0 = q * rs + j
          dst_re.unsafe_set(o0, t0r + t2r)
          dst_im.unsafe_set(o0, t0i + t2i)
          dst_re.unsafe_set(o0 + s, t1r + jt3r)
          dst_im.unsafe_set(o0 + s, t1i + jt3i)
          dst_re.unsafe_set(o0 + s2, t0r - t2r)
          dst_im.unsafe_set(o0 + s2, t0i - t2i)
          dst_re.unsafe_set(o0 + s3_off, t1r - jt3r)
          dst_im.unsafe_set(o0 + s3_off, t1i - jt3i)
        }
      }
    } else if r == 3 {
      let ms2 = ms << 1
      let s2 = s << 1
      for j = 0; j < s; j = j + 1 {
        if j > 0 {
          if (j & 63) == 0 {
            let a = ang_step * j.to_double()
            w1r = @math.cos(a)
            w1i = @math.sin(a)
          } else {
            let nr = w1r * step_c - w1i * step_s
            w1i = w1r * step_s + w1i * step_c
            w1r = nr
          }
        }
        let w2r = w1r * w1r - w1i * w1i
        let w2i = 2.0 * w1r * w1i
        for q = 0; q < m; q = q + 1 {
          let i0 = q * s + j
          let a0r = src_re.unsafe_get(i0)
          let a0i = src_im.unsafe_get(i0)
          let x1r = src_re.unsafe_get(i0 + ms)
          let x1i = src_im.unsafe_get(i0 + ms)
          let x2r = src_re.unsafe_get(i0 + ms2)
          let x2i = src_im.unsafe_get(i0 + ms2)
          let a1r = x1r * w1r - x1i * w1i
          let a1i = x1r * w1i + x1i * w1r
          let a2r = x2r * w2r - x2i * w2i
          let a2i = x2r * w2i + x2i * w2r
          let t1r = a1r + a2r
          let t1i = a1i + a2i
          let t2r = a1r - a2r
          let t2i = a1i - a2i
          let m1r = a0r - 0.5 * t1r
          let m1i = a0i - 0.5 * t1i
          let m2r = -s3 * t2i
          let m2i = s3 * t2r
          let o0 = q * rs + j
          dst_re.unsafe_set(o0, a0r + t1r)
          dst_im.unsafe_set(o0, a0i + t1i)
          dst_re.unsafe_set(o0 + s, m1r + m2r)
          dst_im.unsafe_set(o0 + s, m1i + m2i)
          dst_re.unsafe_set(o0 + s2, m1r - m2r)
          dst_im.unsafe_set(o0 + s2, m1i - m2i)
        }
      }
    } else {
      // r == 5
      let ms2 = ms << 1
      let ms3 = ms + ms2
      let ms4 = ms2 << 1
      let s2 = s << 1
      let s3_off = s + s2
      let s4 = s2 << 1
      for j = 0; j < s; j = j + 1 {
        if j > 0 {
          if (j & 63) == 0 {
            let a = ang_step * j.to_double()
            w1r = @math.cos(a)
            w1i = @math.sin(a)
          } else {
            let nr = w1r * step_c - w1i * step_s
            w1i = w1r * step_s + w1i * step_c
            w1r = nr
          }
        }
        let w2r = w1r * w1r - w1i * w1i
        let w2i = 2.0 * w1r * w1i
        let w3r = w1r * w2r - w1i * w2i
        let w3i = w1r * w2i + w1i * w2r
        let w4r = w2r * w2r - w2i * w2i
        let w4i = 2.0 * w2r * w2i
        for q = 0; q < m; q = q + 1 {
          let i0 = q * s + j
          let a0r = src_re.unsafe_get(i0)
          let a0i = src_im.unsafe_get(i0)
          let x1r = src_re.unsafe_get(i0 + ms)
          let x1i = src_im.unsafe_get(i0 + ms)
          let x2r = src_re.unsafe_get(i0 + ms2)
          let x2i = src_im.unsafe_get(i0 + ms2)
          let x3r = src_re.unsafe_get(i0 + ms3)
          let x3i = src_im.unsafe_get(i0 + ms3)
          let x4r = src_re.unsafe_get(i0 + ms4)
          let x4i = src_im.unsafe_get(i0 + ms4)
          let a1r = x1r * w1r - x1i * w1i
          let a1i = x1r * w1i + x1i * w1r
          let a2r = x2r * w2r - x2i * w2i
          let a2i = x2r * w2i + x2i * w2r
          let a3r = x3r * w3r - x3i * w3i
          let a3i = x3r * w3i + x3i * w3r
          let a4r = x4r * w4r - x4i * w4i
          let a4i = x4r * w4i + x4i * w4r
          let t1r = a1r + a4r
          let t1i = a1i + a4i
          let t2r = a2r + a3r
          let t2i = a2i + a3i
          let t3r = a1r - a4r
          let t3i = a1i - a4i
          let t4r = a2r - a3r
          let t4i = a2i - a3i
          let m1r = a0r + c5_1 * t1r + c5_2 * t2r
          let m1i = a0i + c5_1 * t1i + c5_2 * t2i
          let m2r = a0r + c5_2 * t1r + c5_1 * t2r
          let m2i = a0i + c5_2 * t1i + c5_1 * t2i
          let u1r = -(s5_1 * t3i + s5_2 * t4i)
          let u1i = s5_1 * t3r + s5_2 * t4r
          let u2r = -(s5_2 * t3i - s5_1 * t4i)
          let u2i = s5_2 * t3r - s5_1 * t4r
          let o0 = q * rs + j
          dst_re.unsafe_set(o0, a0r + t1r + t2r)
          dst_im.unsafe_set(o0, a0i + t1i + t2i)
          dst_re.unsafe_set(o0 + s, m1r + u1r)
          dst_im.unsafe_set(o0 + s, m1i + u1i)
          dst_re.unsafe_set(o0 + s4, m1r - u1r)
          dst_im.unsafe_set(o0 + s4, m1i - u1i)
          dst_re.unsafe_set(o0 + s2, m2r + u2r)
          dst_im.unsafe_set(o0 + s2, m2i + u2i)
          dst_re.unsafe_set(o0 + s3_off, m2r - u2r)
          dst_im.unsafe_set(o0 + s3_off, m2i - u2i)
        }
      }
    }
    let tr = src_re
    src_re = dst_re
    dst_re = tr
    let ti = src_im
    src_im = dst_im
    dst_im = ti
    s = rs
    rem = m
  }
  if !physical_equal(src_re, re) {
    for i = 0; i < n; i = i + 1 {
      re.unsafe_set(i, src_re.unsafe_get(i))
      im.unsafe_set(i, src_im.unsafe_get(i))
    }
  }
}

///|
/// Fast split-buffer Bluestein Chirp-Z FFT for arbitrary length `n` in O(N log N).
/// Uses a single cached power-of-2 `FftPlan` and reset-every-32 multiplicative chirp recurrence.
fn fft_bluestein_split(
  re : FixedArray[Double],
  im : FixedArray[Double],
  n : Int,
  inverse : Bool,
) -> Unit {
  let m = next_pow2(2 * n - 1)
  let sign = if inverse { 1.0 } else { -1.0 }
  let ch_re = FixedArray::make(n, 0.0)
  let ch_im = FixedArray::make(n, 0.0)
  let two_n = (2 * n).to_int64()
  let pi_over_n = sign * @numeric.PI / n.to_double()
  let step_ang = sign * @numeric.TAU / n.to_double()
  let step_c = @math.cos(step_ang)
  let step_s = @math.sin(step_ang)
  let mut cr = 1.0
  let mut ci = 0.0
  let mut dr = @math.cos(pi_over_n)
  let mut di = @math.sin(pi_over_n)
  for k = 0; k < n; k = k + 1 {
    if k > 0 && (k & 31) == 0 {
      let kk = (k.to_int64() * k.to_int64() % two_n).to_double()
      let a = pi_over_n * kk
      cr = @math.cos(a)
      ci = @math.sin(a)
      let d_idx = ((2 * k + 1).to_int64() % two_n).to_double()
      let da = pi_over_n * d_idx
      dr = @math.cos(da)
      di = @math.sin(da)
    }
    ch_re.unsafe_set(k, cr)
    ch_im.unsafe_set(k, ci)
    let ncr = cr * dr - ci * di
    ci = cr * di + ci * dr
    cr = ncr
    let ndr = dr * step_c - di * step_s
    di = dr * step_s + di * step_c
    dr = ndr
  }
  let plan = get_cached_plan(m)
  let br = plan.bitrev
  let a_re = FixedArray::make(m, 0.0)
  let a_im = FixedArray::make(m, 0.0)
  let b_re = FixedArray::make(m, 0.0)
  let b_im = FixedArray::make(m, 0.0)
  for k = 0; k < n; k = k + 1 {
    let xr = re.unsafe_get(k)
    let xi = im.unsafe_get(k)
    let wr = ch_re.unsafe_get(k)
    let wi = ch_im.unsafe_get(k)
    let j = br.unsafe_get(k)
    a_re.unsafe_set(j, xr * wr - xi * wi)
    a_im.unsafe_set(j, xr * wi + xi * wr)
  }
  b_re.unsafe_set(br.unsafe_get(0), ch_re.unsafe_get(0))
  b_im.unsafe_set(br.unsafe_get(0), -ch_im.unsafe_get(0))
  for k = 1; k < n; k = k + 1 {
    let wr = ch_re.unsafe_get(k)
    let wi = -ch_im.unsafe_get(k)
    let j1 = br.unsafe_get(k)
    let j2 = br.unsafe_get(m - k)
    b_re.unsafe_set(j1, wr)
    b_im.unsafe_set(j1, wi)
    b_re.unsafe_set(j2, wr)
    b_im.unsafe_set(j2, wi)
  }
  plan.exec_bitrev_split_fwd(a_re, a_im)
  plan.exec_bitrev_split_fwd(b_re, b_im)
  // Multiply a * b and bit-reverse directly into b for inverse FFT
  for k = 0; k < m; k = k + 1 {
    let ar = a_re.unsafe_get(k)
    let ai = a_im.unsafe_get(k)
    let bkr = b_re.unsafe_get(k)
    let bki = b_im.unsafe_get(k)
    a_re.unsafe_set(k, ar * bkr - ai * bki)
    a_im.unsafe_set(k, ar * bki + ai * bkr)
  }
  plan.transform_split_unscaled(a_re, a_im, true)
  let inv_m = 1.0 / m.to_double()
  for k = 0; k < n; k = k + 1 {
    let ar = a_re.unsafe_get(k) * inv_m
    let ai = a_im.unsafe_get(k) * inv_m
    let wr = ch_re.unsafe_get(k)
    let wi = ch_im.unsafe_get(k)
    re.unsafe_set(k, ar * wr - ai * wi)
    im.unsafe_set(k, ar * wi + ai * wr)
  }
}

///|
/// Unified arbitrary-length split-buffer FFT (unscaled on inverse).
fn fft_split_general(
  re : FixedArray[Double],
  im : FixedArray[Double],
  n : Int,
  inverse : Bool,
) -> Unit {
  if n <= 1 {
    return
  }
  if is_pow2(n) {
    get_cached_plan(n).transform_split_unscaled(re, im, inverse)
  } else if is_5smooth(n) {
    fft_stockham_5smooth_split(re, im, n, inverse)
  } else {
    fft_bluestein_split(re, im, n, inverse)
  }
}

///|
/// Split-buffer real-to-complex forward FFT for arbitrary `n >= 1`:
/// writes the `n / 2 + 1` non-negative frequency bins into `(out_re, out_im)`.
/// Uses half-length complex packing for all even `n` and cached quarter-wave twiddles for pow2 `n`.
fn rfft_split_from_fixed(
  src : FixedArray[Double],
  n : Int,
  out_re : FixedArray[Double],
  out_im : FixedArray[Double],
  work_re : FixedArray[Double],
  work_im : FixedArray[Double],
) -> Unit {
  if n == 1 {
    out_re.unsafe_set(0, src.unsafe_get(0))
    out_im.unsafe_set(0, 0.0)
    return
  }
  if (n & 1) == 0 {
    let m = n >> 1
    if is_pow2(m) {
      let plan_m = get_cached_plan(m)
      let br = plan_m.bitrev
      for k = 0; k < m; k = k + 1 {
        let j = br.unsafe_get(k)
        work_re.unsafe_set(j, src.unsafe_get(2 * k))
        work_im.unsafe_set(j, src.unsafe_get(2 * k + 1))
      }
      plan_m.exec_bitrev_split_fwd(work_re, work_im)
      let z0r = work_re.unsafe_get(0)
      let z0i = work_im.unsafe_get(0)
      out_re.unsafe_set(0, z0r + z0i)
      out_im.unsafe_set(0, 0.0)
      out_re.unsafe_set(m, z0r - z0i)
      out_im.unsafe_set(m, 0.0)
      let half_m = m >> 1
      if half_m >= 1 {
        let plan_n = get_cached_plan(n)
        let cos_tbl = plan_n.cos_fwd
        let sin_tbl = plan_n.sin_fwd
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
          let wr = cos_tbl.unsafe_get(k)
          let wi = sin_tbl.unsafe_get(k)
          let wor = wr * or_ - wi * oi
          let woi = wr * oi + wi * or_
          out_re.unsafe_set(k, er + wor)
          out_im.unsafe_set(k, ei + woi)
          out_re.unsafe_set(mk, er - wor)
          out_im.unsafe_set(mk, -(ei - woi))
        }
        // k == half_m: wr = 0, wi = -1 -> (zkr, -zki)
        out_re.unsafe_set(half_m, work_re.unsafe_get(half_m))
        out_im.unsafe_set(half_m, -work_im.unsafe_get(half_m))
      }
      return
    }
    // Non-pow2 even n: half-length complex FFT via Stockham/Bluestein + twiddle recurrence
    for k = 0; k < m; k = k + 1 {
      work_re.unsafe_set(k, src.unsafe_get(2 * k))
      work_im.unsafe_set(k, src.unsafe_get(2 * k + 1))
    }
    fft_split_general(work_re, work_im, m, false)
    let z0r = work_re.unsafe_get(0)
    let z0i = work_im.unsafe_get(0)
    out_re.unsafe_set(0, z0r + z0i)
    out_im.unsafe_set(0, 0.0)
    out_re.unsafe_set(m, z0r - z0i)
    out_im.unsafe_set(m, 0.0)
    let ang_step = -@numeric.TAU / n.to_double()
    let step_c = @math.cos(ang_step)
    let step_s = @math.sin(ang_step)
    let mut wr = 1.0
    let mut wi = 0.0
    let half_m = m / 2
    for k = 1; k <= half_m; k = k + 1 {
      if (k & 63) == 0 {
        let a = ang_step * k.to_double()
        wr = @math.cos(a)
        wi = @math.sin(a)
      } else {
        let nr = wr * step_c - wi * step_s
        wi = wr * step_s + wi * step_c
        wr = nr
      }
      let mk = m - k
      let zkr = work_re.unsafe_get(k)
      let zki = work_im.unsafe_get(k)
      let zmr = work_re.unsafe_get(mk)
      let zmi = work_im.unsafe_get(mk)
      let er = 0.5 * (zkr + zmr)
      let ei = 0.5 * (zki - zmi)
      let or_ = 0.5 * (zki + zmi)
      let oi = 0.5 * (zmr - zkr)
      let wor = wr * or_ - wi * oi
      let woi = wr * oi + wi * or_
      out_re.unsafe_set(k, er + wor)
      out_im.unsafe_set(k, ei + woi)
      if k != mk {
        out_re.unsafe_set(mk, er - wor)
        out_im.unsafe_set(mk, -(ei - woi))
      }
    }
    return
  }
  // Odd n: full-length real split FFT
  for k = 0; k < n; k = k + 1 {
    work_re.unsafe_set(k, src.unsafe_get(k))
    work_im.unsafe_set(k, 0.0)
  }
  fft_split_general(work_re, work_im, n, false)
  let half = n / 2 + 1
  for k = 0; k < half; k = k + 1 {
    out_re.unsafe_set(k, work_re.unsafe_get(k))
    out_im.unsafe_set(k, work_im.unsafe_get(k))
  }
}

///|
/// Split-buffer complex-to-real inverse FFT for arbitrary `n >= 1`:
/// reads `spec_len` Hermitian bins from `(spec_re, spec_im)` and writes `n` real samples into `out`.
/// Zero intermediate array copies on even power-of-2 sizes.
fn irfft_split_into_fixed(
  spec_re : FixedArray[Double],
  spec_im : FixedArray[Double],
  spec_len : Int,
  n : Int,
  out : FixedArray[Double],
  work_re : FixedArray[Double],
  work_im : FixedArray[Double],
) -> Unit {
  if n == 1 {
    out.unsafe_set(0, spec_re.unsafe_get(0))
    return
  }
  let half = n >> 1
  if (n & 1) == 0 && spec_len >= half + 1 {
    if is_pow2(half) {
      let plan_h = get_cached_plan(half)
      let br = plan_h.bitrev
      let x0r = spec_re.unsafe_get(0)
      let xmr = spec_re.unsafe_get(half)
      work_re.unsafe_set(0, 0.5 * (x0r + xmr))
      work_im.unsafe_set(0, 0.5 * (x0r - xmr))
      let q_h = half >> 1
      if q_h >= 1 {
        let plan_n = get_cached_plan(n)
        let cos_tbl = plan_n.cos_fwd
        let sin_tbl = plan_n.sin_fwd
        for k = 1; k < q_h; k = k + 1 {
          let mk = half - k
          let xkr = spec_re.unsafe_get(k)
          let xki = spec_im.unsafe_get(k)
          let xmr_ = spec_re.unsafe_get(mk)
          let xmi_ = spec_im.unsafe_get(mk)
          let er = 0.5 * (xkr + xmr_)
          let ei = 0.5 * (xki - xmi_)
          let dr = 0.5 * (xkr - xmr_)
          let di = 0.5 * (xki + xmi_)
          let wr = cos_tbl.unsafe_get(k)
          let wi = -sin_tbl.unsafe_get(k)
          let or_ = wr * dr - wi * di
          let oi = wr * di + wi * dr
          let jk = br.unsafe_get(k)
          let jmk = br.unsafe_get(mk)
          work_re.unsafe_set(jk, er - oi)
          work_im.unsafe_set(jk, ei + or_)
          work_re.unsafe_set(jmk, er + oi)
          work_im.unsafe_set(jmk, -ei + or_)
        }
        let jq = br.unsafe_get(q_h)
        work_re.unsafe_set(jq, spec_re.unsafe_get(q_h))
        work_im.unsafe_set(jq, -spec_im.unsafe_get(q_h))
      }
      plan_h.exec_bitrev_split_inv(work_re, work_im)
      let inv_half = 1.0 / half.to_double()
      for k = 0; k < half; k = k + 1 {
        out.unsafe_set(2 * k, work_re.unsafe_get(k) * inv_half)
        out.unsafe_set(2 * k + 1, work_im.unsafe_get(k) * inv_half)
      }
      return
    }
    // Non-pow2 even n: half-length inverse packing
    let x0r = spec_re.unsafe_get(0)
    let xmr = spec_re.unsafe_get(half)
    work_re.unsafe_set(0, 0.5 * (x0r + xmr))
    work_im.unsafe_set(0, 0.5 * (x0r - xmr))
    let ang_step = @numeric.TAU / n.to_double()
    let step_c = @math.cos(ang_step)
    let step_s = @math.sin(ang_step)
    let mut wr = 1.0
    let mut wi = 0.0
    let q_h = half / 2
    for k = 1; k <= q_h; k = k + 1 {
      if (k & 63) == 0 {
        let a = ang_step * k.to_double()
        wr = @math.cos(a)
        wi = @math.sin(a)
      } else {
        let nr = wr * step_c - wi * step_s
        wi = wr * step_s + wi * step_c
        wr = nr
      }
      let mk = half - k
      let xkr = spec_re.unsafe_get(k)
      let xki = spec_im.unsafe_get(k)
      let xmr_ = spec_re.unsafe_get(mk)
      let xmi_ = spec_im.unsafe_get(mk)
      let er = 0.5 * (xkr + xmr_)
      let ei = 0.5 * (xki - xmi_)
      let dr = 0.5 * (xkr - xmr_)
      let di = 0.5 * (xki + xmi_)
      let or_ = wr * dr - wi * di
      let oi = wr * di + wi * dr
      work_re.unsafe_set(k, er - oi)
      work_im.unsafe_set(k, ei + or_)
      if k != mk {
        work_re.unsafe_set(mk, er + oi)
        work_im.unsafe_set(mk, -ei + or_)
      }
    }
    fft_split_general(work_re, work_im, half, true)
    let inv_half = 1.0 / half.to_double()
    for k = 0; k < half; k = k + 1 {
      out.unsafe_set(2 * k, work_re.unsafe_get(k) * inv_half)
      out.unsafe_set(2 * k + 1, work_im.unsafe_get(k) * inv_half)
    }
    return
  }
  // General odd n or truncated spectrum
  for i = 0; i < n; i = i + 1 {
    work_re.unsafe_set(i, 0.0)
    work_im.unsafe_set(i, 0.0)
  }
  let half_bins = n / 2 + 1
  let limit = if spec_len < half_bins { spec_len } else { half_bins }
  for i = 0; i < limit; i = i + 1 {
    work_re.unsafe_set(i, spec_re.unsafe_get(i))
    work_im.unsafe_set(i, spec_im.unsafe_get(i))
  }
  for i = 1; i < limit; i = i + 1 {
    let mirror = n - i
    if mirror >= half_bins && mirror < n {
      work_re.unsafe_set(mirror, spec_re.unsafe_get(i))
      work_im.unsafe_set(mirror, -spec_im.unsafe_get(i))
    }
  }
  fft_split_general(work_re, work_im, n, true)
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, work_re.unsafe_get(i) * inv_n)
  }
}

///|
/// In-place Radix-4/Radix-2 Cooley-Tukey FFT (`inverse=false` for forward, `inverse=true` for backward, unscaled).
fn fft_radix2_raw(buf : Array[@complex.Complex], inverse : Bool) -> Unit {
  let n = buf.length()
  if n <= 1 {
    return
  }
  let plan = get_cached_plan(n)
  let br = plan.bitrev
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let z = buf.unsafe_get(i)
    let j = br.unsafe_get(i)
    re.unsafe_set(j, z.re)
    im.unsafe_set(j, z.im)
  }
  plan.exec_bitrev_split(re, im, inverse)
  for i = 0; i < n; i = i + 1 {
    buf.unsafe_set(i, @complex.Complex::new(re.unsafe_get(i), im.unsafe_get(i)))
  }
}

///|
/// In-place 1D forward FFT for power-of-2 length arrays.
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
  let plan = get_cached_plan(n)
  let br = plan.bitrev
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let z = buf.unsafe_get(i)
    let j = br.unsafe_get(i)
    re.unsafe_set(j, z.re)
    im.unsafe_set(j, z.im)
  }
  plan.exec_bitrev_split_inv(re, im)
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    buf.unsafe_set(
      i,
      @complex.Complex::new(re.unsafe_get(i) * inv_n, im.unsafe_get(i) * inv_n),
    )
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
    let plan = get_cached_plan(n)
    let br = plan.bitrev
    let re = FixedArray::make(n, 0.0)
    let im = FixedArray::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let z = input.unsafe_get(i)
      let j = br.unsafe_get(i)
      re.unsafe_set(j, z.re)
      im.unsafe_set(j, z.im)
    }
    plan.exec_bitrev_split_fwd(re, im)
    return Array::makei(n, fn(i) {
      @complex.Complex::new(re.unsafe_get(i), im.unsafe_get(i))
    })
  }
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let z = input.unsafe_get(i)
    re.unsafe_set(i, z.re)
    im.unsafe_set(i, z.im)
  }
  fft_split_general(re, im, n, false)
  Array::makei(n, fn(i) {
    @complex.Complex::new(re.unsafe_get(i), im.unsafe_get(i))
  })
}

///|
/// 1D inverse Discrete Fourier Transform `x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+2*pi*i*k*n/N)`.
/// Supports arbitrary lengths `N >= 0`.
pub fn ifft(input : Array[@complex.Complex]) -> Array[@complex.Complex] {
  let n = input.length()
  if n <= 1 {
    return input.copy()
  }
  let inv_n = 1.0 / n.to_double()
  if is_pow2(n) {
    let plan = get_cached_plan(n)
    let br = plan.bitrev
    let re = FixedArray::make(n, 0.0)
    let im = FixedArray::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let z = input.unsafe_get(i)
      let j = br.unsafe_get(i)
      re.unsafe_set(j, z.re)
      im.unsafe_set(j, z.im)
    }
    plan.exec_bitrev_split_inv(re, im)
    return Array::makei(n, fn(i) {
      @complex.Complex::new(re.unsafe_get(i) * inv_n, im.unsafe_get(i) * inv_n)
    })
  }
  let re = FixedArray::make(n, 0.0)
  let im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let z = input.unsafe_get(i)
    re.unsafe_set(i, z.re)
    im.unsafe_set(i, z.im)
  }
  fft_split_general(re, im, n, true)
  Array::makei(n, fn(i) {
    @complex.Complex::new(re.unsafe_get(i) * inv_n, im.unsafe_get(i) * inv_n)
  })
}

///|
/// Real-input 1D FFT returning the `N/2 + 1` non-negative frequency bins.
/// Uses half-length complex packing for all even lengths and cached quarter-wave twiddles
/// for power-of-2 lengths (zero trig calls up to `N = 8192`).
pub fn rfft(input : Array[Double]) -> Array[@complex.Complex] {
  let n = input.length()
  if n == 0 {
    return []
  }
  if n == 1 {
    return [@complex.Complex::from_real(input.unsafe_get(0))]
  }
  let m = n >> 1
  if (n & 1) == 0 && is_pow2(m) {
    let plan_m = get_cached_plan(m)
    let br = plan_m.bitrev
    let re = FixedArray::make(m, 0.0)
    let im = FixedArray::make(m, 0.0)
    for k = 0; k < m; k = k + 1 {
      let j = br.unsafe_get(k)
      re.unsafe_set(j, input.unsafe_get(2 * k))
      im.unsafe_set(j, input.unsafe_get(2 * k + 1))
    }
    plan_m.exec_bitrev_split_fwd(re, im)
    let out = Array::make(m + 1, @complex.Complex::zero())
    let z0r = re.unsafe_get(0)
    let z0i = im.unsafe_get(0)
    out.unsafe_set(0, @complex.Complex::from_real(z0r + z0i))
    out.unsafe_set(m, @complex.Complex::from_real(z0r - z0i))
    let half_m = m >> 1
    if half_m >= 1 {
      let plan_n = get_cached_plan(n)
      let cos_tbl = plan_n.cos_fwd
      let sin_tbl = plan_n.sin_fwd
      for k = 1; k < half_m; k = k + 1 {
        let mk = m - k
        let zkr = re.unsafe_get(k)
        let zki = im.unsafe_get(k)
        let zmr = re.unsafe_get(mk)
        let zmi = im.unsafe_get(mk)
        let er = 0.5 * (zkr + zmr)
        let ei = 0.5 * (zki - zmi)
        let or_ = 0.5 * (zki + zmi)
        let oi = 0.5 * (zmr - zkr)
        let wr = cos_tbl.unsafe_get(k)
        let wi = sin_tbl.unsafe_get(k)
        let wor = wr * or_ - wi * oi
        let woi = wr * oi + wi * or_
        out.unsafe_set(k, @complex.Complex::new(er + wor, ei + woi))
        out.unsafe_set(mk, @complex.Complex::new(er - wor, -(ei - woi)))
      }
      out.unsafe_set(
        half_m,
        @complex.Complex::new(re.unsafe_get(half_m), -im.unsafe_get(half_m)),
      )
    }
    return out
  }
  let src = FixedArray::makei(n, fn(i) { input.unsafe_get(i) })
  let out_len = m + 1
  let out_re = FixedArray::make(out_len, 0.0)
  let out_im = FixedArray::make(out_len, 0.0)
  let work_len = if (n & 1) == 0 { m } else { n }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  rfft_split_from_fixed(src, n, out_re, out_im, work_re, work_im)
  Array::makei(out_len, fn(i) {
    @complex.Complex::new(out_re.unsafe_get(i), out_im.unsafe_get(i))
  })
}

///|
/// Inverse of `rfft`, reconstructing a real signal of length `n` (defaults to `2*(len-1)`).
/// Uses direct bit-reversed half-length packing with cached quarter-wave twiddles (zero trig calls
/// and zero intermediate copy buffers for even power-of-2 lengths).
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
  let half = out_len >> 1
  if (out_len & 1) == 0 && is_pow2(half) && m_in >= half + 1 {
    let plan_h = get_cached_plan(half)
    let br = plan_h.bitrev
    let re = FixedArray::make(half, 0.0)
    let im = FixedArray::make(half, 0.0)
    let x0r = spectrum.unsafe_get(0).re
    let xmr = spectrum.unsafe_get(half).re
    re.unsafe_set(0, 0.5 * (x0r + xmr))
    im.unsafe_set(0, 0.5 * (x0r - xmr))
    let q_h = half >> 1
    if q_h >= 1 {
      let plan_n = get_cached_plan(out_len)
      let cos_tbl = plan_n.cos_fwd
      let sin_tbl = plan_n.sin_fwd
      for k = 1; k < q_h; k = k + 1 {
        let mk = half - k
        let xk = spectrum.unsafe_get(k)
        let xmk = spectrum.unsafe_get(mk)
        let er = 0.5 * (xk.re + xmk.re)
        let ei = 0.5 * (xk.im - xmk.im)
        let dr = 0.5 * (xk.re - xmk.re)
        let di = 0.5 * (xk.im + xmk.im)
        let wr = cos_tbl.unsafe_get(k)
        let wi = -sin_tbl.unsafe_get(k)
        let or_ = wr * dr - wi * di
        let oi = wr * di + wi * dr
        let jk = br.unsafe_get(k)
        let jmk = br.unsafe_get(mk)
        re.unsafe_set(jk, er - oi)
        im.unsafe_set(jk, ei + or_)
        re.unsafe_set(jmk, er + oi)
        im.unsafe_set(jmk, -ei + or_)
      }
      let xq = spectrum.unsafe_get(q_h)
      let jq = br.unsafe_get(q_h)
      re.unsafe_set(jq, xq.re)
      im.unsafe_set(jq, -xq.im)
    }
    plan_h.exec_bitrev_split_inv(re, im)
    let inv_half = 1.0 / half.to_double()
    let out = Array::make(out_len, 0.0)
    for k = 0; k < half; k = k + 1 {
      out.unsafe_set(2 * k, re.unsafe_get(k) * inv_half)
      out.unsafe_set(2 * k + 1, im.unsafe_get(k) * inv_half)
    }
    return out
  }
  let spec_re = FixedArray::make(m_in, 0.0)
  let spec_im = FixedArray::make(m_in, 0.0)
  for i = 0; i < m_in; i = i + 1 {
    let z = spectrum.unsafe_get(i)
    spec_re.unsafe_set(i, z.re)
    spec_im.unsafe_set(i, z.im)
  }
  let work_len = if (out_len & 1) == 0 && m_in >= half + 1 { half } else { out_len }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  let out_f = FixedArray::make(out_len, 0.0)
  irfft_split_into_fixed(spec_re, spec_im, m_in, out_len, out_f, work_re, work_im)
  Array::makei(out_len, fn(i) { out_f.unsafe_get(i) })
}

///|
/// Fast 2D FFT / IFFT using cached plans over contiguous flat `FixedArray[Double]`
/// buffers for both power-of-2 and arbitrary dimensions (zero boxed Complex intermediates).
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
  if cols == 0 {
    return Array::makei(rows, fn(_) { [] })
  }
  let re = FixedArray::make(rows * cols, 0.0)
  let im = FixedArray::make(rows * cols, 0.0)
  let r_re = FixedArray::make(cols, 0.0)
  let r_im = FixedArray::make(cols, 0.0)
  let row_pow2 = is_pow2(cols)
  let col_pow2 = is_pow2(rows)
  let row_plan : FftPlan? = if row_pow2 { Some(get_cached_plan(cols)) } else { None }
  let col_plan : FftPlan? = if col_pow2 { Some(get_cached_plan(rows)) } else { None }
  for r = 0; r < rows; r = r + 1 {
    let gr = grid.unsafe_get(r)
    match row_plan {
      Some(p) => {
        let br = p.bitrev
        for c = 0; c < cols; c = c + 1 {
          let z = gr.unsafe_get(c)
          let j = br.unsafe_get(c)
          r_re.unsafe_set(j, z.re)
          r_im.unsafe_set(j, z.im)
        }
        p.exec_bitrev_split(r_re, r_im, inverse)
      }
      None => {
        for c = 0; c < cols; c = c + 1 {
          let z = gr.unsafe_get(c)
          r_re.unsafe_set(c, z.re)
          r_im.unsafe_set(c, z.im)
        }
        fft_split_general(r_re, r_im, cols, inverse)
      }
    }
    let off = r * cols
    for c = 0; c < cols; c = c + 1 {
      re.unsafe_set(off + c, r_re.unsafe_get(c))
      im.unsafe_set(off + c, r_im.unsafe_get(c))
    }
  }
  let out = Array::makei(rows, fn(_) {
    Array::make(cols, @complex.Complex::zero())
  })
  let c_re = FixedArray::make(rows, 0.0)
  let c_im = FixedArray::make(rows, 0.0)
  let scale = if inverse { 1.0 / (rows * cols).to_double() } else { 1.0 }
  for c = 0; c < cols; c = c + 1 {
    match col_plan {
      Some(p) => {
        let br = p.bitrev
        for r = 0; r < rows; r = r + 1 {
          let j = br.unsafe_get(r)
          c_re.unsafe_set(j, re.unsafe_get(r * cols + c))
          c_im.unsafe_set(j, im.unsafe_get(r * cols + c))
        }
        p.exec_bitrev_split(c_re, c_im, inverse)
      }
      None => {
        for r = 0; r < rows; r = r + 1 {
          c_re.unsafe_set(r, re.unsafe_get(r * cols + c))
          c_im.unsafe_set(r, im.unsafe_get(r * cols + c))
        }
        fft_split_general(c_re, c_im, rows, inverse)
      }
    }
    if inverse {
      for r = 0; r < rows; r = r + 1 {
        out.unsafe_get(r).unsafe_set(
          c,
          @complex.Complex::new(
            c_re.unsafe_get(r) * scale,
            c_im.unsafe_get(r) * scale,
          ),
        )
      }
    } else {
      for r = 0; r < rows; r = r + 1 {
        out.unsafe_get(r).unsafe_set(
          c,
          @complex.Complex::new(c_re.unsafe_get(r), c_im.unsafe_get(r)),
        )
      }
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
/// Fast 3D FFT / IFFT over a `nx x ny x nz` volume:
/// unpacks once into flat split `FixedArray[Double]` `(re, im)`, reuses at most 3
/// cached `FftPlan`s across z/y/x axes with reusable 1D scratch, and packs once.
fn fft3_impl(
  vol : Array[Array[Array[@complex.Complex]]],
  inverse : Bool,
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
  for x = 0; x < nx; x = x + 1 {
    let slice = vol.unsafe_get(x)
    if slice.length() != ny {
      raise @numeric.InvalidDimension("fft3: ragged slice \{x}")
    }
    for y = 0; y < ny; y = y + 1 {
      if slice.unsafe_get(y).length() != nz {
        raise @numeric.InvalidDimension("fft3: ragged row (\{x}, \{y})")
      }
    }
  }
  if nz == 0 {
    return Array::makei(nx, fn(_) { Array::makei(ny, fn(_) { [] }) })
  }
  let nyz = ny * nz
  let total = nx * nyz
  let re = FixedArray::make(total, 0.0)
  let im = FixedArray::make(total, 0.0)
  let plan_z : FftPlan? = if is_pow2(nz) { Some(get_cached_plan(nz)) } else { None }
  let plan_y : FftPlan? = if is_pow2(ny) { Some(get_cached_plan(ny)) } else { None }
  let plan_x : FftPlan? = if is_pow2(nx) { Some(get_cached_plan(nx)) } else { None }
  let z_re = FixedArray::make(nz, 0.0)
  let z_im = FixedArray::make(nz, 0.0)
  // Pass 1: unpack + 1D FFT along z-axis (contiguous)
  for x = 0; x < nx; x = x + 1 {
    let slice = vol.unsafe_get(x)
    let x_off = x * nyz
    for y = 0; y < ny; y = y + 1 {
      let row = slice.unsafe_get(y)
      match plan_z {
        Some(p) => {
          let br = p.bitrev
          for z = 0; z < nz; z = z + 1 {
            let v = row.unsafe_get(z)
            let j = br.unsafe_get(z)
            z_re.unsafe_set(j, v.re)
            z_im.unsafe_set(j, v.im)
          }
          p.exec_bitrev_split(z_re, z_im, inverse)
        }
        None => {
          for z = 0; z < nz; z = z + 1 {
            let v = row.unsafe_get(z)
            z_re.unsafe_set(z, v.re)
            z_im.unsafe_set(z, v.im)
          }
          fft_split_general(z_re, z_im, nz, inverse)
        }
      }
      let off = x_off + y * nz
      for z = 0; z < nz; z = z + 1 {
        re.unsafe_set(off + z, z_re.unsafe_get(z))
        im.unsafe_set(off + z, z_im.unsafe_get(z))
      }
    }
  }
  // Pass 2: 1D FFT along y-axis
  let y_re = FixedArray::make(ny, 0.0)
  let y_im = FixedArray::make(ny, 0.0)
  for x = 0; x < nx; x = x + 1 {
    let x_off = x * nyz
    for z = 0; z < nz; z = z + 1 {
      match plan_y {
        Some(p) => {
          let br = p.bitrev
          for y = 0; y < ny; y = y + 1 {
            let idx = x_off + y * nz + z
            let j = br.unsafe_get(y)
            y_re.unsafe_set(j, re.unsafe_get(idx))
            y_im.unsafe_set(j, im.unsafe_get(idx))
          }
          p.exec_bitrev_split(y_re, y_im, inverse)
        }
        None => {
          for y = 0; y < ny; y = y + 1 {
            let idx = x_off + y * nz + z
            y_re.unsafe_set(y, re.unsafe_get(idx))
            y_im.unsafe_set(y, im.unsafe_get(idx))
          }
          fft_split_general(y_re, y_im, ny, inverse)
        }
      }
      for y = 0; y < ny; y = y + 1 {
        let idx = x_off + y * nz + z
        re.unsafe_set(idx, y_re.unsafe_get(y))
        im.unsafe_set(idx, y_im.unsafe_get(y))
      }
    }
  }
  // Pass 3: 1D FFT along x-axis + pack output once
  let out = Array::makei(nx, fn(_) {
    Array::makei(ny, fn(_) { Array::make(nz, @complex.Complex::zero()) })
  })
  let x_re = FixedArray::make(nx, 0.0)
  let x_im = FixedArray::make(nx, 0.0)
  let scale = if inverse { 1.0 / total.to_double() } else { 1.0 }
  for y = 0; y < ny; y = y + 1 {
    let y_off = y * nz
    for z = 0; z < nz; z = z + 1 {
      let yz = y_off + z
      match plan_x {
        Some(p) => {
          let br = p.bitrev
          for x = 0; x < nx; x = x + 1 {
            let idx = x * nyz + yz
            let j = br.unsafe_get(x)
            x_re.unsafe_set(j, re.unsafe_get(idx))
            x_im.unsafe_set(j, im.unsafe_get(idx))
          }
          p.exec_bitrev_split(x_re, x_im, inverse)
        }
        None => {
          for x = 0; x < nx; x = x + 1 {
            let idx = x * nyz + yz
            x_re.unsafe_set(x, re.unsafe_get(idx))
            x_im.unsafe_set(x, im.unsafe_get(idx))
          }
          fft_split_general(x_re, x_im, nx, inverse)
        }
      }
      if inverse {
        for x = 0; x < nx; x = x + 1 {
          out.unsafe_get(x).unsafe_get(y).unsafe_set(
            z,
            @complex.Complex::new(
              x_re.unsafe_get(x) * scale,
              x_im.unsafe_get(x) * scale,
            ),
          )
        }
      } else {
        for x = 0; x < nx; x = x + 1 {
          out.unsafe_get(x).unsafe_get(y).unsafe_set(
            z,
            @complex.Complex::new(x_re.unsafe_get(x), x_im.unsafe_get(x)),
          )
        }
      }
    }
  }
  out
}

///|
/// 3D forward FFT over a `nx x ny x nz` volume.
pub fn fft3(
  vol : Array[Array[Array[@complex.Complex]]],
) -> Array[Array[Array[@complex.Complex]]] raise @numeric.NumericError {
  fft3_impl(vol, false)
}

///|
/// 3D inverse FFT over a `nx x ny x nz` volume.
pub fn ifft3(
  vol : Array[Array[Array[@complex.Complex]]],
) -> Array[Array[Array[@complex.Complex]]] raise @numeric.NumericError {
  fft3_impl(vol, true)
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
