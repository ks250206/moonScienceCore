///|
/// 2D Image & Microscopy Signal Processing (AFM / SEM / TEM / 2D XRD):
/// - Direct 2D convolution (`convolve2d`, auto-dispatching to FFT for kernels >= 49 taps)
/// - O(HW log(HW)) split-buffer 2D real FFT convolution (`fft_convolve2d`)
/// - Separable symmetric-kernel 2D Gaussian smoothing (`gaussian_filter2d`)
/// - 2D sliding-window median filter (`median_filter2d`: 3x3 & 5x5 sorting networks + Quickselect)

///|
/// Reflected boundary index matching `scipy.ndimage` `mode='reflect'` (d c b a | a b c d | d c b a).
fn reflect_index(idx : Int, len : Int) -> Int {
  if len <= 1 {
    return 0
  }
  let mut i = idx
  while i < 0 || i >= len {
    if i < 0 {
      i = -i - 1
    } else if i >= len {
      i = 2 * len - i - 1
    }
  }
  i
}

///|
/// Fast $O(HW \log(HW))$ 2D convolution via zero-padded split-buffer 2D real FFT
/// (`rfft2` / `irfft2` with reused `FftPlan`s, zero boxed Complex intermediates),
/// matching `scipy.signal.fftconvolve`.
pub fn fft_convolve2d(
  image : @matrix.Matrix,
  kernel : @matrix.Matrix,
  mode? : ConvolveMode = Full,
) -> @matrix.Matrix raise @numeric.NumericError {
  let h = image.rows()
  let w = image.cols()
  let kh = kernel.rows()
  let kw = kernel.cols()
  if h == 0 || w == 0 || kh == 0 || kw == 0 {
    raise @numeric.InvalidInput("signal::fft_convolve2d: empty image or kernel")
  }
  let full_h = h + kh - 1
  let full_w = w + kw - 1
  let (out_h, out_w, off_r, off_c) = match mode {
    Full => (full_h, full_w, 0, 0)
    Same => (h, w, (kh - 1) / 2, (kw - 1) / 2)
    Valid => {
      if h < kh || w < kw {
        raise @numeric.InvalidInput(
          "signal::fft_convolve2d: Valid mode requires image >= kernel dimensions",
        )
      }
      (h - kh + 1, w - kw + 1, kh - 1, kw - 1)
    }
  }
  let ph = @fft.next_pow2(full_h)
  let mut pw = @fft.next_pow2(full_w)
  if pw < 4 {
    pw = 4
  }
  let mh = pw >> 1
  let half_w = mh + 1
  let plan_row_half = @fft.FftPlan::new(mh)
  let (tw_c, tw_s) = build_rfft_twiddles(pw)
  let plan_col = @fft.FftPlan::new(ph)
  let img_raw = image.raw_data()
  let ker_raw = kernel.raw_data()
  let fa_re = FixedArray::make(ph * half_w, 0.0)
  let fa_im = FixedArray::make(ph * half_w, 0.0)
  let fb_re = FixedArray::make(ph * half_w, 0.0)
  let fb_im = FixedArray::make(ph * half_w, 0.0)
  let row_buf = FixedArray::make(pw, 0.0)
  let row_re = FixedArray::make(half_w, 0.0)
  let row_im = FixedArray::make(half_w, 0.0)
  let work_re = FixedArray::make(mh, 0.0)
  let work_im = FixedArray::make(mh, 0.0)
  // Step 1: Forward rfft on nonzero image rows [0 .. h-1]
  for r = 0; r < h; r = r + 1 {
    let src_off = r * w
    for c = 0; c < w; c = c + 1 {
      row_buf.unsafe_set(c, img_raw.unsafe_get(src_off + c))
    }
    for c = w; c < pw; c = c + 1 {
      row_buf.unsafe_set(c, 0.0)
    }
    rfft_pow2_split(plan_row_half, tw_c, tw_s, row_buf, pw, row_re, row_im, work_re, work_im)
    let dst_off = r * half_w
    for c = 0; c < half_w; c = c + 1 {
      fa_re.unsafe_set(dst_off + c, row_re.unsafe_get(c))
      fa_im.unsafe_set(dst_off + c, row_im.unsafe_get(c))
    }
  }
  // Step 2: Forward rfft on nonzero kernel rows [0 .. kh-1]
  for r = 0; r < kh; r = r + 1 {
    let src_off = r * kw
    for c = 0; c < kw; c = c + 1 {
      row_buf.unsafe_set(c, ker_raw.unsafe_get(src_off + c))
    }
    for c = kw; c < pw; c = c + 1 {
      row_buf.unsafe_set(c, 0.0)
    }
    rfft_pow2_split(plan_row_half, tw_c, tw_s, row_buf, pw, row_re, row_im, work_re, work_im)
    let dst_off = r * half_w
    for c = 0; c < half_w; c = c + 1 {
      fb_re.unsafe_set(dst_off + c, row_re.unsafe_get(c))
      fb_im.unsafe_set(dst_off + c, row_im.unsafe_get(c))
    }
  }
  // Step 3: Column FFTs on fa and fb, pointwise multiply, and column IFFT in one pass per column
  let ca_re = FixedArray::make(ph, 0.0)
  let ca_im = FixedArray::make(ph, 0.0)
  let cb_re = FixedArray::make(ph, 0.0)
  let cb_im = FixedArray::make(ph, 0.0)
  for c = 0; c < half_w; c = c + 1 {
    for r = 0; r < h; r = r + 1 {
      let idx = r * half_w + c
      ca_re.unsafe_set(r, fa_re.unsafe_get(idx))
      ca_im.unsafe_set(r, fa_im.unsafe_get(idx))
    }
    for r = h; r < ph; r = r + 1 {
      ca_re.unsafe_set(r, 0.0)
      ca_im.unsafe_set(r, 0.0)
    }
    for r = 0; r < kh; r = r + 1 {
      let idx = r * half_w + c
      cb_re.unsafe_set(r, fb_re.unsafe_get(idx))
      cb_im.unsafe_set(r, fb_im.unsafe_get(idx))
    }
    for r = kh; r < ph; r = r + 1 {
      cb_re.unsafe_set(r, 0.0)
      cb_im.unsafe_set(r, 0.0)
    }
    if ph > 1 {
      plan_col.transform_split_in_place(ca_re, ca_im, inverse=false)
      plan_col.transform_split_in_place(cb_re, cb_im, inverse=false)
    }
    for r = 0; r < ph; r = r + 1 {
      let ar = ca_re.unsafe_get(r)
      let ai = ca_im.unsafe_get(r)
      let br = cb_re.unsafe_get(r)
      let bi = cb_im.unsafe_get(r)
      ca_re.unsafe_set(r, ar * br - ai * bi)
      ca_im.unsafe_set(r, ar * bi + ai * br)
    }
    if ph > 1 {
      plan_col.transform_split_in_place(ca_re, ca_im, inverse=true)
    }
    for r = 0; r < out_h; r = r + 1 {
      let idx = r * half_w + c
      fa_re.unsafe_set(idx, ca_re.unsafe_get(r + off_r))
      fa_im.unsafe_set(idx, ca_im.unsafe_get(r + off_r))
    }
  }
  // Step 4: Inverse rfft on only the needed `out_h` rows -> write directly into out
  let out = @matrix.Matrix::zeros(out_h, out_w)
  let out_raw = out.raw_data()
  for r = 0; r < out_h; r = r + 1 {
    let src_off = r * half_w
    for c = 0; c < half_w; c = c + 1 {
      row_re.unsafe_set(c, fa_re.unsafe_get(src_off + c))
      row_im.unsafe_set(c, fa_im.unsafe_get(src_off + c))
    }
    irfft_pow2_split(plan_row_half, tw_c, tw_s, row_re, row_im, pw, row_buf, work_re, work_im)
    let dst_off = r * out_w
    for c = 0; c < out_w; c = c + 1 {
      out_raw.unsafe_set(dst_off + c, row_buf.unsafe_get(c + off_c))
    }
  }
  out
}

///|
/// 2D linear convolution matching `scipy.signal.convolve2d(image, kernel, mode=...)`.
/// Supports `Full`, `Same`, and `Valid` modes. Automatically dispatches to `fft_convolve2d`
/// when `kh * kw >= 49`, and uses branchless interior/border flipped-kernel convolution otherwise.
pub fn convolve2d(
  image : @matrix.Matrix,
  kernel : @matrix.Matrix,
  mode? : ConvolveMode = Full,
) -> @matrix.Matrix raise @numeric.NumericError {
  let h = image.rows()
  let w = image.cols()
  let kh = kernel.rows()
  let kw = kernel.cols()
  if h == 0 || w == 0 || kh == 0 || kw == 0 {
    raise @numeric.InvalidInput("signal::convolve2d: empty image or kernel")
  }
  let full_h = h + kh - 1
  let full_w = w + kw - 1
  let (out_h, out_w, off_r, off_c) = match mode {
    Full => (full_h, full_w, 0, 0)
    Same => (h, w, (kh - 1) / 2, (kw - 1) / 2)
    Valid => {
      if h < kh || w < kw {
        raise @numeric.InvalidInput(
          "signal::convolve2d: Valid mode requires image >= kernel dimensions",
        )
      }
      (h - kh + 1, w - kw + 1, kh - 1, kw - 1)
    }
  }
  if kh * kw >= 49 {
    return fft_convolve2d(image, kernel, mode~)
  }
  let img_raw = image.raw_data()
  let ker_raw = kernel.raw_data()
  // Pre-flip kernel so inner loop accesses both image and kernel sequentially (+v)
  let kf = FixedArray::make(kh * kw, 0.0)
  for u = 0; u < kh; u = u + 1 {
    let dst_row = u * kw
    let src_row = (kh - 1 - u) * kw
    for v = 0; v < kw; v = v + 1 {
      kf.unsafe_set(dst_row + v, ker_raw.unsafe_get(src_row + (kw - 1 - v)))
    }
  }
  let out = @matrix.Matrix::zeros(out_h, out_w)
  let out_raw = out.raw_data()
  // Interior rows where r0 = r + off_r - (kh - 1) satisfies 0 <= r0 and r0 + kh <= h
  let r_int_start = @cmp.maximum(0, @cmp.minimum(out_h, kh - 1 - off_r))
  let r_int_end = @cmp.maximum(r_int_start, @cmp.minimum(out_h, h - off_r))
  let c_int_start = @cmp.maximum(0, @cmp.minimum(out_w, kw - 1 - off_c))
  let c_int_end = @cmp.maximum(c_int_start, @cmp.minimum(out_w, w - off_c))
  // Helper closure avoided: explicit top border, interior rows, bottom border
  for r = 0; r < out_h; r = r + 1 {
    let dst_off = r * out_w
    let r0 = r + off_r - (kh - 1)
    if r >= r_int_start && r < r_int_end {
      // Left border columns
      for c = 0; c < c_int_start; c = c + 1 {
        let c0 = c + off_c - (kw - 1)
        let v_lo = @cmp.maximum(0, -c0)
        let v_hi = @cmp.minimum(kw, w - c0)
        let mut acc = 0.0
        for u = 0; u < kh; u = u + 1 {
          let i_off = (r0 + u) * w + c0
          let k_off = u * kw
          for v = v_lo; v < v_hi; v = v + 1 {
            acc += img_raw.unsafe_get(i_off + v) * kf.unsafe_get(k_off + v)
          }
        }
        out_raw.unsafe_set(dst_off + c, acc)
      }
      // Branchless interior columns
      for c = c_int_start; c < c_int_end; c = c + 1 {
        let c0 = c + off_c - (kw - 1)
        let mut acc = 0.0
        for u = 0; u < kh; u = u + 1 {
          let i_off = (r0 + u) * w + c0
          let k_off = u * kw
          for v = 0; v < kw; v = v + 1 {
            acc += img_raw.unsafe_get(i_off + v) * kf.unsafe_get(k_off + v)
          }
        }
        out_raw.unsafe_set(dst_off + c, acc)
      }
      // Right border columns
      for c = c_int_end; c < out_w; c = c + 1 {
        let c0 = c + off_c - (kw - 1)
        let v_lo = @cmp.maximum(0, -c0)
        let v_hi = @cmp.minimum(kw, w - c0)
        let mut acc = 0.0
        for u = 0; u < kh; u = u + 1 {
          let i_off = (r0 + u) * w + c0
          let k_off = u * kw
          for v = v_lo; v < v_hi; v = v + 1 {
            acc += img_raw.unsafe_get(i_off + v) * kf.unsafe_get(k_off + v)
          }
        }
        out_raw.unsafe_set(dst_off + c, acc)
      }
    } else {
      let u_lo = @cmp.maximum(0, -r0)
      let u_hi = @cmp.minimum(kh, h - r0)
      for c = 0; c < out_w; c = c + 1 {
        let c0 = c + off_c - (kw - 1)
        let v_lo = @cmp.maximum(0, -c0)
        let v_hi = @cmp.minimum(kw, w - c0)
        let mut acc = 0.0
        for u = u_lo; u < u_hi; u = u + 1 {
          let i_off = (r0 + u) * w + c0
          let k_off = u * kw
          for v = v_lo; v < v_hi; v = v + 1 {
            acc += img_raw.unsafe_get(i_off + v) * kf.unsafe_get(k_off + v)
          }
        }
        out_raw.unsafe_set(dst_off + c, acc)
      }
    }
  }
  out
}

///|
/// Build normalized 1D Gaussian half-kernel `[k[0], k[1], ..., k[radius]]` (symmetric around 0).
fn build_gaussian_half_kernel(sigma : Double, truncate : Double) -> FixedArray[Double] {
  if sigma <= 0.0 {
    return FixedArray::make(1, 1.0)
  }
  let radius = @cmp.maximum(1, (truncate * sigma + 0.5).to_int())
  let half = FixedArray::make(radius + 1, 0.0)
  let inv_2s2 = 0.5 / (sigma * sigma)
  half.unsafe_set(0, 1.0)
  let mut sum = 1.0
  for d = 1; d <= radius; d = d + 1 {
    let fd = d.to_double()
    let v = @math.exp(-fd * fd * inv_2s2)
    half.unsafe_set(d, v)
    sum += 2.0 * v
  }
  let inv_sum = 1.0 / sum
  for d = 0; d <= radius; d = d + 1 {
    half.unsafe_set(d, half.unsafe_get(d) * inv_sum)
  }
  half
}

///|
/// Separable 2D Gaussian filter with symmetric reflected boundaries
/// (matching `scipy.ndimage.gaussian_filter(..., mode='reflect')`).
/// Exploits kernel symmetry `k[0]*x[i] + sum_{d=1..r} k[d]*(x[i-d] + x[i+d])` (halving multiplies)
/// across branchless interior regions with 4-column unrolled row-major vertical streaming.
pub fn gaussian_filter2d(
  image : @matrix.Matrix,
  sigma_y : Double,
  sigma_x? : Double,
  truncate? : Double = 4.0,
) -> @matrix.Matrix raise @numeric.NumericError {
  let sx = match sigma_x {
    Some(v) => v
    None => sigma_y
  }
  if sigma_y < 0.0 || sx < 0.0 || truncate <= 0.0 {
    raise @numeric.InvalidInput("signal::gaussian_filter2d: invalid sigma or truncate")
  }
  let h = image.rows()
  let w = image.cols()
  if h == 0 || w == 0 {
    return image.copy()
  }
  let ky = build_gaussian_half_kernel(sigma_y, truncate)
  let kx = build_gaussian_half_kernel(sx, truncate)
  let ry = ky.length() - 1
  let rx = kx.length() - 1
  let img_raw = image.raw_data()
  let tmp = @matrix.Matrix::zeros(h, w)
  let tmp_raw = tmp.raw_data()
  let c_left_end = @cmp.minimum(rx, w)
  let c_right_start = @cmp.maximum(c_left_end, w - rx)
  let kx0 = kx.unsafe_get(0)
  // Pass 1: horizontal 1D symmetric Gaussian along rows
  for r = 0; r < h; r = r + 1 {
    let row_off = r * w
    for c = 0; c < c_left_end; c = c + 1 {
      let mut acc = kx0 * img_raw.unsafe_get(row_off + c)
      for d = 1; d <= rx; d = d + 1 {
        let cl = reflect_index(c - d, w)
        let cr = reflect_index(c + d, w)
        acc += kx.unsafe_get(d) *
          (img_raw.unsafe_get(row_off + cl) + img_raw.unsafe_get(row_off + cr))
      }
      tmp_raw.unsafe_set(row_off + c, acc)
    }
    for c = c_left_end; c < c_right_start; c = c + 1 {
      let center = row_off + c
      let mut acc = kx0 * img_raw.unsafe_get(center)
      for d = 1; d <= rx; d = d + 1 {
        acc += kx.unsafe_get(d) *
          (img_raw.unsafe_get(center - d) + img_raw.unsafe_get(center + d))
      }
      tmp_raw.unsafe_set(center, acc)
    }
    for c = c_right_start; c < w; c = c + 1 {
      let mut acc = kx0 * img_raw.unsafe_get(row_off + c)
      for d = 1; d <= rx; d = d + 1 {
        let cl = reflect_index(c - d, w)
        let cr = reflect_index(c + d, w)
        acc += kx.unsafe_get(d) *
          (img_raw.unsafe_get(row_off + cl) + img_raw.unsafe_get(row_off + cr))
      }
      tmp_raw.unsafe_set(row_off + c, acc)
    }
  }
  // Pass 2: vertical 1D symmetric Gaussian (branchless interior, 4-column unrolled)
  let out = @matrix.Matrix::zeros(h, w)
  let out_raw = out.raw_data()
  let ky0 = ky.unsafe_get(0)
  let r_top_end = @cmp.minimum(ry, h)
  let r_bot_start = @cmp.maximum(r_top_end, h - ry)
  for r = 0; r < h; r = r + 1 {
    let dst_off = r * w
    let is_interior = r >= r_top_end && r < r_bot_start
    // d = 0 (initialize out row)
    let mut c = 0
    while c + 3 < w {
      out_raw.unsafe_set(dst_off + c, ky0 * tmp_raw.unsafe_get(dst_off + c))
      out_raw.unsafe_set(dst_off + c + 1, ky0 * tmp_raw.unsafe_get(dst_off + c + 1))
      out_raw.unsafe_set(dst_off + c + 2, ky0 * tmp_raw.unsafe_get(dst_off + c + 2))
      out_raw.unsafe_set(dst_off + c + 3, ky0 * tmp_raw.unsafe_get(dst_off + c + 3))
      c += 4
    }
    while c < w {
      out_raw.unsafe_set(dst_off + c, ky0 * tmp_raw.unsafe_get(dst_off + c))
      c += 1
    }
    // d = 1 .. ry (symmetric pair accumulation, halves muls and out stores)
    for d = 1; d <= ry; d = d + 1 {
      let kw = ky.unsafe_get(d)
      let up_off = (if is_interior { r - d } else { reflect_index(r - d, h) }) * w
      let dn_off = (if is_interior { r + d } else { reflect_index(r + d, h) }) * w
      let mut col = 0
      while col + 3 < w {
        out_raw.unsafe_set(
          dst_off + col,
          out_raw.unsafe_get(dst_off + col) +
          kw * (tmp_raw.unsafe_get(up_off + col) + tmp_raw.unsafe_get(dn_off + col)),
        )
        out_raw.unsafe_set(
          dst_off + col + 1,
          out_raw.unsafe_get(dst_off + col + 1) +
          kw * (tmp_raw.unsafe_get(up_off + col + 1) + tmp_raw.unsafe_get(dn_off + col + 1)),
        )
        out_raw.unsafe_set(
          dst_off + col + 2,
          out_raw.unsafe_get(dst_off + col + 2) +
          kw * (tmp_raw.unsafe_get(up_off + col + 2) + tmp_raw.unsafe_get(dn_off + col + 2)),
        )
        out_raw.unsafe_set(
          dst_off + col + 3,
          out_raw.unsafe_get(dst_off + col + 3) +
          kw * (tmp_raw.unsafe_get(up_off + col + 3) + tmp_raw.unsafe_get(dn_off + col + 3)),
        )
        col += 4
      }
      while col < w {
        out_raw.unsafe_set(
          dst_off + col,
          out_raw.unsafe_get(dst_off + col) +
          kw * (tmp_raw.unsafe_get(up_off + col) + tmp_raw.unsafe_get(dn_off + col)),
        )
        col += 1
      }
    }
  }
  out
}

///|
/// Optimal 19-comparator sorting network computing the exact median of 9 doubles in registers.
fn median9(
  v0 : Double,
  v1 : Double,
  v2 : Double,
  v3 : Double,
  v4 : Double,
  v5 : Double,
  v6 : Double,
  v7 : Double,
  v8 : Double,
) -> Double {
  let mut a0 = v0
  let mut a1 = v1
  let mut a2 = v2
  let mut a3 = v3
  let mut a4 = v4
  let mut a5 = v5
  let mut a6 = v6
  let mut a7 = v7
  let mut a8 = v8
  if a0 > a1 { let t = a0; a0 = a1; a1 = t }
  if a1 > a2 { let t = a1; a1 = a2; a2 = t }
  if a0 > a1 { let t = a0; a0 = a1; a1 = t }
  if a3 > a4 { let t = a3; a3 = a4; a4 = t }
  if a4 > a5 { let t = a4; a4 = a5; a5 = t }
  if a3 > a4 { let t = a3; a3 = a4; a4 = t }
  if a6 > a7 { let t = a6; a6 = a7; a7 = t }
  if a7 > a8 { let t = a7; a7 = a8; a8 = t }
  if a6 > a7 { let t = a6; a6 = a7; a7 = t }
  if a0 > a3 { a3 = a0 }
  if a3 > a6 { a6 = a3 }
  if a8 < a5 { a5 = a8 }
  if a5 < a2 { a2 = a5 }
  if a1 > a4 { let t = a1; a1 = a4; a4 = t }
  if a4 > a7 { let t = a4; a4 = a7; a7 = t }
  if a1 > a4 { let t = a1; a1 = a4; a4 = t }
  if a6 > a4 { let t = a6; a6 = a4; a4 = t }
  if a4 > a2 { let t = a4; a4 = a2; a2 = t }
  if a6 > a4 { a4 = a6 }
  a4
}

///|
fn cswap(p : FixedArray[Double], i : Int, j : Int) -> Unit {
  let a = p.unsafe_get(i)
  let b = p.unsafe_get(j)
  if a > b {
    p.unsafe_set(i, b)
    p.unsafe_set(j, a)
  }
}

///|
/// Exact 99-comparator sorting network computing the median of 25 doubles in `p[0..24]`.
fn median25(p : FixedArray[Double]) -> Double {
  cswap(p, 0, 1); cswap(p, 3, 4); cswap(p, 2, 4); cswap(p, 2, 3)
  cswap(p, 6, 7); cswap(p, 5, 7); cswap(p, 5, 6); cswap(p, 9, 10)
  cswap(p, 8, 10); cswap(p, 8, 9); cswap(p, 12, 13); cswap(p, 11, 13)
  cswap(p, 11, 12); cswap(p, 15, 16); cswap(p, 14, 16); cswap(p, 14, 15)
  cswap(p, 18, 19); cswap(p, 17, 19); cswap(p, 17, 18); cswap(p, 21, 22)
  cswap(p, 20, 22); cswap(p, 20, 21); cswap(p, 23, 24); cswap(p, 2, 5)
  cswap(p, 3, 6); cswap(p, 0, 6); cswap(p, 0, 3); cswap(p, 4, 7)
  cswap(p, 1, 7); cswap(p, 1, 4); cswap(p, 11, 14); cswap(p, 8, 14)
  cswap(p, 8, 11); cswap(p, 12, 15); cswap(p, 9, 15); cswap(p, 9, 12)
  cswap(p, 13, 16); cswap(p, 10, 16); cswap(p, 10, 13); cswap(p, 20, 23)
  cswap(p, 17, 23); cswap(p, 17, 20); cswap(p, 21, 24); cswap(p, 18, 24)
  cswap(p, 18, 21); cswap(p, 19, 22); cswap(p, 8, 17); cswap(p, 9, 18)
  cswap(p, 0, 18); cswap(p, 0, 9); cswap(p, 10, 19); cswap(p, 1, 19)
  cswap(p, 1, 10); cswap(p, 11, 20); cswap(p, 2, 20); cswap(p, 2, 11)
  cswap(p, 12, 21); cswap(p, 3, 21); cswap(p, 3, 12); cswap(p, 13, 22)
  cswap(p, 4, 22); cswap(p, 4, 13); cswap(p, 14, 23); cswap(p, 5, 23)
  cswap(p, 5, 14); cswap(p, 15, 24); cswap(p, 6, 24); cswap(p, 6, 15)
  cswap(p, 7, 16); cswap(p, 7, 19); cswap(p, 13, 21); cswap(p, 15, 23)
  cswap(p, 7, 13); cswap(p, 7, 15); cswap(p, 1, 9); cswap(p, 3, 11)
  cswap(p, 5, 17); cswap(p, 11, 17); cswap(p, 9, 17); cswap(p, 4, 10)
  cswap(p, 6, 12); cswap(p, 7, 14); cswap(p, 4, 6); cswap(p, 4, 7)
  cswap(p, 12, 14); cswap(p, 10, 14); cswap(p, 6, 7); cswap(p, 10, 12)
  cswap(p, 6, 10); cswap(p, 6, 17); cswap(p, 12, 17); cswap(p, 7, 17)
  cswap(p, 7, 10); cswap(p, 12, 18); cswap(p, 7, 12); cswap(p, 10, 18)
  cswap(p, 12, 20); cswap(p, 10, 20); cswap(p, 10, 12)
  p.unsafe_get(12)
}

///|
/// Unboxed O(N) average Quickselect finding the `k`-th smallest element of `arr[0..n-1]`.
fn quickselect_fixed(arr : FixedArray[Double], n : Int, k : Int) -> Double {
  let mut lo = 0
  let mut hi = n - 1
  while lo < hi {
    let mid = (lo + hi) >> 1
    // Median-of-three pivot into arr[mid]
    if arr.unsafe_get(mid) < arr.unsafe_get(lo) {
      let t = arr.unsafe_get(lo)
      arr.unsafe_set(lo, arr.unsafe_get(mid))
      arr.unsafe_set(mid, t)
    }
    if arr.unsafe_get(hi) < arr.unsafe_get(lo) {
      let t = arr.unsafe_get(lo)
      arr.unsafe_set(lo, arr.unsafe_get(hi))
      arr.unsafe_set(hi, t)
    }
    if arr.unsafe_get(hi) < arr.unsafe_get(mid) {
      let t = arr.unsafe_get(mid)
      arr.unsafe_set(mid, arr.unsafe_get(hi))
      arr.unsafe_set(hi, t)
    }
    let pivot = arr.unsafe_get(mid)
    let mut i = lo
    let mut j = hi
    while i <= j {
      while arr.unsafe_get(i) < pivot {
        i += 1
      }
      while arr.unsafe_get(j) > pivot {
        j -= 1
      }
      if i <= j {
        let t = arr.unsafe_get(i)
        arr.unsafe_set(i, arr.unsafe_get(j))
        arr.unsafe_set(j, t)
        i += 1
        j -= 1
      }
    }
    if k <= j {
      hi = j
    } else if k >= i {
      lo = i
    } else {
      return arr.unsafe_get(k)
    }
  }
  arr.unsafe_get(lo)
}

///|
/// 2D sliding-window median filter with reflected boundary handling for
/// AFM/SEM impulse/salt-and-pepper noise and scan-line artifact removal.
/// Uses optimal sorting networks for 3x3 and 5x5 windows with branchless interior passes,
/// and unboxed `FixedArray` Quickselect for larger windows.
pub fn median_filter2d(
  image : @matrix.Matrix,
  kernel_h : Int,
  kernel_w? : Int,
) -> @matrix.Matrix raise @numeric.NumericError {
  let kw = match kernel_w {
    Some(v) => v
    None => kernel_h
  }
  if kernel_h < 1 || kw < 1 || kernel_h % 2 == 0 || kw % 2 == 0 {
    raise @numeric.InvalidInput(
      "signal::median_filter2d: kernel dimensions must be positive odd integers",
    )
  }
  let h = image.rows()
  let w = image.cols()
  if h == 0 || w == 0 {
    return image.copy()
  }
  if kernel_h == 1 && kw == 1 {
    return image.copy()
  }
  let img_raw = image.raw_data()
  let out = @matrix.Matrix::zeros(h, w)
  let out_raw = out.raw_data()
  // Fast path 1: 3x3 optimal 19-comparator sorting network (zero allocations)
  if kernel_h == 3 && kw == 3 {
    let cl0 = reflect_index(-1, w)
    let cr0 = reflect_index(1, w)
    let cm1 = w - 1
    let cl1 = if w > 1 { reflect_index(cm1 - 1, w) } else { 0 }
    let cr1 = if w > 1 { reflect_index(w, w) } else { 0 }
    for r = 0; r < h; r = r + 1 {
      let r0 = (if r == 0 { reflect_index(-1, h) } else { r - 1 }) * w
      let r1 = r * w
      let r2 = (if r == h - 1 { reflect_index(h, h) } else { r + 1 }) * w
      out_raw.unsafe_set(
        r1,
        median9(
          img_raw.unsafe_get(r0 + cl0), img_raw.unsafe_get(r0), img_raw.unsafe_get(r0 + cr0),
          img_raw.unsafe_get(r1 + cl0), img_raw.unsafe_get(r1), img_raw.unsafe_get(r1 + cr0),
          img_raw.unsafe_get(r2 + cl0), img_raw.unsafe_get(r2), img_raw.unsafe_get(r2 + cr0),
        ),
      )
      for c = 1; c < w - 1; c = c + 1 {
        out_raw.unsafe_set(
          r1 + c,
          median9(
            img_raw.unsafe_get(r0 + c - 1), img_raw.unsafe_get(r0 + c), img_raw.unsafe_get(r0 + c + 1),
            img_raw.unsafe_get(r1 + c - 1), img_raw.unsafe_get(r1 + c), img_raw.unsafe_get(r1 + c + 1),
            img_raw.unsafe_get(r2 + c - 1), img_raw.unsafe_get(r2 + c), img_raw.unsafe_get(r2 + c + 1),
          ),
        )
      }
      if w > 1 {
        out_raw.unsafe_set(
          r1 + cm1,
          median9(
            img_raw.unsafe_get(r0 + cl1), img_raw.unsafe_get(r0 + cm1), img_raw.unsafe_get(r0 + cr1),
            img_raw.unsafe_get(r1 + cl1), img_raw.unsafe_get(r1 + cm1), img_raw.unsafe_get(r1 + cr1),
            img_raw.unsafe_get(r2 + cl1), img_raw.unsafe_get(r2 + cm1), img_raw.unsafe_get(r2 + cr1),
          ),
        )
      }
    }
    return out
  }
  // Fast path 2: 5x5 exact 99-comparator sorting network with branchless interior
  if kernel_h == 5 && kw == 5 {
    let buf = FixedArray::make(25, 0.0)
    let c_left_end = @cmp.minimum(2, w)
    let c_right_start = @cmp.maximum(c_left_end, w - 2)
    for r = 0; r < h; r = r + 1 {
      let row_off = r * w
      let rr0 = reflect_index(r - 2, h) * w
      let rr1 = reflect_index(r - 1, h) * w
      let rr2 = row_off
      let rr3 = reflect_index(r + 1, h) * w
      let rr4 = reflect_index(r + 2, h) * w
      for c = 0; c < c_left_end; c = c + 1 {
        let cc0 = reflect_index(c - 2, w)
        let cc1 = reflect_index(c - 1, w)
        let cc3 = reflect_index(c + 1, w)
        let cc4 = reflect_index(c + 2, w)
        buf.unsafe_set(0, img_raw.unsafe_get(rr0 + cc0))
        buf.unsafe_set(1, img_raw.unsafe_get(rr0 + cc1))
        buf.unsafe_set(2, img_raw.unsafe_get(rr0 + c))
        buf.unsafe_set(3, img_raw.unsafe_get(rr0 + cc3))
        buf.unsafe_set(4, img_raw.unsafe_get(rr0 + cc4))
        buf.unsafe_set(5, img_raw.unsafe_get(rr1 + cc0))
        buf.unsafe_set(6, img_raw.unsafe_get(rr1 + cc1))
        buf.unsafe_set(7, img_raw.unsafe_get(rr1 + c))
        buf.unsafe_set(8, img_raw.unsafe_get(rr1 + cc3))
        buf.unsafe_set(9, img_raw.unsafe_get(rr1 + cc4))
        buf.unsafe_set(10, img_raw.unsafe_get(rr2 + cc0))
        buf.unsafe_set(11, img_raw.unsafe_get(rr2 + cc1))
        buf.unsafe_set(12, img_raw.unsafe_get(rr2 + c))
        buf.unsafe_set(13, img_raw.unsafe_get(rr2 + cc3))
        buf.unsafe_set(14, img_raw.unsafe_get(rr2 + cc4))
        buf.unsafe_set(15, img_raw.unsafe_get(rr3 + cc0))
        buf.unsafe_set(16, img_raw.unsafe_get(rr3 + cc1))
        buf.unsafe_set(17, img_raw.unsafe_get(rr3 + c))
        buf.unsafe_set(18, img_raw.unsafe_get(rr3 + cc3))
        buf.unsafe_set(19, img_raw.unsafe_get(rr3 + cc4))
        buf.unsafe_set(20, img_raw.unsafe_get(rr4 + cc0))
        buf.unsafe_set(21, img_raw.unsafe_get(rr4 + cc1))
        buf.unsafe_set(22, img_raw.unsafe_get(rr4 + c))
        buf.unsafe_set(23, img_raw.unsafe_get(rr4 + cc3))
        buf.unsafe_set(24, img_raw.unsafe_get(rr4 + cc4))
        out_raw.unsafe_set(row_off + c, median25(buf))
      }
      for c = c_left_end; c < c_right_start; c = c + 1 {
        let cm2 = c - 2
        let cm1_ = c - 1
        let cp1 = c + 1
        let cp2 = c + 2
        buf.unsafe_set(0, img_raw.unsafe_get(rr0 + cm2))
        buf.unsafe_set(1, img_raw.unsafe_get(rr0 + cm1_))
        buf.unsafe_set(2, img_raw.unsafe_get(rr0 + c))
        buf.unsafe_set(3, img_raw.unsafe_get(rr0 + cp1))
        buf.unsafe_set(4, img_raw.unsafe_get(rr0 + cp2))
        buf.unsafe_set(5, img_raw.unsafe_get(rr1 + cm2))
        buf.unsafe_set(6, img_raw.unsafe_get(rr1 + cm1_))
        buf.unsafe_set(7, img_raw.unsafe_get(rr1 + c))
        buf.unsafe_set(8, img_raw.unsafe_get(rr1 + cp1))
        buf.unsafe_set(9, img_raw.unsafe_get(rr1 + cp2))
        buf.unsafe_set(10, img_raw.unsafe_get(rr2 + cm2))
        buf.unsafe_set(11, img_raw.unsafe_get(rr2 + cm1_))
        buf.unsafe_set(12, img_raw.unsafe_get(rr2 + c))
        buf.unsafe_set(13, img_raw.unsafe_get(rr2 + cp1))
        buf.unsafe_set(14, img_raw.unsafe_get(rr2 + cp2))
        buf.unsafe_set(15, img_raw.unsafe_get(rr3 + cm2))
        buf.unsafe_set(16, img_raw.unsafe_get(rr3 + cm1_))
        buf.unsafe_set(17, img_raw.unsafe_get(rr3 + c))
        buf.unsafe_set(18, img_raw.unsafe_get(rr3 + cp1))
        buf.unsafe_set(19, img_raw.unsafe_get(rr3 + cp2))
        buf.unsafe_set(20, img_raw.unsafe_get(rr4 + cm2))
        buf.unsafe_set(21, img_raw.unsafe_get(rr4 + cm1_))
        buf.unsafe_set(22, img_raw.unsafe_get(rr4 + c))
        buf.unsafe_set(23, img_raw.unsafe_get(rr4 + cp1))
        buf.unsafe_set(24, img_raw.unsafe_get(rr4 + cp2))
        out_raw.unsafe_set(row_off + c, median25(buf))
      }
      for c = c_right_start; c < w; c = c + 1 {
        let cc0 = reflect_index(c - 2, w)
        let cc1 = reflect_index(c - 1, w)
        let cc3 = reflect_index(c + 1, w)
        let cc4 = reflect_index(c + 2, w)
        buf.unsafe_set(0, img_raw.unsafe_get(rr0 + cc0))
        buf.unsafe_set(1, img_raw.unsafe_get(rr0 + cc1))
        buf.unsafe_set(2, img_raw.unsafe_get(rr0 + c))
        buf.unsafe_set(3, img_raw.unsafe_get(rr0 + cc3))
        buf.unsafe_set(4, img_raw.unsafe_get(rr0 + cc4))
        buf.unsafe_set(5, img_raw.unsafe_get(rr1 + cc0))
        buf.unsafe_set(6, img_raw.unsafe_get(rr1 + cc1))
        buf.unsafe_set(7, img_raw.unsafe_get(rr1 + c))
        buf.unsafe_set(8, img_raw.unsafe_get(rr1 + cc3))
        buf.unsafe_set(9, img_raw.unsafe_get(rr1 + cc4))
        buf.unsafe_set(10, img_raw.unsafe_get(rr2 + cc0))
        buf.unsafe_set(11, img_raw.unsafe_get(rr2 + cc1))
        buf.unsafe_set(12, img_raw.unsafe_get(rr2 + c))
        buf.unsafe_set(13, img_raw.unsafe_get(rr2 + cc3))
        buf.unsafe_set(14, img_raw.unsafe_get(rr2 + cc4))
        buf.unsafe_set(15, img_raw.unsafe_get(rr3 + cc0))
        buf.unsafe_set(16, img_raw.unsafe_get(rr3 + cc1))
        buf.unsafe_set(17, img_raw.unsafe_get(rr3 + c))
        buf.unsafe_set(18, img_raw.unsafe_get(rr3 + cc3))
        buf.unsafe_set(19, img_raw.unsafe_get(rr3 + cc4))
        buf.unsafe_set(20, img_raw.unsafe_get(rr4 + cc0))
        buf.unsafe_set(21, img_raw.unsafe_get(rr4 + cc1))
        buf.unsafe_set(22, img_raw.unsafe_get(rr4 + c))
        buf.unsafe_set(23, img_raw.unsafe_get(rr4 + cc3))
        buf.unsafe_set(24, img_raw.unsafe_get(rr4 + cc4))
        out_raw.unsafe_set(row_off + c, median25(buf))
      }
    }
    return out
  }
  // General odd kernel: unboxed FixedArray Quickselect + branchless interior
  let rh = kernel_h / 2
  let rw = kw / 2
  let n_win = kernel_h * kw
  let mid = n_win / 2
  let buf = FixedArray::make(n_win, 0.0)
  let row_offs = FixedArray::make(kernel_h, 0)
  let c_left_end = @cmp.minimum(rw, w)
  let c_right_start = @cmp.maximum(c_left_end, w - rw)
  for r = 0; r < h; r = r + 1 {
    let row_off = r * w
    for dr = 0; dr < kernel_h; dr = dr + 1 {
      row_offs.unsafe_set(dr, reflect_index(r + dr - rh, h) * w)
    }
    for c = 0; c < c_left_end; c = c + 1 {
      let mut idx = 0
      for dr = 0; dr < kernel_h; dr = dr + 1 {
        let rr = row_offs.unsafe_get(dr)
        for dc = -rw; dc <= rw; dc = dc + 1 {
          buf.unsafe_set(idx, img_raw.unsafe_get(rr + reflect_index(c + dc, w)))
          idx += 1
        }
      }
      out_raw.unsafe_set(row_off + c, quickselect_fixed(buf, n_win, mid))
    }
    for c = c_left_end; c < c_right_start; c = c + 1 {
      let c_base = c - rw
      let mut idx = 0
      for dr = 0; dr < kernel_h; dr = dr + 1 {
        let rr = row_offs.unsafe_get(dr) + c_base
        for dc = 0; dc < kw; dc = dc + 1 {
          buf.unsafe_set(idx, img_raw.unsafe_get(rr + dc))
          idx += 1
        }
      }
      out_raw.unsafe_set(row_off + c, quickselect_fixed(buf, n_win, mid))
    }
    for c = c_right_start; c < w; c = c + 1 {
      let mut idx = 0
      for dr = 0; dr < kernel_h; dr = dr + 1 {
        let rr = row_offs.unsafe_get(dr)
        for dc = -rw; dc <= rw; dc = dc + 1 {
          buf.unsafe_set(idx, img_raw.unsafe_get(rr + reflect_index(c + dc, w)))
          idx += 1
        }
      }
      out_raw.unsafe_set(row_off + c, quickselect_fixed(buf, n_win, mid))
    }
  }
  out
}
