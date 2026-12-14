///|
/// 2D Image & Microscopy Signal Processing (AFM / SEM / TEM / 2D XRD):
/// - Direct 2D convolution (`convolve2d`) and O(HW log(HW)) 2D FFT convolution (`fft_convolve2d`)
/// - Separable 2D Gaussian smoothing (`gaussian_filter2d`)
/// - 2D sliding-window median filter (`median_filter2d`)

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
/// Direct 2D linear convolution matching `scipy.signal.convolve2d(image, kernel, mode=...)`.
/// Supports `Full`, `Same`, and `Valid` modes.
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
  let out = @matrix.Matrix::zeros(out_h, out_w)
  for r = 0; r < out_h; r = r + 1 {
    let fr = r + off_r
    let u_start = @cmp.maximum(0, fr - h + 1)
    let u_end = @cmp.minimum(kh - 1, fr)
    for c = 0; c < out_w; c = c + 1 {
      let fc = c + off_c
      let v_start = @cmp.maximum(0, fc - w + 1)
      let v_end = @cmp.minimum(kw - 1, fc)
      let mut acc = 0.0
      for u = u_start; u <= u_end; u = u + 1 {
        let ir = fr - u
        for v = v_start; v <= v_end; v = v + 1 {
          acc += image.unsafe_get(ir, fc - v) * kernel.unsafe_get(u, v)
        }
      }
      out.unsafe_set(r, c, acc)
    }
  }
  out
}

///|
/// Fast $O(HW \log(HW))$ 2D convolution via zero-padded 2D FFT (`@fft.fft2` / `@fft.ifft2`),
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
  let pw = @fft.next_pow2(full_w)
  let a_pad = Array::makei(ph, fn(r) {
    Array::makei(pw, fn(c) {
      if r < h && c < w {
        @complex.Complex::from_real(image.unsafe_get(r, c))
      } else {
        @complex.Complex::zero()
      }
    })
  })
  let b_pad = Array::makei(ph, fn(r) {
    Array::makei(pw, fn(c) {
      if r < kh && c < kw {
        @complex.Complex::from_real(kernel.unsafe_get(r, c))
      } else {
        @complex.Complex::zero()
      }
    })
  })
  let fa = @fft.fft2(a_pad)
  let fb = @fft.fft2(b_pad)
  let prod = Array::makei(ph, fn(r) {
    Array::makei(pw, fn(c) { fa[r][c] * fb[r][c] })
  })
  let conv = @fft.ifft2(prod)
  let out = @matrix.Matrix::zeros(out_h, out_w)
  for r = 0; r < out_h; r = r + 1 {
    for c = 0; c < out_w; c = c + 1 {
      out.unsafe_set(r, c, conv[r + off_r][c + off_c].re)
    }
  }
  out
}

///|
/// Build normalized 1D Gaussian kernel of half-width `ceil(truncate * sigma)`.
fn build_gaussian_kernel_1d(sigma : Double, truncate : Double) -> Array[Double] {
  if sigma <= 0.0 {
    return [1.0]
  }
  let radius = @cmp.maximum(1, (truncate * sigma + 0.5).to_int())
  let len = 2 * radius + 1
  let k = Array::make(len, 0.0)
  let inv_2s2 = 0.5 / (sigma * sigma)
  let mut sum = 0.0
  for i = -radius; i <= radius; i = i + 1 {
    let di = i.to_double()
    let v = @math.exp(-di * di * inv_2s2)
    k[i + radius] = v
    sum += v
  }
  for i = 0; i < len; i = i + 1 {
    k[i] /= sum
  }
  k
}

///|
/// Separable 2D Gaussian filter with symmetric reflected boundaries
/// (matching `scipy.ndimage.gaussian_filter(..., mode='reflect')`).
/// Splits interior and border pixels for zero-branch sequential row-major streaming.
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
  let ky = build_gaussian_kernel_1d(sigma_y, truncate)
  let kx = build_gaussian_kernel_1d(sx, truncate)
  let ry = ky.length() / 2
  let rx = kx.length() / 2
  let k_len_x = kx.length()
  let img_raw = image.raw_data()
  let tmp = @matrix.Matrix::zeros(h, w)
  let tmp_raw = tmp.raw_data()
  let c_left_end = @cmp.minimum(rx, w)
  let c_right_start = @cmp.maximum(c_left_end, w - rx)
  // Pass 1: horizontal 1D Gaussian along rows (fast branchless interior)
  for r = 0; r < h; r = r + 1 {
    let row_off = r * w
    for c = 0; c < c_left_end; c = c + 1 {
      let mut acc = 0.0
      for k = 0; k < k_len_x; k = k + 1 {
        let cc = reflect_index(c + k - rx, w)
        acc += img_raw.unsafe_get(row_off + cc) * kx.unsafe_get(k)
      }
      tmp_raw.unsafe_set(row_off + c, acc)
    }
    for c = c_left_end; c < c_right_start; c = c + 1 {
      let base = row_off + c - rx
      let mut acc = 0.0
      for k = 0; k < k_len_x; k = k + 1 {
        acc += img_raw.unsafe_get(base + k) * kx.unsafe_get(k)
      }
      tmp_raw.unsafe_set(row_off + c, acc)
    }
    for c = c_right_start; c < w; c = c + 1 {
      let mut acc = 0.0
      for k = 0; k < k_len_x; k = k + 1 {
        let cc = reflect_index(c + k - rx, w)
        acc += img_raw.unsafe_get(row_off + cc) * kx.unsafe_get(k)
      }
      tmp_raw.unsafe_set(row_off + c, acc)
    }
  }
  // Pass 2: vertical 1D Gaussian with column `c` innermost for contiguous row-major cache access
  let out = @matrix.Matrix::zeros(h, w)
  let out_raw = out.raw_data()
  let k_len_y = ky.length()
  for r = 0; r < h; r = r + 1 {
    let dst_off = r * w
    for k = 0; k < k_len_y; k = k + 1 {
      let kw = ky.unsafe_get(k)
      let rr = reflect_index(r + k - ry, h)
      let src_off = rr * w
      let mut c = 0
      while c + 3 < w {
        out_raw.unsafe_set(dst_off + c, out_raw.unsafe_get(dst_off + c) + kw * tmp_raw.unsafe_get(src_off + c))
        out_raw.unsafe_set(dst_off + c + 1, out_raw.unsafe_get(dst_off + c + 1) + kw * tmp_raw.unsafe_get(src_off + c + 1))
        out_raw.unsafe_set(dst_off + c + 2, out_raw.unsafe_get(dst_off + c + 2) + kw * tmp_raw.unsafe_get(src_off + c + 2))
        out_raw.unsafe_set(dst_off + c + 3, out_raw.unsafe_get(dst_off + c + 3) + kw * tmp_raw.unsafe_get(src_off + c + 3))
        c += 4
      }
      while c < w {
        out_raw.unsafe_set(dst_off + c, out_raw.unsafe_get(dst_off + c) + kw * tmp_raw.unsafe_get(src_off + c))
        c += 1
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
  // Sort triple (a0, a1, a2)
  if a0 > a1 { let t = a0; a0 = a1; a1 = t }
  if a1 > a2 { let t = a1; a1 = a2; a2 = t }
  if a0 > a1 { let t = a0; a0 = a1; a1 = t }
  // Sort triple (a3, a4, a5)
  if a3 > a4 { let t = a3; a3 = a4; a4 = t }
  if a4 > a5 { let t = a4; a4 = a5; a5 = t }
  if a3 > a4 { let t = a3; a3 = a4; a4 = t }
  // Sort triple (a6, a7, a8)
  if a6 > a7 { let t = a6; a6 = a7; a7 = t }
  if a7 > a8 { let t = a7; a7 = a8; a8 = t }
  if a6 > a7 { let t = a6; a6 = a7; a7 = t }
  // Max of minimums -> a6
  if a0 > a3 { a3 = a0 }
  if a3 > a6 { a6 = a3 }
  // Min of maximums -> a2
  if a8 < a5 { a5 = a8 }
  if a5 < a2 { a2 = a5 }
  // Median of middles -> a4
  if a1 > a4 { let t = a1; a1 = a4; a4 = t }
  if a4 > a7 { let t = a4; a4 = a7; a7 = t }
  if a1 > a4 { let t = a1; a1 = a4; a4 = t }
  // Median of (a6, a4, a2) -> a4
  if a6 > a4 { let t = a6; a6 = a4; a4 = t }
  if a4 > a2 { let t = a4; a4 = a2; a2 = t }
  if a6 > a4 { a4 = a6 }
  a4
}

///|
/// 2D sliding-window median filter with reflected boundary handling for
/// AFM/SEM impulse/salt-and-pepper noise and scan-line artifact removal.
/// Uses an optimal 19-comparator sorting network fast path for 3x3 windows.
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
  let img_raw = image.raw_data()
  let out = @matrix.Matrix::zeros(h, w)
  let out_raw = out.raw_data()
  // Fast path: 3x3 optimal sorting network (zero array allocations, zero sort_by calls)
  if kernel_h == 3 && kw == 3 {
    for r = 0; r < h; r = r + 1 {
      let r0 = reflect_index(r - 1, h) * w
      let r1 = r * w
      let r2 = reflect_index(r + 1, h) * w
      // Left border c = 0
      let cl = reflect_index(-1, w)
      let cr0 = reflect_index(1, w)
      out_raw.unsafe_set(
        r1,
        median9(
          img_raw.unsafe_get(r0 + cl), img_raw.unsafe_get(r0), img_raw.unsafe_get(r0 + cr0),
          img_raw.unsafe_get(r1 + cl), img_raw.unsafe_get(r1), img_raw.unsafe_get(r1 + cr0),
          img_raw.unsafe_get(r2 + cl), img_raw.unsafe_get(r2), img_raw.unsafe_get(r2 + cr0),
        ),
      )
      // Branchless interior c = 1 .. w - 2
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
      // Right border c = w - 1
      if w > 1 {
        let cm1 = w - 1
        let cl1 = reflect_index(cm1 - 1, w)
        let cr1 = reflect_index(w, w)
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
  let rh = kernel_h / 2
  let rw = kw / 2
  let n_win = kernel_h * kw
  let mid = n_win / 2
  let buf = Array::make(n_win, 0.0)
  for r = 0; r < h; r = r + 1 {
    let row_off = r * w
    for c = 0; c < w; c = c + 1 {
      let mut idx = 0
      for dr = -rh; dr <= rh; dr = dr + 1 {
        let rr = reflect_index(r + dr, h) * w
        for dc = -rw; dc <= rw; dc = dc + 1 {
          let cc = reflect_index(c + dc, w)
          buf.unsafe_set(idx, img_raw.unsafe_get(rr + cc))
          idx += 1
        }
      }
      buf.sort_by(fn(a, b) { if a < b { -1 } else if a > b { 1 } else { 0 } })
      out_raw.unsafe_set(row_off + c, buf.unsafe_get(mid))
    }
  }
  out
}
