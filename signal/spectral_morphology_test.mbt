///|
fn naive_scargle(
  t : Array[Double],
  y : Array[Double],
  w : Double,
  precenter : Bool,
  normalize : Bool,
) -> Double {
  let n = t.length()
  let mut mean = 0.0
  if precenter {
    for v in y {
      mean += v
    }
    mean /= n.to_double()
  }
  let yc = y.map(fn(v) { v - mean })
  let mut yy = 0.0
  for v in yc {
    yy += v * v
  }
  let mut s2 = 0.0
  let mut c2 = 0.0
  for i = 0; i < n; i = i + 1 {
    s2 += @math.sin(2.0 * w * t[i])
    c2 += @math.cos(2.0 * w * t[i])
  }
  let tau = @math.atan2(s2, c2) / (2.0 * w)
  let mut yc_sum = 0.0
  let mut ys_sum = 0.0
  let mut cc_sum = 0.0
  let mut ss_sum = 0.0
  for i = 0; i < n; i = i + 1 {
    let phase = w * (t[i] - tau)
    let c = @math.cos(phase)
    let s = @math.sin(phase)
    yc_sum += yc[i] * c
    ys_sum += yc[i] * s
    cc_sum += c * c
    ss_sum += s * s
  }
  let p = 0.5 * (yc_sum * yc_sum / cc_sum + ys_sum * ys_sum / ss_sum)
  if normalize {
    p / (0.5 * yy)
  } else {
    p
  }
}

///|
test "signal::lomb_scargle matches exact Scargle formula and detects peak on uneven grid" {
  // Irregularly spaced time grid with gaps
  let t : Array[Double] = []
  for i = 0; i < 120; i = i + 1 {
    if i >= 40 && i < 55 {
      continue // intentional data gap
    }
    let id = i.to_double()
    t.push(id * 0.13 + 0.04 * @math.sin(id * 1.7))
  }
  let w_true = 2.75
  let y = t.map(fn(ti) { 3.5 + 2.2 * @math.cos(w_true * ti - 0.6) })
  let freqs = @numeric.linspace(0.5, 5.0, 91)
  let p_unnorm = @signal.lomb_scargle(t, y, freqs, precenter=true, normalize=false)
  let p_norm = @signal.lomb_scargle(t, y, freqs, precenter=true, normalize=true)
  let p_raw = @signal.lomb_scargle(t, y, freqs, precenter=false, normalize=false)
  assert_eq(p_unnorm.length(), freqs.length())
  // Compare every frequency against direct two-pass Scargle (1982) formula
  for k = 0; k < freqs.length(); k = k + 1 {
    let ref_u = naive_scargle(t, y, freqs[k], true, false)
    let ref_n = naive_scargle(t, y, freqs[k], true, true)
    let ref_r = naive_scargle(t, y, freqs[k], false, false)
    assert_true(@numeric.approx_eq(p_unnorm[k], ref_u, rtol=1.0e-12, atol=1.0e-12))
    assert_true(@numeric.approx_eq(p_norm[k], ref_n, rtol=1.0e-12, atol=1.0e-12))
    assert_true(@numeric.approx_eq(p_raw[k], ref_r, rtol=1.0e-12, atol=1.0e-12))
  }
  // Peak must occur at w_true = 2.75 (index 45 in linspace(0.5, 5.0, 91))
  let mut best_k = 0
  for k = 1; k < freqs.length(); k = k + 1 {
    if p_norm[k] > p_norm[best_k] {
      best_k = k
    }
  }
  assert_true((freqs[best_k] - w_true).abs() < 1.0e-12)
  assert_true(p_norm[best_k] > 0.99 && p_norm[best_k] <= 1.0 + 1.0e-12)
  // For an exact zero-offset sinusoid (precenter=false), normalized Lomb-Scargle power at w_true is identically 1.0
  let y_pure = t.map(fn(ti) { 2.2 * @math.cos(w_true * ti - 0.6) })
  let p_pure = @signal.lomb_scargle(
    t,
    y_pure,
    [w_true],
    precenter=false,
    normalize=true,
  )
  assert_true(@numeric.approx_eq(p_pure[0], 1.0, atol=1.0e-12))

  // Edge cases: w = 0.0 and Nyquist-like aliased frequency on uniform grid (no NaN)
  let tu = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  let yu = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
  let p_edge = @signal.lomb_scargle(tu, yu, [0.0, @numeric.PI], precenter=true, normalize=true)
  assert_true(@numeric.approx_eq(p_edge[0], 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(p_edge[1], 1.0, atol=1.0e-12))

  // Constant signal with normalize=true returns 0.0 cleanly (no NaN)
  let p_const = @signal.lomb_scargle(tu, [5.0, 5.0, 5.0, 5.0, 5.0, 5.0], [0.0, 1.0], normalize=true)
  assert_true(@numeric.approx_eq(p_const[0], 0.0, atol=1.0e-15))
  assert_true(@numeric.approx_eq(p_const[1], 0.0, atol=1.0e-15))

  // Error handling
  let bad = try {
    ignore(@signal.lomb_scargle([0.0], [1.0], [1.0]))
    false
  } catch {
    _ => true
  }
  assert_true(bad)
}

///|
fn naive_nufft1d_type1(
  x : Array[Double],
  c_re : Array[Double],
  c_im : Array[Double],
  n_modes : Int,
  sign : Int,
) -> (Array[Double], Array[Double]) {
  let half = n_modes / 2
  let s_d = sign.to_double()
  let out_re = Array::make(n_modes, 0.0)
  let out_im = Array::make(n_modes, 0.0)
  for idx = 0; idx < n_modes; idx = idx + 1 {
    let k = (idx - half).to_double()
    let mut sr = 0.0
    let mut si = 0.0
    for j = 0; j < x.length(); j = j + 1 {
      let a = s_d * k * x[j]
      let ca = @math.cos(a)
      let sa = @math.sin(a)
      sr += c_re[j] * ca - c_im[j] * sa
      si += c_re[j] * sa + c_im[j] * ca
    }
    out_re[idx] = sr
    out_im[idx] = si
  }
  (out_re, out_im)
}

///|
fn naive_nufft1d_type2(
  x : Array[Double],
  f_re : Array[Double],
  f_im : Array[Double],
  sign : Int,
) -> (Array[Double], Array[Double]) {
  let n_modes = f_re.length()
  let half = n_modes / 2
  let s_d = sign.to_double()
  let m = x.length()
  let out_re = Array::make(m, 0.0)
  let out_im = Array::make(m, 0.0)
  for j = 0; j < m; j = j + 1 {
    let mut sr = 0.0
    let mut si = 0.0
    for idx = 0; idx < n_modes; idx = idx + 1 {
      let k = (idx - half).to_double()
      let a = s_d * k * x[j]
      let ca = @math.cos(a)
      let sa = @math.sin(a)
      sr += f_re[idx] * ca - f_im[idx] * sa
      si += f_re[idx] * sa + f_im[idx] * ca
    }
    out_re[j] = sr
    out_im[j] = si
  }
  (out_re, out_im)
}

///|
test "signal::nufft1d_type1 and nufft1d_type2 match exact DFT to < 1e-11 across even/odd modes and signs" {
  // Non-uniform points spanning negative values, 0, and > 2*pi
  let m = 75
  let x = Array::makei(m, fn(j) {
    let jd = j.to_double()
    -4.5 + 0.19 * jd + 0.37 * @math.sin(1.3 * jd)
  })
  let c_re = Array::makei(m, fn(j) { @math.cos(0.41 * j.to_double()) + 0.25 })
  let c_im = Array::makei(m, fn(j) { @math.sin(0.67 * j.to_double()) - 0.15 })

  for n_modes in [1, 16, 31, 64, 65] {
    for sign in [-1, 1] {
      let (f_re, f_im) = @signal.nufft1d_type1(x, c_re, c_im, n_modes, sign~, eps=1.0e-12)
      let (ref_re, ref_im) = naive_nufft1d_type1(x, c_re, c_im, n_modes, sign)
      let mut max_err = 0.0
      let mut norm_ref = 0.0
      for k = 0; k < n_modes; k = k + 1 {
        let dr = f_re[k] - ref_re[k]
        let di = f_im[k] - ref_im[k]
        let err = (dr * dr + di * di).sqrt()
        if err > max_err {
          max_err = err
        }
        let mag = (ref_re[k] * ref_re[k] + ref_im[k] * ref_im[k]).sqrt()
        if mag > norm_ref {
          norm_ref = mag
        }
      }
      assert_true(max_err / (norm_ref + 1.0) < 1.0e-11)
    }
  }

  for n_modes in [1, 16, 33, 64] {
    let f_re = Array::makei(n_modes, fn(k) { @math.sin(0.53 * k.to_double()) })
    let f_im = Array::makei(n_modes, fn(k) { @math.cos(0.29 * k.to_double()) })
    for sign in [1, -1] {
      let (y_re, y_im) = @signal.nufft1d_type2(x, f_re, f_im, sign~, eps=1.0e-12)
      let (ref_re, ref_im) = naive_nufft1d_type2(x, f_re, f_im, sign)
      let mut max_err = 0.0
      let mut norm_ref = 0.0
      for j = 0; j < m; j = j + 1 {
        let dr = y_re[j] - ref_re[j]
        let di = y_im[j] - ref_im[j]
        let err = (dr * dr + di * di).sqrt()
        if err > max_err {
          max_err = err
        }
        let mag = (ref_re[j] * ref_re[j] + ref_im[j] * ref_im[j]).sqrt()
        if mag > norm_ref {
          norm_ref = mag
        }
      }
      assert_true(max_err / (norm_ref + 1.0) < 1.0e-11)
    }
  }

  // Adjointness check: <Type1(c; sign=-1), f> == <c, Type2(f; sign=+1)>
  let n_adj = 48
  let f_re = Array::makei(n_adj, fn(k) { @math.cos(0.31 * k.to_double()) })
  let f_im = Array::makei(n_adj, fn(k) { @math.sin(0.47 * k.to_double()) })
  let (ac_re, ac_im) = @signal.nufft1d_type1(x, c_re, c_im, n_adj, sign=-1, eps=1.0e-12)
  let (atf_re, atf_im) = @signal.nufft1d_type2(x, f_re, f_im, sign=1, eps=1.0e-12)
  let mut lhs_re = 0.0
  let mut lhs_im = 0.0
  for k = 0; k < n_adj; k = k + 1 {
    // (ac) * conj(f)
    lhs_re += ac_re[k] * f_re[k] + ac_im[k] * f_im[k]
    lhs_im += ac_im[k] * f_re[k] - ac_re[k] * f_im[k]
  }
  let mut rhs_re = 0.0
  let mut rhs_im = 0.0
  for j = 0; j < m; j = j + 1 {
    // c * conj(atf)
    rhs_re += c_re[j] * atf_re[j] + c_im[j] * atf_im[j]
    rhs_im += c_im[j] * atf_re[j] - c_re[j] * atf_im[j]
  }
  assert_true((lhs_re - rhs_re).abs() < 1.0e-11)
  assert_true((lhs_im - rhs_im).abs() < 1.0e-11)

  // Empty point set
  let (e1_re, e1_im) = @signal.nufft1d_type1([], [], [], 8)
  assert_eq(e1_re.length(), 8)
  assert_eq(e1_im[0], 0.0)
  let (e2_re, e2_im) = @signal.nufft1d_type2([], [1.0, 2.0], [0.0, 0.0])
  assert_eq(e2_re.length(), 0)
  assert_eq(e2_im.length(), 0)
}

///|
fn brute_morph2d(
  img : Array[Double],
  rows : Int,
  cols : Int,
  radius : Int,
  is_dilate : Bool,
) -> Array[Double] {
  let out = Array::make(rows * cols, 0.0)
  for r = 0; r < rows; r = r + 1 {
    for c = 0; c < cols; c = c + 1 {
      let mut best = img[r * cols + c]
      for dr = -radius; dr <= radius; dr = dr + 1 {
        let mut rr = r + dr
        if rr < 0 {
          rr = 0
        } else if rr >= rows {
          rr = rows - 1
        }
        for dc = -radius; dc <= radius; dc = dc + 1 {
          let mut cc = c + dc
          if cc < 0 {
            cc = 0
          } else if cc >= cols {
            cc = cols - 1
          }
          let v = img[rr * cols + cc]
          if is_dilate {
            if v > best {
              best = v
            }
          } else if v < best {
            best = v
          }
        }
      }
      out[r * cols + c] = best
    }
  }
  out
}

///|
test "signal::erode2d, dilate2d, opening2d, closing2d match brute-force and morphological identities" {
  let rows = 6
  let cols = 7
  let img = Array::makei(rows * cols, fn(i) {
    @math.sin(0.7 * i.to_double()) * 10.0 + @math.cos(0.3 * i.to_double()) * 3.0
  })
  for radius in [0, 1, 2, 10] {
    let er = @signal.erode2d(img, rows, cols, radius~)
    let di = @signal.dilate2d(img, rows, cols, radius~)
    let ref_er = brute_morph2d(img, rows, cols, radius, false)
    let ref_di = brute_morph2d(img, rows, cols, radius, true)
    assert_eq(er, ref_er)
    assert_eq(di, ref_di)
  }

  // Duality: dilate(img) == -erode(-img) and closing(img) == -opening(-img)
  let neg = img.map(fn(v) { -v })
  let di1 = @signal.dilate2d(img, rows, cols, radius=1)
  let er_neg = @signal.erode2d(neg, rows, cols, radius=1).map(fn(v) { -v })
  assert_eq(di1, er_neg)
  let cl1 = @signal.closing2d(img, rows, cols, radius=1)
  let op_neg = @signal.opening2d(neg, rows, cols, radius=1).map(fn(v) { -v })
  assert_eq(cl1, op_neg)

  // Opening removes isolated bright speckle while preserving a 3x3 bright block
  let h = 9
  let w = 9
  let bin = Array::make(h * w, 0.0)
  for r = 2; r <= 4; r = r + 1 {
    for c = 2; c <= 4; c = c + 1 {
      bin[r * w + c] = 1.0
    }
  }
  bin[7 * w + 7] = 1.0 // isolated noise pixel
  let opened = @signal.opening2d(bin, h, w, radius=1)
  assert_eq(opened[7 * w + 7], 0.0)
  for r = 2; r <= 4; r = r + 1 {
    for c = 2; c <= 4; c = c + 1 {
      assert_eq(opened[r * w + c], 1.0)
    }
  }

  // Closing fills isolated dark hole inside a 5x5 bright block
  let hole = Array::make(h * w, 0.0)
  for r = 2; r <= 6; r = r + 1 {
    for c = 2; c <= 6; c = c + 1 {
      hole[r * w + c] = 1.0
    }
  }
  hole[4 * w + 4] = 0.0 // interior dark hole
  let closed = @signal.closing2d(hole, h, w, radius=1)
  assert_eq(closed[4 * w + 4], 1.0)
  assert_eq(closed[0], 0.0)
}

///|
test "signal::otsu_threshold and connected_components2d segmentation pipeline" {
  // Pure binary {0.0, 1.0} -> midpoint 0.5
  let bin_img = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
  let th_bin = @signal.otsu_threshold(bin_img)
  assert_true(@numeric.approx_eq(th_bin, 0.5, atol=1.0e-12))

  // Constant image -> returns constant intensity
  assert_eq(@signal.otsu_threshold([7.5, 7.5, 7.5, 7.5]), 7.5)

  // Bimodal clusters around 25.0 and 185.0
  let bimodal : Array[Double] = []
  for i = 0; i < 200; i = i + 1 {
    let jitter = @math.sin(i.to_double() * 0.9) * 8.0
    bimodal.push(25.0 + jitter)
  }
  for i = 0; i < 150; i = i + 1 {
    let jitter = @math.cos(i.to_double() * 1.1) * 10.0
    bimodal.push(185.0 + jitter)
  }
  let th = @signal.otsu_threshold(bimodal, n_bins=256)
  assert_true(th > 40.0 && th < 170.0)
  // Verify every pixel classifies cleanly
  let mut ok = true
  for i = 0; i < 200; i = i + 1 {
    if bimodal[i] >= th {
      ok = false
    }
  }
  for i = 200; i < 350; i = i + 1 {
    if bimodal[i] < th {
      ok = false
    }
  }
  assert_true(ok)

  // Connected components: U-shape (requires union-find merge) + diagonal island
  // 5x5 grid:
  // 1 0 1 0 0
  // 1 0 1 0 0
  // 1 1 1 0 0
  // 0 0 0 1 0
  // 0 0 0 0 1
  let mask : Array[Bool] = [
    true, false, true, false, false,
    true, false, true, false, false,
    true, true, true, false, false,
    false, false, false, true, false,
    false, false, false, false, true,
  ]
  let cc4 = @signal.connected_components2d(mask, 5, 5, connectivity8=false)
  assert_eq(cc4.num_components, 3)
  assert_eq(cc4.areas, [7, 1, 1])
  assert_eq(cc4.labels[0], 1)
  assert_eq(cc4.labels[2], 1) // right arm of U merged with left arm
  assert_eq(cc4.labels[12], 1)
  assert_eq(cc4.labels[18], 2)
  assert_eq(cc4.labels[24], 3)
  assert_eq(cc4.labels[1], 0)

  // Under 8-connectivity, the two diagonal pixels (3,3) and (4,4) connect to the U-shape at (2,2)!
  let cc8 = @signal.connected_components2d(mask, 5, 5, connectivity8=true)
  assert_eq(cc8.num_components, 1)
  assert_eq(cc8.areas, [9])
  assert_true(Show::to_string(cc8).contains("num_components=1"))

  // All-background mask
  let empty_cc = @signal.connected_components2d(Array::make(12, false), 3, 4)
  assert_eq(empty_cc.num_components, 0)
  assert_eq(empty_cc.areas.length(), 0)
}
