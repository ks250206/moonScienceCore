///|
test "signal::convolve2d and fft_convolve2d equivalence across Full/Same/Valid" {
  let img = @matrix.Matrix::from_rows([
    [1.0, 2.0, 0.0, 1.0],
    [0.0, 1.0, 3.0, 2.0],
    [2.0, 1.0, 0.0, 4.0],
    [1.0, 0.0, 2.0, 1.0],
  ])
  let ker = @matrix.Matrix::from_rows([
    [1.0, -1.0, 0.5],
    [0.5, 2.0, -0.5],
    [-1.0, 0.0, 1.0],
  ])
  for mode in [@signal.ConvolveMode::Full, @signal.ConvolveMode::Same, @signal.ConvolveMode::Valid] {
    let c_dir = @signal.convolve2d(img, ker, mode~)
    let c_fft = @signal.fft_convolve2d(img, ker, mode~)
    assert_true(c_dir.approx_eq(c_fft, atol=1.0e-11))
  }
  let valid = @signal.convolve2d(img, ker, mode=@signal.ConvolveMode::Valid)
  assert_eq(valid.rows(), 2)
  assert_eq(valid.cols(), 2)
}

///|
test "signal::gaussian_filter2d and median_filter2d AFM/SEM denoising" {
  // Constant image preserved identically by Gaussian and Median filters
  let flat = @matrix.Matrix::new(7, 7, Array::make(49, 5.0))
  let g_flat = @signal.gaussian_filter2d(flat, 1.2)
  assert_true(g_flat.approx_eq(flat, atol=1.0e-12))

  // Impulse spike removed completely by 3x3 median_filter2d while preserving flat background
  let noisy = flat.copy()
  noisy.unsafe_set(3, 3, 500.0)
  noisy.unsafe_set(1, 5, -200.0)
  let clean = @signal.median_filter2d(noisy, 3)
  assert_true(clean.approx_eq(flat, atol=1.0e-12))

  // Gaussian filter smooths central impulse symmetrically and conserves total mass
  let impulse = @matrix.Matrix::zeros(9, 9)
  impulse.unsafe_set(4, 4, 1.0)
  let blurred = @signal.gaussian_filter2d(impulse, 1.0)
  let mut mass = 0.0
  for r = 0; r < 9; r = r + 1 {
    for c = 0; c < 9; c = c + 1 {
      mass += blurred.get(r, c)
    }
  }
  assert_true(@numeric.approx_eq(mass, 1.0, atol=1.0e-4))
  assert_true(@numeric.approx_eq(blurred.get(3, 4), blurred.get(4, 3), atol=1.0e-14))
  assert_true(blurred.get(4, 4) > blurred.get(4, 5))

  // 5x5 sorting network and 7x7 Quickselect median_filter2d vs impulse denoising
  let big_flat = @matrix.Matrix::new(15, 15, Array::make(225, 3.0))
  let big_noisy = big_flat.copy()
  big_noisy.unsafe_set(7, 7, 999.0)
  big_noisy.unsafe_set(7, 8, -999.0)
  let clean5 = @signal.median_filter2d(big_noisy, 5)
  assert_true(clean5.approx_eq(big_flat, atol=1.0e-12))
  let clean7 = @signal.median_filter2d(big_noisy, 7)
  assert_true(clean7.approx_eq(big_flat, atol=1.0e-12))

  // Large 9x9 kernel convolve2d (auto-FFT dispatch) matches fft_convolve2d
  let img16 = @matrix.Matrix::new(16, 16, Array::makei(256, fn(i) { @math.sin(0.3 * i.to_double()) }))
  let ker9 = @matrix.Matrix::new(9, 9, Array::makei(81, fn(i) { @math.cos(0.2 * i.to_double()) }))
  let c2d = @signal.convolve2d(img16, ker9, mode=@signal.ConvolveMode::Same)
  let f2d = @signal.fft_convolve2d(img16, ker9, mode=@signal.ConvolveMode::Same)
  assert_true(c2d.approx_eq(f2d, atol=1.0e-11))
}
