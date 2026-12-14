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
}
