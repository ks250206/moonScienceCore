///|
test "czt, dct/idct, dst/idst, hilbert, rfft2/irfft2" {
  // 1. CZT with default params matches DFT on prime length 7
  let x_c = Array::makei(7, fn(i) { @complex.Complex::new((i + 1).to_double(), -0.5 * i.to_double()) })
  let czt_res = @fft.czt(x_c)
  let fft_res = @fft.fft(x_c)
  for i = 0; i < 7; i = i + 1 {
    assert_true((czt_res[i].re - fft_res[i].re).abs() < 1.0e-11)
    assert_true((czt_res[i].im - fft_res[i].im).abs() < 1.0e-11)
  }

  // 2. DCT/IDCT & DST/IDST roundtrip (both standard and orthonormal, odd and even length)
  let sig = [1.0, -2.5, 3.2, 0.5, -1.1, 4.0, 2.3]
  let d = @fft.dct(sig)
  let rec_d = @fft.idct(d)
  for i = 0; i < sig.length(); i = i + 1 {
    assert_true((rec_d[i] - sig[i]).abs() < 1.0e-11)
  }
  let do_ = @fft.dct(sig, ortho=true)
  let rec_do = @fft.idct(do_, ortho=true)
  for i = 0; i < sig.length(); i = i + 1 {
    assert_true((rec_do[i] - sig[i]).abs() < 1.0e-11)
  }
  let s = @fft.dst(sig)
  let rec_s = @fft.idst(s)
  for i = 0; i < sig.length(); i = i + 1 {
    assert_true((rec_s[i] - sig[i]).abs() < 1.0e-11)
  }
  let so = @fft.dst(sig, ortho=true)
  let rec_so = @fft.idst(so, ortho=true)
  for i = 0; i < sig.length(); i = i + 1 {
    assert_true((rec_so[i] - sig[i]).abs() < 1.0e-11)
  }

  // 3. Hilbert transform of cos(2*pi*3*t/N) -> cos + i*sin (unit envelope)
  let n = 32
  let cos_sig = Array::makei(n, fn(i) {
    @math.cos(@numeric.TAU * 3.0 * i.to_double() / n.to_double())
  })
  let analytic = @fft.hilbert(cos_sig)
  for i = 0; i < n; i = i + 1 {
    let expected_im = @math.sin(@numeric.TAU * 3.0 * i.to_double() / n.to_double())
    assert_true((analytic[i].re - cos_sig[i]).abs() < 1.0e-11)
    assert_true((analytic[i].im - expected_im).abs() < 1.0e-11)
    assert_true((analytic[i].norm() - 1.0).abs() < 1.0e-11)
  }

  // 4. rfft2 / irfft2 roundtrip on 6x7 real grid (odd nx)
  let grid = Array::makei(6, fn(r) {
    Array::makei(7, fn(c) { (r * 3 - c * 2).to_double() * 0.25 + 1.0 })
  })
  let spec2 = @fft.rfft2(grid)
  assert_eq(spec2.length(), 6)
  assert_eq(spec2[0].length(), 4)
  let back = @fft.irfft2(spec2, n_cols=7)
  for r = 0; r < 6; r = r + 1 {
    for c = 0; c < 7; c = c + 1 {
      assert_true((back[r][c] - grid[r][c]).abs() < 1.0e-11)
    }
  }
}
