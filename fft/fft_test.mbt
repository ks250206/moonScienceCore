///|
test "FFT and IFFT for power-of-2 and prime lengths + Parseval's theorem" {
  // Power of 2: N = 16
  let x16 = Array::makei(16, fn(i) {
    let t = i.to_double() / 16.0
    @complex.Complex::new(
      @math.cos(@numeric.TAU * 3.0 * t),
      @math.sin(@numeric.TAU * 5.0 * t),
    )
  })
  let spec16 = @fft.fft(x16)
  let rec16 = @fft.ifft(spec16)
  for i = 0; i < 16; i = i + 1 {
    assert_true(rec16[i].approx_eq(x16[i], rtol=1.0e-12, atol=1.0e-12))
  }
  // Parseval: sum |x[n]|^2 == (1/N) * sum |X[k]|^2
  let mut e_time = 0.0
  let mut e_freq = 0.0
  for i = 0; i < 16; i = i + 1 {
    e_time += x16[i].norm_sq()
    e_freq += spec16[i].norm_sq()
  }
  assert_true(@numeric.approx_eq(e_time, e_freq / 16.0, rtol=1.0e-12))

  // Prime length: N = 17 (Bluestein's algorithm)
  let x17 = Array::makei(17, fn(i) {
    @complex.Complex::new((i * i % 7).to_double(), -i.to_double() * 0.25)
  })
  let spec17 = @fft.fft(x17)
  // Verify against naive DFT for bin k = 4
  let mut dft4 = @complex.Complex::zero()
  for n = 0; n < 17; n = n + 1 {
    let ang = -@numeric.TAU * (4 * n).to_double() / 17.0
    dft4 = dft4 + x17[n] * @complex.Complex::new(@math.cos(ang), @math.sin(ang))
  }
  assert_true(spec17[4].approx_eq(dft4, rtol=1.0e-11, atol=1.0e-11))
  let rec17 = @fft.ifft(spec17)
  for i = 0; i < 17; i = i + 1 {
    assert_true(rec17[i].approx_eq(x17[i], rtol=1.0e-11, atol=1.0e-11))
  }
}

///|
test "RFFT/IRFFT and 2D/3D FFT roundtrips" {
  // Odd length real signal N = 15
  let sig = Array::makei(15, fn(i) {
    @math.sin(0.7 * i.to_double()) + 0.3 * i.to_double()
  })
  let rs = @fft.rfft(sig)
  assert_eq(rs.length(), 8)
  let rec = @fft.irfft(rs, n=15)
  assert_true(@numeric.all_close(rec, sig, rtol=1.0e-11, atol=1.0e-11))

  // 2D FFT on 5x6 grid (non-pow2)
  let grid = Array::makei(5, fn(r) {
    Array::makei(6, fn(c) {
      @complex.Complex::new((r * 6 + c).to_double(), (r - c).to_double())
    })
  })
  let g_rec = @fft.ifft2(@fft.fft2(grid))
  for r = 0; r < 5; r = r + 1 {
    for c = 0; c < 6; c = c + 1 {
      assert_true(g_rec[r][c].approx_eq(grid[r][c], rtol=1.0e-11, atol=1.0e-11))
    }
  }

  // 3D FFT on 3x4x5 volume
  let vol = Array::makei(3, fn(x) {
    Array::makei(4, fn(y) {
      Array::makei(5, fn(z) {
        @complex.Complex::new((x + 2 * y - z).to_double(), (x * z).to_double())
      })
    })
  })
  let v_rec = @fft.ifft3(@fft.fft3(vol))
  for x = 0; x < 3; x = x + 1 {
    for y = 0; y < 4; y = y + 1 {
      for z = 0; z < 5; z = z + 1 {
        assert_true(
          v_rec[x][y][z].approx_eq(vol[x][y][z], rtol=1.0e-11, atol=1.0e-11),
        )
      }
    }
  }
}
