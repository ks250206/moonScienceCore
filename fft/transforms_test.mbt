///|
test "czt, dct/idct, dst/idst, hilbert, rfft2/irfft2" {
  // 1. CZT with default params matches DFT on prime length 7
  let x_c = Array::makei(7, fn(i) {
    @complex.Complex::new((i + 1).to_double(), -0.5 * i.to_double())
  })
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
    let expected_im = @math.sin(
      @numeric.TAU * 3.0 * i.to_double() / n.to_double(),
    )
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

///|
test "fft accuracy across pow2, 5-smooth, prime, dct/dst direct, spiral czt, odd hilbert, pow2 2d/3d" {
  // 1. FFT against naive DFT for 5-smooth (6, 15, 25, 60) and prime (23) and pow2 (64)
  for n in [6, 15, 23, 25, 60, 64] {
    let x = Array::makei(n, fn(i) {
      @complex.Complex::new(
        @math.sin(0.37 * i.to_double() + 0.2),
        @math.cos(0.61 * i.to_double() - 0.4),
      )
    })
    let spec = @fft.fft(x)
    // Check 3 frequency bins against naive DFT
    for k in [0, 1, n / 2, n - 1] {
      let mut ref_k = @complex.Complex::zero()
      for j = 0; j < n; j = j + 1 {
        let ang = -@numeric.TAU * (k * j).to_double() / n.to_double()
        ref_k = ref_k +
          x[j] * @complex.Complex::new(@math.cos(ang), @math.sin(ang))
      }
      assert_true(spec[k].approx_eq(ref_k, rtol=1.0e-11, atol=1.0e-11))
    }
    let rec = @fft.ifft(spec)
    for i = 0; i < n; i = i + 1 {
      assert_true(rec[i].approx_eq(x[i], rtol=1.0e-11, atol=1.0e-11))
    }
  }

  // 2. RFFT/IRFFT for pow2 (16, 256), even 5-smooth (12, 30), even prime-factor (14), odd (15)
  for n in [12, 14, 15, 16, 30, 256] {
    let s = Array::makei(n, fn(i) {
      @math.sin(0.41 * i.to_double()) + 0.1 * i.to_double()
    })
    let rf = @fft.rfft(s)
    let cf = @fft.fft(
      Array::makei(n, fn(i) { @complex.Complex::from_real(s[i]) }),
    )
    for k = 0; k < n / 2 + 1; k = k + 1 {
      assert_true(rf[k].approx_eq(cf[k], rtol=1.0e-11, atol=1.0e-11))
    }
    let back = @fft.irfft(rf, n~)
    assert_true(@numeric.all_close(back, s, rtol=1.0e-11, atol=1.0e-11))
  }

  // 3. DCT-II and DST-II against exact direct formula for even (8, 12) and odd (7)
  for n in [7, 8, 12] {
    let x = Array::makei(n, fn(i) {
      @math.sin(0.9 * i.to_double() + 0.1) * (i + 1).to_double()
    })
    let d = @fft.dct(x)
    let s = @fft.dst(x)
    for k = 0; k < n; k = k + 1 {
      let mut dc = 0.0
      let mut ds = 0.0
      for j = 0; j < n; j = j + 1 {
        dc += 2.0 *
          x[j] *
          @math.cos(
            @numeric.PI *
            k.to_double() *
            (2 * j + 1).to_double() /
            (2 * n).to_double(),
          )
        ds += 2.0 *
          x[j] *
          @math.sin(
            @numeric.PI *
            (k + 1).to_double() *
            (2 * j + 1).to_double() /
            (2 * n).to_double(),
          )
      }
      assert_true((d[k] - dc).abs() < 1.0e-11)
      assert_true((s[k] - ds).abs() < 1.0e-11)
    }
    assert_true(@numeric.all_close(@fft.idct(d), x, rtol=1.0e-11, atol=1.0e-11))
    assert_true(@numeric.all_close(@fft.idst(s), x, rtol=1.0e-11, atol=1.0e-11))
    let do_ = @fft.dct(x, ortho=true)
    assert_true(
      @numeric.all_close(
        @fft.idct(do_, ortho=true),
        x,
        rtol=1.0e-11,
        atol=1.0e-11,
      ),
    )
    let so = @fft.dst(x, ortho=true)
    assert_true(
      @numeric.all_close(
        @fft.idst(so, ortho=true),
        x,
        rtol=1.0e-11,
        atol=1.0e-11,
      ),
    )
  }

  // 4. CZT with spiral contour (|w| != 1, |a| != 1, m != n) vs direct sum
  let x_czt = Array::makei(9, fn(i) {
    @complex.Complex::new((i - 3).to_double(), 0.5 * i.to_double())
  })
  let w_sp = @complex.Complex::new(
    0.95 * @math.cos(-0.4),
    0.95 * @math.sin(-0.4),
  )
  let a_sp = @complex.Complex::new(1.05 * @math.cos(0.2), 1.05 * @math.sin(0.2))
  let czt_sp = @fft.czt(x_czt, m=13, w=w_sp, a=a_sp)
  for k = 0; k < 13; k = k + 1 {
    let mut expected = @complex.Complex::zero()
    let mut a_pow = @complex.Complex::one()
    let inv_a = @complex.Complex::one() / a_sp
    let mut wk = @complex.Complex::one()
    for _t = 0; _t < k; _t = _t + 1 {
      wk = wk * w_sp
    }
    let mut w_kn = @complex.Complex::one()
    for j = 0; j < 9; j = j + 1 {
      expected = expected + x_czt[j] * a_pow * w_kn
      a_pow = a_pow * inv_a
      w_kn = w_kn * wk
    }
    assert_true(czt_sp[k].approx_eq(expected, rtol=1.0e-11, atol=1.0e-11))
  }

  // 5. Hilbert on odd length 15
  let h_odd = @fft.hilbert(
    Array::makei(15, fn(i) {
      @math.cos(@numeric.TAU * 2.0 * i.to_double() / 15.0)
    }),
  )
  for i = 0; i < 15; i = i + 1 {
    let ang = @numeric.TAU * 2.0 * i.to_double() / 15.0
    assert_true((h_odd[i].re - @math.cos(ang)).abs() < 1.0e-11)
    assert_true((h_odd[i].im - @math.sin(ang)).abs() < 1.0e-11)
  }

  // 6. rfft2 / irfft2 on pow2 8x8 and fft3 / ifft3 on pow2 4x4x4
  let g8 = Array::makei(8, fn(r) {
    Array::makei(8, fn(c) { @math.sin(0.3 * (r * 8 + c).to_double()) })
  })
  let g8_back = @fft.irfft2(@fft.rfft2(g8))
  for r = 0; r < 8; r = r + 1 {
    assert_true(
      @numeric.all_close(g8_back[r], g8[r], rtol=1.0e-12, atol=1.0e-12),
    )
  }
  let v4 = Array::makei(4, fn(x) {
    Array::makei(4, fn(y) {
      Array::makei(4, fn(z) {
        @complex.Complex::new(
          (x * 16 + y * 4 + z).to_double(),
          (x - y + z).to_double(),
        )
      })
    })
  })
  let v4_back = @fft.ifft3(@fft.fft3(v4))
  for x = 0; x < 4; x = x + 1 {
    for y = 0; y < 4; y = y + 1 {
      for z = 0; z < 4; z = z + 1 {
        assert_true(
          v4_back[x][y][z].approx_eq(v4[x][y][z], rtol=1.0e-12, atol=1.0e-12),
        )
      }
    }
  }

  // 7. Mutating public fields of a returned FftPlan must NOT poison cached FFTs
  let poisoned = @fft.FftPlan::new(8)
  poisoned.bitrev[0] = 999999
  poisoned.cos_fwd[0] = 12345.0
  let probe = Array::makei(8, fn(i) {
    @complex.Complex::from_real(i.to_double())
  })
  let got = @fft.ifft(@fft.fft(probe))
  for i = 0; i < 8; i = i + 1 {
    assert_true(got[i].approx_eq(probe[i], rtol=1.0e-12, atol=1.0e-12))
  }
}
