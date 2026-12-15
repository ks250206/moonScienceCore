///|
fn assert_fft_close(actual : Double, expected : Double, tol : Double) -> Unit {
  let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
  let err = (actual - expected).abs()
  if !@numeric.is_finite(actual) || !(err <= tol * scale) {
    abort(
      "expected \{expected}, got \{actual} (err=\{err}, tol=\{tol * scale})",
    )
  }
}

///|
test "fft_split and ifft_split match fft/ifft for pow2 and non-pow2" {
  let sizes : Array[Int32] = [1, 8, 12, 15, 32]
  for n in sizes {
    let re = FixedArray::makei(n, fn(i) {
      @math.sin(0.37 * i.to_double() + 0.1) + 0.25 * (i % 3).to_double()
    })
    let im = FixedArray::makei(n, fn(i) {
      @math.cos(0.51 * i.to_double() - 0.2)
    })
    let arr = Array::makei(n, fn(i) { @complex.Complex::new(re[i], im[i]) })
    let ref_fwd = @fft.fft(arr)
    let (sp_re, sp_im) = @fft.fft_split(re, im)
    for i = 0; i < n; i = i + 1 {
      assert_fft_close(sp_re[i], ref_fwd[i].re, 1.0e-12)
      assert_fft_close(sp_im[i], ref_fwd[i].im, 1.0e-12)
    }
    let (rt_re, rt_im) = @fft.ifft_split(sp_re, sp_im)
    for i = 0; i < n; i = i + 1 {
      assert_fft_close(rt_re[i], re[i], 1.0e-12)
      assert_fft_close(rt_im[i], im[i], 1.0e-12)
    }
  }
}

///|
test "rfft_split and irfft_split match rfft/irfft for even and odd lengths" {
  let sizes : Array[Int32] = [1, 8, 12, 13, 16, 25]
  for n in sizes {
    let x = FixedArray::makei(n, fn(i) {
      @math.cos(0.41 * i.to_double()) + 0.3 * @math.sin(1.13 * i.to_double())
    })
    let x_arr = Array::makei(n, fn(i) { x[i] })
    let ref_spec = @fft.rfft(x_arr)
    let (s_re, s_im) = @fft.rfft_split(x)
    let half = n / 2 + 1
    if s_re.length() != half || s_im.length() != half {
      abort("rfft_split: wrong output length")
    }
    for k = 0; k < half; k = k + 1 {
      assert_fft_close(s_re[k], ref_spec[k].re, 1.0e-12)
      assert_fft_close(s_im[k], ref_spec[k].im, 1.0e-12)
    }
    let rt = if (n & 1) == 0 && n >= 2 {
      @fft.irfft_split(s_re, s_im)
    } else {
      @fft.irfft_split(s_re, s_im, n~)
    }
    if rt.length() != n {
      abort("irfft_split: wrong reconstructed length")
    }
    for i = 0; i < n; i = i + 1 {
      assert_fft_close(rt[i], x[i], 1.0e-12)
    }
  }
}

///|
test "rfft3 and irfft3 match fft3 and roundtrip for pow2 and arbitrary shapes" {
  let shapes : Array[(Int32, Int32, Int32)] = [(4, 8, 8), (4, 6, 6), (3, 5, 7)]
  for sh in shapes {
    let (nx, ny, nz) = sh
    let vol = Array::makei(nx, fn(x) {
      Array::makei(ny, fn(y) {
        Array::makei(nz, fn(z) {
          let fx = x.to_double()
          let fy = y.to_double()
          let fz = z.to_double()
          @math.sin(0.7 * fx + 0.4 * fy + 0.9 * fz) +
          0.3 * @math.cos(1.3 * fx - 0.5 * fy + 0.2 * fz)
        })
      })
    })
    let cvol = Array::makei(nx, fn(x) {
      Array::makei(ny, fn(y) {
        Array::makei(nz, fn(z) { @complex.Complex::from_real(vol[x][y][z]) })
      })
    })
    let spec_ref = @fft.fft3(cvol)
    let spec = @fft.rfft3(vol)
    let nz_out = nz / 2 + 1
    if spec.length() != nx ||
      spec[0].length() != ny ||
      spec[0][0].length() != nz_out {
      abort("rfft3: unexpected output shape")
    }
    for x = 0; x < nx; x = x + 1 {
      for y = 0; y < ny; y = y + 1 {
        for kz = 0; kz < nz_out; kz = kz + 1 {
          assert_fft_close(spec[x][y][kz].re, spec_ref[x][y][kz].re, 1.0e-11)
          assert_fft_close(spec[x][y][kz].im, spec_ref[x][y][kz].im, 1.0e-11)
        }
      }
    }
    let rec = if (nz & 1) == 0 {
      @fft.irfft3(spec)
    } else {
      @fft.irfft3(spec, nz~)
    }
    if rec.length() != nx || rec[0].length() != ny || rec[0][0].length() != nz {
      abort("irfft3: unexpected reconstructed shape")
    }
    for x = 0; x < nx; x = x + 1 {
      for y = 0; y < ny; y = y + 1 {
        for z = 0; z < nz; z = z + 1 {
          assert_fft_close(rec[x][y][z], vol[x][y][z], 1.0e-11)
        }
      }
    }
  }
}
