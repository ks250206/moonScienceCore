///|
/// 3D real-to-complex / complex-to-real FFTs (`rfft3`, `irfft3`) and zero-boxing
/// split-buffer 1D FFT public APIs (`fft_split`, `ifft_split`, `rfft_split`, `irfft_split`).
/// Essential for plane-wave DFT charge density / Hartree potential grids.

///|
/// Zero-boxing 1D forward complex FFT on split `(re, im)` buffers of equal length `n`.
/// Supports both power-of-2 (via cached `FftPlan`) and arbitrary lengths.
pub fn fft_split(
  re : FixedArray[Double],
  im : FixedArray[Double],
) -> (FixedArray[Double], FixedArray[Double]) raise @numeric.NumericError {
  let n = re.length()
  if n != im.length() {
    raise @numeric.InvalidDimension(
      "fft_split: re length (\{n}) != im length (\{im.length()})",
    )
  }
  if n == 0 {
    return (FixedArray::make(0, 0.0), FixedArray::make(0, 0.0))
  }
  if n == 1 {
    return (re.copy(), im.copy())
  }
  let out_re = FixedArray::make(n, 0.0)
  let out_im = FixedArray::make(n, 0.0)
  if is_pow2(n) {
    let plan = get_cached_plan(n)
    let br = plan.bitrev
    for i = 0; i < n; i = i + 1 {
      let j = br.unsafe_get(i)
      out_re.unsafe_set(j, re.unsafe_get(i))
      out_im.unsafe_set(j, im.unsafe_get(i))
    }
    plan.exec_bitrev_split_fwd(out_re, out_im)
  } else {
    for i = 0; i < n; i = i + 1 {
      out_re.unsafe_set(i, re.unsafe_get(i))
      out_im.unsafe_set(i, im.unsafe_get(i))
    }
    fft_split_general(out_re, out_im, n, false)
  }
  (out_re, out_im)
}

///|
/// Zero-boxing 1D inverse complex FFT on split `(re, im)` buffers of equal length `n`
/// (normalized by `1 / n`). Supports both power-of-2 and arbitrary lengths.
pub fn ifft_split(
  re : FixedArray[Double],
  im : FixedArray[Double],
) -> (FixedArray[Double], FixedArray[Double]) raise @numeric.NumericError {
  let n = re.length()
  if n != im.length() {
    raise @numeric.InvalidDimension(
      "ifft_split: re length (\{n}) != im length (\{im.length()})",
    )
  }
  if n == 0 {
    return (FixedArray::make(0, 0.0), FixedArray::make(0, 0.0))
  }
  if n == 1 {
    return (re.copy(), im.copy())
  }
  let out_re = FixedArray::make(n, 0.0)
  let out_im = FixedArray::make(n, 0.0)
  if is_pow2(n) {
    let plan = get_cached_plan(n)
    let br = plan.bitrev
    for i = 0; i < n; i = i + 1 {
      let j = br.unsafe_get(i)
      out_re.unsafe_set(j, re.unsafe_get(i))
      out_im.unsafe_set(j, im.unsafe_get(i))
    }
    plan.exec_bitrev_split_inv(out_re, out_im)
  } else {
    for i = 0; i < n; i = i + 1 {
      out_re.unsafe_set(i, re.unsafe_get(i))
      out_im.unsafe_set(i, im.unsafe_get(i))
    }
    fft_split_general(out_re, out_im, n, true)
  }
  let inv_n = 1.0 / n.to_double()
  for i = 0; i < n; i = i + 1 {
    out_re.unsafe_set(i, out_re.unsafe_get(i) * inv_n)
    out_im.unsafe_set(i, out_im.unsafe_get(i) * inv_n)
  }
  (out_re, out_im)
}

///|
/// Zero-boxing 1D real-to-complex FFT returning split `(re, im)` buffers of length `n / 2 + 1`.
pub fn rfft_split(
  x : FixedArray[Double],
) -> (FixedArray[Double], FixedArray[Double]) {
  let n = x.length()
  if n == 0 {
    return (FixedArray::make(0, 0.0), FixedArray::make(0, 0.0))
  }
  let half = n / 2 + 1
  let out_re = FixedArray::make(half, 0.0)
  let out_im = FixedArray::make(half, 0.0)
  let work_len = if n == 1 { 1 } else if (n & 1) == 0 { n >> 1 } else { n }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  rfft_split_from_fixed(x, n, out_re, out_im, work_re, work_im)
  (out_re, out_im)
}

///|
/// Zero-boxing 1D complex-to-real inverse FFT on split Hermitian `(re, im)` buffers.
/// When `n < 0` (default), infers output length `2 * (re.length() - 1)` matching `numpy.fft.irfft`.
pub fn irfft_split(
  re : FixedArray[Double],
  im : FixedArray[Double],
  n~ : Int32 = -1,
) -> FixedArray[Double] raise @numeric.NumericError {
  let m_in = re.length()
  if m_in != im.length() {
    raise @numeric.InvalidDimension(
      "irfft_split: re length (\{m_in}) != im length (\{im.length()})",
    )
  }
  if m_in == 0 {
    return FixedArray::make(0, 0.0)
  }
  let out_len = if n < 0 { 2 * (m_in - 1) } else { n }
  if out_len <= 0 {
    raise @numeric.InvalidDimension(
      "irfft_split: output length must be positive",
    )
  }
  let out = FixedArray::make(out_len, 0.0)
  if out_len == 1 {
    out.unsafe_set(0, re.unsafe_get(0))
    return out
  }
  let half = out_len >> 1
  let work_len = if (out_len & 1) == 0 && m_in >= half + 1 {
    half
  } else {
    out_len
  }
  let work_re = FixedArray::make(work_len, 0.0)
  let work_im = FixedArray::make(work_len, 0.0)
  irfft_split_into_fixed(re, im, m_in, out_len, out, work_re, work_im)
  out
}

///|
/// 3D real-to-complex forward FFT over a real `nx x ny x nz` volume.
/// Output shape is `nx x ny x (nz / 2 + 1)`, matching `numpy.fft.rfftn` exactly.
/// Operates on flat split `FixedArray[Double]` buffers with cached `FftPlan`s.
pub fn rfft3(
  vol : Array[Array[Array[Double]]],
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
      raise @numeric.InvalidDimension("rfft3: ragged slice \{x}")
    }
    for y = 0; y < ny; y = y + 1 {
      if slice.unsafe_get(y).length() != nz {
        raise @numeric.InvalidDimension("rfft3: ragged row (\{x}, \{y})")
      }
    }
  }
  if nz == 0 {
    return Array::makei(nx, fn(_) { Array::makei(ny, fn(_) { [] }) })
  }
  let nz_out = nz / 2 + 1
  let nyz = ny * nz_out
  let total = nx * nyz
  let re = FixedArray::make(total, 0.0)
  let im = FixedArray::make(total, 0.0)
  // Pass 1: 1D real-to-complex FFT along z-axis
  let z_src = FixedArray::make(nz, 0.0)
  let z_out_re = FixedArray::make(nz_out, 0.0)
  let z_out_im = FixedArray::make(nz_out, 0.0)
  let z_work_len = if nz == 1 {
    1
  } else if (nz & 1) == 0 {
    nz >> 1
  } else {
    nz
  }
  let z_work_re = FixedArray::make(z_work_len, 0.0)
  let z_work_im = FixedArray::make(z_work_len, 0.0)
  for x = 0; x < nx; x = x + 1 {
    let slice = vol.unsafe_get(x)
    let x_off = x * nyz
    for y = 0; y < ny; y = y + 1 {
      let row = slice.unsafe_get(y)
      for z = 0; z < nz; z = z + 1 {
        z_src.unsafe_set(z, row.unsafe_get(z))
      }
      rfft_split_from_fixed(z_src, nz, z_out_re, z_out_im, z_work_re, z_work_im)
      let off = x_off + y * nz_out
      for kz = 0; kz < nz_out; kz = kz + 1 {
        re.unsafe_set(off + kz, z_out_re.unsafe_get(kz))
        im.unsafe_set(off + kz, z_out_im.unsafe_get(kz))
      }
    }
  }
  // Pass 2: 1D complex FFT along y-axis (direct 1-pencil for small slabs, tiled for large)
  let plan_y : FftPlan? = if is_pow2(ny) {
    Some(get_cached_plan(ny))
  } else {
    None
  }
  if nyz < 512 {
    let y_re = FixedArray::make(ny, 0.0)
    let y_im = FixedArray::make(ny, 0.0)
    for x = 0; x < nx; x = x + 1 {
      let x_off = x * nyz
      for kz = 0; kz < nz_out; kz = kz + 1 {
        let base0 = x_off + kz
        match plan_y {
          Some(p) => {
            let br = p.bitrev
            for y = 0; y < ny; y = y + 1 {
              let idx = base0 + y * nz_out
              let j = br.unsafe_get(y)
              y_re.unsafe_set(j, re.unsafe_get(idx))
              y_im.unsafe_set(j, im.unsafe_get(idx))
            }
            p.exec_bitrev_split_fwd(y_re, y_im)
          }
          None => {
            for y = 0; y < ny; y = y + 1 {
              let idx = base0 + y * nz_out
              y_re.unsafe_set(y, re.unsafe_get(idx))
              y_im.unsafe_set(y, im.unsafe_get(idx))
            }
            fft_split_general(y_re, y_im, ny, false)
          }
        }
        for y = 0; y < ny; y = y + 1 {
          let idx = base0 + y * nz_out
          re.unsafe_set(idx, y_re.unsafe_get(y))
          im.unsafe_set(idx, y_im.unsafe_get(y))
        }
      }
    }
  } else {
    let y_tile = if ny <= 128 { 16 } else { 8 }
    let y_buf_re = FixedArray::makei(y_tile, fn(_) { FixedArray::make(ny, 0.0) })
    let y_buf_im = FixedArray::makei(y_tile, fn(_) { FixedArray::make(ny, 0.0) })
    for x = 0; x < nx; x = x + 1 {
      let x_off = x * nyz
      let mut kz0 = 0
      while kz0 < nz_out {
        let b = if kz0 + y_tile < nz_out { y_tile } else { nz_out - kz0 }
        match plan_y {
          Some(p) => {
            let br = p.bitrev
            for y = 0; y < ny; y = y + 1 {
              let base = x_off + y * nz_out + kz0
              let j = br.unsafe_get(y)
              for t = 0; t < b; t = t + 1 {
                y_buf_re.unsafe_get(t).unsafe_set(j, re.unsafe_get(base + t))
                y_buf_im.unsafe_get(t).unsafe_set(j, im.unsafe_get(base + t))
              }
            }
            for t = 0; t < b; t = t + 1 {
              p.exec_bitrev_split_fwd(
                y_buf_re.unsafe_get(t),
                y_buf_im.unsafe_get(t),
              )
            }
          }
          None => {
            for y = 0; y < ny; y = y + 1 {
              let base = x_off + y * nz_out + kz0
              for t = 0; t < b; t = t + 1 {
                y_buf_re.unsafe_get(t).unsafe_set(y, re.unsafe_get(base + t))
                y_buf_im.unsafe_get(t).unsafe_set(y, im.unsafe_get(base + t))
              }
            }
            for t = 0; t < b; t = t + 1 {
              fft_split_general(
                y_buf_re.unsafe_get(t),
                y_buf_im.unsafe_get(t),
                ny,
                false,
              )
            }
          }
        }
        for y = 0; y < ny; y = y + 1 {
          let base = x_off + y * nz_out + kz0
          for t = 0; t < b; t = t + 1 {
            re.unsafe_set(base + t, y_buf_re.unsafe_get(t).unsafe_get(y))
            im.unsafe_set(base + t, y_buf_im.unsafe_get(t).unsafe_get(y))
          }
        }
        kz0 += b
      }
    }
  }
  // Pass 3: 1D complex FFT along x-axis + pack output
  let plan_x : FftPlan? = if is_pow2(nx) {
    Some(get_cached_plan(nx))
  } else {
    None
  }
  let out = Array::makei(nx, fn(_) {
    Array::makei(ny, fn(_) { Array::make(nz_out, @complex.Complex::zero()) })
  })
  if nyz < 512 {
    let x_re = FixedArray::make(nx, 0.0)
    let x_im = FixedArray::make(nx, 0.0)
    for y = 0; y < ny; y = y + 1 {
      let y_off = y * nz_out
      for kz = 0; kz < nz_out; kz = kz + 1 {
        let yz = y_off + kz
        match plan_x {
          Some(p) => {
            let br = p.bitrev
            for x = 0; x < nx; x = x + 1 {
              let idx = x * nyz + yz
              let j = br.unsafe_get(x)
              x_re.unsafe_set(j, re.unsafe_get(idx))
              x_im.unsafe_set(j, im.unsafe_get(idx))
            }
            p.exec_bitrev_split_fwd(x_re, x_im)
          }
          None => {
            for x = 0; x < nx; x = x + 1 {
              let idx = x * nyz + yz
              x_re.unsafe_set(x, re.unsafe_get(idx))
              x_im.unsafe_set(x, im.unsafe_get(idx))
            }
            fft_split_general(x_re, x_im, nx, false)
          }
        }
        for x = 0; x < nx; x = x + 1 {
          out
          .unsafe_get(x)
          .unsafe_get(y)
          .unsafe_set(
            kz,
            @complex.Complex::new(x_re.unsafe_get(x), x_im.unsafe_get(x)),
          )
        }
      }
    }
  } else {
    let x_tile = if nx <= 128 { 16 } else { 8 }
    let x_buf_re = FixedArray::makei(x_tile, fn(_) { FixedArray::make(nx, 0.0) })
    let x_buf_im = FixedArray::makei(x_tile, fn(_) { FixedArray::make(nx, 0.0) })
    let y_idx = FixedArray::make(x_tile, 0)
    let kz_idx = FixedArray::make(x_tile, 0)
    let mut yz0 = 0
    while yz0 < nyz {
      let b = if yz0 + x_tile < nyz { x_tile } else { nyz - yz0 }
      for t = 0; t < b; t = t + 1 {
        let yz = yz0 + t
        y_idx.unsafe_set(t, yz / nz_out)
        kz_idx.unsafe_set(t, yz % nz_out)
      }
      match plan_x {
        Some(p) => {
          let br = p.bitrev
          for x = 0; x < nx; x = x + 1 {
            let base = x * nyz + yz0
            let j = br.unsafe_get(x)
            for t = 0; t < b; t = t + 1 {
              x_buf_re.unsafe_get(t).unsafe_set(j, re.unsafe_get(base + t))
              x_buf_im.unsafe_get(t).unsafe_set(j, im.unsafe_get(base + t))
            }
          }
          for t = 0; t < b; t = t + 1 {
            p.exec_bitrev_split_fwd(
              x_buf_re.unsafe_get(t),
              x_buf_im.unsafe_get(t),
            )
          }
        }
        None => {
          for x = 0; x < nx; x = x + 1 {
            let base = x * nyz + yz0
            for t = 0; t < b; t = t + 1 {
              x_buf_re.unsafe_get(t).unsafe_set(x, re.unsafe_get(base + t))
              x_buf_im.unsafe_get(t).unsafe_set(x, im.unsafe_get(base + t))
            }
          }
          for t = 0; t < b; t = t + 1 {
            fft_split_general(
              x_buf_re.unsafe_get(t),
              x_buf_im.unsafe_get(t),
              nx,
              false,
            )
          }
        }
      }
      for x = 0; x < nx; x = x + 1 {
        let out_x = out.unsafe_get(x)
        for t = 0; t < b; t = t + 1 {
          out_x
          .unsafe_get(y_idx.unsafe_get(t))
          .unsafe_set(
            kz_idx.unsafe_get(t),
            @complex.Complex::new(
              x_buf_re.unsafe_get(t).unsafe_get(x),
              x_buf_im.unsafe_get(t).unsafe_get(x),
            ),
          )
        }
      }
      yz0 += b
    }
  }
  out
}

///|
/// 3D complex-to-real inverse FFT on a Hermitian-packed `nx x ny x m_z` spectrum.
/// When `nz < 0` (default), infers last-axis real length `2 * (m_z - 1)` matching `numpy.fft.irfftn`.
/// Operates on flat split `FixedArray[Double]` buffers with cached `FftPlan`s.
pub fn irfft3(
  spec : Array[Array[Array[@complex.Complex]]],
  nz~ : Int32 = -1,
) -> Array[Array[Array[Double]]] raise @numeric.NumericError {
  let nx = spec.length()
  if nx == 0 {
    return []
  }
  let ny = spec[0].length()
  if ny == 0 {
    return Array::makei(nx, fn(_) { [] })
  }
  let m_z = spec[0][0].length()
  for x = 0; x < nx; x = x + 1 {
    let slice = spec.unsafe_get(x)
    if slice.length() != ny {
      raise @numeric.InvalidDimension("irfft3: ragged slice \{x}")
    }
    for y = 0; y < ny; y = y + 1 {
      if slice.unsafe_get(y).length() != m_z {
        raise @numeric.InvalidDimension("irfft3: ragged row (\{x}, \{y})")
      }
    }
  }
  if m_z == 0 {
    return Array::makei(nx, fn(_) { Array::makei(ny, fn(_) { [] }) })
  }
  let out_nz = if nz < 0 { 2 * (m_z - 1) } else { nz }
  if out_nz <= 0 {
    raise @numeric.InvalidDimension("irfft3: output nz must be positive")
  }
  let nyz = ny * m_z
  let total = nx * nyz
  let re = FixedArray::make(total, 0.0)
  let im = FixedArray::make(total, 0.0)
  for x = 0; x < nx; x = x + 1 {
    let slice = spec.unsafe_get(x)
    let x_off = x * nyz
    for y = 0; y < ny; y = y + 1 {
      let row = slice.unsafe_get(y)
      let off = x_off + y * m_z
      for kz = 0; kz < m_z; kz = kz + 1 {
        let v = row.unsafe_get(kz)
        re.unsafe_set(off + kz, v.re)
        im.unsafe_set(off + kz, v.im)
      }
    }
  }
  // Pass 1: 1D complex IFFT along x-axis (direct 1-pencil for small slabs, tiled for large)
  let plan_x : FftPlan? = if is_pow2(nx) {
    Some(get_cached_plan(nx))
  } else {
    None
  }
  if nyz < 512 {
    let x_re = FixedArray::make(nx, 0.0)
    let x_im = FixedArray::make(nx, 0.0)
    for yz = 0; yz < nyz; yz = yz + 1 {
      match plan_x {
        Some(p) => {
          let br = p.bitrev
          for x = 0; x < nx; x = x + 1 {
            let idx = x * nyz + yz
            let j = br.unsafe_get(x)
            x_re.unsafe_set(j, re.unsafe_get(idx))
            x_im.unsafe_set(j, im.unsafe_get(idx))
          }
          p.exec_bitrev_split_inv(x_re, x_im)
        }
        None => {
          for x = 0; x < nx; x = x + 1 {
            let idx = x * nyz + yz
            x_re.unsafe_set(x, re.unsafe_get(idx))
            x_im.unsafe_set(x, im.unsafe_get(idx))
          }
          fft_split_general(x_re, x_im, nx, true)
        }
      }
      for x = 0; x < nx; x = x + 1 {
        let idx = x * nyz + yz
        re.unsafe_set(idx, x_re.unsafe_get(x))
        im.unsafe_set(idx, x_im.unsafe_get(x))
      }
    }
  } else {
    let x_tile = if nx <= 128 { 16 } else { 8 }
    let x_buf_re = FixedArray::makei(x_tile, fn(_) { FixedArray::make(nx, 0.0) })
    let x_buf_im = FixedArray::makei(x_tile, fn(_) { FixedArray::make(nx, 0.0) })
    let mut yz0 = 0
    while yz0 < nyz {
      let b = if yz0 + x_tile < nyz { x_tile } else { nyz - yz0 }
      match plan_x {
        Some(p) => {
          let br = p.bitrev
          for x = 0; x < nx; x = x + 1 {
            let base = x * nyz + yz0
            let j = br.unsafe_get(x)
            for t = 0; t < b; t = t + 1 {
              x_buf_re.unsafe_get(t).unsafe_set(j, re.unsafe_get(base + t))
              x_buf_im.unsafe_get(t).unsafe_set(j, im.unsafe_get(base + t))
            }
          }
          for t = 0; t < b; t = t + 1 {
            p.exec_bitrev_split_inv(
              x_buf_re.unsafe_get(t),
              x_buf_im.unsafe_get(t),
            )
          }
        }
        None => {
          for x = 0; x < nx; x = x + 1 {
            let base = x * nyz + yz0
            for t = 0; t < b; t = t + 1 {
              x_buf_re.unsafe_get(t).unsafe_set(x, re.unsafe_get(base + t))
              x_buf_im.unsafe_get(t).unsafe_set(x, im.unsafe_get(base + t))
            }
          }
          for t = 0; t < b; t = t + 1 {
            fft_split_general(
              x_buf_re.unsafe_get(t),
              x_buf_im.unsafe_get(t),
              nx,
              true,
            )
          }
        }
      }
      for x = 0; x < nx; x = x + 1 {
        let base = x * nyz + yz0
        for t = 0; t < b; t = t + 1 {
          re.unsafe_set(base + t, x_buf_re.unsafe_get(t).unsafe_get(x))
          im.unsafe_set(base + t, x_buf_im.unsafe_get(t).unsafe_get(x))
        }
      }
      yz0 += b
    }
  }
  // Pass 2: 1D complex IFFT along y-axis (scaled by 1 / (nx * ny))
  let plan_y : FftPlan? = if is_pow2(ny) {
    Some(get_cached_plan(ny))
  } else {
    None
  }
  let inv_xy = 1.0 / (nx * ny).to_double()
  if nyz < 512 {
    let y_re = FixedArray::make(ny, 0.0)
    let y_im = FixedArray::make(ny, 0.0)
    for x = 0; x < nx; x = x + 1 {
      let x_off = x * nyz
      for kz = 0; kz < m_z; kz = kz + 1 {
        let base0 = x_off + kz
        match plan_y {
          Some(p) => {
            let br = p.bitrev
            for y = 0; y < ny; y = y + 1 {
              let idx = base0 + y * m_z
              let j = br.unsafe_get(y)
              y_re.unsafe_set(j, re.unsafe_get(idx))
              y_im.unsafe_set(j, im.unsafe_get(idx))
            }
            p.exec_bitrev_split_inv(y_re, y_im)
          }
          None => {
            for y = 0; y < ny; y = y + 1 {
              let idx = base0 + y * m_z
              y_re.unsafe_set(y, re.unsafe_get(idx))
              y_im.unsafe_set(y, im.unsafe_get(idx))
            }
            fft_split_general(y_re, y_im, ny, true)
          }
        }
        for y = 0; y < ny; y = y + 1 {
          let idx = base0 + y * m_z
          re.unsafe_set(idx, y_re.unsafe_get(y) * inv_xy)
          im.unsafe_set(idx, y_im.unsafe_get(y) * inv_xy)
        }
      }
    }
  } else {
    let y_tile = if ny <= 128 { 16 } else { 8 }
    let y_buf_re = FixedArray::makei(y_tile, fn(_) { FixedArray::make(ny, 0.0) })
    let y_buf_im = FixedArray::makei(y_tile, fn(_) { FixedArray::make(ny, 0.0) })
    for x = 0; x < nx; x = x + 1 {
      let x_off = x * nyz
      let mut kz0 = 0
      while kz0 < m_z {
        let b = if kz0 + y_tile < m_z { y_tile } else { m_z - kz0 }
        match plan_y {
          Some(p) => {
            let br = p.bitrev
            for y = 0; y < ny; y = y + 1 {
              let base = x_off + y * m_z + kz0
              let j = br.unsafe_get(y)
              for t = 0; t < b; t = t + 1 {
                y_buf_re.unsafe_get(t).unsafe_set(j, re.unsafe_get(base + t))
                y_buf_im.unsafe_get(t).unsafe_set(j, im.unsafe_get(base + t))
              }
            }
            for t = 0; t < b; t = t + 1 {
              p.exec_bitrev_split_inv(
                y_buf_re.unsafe_get(t),
                y_buf_im.unsafe_get(t),
              )
            }
          }
          None => {
            for y = 0; y < ny; y = y + 1 {
              let base = x_off + y * m_z + kz0
              for t = 0; t < b; t = t + 1 {
                y_buf_re.unsafe_get(t).unsafe_set(y, re.unsafe_get(base + t))
                y_buf_im.unsafe_get(t).unsafe_set(y, im.unsafe_get(base + t))
              }
            }
            for t = 0; t < b; t = t + 1 {
              fft_split_general(
                y_buf_re.unsafe_get(t),
                y_buf_im.unsafe_get(t),
                ny,
                true,
              )
            }
          }
        }
        for y = 0; y < ny; y = y + 1 {
          let base = x_off + y * m_z + kz0
          for t = 0; t < b; t = t + 1 {
            re.unsafe_set(
              base + t,
              y_buf_re.unsafe_get(t).unsafe_get(y) * inv_xy,
            )
            im.unsafe_set(
              base + t,
              y_buf_im.unsafe_get(t).unsafe_get(y) * inv_xy,
            )
          }
        }
        kz0 += b
      }
    }
  }
  // Pass 3: 1D complex-to-real IFFT along z-axis (irfft_split_into_fixed divides by out_nz)
  let half = out_nz >> 1
  let z_work_len = if out_nz == 1 {
    1
  } else if (out_nz & 1) == 0 && m_z >= half + 1 {
    half
  } else {
    out_nz
  }
  let z_spec_re = FixedArray::make(m_z, 0.0)
  let z_spec_im = FixedArray::make(m_z, 0.0)
  let z_work_re = FixedArray::make(z_work_len, 0.0)
  let z_work_im = FixedArray::make(z_work_len, 0.0)
  let z_out = FixedArray::make(out_nz, 0.0)
  let out = Array::makei(nx, fn(_) {
    Array::makei(ny, fn(_) { Array::make(out_nz, 0.0) })
  })
  for x = 0; x < nx; x = x + 1 {
    let x_off = x * nyz
    let out_slice = out.unsafe_get(x)
    for y = 0; y < ny; y = y + 1 {
      let off = x_off + y * m_z
      for kz = 0; kz < m_z; kz = kz + 1 {
        z_spec_re.unsafe_set(kz, re.unsafe_get(off + kz))
        z_spec_im.unsafe_set(kz, im.unsafe_get(off + kz))
      }
      irfft_split_into_fixed(
        z_spec_re, z_spec_im, m_z, out_nz, z_out, z_work_re, z_work_im,
      )
      let out_row = out_slice.unsafe_get(y)
      for z = 0; z < out_nz; z = z + 1 {
        out_row.unsafe_set(z, z_out.unsafe_get(z))
      }
    }
  }
  out
}
