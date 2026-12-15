///|
/// Symmetric eigenvalue decomposition `A = V * diag(w) * V^T` via
/// Householder tridiagonalization (`tred2`) + implicit-shift QL (`tql2`),
/// matching LAPACK `dsyev`. Operates on contiguous row-major `FixedArray[Double]`
/// with unit-stride row-major updates in Steps 1–2 and row-stored `qt` in Step 3.

///|
fn eigh_tridiag(
  a : @matrix.Matrix,
  max_iter_per_ev : Int32,
) -> EighResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("eigh: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return { eigenvalues: [], eigenvectors: @matrix.Matrix::zeros(0, 0), }
  }
  if n == 1 {
    return {
      eigenvalues: [a.unsafe_get(0, 0)],
      eigenvectors: @matrix.Matrix::identity(1),
    }
  }
  // Symmetrize A into flat row-major buffer `z` (n x n)
  let a_raw = a.raw_data()
  let z = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    z.unsafe_set(ri + i, a_raw.unsafe_get(ri + i))
    for j = i + 1; j < n; j = j + 1 {
      let avg = 0.5 * (a_raw.unsafe_get(ri + j) + a_raw.unsafe_get(j * n + i))
      z.unsafe_set(ri + j, avg)
      z.unsafe_set(j * n + i, avg)
    }
  }
  let d = FixedArray::make(n, 0.0)
  let e = FixedArray::make(n, 0.0)
  // Step 1: Householder reduction to symmetric tridiagonal form (`tred2`, backward i = n-1..1)
  // All inner loops access lower triangle of `z` in unit-stride row-major order.
  for i = n - 1; i >= 1; i = i - 1 {
    let l = i - 1
    let ri = i * n
    let mut scale = 0.0
    for k = 0; k <= l; k = k + 1 {
      scale += z.unsafe_get(ri + k).abs()
    }
    if scale == 0.0 || l == 0 {
      e.unsafe_set(i, z.unsafe_get(ri + l))
      d.unsafe_set(i, 0.0)
    } else {
      let inv_scale = 1.0 / scale
      let mut h = 0.0
      for k = 0; k <= l; k = k + 1 {
        let v = z.unsafe_get(ri + k) * inv_scale
        z.unsafe_set(ri + k, v)
        h += v * v
      }
      let f = z.unsafe_get(ri + l)
      let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() }
      e.unsafe_set(i, scale * g)
      h -= f * g
      z.unsafe_set(ri + l, f - g)
      let inv_h = 1.0 / h
      // Symmetric mat-vec p = (Z[0..l, 0..l] * u) / h using lower triangle in row-major order
      for k = 0; k <= l; k = k + 1 {
        e.unsafe_set(k, 0.0)
      }
      for j = 0; j <= l; j = j + 1 {
        let rj = j * n
        let uj = z.unsafe_get(ri + j)
        // Store scaled reflector u/h in column i of z
        z.unsafe_set(rj + i, uj * inv_h)
        let mut s = z.unsafe_get(rj + j) * uj
        for k = 0; k < j; k = k + 1 {
          let zjk = z.unsafe_get(rj + k)
          s += zjk * z.unsafe_get(ri + k)
          e.unsafe_set(k, e.unsafe_get(k) + zjk * uj)
        }
        e.unsafe_set(j, e.unsafe_get(j) + s)
      }
      let mut ff = 0.0
      for j = 0; j <= l; j = j + 1 {
        let pj = e.unsafe_get(j) * inv_h
        e.unsafe_set(j, pj)
        ff += pj * z.unsafe_get(ri + j)
      }
      let hh = ff / (h + h)
      // Form q_j = p_j - hh * u_j and symmetric rank-2 update of lower triangle (row-major)
      for j = 0; j <= l; j = j + 1 {
        let uj = z.unsafe_get(ri + j)
        let qj = e.unsafe_get(j) - hh * uj
        e.unsafe_set(j, qj)
        let rj = j * n
        for k = 0; k <= j; k = k + 1 {
          z.unsafe_set(
            rj + k,
            z.unsafe_get(rj + k) -
            uj * e.unsafe_get(k) -
            qj * z.unsafe_get(ri + k),
          )
        }
      }
      d.unsafe_set(i, h)
    }
  }
  d.unsafe_set(0, 0.0)
  e.unsafe_set(0, 0.0)
  // Step 2: Accumulate orthogonal transformation matrix Q in `z` using row-major loop inversion
  let g_buf = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let l = i - 1
    let ri = i * n
    let hi = d.unsafe_get(i)
    if hi != 0.0 {
      let inv_h = 1.0 / hi
      for j = 0; j <= l; j = j + 1 {
        g_buf.unsafe_set(j, 0.0)
      }
      for k = 0; k <= l; k = k + 1 {
        let uk = z.unsafe_get(ri + k)
        let rk = k * n
        for j = 0; j <= l; j = j + 1 {
          g_buf.unsafe_set(j, g_buf.unsafe_get(j) + uk * z.unsafe_get(rk + j))
        }
      }
      for j = 0; j <= l; j = j + 1 {
        g_buf.unsafe_set(j, g_buf.unsafe_get(j) * inv_h)
      }
      for k = 0; k <= l; k = k + 1 {
        let uk = z.unsafe_get(ri + k)
        let rk = k * n
        for j = 0; j <= l; j = j + 1 {
          z.unsafe_set(rk + j, z.unsafe_get(rk + j) - uk * g_buf.unsafe_get(j))
        }
      }
    }
    d.unsafe_set(i, z.unsafe_get(ri + i))
    z.unsafe_set(ri + i, 1.0)
    for j = 0; j <= l; j = j + 1 {
      z.unsafe_set(j * n + i, 0.0)
      z.unsafe_set(ri + j, 0.0)
    }
  }
  // 32x32 tiled transpose of Q into `qt` (rows = eigenvectors) for L1-resident QL Givens rotations
  let qt = FixedArray::make(n * n, 0.0)
  let tile = 32
  let mut i0 = 0
  while i0 < n {
    let i_end = if i0 + tile < n { i0 + tile } else { n }
    let mut j0 = 0
    while j0 < n {
      let j_end = if j0 + tile < n { j0 + tile } else { n }
      for i = i0; i < i_end; i = i + 1 {
        let ri = i * n
        for j = j0; j < j_end; j = j + 1 {
          qt.unsafe_set(j * n + i, z.unsafe_get(ri + j))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  // Shift subdiagonal e[1..n-1] down to e[0..n-2], e[n-1] = 0
  for i = 1; i < n; i = i + 1 {
    e.unsafe_set(i - 1, e.unsafe_get(i))
  }
  e.unsafe_set(n - 1, 0.0)
  // Step 3: Implicit-shift symmetric QL (`tql2`)
  let eps = @numeric.EPSILON
  let mut t_norm = 0.0
  for i = 0; i < n; i = i + 1 {
    let s = d.unsafe_get(i).abs() + e.unsafe_get(i).abs()
    if s > t_norm {
      t_norm = s
    }
  }
  let tiny = @cmp.maximum(eps * t_norm, 1.0e-300)
  for l = 0; l < n; l = l + 1 {
    let mut iter = 0
    while true {
      // Find smallest m >= l with negligible e[m]
      let mut m = l
      while m < n - 1 {
        let dd = d.unsafe_get(m).abs() + d.unsafe_get(m + 1).abs()
        let thresh = if dd > 0.0 { eps * dd } else { tiny }
        if e.unsafe_get(m).abs() <= thresh {
          break
        }
        m += 1
      }
      if m == l {
        break
      }
      iter += 1
      if iter > max_iter_per_ev {
        raise @numeric.NonConvergence("eigh: symmetric QL did not converge")
      }
      // Wilkinson shift
      let dl = d.unsafe_get(l)
      let el = e.unsafe_get(l)
      let mut g = (d.unsafe_get(l + 1) - dl) / (2.0 * el)
      let r = @math.hypot(g, 1.0)
      let sgn_g = if g >= 0.0 { r } else { -r }
      g = d.unsafe_get(m) - dl + el / (g + sgn_g)
      let mut s = 1.0
      let mut c = 1.0
      let mut p = 0.0
      // Chase bulge from m - 1 down to l
      for i = m - 1; i >= l; i = i - 1 {
        let f = s * e.unsafe_get(i)
        let b = c * e.unsafe_get(i)
        let rr = @math.hypot(f, g)
        e.unsafe_set(i + 1, rr)
        if rr == 0.0 {
          d.unsafe_set(i + 1, d.unsafe_get(i + 1) - p)
          e.unsafe_set(m, 0.0)
          break
        }
        s = f / rr
        c = g / rr
        let di1 = d.unsafe_get(i + 1)
        let di = d.unsafe_get(i)
        g = di1 - p
        let t = (di - g) * s + 2.0 * c * b
        p = s * t
        d.unsafe_set(i + 1, g + p)
        g = c * t - b
        // Update contiguous rows (i, i + 1) of qt
        apply_givens_rows(qt, i, i + 1, n, c, -s)
      }
      d.unsafe_set(l, d.unsafe_get(l) - p)
      e.unsafe_set(l, g)
      e.unsafe_set(m, 0.0)
    }
  }
  // Step 4: Sort eigenvalues ascending and pack V (columns = eigenvectors) via tiled transpose
  let order = Array::makei(n, fn(i) { i })
  for i = 1; i < n; i = i + 1 {
    let key = order[i]
    let kv = d.unsafe_get(key)
    let mut j = i - 1
    while j >= 0 && d.unsafe_get(order[j]) > kv {
      order[j + 1] = order[j]
      j -= 1
    }
    order[j + 1] = key
  }
  let sorted_vals = Array::makei(n, fn(i) { d.unsafe_get(order[i]) })
  let v_out = @matrix.Matrix::zeros(n, n)
  let v_raw = v_out.raw_data()
  let mut c0 = 0
  while c0 < n {
    let c_end = if c0 + tile < n { c0 + tile } else { n }
    let mut r0 = 0
    while r0 < n {
      let r_end = if r0 + tile < n { r0 + tile } else { n }
      for col = c0; col < c_end; col = col + 1 {
        let src_off = order[col] * n
        for r = r0; r < r_end; r = r + 1 {
          v_raw.unsafe_set(r * n + col, qt.unsafe_get(src_off + r))
        }
      }
      r0 += tile
    }
    c0 += tile
  }
  { eigenvalues: sorted_vals, eigenvectors: v_out, }
}
