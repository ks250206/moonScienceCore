///|
/// High-performance Thin SVD (`A = U * diag(s) * Vt`, `m >= n`) via
/// Chan's R-SVD (for `m >= 2 * n`), Householder Bidiagonalization (row-major loop inverted),
/// and Golub-Kahan Implicit-Shift QR (Golub-Reinsch / LAPACK `dgesvd`).
/// Stores `U^T` (`n x m`) and `V^T` (`n x n`) in row-major `FixedArray[Double]` so every
/// Givens rotation streams sequentially in L1 cache.

///|
/// Compute Givens rotation `(c, s, r)` such that:
/// `[c, s; -s, c] * [a; b] = [r; 0]` with `r >= 0`.
fn svd_givens(a : Double, b : Double) -> (Double, Double, Double) {
  if b == 0.0 {
    return (1.0, 0.0, a)
  }
  if a == 0.0 {
    if b >= 0.0 {
      return (0.0, 1.0, b)
    } else {
      return (0.0, -1.0, -b)
    }
  }
  let r = @math.hypot(a, b)
  (a / r, b / r, r)
}

///|
/// Apply Givens rotation `(c, s)` to contiguous rows `r1` and `r2` (length `len`)
/// of flat row-major `FixedArray[Double]` `mat`:
/// `row[r1]' =  c * row[r1] + s * row[r2]`
/// `row[r2]' = -s * row[r1] + c * row[r2]`
fn apply_givens_rows(
  mat : FixedArray[Double],
  r1 : Int32,
  r2 : Int32,
  len : Int32,
  c : Double,
  s : Double,
) -> Unit {
  let off1 = r1 * len
  let off2 = r2 * len
  let mut j = 0
  while j + 3 < len {
    let x0 = mat.unsafe_get(off1 + j)
    let y0 = mat.unsafe_get(off2 + j)
    mat.unsafe_set(off1 + j, c * x0 + s * y0)
    mat.unsafe_set(off2 + j, -s * x0 + c * y0)

    let x1 = mat.unsafe_get(off1 + j + 1)
    let y1 = mat.unsafe_get(off2 + j + 1)
    mat.unsafe_set(off1 + j + 1, c * x1 + s * y1)
    mat.unsafe_set(off2 + j + 1, -s * x1 + c * y1)

    let x2 = mat.unsafe_get(off1 + j + 2)
    let y2 = mat.unsafe_get(off2 + j + 2)
    mat.unsafe_set(off1 + j + 2, c * x2 + s * y2)
    mat.unsafe_set(off2 + j + 2, -s * x2 + c * y2)

    let x3 = mat.unsafe_get(off1 + j + 3)
    let y3 = mat.unsafe_get(off2 + j + 3)
    mat.unsafe_set(off1 + j + 3, c * x3 + s * y3)
    mat.unsafe_set(off2 + j + 3, -s * x3 + c * y3)
    j += 4
  }
  while j < len {
    let x = mat.unsafe_get(off1 + j)
    let y = mat.unsafe_get(off2 + j)
    mat.unsafe_set(off1 + j, c * x + s * y)
    mat.unsafe_set(off2 + j, -s * x + c * y)
    j += 1
  }
}

///|
/// Golub-Reinsch Thin SVD for `m >= n`: `A = U * diag(s) * Vt`.
/// Uses Chan's R-SVD (`A = Q * R`, then SVD of `n x n` `R`, `U = Q * U_r`) when `m >= 2 * n`.
fn svd_bidiag_tall(
  a : @matrix.Matrix,
  max_iter_per_sv : Int32,
) -> SvdResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if n == 0 {
    return {
      u: @matrix.Matrix::zeros(m, 0),
      s: [],
      vt: @matrix.Matrix::zeros(0, 0),
    }
  }
  // Chan's R-SVD: when m >= 2*n and n >= 2, reduce to n x n via QR first
  if m >= 2 * n && n >= 2 {
    let qr_res = qr(a)
    let sub = svd_bidiag_tall(qr_res.r, max_iter_per_sv)
    let u_full = qr_res.q.mat_mul(sub.u)
    return { u: u_full, s: sub.s, vt: sub.vt, }
  }
  // Copy A into working buffer `b` (m x n)
  let b = a.raw_data().copy()
  let d = FixedArray::make(n, 0.0)
  let e = FixedArray::make(n, 0.0)
  let beta_u = FixedArray::make(n, 0.0)
  let beta_v = FixedArray::make(n, 0.0)
  let w = FixedArray::make(n, 0.0)
  // Step 1: Householder bidiagonalization B = U_0^T * A * V_0
  // Store left reflectors in lower columns of `b`, right reflectors in upper rows of `b`.
  for k = 0; k < n; k = k + 1 {
    // 1a. Left Householder reflector on b[k..m-1, k]
    let mut norm_sq = 0.0
    for i = k; i < m; i = i + 1 {
      let val = b.unsafe_get(i * n + k)
      norm_sq += val * val
    }
    let norm = norm_sq.sqrt()
    if norm > 0.0 {
      let akk = b.unsafe_get(k * n + k)
      let sgn = if akk >= 0.0 { norm } else { -norm }
      let v0 = akk + sgn
      b.unsafe_set(k * n + k, v0)
      let inv_h = 1.0 / (sgn * v0)
      beta_u.unsafe_set(k, inv_h)
      d.unsafe_set(k, -sgn)
      // Row-major left reflector application to columns j = k+1 .. n-1
      if k + 1 < n {
        for j = k + 1; j < n; j = j + 1 {
          w.unsafe_set(j, 0.0)
        }
        for i = k; i < m; i = i + 1 {
          let ri = i * n
          let bik = b.unsafe_get(ri + k)
          if bik != 0.0 {
            for j = k + 1; j < n; j = j + 1 {
              w.unsafe_set(j, w.unsafe_get(j) + bik * b.unsafe_get(ri + j))
            }
          }
        }
        for j = k + 1; j < n; j = j + 1 {
          w.unsafe_set(j, w.unsafe_get(j) * inv_h)
        }
        for i = k; i < m; i = i + 1 {
          let ri = i * n
          let bik = b.unsafe_get(ri + k)
          if bik != 0.0 {
            for j = k + 1; j < n; j = j + 1 {
              b.unsafe_set(ri + j, b.unsafe_get(ri + j) - bik * w.unsafe_get(j))
            }
          }
        }
      }
    } else {
      d.unsafe_set(k, 0.0)
      beta_u.unsafe_set(k, 0.0)
    }
    // 1b. Right Householder reflector on b[k, k+1..n-1]
    if k + 1 < n {
      let l = k + 1
      if k + 2 < n {
        let rk = k * n
        let mut rnorm_sq = 0.0
        for j = l; j < n; j = j + 1 {
          let val = b.unsafe_get(rk + j)
          rnorm_sq += val * val
        }
        let rnorm = rnorm_sq.sqrt()
        if rnorm > 0.0 {
          let akl = b.unsafe_get(rk + l)
          let sgn = if akl >= 0.0 { rnorm } else { -rnorm }
          let v0 = akl + sgn
          b.unsafe_set(rk + l, v0)
          let inv_h = 1.0 / (sgn * v0)
          beta_v.unsafe_set(k, inv_h)
          e.unsafe_set(k, -sgn)
          // Apply right reflector to rows i = k+1 .. m-1 (contiguous row access)
          for i = k + 1; i < m; i = i + 1 {
            let ri = i * n
            let mut dot = 0.0
            for j = l; j < n; j = j + 1 {
              dot += b.unsafe_get(ri + j) * b.unsafe_get(rk + j)
            }
            let f = dot * inv_h
            if f != 0.0 {
              for j = l; j < n; j = j + 1 {
                b.unsafe_set(
                  ri + j,
                  b.unsafe_get(ri + j) - f * b.unsafe_get(rk + j),
                )
              }
            }
          }
        } else {
          e.unsafe_set(k, 0.0)
          beta_v.unsafe_set(k, 0.0)
        }
      } else {
        // Last superdiagonal entry e[n - 2] = b[n - 2, n - 1]
        e.unsafe_set(k, b.unsafe_get(k * n + l))
        beta_v.unsafe_set(k, 0.0)
      }
    }
  }
  // Step 2: Accumulate V^T (n x n, rows are columns of V) backward
  let vt = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    vt.unsafe_set(i * n + i, 1.0)
  }
  for k = n - 3; k >= 0; k = k - 1 {
    let inv_h = beta_v.unsafe_get(k)
    if inv_h != 0.0 {
      let l = k + 1
      let rk = k * n
      for j = l; j < n; j = j + 1 {
        let rj = j * n
        let mut dot = 0.0
        for p = l; p < n; p = p + 1 {
          dot += vt.unsafe_get(rj + p) * b.unsafe_get(rk + p)
        }
        let f = dot * inv_h
        if f != 0.0 {
          for p = l; p < n; p = p + 1 {
            vt.unsafe_set(
              rj + p,
              vt.unsafe_get(rj + p) - f * b.unsafe_get(rk + p),
            )
          }
        }
      }
    }
  }
  // Step 3: Accumulate U^T (n x m, rows are columns of thin U) backward
  let ut = FixedArray::make(n * m, 0.0)
  for i = 0; i < n; i = i + 1 {
    ut.unsafe_set(i * m + i, 1.0)
  }
  let uk = FixedArray::make(m, 0.0)
  for k = n - 1; k >= 0; k = k - 1 {
    let inv_h = beta_u.unsafe_get(k)
    if inv_h != 0.0 {
      let u_len = m - k
      for i = 0; i < u_len; i = i + 1 {
        uk.unsafe_set(i, b.unsafe_get((k + i) * n + k))
      }
      for j = k; j < n; j = j + 1 {
        let rj = j * m + k
        let mut dot = 0.0
        for i = 0; i < u_len; i = i + 1 {
          dot += ut.unsafe_get(rj + i) * uk.unsafe_get(i)
        }
        let f = dot * inv_h
        if f != 0.0 {
          for i = 0; i < u_len; i = i + 1 {
            ut.unsafe_set(rj + i, ut.unsafe_get(rj + i) - f * uk.unsafe_get(i))
          }
        }
      }
    }
  }
  // Step 4: Golub-Kahan Implicit-Shift QR on upper bidiagonal (d, e)
  let mut anorm = 0.0
  for i = 0; i < n; i = i + 1 {
    let s = d.unsafe_get(i).abs() +
      (if i > 0 { e.unsafe_get(i - 1).abs() } else { 0.0 })
    if s > anorm {
      anorm = s
    }
  }
  let eps = @numeric.EPSILON
  let tol = @cmp.maximum(eps * anorm, 1.0e-300)
  for k = n - 1; k >= 0; k = k - 1 {
    let mut iter = 0
    while true {
      let mut split_l = 0
      let mut zero_diag_idx = -1
      for l = k; l >= 0; l = l - 1 {
        if l == 0 {
          split_l = 0
          break
        }
        let el1 = e.unsafe_get(l - 1).abs()
        let scale_e = d.unsafe_get(l - 1).abs() + d.unsafe_get(l).abs()
        if el1 <= eps * scale_e || el1 <= tol {
          e.unsafe_set(l - 1, 0.0)
          split_l = l
          break
        }
        if d.unsafe_get(l - 1).abs() <= tol {
          zero_diag_idx = l - 1
          split_l = l
          break
        }
      }
      if zero_diag_idx >= 0 {
        let mut f = e.unsafe_get(zero_diag_idx)
        e.unsafe_set(zero_diag_idx, 0.0)
        for i = zero_diag_idx + 1; i <= k; i = i + 1 {
          let di = d.unsafe_get(i)
          let (c, s, r) = svd_givens(di, f)
          d.unsafe_set(i, r)
          apply_givens_rows(ut, i, zero_diag_idx, m, c, s)
          if i < k {
            let ei = e.unsafe_get(i)
            f = -s * ei
            e.unsafe_set(i, c * ei)
          }
        }
        continue
      }
      if split_l == k {
        if d.unsafe_get(k) < 0.0 {
          d.unsafe_set(k, -d.unsafe_get(k))
          let rk = k * n
          for j = 0; j < n; j = j + 1 {
            vt.unsafe_set(rk + j, -vt.unsafe_get(rk + j))
          }
        }
        break
      }
      iter += 1
      if iter > max_iter_per_sv {
        raise @numeric.NonConvergence("svd: Golub-Kahan QR did not converge")
      }
      let dk = d.unsafe_get(k)
      let dk1 = d.unsafe_get(k - 1)
      let ek1 = e.unsafe_get(k - 1)
      let ek2 = if k - 1 > split_l { e.unsafe_get(k - 2) } else { 0.0 }
      let t11 = dk1 * dk1 + ek2 * ek2
      let t22 = dk * dk + ek1 * ek1
      let t12 = dk1 * ek1
      let delta = 0.5 * (t11 - t22)
      let mu = if t12 == 0.0 {
        t22
      } else {
        let sgn_d = if delta >= 0.0 { 1.0 } else { -1.0 }
        t22 - t12 * t12 / (delta + sgn_d * @math.hypot(delta, t12))
      }
      let dl = d.unsafe_get(split_l)
      let el = e.unsafe_get(split_l)
      let mut f = dl * dl - mu
      let mut g = dl * el
      for i = split_l; i < k; i = i + 1 {
        let (cv, sv, rv) = svd_givens(f, g)
        if i > split_l {
          e.unsafe_set(i - 1, rv)
        }
        let di = d.unsafe_get(i)
        let ei = e.unsafe_get(i)
        let di1 = d.unsafe_get(i + 1)
        f = cv * di + sv * ei
        let new_ei = -sv * di + cv * ei
        g = sv * di1
        let new_di1 = cv * di1
        apply_givens_rows(vt, i, i + 1, n, cv, sv)
        let (cu, su, ru) = svd_givens(f, g)
        d.unsafe_set(i, ru)
        f = cu * new_ei + su * new_di1
        d.unsafe_set(i + 1, -su * new_ei + cu * new_di1)
        if i < k - 1 {
          let ei1 = e.unsafe_get(i + 1)
          g = su * ei1
          e.unsafe_set(i + 1, cu * ei1)
        }
        apply_givens_rows(ut, i, i + 1, m, cu, su)
      }
      e.unsafe_set(k - 1, f)
    }
  }
  // Step 5: Sort singular values descending and pack U (m x n) and Vt (n x n)
  let order = Array::makei(n, fn(i) { i })
  for i = 1; i < n; i = i + 1 {
    let key = order[i]
    let kv = d.unsafe_get(key)
    let mut j = i - 1
    while j >= 0 && d.unsafe_get(order[j]) < kv {
      order[j + 1] = order[j]
      j -= 1
    }
    order[j + 1] = key
  }
  let s_out = Array::makei(n, fn(i) { d.unsafe_get(order[i]) })
  let u_out = @matrix.Matrix::zeros(m, n)
  let vt_out = @matrix.Matrix::zeros(n, n)
  let u_raw = u_out.raw_data()
  let vt_raw = vt_out.raw_data()
  for col = 0; col < n; col = col + 1 {
    let src = order[col]
    let src_v = src * n
    let dst_v = col * n
    for j = 0; j < n; j = j + 1 {
      vt_raw.unsafe_set(dst_v + j, vt.unsafe_get(src_v + j))
    }
  }
  // Tiled transpose of sorted ut rows into U columns
  let tile = 32
  let mut c0 = 0
  while c0 < n {
    let c_end = if c0 + tile < n { c0 + tile } else { n }
    let mut r0 = 0
    while r0 < m {
      let r_end = if r0 + tile < m { r0 + tile } else { m }
      for col = c0; col < c_end; col = col + 1 {
        let src_u = order[col] * m
        for i = r0; i < r_end; i = i + 1 {
          u_raw.unsafe_set(i * n + col, ut.unsafe_get(src_u + i))
        }
      }
      r0 += tile
    }
    c0 += tile
  }
  { u: u_out, s: s_out, vt: vt_out, }
}

///|
/// Fast singular-values-only computation (descending) without accumulating U or Vt.
/// Used by `rank` and `cond` for 3x–5x speedup and lower memory usage.
fn svd_values_only(
  a : @matrix.Matrix,
  max_iter_per_sv~ : Int32 = 100,
) -> Array[Double] raise @numeric.NumericError {
  let work = if a.rows() >= a.cols() { a } else { a.transpose() }
  let m0 = work.rows()
  let n = work.cols()
  if n == 0 || m0 == 0 {
    return []
  }
  // If m0 >= 2 * n and n >= 2, compress to n x n upper triangular R via Householder QR (no Q!)
  let (b, m) = if m0 >= 2 * n && n >= 2 {
    let r_buf = work.raw_data().copy()
    let w_qr = FixedArray::make(n, 0.0)
    for k = 0; k < n; k = k + 1 {
      let mut norm_sq = 0.0
      for i = k; i < m0; i = i + 1 {
        let v = r_buf.unsafe_get(i * n + k)
        norm_sq += v * v
      }
      let norm = norm_sq.sqrt()
      if norm > 0.0 {
        let akk = r_buf.unsafe_get(k * n + k)
        let sgn = if akk >= 0.0 { norm } else { -norm }
        let v0 = akk + sgn
        r_buf.unsafe_set(k * n + k, v0)
        let inv_h = 1.0 / (sgn * v0)
        for j = k + 1; j < n; j = j + 1 {
          w_qr.unsafe_set(j, 0.0)
        }
        for i = k; i < m0; i = i + 1 {
          let ri = i * n
          let bik = r_buf.unsafe_get(ri + k)
          if bik != 0.0 {
            for j = k + 1; j < n; j = j + 1 {
              w_qr.unsafe_set(
                j,
                w_qr.unsafe_get(j) + bik * r_buf.unsafe_get(ri + j),
              )
            }
          }
        }
        for j = k + 1; j < n; j = j + 1 {
          w_qr.unsafe_set(j, w_qr.unsafe_get(j) * inv_h)
        }
        for i = k; i < m0; i = i + 1 {
          let ri = i * n
          let bik = r_buf.unsafe_get(ri + k)
          if bik != 0.0 {
            for j = k + 1; j < n; j = j + 1 {
              r_buf.unsafe_set(
                ri + j,
                r_buf.unsafe_get(ri + j) - bik * w_qr.unsafe_get(j),
              )
            }
          }
        }
        r_buf.unsafe_set(k * n + k, -sgn)
      }
    }
    let r_sq = FixedArray::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      for j = i; j < n; j = j + 1 {
        r_sq.unsafe_set(ri + j, r_buf.unsafe_get(ri + j))
      }
    }
    (r_sq, n)
  } else {
    (work.raw_data().copy(), m0)
  }
  let d = FixedArray::make(n, 0.0)
  let e = FixedArray::make(n, 0.0)
  let w = FixedArray::make(n, 0.0)
  // Step 1: Householder bidiagonalization (values only)
  for k = 0; k < n; k = k + 1 {
    let mut norm_sq = 0.0
    for i = k; i < m; i = i + 1 {
      let val = b.unsafe_get(i * n + k)
      norm_sq += val * val
    }
    let norm = norm_sq.sqrt()
    if norm > 0.0 {
      let akk = b.unsafe_get(k * n + k)
      let sgn = if akk >= 0.0 { norm } else { -norm }
      let v0 = akk + sgn
      b.unsafe_set(k * n + k, v0)
      let inv_h = 1.0 / (sgn * v0)
      d.unsafe_set(k, -sgn)
      if k + 1 < n {
        for j = k + 1; j < n; j = j + 1 {
          w.unsafe_set(j, 0.0)
        }
        for i = k; i < m; i = i + 1 {
          let ri = i * n
          let bik = b.unsafe_get(ri + k)
          if bik != 0.0 {
            for j = k + 1; j < n; j = j + 1 {
              w.unsafe_set(j, w.unsafe_get(j) + bik * b.unsafe_get(ri + j))
            }
          }
        }
        for j = k + 1; j < n; j = j + 1 {
          w.unsafe_set(j, w.unsafe_get(j) * inv_h)
        }
        for i = k; i < m; i = i + 1 {
          let ri = i * n
          let bik = b.unsafe_get(ri + k)
          if bik != 0.0 {
            for j = k + 1; j < n; j = j + 1 {
              b.unsafe_set(ri + j, b.unsafe_get(ri + j) - bik * w.unsafe_get(j))
            }
          }
        }
      }
    } else {
      d.unsafe_set(k, 0.0)
    }
    if k + 1 < n {
      let l = k + 1
      if k + 2 < n {
        let rk = k * n
        let mut rnorm_sq = 0.0
        for j = l; j < n; j = j + 1 {
          let val = b.unsafe_get(rk + j)
          rnorm_sq += val * val
        }
        let rnorm = rnorm_sq.sqrt()
        if rnorm > 0.0 {
          let akl = b.unsafe_get(rk + l)
          let sgn = if akl >= 0.0 { rnorm } else { -rnorm }
          let v0 = akl + sgn
          b.unsafe_set(rk + l, v0)
          let inv_h = 1.0 / (sgn * v0)
          e.unsafe_set(k, -sgn)
          for i = k + 1; i < m; i = i + 1 {
            let ri = i * n
            let mut dot = 0.0
            for j = l; j < n; j = j + 1 {
              dot += b.unsafe_get(ri + j) * b.unsafe_get(rk + j)
            }
            let f = dot * inv_h
            if f != 0.0 {
              for j = l; j < n; j = j + 1 {
                b.unsafe_set(
                  ri + j,
                  b.unsafe_get(ri + j) - f * b.unsafe_get(rk + j),
                )
              }
            }
          }
        } else {
          e.unsafe_set(k, 0.0)
        }
      } else {
        e.unsafe_set(k, b.unsafe_get(k * n + l))
      }
    }
  }
  // Step 2: Golub-Kahan Implicit-Shift QR on (d, e) without U/Vt updates
  let mut anorm = 0.0
  for i = 0; i < n; i = i + 1 {
    let s = d.unsafe_get(i).abs() +
      (if i > 0 { e.unsafe_get(i - 1).abs() } else { 0.0 })
    if s > anorm {
      anorm = s
    }
  }
  let eps = @numeric.EPSILON
  let tol = @cmp.maximum(eps * anorm, 1.0e-300)
  for k = n - 1; k >= 0; k = k - 1 {
    let mut iter = 0
    while true {
      let mut split_l = 0
      let mut zero_diag_idx = -1
      for l = k; l >= 0; l = l - 1 {
        if l == 0 {
          split_l = 0
          break
        }
        let el1 = e.unsafe_get(l - 1).abs()
        let scale_e = d.unsafe_get(l - 1).abs() + d.unsafe_get(l).abs()
        if el1 <= eps * scale_e || el1 <= tol {
          e.unsafe_set(l - 1, 0.0)
          split_l = l
          break
        }
        if d.unsafe_get(l - 1).abs() <= tol {
          zero_diag_idx = l - 1
          split_l = l
          break
        }
      }
      if zero_diag_idx >= 0 {
        let mut f = e.unsafe_get(zero_diag_idx)
        e.unsafe_set(zero_diag_idx, 0.0)
        for i = zero_diag_idx + 1; i <= k; i = i + 1 {
          let di = d.unsafe_get(i)
          let (c, s, r) = svd_givens(di, f)
          d.unsafe_set(i, r)
          if i < k {
            let ei = e.unsafe_get(i)
            f = -s * ei
            e.unsafe_set(i, c * ei)
          }
        }
        continue
      }
      if split_l == k {
        if d.unsafe_get(k) < 0.0 {
          d.unsafe_set(k, -d.unsafe_get(k))
        }
        break
      }
      iter += 1
      if iter > max_iter_per_sv {
        raise @numeric.NonConvergence(
          "svd_values_only: Golub-Kahan QR did not converge",
        )
      }
      let dk = d.unsafe_get(k)
      let dk1 = d.unsafe_get(k - 1)
      let ek1 = e.unsafe_get(k - 1)
      let ek2 = if k - 1 > split_l { e.unsafe_get(k - 2) } else { 0.0 }
      let t11 = dk1 * dk1 + ek2 * ek2
      let t22 = dk * dk + ek1 * ek1
      let t12 = dk1 * ek1
      let delta = 0.5 * (t11 - t22)
      let mu = if t12 == 0.0 {
        t22
      } else {
        let sgn_d = if delta >= 0.0 { 1.0 } else { -1.0 }
        t22 - t12 * t12 / (delta + sgn_d * @math.hypot(delta, t12))
      }
      let dl = d.unsafe_get(split_l)
      let el = e.unsafe_get(split_l)
      let mut f = dl * dl - mu
      let mut g = dl * el
      for i = split_l; i < k; i = i + 1 {
        let (cv, sv, rv) = svd_givens(f, g)
        if i > split_l {
          e.unsafe_set(i - 1, rv)
        }
        let di = d.unsafe_get(i)
        let ei = e.unsafe_get(i)
        let di1 = d.unsafe_get(i + 1)
        f = cv * di + sv * ei
        let new_ei = -sv * di + cv * ei
        g = sv * di1
        let new_di1 = cv * di1
        let (cu, su, ru) = svd_givens(f, g)
        d.unsafe_set(i, ru)
        f = cu * new_ei + su * new_di1
        d.unsafe_set(i + 1, -su * new_ei + cu * new_di1)
        if i < k - 1 {
          let ei1 = e.unsafe_get(i + 1)
          g = su * ei1
          e.unsafe_set(i + 1, cu * ei1)
        }
      }
      e.unsafe_set(k - 1, f)
    }
  }
  // Sort singular values descending
  let s_out = Array::makei(n, fn(i) { d.unsafe_get(i) })
  for i = 1; i < n; i = i + 1 {
    let kv = s_out[i]
    let mut j = i - 1
    while j >= 0 && s_out[j] < kv {
      s_out[j + 1] = s_out[j]
      j -= 1
    }
    s_out[j + 1] = kv
  }
  s_out
}
