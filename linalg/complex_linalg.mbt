///|
/// Complex linear algebra: LU solve/inverse/determinant, thin complex Householder QR,
/// Hermitian eigendecomposition (`eigh_complex`), and thin complex SVD (`svd_complex`).
/// Uses row-major loop inversion, backward unitary accumulation, and direct real
/// tridiagonal QL / Golub-Kahan bidiagonal QR on contiguous complex rows.

///|
/// Result of thin complex QR factorization `A = Q * R` (`Q^H Q = I`, `R` upper triangular).
#derive(Debug)
pub struct ComplexQrResult {
  q : @matrix.ComplexMatrix
  r : @matrix.ComplexMatrix
}

///|
/// Result of Hermitian eigendecomposition `A * V = V * diag(values)` (`values` real, sorted ascending).
#derive(Debug)
pub struct ComplexEighResult {
  values : Array[Double]
  vectors : @matrix.ComplexMatrix
}

///|
/// Result of thin complex SVD `A = U * diag(s) * V^H` (`s` real non-negative, sorted descending).
#derive(Debug)
pub struct ComplexSvdResult {
  u : @matrix.ComplexMatrix
  s : Array[Double]
  vh : @matrix.ComplexMatrix
}

///|
fn c_abs(re : Double, im : Double) -> Double {
  let ar = re.abs()
  let ai = im.abs()
  if ar == 0.0 {
    ai
  } else if ai == 0.0 {
    ar
  } else if ar >= ai {
    let t = ai / ar
    ar * (1.0 + t * t).sqrt()
  } else {
    let t = ar / ai
    ai * (1.0 + t * t).sqrt()
  }
}

///|
fn c_div(
  ar : Double,
  ai : Double,
  br : Double,
  bi : Double,
) -> (Double, Double) {
  if br.abs() >= bi.abs() {
    let t = bi / br
    let denom = br + bi * t
    ((ar + ai * t) / denom, (ai - ar * t) / denom)
  } else {
    let t = br / bi
    let denom = bi + br * t
    ((ar * t + ai) / denom, (ai * t - ar) / denom)
  }
}

///|
/// Apply real Givens rotation `[c, s; -s, c]` to contiguous rows `r1` and `r2` (length `len`)
/// of a SoA complex matrix `(re, im)`:
/// `row[r1]' =  c * row[r1] + s * row[r2]`
/// `row[r2]' = -s * row[r1] + c * row[r2]`
fn apply_givens_rows_complex(
  re : FixedArray[Double],
  im : FixedArray[Double],
  r1 : Int32,
  r2 : Int32,
  len : Int32,
  c : Double,
  s : Double,
) -> Unit {
  apply_givens_rows(re, r1, r2, len, c, s)
  apply_givens_rows(im, r1, r2, len, c, s)
}

///|
/// Implicit-shift symmetric QL (`tql2`) directly on real tridiagonal `(d, e)` (`e[0..n-2]`),
/// applying real Givens rotations directly to contiguous rows of `Q^T` (`qt_re, qt_im`).
fn tridiag_ql_complex(
  d : FixedArray[Double],
  e : FixedArray[Double],
  qt_re : FixedArray[Double],
  qt_im : FixedArray[Double],
  n : Int32,
  max_iter_per_ev : Int32,
) -> Unit raise @numeric.NumericError {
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
        raise @numeric.NonConvergence(
          "eigh_complex: symmetric QL did not converge",
        )
      }
      let dl = d.unsafe_get(l)
      let el = e.unsafe_get(l)
      let mut g = (d.unsafe_get(l + 1) - dl) / (2.0 * el)
      let r = @math.hypot(g, 1.0)
      let sgn_g = if g >= 0.0 { r } else { -r }
      g = d.unsafe_get(m) - dl + el / (g + sgn_g)
      let mut s = 1.0
      let mut c = 1.0
      let mut p = 0.0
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
        apply_givens_rows_complex(qt_re, qt_im, i, i + 1, n, c, -s)
      }
      d.unsafe_set(l, d.unsafe_get(l) - p)
      e.unsafe_set(l, g)
      e.unsafe_set(m, 0.0)
    }
  }
}

///|
/// Golub-Kahan implicit-shift QR directly on real upper bidiagonal `(d, e)` (`e[0..n-2]`),
/// applying real Givens rotations directly to contiguous rows of `U1^T` (`n x m`) and `VH1` (`n x n`).
fn bidiag_qr_complex(
  d : FixedArray[Double],
  e : FixedArray[Double],
  ut_re : FixedArray[Double],
  ut_im : FixedArray[Double],
  vh_re : FixedArray[Double],
  vh_im : FixedArray[Double],
  m : Int32,
  n : Int32,
  max_iter_per_sv : Int32,
) -> Unit raise @numeric.NumericError {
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
          apply_givens_rows_complex(ut_re, ut_im, i, zero_diag_idx, m, c, s)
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
            vh_re.unsafe_set(rk + j, -vh_re.unsafe_get(rk + j))
            vh_im.unsafe_set(rk + j, -vh_im.unsafe_get(rk + j))
          }
        }
        break
      }
      iter += 1
      if iter > max_iter_per_sv {
        raise @numeric.NonConvergence(
          "svd_complex: Golub-Kahan QR did not converge",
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
        apply_givens_rows_complex(vh_re, vh_im, i, i + 1, n, cv, sv)
        let (cu, su, ru) = svd_givens(f, g)
        d.unsafe_set(i, ru)
        f = cu * new_ei + su * new_di1
        d.unsafe_set(i + 1, -su * new_ei + cu * new_di1)
        if i < k - 1 {
          let ei1 = e.unsafe_get(i + 1)
          g = su * ei1
          e.unsafe_set(i + 1, cu * ei1)
        }
        apply_givens_rows_complex(ut_re, ut_im, i, i + 1, m, cu, su)
      }
      e.unsafe_set(k - 1, f)
    }
  }
}

///|
fn zgemm_raw(
  m : Int32,
  n : Int32,
  k : Int32,
  a_re : FixedArray[Double],
  a_im : FixedArray[Double],
  b_re : FixedArray[Double],
  b_im : FixedArray[Double],
  c_re : FixedArray[Double],
  c_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  @matrix.dgemm_raw(m, n, k, 1.0, a_re, b_re, 0.0, c_re)
  @matrix.dgemm_raw(m, n, k, -1.0, a_im, b_im, 1.0, c_re)
  @matrix.dgemm_raw(m, n, k, 1.0, a_re, b_im, 0.0, c_im)
  @matrix.dgemm_raw(m, n, k, 1.0, a_im, b_re, 1.0, c_im)
}

///|
/// Internal complex LU factorization with partial pivoting.
/// Uses Level-3 right-looking blocked LU (`nb = 32`) via `zgemm_raw` when `n >= 64`.
/// Returns `(lu_re, lu_im, piv, sign_parity)`.
fn lu_complex_raw(
  a : @matrix.ComplexMatrix,
) -> (FixedArray[Double], FixedArray[Double], Array[Int32], Int32) raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("lu_complex: matrix must be square")
  }
  let re = a.raw_re().copy()
  let im = a.raw_im().copy()
  let piv = Array::makei(n, fn(i) { i })
  let mut swaps = 0
  // Row-major column scale scan
  let col_scale = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < n; j = j + 1 {
      let m = c_abs(re.unsafe_get(ri + j), im.unsafe_get(ri + j))
      if m > col_scale.unsafe_get(j) {
        col_scale.unsafe_set(j, m)
      }
    }
  }
  if n >= 64 {
    let nb = 32
    let l21_re = FixedArray::make(n * nb, 0.0)
    let l21_im = FixedArray::make(n * nb, 0.0)
    let u12_re = FixedArray::make(nb * n, 0.0)
    let u12_im = FixedArray::make(nb * n, 0.0)
    let upd_re = FixedArray::make(n * n, 0.0)
    let upd_im = FixedArray::make(n * n, 0.0)
    let mut k0 = 0
    while k0 < n {
      let k_end = if k0 + nb < n { k0 + nb } else { n }
      let kb = k_end - k0
      // 1. Panel factorization of columns [k0..k_end)
      for k = k0; k < k_end; k = k + 1 {
        let mut best_row = k
        let mut best_mag = c_abs(
          re.unsafe_get(k * n + k),
          im.unsafe_get(k * n + k),
        )
        for i = k + 1; i < n; i = i + 1 {
          let mag = c_abs(re.unsafe_get(i * n + k), im.unsafe_get(i * n + k))
          if mag > best_mag {
            best_mag = mag
            best_row = i
          }
        }
        let col_tol = 1.0e-15 * col_scale.unsafe_get(k)
        if best_mag <= col_tol || col_scale.unsafe_get(k) == 0.0 {
          raise @numeric.SingularMatrix(
            "lu_complex: matrix is singular or nearly singular",
          )
        }
        let rk = k * n
        if best_row != k {
          swaps += 1
          let tmp_p = piv[k]
          piv[k] = piv[best_row]
          piv[best_row] = tmp_p
          let rb = best_row * n
          for j = 0; j < n; j = j + 1 {
            let tr = re.unsafe_get(rk + j)
            let ti = im.unsafe_get(rk + j)
            re.unsafe_set(rk + j, re.unsafe_get(rb + j))
            im.unsafe_set(rk + j, im.unsafe_get(rb + j))
            re.unsafe_set(rb + j, tr)
            im.unsafe_set(rb + j, ti)
          }
        }
        let p_re = re.unsafe_get(rk + k)
        let p_im = im.unsafe_get(rk + k)
        for i = k + 1; i < n; i = i + 1 {
          let ri = i * n
          let (lr, li) = c_div(
            re.unsafe_get(ri + k),
            im.unsafe_get(ri + k),
            p_re,
            p_im,
          )
          re.unsafe_set(ri + k, lr)
          im.unsafe_set(ri + k, li)
          if lr != 0.0 || li != 0.0 {
            for j = k + 1; j < k_end; j = j + 1 {
              let ur = re.unsafe_get(rk + j)
              let ui = im.unsafe_get(rk + j)
              re.unsafe_set(ri + j, re.unsafe_get(ri + j) - (lr * ur - li * ui))
              im.unsafe_set(ri + j, im.unsafe_get(ri + j) - (lr * ui + li * ur))
            }
          }
        }
      }
      if k_end < n {
        let rem = n - k_end
        // 2. Solve L11 * U12 = A12 in-place
        for i = 1; i < kb; i = i + 1 {
          let ri = (k0 + i) * n
          for p = 0; p < i; p = p + 1 {
            let lr = re.unsafe_get(ri + k0 + p)
            let li = im.unsafe_get(ri + k0 + p)
            if lr != 0.0 || li != 0.0 {
              let rp = (k0 + p) * n
              for j = k_end; j < n; j = j + 1 {
                let ur = re.unsafe_get(rp + j)
                let ui = im.unsafe_get(rp + j)
                re.unsafe_set(
                  ri + j,
                  re.unsafe_get(ri + j) - (lr * ur - li * ui),
                )
                im.unsafe_set(
                  ri + j,
                  im.unsafe_get(ri + j) - (lr * ui + li * ur),
                )
              }
            }
          }
        }
        // 3. Trailing update A22 -= L21 * U12 via 4 real GEMMs
        for i = 0; i < rem; i = i + 1 {
          let src = (k_end + i) * n + k0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            l21_re.unsafe_set(dst + p, re.unsafe_get(src + p))
            l21_im.unsafe_set(dst + p, im.unsafe_get(src + p))
          }
        }
        for p = 0; p < kb; p = p + 1 {
          let src = (k0 + p) * n + k_end
          let dst = p * rem
          for j = 0; j < rem; j = j + 1 {
            u12_re.unsafe_set(dst + j, re.unsafe_get(src + j))
            u12_im.unsafe_set(dst + j, im.unsafe_get(src + j))
          }
        }
        zgemm_raw(rem, rem, kb, l21_re, l21_im, u12_re, u12_im, upd_re, upd_im)
        for i = 0; i < rem; i = i + 1 {
          let dst = (k_end + i) * n + k_end
          let src = i * rem
          for j = 0; j < rem; j = j + 1 {
            re.unsafe_set(
              dst + j,
              re.unsafe_get(dst + j) - upd_re.unsafe_get(src + j),
            )
            im.unsafe_set(
              dst + j,
              im.unsafe_get(dst + j) - upd_im.unsafe_get(src + j),
            )
          }
        }
      }
      k0 += nb
    }
    return (re, im, piv, swaps)
  }
  for k = 0; k < n; k = k + 1 {
    let mut best_row = k
    let mut best_mag = c_abs(re.unsafe_get(k * n + k), im.unsafe_get(k * n + k))
    for i = k + 1; i < n; i = i + 1 {
      let mag = c_abs(re.unsafe_get(i * n + k), im.unsafe_get(i * n + k))
      if mag > best_mag {
        best_mag = mag
        best_row = i
      }
    }
    let col_tol = 1.0e-15 * col_scale.unsafe_get(k)
    if best_mag <= col_tol || col_scale.unsafe_get(k) == 0.0 {
      raise @numeric.SingularMatrix(
        "lu_complex: matrix is singular or nearly singular",
      )
    }
    let rk = k * n
    if best_row != k {
      swaps += 1
      let tmp_p = piv[k]
      piv[k] = piv[best_row]
      piv[best_row] = tmp_p
      let rb = best_row * n
      for j = 0; j < n; j = j + 1 {
        let tr = re.unsafe_get(rk + j)
        let ti = im.unsafe_get(rk + j)
        re.unsafe_set(rk + j, re.unsafe_get(rb + j))
        im.unsafe_set(rk + j, im.unsafe_get(rb + j))
        re.unsafe_set(rb + j, tr)
        im.unsafe_set(rb + j, ti)
      }
    }
    let p_re = re.unsafe_get(rk + k)
    let p_im = im.unsafe_get(rk + k)
    for i = k + 1; i < n; i = i + 1 {
      let ri = i * n
      let (lr, li) = c_div(
        re.unsafe_get(ri + k),
        im.unsafe_get(ri + k),
        p_re,
        p_im,
      )
      re.unsafe_set(ri + k, lr)
      im.unsafe_set(ri + k, li)
      if lr != 0.0 || li != 0.0 {
        for j = k + 1; j < n; j = j + 1 {
          let ur = re.unsafe_get(rk + j)
          let ui = im.unsafe_get(rk + j)
          re.unsafe_set(ri + j, re.unsafe_get(ri + j) - (lr * ur - li * ui))
          im.unsafe_set(ri + j, im.unsafe_get(ri + j) - (lr * ui + li * ur))
        }
      }
    }
  }
  (re, im, piv, swaps)
}

///|
fn lu_complex_apply(
  re : FixedArray[Double],
  im : FixedArray[Double],
  piv : Array[Int32],
  n : Int32,
  b_re : FixedArray[Double],
  b_im : FixedArray[Double],
) -> (FixedArray[Double], FixedArray[Double]) {
  let x_re = FixedArray::make(n, 0.0)
  let x_im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let pi = piv[i]
    x_re.unsafe_set(i, b_re.unsafe_get(pi))
    x_im.unsafe_set(i, b_im.unsafe_get(pi))
  }
  for i = 1; i < n; i = i + 1 {
    let ri = i * n
    let mut sr = x_re.unsafe_get(i)
    let mut si = x_im.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      let lr = re.unsafe_get(ri + j)
      let li = im.unsafe_get(ri + j)
      let xr = x_re.unsafe_get(j)
      let xi = x_im.unsafe_get(j)
      sr -= lr * xr - li * xi
      si -= lr * xi + li * xr
    }
    x_re.unsafe_set(i, sr)
    x_im.unsafe_set(i, si)
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let mut sr = x_re.unsafe_get(i)
    let mut si = x_im.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      let ur = re.unsafe_get(ri + j)
      let ui = im.unsafe_get(ri + j)
      let xr = x_re.unsafe_get(j)
      let xi = x_im.unsafe_get(j)
      sr -= ur * xr - ui * xi
      si -= ur * xi + ui * xr
    }
    let (qr, qi) = c_div(sr, si, re.unsafe_get(ri + i), im.unsafe_get(ri + i))
    x_re.unsafe_set(i, qr)
    x_im.unsafe_set(i, qi)
  }
  (x_re, x_im)
}

///|
/// Row-major multi-RHS complex triangular solve `L * U * X = X_permuted` in-place.
/// Uses Level-3 blocked TRSM (`nb = 32`) via `zgemm_raw` when `n >= 64 && nrhs >= 16`.
fn lu_complex_solve_multi_raw(
  lu_re : FixedArray[Double],
  lu_im : FixedArray[Double],
  n : Int32,
  x_re : FixedArray[Double],
  x_im : FixedArray[Double],
  nrhs : Int32,
) -> Unit raise @numeric.NumericError {
  if n >= 64 && nrhs >= 16 {
    let nb = 32
    let blk_a_re = FixedArray::make(n * nb, 0.0)
    let blk_a_im = FixedArray::make(n * nb, 0.0)
    let blk_x_re = FixedArray::make(nb * nrhs, 0.0)
    let blk_x_im = FixedArray::make(nb * nrhs, 0.0)
    let upd_re = FixedArray::make(n * nrhs, 0.0)
    let upd_im = FixedArray::make(n * nrhs, 0.0)
    // Blocked forward substitution L * Y = X_permuted
    let mut k0 = 0
    while k0 < n {
      let k_end = if k0 + nb < n { k0 + nb } else { n }
      let kb = k_end - k0
      for i = k0 + 1; i < k_end; i = i + 1 {
        let ri_lu = i * n
        let ri_x = i * nrhs
        for p = k0; p < i; p = p + 1 {
          let lr = lu_re.unsafe_get(ri_lu + p)
          let li = lu_im.unsafe_get(ri_lu + p)
          if lr != 0.0 || li != 0.0 {
            let rp_x = p * nrhs
            for j = 0; j < nrhs; j = j + 1 {
              let xr = x_re.unsafe_get(rp_x + j)
              let xi = x_im.unsafe_get(rp_x + j)
              x_re.unsafe_set(
                ri_x + j,
                x_re.unsafe_get(ri_x + j) - (lr * xr - li * xi),
              )
              x_im.unsafe_set(
                ri_x + j,
                x_im.unsafe_get(ri_x + j) - (lr * xi + li * xr),
              )
            }
          }
        }
      }
      if k_end < n {
        let rem = n - k_end
        for i = 0; i < rem; i = i + 1 {
          let src = (k_end + i) * n + k0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            blk_a_re.unsafe_set(dst + p, lu_re.unsafe_get(src + p))
            blk_a_im.unsafe_set(dst + p, lu_im.unsafe_get(src + p))
          }
        }
        let x_src_base = k0 * nrhs
        let x_cnt = kb * nrhs
        for idx = 0; idx < x_cnt; idx = idx + 1 {
          blk_x_re.unsafe_set(idx, x_re.unsafe_get(x_src_base + idx))
          blk_x_im.unsafe_set(idx, x_im.unsafe_get(x_src_base + idx))
        }
        zgemm_raw(
          rem, nrhs, kb, blk_a_re, blk_a_im, blk_x_re, blk_x_im, upd_re, upd_im,
        )
        let x_dst_base = k_end * nrhs
        let u_cnt = rem * nrhs
        for idx = 0; idx < u_cnt; idx = idx + 1 {
          x_re.unsafe_set(
            x_dst_base + idx,
            x_re.unsafe_get(x_dst_base + idx) - upd_re.unsafe_get(idx),
          )
          x_im.unsafe_set(
            x_dst_base + idx,
            x_im.unsafe_get(x_dst_base + idx) - upd_im.unsafe_get(idx),
          )
        }
      }
      k0 += nb
    }
    // Blocked backward substitution U * X = Y
    let mut b_end = n
    while b_end > 0 {
      let b0 = if b_end - nb > 0 { b_end - nb } else { 0 }
      let kb = b_end - b0
      for i = b_end - 1; i >= b0; i = i - 1 {
        let ri_lu = i * n
        let ri_x = i * nrhs
        for p = i + 1; p < b_end; p = p + 1 {
          let ur = lu_re.unsafe_get(ri_lu + p)
          let ui = lu_im.unsafe_get(ri_lu + p)
          if ur != 0.0 || ui != 0.0 {
            let rp_x = p * nrhs
            for j = 0; j < nrhs; j = j + 1 {
              let xr = x_re.unsafe_get(rp_x + j)
              let xi = x_im.unsafe_get(rp_x + j)
              x_re.unsafe_set(
                ri_x + j,
                x_re.unsafe_get(ri_x + j) - (ur * xr - ui * xi),
              )
              x_im.unsafe_set(
                ri_x + j,
                x_im.unsafe_get(ri_x + j) - (ur * xi + ui * xr),
              )
            }
          }
        }
        let dr = lu_re.unsafe_get(ri_lu + i)
        let di = lu_im.unsafe_get(ri_lu + i)
        let (inv_r, inv_i) = c_div(1.0, 0.0, dr, di)
        for j = 0; j < nrhs; j = j + 1 {
          let xr = x_re.unsafe_get(ri_x + j)
          let xi = x_im.unsafe_get(ri_x + j)
          x_re.unsafe_set(ri_x + j, xr * inv_r - xi * inv_i)
          x_im.unsafe_set(ri_x + j, xr * inv_i + xi * inv_r)
        }
      }
      if b0 > 0 {
        for i = 0; i < b0; i = i + 1 {
          let src = i * n + b0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            blk_a_re.unsafe_set(dst + p, lu_re.unsafe_get(src + p))
            blk_a_im.unsafe_set(dst + p, lu_im.unsafe_get(src + p))
          }
        }
        let x_src_base = b0 * nrhs
        let x_cnt = kb * nrhs
        for idx = 0; idx < x_cnt; idx = idx + 1 {
          blk_x_re.unsafe_set(idx, x_re.unsafe_get(x_src_base + idx))
          blk_x_im.unsafe_set(idx, x_im.unsafe_get(x_src_base + idx))
        }
        zgemm_raw(
          b0, nrhs, kb, blk_a_re, blk_a_im, blk_x_re, blk_x_im, upd_re, upd_im,
        )
        let u_cnt = b0 * nrhs
        for idx = 0; idx < u_cnt; idx = idx + 1 {
          x_re.unsafe_set(idx, x_re.unsafe_get(idx) - upd_re.unsafe_get(idx))
          x_im.unsafe_set(idx, x_im.unsafe_get(idx) - upd_im.unsafe_get(idx))
        }
      }
      b_end = b0
    }
    return
  }
  // Forward substitution L * Y = X_permuted
  for i = 1; i < n; i = i + 1 {
    let ri_lu = i * n
    let ri_x = i * nrhs
    for p = 0; p < i; p = p + 1 {
      let lr = lu_re.unsafe_get(ri_lu + p)
      let li = lu_im.unsafe_get(ri_lu + p)
      if lr != 0.0 || li != 0.0 {
        let rp_x = p * nrhs
        for j = 0; j < nrhs; j = j + 1 {
          let xr = x_re.unsafe_get(rp_x + j)
          let xi = x_im.unsafe_get(rp_x + j)
          x_re.unsafe_set(
            ri_x + j,
            x_re.unsafe_get(ri_x + j) - (lr * xr - li * xi),
          )
          x_im.unsafe_set(
            ri_x + j,
            x_im.unsafe_get(ri_x + j) - (lr * xi + li * xr),
          )
        }
      }
    }
  }
  // Backward substitution U * X = Y
  for i = n - 1; i >= 0; i = i - 1 {
    let ri_lu = i * n
    let ri_x = i * nrhs
    for p = i + 1; p < n; p = p + 1 {
      let ur = lu_re.unsafe_get(ri_lu + p)
      let ui = lu_im.unsafe_get(ri_lu + p)
      if ur != 0.0 || ui != 0.0 {
        let rp_x = p * nrhs
        for j = 0; j < nrhs; j = j + 1 {
          let xr = x_re.unsafe_get(rp_x + j)
          let xi = x_im.unsafe_get(rp_x + j)
          x_re.unsafe_set(
            ri_x + j,
            x_re.unsafe_get(ri_x + j) - (ur * xr - ui * xi),
          )
          x_im.unsafe_set(
            ri_x + j,
            x_im.unsafe_get(ri_x + j) - (ur * xi + ui * xr),
          )
        }
      }
    }
    let dr = lu_re.unsafe_get(ri_lu + i)
    let di = lu_im.unsafe_get(ri_lu + i)
    let (inv_r, inv_i) = c_div(1.0, 0.0, dr, di)
    for j = 0; j < nrhs; j = j + 1 {
      let xr = x_re.unsafe_get(ri_x + j)
      let xi = x_im.unsafe_get(ri_x + j)
      x_re.unsafe_set(ri_x + j, xr * inv_r - xi * inv_i)
      x_im.unsafe_set(ri_x + j, xr * inv_i + xi * inv_r)
    }
  }
}

///|
/// Solves the complex linear system `A * x = b` via LU factorization with partial pivoting.
pub fn solve_complex(
  a : @matrix.ComplexMatrix,
  b : Array[@complex.Complex],
) -> Array[@complex.Complex] raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() || b.length() != n {
    raise @numeric.InvalidDimension("solve_complex: dimension mismatch")
  }
  let (lu_re, lu_im, piv, _) = lu_complex_raw(a)
  let b_re = FixedArray::make(n, 0.0)
  let b_im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    b_re.unsafe_set(i, b[i].re)
    b_im.unsafe_set(i, b[i].im)
  }
  let (x_re, x_im) = lu_complex_apply(lu_re, lu_im, piv, n, b_re, b_im)
  Array::makei(n, fn(i) {
    @complex.Complex::new(x_re.unsafe_get(i), x_im.unsafe_get(i))
  })
}

///|
/// Solves the complex matrix equation `A * X = B` for multiple right-hand sides (row-major multi-RHS).
pub fn solve_complex_matrix(
  a : @matrix.ComplexMatrix,
  b : @matrix.ComplexMatrix,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  let n = a.rows()
  let nrhs = b.cols()
  if n != a.cols() || b.rows() != n {
    raise @numeric.InvalidDimension("solve_complex_matrix: dimension mismatch")
  }
  let (lu_re, lu_im, piv, _) = lu_complex_raw(a)
  let out = @matrix.ComplexMatrix::zeros(n, nrhs)
  let x_re = out.raw_re()
  let x_im = out.raw_im()
  let b_re = b.raw_re()
  let b_im = b.raw_im()
  for i = 0; i < n; i = i + 1 {
    let src = piv[i] * nrhs
    let dst = i * nrhs
    for j = 0; j < nrhs; j = j + 1 {
      x_re.unsafe_set(dst + j, b_re.unsafe_get(src + j))
      x_im.unsafe_set(dst + j, b_im.unsafe_get(src + j))
    }
  }
  lu_complex_solve_multi_raw(lu_re, lu_im, n, x_re, x_im, nrhs)
  out
}

///|
/// Computes the inverse `A^{-1}` of a square nonsingular complex matrix.
pub fn inv_complex(
  a : @matrix.ComplexMatrix,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("inv_complex: matrix must be square")
  }
  let (lu_re, lu_im, piv, _) = lu_complex_raw(a)
  let out = @matrix.ComplexMatrix::zeros(n, n)
  let x_re = out.raw_re()
  let x_im = out.raw_im()
  for i = 0; i < n; i = i + 1 {
    x_re.unsafe_set(i * n + piv[i], 1.0)
  }
  lu_complex_solve_multi_raw(lu_re, lu_im, n, x_re, x_im, n)
  out
}

///|
/// Computes the complex determinant `det(A)` via LU factorization with partial pivoting.
pub fn det_complex(
  a : @matrix.ComplexMatrix,
) -> @complex.Complex raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("det_complex: matrix must be square")
  }
  try {
    let (lu_re, lu_im, _, swaps) = lu_complex_raw(a)
    let mut dr = if swaps % 2 == 0 { 1.0 } else { -1.0 }
    let mut di = 0.0
    for i = 0; i < n; i = i + 1 {
      let ur = lu_re.unsafe_get(i * n + i)
      let ui = lu_im.unsafe_get(i * n + i)
      let nr = dr * ur - di * ui
      di = dr * ui + di * ur
      dr = nr
    }
    @complex.Complex::new(dr, di)
  } catch {
    @numeric.SingularMatrix(_) => @complex.Complex::zero()
    err => raise err
  }
}

///|
/// Thin complex Householder QR decomposition `A = Q * R` (`Q: m x k`, `R: k x n`, `k = min(m, n)`),
/// with `Q^H Q = I_k` and real non-negative diagonal entries in `R`.
/// Uses Level-3 Compact-WY blocked Householder QR (`nb = 32`) via `zgemm_raw` when `m >= 64 && n >= 64`.
pub fn qr_complex(
  a : @matrix.ComplexMatrix,
) -> ComplexQrResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  let k_min = @cmp.minimum(m, n)
  let r_full = a.copy()
  let r_re = r_full.raw_re()
  let r_im = r_full.raw_im()
  let h_re : Array[FixedArray[Double]] = []
  let h_im : Array[FixedArray[Double]] = []
  let h_beta = FixedArray::make(k_min, 0.0)
  let w_len = if n > k_min { n } else { k_min }
  let w_re = FixedArray::make(w_len, 0.0)
  let w_im = FixedArray::make(w_len, 0.0)
  if m >= 64 && n >= 64 {
    let nb = 32
    let y_re = FixedArray::make(m * nb, 0.0)
    let y_im = FixedArray::make(m * nb, 0.0)
    let yh_re = FixedArray::make(nb * m, 0.0)
    let yh_im = FixedArray::make(nb * m, 0.0)
    let t_re = FixedArray::make(nb * nb, 0.0)
    let t_im = FixedArray::make(nb * nb, 0.0)
    let th_re = FixedArray::make(nb * nb, 0.0)
    let th_im = FixedArray::make(nb * nb, 0.0)
    let sub_re = FixedArray::make(m * w_len, 0.0)
    let sub_im = FixedArray::make(m * w_len, 0.0)
    let w1_re = FixedArray::make(nb * w_len, 0.0)
    let w1_im = FixedArray::make(nb * w_len, 0.0)
    let w2_re = FixedArray::make(nb * w_len, 0.0)
    let w2_im = FixedArray::make(nb * w_len, 0.0)
    let upd_re = FixedArray::make(m * w_len, 0.0)
    let upd_im = FixedArray::make(m * w_len, 0.0)
    let zr_tmp = FixedArray::make(nb, 0.0)
    let zi_tmp = FixedArray::make(nb, 0.0)
    // Forward Compact-WY blocked factorization
    let mut k0 = 0
    while k0 < k_min {
      let k_end = if k0 + nb < k_min { k0 + nb } else { k_min }
      let kb = k_end - k0
      let blk_len = m - k0
      for j = k0; j < k_end; j = j + 1 {
        let len = m - j
        let u_re = FixedArray::make(len, 0.0)
        let u_im = FixedArray::make(len, 0.0)
        let mut norm2 = 0.0
        for i = 0; i < len; i = i + 1 {
          let idx = (j + i) * n + j
          let xr = r_re.unsafe_get(idx)
          let xi = r_im.unsafe_get(idx)
          u_re.unsafe_set(i, xr)
          u_im.unsafe_set(i, xi)
          norm2 += xr * xr + xi * xi
        }
        let norm = norm2.sqrt()
        if norm > 0.0 {
          let x0r = u_re.unsafe_get(0)
          let x0i = u_im.unsafe_get(0)
          let x0_abs = c_abs(x0r, x0i)
          let (pr, pi) = if x0_abs > 0.0 {
            (x0r / x0_abs, x0i / x0_abs)
          } else {
            (1.0, 0.0)
          }
          u_re.unsafe_set(0, x0r + pr * norm)
          u_im.unsafe_set(0, x0i + pi * norm)
          let mut unorm2 = 0.0
          for i = 0; i < len; i = i + 1 {
            let ur = u_re.unsafe_get(i)
            let ui = u_im.unsafe_get(i)
            unorm2 += ur * ur + ui * ui
          }
          if unorm2 > 0.0 {
            let beta = 2.0 / unorm2
            h_beta.unsafe_set(j, beta)
            for col = j; col < k_end; col = col + 1 {
              w_re.unsafe_set(col, 0.0)
              w_im.unsafe_set(col, 0.0)
            }
            for i = 0; i < len; i = i + 1 {
              let ur = u_re.unsafe_get(i)
              let ui = u_im.unsafe_get(i)
              let ri = (j + i) * n
              for col = j; col < k_end; col = col + 1 {
                let rr = r_re.unsafe_get(ri + col)
                let ci = r_im.unsafe_get(ri + col)
                w_re.unsafe_set(col, w_re.unsafe_get(col) + (ur * rr + ui * ci))
                w_im.unsafe_set(col, w_im.unsafe_get(col) + (ur * ci - ui * rr))
              }
            }
            for col = j; col < k_end; col = col + 1 {
              w_re.unsafe_set(col, w_re.unsafe_get(col) * beta)
              w_im.unsafe_set(col, w_im.unsafe_get(col) * beta)
            }
            for i = 0; i < len; i = i + 1 {
              let ur = u_re.unsafe_get(i)
              let ui = u_im.unsafe_get(i)
              let ri = (j + i) * n
              for col = j; col < k_end; col = col + 1 {
                let dr = w_re.unsafe_get(col)
                let di = w_im.unsafe_get(col)
                r_re.unsafe_set(
                  ri + col,
                  r_re.unsafe_get(ri + col) - (ur * dr - ui * di),
                )
                r_im.unsafe_set(
                  ri + col,
                  r_im.unsafe_get(ri + col) - (ur * di + ui * dr),
                )
              }
            }
            for i = j + 1; i < m; i = i + 1 {
              let idx = i * n + j
              r_re.unsafe_set(idx, 0.0)
              r_im.unsafe_set(idx, 0.0)
            }
          }
        }
        h_re.push(u_re)
        h_im.push(u_im)
      }
      if k_end < n {
        let rem_n = n - k_end
        let y_cnt = blk_len * kb
        for idx = 0; idx < y_cnt; idx = idx + 1 {
          y_re.unsafe_set(idx, 0.0)
          y_im.unsafe_set(idx, 0.0)
          yh_re.unsafe_set(idx, 0.0)
          yh_im.unsafe_set(idx, 0.0)
        }
        let t_cnt = kb * kb
        for idx = 0; idx < t_cnt; idx = idx + 1 {
          t_re.unsafe_set(idx, 0.0)
          t_im.unsafe_set(idx, 0.0)
        }
        for j = 0; j < kb; j = j + 1 {
          let beta_j = h_beta.unsafe_get(k0 + j)
          if beta_j == 0.0 {
            continue
          }
          let ur_v = h_re[k0 + j]
          let ui_v = h_im[k0 + j]
          let v_len = m - (k0 + j)
          for i = 0; i < v_len; i = i + 1 {
            let vr = ur_v.unsafe_get(i)
            let vi = ui_v.unsafe_get(i)
            y_re.unsafe_set((j + i) * kb + j, vr)
            y_im.unsafe_set((j + i) * kb + j, vi)
            yh_re.unsafe_set(j * blk_len + (j + i), vr)
            yh_im.unsafe_set(j * blk_len + (j + i), -vi)
          }
          // z[0..j-1] = -beta_j * (Y^H * v_j)
          for r = 0; r < j; r = r + 1 {
            let mut dr = 0.0
            let mut di = 0.0
            let yr_off = r * blk_len + j
            for i = 0; i < v_len; i = i + 1 {
              let ar = yh_re.unsafe_get(yr_off + i)
              let ai = yh_im.unsafe_get(yr_off + i)
              let br = ur_v.unsafe_get(i)
              let bi = ui_v.unsafe_get(i)
              dr += ar * br - ai * bi
              di += ar * bi + ai * br
            }
            zr_tmp.unsafe_set(r, -beta_j * dr)
            zi_tmp.unsafe_set(r, -beta_j * di)
          }
          for r = 0; r < j; r = r + 1 {
            let mut sr = 0.0
            let mut si = 0.0
            let tr_off = r * kb
            for c = r; c < j; c = c + 1 {
              let ar = t_re.unsafe_get(tr_off + c)
              let ai = t_im.unsafe_get(tr_off + c)
              let br = zr_tmp.unsafe_get(c)
              let bi = zi_tmp.unsafe_get(c)
              sr += ar * br - ai * bi
              si += ar * bi + ai * br
            }
            t_re.unsafe_set(tr_off + j, sr)
            t_im.unsafe_set(tr_off + j, si)
          }
          t_re.unsafe_set(j * kb + j, beta_j)
        }
        // T^H
        for r = 0; r < kb; r = r + 1 {
          for c = 0; c < kb; c = c + 1 {
            th_re.unsafe_set(c * kb + r, t_re.unsafe_get(r * kb + c))
            th_im.unsafe_set(c * kb + r, -t_im.unsafe_get(r * kb + c))
          }
        }
        for i = 0; i < blk_len; i = i + 1 {
          let src = (k0 + i) * n + k_end
          let dst = i * rem_n
          for j = 0; j < rem_n; j = j + 1 {
            sub_re.unsafe_set(dst + j, r_re.unsafe_get(src + j))
            sub_im.unsafe_set(dst + j, r_im.unsafe_get(src + j))
          }
        }
        zgemm_raw(
          kb, rem_n, blk_len, yh_re, yh_im, sub_re, sub_im, w1_re, w1_im,
        )
        zgemm_raw(kb, rem_n, kb, th_re, th_im, w1_re, w1_im, w2_re, w2_im)
        zgemm_raw(blk_len, rem_n, kb, y_re, y_im, w2_re, w2_im, upd_re, upd_im)
        for i = 0; i < blk_len; i = i + 1 {
          let dst = (k0 + i) * n + k_end
          let src = i * rem_n
          for j = 0; j < rem_n; j = j + 1 {
            r_re.unsafe_set(
              dst + j,
              r_re.unsafe_get(dst + j) - upd_re.unsafe_get(src + j),
            )
            r_im.unsafe_set(
              dst + j,
              r_im.unsafe_get(dst + j) - upd_im.unsafe_get(src + j),
            )
          }
        }
      }
      k0 += nb
    }
    // Backward Compact-WY accumulation of thin Q (m x k_min)
    let q = @matrix.ComplexMatrix::zeros(m, k_min)
    let q_re = q.raw_re()
    let q_im = q.raw_im()
    for j = 0; j < k_min; j = j + 1 {
      q_re.unsafe_set(j * k_min + j, 1.0)
    }
    let mut b_end = k_min
    while b_end > 0 {
      let b0 = if b_end - nb > 0 { b_end - nb } else { 0 }
      let kb = b_end - b0
      let blk_len = m - b0
      let rem_q = k_min - b0
      let y_cnt = blk_len * kb
      for idx = 0; idx < y_cnt; idx = idx + 1 {
        y_re.unsafe_set(idx, 0.0)
        y_im.unsafe_set(idx, 0.0)
        yh_re.unsafe_set(idx, 0.0)
        yh_im.unsafe_set(idx, 0.0)
      }
      let t_cnt = kb * kb
      for idx = 0; idx < t_cnt; idx = idx + 1 {
        t_re.unsafe_set(idx, 0.0)
        t_im.unsafe_set(idx, 0.0)
      }
      for j = 0; j < kb; j = j + 1 {
        let beta_j = h_beta.unsafe_get(b0 + j)
        if beta_j == 0.0 {
          continue
        }
        let ur_v = h_re[b0 + j]
        let ui_v = h_im[b0 + j]
        let v_len = m - (b0 + j)
        for i = 0; i < v_len; i = i + 1 {
          let vr = ur_v.unsafe_get(i)
          let vi = ui_v.unsafe_get(i)
          y_re.unsafe_set((j + i) * kb + j, vr)
          y_im.unsafe_set((j + i) * kb + j, vi)
          yh_re.unsafe_set(j * blk_len + (j + i), vr)
          yh_im.unsafe_set(j * blk_len + (j + i), -vi)
        }
        for r = 0; r < j; r = r + 1 {
          let mut dr = 0.0
          let mut di = 0.0
          let yr_off = r * blk_len + j
          for i = 0; i < v_len; i = i + 1 {
            let ar = yh_re.unsafe_get(yr_off + i)
            let ai = yh_im.unsafe_get(yr_off + i)
            let br = ur_v.unsafe_get(i)
            let bi = ui_v.unsafe_get(i)
            dr += ar * br - ai * bi
            di += ar * bi + ai * br
          }
          zr_tmp.unsafe_set(r, -beta_j * dr)
          zi_tmp.unsafe_set(r, -beta_j * di)
        }
        for r = 0; r < j; r = r + 1 {
          let mut sr = 0.0
          let mut si = 0.0
          let tr_off = r * kb
          for c = r; c < j; c = c + 1 {
            let ar = t_re.unsafe_get(tr_off + c)
            let ai = t_im.unsafe_get(tr_off + c)
            let br = zr_tmp.unsafe_get(c)
            let bi = zi_tmp.unsafe_get(c)
            sr += ar * br - ai * bi
            si += ar * bi + ai * br
          }
          t_re.unsafe_set(tr_off + j, sr)
          t_im.unsafe_set(tr_off + j, si)
        }
        t_re.unsafe_set(j * kb + j, beta_j)
      }
      for i = 0; i < blk_len; i = i + 1 {
        let src = (b0 + i) * k_min + b0
        let dst = i * rem_q
        for j = 0; j < rem_q; j = j + 1 {
          sub_re.unsafe_set(dst + j, q_re.unsafe_get(src + j))
          sub_im.unsafe_set(dst + j, q_im.unsafe_get(src + j))
        }
      }
      zgemm_raw(kb, rem_q, blk_len, yh_re, yh_im, sub_re, sub_im, w1_re, w1_im)
      zgemm_raw(kb, rem_q, kb, t_re, t_im, w1_re, w1_im, w2_re, w2_im)
      zgemm_raw(blk_len, rem_q, kb, y_re, y_im, w2_re, w2_im, upd_re, upd_im)
      for i = 0; i < blk_len; i = i + 1 {
        let dst = (b0 + i) * k_min + b0
        let src = i * rem_q
        for j = 0; j < rem_q; j = j + 1 {
          q_re.unsafe_set(
            dst + j,
            q_re.unsafe_get(dst + j) - upd_re.unsafe_get(src + j),
          )
          q_im.unsafe_set(
            dst + j,
            q_im.unsafe_get(dst + j) - upd_im.unsafe_get(src + j),
          )
        }
      }
      b_end = b0
    }
    // Extract R (k_min x n) and normalize diagonal entries of R to real non-negative
    let r = @matrix.ComplexMatrix::zeros(k_min, n)
    let r_out_re = r.raw_re()
    let r_out_im = r.raw_im()
    for j = 0; j < k_min; j = j + 1 {
      let diag_idx = j * n + j
      let diag_r = r_re.unsafe_get(diag_idx)
      let diag_i = r_im.unsafe_get(diag_idx)
      let diag_abs = c_abs(diag_r, diag_i)
      let (pr, pi) = if diag_abs > 0.0 {
        (diag_r / diag_abs, diag_i / diag_abs)
      } else {
        (1.0, 0.0)
      }
      w_re.unsafe_set(j, pr)
      w_im.unsafe_set(j, pi)
      let rj = j * n
      for col = j; col < n; col = col + 1 {
        let rr = r_re.unsafe_get(rj + col)
        let ci = r_im.unsafe_get(rj + col)
        r_out_re.unsafe_set(rj + col, pr * rr + pi * ci)
        r_out_im.unsafe_set(rj + col, pr * ci - pi * rr)
      }
      r_out_re.unsafe_set(rj + j, diag_abs)
      r_out_im.unsafe_set(rj + j, 0.0)
    }
    for i = 0; i < m; i = i + 1 {
      let ri = i * k_min
      for j = 0; j < k_min; j = j + 1 {
        let qr = q_re.unsafe_get(ri + j)
        let qi = q_im.unsafe_get(ri + j)
        let pr = w_re.unsafe_get(j)
        let pi = w_im.unsafe_get(j)
        q_re.unsafe_set(ri + j, qr * pr - qi * pi)
        q_im.unsafe_set(ri + j, qr * pi + qi * pr)
      }
    }
    return { q, r, }
  }
  for j = 0; j < k_min; j = j + 1 {
    let len = m - j
    let u_re = FixedArray::make(len, 0.0)
    let u_im = FixedArray::make(len, 0.0)
    let mut norm2 = 0.0
    for i = 0; i < len; i = i + 1 {
      let idx = (j + i) * n + j
      let xr = r_re.unsafe_get(idx)
      let xi = r_im.unsafe_get(idx)
      u_re.unsafe_set(i, xr)
      u_im.unsafe_set(i, xi)
      norm2 += xr * xr + xi * xi
    }
    let norm = norm2.sqrt()
    if norm > 0.0 {
      let x0r = u_re.unsafe_get(0)
      let x0i = u_im.unsafe_get(0)
      let x0_abs = c_abs(x0r, x0i)
      let (pr, pi) = if x0_abs > 0.0 {
        (x0r / x0_abs, x0i / x0_abs)
      } else {
        (1.0, 0.0)
      }
      u_re.unsafe_set(0, x0r + pr * norm)
      u_im.unsafe_set(0, x0i + pi * norm)
      let mut unorm2 = 0.0
      for i = 0; i < len; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        unorm2 += ur * ur + ui * ui
      }
      if unorm2 > 0.0 {
        let beta = 2.0 / unorm2
        h_beta.unsafe_set(j, beta)
        // Row-major left-apply H = I - beta * u * u^H to R[j:m, j:n]
        for col = j; col < n; col = col + 1 {
          w_re.unsafe_set(col, 0.0)
          w_im.unsafe_set(col, 0.0)
        }
        for i = 0; i < len; i = i + 1 {
          let ur = u_re.unsafe_get(i)
          let ui = u_im.unsafe_get(i)
          let ri = (j + i) * n
          for col = j; col < n; col = col + 1 {
            let rr = r_re.unsafe_get(ri + col)
            let ci = r_im.unsafe_get(ri + col)
            // conj(u_i) * R[j+i, col]
            w_re.unsafe_set(col, w_re.unsafe_get(col) + (ur * rr + ui * ci))
            w_im.unsafe_set(col, w_im.unsafe_get(col) + (ur * ci - ui * rr))
          }
        }
        for col = j; col < n; col = col + 1 {
          w_re.unsafe_set(col, w_re.unsafe_get(col) * beta)
          w_im.unsafe_set(col, w_im.unsafe_get(col) * beta)
        }
        for i = 0; i < len; i = i + 1 {
          let ur = u_re.unsafe_get(i)
          let ui = u_im.unsafe_get(i)
          let ri = (j + i) * n
          for col = j; col < n; col = col + 1 {
            let dr = w_re.unsafe_get(col)
            let di = w_im.unsafe_get(col)
            r_re.unsafe_set(
              ri + col,
              r_re.unsafe_get(ri + col) - (ur * dr - ui * di),
            )
            r_im.unsafe_set(
              ri + col,
              r_im.unsafe_get(ri + col) - (ur * di + ui * dr),
            )
          }
        }
        for i = j + 1; i < m; i = i + 1 {
          let idx = i * n + j
          r_re.unsafe_set(idx, 0.0)
          r_im.unsafe_set(idx, 0.0)
        }
      }
    }
    h_re.push(u_re)
    h_im.push(u_im)
  }
  // Backward row-major accumulation of thin Q (m x k_min)
  let q = @matrix.ComplexMatrix::zeros(m, k_min)
  let q_re = q.raw_re()
  let q_im = q.raw_im()
  for j = 0; j < k_min; j = j + 1 {
    q_re.unsafe_set(j * k_min + j, 1.0)
  }
  for j = k_min - 1; j >= 0; j = j - 1 {
    let beta = h_beta.unsafe_get(j)
    if beta == 0.0 {
      continue
    }
    let u_re = h_re[j]
    let u_im = h_im[j]
    let len = m - j
    for col = j; col < k_min; col = col + 1 {
      w_re.unsafe_set(col, 0.0)
      w_im.unsafe_set(col, 0.0)
    }
    for i = 0; i < len; i = i + 1 {
      let ur = u_re.unsafe_get(i)
      let ui = u_im.unsafe_get(i)
      let ri = (j + i) * k_min
      for col = j; col < k_min; col = col + 1 {
        let qr = q_re.unsafe_get(ri + col)
        let qi = q_im.unsafe_get(ri + col)
        w_re.unsafe_set(col, w_re.unsafe_get(col) + (ur * qr + ui * qi))
        w_im.unsafe_set(col, w_im.unsafe_get(col) + (ur * qi - ui * qr))
      }
    }
    for col = j; col < k_min; col = col + 1 {
      w_re.unsafe_set(col, w_re.unsafe_get(col) * beta)
      w_im.unsafe_set(col, w_im.unsafe_get(col) * beta)
    }
    for i = 0; i < len; i = i + 1 {
      let ur = u_re.unsafe_get(i)
      let ui = u_im.unsafe_get(i)
      let ri = (j + i) * k_min
      for col = j; col < k_min; col = col + 1 {
        let dr = w_re.unsafe_get(col)
        let di = w_im.unsafe_get(col)
        q_re.unsafe_set(
          ri + col,
          q_re.unsafe_get(ri + col) - (ur * dr - ui * di),
        )
        q_im.unsafe_set(
          ri + col,
          q_im.unsafe_get(ri + col) - (ur * di + ui * dr),
        )
      }
    }
  }
  // Extract R (k_min x n) and normalize diagonal entries of R to real non-negative
  let r = @matrix.ComplexMatrix::zeros(k_min, n)
  let r_out_re = r.raw_re()
  let r_out_im = r.raw_im()
  for j = 0; j < k_min; j = j + 1 {
    let diag_idx = j * n + j
    let diag_r = r_re.unsafe_get(diag_idx)
    let diag_i = r_im.unsafe_get(diag_idx)
    let diag_abs = c_abs(diag_r, diag_i)
    let (pr, pi) = if diag_abs > 0.0 {
      (diag_r / diag_abs, diag_i / diag_abs)
    } else {
      (1.0, 0.0)
    }
    w_re.unsafe_set(j, pr)
    w_im.unsafe_set(j, pi)
    let rj = j * n
    for col = j; col < n; col = col + 1 {
      let rr = r_re.unsafe_get(rj + col)
      let ci = r_im.unsafe_get(rj + col)
      r_out_re.unsafe_set(rj + col, pr * rr + pi * ci)
      r_out_im.unsafe_set(rj + col, pr * ci - pi * rr)
    }
    r_out_re.unsafe_set(rj + j, diag_abs)
    r_out_im.unsafe_set(rj + j, 0.0)
  }
  // Row-major phase scaling of Q columns
  for i = 0; i < m; i = i + 1 {
    let ri = i * k_min
    for j = 0; j < k_min; j = j + 1 {
      let qr = q_re.unsafe_get(ri + j)
      let qi = q_im.unsafe_get(ri + j)
      let pr = w_re.unsafe_get(j)
      let pi = w_im.unsafe_get(j)
      q_re.unsafe_set(ri + j, qr * pr - qi * pi)
      q_im.unsafe_set(ri + j, qr * pi + qi * pr)
    }
  }
  { q, r, }
}

///|
/// Hermitian eigendecomposition `A * V = V * diag(values)` for an `n x n` Hermitian matrix `A`.
/// Performs complex Householder tridiagonalization, backward row-major accumulation of `Q`,
/// diagonal phase absorption into `Q^T`, and direct real implicit-shift QL (`tridiag_ql_complex`)
/// on contiguous rows of `Q^T` (zero dense `t_real` or complex GEMM overhead).
pub fn eigh_complex(
  a : @matrix.ComplexMatrix,
) -> ComplexEighResult raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("eigh_complex: matrix must be square")
  }
  // Exact Hermitian projection H = 0.5 * (A + A^H) into lower triangle of flat buffers
  let h_re = FixedArray::make(n * n, 0.0)
  let h_im = FixedArray::make(n * n, 0.0)
  let a_re = a.raw_re()
  let a_im = a.raw_im()
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    h_re.unsafe_set(ri + i, a_re.unsafe_get(ri + i))
    for j = 0; j < i; j = j + 1 {
      let hr = 0.5 * (a_re.unsafe_get(ri + j) + a_re.unsafe_get(j * n + i))
      let hi = 0.5 * (a_im.unsafe_get(ri + j) - a_im.unsafe_get(j * n + i))
      h_re.unsafe_set(ri + j, hr)
      h_im.unsafe_set(ri + j, hi)
    }
  }
  if n == 1 {
    return {
      values: [h_re.unsafe_get(0)],
      vectors: @matrix.ComplexMatrix::identity(1),
    }
  }
  let n_ref = if n >= 2 { n - 2 } else { 0 }
  let saved_u_re : Array[FixedArray[Double]] = Array::make(
    n_ref,
    FixedArray::make(0, 0.0),
  )
  let saved_u_im : Array[FixedArray[Double]] = Array::make(
    n_ref,
    FixedArray::make(0, 0.0),
  )
  let saved_tau = FixedArray::make(n_ref, 0.0)
  let u_re = FixedArray::make(n, 0.0)
  let u_im = FixedArray::make(n, 0.0)
  let p_re = FixedArray::make(n, 0.0)
  let p_im = FixedArray::make(n, 0.0)
  let w_re = FixedArray::make(n, 0.0)
  let w_im = FixedArray::make(n, 0.0)
  // Step 1: Complex Householder tridiagonalization H <- Q^H H Q (store reflectors for backward Q)
  for k = 0; k < n - 2; k = k + 1 {
    let mut norm2 = 0.0
    for i = k + 1; i < n; i = i + 1 {
      let idx = i * n + k
      let xr = h_re.unsafe_get(idx)
      let xi = h_im.unsafe_get(idx)
      u_re.unsafe_set(i, xr)
      u_im.unsafe_set(i, xi)
      norm2 += xr * xr + xi * xi
    }
    let norm = norm2.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0r = u_re.unsafe_get(k + 1)
    let x0i = u_im.unsafe_get(k + 1)
    let x0_abs = c_abs(x0r, x0i)
    let (phr, phi) = if x0_abs > 0.0 {
      (x0r / x0_abs, x0i / x0_abs)
    } else {
      (1.0, 0.0)
    }
    u_re.unsafe_set(k + 1, x0r + phr * norm)
    u_im.unsafe_set(k + 1, x0i + phi * norm)
    let mut unorm2 = 0.0
    for i = k + 1; i < n; i = i + 1 {
      let ur = u_re.unsafe_get(i)
      let ui = u_im.unsafe_get(i)
      unorm2 += ur * ur + ui * ui
    }
    if unorm2 == 0.0 {
      continue
    }
    let tau = 2.0 / unorm2
    // Save reflector for backward Q accumulation
    let u_len = n - k - 1
    let su_re = FixedArray::make(u_len, 0.0)
    let su_im = FixedArray::make(u_len, 0.0)
    for i = 0; i < u_len; i = i + 1 {
      su_re.unsafe_set(i, u_re.unsafe_get(k + 1 + i))
      su_im.unsafe_set(i, u_im.unsafe_get(k + 1 + i))
    }
    saved_u_re[k] = su_re
    saved_u_im[k] = su_im
    saved_tau.unsafe_set(k, tau)
    // p = tau * H[k+1:n, k+1:n] * u using lower triangle only (unit-stride row-major, half memory traffic)
    for i = k + 1; i < n; i = i + 1 {
      p_re.unsafe_set(i, 0.0)
      p_im.unsafe_set(i, 0.0)
    }
    for i = k + 1; i < n; i = i + 1 {
      let ri = i * n
      let ui_r = u_re.unsafe_get(i)
      let ui_i = u_im.unsafe_get(i)
      let h_diag = h_re.unsafe_get(ri + i)
      let mut sr = h_diag * ui_r
      let mut si = h_diag * ui_i
      for j = k + 1; j < i; j = j + 1 {
        let hr = h_re.unsafe_get(ri + j)
        let hi = h_im.unsafe_get(ri + j)
        let uj_r = u_re.unsafe_get(j)
        let uj_i = u_im.unsafe_get(j)
        sr += hr * uj_r - hi * uj_i
        si += hr * uj_i + hi * uj_r
        p_re.unsafe_set(j, p_re.unsafe_get(j) + (hr * ui_r + hi * ui_i))
        p_im.unsafe_set(j, p_im.unsafe_get(j) + (hr * ui_i - hi * ui_r))
      }
      p_re.unsafe_set(i, p_re.unsafe_get(i) + sr)
      p_im.unsafe_set(i, p_im.unsafe_get(i) + si)
    }
    for i = k + 1; i < n; i = i + 1 {
      p_re.unsafe_set(i, tau * p_re.unsafe_get(i))
      p_im.unsafe_set(i, tau * p_im.unsafe_get(i))
    }
    // alpha = 0.5 * tau * Re(u^H * p)
    let mut uhp_re = 0.0
    for i = k + 1; i < n; i = i + 1 {
      uhp_re += u_re.unsafe_get(i) * p_re.unsafe_get(i) +
        u_im.unsafe_get(i) * p_im.unsafe_get(i)
    }
    let alpha = 0.5 * tau * uhp_re
    for i = k + 1; i < n; i = i + 1 {
      w_re.unsafe_set(i, p_re.unsafe_get(i) - alpha * u_re.unsafe_get(i))
      w_im.unsafe_set(i, p_im.unsafe_get(i) - alpha * u_im.unsafe_get(i))
    }
    // Hermitian rank-2 update on lower triangle ONLY (unit-stride row-major, zero strided writes)
    for i = k + 1; i < n; i = i + 1 {
      let ri = i * n
      let ur_i = u_re.unsafe_get(i)
      let ui_i = u_im.unsafe_get(i)
      let wr_i = w_re.unsafe_get(i)
      let wi_i = w_im.unsafe_get(i)
      for j = k + 1; j < i; j = j + 1 {
        let ur_j = u_re.unsafe_get(j)
        let ui_j = u_im.unsafe_get(j)
        let wr_j = w_re.unsafe_get(j)
        let wi_j = w_im.unsafe_get(j)
        let dr = ur_i * wr_j + ui_i * wi_j + (wr_i * ur_j + wi_i * ui_j)
        let di = ui_i * wr_j - ur_i * wi_j + (wi_i * ur_j - wr_i * ui_j)
        h_re.unsafe_set(ri + j, h_re.unsafe_get(ri + j) - dr)
        h_im.unsafe_set(ri + j, h_im.unsafe_get(ri + j) - di)
      }
      // Diagonal entry (purely real)
      let diag_d = 2.0 * (ur_i * wr_i + ui_i * wi_i)
      h_re.unsafe_set(ri + i, h_re.unsafe_get(ri + i) - diag_d)
      h_im.unsafe_set(ri + i, 0.0)
    }
    let sub_r = -phr * norm
    let sub_i = -phi * norm
    h_re.unsafe_set((k + 1) * n + k, sub_r)
    h_im.unsafe_set((k + 1) * n + k, sub_i)
  }
  // Step 2: Backward row-major accumulation of unitary Q = H_0 * ... * H_{n-3} (3x fewer flops!)
  let q_re = FixedArray::make(n * n, 0.0)
  let q_im = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    q_re.unsafe_set(i * n + i, 1.0)
  }
  for k = n - 3; k >= 0; k = k - 1 {
    let tau = saved_tau.unsafe_get(k)
    if tau == 0.0 {
      continue
    }
    let su_re = saved_u_re[k]
    let su_im = saved_u_im[k]
    let start = k + 1
    let u_len = n - start
    // Row-major left-apply Q[start:n, start:n] <- (I - tau * u * u^H) * Q[start:n, start:n]
    for col = start; col < n; col = col + 1 {
      w_re.unsafe_set(col, 0.0)
      w_im.unsafe_set(col, 0.0)
    }
    for i = 0; i < u_len; i = i + 1 {
      let ur = su_re.unsafe_get(i)
      let ui = su_im.unsafe_get(i)
      let ri = (start + i) * n
      for col = start; col < n; col = col + 1 {
        let qr = q_re.unsafe_get(ri + col)
        let qi = q_im.unsafe_get(ri + col)
        w_re.unsafe_set(col, w_re.unsafe_get(col) + (ur * qr + ui * qi))
        w_im.unsafe_set(col, w_im.unsafe_get(col) + (ur * qi - ui * qr))
      }
    }
    for col = start; col < n; col = col + 1 {
      w_re.unsafe_set(col, w_re.unsafe_get(col) * tau)
      w_im.unsafe_set(col, w_im.unsafe_get(col) * tau)
    }
    for i = 0; i < u_len; i = i + 1 {
      let ur = su_re.unsafe_get(i)
      let ui = su_im.unsafe_get(i)
      let ri = (start + i) * n
      for col = start; col < n; col = col + 1 {
        let dr = w_re.unsafe_get(col)
        let di = w_im.unsafe_get(col)
        q_re.unsafe_set(
          ri + col,
          q_re.unsafe_get(ri + col) - (ur * dr - ui * di),
        )
        q_im.unsafe_set(
          ri + col,
          q_im.unsafe_get(ri + col) - (ur * di + ui * dr),
        )
      }
    }
  }
  // Step 3: Extract real symmetric tridiagonal (d, e) and phase D, transpose (Q * D) into Q^T
  let d = FixedArray::make(n, 0.0)
  let e = FixedArray::make(n, 0.0)
  let phase_re = FixedArray::make(n, 1.0)
  let phase_im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    d.unsafe_set(i, h_re.unsafe_get(i * n + i))
  }
  for i = 0; i < n - 1; i = i + 1 {
    let idx = (i + 1) * n + i
    let er = h_re.unsafe_get(idx)
    let ei = h_im.unsafe_get(idx)
    let mag = c_abs(er, ei)
    e.unsafe_set(i, mag)
    let pr = phase_re.unsafe_get(i)
    let pi = phase_im.unsafe_get(i)
    if mag > 0.0 {
      let ur = er / mag
      let ui = ei / mag
      phase_re.unsafe_set(i + 1, pr * ur - pi * ui)
      phase_im.unsafe_set(i + 1, pr * ui + pi * ur)
    } else {
      phase_re.unsafe_set(i + 1, pr)
      phase_im.unsafe_set(i + 1, pi)
    }
  }
  e.unsafe_set(n - 1, 0.0)
  // Fuse phase scaling and 32x32 tiled transpose into qt (rows = columns of Q * D)
  let qt_re = FixedArray::make(n * n, 0.0)
  let qt_im = FixedArray::make(n * n, 0.0)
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
          let qr = q_re.unsafe_get(ri + j)
          let qi = q_im.unsafe_get(ri + j)
          let pr = phase_re.unsafe_get(j)
          let pi = phase_im.unsafe_get(j)
          let dst = j * n + i
          qt_re.unsafe_set(dst, qr * pr - qi * pi)
          qt_im.unsafe_set(dst, qr * pi + qi * pr)
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  // Step 4: Direct real tridiagonal QL applying real Givens rotations to rows of Q^T
  tridiag_ql_complex(d, e, qt_re, qt_im, n, 100)
  // Step 5: Sort eigenvalues ascending and tiled-transpose rows of V^T into columns of V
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
  let vecs = @matrix.ComplexMatrix::zeros(n, n)
  let v_re = vecs.raw_re()
  let v_im = vecs.raw_im()
  let mut c0 = 0
  while c0 < n {
    let c_end = if c0 + tile < n { c0 + tile } else { n }
    let mut r0 = 0
    while r0 < n {
      let r_end = if r0 + tile < n { r0 + tile } else { n }
      for col = c0; col < c_end; col = col + 1 {
        let src_off = order[col] * n
        for r = r0; r < r_end; r = r + 1 {
          let dst = r * n + col
          v_re.unsafe_set(dst, qt_re.unsafe_get(src_off + r))
          v_im.unsafe_set(dst, qt_im.unsafe_get(src_off + r))
        }
      }
      r0 += tile
    }
    c0 += tile
  }
  { values: sorted_vals, vectors: vecs, }
}

///|
/// Thin complex singular value decomposition `A = U * diag(s) * V^H` for any `m x n` complex matrix.
/// `U` is `m x k`, `s` has length `k = min(m, n)` (non-negative, descending), `V^H` is `k x n`,
/// with `U^H U = I_k` and `V^H V = I_k`.
/// Uses row-major Householder bidiagonalization, backward accumulation of `U1`/`VH1`,
/// and direct real Golub-Kahan QR (`bidiag_qr_complex`) on contiguous rows of `U1^T` and `VH1`.
pub fn svd_complex(
  a : @matrix.ComplexMatrix,
) -> ComplexSvdResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if m < n {
    let res = svd_complex(a.adjoint())
    return { u: res.vh.adjoint(), s: res.s, vh: res.u.adjoint(), }
  }
  // Chan's R-SVD for tall-skinny matrices (m >= 2*n): QR + n x n SVD + Q * U_r
  if m >= 2 * n && n >= 2 {
    let qr_res = qr_complex(a)
    let sv_r = svd_complex(qr_res.r)
    let u = qr_res.q.mat_mul(sv_r.u)
    return { u, s: sv_r.s, vh: sv_r.vh, }
  }
  let b_re = a.raw_re().copy()
  let b_im = a.raw_im().copy()
  let left_re : Array[FixedArray[Double]] = []
  let left_im : Array[FixedArray[Double]] = []
  let left_beta = FixedArray::make(n, 0.0)
  let n_right = if n >= 2 { n - 2 } else { 0 }
  let right_re : Array[FixedArray[Double]] = Array::make(
    n_right,
    FixedArray::make(0, 0.0),
  )
  let right_im : Array[FixedArray[Double]] = Array::make(
    n_right,
    FixedArray::make(0, 0.0),
  )
  let right_beta = FixedArray::make(n_right, 0.0)
  let v_re = FixedArray::make(n, 0.0)
  let v_im = FixedArray::make(n, 0.0)
  let w_re = FixedArray::make(n, 0.0)
  let w_im = FixedArray::make(n, 0.0)

  // Step 1: Complex Householder bidiagonalization (row-major!)
  for k = 0; k < n; k = k + 1 {
    // 1a. Left Householder reflector on column k, rows k..m-1
    let len = m - k
    let u_re = FixedArray::make(len, 0.0)
    let u_im = FixedArray::make(len, 0.0)
    let mut norm2 = 0.0
    for i = 0; i < len; i = i + 1 {
      let idx = (k + i) * n + k
      let xr = b_re.unsafe_get(idx)
      let xi = b_im.unsafe_get(idx)
      u_re.unsafe_set(i, xr)
      u_im.unsafe_set(i, xi)
      norm2 += xr * xr + xi * xi
    }
    let norm = norm2.sqrt()
    if norm > 0.0 {
      let x0r = u_re.unsafe_get(0)
      let x0i = u_im.unsafe_get(0)
      let x0_abs = c_abs(x0r, x0i)
      let (pr, pi) = if x0_abs > 0.0 {
        (x0r / x0_abs, x0i / x0_abs)
      } else {
        (1.0, 0.0)
      }
      u_re.unsafe_set(0, x0r + pr * norm)
      u_im.unsafe_set(0, x0i + pi * norm)
      let mut unorm2 = 0.0
      for i = 0; i < len; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        unorm2 += ur * ur + ui * ui
      }
      if unorm2 > 0.0 {
        let beta = 2.0 / unorm2
        left_beta.unsafe_set(k, beta)
        // Row-major left-apply to B[k:m, k:n]
        for col = k; col < n; col = col + 1 {
          w_re.unsafe_set(col, 0.0)
          w_im.unsafe_set(col, 0.0)
        }
        for i = 0; i < len; i = i + 1 {
          let ur = u_re.unsafe_get(i)
          let ui = u_im.unsafe_get(i)
          let ri = (k + i) * n
          for col = k; col < n; col = col + 1 {
            let br = b_re.unsafe_get(ri + col)
            let bi = b_im.unsafe_get(ri + col)
            w_re.unsafe_set(col, w_re.unsafe_get(col) + (ur * br + ui * bi))
            w_im.unsafe_set(col, w_im.unsafe_get(col) + (ur * bi - ui * br))
          }
        }
        for col = k; col < n; col = col + 1 {
          w_re.unsafe_set(col, w_re.unsafe_get(col) * beta)
          w_im.unsafe_set(col, w_im.unsafe_get(col) * beta)
        }
        for i = 0; i < len; i = i + 1 {
          let ur = u_re.unsafe_get(i)
          let ui = u_im.unsafe_get(i)
          let ri = (k + i) * n
          for col = k; col < n; col = col + 1 {
            let dr = w_re.unsafe_get(col)
            let di = w_im.unsafe_get(col)
            b_re.unsafe_set(
              ri + col,
              b_re.unsafe_get(ri + col) - (ur * dr - ui * di),
            )
            b_im.unsafe_set(
              ri + col,
              b_im.unsafe_get(ri + col) - (ur * di + ui * dr),
            )
          }
        }
        for i = k + 1; i < m; i = i + 1 {
          let idx = i * n + k
          b_re.unsafe_set(idx, 0.0)
          b_im.unsafe_set(idx, 0.0)
        }
      }
    }
    left_re.push(u_re)
    left_im.push(u_im)
    // 1b. Right Householder reflector on row k, cols k+1..n-1
    if k + 2 < n {
      let rk = k * n
      let mut rnorm2 = 0.0
      for j = k + 1; j < n; j = j + 1 {
        let xr = b_re.unsafe_get(rk + j)
        let xi = -b_im.unsafe_get(rk + j)
        v_re.unsafe_set(j, xr)
        v_im.unsafe_set(j, xi)
        rnorm2 += xr * xr + xi * xi
      }
      let rnorm = rnorm2.sqrt()
      if rnorm > 0.0 {
        let x0r = v_re.unsafe_get(k + 1)
        let x0i = v_im.unsafe_get(k + 1)
        let x0_abs = c_abs(x0r, x0i)
        let (pr, pi) = if x0_abs > 0.0 {
          (x0r / x0_abs, x0i / x0_abs)
        } else {
          (1.0, 0.0)
        }
        v_re.unsafe_set(k + 1, x0r + pr * rnorm)
        v_im.unsafe_set(k + 1, x0i + pi * rnorm)
        let mut vnorm2 = 0.0
        for j = k + 1; j < n; j = j + 1 {
          let vr = v_re.unsafe_get(j)
          let vi = v_im.unsafe_get(j)
          vnorm2 += vr * vr + vi * vi
        }
        if vnorm2 > 0.0 {
          let beta = 2.0 / vnorm2
          let r_len = n - k - 1
          let sr = FixedArray::make(r_len, 0.0)
          let si = FixedArray::make(r_len, 0.0)
          for j = 0; j < r_len; j = j + 1 {
            sr.unsafe_set(j, v_re.unsafe_get(k + 1 + j))
            si.unsafe_set(j, v_im.unsafe_get(k + 1 + j))
          }
          right_re[k] = sr
          right_im[k] = si
          right_beta.unsafe_set(k, beta)
          // Row-major right-apply H_R = I - beta * v * v^H to B[k:m, k+1:n]
          for row = k; row < m; row = row + 1 {
            let rr = row * n
            let mut dr = 0.0
            let mut di = 0.0
            for j = k + 1; j < n; j = j + 1 {
              let br = b_re.unsafe_get(rr + j)
              let bi = b_im.unsafe_get(rr + j)
              let vr = v_re.unsafe_get(j)
              let vi = v_im.unsafe_get(j)
              dr += br * vr - bi * vi
              di += br * vi + bi * vr
            }
            dr *= beta
            di *= beta
            for j = k + 1; j < n; j = j + 1 {
              let vr = v_re.unsafe_get(j)
              let vi = v_im.unsafe_get(j)
              b_re.unsafe_set(
                rr + j,
                b_re.unsafe_get(rr + j) - (dr * vr + di * vi),
              )
              b_im.unsafe_set(
                rr + j,
                b_im.unsafe_get(rr + j) - (di * vr - dr * vi),
              )
            }
          }
          for j = k + 2; j < n; j = j + 1 {
            b_re.unsafe_set(rk + j, 0.0)
            b_im.unsafe_set(rk + j, 0.0)
          }
        }
      }
    }
  }
  // Step 2: Eliminate complex phases on bidiagonal B into real vectors (d, e) and diagonal phases D_L, D_R
  let d = FixedArray::make(n, 0.0)
  let e = FixedArray::make(n, 0.0)
  let dl_re = FixedArray::make(n, 1.0)
  let dl_im = FixedArray::make(n, 0.0)
  let dr_re = FixedArray::make(n, 1.0)
  let dr_im = FixedArray::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    let d_idx = k * n + k
    let dcr = b_re.unsafe_get(d_idx)
    let dci = b_im.unsafe_get(d_idx)
    let rkr = dr_re.unsafe_get(k)
    let rki = dr_im.unsafe_get(k)
    let zdr = dcr * rkr - dci * rki
    let zdi = dcr * rki + dci * rkr
    let dm = c_abs(zdr, zdi)
    d.unsafe_set(k, dm)
    let (lkr, lki) = if dm > 0.0 { (zdr / dm, zdi / dm) } else { (1.0, 0.0) }
    dl_re.unsafe_set(k, lkr)
    dl_im.unsafe_set(k, lki)
    if k + 1 < n {
      let e_idx = k * n + k + 1
      let ecr = b_re.unsafe_get(e_idx)
      let eci = b_im.unsafe_get(e_idx)
      let zer = lkr * ecr + lki * eci
      let zei = lkr * eci - lki * ecr
      let em = c_abs(zer, zei)
      e.unsafe_set(k, em)
      if em > 0.0 {
        dr_re.unsafe_set(k + 1, zer / em)
        dr_im.unsafe_set(k + 1, -zei / em)
      } else {
        dr_re.unsafe_set(k + 1, 1.0)
        dr_im.unsafe_set(k + 1, 0.0)
      }
    }
  }
  // Step 3: Backward row-major accumulation of VH1 (n x n) = H_{R,n-3} * ... * H_{R,0}, then scale by conj(D_R)
  let vh_re = FixedArray::make(n * n, 0.0)
  let vh_im = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    vh_re.unsafe_set(i * n + i, 1.0)
  }
  for k = n - 3; k >= 0; k = k - 1 {
    let beta = right_beta.unsafe_get(k)
    if beta == 0.0 {
      continue
    }
    let sr = right_re[k]
    let si = right_im[k]
    let start = k + 1
    let r_len = n - start
    // Right-apply H_{R,k} to rows start..n-1 of VH1 (row-major, 3x fewer flops!)
    for row = start; row < n; row = row + 1 {
      let rr = row * n + start
      let mut dr = 0.0
      let mut di = 0.0
      for j = 0; j < r_len; j = j + 1 {
        let qr = vh_re.unsafe_get(rr + j)
        let qi = vh_im.unsafe_get(rr + j)
        let vr = sr.unsafe_get(j)
        let vi = si.unsafe_get(j)
        dr += qr * vr - qi * vi
        di += qr * vi + qi * vr
      }
      dr *= beta
      di *= beta
      for j = 0; j < r_len; j = j + 1 {
        let vr = sr.unsafe_get(j)
        let vi = si.unsafe_get(j)
        vh_re.unsafe_set(rr + j, vh_re.unsafe_get(rr + j) - (dr * vr + di * vi))
        vh_im.unsafe_set(rr + j, vh_im.unsafe_get(rr + j) - (di * vr - dr * vi))
      }
    }
  }
  for i = 0; i < n; i = i + 1 {
    let rr = dr_re.unsafe_get(i)
    let ri = -dr_im.unsafe_get(i) // conj(r_i)
    let row_off = i * n
    for j = 0; j < n; j = j + 1 {
      let qr = vh_re.unsafe_get(row_off + j)
      let qi = vh_im.unsafe_get(row_off + j)
      vh_re.unsafe_set(row_off + j, rr * qr - ri * qi)
      vh_im.unsafe_set(row_off + j, rr * qi + ri * qr)
    }
  }
  // Step 4: Backward row-major accumulation of thin U1 (m x n), then scale by D_L and tiled-transpose to U1^T (n x m)
  let u1_re = FixedArray::make(m * n, 0.0)
  let u1_im = FixedArray::make(m * n, 0.0)
  for j = 0; j < n; j = j + 1 {
    u1_re.unsafe_set(j * n + j, 1.0)
  }
  for k = n - 1; k >= 0; k = k - 1 {
    let beta = left_beta.unsafe_get(k)
    if beta == 0.0 {
      continue
    }
    let u_re = left_re[k]
    let u_im = left_im[k]
    let len = m - k
    for col = k; col < n; col = col + 1 {
      w_re.unsafe_set(col, 0.0)
      w_im.unsafe_set(col, 0.0)
    }
    for i = 0; i < len; i = i + 1 {
      let ur = u_re.unsafe_get(i)
      let ui = u_im.unsafe_get(i)
      let ri = (k + i) * n
      for col = k; col < n; col = col + 1 {
        let qr = u1_re.unsafe_get(ri + col)
        let qi = u1_im.unsafe_get(ri + col)
        w_re.unsafe_set(col, w_re.unsafe_get(col) + (ur * qr + ui * qi))
        w_im.unsafe_set(col, w_im.unsafe_get(col) + (ur * qi - ui * qr))
      }
    }
    for col = k; col < n; col = col + 1 {
      w_re.unsafe_set(col, w_re.unsafe_get(col) * beta)
      w_im.unsafe_set(col, w_im.unsafe_get(col) * beta)
    }
    for i = 0; i < len; i = i + 1 {
      let ur = u_re.unsafe_get(i)
      let ui = u_im.unsafe_get(i)
      let ri = (k + i) * n
      for col = k; col < n; col = col + 1 {
        let dr = w_re.unsafe_get(col)
        let di = w_im.unsafe_get(col)
        u1_re.unsafe_set(
          ri + col,
          u1_re.unsafe_get(ri + col) - (ur * dr - ui * di),
        )
        u1_im.unsafe_set(
          ri + col,
          u1_im.unsafe_get(ri + col) - (ur * di + ui * dr),
        )
      }
    }
  }
  // Fuse D_L scaling and 32x32 tiled transpose into ut (n x m, rows = columns of U1 * D_L)
  let ut_re = FixedArray::make(n * m, 0.0)
  let ut_im = FixedArray::make(n * m, 0.0)
  let tile = 32
  let mut i0 = 0
  while i0 < m {
    let i_end = if i0 + tile < m { i0 + tile } else { m }
    let mut j0 = 0
    while j0 < n {
      let j_end = if j0 + tile < n { j0 + tile } else { n }
      for i = i0; i < i_end; i = i + 1 {
        let ri = i * n
        for j = j0; j < j_end; j = j + 1 {
          let qr = u1_re.unsafe_get(ri + j)
          let qi = u1_im.unsafe_get(ri + j)
          let lr = dl_re.unsafe_get(j)
          let li = dl_im.unsafe_get(j)
          let dst = j * m + i
          ut_re.unsafe_set(dst, qr * lr - qi * li)
          ut_im.unsafe_set(dst, qr * li + qi * lr)
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  // Step 5: Direct real Golub-Kahan QR on (d, e), updating contiguous rows of ut and vh
  bidiag_qr_complex(d, e, ut_re, ut_im, vh_re, vh_im, m, n, 100)
  // Step 6: Sort singular values descending and pack U (m x n) and VH (n x n)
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
  let u_out = @matrix.ComplexMatrix::zeros(m, n)
  let vh_out = @matrix.ComplexMatrix::zeros(n, n)
  let uo_re = u_out.raw_re()
  let uo_im = u_out.raw_im()
  let vho_re = vh_out.raw_re()
  let vho_im = vh_out.raw_im()
  for col = 0; col < n; col = col + 1 {
    let src_v = order[col] * n
    let dst_v = col * n
    for j = 0; j < n; j = j + 1 {
      vho_re.unsafe_set(dst_v + j, vh_re.unsafe_get(src_v + j))
      vho_im.unsafe_set(dst_v + j, vh_im.unsafe_get(src_v + j))
    }
  }
  let mut c0 = 0
  while c0 < n {
    let c_end = if c0 + tile < n { c0 + tile } else { n }
    let mut r0 = 0
    while r0 < m {
      let r_end = if r0 + tile < m { r0 + tile } else { m }
      for col = c0; col < c_end; col = col + 1 {
        let src_u = order[col] * m
        for i = r0; i < r_end; i = i + 1 {
          let dst = i * n + col
          uo_re.unsafe_set(dst, ut_re.unsafe_get(src_u + i))
          uo_im.unsafe_set(dst, ut_im.unsafe_get(src_u + i))
        }
      }
      r0 += tile
    }
    c0 += tile
  }
  { u: u_out, s: s_out, vh: vh_out, }
}

///|
/// Hermitian positive-definite Cholesky factorization `A = L * L^H` (`L` lower triangular with
/// strictly positive real diagonal). Raises `NotPositiveDefinite` if `A` is not positive definite.
/// Uses Level-3 right-looking blocked Hermitian Cholesky (`nb = 32`) via `zgemm_raw` when `n >= 64`.
pub fn cholesky_complex(
  a : @matrix.ComplexMatrix,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("cholesky_complex: matrix must be square")
  }
  let l = @matrix.ComplexMatrix::zeros(n, n)
  let l_re = l.raw_re()
  let l_im = l.raw_im()
  let a_re = a.raw_re()
  let a_im = a.raw_im()
  if n >= 64 {
    // Copy Hermitianized lower triangle of A into L
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      l_re.unsafe_set(ri + i, a_re.unsafe_get(ri + i))
      for j = 0; j < i; j = j + 1 {
        l_re.unsafe_set(
          ri + j,
          0.5 * (a_re.unsafe_get(ri + j) + a_re.unsafe_get(j * n + i)),
        )
        l_im.unsafe_set(
          ri + j,
          0.5 * (a_im.unsafe_get(ri + j) - a_im.unsafe_get(j * n + i)),
        )
      }
    }
    let nb = 32
    let l21_re = FixedArray::make(n * nb, 0.0)
    let l21_im = FixedArray::make(n * nb, 0.0)
    let l21h_re = FixedArray::make(nb * n, 0.0)
    let l21h_im = FixedArray::make(nb * n, 0.0)
    let upd_re = FixedArray::make(n * n, 0.0)
    let upd_im = FixedArray::make(n * n, 0.0)
    let mut k0 = 0
    while k0 < n {
      let k_end = if k0 + nb < n { k0 + nb } else { n }
      let kb = k_end - k0
      // 1. Unblocked Hermitian Cholesky on diagonal block L11
      for j = k0; j < k_end; j = j + 1 {
        let rj = j * n
        let mut diag = l_re.unsafe_get(rj + j)
        for p = k0; p < j; p = p + 1 {
          let lr = l_re.unsafe_get(rj + p)
          let li = l_im.unsafe_get(rj + p)
          diag -= lr * lr + li * li
        }
        if diag <= 0.0 || !@numeric.is_finite(diag) {
          raise @numeric.NotPositiveDefinite(
            "cholesky_complex: matrix is not positive definite",
          )
        }
        let ljj = diag.sqrt()
        l_re.unsafe_set(rj + j, ljj)
        l_im.unsafe_set(rj + j, 0.0)
        let inv_ljj = 1.0 / ljj
        for i = j + 1; i < k_end; i = i + 1 {
          let ri = i * n
          let mut sr = l_re.unsafe_get(ri + j)
          let mut si = l_im.unsafe_get(ri + j)
          for p = k0; p < j; p = p + 1 {
            let lir = l_re.unsafe_get(ri + p)
            let lii = l_im.unsafe_get(ri + p)
            let ljr = l_re.unsafe_get(rj + p)
            let lji = l_im.unsafe_get(rj + p)
            sr -= lir * ljr + lii * lji
            si -= lii * ljr - lir * lji
          }
          l_re.unsafe_set(ri + j, sr * inv_ljj)
          l_im.unsafe_set(ri + j, si * inv_ljj)
        }
      }
      if k_end < n {
        let rem = n - k_end
        // 2. Triangular solve L21 * L11^H = A21
        for i = k_end; i < n; i = i + 1 {
          let ri = i * n
          for j = k0; j < k_end; j = j + 1 {
            let rj = j * n
            let mut sr = l_re.unsafe_get(ri + j)
            let mut si = l_im.unsafe_get(ri + j)
            for p = k0; p < j; p = p + 1 {
              let lir = l_re.unsafe_get(ri + p)
              let lii = l_im.unsafe_get(ri + p)
              let ljr = l_re.unsafe_get(rj + p)
              let lji = l_im.unsafe_get(rj + p)
              sr -= lir * ljr + lii * lji
              si -= lii * ljr - lir * lji
            }
            let inv_ljj = 1.0 / l_re.unsafe_get(rj + j)
            l_re.unsafe_set(ri + j, sr * inv_ljj)
            l_im.unsafe_set(ri + j, si * inv_ljj)
          }
        }
        // 3. Trailing Hermitian rank-k update A22 -= L21 * L21^H via 4 real GEMMs
        for i = 0; i < rem; i = i + 1 {
          let src = (k_end + i) * n + k0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            let vr = l_re.unsafe_get(src + p)
            let vi = l_im.unsafe_get(src + p)
            l21_re.unsafe_set(dst + p, vr)
            l21_im.unsafe_set(dst + p, vi)
            l21h_re.unsafe_set(p * rem + i, vr)
            l21h_im.unsafe_set(p * rem + i, -vi)
          }
        }
        zgemm_raw(
          rem, rem, kb, l21_re, l21_im, l21h_re, l21h_im, upd_re, upd_im,
        )
        for i = 0; i < rem; i = i + 1 {
          let dst = (k_end + i) * n + k_end
          let src = i * rem
          for j = 0; j < i; j = j + 1 {
            l_re.unsafe_set(
              dst + j,
              l_re.unsafe_get(dst + j) - upd_re.unsafe_get(src + j),
            )
            l_im.unsafe_set(
              dst + j,
              l_im.unsafe_get(dst + j) - upd_im.unsafe_get(src + j),
            )
          }
          l_re.unsafe_set(
            dst + i,
            l_re.unsafe_get(dst + i) - upd_re.unsafe_get(src + i),
          )
          l_im.unsafe_set(dst + i, 0.0)
        }
      }
      k0 += nb
    }
    return l
  }
  for j = 0; j < n; j = j + 1 {
    let rj = j * n
    let mut diag = a_re.unsafe_get(rj + j)
    for k = 0; k < j; k = k + 1 {
      let lr = l_re.unsafe_get(rj + k)
      let li = l_im.unsafe_get(rj + k)
      diag -= lr * lr + li * li
    }
    if diag <= 0.0 || !@numeric.is_finite(diag) {
      raise @numeric.NotPositiveDefinite(
        "cholesky_complex: matrix is not positive definite",
      )
    }
    let ljj = diag.sqrt()
    l_re.unsafe_set(rj + j, ljj)
    l_im.unsafe_set(rj + j, 0.0)
    let inv_ljj = 1.0 / ljj
    for i = j + 1; i < n; i = i + 1 {
      let ri = i * n
      let mut sr = 0.5 * (a_re.unsafe_get(ri + j) + a_re.unsafe_get(rj + i))
      let mut si = 0.5 * (a_im.unsafe_get(ri + j) - a_im.unsafe_get(rj + i))
      for k = 0; k < j; k = k + 1 {
        let lir = l_re.unsafe_get(ri + k)
        let lii = l_im.unsafe_get(ri + k)
        let ljr = l_re.unsafe_get(rj + k)
        let lji = l_im.unsafe_get(rj + k)
        sr -= lir * ljr + lii * lji
        si -= lii * ljr - lir * lji
      }
      l_re.unsafe_set(ri + j, sr * inv_ljj)
      l_im.unsafe_set(ri + j, si * inv_ljj)
    }
  }
  l
}

///|
/// Row-major multi-RHS complex lower-triangular solve `L * X = B` (with real positive diagonal of `L`).
fn solve_complex_lower_left(
  l : @matrix.ComplexMatrix,
  b : @matrix.ComplexMatrix,
) -> @matrix.ComplexMatrix {
  let n = l.rows()
  let k = b.cols()
  let out = b.copy()
  let l_re = l.raw_re()
  let l_im = l.raw_im()
  let x_re = out.raw_re()
  let x_im = out.raw_im()
  for i = 0; i < n; i = i + 1 {
    let ri_l = i * n
    let ri_x = i * k
    for p = 0; p < i; p = p + 1 {
      let lr = l_re.unsafe_get(ri_l + p)
      let li = l_im.unsafe_get(ri_l + p)
      if lr != 0.0 || li != 0.0 {
        let rp_x = p * k
        for j = 0; j < k; j = j + 1 {
          let xr = x_re.unsafe_get(rp_x + j)
          let xi = x_im.unsafe_get(rp_x + j)
          x_re.unsafe_set(
            ri_x + j,
            x_re.unsafe_get(ri_x + j) - (lr * xr - li * xi),
          )
          x_im.unsafe_set(
            ri_x + j,
            x_im.unsafe_get(ri_x + j) - (lr * xi + li * xr),
          )
        }
      }
    }
    let inv_d = 1.0 / l_re.unsafe_get(ri_l + i)
    for j = 0; j < k; j = j + 1 {
      x_re.unsafe_set(ri_x + j, x_re.unsafe_get(ri_x + j) * inv_d)
      x_im.unsafe_set(ri_x + j, x_im.unsafe_get(ri_x + j) * inv_d)
    }
  }
  out
}

///|
/// Row-major multi-RHS complex conjugate-transpose lower-triangular solve `L^H * X = B`.
fn solve_complex_lower_h_left(
  l : @matrix.ComplexMatrix,
  b : @matrix.ComplexMatrix,
) -> @matrix.ComplexMatrix {
  let n = l.rows()
  let k = b.cols()
  let out = b.copy()
  let l_re = l.raw_re()
  let l_im = l.raw_im()
  let x_re = out.raw_re()
  let x_im = out.raw_im()
  for i = n - 1; i >= 0; i = i - 1 {
    let ri_l = i * n
    let ri_x = i * k
    let inv_d = 1.0 / l_re.unsafe_get(ri_l + i)
    for j = 0; j < k; j = j + 1 {
      x_re.unsafe_set(ri_x + j, x_re.unsafe_get(ri_x + j) * inv_d)
      x_im.unsafe_set(ri_x + j, x_im.unsafe_get(ri_x + j) * inv_d)
    }
    for r = 0; r < i; r = r + 1 {
      // (L^H)[r, i] = conj(L[i, r])
      let lr = l_re.unsafe_get(ri_l + r)
      let li = -l_im.unsafe_get(ri_l + r)
      if lr != 0.0 || li != 0.0 {
        let rr_x = r * k
        for j = 0; j < k; j = j + 1 {
          let xr = x_re.unsafe_get(ri_x + j)
          let xi = x_im.unsafe_get(ri_x + j)
          x_re.unsafe_set(
            rr_x + j,
            x_re.unsafe_get(rr_x + j) - (lr * xr - li * xi),
          )
          x_im.unsafe_set(
            rr_x + j,
            x_im.unsafe_get(rr_x + j) - (lr * xi + li * xr),
          )
        }
      }
    }
  }
  out
}

///|
/// Generalized Hermitian eigendecomposition `A * V = B * V * diag(values)` where `A` is Hermitian
/// and `B` is Hermitian positive-definite (e.g., non-orthogonal orbital DFT / LCAO `H c = E S c`).
/// Uses direct triangular solves `L^{-1}` / `L^{-H}` instead of `inv_complex(L)`.
/// Returns eigenvalues sorted ascending and `B`-orthonormal eigenvectors (`V^H * B * V = I`).
pub fn eigh_complex_generalized(
  a : @matrix.ComplexMatrix,
  b : @matrix.ComplexMatrix,
) -> ComplexEighResult raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() || b.rows() != n || b.cols() != n {
    raise @numeric.InvalidDimension(
      "eigh_complex_generalized: A and B must be square of equal size",
    )
  }
  // B = L * L^H -> W = L^{-1} * A, C = (L^{-1} * W^H)^H = L^{-1} * A * L^{-H}
  let l = cholesky_complex(b)
  let w = solve_complex_lower_left(l, a)
  let c_mat = solve_complex_lower_left(l, w.adjoint()).adjoint()
  let eig = eigh_complex(c_mat)
  // Back-transform V = L^{-H} * Y via direct triangular solve L^H * V = Y
  let vecs = solve_complex_lower_h_left(l, eig.vectors)
  { values: eig.values, vectors: vecs, }
}

///|
/// Complex Moore-Penrose pseudoinverse `A^+ = V * Sigma^+ * U^H` via `svd_complex`
/// and fast `ComplexMatrix::mat_mul`.
pub fn pinv_complex(
  a : @matrix.ComplexMatrix,
  rcond~ : Double = 1.0e-12,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  let sv = svd_complex(a)
  let k = sv.s.length()
  let s_max = if k > 0 { sv.s[0] } else { 0.0 }
  let cutoff = rcond * s_max
  let n = a.cols()
  let m = a.rows()
  let mut rank_c = 0
  while rank_c < k && sv.s[rank_c] > cutoff && sv.s[rank_c] > 0.0 {
    rank_c += 1
  }
  if rank_c == 0 {
    return @matrix.ComplexMatrix::zeros(n, m)
  }
  // Build V_scaled (n x rank_c) with V_scaled[i, r] = conj(VH[r, i]) / s[r]
  // and UH_sub (rank_c x m) with UH_sub[r, j] = conj(U[j, r])
  let v_scaled = @matrix.ComplexMatrix::zeros(n, rank_c)
  let vs_re = v_scaled.raw_re()
  let vs_im = v_scaled.raw_im()
  let vh_re = sv.vh.raw_re()
  let vh_im = sv.vh.raw_im()
  for r = 0; r < rank_c; r = r + 1 {
    let inv_s = 1.0 / sv.s[r]
    let row_vh = r * n
    for i = 0; i < n; i = i + 1 {
      let dst = i * rank_c + r
      vs_re.unsafe_set(dst, vh_re.unsafe_get(row_vh + i) * inv_s)
      vs_im.unsafe_set(dst, -vh_im.unsafe_get(row_vh + i) * inv_s)
    }
  }
  let uh_sub = @matrix.ComplexMatrix::zeros(rank_c, m)
  let uh_re = uh_sub.raw_re()
  let uh_im = uh_sub.raw_im()
  let u_re = sv.u.raw_re()
  let u_im = sv.u.raw_im()
  for j = 0; j < m; j = j + 1 {
    let row_u = j * k
    for r = 0; r < rank_c; r = r + 1 {
      let dst = r * m + j
      uh_re.unsafe_set(dst, u_re.unsafe_get(row_u + r))
      uh_im.unsafe_set(dst, -u_im.unsafe_get(row_u + r))
    }
  }
  v_scaled.mat_mul(uh_sub)
}

///|
/// Complex minimum-norm least-squares solution `min_x ||A x - b||_2` via `svd_complex`.
pub fn lstsq_complex(
  a : @matrix.ComplexMatrix,
  b : Array[@complex.Complex],
  rcond~ : Double = 1.0e-12,
) -> Array[@complex.Complex] raise @numeric.NumericError {
  if a.rows() != b.length() {
    raise @numeric.InvalidDimension("lstsq_complex: dimension mismatch")
  }
  let sv = svd_complex(a)
  let k = sv.s.length()
  let s_max = if k > 0 { sv.s[0] } else { 0.0 }
  let cutoff = rcond * s_max
  let uh_b = sv.u.adjoint().mat_vec(b)
  let scaled = Array::make(k, @complex.Complex::zero())
  for r = 0; r < k; r = r + 1 {
    if sv.s[r] > cutoff && sv.s[r] > 0.0 {
      scaled[r] = uh_b[r].scale(1.0 / sv.s[r])
    }
  }
  sv.vh.adjoint().mat_vec(scaled)
}
