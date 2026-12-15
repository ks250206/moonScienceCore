///|
/// Real Schur decomposition `A = Z * T * Z^T` where `Z` is orthogonal
/// and `T` is quasi-upper-triangular (1x1 real blocks and canonical 2x2 complex blocks).
pub struct SchurResult {
  t : @matrix.Matrix
  z : @matrix.Matrix
  eigenvalues : Array[@complex.Complex]
}

///|
/// General (possibly non-symmetric) eigendecomposition result:
/// `A * v_k = eigenvalues[k] * v_k` where `eigenvectors[k]` is the unit-norm
/// complex right eigenvector corresponding to `eigenvalues[k]`.
pub struct EigResult {
  eigenvalues : Array[@complex.Complex]
  eigenvectors : Array[Array[@complex.Complex]]
}

///|
/// LAPACK `dlanv2`-style orthogonal similarity transformation for a 2x2 real block
/// `[[a, b], [c, d]]`.
/// - If eigenvalues are real, triangularizes the block so `c' == 0`.
/// - If eigenvalues are complex conjugate, canonicalizes so `a' == d'` and `b' * c' < 0`.
/// Returns `(cs, sn)` for Givens rotation `G = [[cs, -sn], [sn, cs]]` applied as `G^T * M * G`.
fn canonicalize_2x2_givens(
  a : Double,
  b : Double,
  c : Double,
  d : Double,
) -> (Double, Double) {
  if c == 0.0 {
    return (1.0, 0.0)
  }
  if b == 0.0 {
    // Swap rows/cols via 90-degree rotation so c' = 0
    return (0.0, 1.0)
  }
  let diff = a - d
  let disc = 0.25 * diff * diff + b * c
  if disc >= 0.0 {
    let tr = 0.5 * (a + d)
    let sd = disc.sqrt()
    let lam = if diff >= 0.0 { tr + sd } else { tr - sd }
    let r1x = -b
    let r1y = a - lam
    let r2x = d - lam
    let r2y = -c
    let n1 = @math.hypot(r1x, r1y)
    let n2 = @math.hypot(r2x, r2y)
    if n1 >= n2 && n1 > 0.0 {
      (r1x / n1, r1y / n1)
    } else if n2 > 0.0 {
      (r2x / n2, r2y / n2)
    } else {
      (1.0, 0.0)
    }
  } else {
    if diff.abs() <= 1.0e-15 * (a.abs() + d.abs() + b.abs() + c.abs()) {
      return (1.0, 0.0)
    }
    let two_theta = @math.atan2(-(a - d), b + c)
    let theta = 0.5 * two_theta
    (@math.cos(theta), @math.sin(theta))
  }
}

///|
/// Apply Givens similarity `H <- G^T * H * G` and `Z^T <- G^T * Z^T` on indices `(p, p + 1)`
/// where `G = [[cs, -sn], [sn, cs]]`. `zt` stores `Z^T` row-major so updating Z streams contiguously.
fn apply_givens_similarity_zt(
  h_raw : FixedArray[Double],
  zt : FixedArray[Double],
  n : Int32,
  p : Int32,
  cs : Double,
  sn : Double,
) -> Unit {
  // Left apply G^T to rows (p, p+1) of H (contiguous)
  apply_givens_rows(h_raw, p, p + 1, n, cs, sn)
  // Right apply G to cols (p, p+1) of H
  for i = 0; i < n; i = i + 1 {
    let ri = i * n + p
    let hp = h_raw.unsafe_get(ri)
    let hq = h_raw.unsafe_get(ri + 1)
    h_raw.unsafe_set(ri, cs * hp + sn * hq)
    h_raw.unsafe_set(ri + 1, -sn * hp + cs * hq)
  }
  // Right apply G to Z == left apply G^T to rows (p, p+1) of Z^T (contiguous)
  apply_givens_rows(zt, p, p + 1, n, cs, sn)
}

///|
/// Compute the canonical Real Schur decomposition `A = Z * T * Z^T` of a real square matrix.
/// `Z` is orthogonal (`Z^T * Z = I`) and `T` is upper quasi-triangular with 1x1 real blocks
/// and canonical 2x2 complex-conjugate blocks (`t11 == t22`, `t12 * t21 < 0`).
/// Stores `Z^T` row-major throughout reduction and QR sweeps for unit-stride cache access.
pub fn schur(
  a : @matrix.Matrix,
  max_iter~ : Int32 = 1000,
) -> SchurResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("schur: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return { t: a.copy(), z: @matrix.Matrix::zeros(0, 0), eigenvalues: [], }
  }
  if n == 1 {
    return {
      t: a.copy(),
      z: @matrix.Matrix::identity(1),
      eigenvalues: [@complex.Complex::from_real(a.unsafe_get(0, 0))],
    }
  }
  let h = a.copy()
  let h_raw = h.raw_data()
  // Store Z^T row-major: row j of zt is column j of Z
  let zt = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    zt.unsafe_set(i * n + i, 1.0)
  }
  let v = FixedArray::make(n, 0.0)
  let w_buf = FixedArray::make(n, 0.0)
  // Step 1: Householder reduction to upper Hessenberg form, accumulating Z^T in row-major order
  for k = 0; k < n - 2; k = k + 1 {
    let m = n - k - 1
    let mut norm_sq = 0.0
    for i = 0; i < m; i = i + 1 {
      let val = h_raw.unsafe_get((k + 1 + i) * n + k)
      norm_sq += val * val
    }
    let norm = norm_sq.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0 = h_raw.unsafe_get((k + 1) * n + k)
    let sgn = if x0 >= 0.0 { 1.0 } else { -1.0 }
    let u0 = x0 + sgn * norm
    v.unsafe_set(0, 1.0)
    let mut v_sq = 1.0
    for i = 1; i < m; i = i + 1 {
      let vi = h_raw.unsafe_get((k + 1 + i) * n + k) / u0
      v.unsafe_set(i, vi)
      v_sq += vi * vi
    }
    let beta = 2.0 / v_sq
    // Row-major left apply to H[k+1:, k:]
    for j = k; j < n; j = j + 1 {
      w_buf.unsafe_set(j, 0.0)
    }
    for i = 0; i < m; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + 1 + i) * n
      for j = k; j < n; j = j + 1 {
        w_buf.unsafe_set(j, w_buf.unsafe_get(j) + vi * h_raw.unsafe_get(ri + j))
      }
    }
    for j = k; j < n; j = j + 1 {
      w_buf.unsafe_set(j, w_buf.unsafe_get(j) * beta)
    }
    for i = 0; i < m; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + 1 + i) * n
      for j = k; j < n; j = j + 1 {
        h_raw.unsafe_set(
          ri + j,
          h_raw.unsafe_get(ri + j) - vi * w_buf.unsafe_get(j),
        )
      }
    }
    // Right apply to H[:, k+1:] (row-major)
    for i = 0; i < n; i = i + 1 {
      let ri = i * n + k + 1
      let mut dot = 0.0
      for j = 0; j < m; j = j + 1 {
        dot += h_raw.unsafe_get(ri + j) * v.unsafe_get(j)
      }
      let sc = beta * dot
      if sc != 0.0 {
        for j = 0; j < m; j = j + 1 {
          h_raw.unsafe_set(
            ri + j,
            h_raw.unsafe_get(ri + j) - sc * v.unsafe_get(j),
          )
        }
      }
    }
    // Right apply to Z[:, k+1:] == Left apply to Z^T[k+1:, 0:n] (row-major)
    for j = 0; j < n; j = j + 1 {
      w_buf.unsafe_set(j, 0.0)
    }
    for i = 0; i < m; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + 1 + i) * n
      for j = 0; j < n; j = j + 1 {
        w_buf.unsafe_set(j, w_buf.unsafe_get(j) + vi * zt.unsafe_get(ri + j))
      }
    }
    for j = 0; j < n; j = j + 1 {
      w_buf.unsafe_set(j, w_buf.unsafe_get(j) * beta)
    }
    for i = 0; i < m; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + 1 + i) * n
      for j = 0; j < n; j = j + 1 {
        zt.unsafe_set(ri + j, zt.unsafe_get(ri + j) - vi * w_buf.unsafe_get(j))
      }
    }
    for i = k + 2; i < n; i = i + 1 {
      h_raw.unsafe_set(i * n + k, 0.0)
    }
  }
  // Step 2: Francis double-shift QR with full Z^T row-major accumulation
  let h_norm = h.frobenius_norm()
  let h_tiny = @cmp.maximum(@numeric.EPSILON * h_norm, 1.0e-300)
  let mut nn = n - 1
  let mut iter = 0
  let mut total_iter = 0
  while nn >= 0 {
    total_iter += 1
    if total_iter > max_iter * n {
      raise @numeric.NonConvergence(
        "schur: Francis QR iteration did not converge",
      )
    }
    let mut l = nn
    while l > 0 {
      let s = h_raw.unsafe_get((l - 1) * n + (l - 1)).abs() +
        h_raw.unsafe_get(l * n + l).abs()
      let thresh = if s > 0.0 { @numeric.EPSILON * s } else { h_tiny }
      if h_raw.unsafe_get(l * n + (l - 1)).abs() <= thresh {
        h_raw.unsafe_set(l * n + (l - 1), 0.0)
        break
      }
      l -= 1
    }
    if l == nn {
      nn -= 1
      iter = 0
    } else if l == nn - 1 {
      let p = nn - 1
      let a11 = h_raw.unsafe_get(p * n + p)
      let a12 = h_raw.unsafe_get(p * n + nn)
      let a21 = h_raw.unsafe_get(nn * n + p)
      let a22 = h_raw.unsafe_get(nn * n + nn)
      let (cs, sn) = canonicalize_2x2_givens(a11, a12, a21, a22)
      apply_givens_similarity_zt(h_raw, zt, n, p, cs, sn)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      if disc >= 0.0 {
        h_raw.unsafe_set(nn * n + p, 0.0)
      }
      nn -= 2
      iter = 0
    } else {
      iter += 1
      let a11 = h_raw.unsafe_get((nn - 1) * n + (nn - 1))
      let a12 = h_raw.unsafe_get((nn - 1) * n + nn)
      let a21 = h_raw.unsafe_get(nn * n + (nn - 1))
      let a22 = h_raw.unsafe_get(nn * n + nn)
      let (s_shift, t_shift) = if iter % 10 == 0 {
        let w = h_raw.unsafe_get(nn * n + (nn - 1)).abs() +
          h_raw.unsafe_get((nn - 1) * n + (nn - 2)).abs()
        (1.5 * w, 0.5625 * w * w)
      } else {
        (a11 + a22, a11 * a22 - a12 * a21)
      }
      let h00 = h_raw.unsafe_get(l * n + l)
      let h01 = h_raw.unsafe_get(l * n + l + 1)
      let h10 = h_raw.unsafe_get((l + 1) * n + l)
      let h11 = h_raw.unsafe_get((l + 1) * n + l + 1)
      let h21 = h_raw.unsafe_get((l + 2) * n + l + 1)
      let mut x = h00 * h00 + h01 * h10 - s_shift * h00 + t_shift
      let mut y = h10 * (h00 + h11 - s_shift)
      let mut z = h10 * h21
      for k = l; k <= nn - 1; k = k + 1 {
        let last = k == nn - 1
        let col_start = if k > l { k - 1 } else { l }
        let row_end = @cmp.minimum(nn, k + 3)
        let rk0 = k * n
        let rk1 = rk0 + n
        if last {
          let ax = x.abs()
          let ay = y.abs()
          let sc0 = if ax > ay { ax } else { ay }
          if sc0 != 0.0 {
            let inv_sc0 = 1.0 / sc0
            let xs = x * inv_sc0
            let ys = y * inv_sc0
            let nrm = (xs * xs + ys * ys).sqrt()
            let sgn = if xs >= 0.0 { 1.0 } else { -1.0 }
            let u0 = xs + sgn * nrm
            let v1 = ys / u0
            let beta = 2.0 / (1.0 + v1 * v1)
            // Left apply to H rows (k, k+1), cols col_start..n-1
            for j = col_start; j < n; j = j + 1 {
              let h0 = h_raw.unsafe_get(rk0 + j)
              let h1 = h_raw.unsafe_get(rk1 + j)
              let sc = beta * (h0 + v1 * h1)
              h_raw.unsafe_set(rk0 + j, h0 - sc)
              h_raw.unsafe_set(rk1 + j, h1 - sc * v1)
            }
            // Right apply to H cols (k, k+1), rows 0..row_end
            for i = 0; i <= row_end; i = i + 1 {
              let ri = i * n + k
              let h0 = h_raw.unsafe_get(ri)
              let h1 = h_raw.unsafe_get(ri + 1)
              let sc = beta * (h0 + v1 * h1)
              h_raw.unsafe_set(ri, h0 - sc)
              h_raw.unsafe_set(ri + 1, h1 - sc * v1)
            }
            // Left apply to Z^T rows (k, k+1), all cols 0..n-1 (contiguous!)
            for j = 0; j < n; j = j + 1 {
              let z0 = zt.unsafe_get(rk0 + j)
              let z1 = zt.unsafe_get(rk1 + j)
              let sc = beta * (z0 + v1 * z1)
              zt.unsafe_set(rk0 + j, z0 - sc)
              zt.unsafe_set(rk1 + j, z1 - sc * v1)
            }
          }
        } else {
          let ax = x.abs()
          let ay = y.abs()
          let az = z.abs()
          let mut sc0 = if ax > ay { ax } else { ay }
          if az > sc0 {
            sc0 = az
          }
          if sc0 != 0.0 {
            let inv_sc0 = 1.0 / sc0
            let xs = x * inv_sc0
            let ys = y * inv_sc0
            let zs = z * inv_sc0
            let nrm = (xs * xs + ys * ys + zs * zs).sqrt()
            let sgn = if xs >= 0.0 { 1.0 } else { -1.0 }
            let u0 = xs + sgn * nrm
            let v1 = ys / u0
            let v2 = zs / u0
            let beta = 2.0 / (1.0 + v1 * v1 + v2 * v2)
            let rk2 = rk1 + n
            // Left apply to H rows (k, k+1, k+2), cols col_start..n-1
            for j = col_start; j < n; j = j + 1 {
              let h0 = h_raw.unsafe_get(rk0 + j)
              let h1 = h_raw.unsafe_get(rk1 + j)
              let h2 = h_raw.unsafe_get(rk2 + j)
              let sc = beta * (h0 + v1 * h1 + v2 * h2)
              h_raw.unsafe_set(rk0 + j, h0 - sc)
              h_raw.unsafe_set(rk1 + j, h1 - sc * v1)
              h_raw.unsafe_set(rk2 + j, h2 - sc * v2)
            }
            // Right apply to H cols (k, k+1, k+2), rows 0..row_end
            for i = 0; i <= row_end; i = i + 1 {
              let ri = i * n + k
              let h0 = h_raw.unsafe_get(ri)
              let h1 = h_raw.unsafe_get(ri + 1)
              let h2 = h_raw.unsafe_get(ri + 2)
              let sc = beta * (h0 + v1 * h1 + v2 * h2)
              h_raw.unsafe_set(ri, h0 - sc)
              h_raw.unsafe_set(ri + 1, h1 - sc * v1)
              h_raw.unsafe_set(ri + 2, h2 - sc * v2)
            }
            // Left apply to Z^T rows (k, k+1, k+2), all cols 0..n-1 (contiguous!)
            for j = 0; j < n; j = j + 1 {
              let z0 = zt.unsafe_get(rk0 + j)
              let z1 = zt.unsafe_get(rk1 + j)
              let z2 = zt.unsafe_get(rk2 + j)
              let sc = beta * (z0 + v1 * z1 + v2 * z2)
              zt.unsafe_set(rk0 + j, z0 - sc)
              zt.unsafe_set(rk1 + j, z1 - sc * v1)
              zt.unsafe_set(rk2 + j, z2 - sc * v2)
            }
          }
          x = h_raw.unsafe_get((k + 1) * n + k)
          y = h_raw.unsafe_get((k + 2) * n + k)
          z = if k + 3 <= nn { h_raw.unsafe_get((k + 3) * n + k) } else { 0.0 }
        }
      }
    }
  }
  // Clean strictly below subdiagonal
  for i = 2; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < i - 1; j = j + 1 {
      h_raw.unsafe_set(ri + j, 0.0)
    }
  }
  // 32x32 tiled transpose Z^T -> Z
  let z_mat = @matrix.Matrix::zeros(n, n)
  let z_raw = z_mat.raw_data()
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
          z_raw.unsafe_set(j * n + i, zt.unsafe_get(ri + j))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  // Extract eigenvalues in top-down block order
  let eigs : Array[@complex.Complex] = []
  let mut idx = 0
  while idx < n {
    let diag_s = h_raw.unsafe_get(idx * n + idx).abs() +
      (if idx + 1 < n {
        h_raw.unsafe_get((idx + 1) * n + idx + 1).abs()
      } else {
        0.0
      })
    let sub_thresh = @cmp.maximum(
      1.0e-13 * @cmp.maximum(diag_s, h_norm),
      1.0e-300,
    )
    if idx + 1 < n && h_raw.unsafe_get((idx + 1) * n + idx).abs() > sub_thresh {
      let a11 = h_raw.unsafe_get(idx * n + idx)
      let a12 = h_raw.unsafe_get(idx * n + idx + 1)
      let a21 = h_raw.unsafe_get((idx + 1) * n + idx)
      let a22 = h_raw.unsafe_get((idx + 1) * n + idx + 1)
      let tr = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      if disc < 0.0 {
        let sd = (-disc).sqrt()
        eigs.push(@complex.Complex::new(tr, sd))
        eigs.push(@complex.Complex::new(tr, -sd))
      } else {
        let sd = disc.sqrt()
        eigs.push(@complex.Complex::from_real(tr + sd))
        eigs.push(@complex.Complex::from_real(tr - sd))
      }
      idx += 2
    } else {
      if idx + 1 < n {
        h_raw.unsafe_set((idx + 1) * n + idx, 0.0)
      }
      eigs.push(@complex.Complex::from_real(h_raw.unsafe_get(idx * n + idx)))
      idx += 1
    }
  }
  { t: h, z: z_mat, eigenvalues: eigs, }
}

///|
/// Extract block start indices and sizes (1 or 2) from a Real Schur matrix `T`.
fn schur_blocks(t : @matrix.Matrix) -> Array[(Int32, Int32)] {
  let n = t.rows()
  let blocks : Array[(Int32, Int32)] = []
  let mut i = 0
  while i < n {
    if i + 1 < n && t.unsafe_get(i + 1, i).abs() > 0.0 {
      blocks.push((i, 2))
      i += 2
    } else {
      blocks.push((i, 1))
      i += 1
    }
  }
  blocks
}

///|
/// Unboxed 2x2 complex linear solve `M * x = rhs` where `m00 = a00 - (lr + i*li)`,
/// `m01 = a01` (real), `m10 = a10` (real), `m11 = a11 - (lr + i*li)`.
/// Returns `(x0r, x0i, x1r, x1i)` with zero heap allocation.
fn solve_2x2_complex_unboxed(
  m00r : Double,
  m00i : Double,
  m01 : Double,
  m10 : Double,
  m11r : Double,
  m11i : Double,
  r0r : Double,
  r0i : Double,
  r1r : Double,
  r1i : Double,
  smin : Double,
) -> (Double, Double, Double, Double) {
  // det = m00 * m11 - m01 * m10
  let mut dr = m00r * m11r - m00i * m11i - m01 * m10
  let mut di = m00r * m11i + m00i * m11r
  let smin2 = smin * smin
  if @math.hypot(dr, di) < smin2 {
    dr = smin2
    di = 0.0
  }
  // n0 = r0 * m11 - m01 * r1
  let n0r = r0r * m11r - r0i * m11i - m01 * r1r
  let n0i = r0r * m11i + r0i * m11r - m01 * r1i
  // n1 = m00 * r1 - r0 * m10
  let n1r = m00r * r1r - m00i * r1i - r0r * m10
  let n1i = m00r * r1i + m00i * r1r - r0i * m10
  let (x0r, x0i) = c_div(n0r, n0i, dr, di)
  let (x1r, x1i) = c_div(n1r, n1i, dr, di)
  (x0r, x0i, x1r, x1i)
}

///|
/// Compute general (possibly non-symmetric) eigenvalues and normalized complex
/// right eigenvectors `A * v_k = lambda_k * v_k` via Real Schur decomposition,
/// unboxed `(re, im)` back-substitution, and a single batched `Z * Y` GEMM.
pub fn eig(
  a : @matrix.Matrix,
  max_iter~ : Int32 = 1000,
) -> EigResult raise @numeric.NumericError {
  let dec = schur(a, max_iter~)
  let t = dec.t
  let z = dec.z
  let n = t.rows()
  if n == 0 {
    return { eigenvalues: [], eigenvectors: [], }
  }
  let t_raw = t.raw_data()
  let raw_tnorm = t.frobenius_norm()
  let t_norm = if raw_tnorm > 0.0 { raw_tnorm } else { 1.0 }
  let smin = @cmp.maximum(1.0e-15 * t_norm, 1.0e-300)
  let blocks = schur_blocks(t)
  let nb = blocks.length()
  // Compact real matrix Y (n x n): 1 column per real block, 2 columns (re, im) per complex block
  let y_mat = @matrix.Matrix::zeros(n, n)
  let y_raw = y_mat.raw_data()
  let yr = FixedArray::make(n, 0.0)
  let yi = FixedArray::make(n, 0.0)
  let eigenvalues : Array[@complex.Complex] = []
  let mut col = 0
  for b_idx = 0; b_idx < nb; b_idx = b_idx + 1 {
    let (start, sz) = blocks[b_idx]
    if sz == 1 {
      let lam = t_raw.unsafe_get(start * n + start)
      yr.unsafe_set(start, 1.0)
      for prev = b_idx - 1; prev >= 0; prev = prev - 1 {
        let (p0, psz) = blocks[prev]
        if psz == 1 {
          let rp = p0 * n
          let mut rhs = 0.0
          for m = p0 + 1; m <= start; m = m + 1 {
            rhs -= t_raw.unsafe_get(rp + m) * yr.unsafe_get(m)
          }
          let d = t_raw.unsafe_get(rp + p0) - lam
          let denom = if d.abs() < smin {
            if d >= 0.0 {
              smin
            } else {
              -smin
            }
          } else {
            d
          }
          yr.unsafe_set(p0, rhs / denom)
        } else {
          let rp0 = p0 * n
          let rp1 = rp0 + n
          let mut r0 = 0.0
          let mut r1 = 0.0
          for m = p0 + 2; m <= start; m = m + 1 {
            let ym = yr.unsafe_get(m)
            r0 -= t_raw.unsafe_get(rp0 + m) * ym
            r1 -= t_raw.unsafe_get(rp1 + m) * ym
          }
          let m00 = t_raw.unsafe_get(rp0 + p0) - lam
          let m01 = t_raw.unsafe_get(rp0 + p0 + 1)
          let m10 = t_raw.unsafe_get(rp1 + p0)
          let m11 = t_raw.unsafe_get(rp1 + p0 + 1) - lam
          let det = m00 * m11 - m01 * m10
          let denom = if det.abs() < smin * smin { smin * smin } else { det }
          yr.unsafe_set(p0, (r0 * m11 - m01 * r1) / denom)
          yr.unsafe_set(p0 + 1, (m00 * r1 - r0 * m10) / denom)
        }
      }
      for r = 0; r <= start; r = r + 1 {
        y_raw.unsafe_set(r * n + col, yr.unsafe_get(r))
      }
      eigenvalues.push(@complex.Complex::from_real(lam))
      col += 1
    } else {
      let rs0 = start * n
      let rs1 = rs0 + n
      let a11 = t_raw.unsafe_get(rs0 + start)
      let a12 = t_raw.unsafe_get(rs0 + start + 1)
      let a21 = t_raw.unsafe_get(rs1 + start)
      let a22 = t_raw.unsafe_get(rs1 + start + 1)
      let alpha = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      let beta = (if disc < 0.0 { -disc } else { 0.0 }).sqrt()
      if a12.abs() >= a21.abs() {
        yr.unsafe_set(start, a12)
        yi.unsafe_set(start, 0.0)
        yr.unsafe_set(start + 1, alpha - a11)
        yi.unsafe_set(start + 1, beta)
      } else {
        yr.unsafe_set(start, alpha - a22)
        yi.unsafe_set(start, beta)
        yr.unsafe_set(start + 1, a21)
        yi.unsafe_set(start + 1, 0.0)
      }
      // Unboxed complex back-substitution upward
      for prev = b_idx - 1; prev >= 0; prev = prev - 1 {
        let (p0, psz) = blocks[prev]
        if psz == 1 {
          let rp = p0 * n
          let mut rr = 0.0
          let mut ri = 0.0
          for m = p0 + 1; m <= start + 1; m = m + 1 {
            let tpm = t_raw.unsafe_get(rp + m)
            rr -= tpm * yr.unsafe_get(m)
            ri -= tpm * yi.unsafe_get(m)
          }
          let mut dr = t_raw.unsafe_get(rp + p0) - alpha
          let mut di = -beta
          if @math.hypot(dr, di) < smin {
            dr = smin
            di = 0.0
          }
          let (xr, xi) = c_div(rr, ri, dr, di)
          yr.unsafe_set(p0, xr)
          yi.unsafe_set(p0, xi)
        } else {
          let rp0 = p0 * n
          let rp1 = rp0 + n
          let mut r0r = 0.0
          let mut r0i = 0.0
          let mut r1r = 0.0
          let mut r1i = 0.0
          for m = p0 + 2; m <= start + 1; m = m + 1 {
            let t0m = t_raw.unsafe_get(rp0 + m)
            let t1m = t_raw.unsafe_get(rp1 + m)
            let ymr = yr.unsafe_get(m)
            let ymi = yi.unsafe_get(m)
            r0r -= t0m * ymr
            r0i -= t0m * ymi
            r1r -= t1m * ymr
            r1i -= t1m * ymi
          }
          let m00r = t_raw.unsafe_get(rp0 + p0) - alpha
          let m00i = -beta
          let m01 = t_raw.unsafe_get(rp0 + p0 + 1)
          let m10 = t_raw.unsafe_get(rp1 + p0)
          let m11r = t_raw.unsafe_get(rp1 + p0 + 1) - alpha
          let m11i = -beta
          let (x0r, x0i, x1r, x1i) = solve_2x2_complex_unboxed(
            m00r, m00i, m01, m10, m11r, m11i, r0r, r0i, r1r, r1i, smin,
          )
          yr.unsafe_set(p0, x0r)
          yi.unsafe_set(p0, x0i)
          yr.unsafe_set(p0 + 1, x1r)
          yi.unsafe_set(p0 + 1, x1i)
        }
      }
      for r = 0; r <= start + 1; r = r + 1 {
        let base = r * n + col
        y_raw.unsafe_set(base, yr.unsafe_get(r))
        y_raw.unsafe_set(base + 1, yi.unsafe_get(r))
      }
      let lam = @complex.Complex::new(alpha, beta)
      eigenvalues.push(lam)
      eigenvalues.push(lam.conj())
      col += 2
    }
  }
  // Single batched GEMM V = Z * Y
  let v_all = z.mat_mul(y_mat)
  let v_raw = v_all.raw_data()
  let eigenvectors : Array[Array[@complex.Complex]] = []
  let mut c_idx = 0
  for b_idx = 0; b_idx < nb; b_idx = b_idx + 1 {
    let (_, sz) = blocks[b_idx]
    if sz == 1 {
      let mut nsq = 0.0
      for i = 0; i < n; i = i + 1 {
        let vi = v_raw.unsafe_get(i * n + c_idx)
        nsq += vi * vi
      }
      let inv_n = if nsq > 0.0 { 1.0 / nsq.sqrt() } else { 1.0 }
      let v = Array::makei(n, fn(i) {
        @complex.Complex::from_real(v_raw.unsafe_get(i * n + c_idx) * inv_n)
      })
      eigenvectors.push(v)
      c_idx += 1
    } else {
      let mut nsq = 0.0
      for i = 0; i < n; i = i + 1 {
        let base = i * n + c_idx
        let vr = v_raw.unsafe_get(base)
        let vi = v_raw.unsafe_get(base + 1)
        nsq += vr * vr + vi * vi
      }
      let inv_n = if nsq > 0.0 { 1.0 / nsq.sqrt() } else { 1.0 }
      let v_pos = Array::makei(n, fn(i) {
        let base = i * n + c_idx
        @complex.Complex::new(
          v_raw.unsafe_get(base) * inv_n,
          v_raw.unsafe_get(base + 1) * inv_n,
        )
      })
      let v_neg = Array::makei(n, fn(i) { v_pos.unsafe_get(i).conj() })
      eigenvectors.push(v_pos)
      eigenvectors.push(v_neg)
      c_idx += 2
    }
  }
  { eigenvalues, eigenvectors, }
}

///|
/// Zero-allocation inline 2x2 linear solver with partial pivoting.
fn solve_2x2_inline(
  m00 : Double,
  m01 : Double,
  m10 : Double,
  m11 : Double,
  r0 : Double,
  r1 : Double,
) -> (Double, Double) raise @numeric.NumericError {
  if m10.abs() > m00.abs() {
    if m10.abs() <= 1.0e-30 {
      if r0.abs() <= 1.0e-30 && r1.abs() <= 1.0e-30 {
        return (0.0, 0.0)
      }
      raise @numeric.SingularMatrix("sqrtm: singular 2x2 Sylvester equation")
    }
    let f = m00 / m10
    let u11 = m01 - f * m11
    let y1 = r0 - f * r1
    if u11.abs() <= 1.0e-30 {
      if y1.abs() <= 1.0e-30 {
        return (r1 / m10, 0.0)
      }
      raise @numeric.SingularMatrix("sqrtm: singular 2x2 Sylvester equation")
    }
    let x1 = y1 / u11
    let x0 = (r1 - m11 * x1) / m10
    (x0, x1)
  } else {
    if m00.abs() <= 1.0e-30 {
      if r0.abs() <= 1.0e-30 && r1.abs() <= 1.0e-30 {
        return (0.0, 0.0)
      }
      raise @numeric.SingularMatrix("sqrtm: singular 2x2 Sylvester equation")
    }
    let f = m10 / m00
    let u11 = m11 - f * m01
    let y1 = r1 - f * r0
    if u11.abs() <= 1.0e-30 {
      if y1.abs() <= 1.0e-30 {
        return (r0 / m00, 0.0)
      }
      raise @numeric.SingularMatrix("sqrtm: singular 2x2 Sylvester equation")
    }
    let x1 = y1 / u11
    let x0 = (r0 - m01 * x1) / m00
    (x0, x1)
  }
}

///|
/// Zero-allocation inline 4x4 Gaussian elimination with partial pivoting on reused buffers
/// `k4` (length 16, row-major) and `r4` (length 4, overwritten with solution).
fn solve_4x4_inline(
  k4 : FixedArray[Double],
  r4 : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  for col = 0; col < 4; col = col + 1 {
    let mut piv = col
    let mut max_v = k4.unsafe_get(col * 4 + col).abs()
    for row = col + 1; row < 4; row = row + 1 {
      let v = k4.unsafe_get(row * 4 + col).abs()
      if v > max_v {
        max_v = v
        piv = row
      }
    }
    if max_v <= 1.0e-30 {
      raise @numeric.SingularMatrix("sqrtm: singular 4x4 Sylvester equation")
    }
    if piv != col {
      let r_c = col * 4
      let r_p = piv * 4
      for j = col; j < 4; j = j + 1 {
        let tmp = k4.unsafe_get(r_c + j)
        k4.unsafe_set(r_c + j, k4.unsafe_get(r_p + j))
        k4.unsafe_set(r_p + j, tmp)
      }
      let tr = r4.unsafe_get(col)
      r4.unsafe_set(col, r4.unsafe_get(piv))
      r4.unsafe_set(piv, tr)
    }
    let r_c = col * 4
    let inv_d = 1.0 / k4.unsafe_get(r_c + col)
    let rc_rhs = r4.unsafe_get(col)
    for row = col + 1; row < 4; row = row + 1 {
      let r_r = row * 4
      let factor = k4.unsafe_get(r_r + col) * inv_d
      if factor != 0.0 {
        for j = col + 1; j < 4; j = j + 1 {
          k4.unsafe_set(
            r_r + j,
            k4.unsafe_get(r_r + j) - factor * k4.unsafe_get(r_c + j),
          )
        }
        r4.unsafe_set(row, r4.unsafe_get(row) - factor * rc_rhs)
      }
    }
  }
  // Back-substitution in-place into r4
  for row = 3; row >= 0; row = row - 1 {
    let r_r = row * 4
    let mut s = r4.unsafe_get(row)
    for j = row + 1; j < 4; j = j + 1 {
      s -= k4.unsafe_get(r_r + j) * r4.unsafe_get(j)
    }
    r4.unsafe_set(row, s / k4.unsafe_get(r_r + row))
  }
}

///|
/// Principal real matrix square root `X` satisfying `X * X = A`,
/// computed via the Björck–Hammarling algorithm on the Real Schur decomposition
/// `A = Z * T * Z^T` with zero-allocation inline Sylvester solvers.
pub fn sqrtm(
  a : @matrix.Matrix,
  max_iter~ : Int32 = 1000,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("sqrtm: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return a.copy()
  }
  // Symmetric fast path: A = V * diag(w) * V^T => sqrt(A) = V * diag(sqrt(w)) * V^T
  let a_raw = a.raw_data()
  let mut max_a = 0.0
  let mut is_sym = true
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    let d_abs = a_raw.unsafe_get(ri + i).abs()
    if d_abs > max_a {
      max_a = d_abs
    }
    for j = i + 1; j < n; j = j + 1 {
      let aij = a_raw.unsafe_get(ri + j)
      let aji = a_raw.unsafe_get(j * n + i)
      let v_abs = aij.abs()
      if v_abs > max_a {
        max_a = v_abs
      }
      if (aij - aji).abs() > 1.0e-14 * (1.0 + max_a) {
        is_sym = false
        break
      }
    }
    if !is_sym {
      break
    }
  }
  if is_sym {
    let sym_dec = eigh(a)
    let w_vals = sym_dec.eigenvalues
    let v_raw = sym_dec.eigenvectors.raw_data()
    let tol_neg = -1.0e-12 *
      (if max_a > 0.0 { max_a * n.to_double().sqrt() } else { 1.0 })
    let vs = @matrix.Matrix::zeros(n, n)
    let vs_raw = vs.raw_data()
    for j = 0; j < n; j = j + 1 {
      let wj = w_vals[j]
      if wj < tol_neg {
        raise @numeric.InvalidInput(
          "sqrtm: negative real eigenvalue \{wj}; real principal square root does not exist",
        )
      }
      let sw = if wj <= 0.0 { 0.0 } else { wj.sqrt() }
      for i = 0; i < n; i = i + 1 {
        vs_raw.unsafe_set(i * n + j, v_raw.unsafe_get(i * n + j) * sw)
      }
    }
    return vs.mat_mul(sym_dec.eigenvectors.transpose())
  }
  let dec = schur(a, max_iter~)
  let t = dec.t
  let z = dec.z
  let t_raw = t.raw_data()
  let blocks = schur_blocks(t)
  let nb = blocks.length()
  let u = @matrix.Matrix::zeros(n, n)
  let u_raw = u.raw_data()
  let t_norm = t.frobenius_norm()
  // Step 1: Diagonal blocks of quasi-upper-triangular U such that U^2 = T
  for bi = 0; bi < nb; bi = bi + 1 {
    let (p, sz) = blocks[bi]
    if sz == 1 {
      let val = t_raw.unsafe_get(p * n + p)
      if val < -1.0e-12 * t_norm {
        raise @numeric.InvalidInput(
          "sqrtm: negative real eigenvalue \{val}; real principal square root does not exist",
        )
      }
      u_raw.unsafe_set(p * n + p, if val <= 0.0 { 0.0 } else { val.sqrt() })
    } else {
      let rp0 = p * n
      let rp1 = rp0 + n
      let a11 = t_raw.unsafe_get(rp0 + p)
      let a12 = t_raw.unsafe_get(rp0 + p + 1)
      let a21 = t_raw.unsafe_get(rp1 + p)
      let a22 = t_raw.unsafe_get(rp1 + p + 1)
      let alpha = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      let beta = (if disc < 0.0 { -disc } else { 0.0 }).sqrt()
      let r = @math.hypot(alpha, beta)
      let mu = (0.5 * (r + alpha)).sqrt()
      if mu <= 1.0e-15 {
        raise @numeric.InvalidInput("sqrtm: degenerate 2x2 Schur block")
      }
      let inv_2mu = 0.5 / mu
      u_raw.unsafe_set(rp0 + p, mu)
      u_raw.unsafe_set(rp1 + p + 1, mu)
      u_raw.unsafe_set(rp0 + p + 1, a12 * inv_2mu)
      u_raw.unsafe_set(rp1 + p, a21 * inv_2mu)
    }
  }
  // Step 2: Block superdiagonals U_ij via zero-alloc inline Sylvester solvers
  // U_ii * U_ij + U_ij * U_jj = T_ij - sum_{k=i0+si}^{j0-1} U[i, k] * U[k, j]
  let k4 = FixedArray::make(16, 0.0)
  let r4 = FixedArray::make(4, 0.0)
  for d = 1; d < nb; d = d + 1 {
    for bi = 0; bi + d < nb; bi = bi + 1 {
      let bj = bi + d
      let (i0, si) = blocks[bi]
      let (j0, sj) = blocks[bj]
      let k_start = i0 + si
      if si == 1 && sj == 1 {
        let ri = i0 * n
        let mut c00 = t_raw.unsafe_get(ri + j0)
        for m = k_start; m < j0; m = m + 1 {
          c00 -= u_raw.unsafe_get(ri + m) * u_raw.unsafe_get(m * n + j0)
        }
        let denom = u_raw.unsafe_get(ri + i0) + u_raw.unsafe_get(j0 * n + j0)
        if denom.abs() <= 1.0e-30 {
          if c00.abs() <= 1.0e-30 {
            u_raw.unsafe_set(ri + j0, 0.0)
          } else {
            raise @numeric.SingularMatrix("sqrtm: singular Sylvester equation")
          }
        } else {
          u_raw.unsafe_set(ri + j0, c00 / denom)
        }
      } else if si == 2 && sj == 1 {
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let mut c0 = t_raw.unsafe_get(ri0 + j0)
        let mut c1 = t_raw.unsafe_get(ri1 + j0)
        for m = k_start; m < j0; m = m + 1 {
          let umj = u_raw.unsafe_get(m * n + j0)
          c0 -= u_raw.unsafe_get(ri0 + m) * umj
          c1 -= u_raw.unsafe_get(ri1 + m) * umj
        }
        let b00 = u_raw.unsafe_get(j0 * n + j0)
        let (x0, x1) = solve_2x2_inline(
          u_raw.unsafe_get(ri0 + i0) + b00,
          u_raw.unsafe_get(ri0 + i0 + 1),
          u_raw.unsafe_get(ri1 + i0),
          u_raw.unsafe_get(ri1 + i0 + 1) + b00,
          c0,
          c1,
        )
        u_raw.unsafe_set(ri0 + j0, x0)
        u_raw.unsafe_set(ri1 + j0, x1)
      } else if si == 1 && sj == 2 {
        let ri = i0 * n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let mut c0 = t_raw.unsafe_get(ri + j0)
        let mut c1 = t_raw.unsafe_get(ri + j0 + 1)
        for m = k_start; m < j0; m = m + 1 {
          let uim = u_raw.unsafe_get(ri + m)
          let rm = m * n + j0
          c0 -= uim * u_raw.unsafe_get(rm)
          c1 -= uim * u_raw.unsafe_get(rm + 1)
        }
        let a00 = u_raw.unsafe_get(ri + i0)
        let (x0, x1) = solve_2x2_inline(
          a00 + u_raw.unsafe_get(rj0 + j0),
          u_raw.unsafe_get(rj1 + j0),
          u_raw.unsafe_get(rj0 + j0 + 1),
          a00 + u_raw.unsafe_get(rj1 + j0 + 1),
          c0,
          c1,
        )
        u_raw.unsafe_set(ri + j0, x0)
        u_raw.unsafe_set(ri + j0 + 1, x1)
      } else {
        // si == 2 && sj == 2: inline 4x4 Kronecker system
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let mut c00 = t_raw.unsafe_get(ri0 + j0)
        let mut c10 = t_raw.unsafe_get(ri1 + j0)
        let mut c01 = t_raw.unsafe_get(ri0 + j0 + 1)
        let mut c11 = t_raw.unsafe_get(ri1 + j0 + 1)
        for m = k_start; m < j0; m = m + 1 {
          let u0m = u_raw.unsafe_get(ri0 + m)
          let u1m = u_raw.unsafe_get(ri1 + m)
          let rm = m * n + j0
          let um0 = u_raw.unsafe_get(rm)
          let um1 = u_raw.unsafe_get(rm + 1)
          c00 -= u0m * um0
          c10 -= u1m * um0
          c01 -= u0m * um1
          c11 -= u1m * um1
        }
        let a00 = u_raw.unsafe_get(ri0 + i0)
        let a01 = u_raw.unsafe_get(ri0 + i0 + 1)
        let a10 = u_raw.unsafe_get(ri1 + i0)
        let a11 = u_raw.unsafe_get(ri1 + i0 + 1)
        let b00 = u_raw.unsafe_get(rj0 + j0)
        let b01 = u_raw.unsafe_get(rj0 + j0 + 1)
        let b10 = u_raw.unsafe_get(rj1 + j0)
        let b11 = u_raw.unsafe_get(rj1 + j0 + 1)
        // K = I_2 (x) A + B^T (x) I_2 for x = [X00, X10, X01, X11]
        k4.unsafe_set(0, a00 + b00)
        k4.unsafe_set(1, a01)
        k4.unsafe_set(2, b10)
        k4.unsafe_set(3, 0.0)
        k4.unsafe_set(4, a10)
        k4.unsafe_set(5, a11 + b00)
        k4.unsafe_set(6, 0.0)
        k4.unsafe_set(7, b10)
        k4.unsafe_set(8, b01)
        k4.unsafe_set(9, 0.0)
        k4.unsafe_set(10, a00 + b11)
        k4.unsafe_set(11, a01)
        k4.unsafe_set(12, 0.0)
        k4.unsafe_set(13, b01)
        k4.unsafe_set(14, a10)
        k4.unsafe_set(15, a11 + b11)
        r4.unsafe_set(0, c00)
        r4.unsafe_set(1, c10)
        r4.unsafe_set(2, c01)
        r4.unsafe_set(3, c11)
        solve_4x4_inline(k4, r4)
        u_raw.unsafe_set(ri0 + j0, r4.unsafe_get(0))
        u_raw.unsafe_set(ri1 + j0, r4.unsafe_get(1))
        u_raw.unsafe_set(ri0 + j0 + 1, r4.unsafe_get(2))
        u_raw.unsafe_set(ri1 + j0 + 1, r4.unsafe_get(3))
      }
    }
  }
  // Step 3: X = Z * U * Z^T
  z.mat_mul(u).mat_mul(z.transpose())
}
