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
    // Real eigenvalues: choose Givens rotation G so lower-left entry of G^T M G is 0.
    // Let lambda be the eigenvalue closer to d (or larger magnitude), compute real eigenvector (cs, sn).
    let tr = 0.5 * (a + d)
    let sd = disc.sqrt()
    let lam = if diff >= 0.0 { tr + sd } else { tr - sd }
    // (a - lam) * u + b * v = 0  or  c * u + (d - lam) * v = 0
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
    // Complex conjugate eigenvalues: make diagonal entries equal (a' == d').
    // Under G^T M G with G = [[cs, -sn], [sn, cs]]:
    // a' - d' = (a - d) * cos(2*theta) + (b + c) * sin(2*theta) = 0
    if diff.abs() <= 1.0e-15 * (a.abs() + d.abs() + b.abs() + c.abs()) {
      return (1.0, 0.0)
    }
    let two_theta = @math.atan2(-(a - d), b + c)
    let theta = 0.5 * two_theta
    (@math.cos(theta), @math.sin(theta))
  }
}

///|
/// Apply Givens similarity `H <- G^T * H * G` and `Z <- Z * G` on indices `(p, p + 1)`
/// where `G = [[cs, -sn], [sn, cs]]`.
fn apply_givens_similarity(
  h : @matrix.Matrix,
  z : @matrix.Matrix,
  p : Int,
  cs : Double,
  sn : Double,
) -> Unit {
  let n = h.rows()
  // Left apply G^T to rows (p, p+1), all columns 0..n-1
  for j = 0; j < n; j = j + 1 {
    let hp = h.unsafe_get(p, j)
    let hq = h.unsafe_get(p + 1, j)
    h.unsafe_set(p, j, cs * hp + sn * hq)
    h.unsafe_set(p + 1, j, -sn * hp + cs * hq)
  }
  // Right apply G to cols (p, p+1), all rows 0..n-1
  for i = 0; i < n; i = i + 1 {
    let hp = h.unsafe_get(i, p)
    let hq = h.unsafe_get(i, p + 1)
    h.unsafe_set(i, p, cs * hp + sn * hq)
    h.unsafe_set(i, p + 1, -sn * hp + cs * hq)
  }
  // Right apply G to Z cols (p, p+1), all rows 0..n-1
  for i = 0; i < n; i = i + 1 {
    let zp = z.unsafe_get(i, p)
    let zq = z.unsafe_get(i, p + 1)
    z.unsafe_set(i, p, cs * zp + sn * zq)
    z.unsafe_set(i, p + 1, -sn * zp + cs * zq)
  }
}

///|
/// Compute the canonical Real Schur decomposition `A = Z * T * Z^T` of a real square matrix.
/// `Z` is orthogonal (`Z^T * Z = I`) and `T` is upper quasi-triangular with 1x1 real blocks
/// and canonical 2x2 complex-conjugate blocks (`t11 == t22`, `t12 * t21 < 0`).
pub fn schur(
  a : @matrix.Matrix,
  max_iter? : Int = 1000,
) -> SchurResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("schur: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return { t: a.copy(), z: @matrix.Matrix::zeros(0, 0), eigenvalues: [] }
  }
  if n == 1 {
    return {
      t: a.copy(),
      z: @matrix.Matrix::identity(1),
      eigenvalues: [@complex.Complex::from_real(a.unsafe_get(0, 0))],
    }
  }
  let h = a.copy()
  let z_mat = @matrix.Matrix::identity(n)
  // Step 1: Householder reduction to upper Hessenberg form, accumulating Z
  for k = 0; k < n - 2; k = k + 1 {
    let m = n - k - 1
    let mut norm_sq = 0.0
    for i = 0; i < m; i = i + 1 {
      let val = h.unsafe_get(k + 1 + i, k)
      norm_sq += val * val
    }
    let norm = norm_sq.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0 = h.unsafe_get(k + 1, k)
    let sgn = if x0 >= 0.0 { 1.0 } else { -1.0 }
    let u0 = x0 + sgn * norm
    let v = Array::make(m, 0.0)
    v[0] = 1.0
    let mut v_sq = 1.0
    for i = 1; i < m; i = i + 1 {
      let vi = h.unsafe_get(k + 1 + i, k) / u0
      v[i] = vi
      v_sq += vi * vi
    }
    let beta = 2.0 / v_sq
    // Left apply to H[k+1:, k:]
    for j = k; j < n; j = j + 1 {
      let mut dot = 0.0
      for i = 0; i < m; i = i + 1 {
        dot += v[i] * h.unsafe_get(k + 1 + i, j)
      }
      let sc = beta * dot
      for i = 0; i < m; i = i + 1 {
        h.unsafe_set(k + 1 + i, j, h.unsafe_get(k + 1 + i, j) - sc * v[i])
      }
    }
    // Right apply to H[:, k+1:]
    for i = 0; i < n; i = i + 1 {
      let mut dot = 0.0
      for j = 0; j < m; j = j + 1 {
        dot += h.unsafe_get(i, k + 1 + j) * v[j]
      }
      let sc = beta * dot
      for j = 0; j < m; j = j + 1 {
        h.unsafe_set(i, k + 1 + j, h.unsafe_get(i, k + 1 + j) - sc * v[j])
      }
    }
    // Right apply to Z[:, k+1:]
    for i = 0; i < n; i = i + 1 {
      let mut dot = 0.0
      for j = 0; j < m; j = j + 1 {
        dot += z_mat.unsafe_get(i, k + 1 + j) * v[j]
      }
      let sc = beta * dot
      for j = 0; j < m; j = j + 1 {
        z_mat.unsafe_set(
          i,
          k + 1 + j,
          z_mat.unsafe_get(i, k + 1 + j) - sc * v[j],
        )
      }
    }
    for i = k + 2; i < n; i = i + 1 {
      h.unsafe_set(i, k, 0.0)
    }
  }
  // Step 2: Francis double-shift QR with full Z accumulation
  let h_norm = h.frobenius_norm()
  let h_tiny = @cmp.maximum(@numeric.EPSILON * h_norm, 1.0e-300)
  let mut nn = n - 1
  let mut iter = 0
  let mut total_iter = 0
  while nn >= 0 {
    total_iter += 1
    if total_iter > max_iter * n {
      raise @numeric.NonConvergence("schur: Francis QR iteration did not converge")
    }
    let mut l = nn
    while l > 0 {
      let s = h.unsafe_get(l - 1, l - 1).abs() + h.unsafe_get(l, l).abs()
      let thresh = if s > 0.0 { @numeric.EPSILON * s } else { h_tiny }
      if h.unsafe_get(l, l - 1).abs() <= thresh {
        h.unsafe_set(l, l - 1, 0.0)
        break
      }
      l -= 1
    }
    if l == nn {
      nn -= 1
      iter = 0
    } else if l == nn - 1 {
      // Canonicalize 2x2 block at (nn - 1, nn)
      let p = nn - 1
      let a11 = h.unsafe_get(p, p)
      let a12 = h.unsafe_get(p, nn)
      let a21 = h.unsafe_get(nn, p)
      let a22 = h.unsafe_get(nn, nn)
      let (cs, sn) = canonicalize_2x2_givens(a11, a12, a21, a22)
      apply_givens_similarity(h, z_mat, p, cs, sn)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      if disc >= 0.0 {
        h.unsafe_set(nn, p, 0.0)
      }
      nn -= 2
      iter = 0
    } else {
      iter += 1
      let a11 = h.unsafe_get(nn - 1, nn - 1)
      let a12 = h.unsafe_get(nn - 1, nn)
      let a21 = h.unsafe_get(nn, nn - 1)
      let a22 = h.unsafe_get(nn, nn)
      let (s_shift, t_shift) = if iter % 10 == 0 {
        let w = h.unsafe_get(nn, nn - 1).abs() +
          h.unsafe_get(nn - 1, nn - 2).abs()
        (1.5 * w, 0.5625 * w * w)
      } else {
        (a11 + a22, a11 * a22 - a12 * a21)
      }
      let h00 = h.unsafe_get(l, l)
      let h01 = h.unsafe_get(l, l + 1)
      let h10 = h.unsafe_get(l + 1, l)
      let h11 = h.unsafe_get(l + 1, l + 1)
      let h21 = h.unsafe_get(l + 2, l + 1)
      let mut x = h00 * h00 + h01 * h10 - s_shift * h00 + t_shift
      let mut y = h10 * (h00 + h11 - s_shift)
      let mut z = h10 * h21
      for k = l; k <= nn - 1; k = k + 1 {
        let last = k == nn - 1
        let (v0, v1, v2, beta) = if last {
          let nrm = @math.hypot(x, y)
          if nrm == 0.0 {
            (0.0, 0.0, 0.0, 0.0)
          } else {
            let sgn = if x >= 0.0 { 1.0 } else { -1.0 }
            let u0 = x + sgn * nrm
            let r1 = y / u0
            (1.0, r1, 0.0, 2.0 / (1.0 + r1 * r1))
          }
        } else {
          let nrm = @math.hypot(@math.hypot(x, y), z)
          if nrm == 0.0 {
            (0.0, 0.0, 0.0, 0.0)
          } else {
            let sgn = if x >= 0.0 { 1.0 } else { -1.0 }
            let u0 = x + sgn * nrm
            let r1 = y / u0
            let r2 = z / u0
            (1.0, r1, r2, 2.0 / (1.0 + r1 * r1 + r2 * r2))
          }
        }
        if beta != 0.0 {
          let col_start = if k > l { k - 1 } else { l }
          // Left apply across ALL columns col_start..n-1 so upper Schur entries remain consistent
          for j = col_start; j < n; j = j + 1 {
            let mut dot = v0 * h.unsafe_get(k, j) + v1 * h.unsafe_get(k + 1, j)
            if !last {
              dot += v2 * h.unsafe_get(k + 2, j)
            }
            let sc = beta * dot
            h.unsafe_set(k, j, h.unsafe_get(k, j) - sc * v0)
            h.unsafe_set(k + 1, j, h.unsafe_get(k + 1, j) - sc * v1)
            if !last {
              h.unsafe_set(k + 2, j, h.unsafe_get(k + 2, j) - sc * v2)
            }
          }
          // Right apply across ALL rows 0..row_end
          let row_end = @cmp.minimum(nn, k + 3)
          for i = 0; i <= row_end; i = i + 1 {
            let mut dot = v0 * h.unsafe_get(i, k) + v1 * h.unsafe_get(i, k + 1)
            if !last {
              dot += v2 * h.unsafe_get(i, k + 2)
            }
            let sc = beta * dot
            h.unsafe_set(i, k, h.unsafe_get(i, k) - sc * v0)
            h.unsafe_set(i, k + 1, h.unsafe_get(i, k + 1) - sc * v1)
            if !last {
              h.unsafe_set(i, k + 2, h.unsafe_get(i, k + 2) - sc * v2)
            }
          }
          // Right apply to Z across all rows 0..n-1
          for i = 0; i < n; i = i + 1 {
            let mut dot = v0 * z_mat.unsafe_get(i, k) +
              v1 * z_mat.unsafe_get(i, k + 1)
            if !last {
              dot += v2 * z_mat.unsafe_get(i, k + 2)
            }
            let sc = beta * dot
            z_mat.unsafe_set(i, k, z_mat.unsafe_get(i, k) - sc * v0)
            z_mat.unsafe_set(i, k + 1, z_mat.unsafe_get(i, k + 1) - sc * v1)
            if !last {
              z_mat.unsafe_set(i, k + 2, z_mat.unsafe_get(i, k + 2) - sc * v2)
            }
          }
        }
        if k < nn - 1 {
          x = h.unsafe_get(k + 1, k)
          y = h.unsafe_get(k + 2, k)
          z = if k + 3 <= nn { h.unsafe_get(k + 3, k) } else { 0.0 }
        }
      }
    }
  }
  // Clean strictly below subdiagonal and extract eigenvalues in top-down block order
  for i = 2; i < n; i = i + 1 {
    for j = 0; j < i - 1; j = j + 1 {
      h.unsafe_set(i, j, 0.0)
    }
  }
  let eigs : Array[@complex.Complex] = []
  let mut idx = 0
  while idx < n {
    let diag_s = h.unsafe_get(idx, idx).abs() +
      (if idx + 1 < n { h.unsafe_get(idx + 1, idx + 1).abs() } else { 0.0 })
    let sub_thresh = @cmp.maximum(1.0e-13 * @cmp.maximum(diag_s, h_norm), 1.0e-300)
    if idx + 1 < n && h.unsafe_get(idx + 1, idx).abs() > sub_thresh {
      let a11 = h.unsafe_get(idx, idx)
      let a12 = h.unsafe_get(idx, idx + 1)
      let a21 = h.unsafe_get(idx + 1, idx)
      let a22 = h.unsafe_get(idx + 1, idx + 1)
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
        h.unsafe_set(idx + 1, idx, 0.0)
      }
      eigs.push(@complex.Complex::from_real(h.unsafe_get(idx, idx)))
      idx += 1
    }
  }
  { t: h, z: z_mat, eigenvalues: eigs }
}

///|
/// Extract block start indices and sizes (1 or 2) from a Real Schur matrix `T`.
fn schur_blocks(t : @matrix.Matrix) -> Array[(Int, Int)] {
  let n = t.rows()
  let blocks : Array[(Int, Int)] = []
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
/// Solve 2x2 complex linear system `M * x = rhs` where `M` is `[[m00, m01], [m10, m11]]`.
fn solve_2x2_complex(
  m00 : @complex.Complex,
  m01 : @complex.Complex,
  m10 : @complex.Complex,
  m11 : @complex.Complex,
  r0 : @complex.Complex,
  r1 : @complex.Complex,
  scale : Double,
) -> (@complex.Complex, @complex.Complex) {
  let det = m00 * m11 - m01 * m10
  let smin = @cmp.maximum(1.0e-15 * scale, 1.0e-300)
  let denom = if det.norm() < smin * smin {
    @complex.Complex::new(smin * smin, 0.0)
  } else {
    det
  }
  let x0 = (r0 * m11 - m01 * r1) / denom
  let x1 = (m00 * r1 - r0 * m10) / denom
  (x0, x1)
}

///|
/// Compute general (possibly non-symmetric) eigenvalues and normalized complex
/// right eigenvectors `A * v_k = lambda_k * v_k` via Real Schur decomposition
/// and quasi-triangular back-substitution (LAPACK `dgeev`/`dtrevc` approach).
pub fn eig(
  a : @matrix.Matrix,
  max_iter? : Int = 1000,
) -> EigResult raise @numeric.NumericError {
  let dec = schur(a, max_iter~)
  let t = dec.t
  let z = dec.z
  let n = t.rows()
  if n == 0 {
    return { eigenvalues: [], eigenvectors: [] }
  }
  let raw_tnorm = t.frobenius_norm()
  let t_norm = if raw_tnorm > 0.0 { raw_tnorm } else { 1.0 }
  let smin = @cmp.maximum(1.0e-15 * t_norm, 1.0e-300)
  let blocks = schur_blocks(t)
  let eigenvalues : Array[@complex.Complex] = []
  let eigenvectors : Array[Array[@complex.Complex]] = []
  for b_idx = 0; b_idx < blocks.length(); b_idx = b_idx + 1 {
    let (start, sz) = blocks[b_idx]
    if sz == 1 {
      let lam = t.unsafe_get(start, start)
      let y = Array::make(n, 0.0)
      y[start] = 1.0
      // Back-substitute over blocks above b_idx
      for prev = b_idx - 1; prev >= 0; prev = prev - 1 {
        let (p0, psz) = blocks[prev]
        if psz == 1 {
          let mut rhs = 0.0
          for m = p0 + 1; m <= start; m = m + 1 {
            rhs -= t.unsafe_get(p0, m) * y[m]
          }
          let d = t.unsafe_get(p0, p0) - lam
          let denom = if d.abs() < smin {
            if d >= 0.0 { smin } else { -smin }
          } else {
            d
          }
          y[p0] = rhs / denom
        } else {
          let mut r0 = 0.0
          let mut r1 = 0.0
          for m = p0 + 2; m <= start; m = m + 1 {
            r0 -= t.unsafe_get(p0, m) * y[m]
            r1 -= t.unsafe_get(p0 + 1, m) * y[m]
          }
          let m00 = t.unsafe_get(p0, p0) - lam
          let m01 = t.unsafe_get(p0, p0 + 1)
          let m10 = t.unsafe_get(p0 + 1, p0)
          let m11 = t.unsafe_get(p0 + 1, p0 + 1) - lam
          let det = m00 * m11 - m01 * m10
          let denom = if det.abs() < smin * smin { smin * smin } else { det }
          y[p0] = (r0 * m11 - m01 * r1) / denom
          y[p0 + 1] = (m00 * r1 - r0 * m10) / denom
        }
      }
      // Back-transform v = Z * y and normalize
      let v_real = z.mat_vec(y)
      let mut nsq = 0.0
      for vi in v_real {
        nsq += vi * vi
      }
      let inv_n = if nsq > 0.0 { 1.0 / nsq.sqrt() } else { 1.0 }
      let v = Array::makei(n, fn(i) {
        @complex.Complex::from_real(v_real[i] * inv_n)
      })
      eigenvalues.push(@complex.Complex::from_real(lam))
      eigenvectors.push(v)
    } else {
      // 2x2 complex conjugate block
      let a11 = t.unsafe_get(start, start)
      let a12 = t.unsafe_get(start, start + 1)
      let a21 = t.unsafe_get(start + 1, start)
      let a22 = t.unsafe_get(start + 1, start + 1)
      let alpha = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      let beta = (if disc < 0.0 { -disc } else { 0.0 }).sqrt()
      let lam = @complex.Complex::new(alpha, beta)
      let y = Array::make(n, @complex.Complex::zero())
      // Eigenvector of 2x2 block: (a11 - lam)*y0 + a12*y1 = 0
      if a12.abs() >= a21.abs() {
        y[start] = @complex.Complex::from_real(a12)
        y[start + 1] = lam - @complex.Complex::from_real(a11)
      } else {
        y[start] = lam - @complex.Complex::from_real(a22)
        y[start + 1] = @complex.Complex::from_real(a21)
      }
      // Back-substitute upward in complex arithmetic
      for prev = b_idx - 1; prev >= 0; prev = prev - 1 {
        let (p0, psz) = blocks[prev]
        if psz == 1 {
          let mut rhs = @complex.Complex::zero()
          for m = p0 + 1; m <= start + 1; m = m + 1 {
            rhs = rhs - y[m].scale(t.unsafe_get(p0, m))
          }
          let d = @complex.Complex::from_real(t.unsafe_get(p0, p0)) - lam
          let denom = if d.norm() < smin {
            @complex.Complex::from_real(smin)
          } else {
            d
          }
          y[p0] = rhs / denom
        } else {
          let mut r0 = @complex.Complex::zero()
          let mut r1 = @complex.Complex::zero()
          for m = p0 + 2; m <= start + 1; m = m + 1 {
            r0 = r0 - y[m].scale(t.unsafe_get(p0, m))
            r1 = r1 - y[m].scale(t.unsafe_get(p0 + 1, m))
          }
          let m00 = @complex.Complex::from_real(t.unsafe_get(p0, p0)) - lam
          let m01 = @complex.Complex::from_real(t.unsafe_get(p0, p0 + 1))
          let m10 = @complex.Complex::from_real(t.unsafe_get(p0 + 1, p0))
          let m11 = @complex.Complex::from_real(t.unsafe_get(p0 + 1, p0 + 1)) -
            lam
          let (x0, x1) = solve_2x2_complex(m00, m01, m10, m11, r0, r1, t_norm)
          y[p0] = x0
          y[p0 + 1] = x1
        }
      }
      // Back-transform v = Z * y and normalize
      let v = Array::make(n, @complex.Complex::zero())
      let mut nsq = 0.0
      for i = 0; i < n; i = i + 1 {
        let mut re = 0.0
        let mut im = 0.0
        for j = 0; j < n; j = j + 1 {
          let zij = z.unsafe_get(i, j)
          re += zij * y[j].re
          im += zij * y[j].im
        }
        v[i] = @complex.Complex::new(re, im)
        nsq += re * re + im * im
      }
      let inv_n = if nsq > 0.0 { 1.0 / nsq.sqrt() } else { 1.0 }
      let v_pos = Array::makei(n, fn(i) { v[i].scale(inv_n) })
      let v_neg = Array::makei(n, fn(i) { v_pos[i].conj() })
      eigenvalues.push(lam)
      eigenvectors.push(v_pos)
      eigenvalues.push(lam.conj())
      eigenvectors.push(v_neg)
    }
  }
  { eigenvalues, eigenvectors }
}

///|
/// Solve small real Sylvester equation `A * X + X * B = C`
/// where `A` is `m x m`, `B` is `k x k`, `C` is `m x k` (`m, k in {1, 2}`).
fn solve_small_sylvester(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  c : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let m = a.rows()
  let k = b.rows()
  let dim = m * k
  if dim == 1 {
    let denom = a.unsafe_get(0, 0) + b.unsafe_get(0, 0)
    let rhs_val = c.unsafe_get(0, 0)
    if denom.abs() <= 1.0e-30 {
      if rhs_val.abs() <= 1.0e-30 {
        return @matrix.Matrix::from_rows([[0.0]])
      }
      raise @numeric.SingularMatrix("sqrtm: singular Sylvester equation")
    }
    return @matrix.Matrix::from_rows([[rhs_val / denom]])
  }
  // Build Kronecker matrix K = I_k \otimes A + B^T \otimes I_m
  // Vectorize X column-major: idx(r, col) = col * m + r
  let kmat = @matrix.Matrix::zeros(dim, dim)
  let rhs = Array::make(dim, 0.0)
  for col = 0; col < k; col = col + 1 {
    for r = 0; r < m; r = r + 1 {
      let row_idx = col * m + r
      rhs[row_idx] = c.unsafe_get(r, col)
      // (A * X)[r, col] = sum_p A[r, p] * X[p, col]
      for p = 0; p < m; p = p + 1 {
        let col_idx = col * m + p
        kmat.unsafe_set(
          row_idx,
          col_idx,
          kmat.unsafe_get(row_idx, col_idx) + a.unsafe_get(r, p),
        )
      }
      // (X * B)[r, col] = sum_q X[r, q] * B[q, col]
      for q = 0; q < k; q = q + 1 {
        let col_idx = q * m + r
        kmat.unsafe_set(
          row_idx,
          col_idx,
          kmat.unsafe_get(row_idx, col_idx) + b.unsafe_get(q, col),
        )
      }
    }
  }
  let x_vec = solve(kmat, rhs)
  let out = @matrix.Matrix::zeros(m, k)
  for col = 0; col < k; col = col + 1 {
    for r = 0; r < m; r = r + 1 {
      out.unsafe_set(r, col, x_vec[col * m + r])
    }
  }
  out
}

///|
/// Principal real matrix square root `X` satisfying `X * X = A`,
/// computed via the Björck–Hammarling algorithm on the Real Schur decomposition
/// `A = Z * T * Z^T` (matching `scipy.linalg.sqrtm` for real matrices with no
/// negative real eigenvalues).
pub fn sqrtm(
  a : @matrix.Matrix,
  max_iter? : Int = 1000,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("sqrtm: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return a.copy()
  }
  let dec = schur(a, max_iter~)
  let t = dec.t
  let z = dec.z
  let blocks = schur_blocks(t)
  let nb = blocks.length()
  let u = @matrix.Matrix::zeros(n, n)
  let t_norm = t.frobenius_norm()
  // Step 1: Diagonal blocks of quasi-upper-triangular U such that U^2 = T
  for bi = 0; bi < nb; bi = bi + 1 {
    let (p, sz) = blocks[bi]
    if sz == 1 {
      let val = t.unsafe_get(p, p)
      if val < -1.0e-12 * t_norm {
        raise @numeric.InvalidInput(
          "sqrtm: negative real eigenvalue \{val}; real principal square root does not exist",
        )
      }
      u.unsafe_set(p, p, if val <= 0.0 { 0.0 } else { val.sqrt() })
    } else {
      // Canonical 2x2 block [[alpha, b], [c, alpha]] with b*c = -beta^2 < 0
      let a11 = t.unsafe_get(p, p)
      let a12 = t.unsafe_get(p, p + 1)
      let a21 = t.unsafe_get(p + 1, p)
      let a22 = t.unsafe_get(p + 1, p + 1)
      let alpha = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      let beta = (if disc < 0.0 { -disc } else { 0.0 }).sqrt()
      let r = @math.hypot(alpha, beta)
      let mu = (0.5 * (r + alpha)).sqrt()
      if mu <= 1.0e-15 {
        raise @numeric.InvalidInput("sqrtm: degenerate 2x2 Schur block")
      }
      let inv_2mu = 0.5 / mu
      u.unsafe_set(p, p, mu)
      u.unsafe_set(p + 1, p + 1, mu)
      u.unsafe_set(p, p + 1, a12 * inv_2mu)
      u.unsafe_set(p + 1, p, a21 * inv_2mu)
    }
  }
  // Step 2: Block superdiagonals U_ij via small Sylvester equations
  // U_ii * U_ij + U_ij * U_jj = T_ij - sum_{k=i+1}^{j-1} U_ik * U_kj
  for d = 1; d < nb; d = d + 1 {
    for bi = 0; bi + d < nb; bi = bi + 1 {
      let bj = bi + d
      let (i0, si) = blocks[bi]
      let (j0, sj) = blocks[bj]
      let rhs = @matrix.Matrix::zeros(si, sj)
      for r = 0; r < si; r = r + 1 {
        for c = 0; c < sj; c = c + 1 {
          let mut val = t.unsafe_get(i0 + r, j0 + c)
          for bk = bi + 1; bk < bj; bk = bk + 1 {
            let (k0, sk) = blocks[bk]
            for m = 0; m < sk; m = m + 1 {
              val -= u.unsafe_get(i0 + r, k0 + m) * u.unsafe_get(k0 + m, j0 + c)
            }
          }
          rhs.unsafe_set(r, c, val)
        }
      }
      let uii = @matrix.Matrix::zeros(si, si)
      for r = 0; r < si; r = r + 1 {
        for c = 0; c < si; c = c + 1 {
          uii.unsafe_set(r, c, u.unsafe_get(i0 + r, i0 + c))
        }
      }
      let ujj = @matrix.Matrix::zeros(sj, sj)
      for r = 0; r < sj; r = r + 1 {
        for c = 0; c < sj; c = c + 1 {
          ujj.unsafe_set(r, c, u.unsafe_get(j0 + r, j0 + c))
        }
      }
      let uij = solve_small_sylvester(uii, ujj, rhs)
      for r = 0; r < si; r = r + 1 {
        for c = 0; c < sj; c = c + 1 {
          u.unsafe_set(i0 + r, j0 + c, uij.unsafe_get(r, c))
        }
      }
    }
  }
  // Step 3: X = Z * U * Z^T
  z.mat_mul(u).mat_mul(z.transpose())
}
