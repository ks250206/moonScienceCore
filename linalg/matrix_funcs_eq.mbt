///|
/// Matrix functions & matrix equations for electronic structure, quantum mechanics, and control:
/// - `logm`: Principal real matrix logarithm via Real Schur inverse scaling-and-squaring + Padé/Gauss-Legendre
/// - `polar`, `polar_complex`: Polar decomposition `A = U * P` (Löwdin orthogonalization / Kabsch alignment)
/// - `solve_sylvester`: Bartels-Stewart solver for `A * X + X * B = Q`
/// - `solve_lyapunov`: Continuous Lyapunov solver `A * X + X * A^T = Q`
/// - `solve_discrete_lyapunov`: Schur back-substitution solver for `A * X * A^T - X + Q = 0`
/// - `solve_care`: Continuous Algebraic Riccati Equation via ordered Hamiltonian Schur + Kleinman-Newton polishing
/// - `solve_dare`: Discrete Algebraic Riccati Equation via Structure-preserving Doubling Algorithm (SDA)

///|
/// Symmetrizes a square real matrix `0.5 * (M + M^T)` in a single pass.
fn symmetrize_real(
  m : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = m.rows()
  let out = @matrix.Matrix::zeros(n, n)
  let mr = m.raw_data()
  let or_ = out.raw_data()
  for i = 0; i < n; i = i + 1 {
    or_.unsafe_set(i * n + i, mr.unsafe_get(i * n + i))
    for j = i + 1; j < n; j = j + 1 {
      let avg = 0.5 * (mr.unsafe_get(i * n + j) + mr.unsafe_get(j * n + i))
      or_.unsafe_set(i * n + j, avg)
      or_.unsafe_set(j * n + i, avg)
    }
  }
  out
}

///|
/// Björck-Hammarling square root directly on a Real Schur quasi-upper-triangular matrix `T`
/// with known block structure `blocks` (preserves quasi-upper-triangular form without re-running `schur`).
fn sqrtm_quasi_triangular(
  t : @matrix.Matrix,
  blocks : Array[(Int32, Int32)],
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = t.rows()
  let nb = blocks.length()
  let t_raw = t.raw_data()
  let u = @matrix.Matrix::zeros(n, n)
  let u_raw = u.raw_data()
  // Diagonal blocks
  for bi = 0; bi < nb; bi = bi + 1 {
    let (p, sz) = blocks[bi]
    if sz == 1 {
      let val = t_raw.unsafe_get(p * n + p)
      if val <= 0.0 {
        raise @numeric.InvalidInput(
          "logm: non-positive real eigenvalue \{val}; real principal logarithm does not exist",
        )
      }
      u_raw.unsafe_set(p * n + p, val.sqrt())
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
      let mu = if alpha >= 0.0 {
        (0.5 * (r + alpha)).sqrt()
      } else {
        let nu = (0.5 * (r - alpha)).sqrt()
        if nu <= 0.0 {
          0.0
        } else {
          0.5 * beta / nu
        }
      }
      if mu <= 0.0 || !@numeric.is_finite(mu) {
        raise @numeric.InvalidInput("logm: degenerate 2x2 Schur block")
      }
      let inv_2mu = 0.5 / mu
      u_raw.unsafe_set(rp0 + p, mu)
      u_raw.unsafe_set(rp1 + p + 1, mu)
      u_raw.unsafe_set(rp0 + p + 1, a12 * inv_2mu)
      u_raw.unsafe_set(rp1 + p, a21 * inv_2mu)
    }
  }
  // Superdiagonal blocks via inline Sylvester solvers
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
        u_raw.unsafe_set(ri + j0, c00 / denom)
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
          let rm = m * n
          c0 -= uim * u_raw.unsafe_get(rm + j0)
          c1 -= uim * u_raw.unsafe_get(rm + j0 + 1)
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
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let mut c00 = t_raw.unsafe_get(ri0 + j0)
        let mut c01 = t_raw.unsafe_get(ri0 + j0 + 1)
        let mut c10 = t_raw.unsafe_get(ri1 + j0)
        let mut c11 = t_raw.unsafe_get(ri1 + j0 + 1)
        for m = k_start; m < j0; m = m + 1 {
          let u0m = u_raw.unsafe_get(ri0 + m)
          let u1m = u_raw.unsafe_get(ri1 + m)
          let rm = m * n
          let um0 = u_raw.unsafe_get(rm + j0)
          let um1 = u_raw.unsafe_get(rm + j0 + 1)
          c00 -= u0m * um0
          c01 -= u0m * um1
          c10 -= u1m * um0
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
  u
}

///|
/// 8-point Gauss-Legendre nodes and weights mapped to `[0, 1]` for Padé[8/8] matrix logarithm
/// `log(I + X) = int_0^1 X * (I + t * X)^{-1} dt`.
let logm_gl8_t : FixedArray[Double] = [
  0.019855071751231884, 0.10166676129318663, 0.23723379504183550, 0.40828267875217509,
  0.59171732124782491, 0.76276620495816450, 0.89833323870681337, 0.98014492824876812,
]

///|
let logm_gl8_w : FixedArray[Double] = [
  0.050614268145188130, 0.111190517226687235, 0.156853322938943644, 0.181341891689180991,
  0.181341891689180991, 0.156853322938943644, 0.111190517226687235, 0.050614268145188130,
]

///|
/// Computes `||T - I||_inf`.
fn norm_inf_minus_eye(t : @matrix.Matrix) -> Double {
  let n = t.rows()
  let raw = t.raw_data()
  let mut max_row = 0.0
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    let mut row_sum = 0.0
    for j = 0; j < n; j = j + 1 {
      let v = raw.unsafe_get(ri + j)
      row_sum += if i == j { (v - 1.0).abs() } else { v.abs() }
    }
    if row_sum > max_row {
      max_row = row_sum
    }
  }
  max_row
}

///|
/// Principal real matrix logarithm `L = log(A)` satisfying `expm(L) = A`.
///
/// Uses symmetric eigendecomposition fast path for symmetric positive definite matrices,
/// and inverse scaling-and-squaring (`sqrtm` on Real Schur form `A = Z * T * Z^T` until
/// `||T - I||_inf < 0.25`) followed by 8-point Gauss-Legendre / Padé[8/8] logarithm
/// for general non-symmetric real matrices with no non-positive real eigenvalues.
pub fn logm(a : @matrix.Matrix) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("logm: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  if n == 1 {
    let v = a.unsafe_get(0, 0)
    if v <= 0.0 {
      raise @numeric.InvalidInput(
        "logm: non-positive real eigenvalue \{v}; real principal logarithm does not exist",
      )
    }
    let out = @matrix.Matrix::zeros(1, 1)
    out.unsafe_set(0, 0, @math.ln(v))
    return out
  }
  // Symmetric fast path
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
    let vs = @matrix.Matrix::zeros(n, n)
    let vs_raw = vs.raw_data()
    for j = 0; j < n; j = j + 1 {
      let wj = w_vals[j]
      if wj <= 0.0 {
        raise @numeric.InvalidInput(
          "logm: non-positive real eigenvalue \{wj}; real principal logarithm does not exist",
        )
      }
      let lw = @math.ln(wj)
      for i = 0; i < n; i = i + 1 {
        vs_raw.unsafe_set(i * n + j, v_raw.unsafe_get(i * n + j) * lw)
      }
    }
    return symmetrize_real(vs.mat_mul(sym_dec.eigenvectors.transpose()))
  }
  // General real matrix: Real Schur form A = Z * T * Z^T
  let dec = schur(a)
  let mut t = dec.t
  let z = dec.z
  let blocks = schur_blocks(t)
  // Check for non-positive real 1x1 eigenvalues
  for bi = 0; bi < blocks.length(); bi = bi + 1 {
    let (p, sz) = blocks[bi]
    if sz == 1 && t.unsafe_get(p, p) <= 0.0 {
      raise @numeric.InvalidInput(
        "logm: non-positive real eigenvalue \{t.unsafe_get(p, p)}; real principal logarithm does not exist",
      )
    }
  }
  // Inverse scaling-and-squaring directly on quasi-upper-triangular T
  let mut s = 0
  while norm_inf_minus_eye(t) >= 0.25 && s < 64 {
    t = sqrtm_quasi_triangular(t, blocks)
    s += 1
  }
  if norm_inf_minus_eye(t) >= 0.25 {
    raise @numeric.NonConvergence(
      "logm: inverse scaling-and-squaring did not converge within 64 square-root steps",
    )
  }
  // Form X = T - I
  let x = t.copy()
  let x_raw = x.raw_data()
  for i = 0; i < n; i = i + 1 {
    x_raw.unsafe_set(i * n + i, x_raw.unsafe_get(i * n + i) - 1.0)
  }
  // Evaluate log(I + X) via 8-point Gauss-Legendre quadrature (exact Padé[8/8])
  // using direct quasi-upper-triangular back-substitution on (I + tq * X) * Yq = X
  // (zero dense LUs, ~16x fewer flops since strictly lower blocks of X and Yq are zero).
  let log_t = @matrix.Matrix::zeros(n, n)
  let lt_raw = log_t.raw_data()
  let total = n * n
  let yq_raw = FixedArray::make(total, 0.0)
  let nb = blocks.length()
  for q = 0; q < 8; q = q + 1 {
    let tq = logm_gl8_t.unsafe_get(q)
    let wq = logm_gl8_w.unsafe_get(q)
    for bi = nb - 1; bi >= 0; bi = bi - 1 {
      let (i0, si) = blocks[bi]
      if si == 1 {
        let ri = i0 * n
        for j = i0; j < n; j = j + 1 {
          yq_raw.unsafe_set(ri + j, x_raw.unsafe_get(ri + j))
        }
        for bk = bi + 1; bk < nb; bk = bk + 1 {
          let (k0, sk) = blocks[bk]
          for kk = 0; kk < sk; kk = kk + 1 {
            let k = k0 + kk
            let mik = tq * x_raw.unsafe_get(ri + k)
            if mik != 0.0 {
              let rk = k * n
              for j = k0; j < n; j = j + 1 {
                yq_raw.unsafe_set(
                  ri + j,
                  yq_raw.unsafe_get(ri + j) - mik * yq_raw.unsafe_get(rk + j),
                )
              }
            }
          }
        }
        let inv_d = 1.0 / (1.0 + tq * x_raw.unsafe_get(ri + i0))
        for j = i0; j < n; j = j + 1 {
          let v = yq_raw.unsafe_get(ri + j) * inv_d
          yq_raw.unsafe_set(ri + j, v)
          lt_raw.unsafe_set(ri + j, lt_raw.unsafe_get(ri + j) + wq * v)
        }
      } else {
        let ri0 = i0 * n
        let ri1 = ri0 + n
        for j = i0; j < n; j = j + 1 {
          yq_raw.unsafe_set(ri0 + j, x_raw.unsafe_get(ri0 + j))
          yq_raw.unsafe_set(ri1 + j, x_raw.unsafe_get(ri1 + j))
        }
        for bk = bi + 1; bk < nb; bk = bk + 1 {
          let (k0, sk) = blocks[bk]
          for kk = 0; kk < sk; kk = kk + 1 {
            let k = k0 + kk
            let m0k = tq * x_raw.unsafe_get(ri0 + k)
            let m1k = tq * x_raw.unsafe_get(ri1 + k)
            if m0k != 0.0 || m1k != 0.0 {
              let rk = k * n
              for j = k0; j < n; j = j + 1 {
                let ykj = yq_raw.unsafe_get(rk + j)
                yq_raw.unsafe_set(
                  ri0 + j,
                  yq_raw.unsafe_get(ri0 + j) - m0k * ykj,
                )
                yq_raw.unsafe_set(
                  ri1 + j,
                  yq_raw.unsafe_get(ri1 + j) - m1k * ykj,
                )
              }
            }
          }
        }
        let a00 = 1.0 + tq * x_raw.unsafe_get(ri0 + i0)
        let a01 = tq * x_raw.unsafe_get(ri0 + i0 + 1)
        let a10 = tq * x_raw.unsafe_get(ri1 + i0)
        let a11 = 1.0 + tq * x_raw.unsafe_get(ri1 + i0 + 1)
        for j = i0; j < n; j = j + 1 {
          let (y0, y1) = solve_2x2_inline(
            a00,
            a01,
            a10,
            a11,
            yq_raw.unsafe_get(ri0 + j),
            yq_raw.unsafe_get(ri1 + j),
          )
          yq_raw.unsafe_set(ri0 + j, y0)
          yq_raw.unsafe_set(ri1 + j, y1)
          lt_raw.unsafe_set(ri0 + j, lt_raw.unsafe_get(ri0 + j) + wq * y0)
          lt_raw.unsafe_set(ri1 + j, lt_raw.unsafe_get(ri1 + j) + wq * y1)
        }
      }
    }
  }
  // Scale by 2^s
  if s > 0 {
    let mut scale = 1.0
    for _k = 0; _k < s; _k = _k + 1 {
      scale *= 2.0
    }
    for idx = 0; idx < total; idx = idx + 1 {
      lt_raw.unsafe_set(idx, lt_raw.unsafe_get(idx) * scale)
    }
  }
  z.mat_mul(log_t).mat_mul(z.transpose())
}

///|
/// Real right polar decomposition `A = U * P` via SVD (`A = U_s * diag(s) * V^T`):
/// - `U = U_s * V^T` has orthonormal columns (`U^T * U = I` for `m >= n`) or rows (`U * U^T = I` for `m <= n`)
/// - `P = V * diag(s) * V^T` is `n x n` symmetric positive semidefinite.
/// Essential for Löwdin symmetric orthogonalization and Kabsch molecular alignment.
pub fn polar(
  a : @matrix.Matrix,
) -> (@matrix.Matrix, @matrix.Matrix) raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if m == 0 || n == 0 {
    return (@matrix.Matrix::zeros(m, n), @matrix.Matrix::zeros(n, n))
  }
  let dec = svd(a)
  let u_s = dec.u
  let s = dec.s
  let vt = dec.vt
  let k = s.length()
  // U = U_s * Vt (m x n)
  let u = u_s.mat_mul(vt)
  // P = Vt^T * diag(s) * Vt (n x n)
  let v_scaled = @matrix.Matrix::zeros(n, k)
  let vs_raw = v_scaled.raw_data()
  let vt_raw = vt.raw_data()
  for r = 0; r < k; r = r + 1 {
    let sr = s.unsafe_get(r)
    let r_off = r * n
    for j = 0; j < n; j = j + 1 {
      vs_raw.unsafe_set(j * k + r, vt_raw.unsafe_get(r_off + j) * sr)
    }
  }
  let p = symmetrize_real(v_scaled.mat_mul(vt))
  (u, p)
}

///|
/// Complex right polar decomposition `A = U * P` via complex SVD (`A = U_s * diag(s) * V^H`):
/// - `U = U_s * V^H` has orthonormal columns (`U^H * U = I` for `m >= n`) or rows (`U * U^H = I` for `m <= n`)
/// - `P = V * diag(s) * V^H` is `n x n` Hermitian positive semidefinite.
pub fn polar_complex(
  a : @matrix.ComplexMatrix,
) -> (@matrix.ComplexMatrix, @matrix.ComplexMatrix) raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if m == 0 || n == 0 {
    return (
      @matrix.ComplexMatrix::zeros(m, n),
      @matrix.ComplexMatrix::zeros(n, n),
    )
  }
  let dec = svd_complex(a)
  let u_s = dec.u
  let s = dec.s
  let vh = dec.vh
  let k = s.length()
  let u = u_s.mat_mul(vh)
  // P = V * diag(s) * V^H where V = V^H.adjoint()
  let v_scaled = @matrix.ComplexMatrix::zeros(n, k)
  let vs_re = v_scaled.raw_re()
  let vs_im = v_scaled.raw_im()
  let vh_re = vh.raw_re()
  let vh_im = vh.raw_im()
  for r = 0; r < k; r = r + 1 {
    let sr = s.unsafe_get(r)
    let r_off = r * n
    for j = 0; j < n; j = j + 1 {
      vs_re.unsafe_set(j * k + r, vh_re.unsafe_get(r_off + j) * sr)
      vs_im.unsafe_set(j * k + r, -vh_im.unsafe_get(r_off + j) * sr)
    }
  }
  let p_raw = v_scaled.mat_mul(vh)
  // Enforce exact Hermitian symmetry P = 0.5 * (P + P^H)
  let p = @matrix.ComplexMatrix::zeros(n, n)
  let p_re = p.raw_re()
  let p_im = p.raw_im()
  let pr_re = p_raw.raw_re()
  let pr_im = p_raw.raw_im()
  for i = 0; i < n; i = i + 1 {
    p_re.unsafe_set(i * n + i, pr_re.unsafe_get(i * n + i))
    p_im.unsafe_set(i * n + i, 0.0)
    for j = i + 1; j < n; j = j + 1 {
      let avg_re = 0.5 *
        (pr_re.unsafe_get(i * n + j) + pr_re.unsafe_get(j * n + i))
      let avg_im = 0.5 *
        (pr_im.unsafe_get(i * n + j) - pr_im.unsafe_get(j * n + i))
      p_re.unsafe_set(i * n + j, avg_re)
      p_im.unsafe_set(i * n + j, avg_im)
      p_re.unsafe_set(j * n + i, avg_re)
      p_im.unsafe_set(j * n + i, -avg_im)
    }
  }
  (u, p)
}

///|
/// Solves the quasi-triangular Sylvester equation `R * Y + Y * S = F` where
/// `R` (`m x m`) and `S` (`n x n`) are Real Schur upper quasi-triangular matrices.
fn solve_quasi_sylvester(
  r : @matrix.Matrix,
  s : @matrix.Matrix,
  f : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let m = r.rows()
  let n = s.rows()
  let blocks_r = schur_blocks(r)
  let blocks_s = schur_blocks(s)
  let nr = blocks_r.length()
  let ns = blocks_s.length()
  let r_raw = r.raw_data()
  let s_raw = s.raw_data()
  let f_raw = f.raw_data()
  let y = @matrix.Matrix::zeros(m, n)
  let y_raw = y.raw_data()
  let k4 = FixedArray::make(16, 0.0)
  let r4 = FixedArray::make(4, 0.0)
  for bj = 0; bj < ns; bj = bj + 1 {
    let (j0, sj) = blocks_s[bj]
    for bi = nr - 1; bi >= 0; bi = bi - 1 {
      let (i0, si) = blocks_r[bi]
      let k_start = i0 + si
      if si == 1 && sj == 1 {
        let ri = i0 * m
        let yi = i0 * n
        let mut c = f_raw.unsafe_get(yi + j0)
        for k = k_start; k < m; k = k + 1 {
          c -= r_raw.unsafe_get(ri + k) * y_raw.unsafe_get(k * n + j0)
        }
        for l = 0; l < j0; l = l + 1 {
          c -= y_raw.unsafe_get(yi + l) * s_raw.unsafe_get(l * n + j0)
        }
        let denom = r_raw.unsafe_get(ri + i0) + s_raw.unsafe_get(j0 * n + j0)
        if denom.abs() <= 1.0e-30 {
          if c.abs() <= 1.0e-30 {
            y_raw.unsafe_set(yi + j0, 0.0)
          } else {
            raise @numeric.SingularMatrix(
              "solve_sylvester: singular 1x1 Sylvester block (common eigenvalues A and -B)",
            )
          }
        } else {
          y_raw.unsafe_set(yi + j0, c / denom)
        }
      } else if si == 2 && sj == 1 {
        let ri0 = i0 * m
        let ri1 = ri0 + m
        let yi0 = i0 * n
        let yi1 = yi0 + n
        let mut c0 = f_raw.unsafe_get(yi0 + j0)
        let mut c1 = f_raw.unsafe_get(yi1 + j0)
        for k = k_start; k < m; k = k + 1 {
          let ykj = y_raw.unsafe_get(k * n + j0)
          c0 -= r_raw.unsafe_get(ri0 + k) * ykj
          c1 -= r_raw.unsafe_get(ri1 + k) * ykj
        }
        for l = 0; l < j0; l = l + 1 {
          let slj = s_raw.unsafe_get(l * n + j0)
          c0 -= y_raw.unsafe_get(yi0 + l) * slj
          c1 -= y_raw.unsafe_get(yi1 + l) * slj
        }
        let s00 = s_raw.unsafe_get(j0 * n + j0)
        let (x0, x1) = solve_2x2_inline(
          r_raw.unsafe_get(ri0 + i0) + s00,
          r_raw.unsafe_get(ri0 + i0 + 1),
          r_raw.unsafe_get(ri1 + i0),
          r_raw.unsafe_get(ri1 + i0 + 1) + s00,
          c0,
          c1,
        )
        y_raw.unsafe_set(yi0 + j0, x0)
        y_raw.unsafe_set(yi1 + j0, x1)
      } else if si == 1 && sj == 2 {
        let ri = i0 * m
        let yi = i0 * n
        let sj0 = j0 * n
        let sj1 = sj0 + n
        let mut c0 = f_raw.unsafe_get(yi + j0)
        let mut c1 = f_raw.unsafe_get(yi + j0 + 1)
        for k = k_start; k < m; k = k + 1 {
          let rik = r_raw.unsafe_get(ri + k)
          let yk = k * n
          c0 -= rik * y_raw.unsafe_get(yk + j0)
          c1 -= rik * y_raw.unsafe_get(yk + j0 + 1)
        }
        for l = 0; l < j0; l = l + 1 {
          let yil = y_raw.unsafe_get(yi + l)
          let sl = l * n
          c0 -= yil * s_raw.unsafe_get(sl + j0)
          c1 -= yil * s_raw.unsafe_get(sl + j0 + 1)
        }
        let r00 = r_raw.unsafe_get(ri + i0)
        let (x0, x1) = solve_2x2_inline(
          r00 + s_raw.unsafe_get(sj0 + j0),
          s_raw.unsafe_get(sj1 + j0),
          s_raw.unsafe_get(sj0 + j0 + 1),
          r00 + s_raw.unsafe_get(sj1 + j0 + 1),
          c0,
          c1,
        )
        y_raw.unsafe_set(yi + j0, x0)
        y_raw.unsafe_set(yi + j0 + 1, x1)
      } else {
        let ri0 = i0 * m
        let ri1 = ri0 + m
        let yi0 = i0 * n
        let yi1 = yi0 + n
        let sj0 = j0 * n
        let sj1 = sj0 + n
        let mut c00 = f_raw.unsafe_get(yi0 + j0)
        let mut c01 = f_raw.unsafe_get(yi0 + j0 + 1)
        let mut c10 = f_raw.unsafe_get(yi1 + j0)
        let mut c11 = f_raw.unsafe_get(yi1 + j0 + 1)
        for k = k_start; k < m; k = k + 1 {
          let r0k = r_raw.unsafe_get(ri0 + k)
          let r1k = r_raw.unsafe_get(ri1 + k)
          let yk = k * n
          let yk0 = y_raw.unsafe_get(yk + j0)
          let yk1 = y_raw.unsafe_get(yk + j0 + 1)
          c00 -= r0k * yk0
          c01 -= r0k * yk1
          c10 -= r1k * yk0
          c11 -= r1k * yk1
        }
        for l = 0; l < j0; l = l + 1 {
          let y0l = y_raw.unsafe_get(yi0 + l)
          let y1l = y_raw.unsafe_get(yi1 + l)
          let sl = l * n
          let sl0 = s_raw.unsafe_get(sl + j0)
          let sl1 = s_raw.unsafe_get(sl + j0 + 1)
          c00 -= y0l * sl0
          c01 -= y0l * sl1
          c10 -= y1l * sl0
          c11 -= y1l * sl1
        }
        let a00 = r_raw.unsafe_get(ri0 + i0)
        let a01 = r_raw.unsafe_get(ri0 + i0 + 1)
        let a10 = r_raw.unsafe_get(ri1 + i0)
        let a11 = r_raw.unsafe_get(ri1 + i0 + 1)
        let b00 = s_raw.unsafe_get(sj0 + j0)
        let b01 = s_raw.unsafe_get(sj0 + j0 + 1)
        let b10 = s_raw.unsafe_get(sj1 + j0)
        let b11 = s_raw.unsafe_get(sj1 + j0 + 1)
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
        y_raw.unsafe_set(yi0 + j0, r4.unsafe_get(0))
        y_raw.unsafe_set(yi1 + j0, r4.unsafe_get(1))
        y_raw.unsafe_set(yi0 + j0 + 1, r4.unsafe_get(2))
        y_raw.unsafe_set(yi1 + j0 + 1, r4.unsafe_get(3))
      }
    }
  }
  y
}

///|
/// Solves the Sylvester matrix equation `A * X + X * B = Q` via the Bartels-Stewart algorithm
/// using Real Schur decompositions of `A` and `B` and inline 1x1 / 2x1 / 1x2 / 2x2 block back-substitution.
pub fn solve_sylvester(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  q : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || !b.is_square() {
    raise @numeric.InvalidDimension("solve_sylvester: A and B must be square")
  }
  let m = a.rows()
  let n = b.rows()
  if q.rows() != m || q.cols() != n {
    raise @numeric.InvalidDimension(
      "solve_sylvester: Q shape (\{q.rows()}x\{q.cols()}) incompatible with A (\{m}x\{m}) and B (\{n}x\{n})",
    )
  }
  if m == 0 || n == 0 {
    return @matrix.Matrix::zeros(m, n)
  }
  let dec_a = schur(a)
  let dec_b = schur(b)
  let f = dec_a.z.transpose().mat_mul(q).mat_mul(dec_b.z)
  let y = solve_quasi_sylvester(dec_a.t, dec_b.t, f)
  dec_a.z.mat_mul(y).mat_mul(dec_b.z.transpose())
}

///|
/// Solves the quasi-triangular continuous Lyapunov equation `T * Y + Y * T^T = F`
/// where `T` (`n x n`) is a Real Schur upper quasi-triangular matrix.
fn solve_quasi_lyapunov(
  t : @matrix.Matrix,
  f : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = t.rows()
  let blocks = schur_blocks(t)
  let nb = blocks.length()
  let t_raw = t.raw_data()
  let mut t_scale = 0.0
  for idx = 0; idx < n * n; idx = idx + 1 {
    let av = t_raw.unsafe_get(idx).abs()
    if av > t_scale {
      t_scale = av
    }
  }
  let diag_tol = @cmp.maximum(1.0e-14 * t_scale, 1.0e-30)
  let f_raw = f.raw_data()
  let y = @matrix.Matrix::zeros(n, n)
  let y_raw = y.raw_data()
  let k4 = FixedArray::make(16, 0.0)
  let r4 = FixedArray::make(4, 0.0)
  for bj = nb - 1; bj >= 0; bj = bj - 1 {
    let (j0, sj) = blocks[bj]
    let l_start = j0 + sj
    for bi = nb - 1; bi >= 0; bi = bi - 1 {
      let (i0, si) = blocks[bi]
      let k_start = i0 + si
      if si == 1 && sj == 1 {
        let ri = i0 * n
        let rj = j0 * n
        let mut c = f_raw.unsafe_get(ri + j0)
        for k = k_start; k < n; k = k + 1 {
          c -= t_raw.unsafe_get(ri + k) * y_raw.unsafe_get(k * n + j0)
        }
        for l = l_start; l < n; l = l + 1 {
          c -= y_raw.unsafe_get(ri + l) * t_raw.unsafe_get(rj + l)
        }
        let denom = t_raw.unsafe_get(ri + i0) + t_raw.unsafe_get(rj + j0)
        if !@numeric.is_finite(denom) || denom.abs() <= diag_tol {
          raise @numeric.SingularMatrix(
            "solve_lyapunov: singular 1x1 Lyapunov block (lambda_i + lambda_j == 0)",
          )
        }
        y_raw.unsafe_set(ri + j0, c / denom)
      } else if si == 2 && sj == 1 {
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let rj = j0 * n
        let mut c0 = f_raw.unsafe_get(ri0 + j0)
        let mut c1 = f_raw.unsafe_get(ri1 + j0)
        for k = k_start; k < n; k = k + 1 {
          let ykj = y_raw.unsafe_get(k * n + j0)
          c0 -= t_raw.unsafe_get(ri0 + k) * ykj
          c1 -= t_raw.unsafe_get(ri1 + k) * ykj
        }
        for l = l_start; l < n; l = l + 1 {
          let tjl = t_raw.unsafe_get(rj + l)
          c0 -= y_raw.unsafe_get(ri0 + l) * tjl
          c1 -= y_raw.unsafe_get(ri1 + l) * tjl
        }
        let s00 = t_raw.unsafe_get(rj + j0)
        let (x0, x1) = solve_2x2_inline(
          t_raw.unsafe_get(ri0 + i0) + s00,
          t_raw.unsafe_get(ri0 + i0 + 1),
          t_raw.unsafe_get(ri1 + i0),
          t_raw.unsafe_get(ri1 + i0 + 1) + s00,
          c0,
          c1,
        )
        y_raw.unsafe_set(ri0 + j0, x0)
        y_raw.unsafe_set(ri1 + j0, x1)
      } else if si == 1 && sj == 2 {
        let ri = i0 * n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let mut c0 = f_raw.unsafe_get(ri + j0)
        let mut c1 = f_raw.unsafe_get(ri + j0 + 1)
        for k = k_start; k < n; k = k + 1 {
          let tik = t_raw.unsafe_get(ri + k)
          let yk = k * n
          c0 -= tik * y_raw.unsafe_get(yk + j0)
          c1 -= tik * y_raw.unsafe_get(yk + j0 + 1)
        }
        for l = l_start; l < n; l = l + 1 {
          let yil = y_raw.unsafe_get(ri + l)
          c0 -= yil * t_raw.unsafe_get(rj0 + l)
          c1 -= yil * t_raw.unsafe_get(rj1 + l)
        }
        let a00 = t_raw.unsafe_get(ri + i0)
        let (x0, x1) = solve_2x2_inline(
          a00 + t_raw.unsafe_get(rj0 + j0),
          t_raw.unsafe_get(rj0 + j0 + 1),
          t_raw.unsafe_get(rj1 + j0),
          a00 + t_raw.unsafe_get(rj1 + j0 + 1),
          c0,
          c1,
        )
        y_raw.unsafe_set(ri + j0, x0)
        y_raw.unsafe_set(ri + j0 + 1, x1)
      } else {
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let mut c00 = f_raw.unsafe_get(ri0 + j0)
        let mut c01 = f_raw.unsafe_get(ri0 + j0 + 1)
        let mut c10 = f_raw.unsafe_get(ri1 + j0)
        let mut c11 = f_raw.unsafe_get(ri1 + j0 + 1)
        for k = k_start; k < n; k = k + 1 {
          let t0k = t_raw.unsafe_get(ri0 + k)
          let t1k = t_raw.unsafe_get(ri1 + k)
          let yk = k * n
          let yk0 = y_raw.unsafe_get(yk + j0)
          let yk1 = y_raw.unsafe_get(yk + j0 + 1)
          c00 -= t0k * yk0
          c01 -= t0k * yk1
          c10 -= t1k * yk0
          c11 -= t1k * yk1
        }
        for l = l_start; l < n; l = l + 1 {
          let y0l = y_raw.unsafe_get(ri0 + l)
          let y1l = y_raw.unsafe_get(ri1 + l)
          let tj0l = t_raw.unsafe_get(rj0 + l)
          let tj1l = t_raw.unsafe_get(rj1 + l)
          c00 -= y0l * tj0l
          c01 -= y0l * tj1l
          c10 -= y1l * tj0l
          c11 -= y1l * tj1l
        }
        let a00 = t_raw.unsafe_get(ri0 + i0)
        let a01 = t_raw.unsafe_get(ri0 + i0 + 1)
        let a10 = t_raw.unsafe_get(ri1 + i0)
        let a11 = t_raw.unsafe_get(ri1 + i0 + 1)
        let b00 = t_raw.unsafe_get(rj0 + j0)
        let b01 = t_raw.unsafe_get(rj0 + j0 + 1)
        let b10 = t_raw.unsafe_get(rj1 + j0)
        let b11 = t_raw.unsafe_get(rj1 + j0 + 1)
        k4.unsafe_set(0, a00 + b00)
        k4.unsafe_set(1, a01)
        k4.unsafe_set(2, b01)
        k4.unsafe_set(3, 0.0)
        k4.unsafe_set(4, a10)
        k4.unsafe_set(5, a11 + b00)
        k4.unsafe_set(6, 0.0)
        k4.unsafe_set(7, b01)
        k4.unsafe_set(8, b10)
        k4.unsafe_set(9, 0.0)
        k4.unsafe_set(10, a00 + b11)
        k4.unsafe_set(11, a01)
        k4.unsafe_set(12, 0.0)
        k4.unsafe_set(13, b10)
        k4.unsafe_set(14, a10)
        k4.unsafe_set(15, a11 + b11)
        r4.unsafe_set(0, c00)
        r4.unsafe_set(1, c10)
        r4.unsafe_set(2, c01)
        r4.unsafe_set(3, c11)
        solve_4x4_inline(k4, r4)
        y_raw.unsafe_set(ri0 + j0, r4.unsafe_get(0))
        y_raw.unsafe_set(ri1 + j0, r4.unsafe_get(1))
        y_raw.unsafe_set(ri0 + j0 + 1, r4.unsafe_get(2))
        y_raw.unsafe_set(ri1 + j0 + 1, r4.unsafe_get(3))
      }
    }
  }
  y
}

///|
/// Solves the continuous Lyapunov equation `A * X + X * A^T = Q` using a single Real Schur decomposition.
pub fn solve_lyapunov(
  a : @matrix.Matrix,
  q : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || !q.is_square() || a.rows() != q.rows() {
    raise @numeric.InvalidDimension(
      "solve_lyapunov: A and Q must be square of equal size",
    )
  }
  let n = a.rows()
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let dec = schur(a)
  let z = dec.z
  let zt = z.transpose()
  let f = zt.mat_mul(q).mat_mul(z)
  let y = solve_quasi_lyapunov(dec.t, f)
  z.mat_mul(y).mat_mul(zt)
}

///|
/// Solves the discrete Lyapunov (Stein) equation `A * X * A^T - X + Q = 0`
/// (i.e., `X - A * X * A^T = Q`) via Real Schur reduction and O(n^3) quasi-triangular
/// block back-substitution (Barraud / Kitagawa).
pub fn solve_discrete_lyapunov(
  a : @matrix.Matrix,
  q : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || !q.is_square() || a.rows() != q.rows() {
    raise @numeric.InvalidDimension(
      "solve_discrete_lyapunov: A and Q must be square of equal size",
    )
  }
  let n = a.rows()
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let dec = schur(a)
  let t = dec.t
  let u = dec.z
  let f = u.transpose().mat_mul(q).mat_mul(u)
  let t_raw = t.raw_data()
  let f_raw = f.raw_data()
  let blocks = schur_blocks(t)
  let nb = blocks.length()
  let y = @matrix.Matrix::zeros(n, n)
  let y_raw = y.raw_data()
  // Scratch buffers for O(n^3) block-column sweeps:
  // s_rem[k * 2 + jj] = sum_{l >= j0 + sj} Y[k, l] * T[j0 + jj, l]
  // yt_col[k * 2 + jj] = sum_{l >= j0} Y[k, l] * T[j0 + jj, l]  (populated for k >= i0 + si)
  let s_rem = FixedArray::make(2 * n, 0.0)
  let yt_col = FixedArray::make(2 * n, 0.0)
  let k4 = FixedArray::make(16, 0.0)
  let r4 = FixedArray::make(4, 0.0)
  for bj = nb - 1; bj >= 0; bj = bj - 1 {
    let (j0, sj) = blocks[bj]
    let l_start = j0 + sj
    // Precompute s_rem for all rows k = 0..n-1
    for k = 0; k < n; k = k + 1 {
      let yk = k * n
      for jj = 0; jj < sj; jj = jj + 1 {
        let tj = (j0 + jj) * n
        let mut acc = 0.0
        for l = l_start; l < n; l = l + 1 {
          acc += y_raw.unsafe_get(yk + l) * t_raw.unsafe_get(tj + l)
        }
        s_rem.unsafe_set(k * 2 + jj, acc)
      }
    }
    for bi = nb - 1; bi >= 0; bi = bi - 1 {
      let (i0, si) = blocks[bi]
      let k_start = i0 + si
      // Compute RHS C[ii, jj] = F[i0+ii, j0+jj] + sum_{k>=k_start} T[i,k]*yt_col[k,jj] + sum_{kk=0}^{si-1} T[i,i0+kk]*s_rem[i0+kk,jj]
      if si == 1 && sj == 1 {
        let ri = i0 * n
        let mut c00 = f_raw.unsafe_get(ri + j0) +
          t_raw.unsafe_get(ri + i0) * s_rem.unsafe_get(i0 * 2)
        for k = k_start; k < n; k = k + 1 {
          c00 += t_raw.unsafe_get(ri + k) * yt_col.unsafe_get(k * 2)
        }
        let denom = 1.0 -
          t_raw.unsafe_get(ri + i0) * t_raw.unsafe_get(j0 * n + j0)
        if denom.abs() <= 1.0e-30 {
          if c00.abs() <= 1.0e-30 {
            y_raw.unsafe_set(ri + j0, 0.0)
          } else {
            raise @numeric.SingularMatrix(
              "solve_discrete_lyapunov: singular 1x1 block (lambda_i * lambda_j == 1)",
            )
          }
        } else {
          y_raw.unsafe_set(ri + j0, c00 / denom)
        }
      } else if si == 2 && sj == 1 {
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let a00 = t_raw.unsafe_get(ri0 + i0)
        let a01 = t_raw.unsafe_get(ri0 + i0 + 1)
        let a10 = t_raw.unsafe_get(ri1 + i0)
        let a11 = t_raw.unsafe_get(ri1 + i0 + 1)
        let mut c0 = f_raw.unsafe_get(ri0 + j0) +
          a00 * s_rem.unsafe_get(i0 * 2) +
          a01 * s_rem.unsafe_get((i0 + 1) * 2)
        let mut c1 = f_raw.unsafe_get(ri1 + j0) +
          a10 * s_rem.unsafe_get(i0 * 2) +
          a11 * s_rem.unsafe_get((i0 + 1) * 2)
        for k = k_start; k < n; k = k + 1 {
          let ytk = yt_col.unsafe_get(k * 2)
          c0 += t_raw.unsafe_get(ri0 + k) * ytk
          c1 += t_raw.unsafe_get(ri1 + k) * ytk
        }
        let s00 = t_raw.unsafe_get(j0 * n + j0)
        let (x0, x1) = solve_2x2_inline(
          1.0 - s00 * a00,
          -s00 * a01,
          -s00 * a10,
          1.0 - s00 * a11,
          c0,
          c1,
        )
        y_raw.unsafe_set(ri0 + j0, x0)
        y_raw.unsafe_set(ri1 + j0, x1)
      } else if si == 1 && sj == 2 {
        let ri = i0 * n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let a00 = t_raw.unsafe_get(ri + i0)
        let mut c0 = f_raw.unsafe_get(ri + j0) + a00 * s_rem.unsafe_get(i0 * 2)
        let mut c1 = f_raw.unsafe_get(ri + j0 + 1) +
          a00 * s_rem.unsafe_get(i0 * 2 + 1)
        for k = k_start; k < n; k = k + 1 {
          let tik = t_raw.unsafe_get(ri + k)
          c0 += tik * yt_col.unsafe_get(k * 2)
          c1 += tik * yt_col.unsafe_get(k * 2 + 1)
        }
        let b00 = t_raw.unsafe_get(rj0 + j0)
        let b01 = t_raw.unsafe_get(rj0 + j0 + 1)
        let b10 = t_raw.unsafe_get(rj1 + j0)
        let b11 = t_raw.unsafe_get(rj1 + j0 + 1)
        let (x0, x1) = solve_2x2_inline(
          1.0 - a00 * b00,
          -a00 * b01,
          -a00 * b10,
          1.0 - a00 * b11,
          c0,
          c1,
        )
        y_raw.unsafe_set(ri + j0, x0)
        y_raw.unsafe_set(ri + j0 + 1, x1)
      } else {
        let ri0 = i0 * n
        let ri1 = ri0 + n
        let rj0 = j0 * n
        let rj1 = rj0 + n
        let a00 = t_raw.unsafe_get(ri0 + i0)
        let a01 = t_raw.unsafe_get(ri0 + i0 + 1)
        let a10 = t_raw.unsafe_get(ri1 + i0)
        let a11 = t_raw.unsafe_get(ri1 + i0 + 1)
        let sr00 = s_rem.unsafe_get(i0 * 2)
        let sr01 = s_rem.unsafe_get(i0 * 2 + 1)
        let sr10 = s_rem.unsafe_get((i0 + 1) * 2)
        let sr11 = s_rem.unsafe_get((i0 + 1) * 2 + 1)
        let mut c00 = f_raw.unsafe_get(ri0 + j0) + a00 * sr00 + a01 * sr10
        let mut c01 = f_raw.unsafe_get(ri0 + j0 + 1) + a00 * sr01 + a01 * sr11
        let mut c10 = f_raw.unsafe_get(ri1 + j0) + a10 * sr00 + a11 * sr10
        let mut c11 = f_raw.unsafe_get(ri1 + j0 + 1) + a10 * sr01 + a11 * sr11
        for k = k_start; k < n; k = k + 1 {
          let t0k = t_raw.unsafe_get(ri0 + k)
          let t1k = t_raw.unsafe_get(ri1 + k)
          let ytk0 = yt_col.unsafe_get(k * 2)
          let ytk1 = yt_col.unsafe_get(k * 2 + 1)
          c00 += t0k * ytk0
          c01 += t0k * ytk1
          c10 += t1k * ytk0
          c11 += t1k * ytk1
        }
        let b00 = t_raw.unsafe_get(rj0 + j0)
        let b01 = t_raw.unsafe_get(rj0 + j0 + 1)
        let b10 = t_raw.unsafe_get(rj1 + j0)
        let b11 = t_raw.unsafe_get(rj1 + j0 + 1)
        // (I_4 - B \otimes A) * [y00, y10, y01, y11]^T = [c00, c10, c01, c11]^T
        k4.unsafe_set(0, 1.0 - a00 * b00)
        k4.unsafe_set(1, -a01 * b00)
        k4.unsafe_set(2, -a00 * b01)
        k4.unsafe_set(3, -a01 * b01)
        k4.unsafe_set(4, -a10 * b00)
        k4.unsafe_set(5, 1.0 - a11 * b00)
        k4.unsafe_set(6, -a10 * b01)
        k4.unsafe_set(7, -a11 * b01)
        k4.unsafe_set(8, -a00 * b10)
        k4.unsafe_set(9, -a01 * b10)
        k4.unsafe_set(10, 1.0 - a00 * b11)
        k4.unsafe_set(11, -a01 * b11)
        k4.unsafe_set(12, -a10 * b10)
        k4.unsafe_set(13, -a11 * b10)
        k4.unsafe_set(14, -a10 * b11)
        k4.unsafe_set(15, 1.0 - a11 * b11)
        r4.unsafe_set(0, c00)
        r4.unsafe_set(1, c10)
        r4.unsafe_set(2, c01)
        r4.unsafe_set(3, c11)
        solve_4x4_inline(k4, r4)
        y_raw.unsafe_set(ri0 + j0, r4.unsafe_get(0))
        y_raw.unsafe_set(ri1 + j0, r4.unsafe_get(1))
        y_raw.unsafe_set(ri0 + j0 + 1, r4.unsafe_get(2))
        y_raw.unsafe_set(ri1 + j0 + 1, r4.unsafe_get(3))
      }
      // Update yt_col for rows i0 .. i0 + si - 1 now that Y[i0..i0+si, j0..j0+sj] is solved
      for ii = 0; ii < si; ii = ii + 1 {
        let row = i0 + ii
        let y_row = row * n
        for jj = 0; jj < sj; jj = jj + 1 {
          let tj = (j0 + jj) * n
          let mut acc = s_rem.unsafe_get(row * 2 + jj)
          for l = 0; l < sj; l = l + 1 {
            acc += y_raw.unsafe_get(y_row + j0 + l) *
              t_raw.unsafe_get(tj + j0 + l)
          }
          yt_col.unsafe_set(row * 2 + jj, acc)
        }
      }
    }
  }
  u.mat_mul(y).mat_mul(u.transpose())
}

///|
/// Real part of eigenvalues of a 1x1 or 2x2 Real Schur diagonal block at index `k`.
fn schur_block_real_part(t : @matrix.Matrix, k : Int32, sz : Int32) -> Double {
  if sz == 1 {
    t.unsafe_get(k, k)
  } else {
    0.5 * (t.unsafe_get(k, k) + t.unsafe_get(k + 1, k + 1))
  }
}

///|
/// Swaps two adjacent Real Schur diagonal blocks `T11` (`p1 x p1`) at `k` and `T22` (`p2 x p2`)
/// at `k + p1` via orthogonal similarity `T <- Q^T * T * Q`, `Z <- Z * Q`.
fn swap_schur_blocks(
  t : @matrix.Matrix,
  z : @matrix.Matrix,
  k : Int32,
  p1 : Int32,
  p2 : Int32,
) -> Unit raise @numeric.NumericError {
  let n = t.rows()
  let d = p1 + p2
  // Solve T11 * X - X * T22 = -T12 for X (p1 x p2)
  let t11 = @matrix.Matrix::zeros(p1, p1)
  let neg_t22 = @matrix.Matrix::zeros(p2, p2)
  let neg_t12 = @matrix.Matrix::zeros(p1, p2)
  for i = 0; i < p1; i = i + 1 {
    for j = 0; j < p1; j = j + 1 {
      t11.unsafe_set(i, j, t.unsafe_get(k + i, k + j))
    }
    for j = 0; j < p2; j = j + 1 {
      neg_t12.unsafe_set(i, j, -t.unsafe_get(k + i, k + p1 + j))
    }
  }
  for i = 0; i < p2; i = i + 1 {
    for j = 0; j < p2; j = j + 1 {
      neg_t22.unsafe_set(i, j, -t.unsafe_get(k + p1 + i, k + p1 + j))
    }
  }
  let x = solve_quasi_sylvester(t11, neg_t22, neg_t12)
  let x_norm = x.frobenius_norm()
  let scale = if x_norm > 1.0 { 1.0 / x_norm } else { 1.0 }
  // Build full-rank d x d matrix whose first p2 columns span [X; I_{p2}]
  let basis = @matrix.Matrix::zeros(d, d)
  for i = 0; i < p1; i = i + 1 {
    for j = 0; j < p2; j = j + 1 {
      basis.unsafe_set(i, j, x.unsafe_get(i, j) * scale)
    }
    basis.unsafe_set(i, p2 + i, 1.0)
  }
  for j = 0; j < p2; j = j + 1 {
    basis.unsafe_set(p1 + j, j, scale)
  }
  let q_swap = qr(basis).q
  let q_raw = q_swap.raw_data()
  let t_raw = t.raw_data()
  let z_raw = z.raw_data()
  // Left apply Q_swap^T to rows k..k+d-1 of T (columns k..n-1)
  let tmp = FixedArray::make(d, 0.0)
  for col = k; col < n; col = col + 1 {
    for i = 0; i < d; i = i + 1 {
      let mut s = 0.0
      for r = 0; r < d; r = r + 1 {
        s += q_raw.unsafe_get(r * d + i) * t_raw.unsafe_get((k + r) * n + col)
      }
      tmp.unsafe_set(i, s)
    }
    for i = 0; i < d; i = i + 1 {
      t_raw.unsafe_set((k + i) * n + col, tmp.unsafe_get(i))
    }
  }
  // Right apply Q_swap to columns k..k+d-1 of T (rows 0..k+d-1)
  for row = 0; row < k + d; row = row + 1 {
    let r_off = row * n + k
    for j = 0; j < d; j = j + 1 {
      let mut s = 0.0
      for r = 0; r < d; r = r + 1 {
        s += t_raw.unsafe_get(r_off + r) * q_raw.unsafe_get(r * d + j)
      }
      tmp.unsafe_set(j, s)
    }
    for j = 0; j < d; j = j + 1 {
      t_raw.unsafe_set(r_off + j, tmp.unsafe_get(j))
    }
  }
  // Explicitly zero sub-block below swapped top-left p2 x p2 block
  for i = p2; i < d; i = i + 1 {
    for j = 0; j < p2; j = j + 1 {
      t_raw.unsafe_set((k + i) * n + (k + j), 0.0)
    }
  }
  // Right apply Q_swap to columns k..k+d-1 of Z (all rows 0..n-1)
  for row = 0; row < n; row = row + 1 {
    let r_off = row * n + k
    for j = 0; j < d; j = j + 1 {
      let mut s = 0.0
      for r = 0; r < d; r = r + 1 {
        s += z_raw.unsafe_get(r_off + r) * q_raw.unsafe_get(r * d + j)
      }
      tmp.unsafe_set(j, s)
    }
    for j = 0; j < d; j = j + 1 {
      z_raw.unsafe_set(r_off + j, tmp.unsafe_get(j))
    }
  }
}

///|
/// Solves the Continuous Algebraic Riccati Equation (CARE):
/// `A^T * P + P * A - P * B * R^{-1} * B^T * P + Q = 0`
/// for the unique symmetric stabilizing solution `P`.
///
/// Uses Real Schur decomposition of the `2n x 2n` Hamiltonian matrix with orthogonal
/// Schur block swapping to isolate the `n`-dimensional stable invariant subspace (`Re(lambda) < 0`),
/// followed by Kleinman-Newton Lyapunov polishing for machine-precision residuals.
pub fn solve_care(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  q : @matrix.Matrix,
  r : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || !q.is_square() || !r.is_square() {
    raise @numeric.InvalidDimension("solve_care: A, Q, R must be square")
  }
  let n = a.rows()
  let m = r.rows()
  if q.rows() != n || b.rows() != n || b.cols() != m {
    raise @numeric.InvalidDimension(
      "solve_care: incompatible matrix dimensions",
    )
  }
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let q_sym = symmetrize_real(q)
  let r_sym = symmetrize_real(r)
  let g = symmetrize_real(b.mat_mul(solve_matrix(r_sym, b.transpose())))
  // Form 2n x 2n Hamiltonian H = [[A, -G], [-Q, -A^T]]
  let n2 = 2 * n
  let ham = @matrix.Matrix::zeros(n2, n2)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      ham.unsafe_set(i, j, a.unsafe_get(i, j))
      ham.unsafe_set(i, n + j, -g.unsafe_get(i, j))
      ham.unsafe_set(n + i, j, -q_sym.unsafe_get(i, j))
      ham.unsafe_set(n + i, n + j, -a.unsafe_get(j, i))
    }
  }
  let dec = schur(ham)
  let t = dec.t
  let z = dec.z
  let blocks = schur_blocks(t)
  // Bubble-sort all blocks with Re(lambda) < 0 to the top-left n x n block
  let mut changed = true
  while changed {
    changed = false
    for bi = 0; bi + 1 < blocks.length(); bi = bi + 1 {
      let (k1, p1) = blocks[bi]
      let (k2, p2) = blocks[bi + 1]
      if schur_block_real_part(t, k1, p1) >= 0.0 &&
        schur_block_real_part(t, k2, p2) < 0.0 {
        swap_schur_blocks(t, z, k1, p1, p2)
        blocks[bi] = (k1, p2)
        blocks[bi + 1] = (k1 + p2, p1)
        changed = true
      }
    }
  }
  // Verify exactly n stable eigenvalues sit in the leading n positions
  let mut stable_dim = 0
  for bi = 0; bi < blocks.length(); bi = bi + 1 {
    let (k0, sz) = blocks[bi]
    if schur_block_real_part(t, k0, sz) < 0.0 {
      stable_dim += sz
    } else {
      break
    }
  }
  if stable_dim != n {
    raise @numeric.NumericalInstability(
      "solve_care: Hamiltonian does not have an n-dimensional stable invariant subspace (found \{stable_dim}, expected \{n})",
    )
  }
  // Extract U1 (top n x n) and U2 (bottom n x n) from first n columns of Z
  let u1 = @matrix.Matrix::zeros(n, n)
  let u2 = @matrix.Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      u1.unsafe_set(i, j, z.unsafe_get(i, j))
      u2.unsafe_set(i, j, z.unsafe_get(n + i, j))
    }
  }
  // Solve P = U2 * U1^{-1} via U1^T * P^T = U2^T
  let mut p = symmetrize_real(
    solve_matrix(u1.transpose(), u2.transpose()).transpose(),
  )
  // Kleinman-Newton Lyapunov polishing (up to 3 steps)
  let at = a.transpose()
  let q_norm = q_sym.frobenius_norm()
  for _polish = 0; _polish < 3; _polish = _polish + 1 {
    let res = at
      .mat_mul(p)
      .add(p.mat_mul(a))
      .sub(p.mat_mul(g).mat_mul(p))
      .add(q_sym)
    let res_norm = res.frobenius_norm()
    if res_norm <=
      1.0e-13 * (1.0 + q_norm + a.frobenius_norm() * p.frobenius_norm()) {
      break
    }
    let a_cl = a.sub(g.mat_mul(p))
    let dp = solve_lyapunov(a_cl.transpose(), -res)
    let p_new = symmetrize_real(p.add(dp))
    let res_new = at
      .mat_mul(p_new)
      .add(p_new.mat_mul(a))
      .sub(p_new.mat_mul(g).mat_mul(p_new))
      .add(q_sym)
    if res_new.frobenius_norm() < res_norm {
      p = p_new
    } else {
      break
    }
  }
  p
}

///|
/// Solves the Discrete Algebraic Riccati Equation (DARE):
/// `A^T * P * A - P - A^T * P * B * (R + B^T * P * B)^{-1} * B^T * P * A + Q = 0`
/// for the symmetric stabilizing solution `P` via the quadratically convergent
/// Structure-preserving Doubling Algorithm (SDA) with discrete Newton-Lyapunov polishing.
pub fn solve_dare(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
  q : @matrix.Matrix,
  r : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || !q.is_square() || !r.is_square() {
    raise @numeric.InvalidDimension("solve_dare: A, Q, R must be square")
  }
  let n = a.rows()
  let m = r.rows()
  if q.rows() != n || b.rows() != n || b.cols() != m {
    raise @numeric.InvalidDimension(
      "solve_dare: incompatible matrix dimensions",
    )
  }
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let q_sym = symmetrize_real(q)
  let r_sym = symmetrize_real(r)
  let bt = b.transpose()
  let at = a.transpose()
  let mut ak = a.copy()
  let mut gk = symmetrize_real(b.mat_mul(solve_matrix(r_sym, bt)))
  let mut hk = q_sym.copy()
  let a0_norm = a.frobenius_norm()
  let mut converged = false
  for _iter = 0; _iter < 60; _iter = _iter + 1 {
    let w = gk.mat_mul(hk)
    let w_raw = w.raw_data()
    for i = 0; i < n; i = i + 1 {
      w_raw.unsafe_set(i * n + i, w_raw.unsafe_get(i * n + i) + 1.0)
    }
    // Factor W ONCE and solve both W * Va = Ak and W * Vg = Gk via lu_solve_multi_raw
    let (w_lu, w_perm, _) = lu_factor_raw(w)
    let va = @matrix.Matrix::zeros(n, n)
    let vg = @matrix.Matrix::zeros(n, n)
    let va_raw = va.raw_data()
    let vg_raw = vg.raw_data()
    let ak_raw = ak.raw_data()
    let gk_raw = gk.raw_data()
    for i = 0; i < n; i = i + 1 {
      let src = w_perm.unsafe_get(i) * n
      let dst = i * n
      for j = 0; j < n; j = j + 1 {
        va_raw.unsafe_set(dst + j, ak_raw.unsafe_get(src + j))
        vg_raw.unsafe_set(dst + j, gk_raw.unsafe_get(src + j))
      }
    }
    lu_solve_multi_raw(w_lu, w_perm, n, va_raw, n)
    lu_solve_multi_raw(w_lu, w_perm, n, vg_raw, n)
    let akt = ak.transpose()
    let ak_next = ak.mat_mul(va)
    let gk_next = symmetrize_real(gk.add(ak.mat_mul(vg).mat_mul(akt)))
    let hk_next = symmetrize_real(hk.add(akt.mat_mul(hk).mat_mul(va)))
    let diff = hk_next.sub(hk).frobenius_norm()
    let h_norm = hk_next.frobenius_norm()
    ak = ak_next
    gk = gk_next
    hk = hk_next
    if diff <= 1.0e-14 * (1.0 + h_norm) &&
      ak.frobenius_norm() <= 1.0e-12 * (1.0 + a0_norm) {
      converged = true
      break
    }
  }
  if !converged {
    // Check if residual is already tiny despite A_k scale
    let pa = hk.mat_mul(a)
    let pb = hk.mat_mul(b)
    let s_mat = r_sym.add(bt.mat_mul(pb))
    let bt_pa = bt.mat_mul(pa)
    let k_gain = solve_matrix(s_mat, bt_pa)
    let res = at
      .mat_mul(pa)
      .sub(hk)
      .sub(bt_pa.transpose().mat_mul(k_gain))
      .add(q_sym)
    if res.frobenius_norm() >
      1.0e-8 * (1.0 + q_sym.frobenius_norm() + hk.frobenius_norm()) {
      raise @numeric.NonConvergence(
        "solve_dare: SDA did not converge within 60 doubling iterations",
      )
    }
  }
  // Discrete Kleinman-Newton polishing (up to 2 steps), reusing pa = P * A and pb = P * B
  let mut p = hk
  let q_norm = q_sym.frobenius_norm()
  for _polish = 0; _polish < 2; _polish = _polish + 1 {
    let pa = p.mat_mul(a)
    let pb = p.mat_mul(b)
    let s_mat = symmetrize_real(r_sym.add(bt.mat_mul(pb)))
    let bt_pa = bt.mat_mul(pa)
    let k_gain = solve_matrix(s_mat, bt_pa)
    let res = at
      .mat_mul(pa)
      .sub(p)
      .sub(bt_pa.transpose().mat_mul(k_gain))
      .add(q_sym)
    let res_norm = res.frobenius_norm()
    if res_norm <= 1.0e-13 * (1.0 + q_norm + p.frobenius_norm()) {
      break
    }
    let a_cl = a.sub(b.mat_mul(k_gain))
    let dp = solve_discrete_lyapunov(a_cl.transpose(), res)
    let p_new = symmetrize_real(p.add(dp))
    let pa_new = p_new.mat_mul(a)
    let pb_new = p_new.mat_mul(b)
    let s_new = symmetrize_real(r_sym.add(bt.mat_mul(pb_new)))
    let bt_pa_new = bt.mat_mul(pa_new)
    let k_new = solve_matrix(s_new, bt_pa_new)
    let res_new = at
      .mat_mul(pa_new)
      .sub(p_new)
      .sub(bt_pa_new.transpose().mat_mul(k_new))
      .add(q_sym)
    if res_new.frobenius_norm() < res_norm {
      p = p_new
    } else {
      break
    }
  }
  p
}
