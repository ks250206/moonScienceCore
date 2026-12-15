///|
/// Dense and banded linear algebra: LU, Cholesky, QR, SVD, symmetric/general eigenvalues,
/// Moore-Penrose pseudoinverse, linear least squares, rank, condition number, and O(N) banded solvers.

///|
/// Result of LU factorization with partial pivoting: `P * A = L * U`.
#derive(Debug)
pub struct LuResult {
  l : @matrix.Matrix
  u : @matrix.Matrix
  perm : Array[Int32]
  sign : Double
}

///|
/// Result of Cholesky factorization: `A = L * L^T`.
#derive(Debug)
pub struct CholeskyResult {
  l : @matrix.Matrix
}

///|
pub fn CholeskyResult::new(l : @matrix.Matrix) -> CholeskyResult {
  { l, }
}

///|
/// Result of reduced QR factorization: `A = Q * R`.
#derive(Debug)
pub struct QrResult {
  q : @matrix.Matrix
  r : @matrix.Matrix
}

///|
pub fn QrResult::new(q : @matrix.Matrix, r : @matrix.Matrix) -> QrResult {
  { q, r, }
}

///|
/// Result of symmetric eigendecomposition: `A * V = V * diag(eigenvalues)`, sorted ascending.
#derive(Debug)
pub struct EighResult {
  eigenvalues : Array[Double]
  eigenvectors : @matrix.Matrix
}

///|
pub fn EighResult::new(
  eigenvalues : Array[Double],
  eigenvectors : @matrix.Matrix,
) -> EighResult {
  { eigenvalues, eigenvectors, }
}

///|
/// Result of thin Singular Value Decomposition: `A = U * diag(s) * Vt`, sorted descending.
#derive(Debug)
pub struct SvdResult {
  u : @matrix.Matrix
  s : Array[Double]
  vt : @matrix.Matrix
}

///|
pub fn SvdResult::new(
  u : @matrix.Matrix,
  s : Array[Double],
  vt : @matrix.Matrix,
) -> SvdResult {
  { u, s, vt, }
}

///|
/// Result of linear least-squares `min ||A*x - b||_2`.
#derive(Debug)
pub struct LstsqResult {
  x : Array[Double]
  residual_norm : Double
  rank : Int32
  singular_values : Array[Double]
}

///|
/// Internal in-place LU factorization on a single flat row-major buffer `w` (`n x n`).
/// Uses Level-3 right-looking blocked LU (`nb = 32`) calling `@matrix.dgemm_raw` when `n >= 64`.
fn lu_factor_raw(
  a : @matrix.Matrix,
) -> (FixedArray[Double], Array[Int32], Double) raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("lu: matrix must be square")
  }
  let n = a.rows()
  let w = a.raw_data().copy()
  let perm = Array::makei(n, fn(i) { i })
  let mut sign = 1.0
  if n == 0 {
    return (w, perm, sign)
  }
  // Row-major column max scan for scale-invariant pivot tolerance
  let init_col_max = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < n; j = j + 1 {
      let v = w.unsafe_get(ri + j).abs()
      if v > init_col_max.unsafe_get(j) {
        init_col_max.unsafe_set(j, v)
      }
    }
  }
  if n >= 128 {
    // Level-3 blocked LU (nb = 32) calling fast GEMM for trailing updates
    let nb = 32
    let l21 = FixedArray::make(n * nb, 0.0)
    let u12 = FixedArray::make(nb * n, 0.0)
    let upd = FixedArray::make(n * n, 0.0)
    let mut k0 = 0
    while k0 < n {
      let k_end = if k0 + nb < n { k0 + nb } else { n }
      let kb = k_end - k0
      // 1. Panel factorization of columns [k0..k_end)
      for k = k0; k < k_end; k = k + 1 {
        let mut piv = k
        let mut max_val = w.unsafe_get(k * n + k).abs()
        for i = k + 1; i < n; i = i + 1 {
          let v = w.unsafe_get(i * n + k).abs()
          if v > max_val {
            max_val = v
            piv = i
          }
        }
        let piv_tol = @cmp.maximum(
          1.0e-15 * init_col_max.unsafe_get(k),
          1.0e-300,
        )
        if max_val <= piv_tol {
          raise @numeric.SingularMatrix("lu: matrix is singular at column \{k}")
        }
        let rk = k * n
        if piv != k {
          let rp = piv * n
          for j = 0; j < n; j = j + 1 {
            let tmp = w.unsafe_get(rk + j)
            w.unsafe_set(rk + j, w.unsafe_get(rp + j))
            w.unsafe_set(rp + j, tmp)
          }
          let ptmp = perm[k]
          perm[k] = perm[piv]
          perm[piv] = ptmp
          sign = -sign
        }
        let inv_diag = 1.0 / w.unsafe_get(rk + k)
        for i = k + 1; i < n; i = i + 1 {
          let ri = i * n
          let factor = w.unsafe_get(ri + k) * inv_diag
          w.unsafe_set(ri + k, factor)
          if factor != 0.0 {
            for j = k + 1; j < k_end; j = j + 1 {
              w.unsafe_set(
                ri + j,
                w.unsafe_get(ri + j) - factor * w.unsafe_get(rk + j),
              )
            }
          }
        }
      }
      if k_end < n {
        let rem = n - k_end
        // 2. Solve L11 * U12 = A12 in-place (row-major)
        for i = 1; i < kb; i = i + 1 {
          let ri = (k0 + i) * n
          for p = 0; p < i; p = p + 1 {
            let lip = w.unsafe_get(ri + k0 + p)
            if lip != 0.0 {
              let rp = (k0 + p) * n
              for j = k_end; j < n; j = j + 1 {
                w.unsafe_set(
                  ri + j,
                  w.unsafe_get(ri + j) - lip * w.unsafe_get(rp + j),
                )
              }
            }
          }
        }
        // 3. Trailing update A22 -= L21 * U12 via fast GEMM
        for i = 0; i < rem; i = i + 1 {
          let src = (k_end + i) * n + k0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            l21.unsafe_set(dst + p, w.unsafe_get(src + p))
          }
        }
        for p = 0; p < kb; p = p + 1 {
          let src = (k0 + p) * n + k_end
          let dst = p * rem
          for j = 0; j < rem; j = j + 1 {
            u12.unsafe_set(dst + j, w.unsafe_get(src + j))
          }
        }
        @matrix.dgemm_raw(rem, rem, kb, 1.0, l21, u12, 0.0, upd)
        for i = 0; i < rem; i = i + 1 {
          let dst = (k_end + i) * n + k_end
          let src = i * rem
          for j = 0; j < rem; j = j + 1 {
            w.unsafe_set(
              dst + j,
              w.unsafe_get(dst + j) - upd.unsafe_get(src + j),
            )
          }
        }
      }
      k0 += nb
    }
  } else {
    // Unblocked row-major LU for small/medium matrices using a non-aliasing pivot row buffer
    let piv_row = FixedArray::make(n, 0.0)
    for k = 0; k < n; k = k + 1 {
      let mut piv = k
      let mut max_val = w.unsafe_get(k * n + k).abs()
      for i = k + 1; i < n; i = i + 1 {
        let v = w.unsafe_get(i * n + k).abs()
        if v > max_val {
          max_val = v
          piv = i
        }
      }
      let piv_tol = @cmp.maximum(1.0e-15 * init_col_max.unsafe_get(k), 1.0e-300)
      if max_val <= piv_tol {
        raise @numeric.SingularMatrix("lu: matrix is singular at column \{k}")
      }
      let rk = k * n
      if piv != k {
        let rp = piv * n
        for j = 0; j < n; j = j + 1 {
          let tmp = w.unsafe_get(rk + j)
          w.unsafe_set(rk + j, w.unsafe_get(rp + j))
          w.unsafe_set(rp + j, tmp)
        }
        let ptmp = perm[k]
        perm[k] = perm[piv]
        perm[piv] = ptmp
        sign = -sign
      }
      let inv_diag = 1.0 / w.unsafe_get(rk + k)
      for j = k + 1; j < n; j = j + 1 {
        piv_row.unsafe_set(j, w.unsafe_get(rk + j))
      }
      for i = k + 1; i < n; i = i + 1 {
        let ri = i * n
        let factor = w.unsafe_get(ri + k) * inv_diag
        w.unsafe_set(ri + k, factor)
        if factor != 0.0 {
          let mut j = k + 1
          while j + 3 < n {
            w.unsafe_set(
              ri + j,
              w.unsafe_get(ri + j) - factor * piv_row.unsafe_get(j),
            )
            w.unsafe_set(
              ri + j + 1,
              w.unsafe_get(ri + j + 1) - factor * piv_row.unsafe_get(j + 1),
            )
            w.unsafe_set(
              ri + j + 2,
              w.unsafe_get(ri + j + 2) - factor * piv_row.unsafe_get(j + 2),
            )
            w.unsafe_set(
              ri + j + 3,
              w.unsafe_get(ri + j + 3) - factor * piv_row.unsafe_get(j + 3),
            )
            j += 4
          }
          while j < n {
            w.unsafe_set(
              ri + j,
              w.unsafe_get(ri + j) - factor * piv_row.unsafe_get(j),
            )
            j += 1
          }
        }
      }
    }
  }
  (w, perm, sign)
}

///|
/// Row-major multi-RHS triangular solve `L * U * X = P * B` on a packed `lu_raw` buffer.
/// Uses Level-3 blocked TRSM (`nb = 8/32`) via `@matrix.dgemm_raw` when `n >= 32 && k >= 16`
/// with 4-way unrolled non-aliasing pivot row copies (`row_p`) in panel sweeps.
fn lu_solve_multi_raw(
  lu_raw : FixedArray[Double],
  perm : Array[Int32],
  n : Int32,
  x_raw : FixedArray[Double],
  k : Int32,
) -> Unit raise @numeric.NumericError {
  let row_p = FixedArray::make(k, 0.0)
  if n >= 32 && k >= 16 {
    let nb = if n >= 128 { 32 } else { 8 }
    let blk_a = FixedArray::make(n * nb, 0.0)
    let blk_x = FixedArray::make(nb * k, 0.0)
    let upd = FixedArray::make(n * k, 0.0)
    // Blocked forward substitution: L * Y = X_permuted (L has unit diagonal)
    let mut k0 = 0
    while k0 < n {
      let k_end = if k0 + nb < n { k0 + nb } else { n }
      let kb = k_end - k0
      // Right-looking diagonal panel with 4-way unrolled non-aliasing row_p
      for p = k0; p < k_end - 1; p = p + 1 {
        let rp_x = p * k
        for j = 0; j < k; j = j + 1 {
          row_p.unsafe_set(j, x_raw.unsafe_get(rp_x + j))
        }
        for i = p + 1; i < k_end; i = i + 1 {
          let lip = lu_raw.unsafe_get(i * n + p)
          if lip != 0.0 {
            let ri_x = i * k
            let mut j = 0
            while j + 3 < k {
              x_raw.unsafe_set(
                ri_x + j,
                x_raw.unsafe_get(ri_x + j) - lip * row_p.unsafe_get(j),
              )
              x_raw.unsafe_set(
                ri_x + j + 1,
                x_raw.unsafe_get(ri_x + j + 1) - lip * row_p.unsafe_get(j + 1),
              )
              x_raw.unsafe_set(
                ri_x + j + 2,
                x_raw.unsafe_get(ri_x + j + 2) - lip * row_p.unsafe_get(j + 2),
              )
              x_raw.unsafe_set(
                ri_x + j + 3,
                x_raw.unsafe_get(ri_x + j + 3) - lip * row_p.unsafe_get(j + 3),
              )
              j += 4
            }
            while j < k {
              x_raw.unsafe_set(
                ri_x + j,
                x_raw.unsafe_get(ri_x + j) - lip * row_p.unsafe_get(j),
              )
              j += 1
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
            blk_a.unsafe_set(dst + p, lu_raw.unsafe_get(src + p))
          }
        }
        let x_src_base = k0 * k
        let x_cnt = kb * k
        for idx = 0; idx < x_cnt; idx = idx + 1 {
          blk_x.unsafe_set(idx, x_raw.unsafe_get(x_src_base + idx))
        }
        @matrix.dgemm_raw(rem, k, kb, 1.0, blk_a, blk_x, 0.0, upd)
        let x_dst_base = k_end * k
        let u_cnt = rem * k
        let mut idx = 0
        while idx + 3 < u_cnt {
          x_raw.unsafe_set(
            x_dst_base + idx,
            x_raw.unsafe_get(x_dst_base + idx) - upd.unsafe_get(idx),
          )
          x_raw.unsafe_set(
            x_dst_base + idx + 1,
            x_raw.unsafe_get(x_dst_base + idx + 1) - upd.unsafe_get(idx + 1),
          )
          x_raw.unsafe_set(
            x_dst_base + idx + 2,
            x_raw.unsafe_get(x_dst_base + idx + 2) - upd.unsafe_get(idx + 2),
          )
          x_raw.unsafe_set(
            x_dst_base + idx + 3,
            x_raw.unsafe_get(x_dst_base + idx + 3) - upd.unsafe_get(idx + 3),
          )
          idx += 4
        }
        while idx < u_cnt {
          x_raw.unsafe_set(
            x_dst_base + idx,
            x_raw.unsafe_get(x_dst_base + idx) - upd.unsafe_get(idx),
          )
          idx += 1
        }
      }
      k0 += nb
    }
    // Blocked backward substitution: U * X = Y
    let mut b_end = n
    while b_end > 0 {
      let b0 = if b_end - nb > 0 { b_end - nb } else { 0 }
      let kb = b_end - b0
      // Right-looking diagonal panel with 4-way unrolled non-aliasing row_p
      for p = b_end - 1; p >= b0; p = p - 1 {
        let rp_lu = p * n
        let diag = lu_raw.unsafe_get(rp_lu + p)
        if diag.abs() <= 1.0e-300 {
          raise @numeric.SingularMatrix("lu_solve_multi: zero diagonal in U")
        }
        let inv_d = 1.0 / diag
        let rp_x = p * k
        for j = 0; j < k; j = j + 1 {
          let v = x_raw.unsafe_get(rp_x + j) * inv_d
          x_raw.unsafe_set(rp_x + j, v)
          row_p.unsafe_set(j, v)
        }
        for i = b0; i < p; i = i + 1 {
          let uip = lu_raw.unsafe_get(i * n + p)
          if uip != 0.0 {
            let ri_x = i * k
            let mut j = 0
            while j + 3 < k {
              x_raw.unsafe_set(
                ri_x + j,
                x_raw.unsafe_get(ri_x + j) - uip * row_p.unsafe_get(j),
              )
              x_raw.unsafe_set(
                ri_x + j + 1,
                x_raw.unsafe_get(ri_x + j + 1) - uip * row_p.unsafe_get(j + 1),
              )
              x_raw.unsafe_set(
                ri_x + j + 2,
                x_raw.unsafe_get(ri_x + j + 2) - uip * row_p.unsafe_get(j + 2),
              )
              x_raw.unsafe_set(
                ri_x + j + 3,
                x_raw.unsafe_get(ri_x + j + 3) - uip * row_p.unsafe_get(j + 3),
              )
              j += 4
            }
            while j < k {
              x_raw.unsafe_set(
                ri_x + j,
                x_raw.unsafe_get(ri_x + j) - uip * row_p.unsafe_get(j),
              )
              j += 1
            }
          }
        }
      }
      if b0 > 0 {
        for i = 0; i < b0; i = i + 1 {
          let src = i * n + b0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            blk_a.unsafe_set(dst + p, lu_raw.unsafe_get(src + p))
          }
        }
        let x_src_base = b0 * k
        let x_cnt = kb * k
        for idx = 0; idx < x_cnt; idx = idx + 1 {
          blk_x.unsafe_set(idx, x_raw.unsafe_get(x_src_base + idx))
        }
        // Directly accumulate X[0..b0, :] -= U12 * X[b0..b_end, :] with zero extra buffer copy
        @matrix.dgemm_raw(b0, k, kb, -1.0, blk_a, blk_x, 1.0, x_raw)
      }
      b_end = b0
    }
    ignore(perm)
    return
  }
  // Unblocked right-looking forward substitution: L * Y = X_permuted (4-way unrolled)
  for p = 0; p < n - 1; p = p + 1 {
    let rp_x = p * k
    for j = 0; j < k; j = j + 1 {
      row_p.unsafe_set(j, x_raw.unsafe_get(rp_x + j))
    }
    for i = p + 1; i < n; i = i + 1 {
      let lip = lu_raw.unsafe_get(i * n + p)
      if lip != 0.0 {
        let ri_x = i * k
        let mut j = 0
        while j + 3 < k {
          x_raw.unsafe_set(
            ri_x + j,
            x_raw.unsafe_get(ri_x + j) - lip * row_p.unsafe_get(j),
          )
          x_raw.unsafe_set(
            ri_x + j + 1,
            x_raw.unsafe_get(ri_x + j + 1) - lip * row_p.unsafe_get(j + 1),
          )
          x_raw.unsafe_set(
            ri_x + j + 2,
            x_raw.unsafe_get(ri_x + j + 2) - lip * row_p.unsafe_get(j + 2),
          )
          x_raw.unsafe_set(
            ri_x + j + 3,
            x_raw.unsafe_get(ri_x + j + 3) - lip * row_p.unsafe_get(j + 3),
          )
          j += 4
        }
        while j < k {
          x_raw.unsafe_set(
            ri_x + j,
            x_raw.unsafe_get(ri_x + j) - lip * row_p.unsafe_get(j),
          )
          j += 1
        }
      }
    }
  }
  // Unblocked right-looking backward substitution: U * X = Y (4-way unrolled)
  for p = n - 1; p >= 0; p = p - 1 {
    let rp_lu = p * n
    let diag = lu_raw.unsafe_get(rp_lu + p)
    if diag.abs() <= 1.0e-300 {
      raise @numeric.SingularMatrix("lu_solve_multi: zero diagonal in U")
    }
    let inv_d = 1.0 / diag
    let rp_x = p * k
    for j = 0; j < k; j = j + 1 {
      let v = x_raw.unsafe_get(rp_x + j) * inv_d
      x_raw.unsafe_set(rp_x + j, v)
      row_p.unsafe_set(j, v)
    }
    for i = 0; i < p; i = i + 1 {
      let uip = lu_raw.unsafe_get(i * n + p)
      if uip != 0.0 {
        let ri_x = i * k
        let mut j = 0
        while j + 3 < k {
          x_raw.unsafe_set(
            ri_x + j,
            x_raw.unsafe_get(ri_x + j) - uip * row_p.unsafe_get(j),
          )
          x_raw.unsafe_set(
            ri_x + j + 1,
            x_raw.unsafe_get(ri_x + j + 1) - uip * row_p.unsafe_get(j + 1),
          )
          x_raw.unsafe_set(
            ri_x + j + 2,
            x_raw.unsafe_get(ri_x + j + 2) - uip * row_p.unsafe_get(j + 2),
          )
          x_raw.unsafe_set(
            ri_x + j + 3,
            x_raw.unsafe_get(ri_x + j + 3) - uip * row_p.unsafe_get(j + 3),
          )
          j += 4
        }
        while j < k {
          x_raw.unsafe_set(
            ri_x + j,
            x_raw.unsafe_get(ri_x + j) - uip * row_p.unsafe_get(j),
          )
          j += 1
        }
      }
    }
  }
  ignore(perm)
}

///|
/// LU decomposition with partial pivoting for a square matrix `a`.
pub fn lu(a : @matrix.Matrix) -> LuResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("lu: matrix must be square")
  }
  let n = a.rows()
  let (w, perm, sign) = lu_factor_raw(a)
  let l = @matrix.Matrix::identity(n)
  let u = @matrix.Matrix::zeros(n, n)
  let l_raw = l.raw_data()
  let u_raw = u.raw_data()
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < i; j = j + 1 {
      l_raw.unsafe_set(ri + j, w.unsafe_get(ri + j))
    }
    for j = i; j < n; j = j + 1 {
      u_raw.unsafe_set(ri + j, w.unsafe_get(ri + j))
    }
  }
  { l, u, perm, sign, }
}

///|
/// Solves `A * x = b` using a precomputed LU factorization.
pub fn lu_solve(
  fac : LuResult,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = fac.l.rows()
  if b.length() != n {
    raise @numeric.InvalidDimension(
      "lu_solve: RHS length \{b.length()} != matrix size \{n}",
    )
  }
  let l_raw = fac.l.raw_data()
  let u_raw = fac.u.raw_data()
  // Forward substitution: L * y = P * b
  let y = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    let mut sum = b.unsafe_get(fac.perm.unsafe_get(i))
    for j = 0; j < i; j = j + 1 {
      sum -= l_raw.unsafe_get(ri + j) * y.unsafe_get(j)
    }
    y.unsafe_set(i, sum)
  }
  // Backward substitution: U * x = y
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let mut sum = y.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      sum -= u_raw.unsafe_get(ri + j) * x.unsafe_get(j)
    }
    let diag = u_raw.unsafe_get(ri + i)
    if diag.abs() <= 1.0e-300 {
      raise @numeric.SingularMatrix("lu_solve: zero diagonal in U")
    }
    x.unsafe_set(i, sum / diag)
  }
  x
}

///|
/// Solves the square linear system `A * x = b`.
/// Dispatches to LAPACK `dgesv` when available and `n >= 24`, Level-3 blocked LU when `n >= 64`,
/// and single-buffer in-place LU for smaller sizes.
pub fn solve(
  a : @matrix.Matrix,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("solve: matrix must be square")
  }
  let n = a.rows()
  if b.length() != n {
    raise @numeric.InvalidDimension(
      "solve: RHS length \{b.length()} != matrix size \{n}",
    )
  }
  if n == 0 {
    return []
  }
  if n >= 64 {
    let (w, perm, _) = lu_factor_raw(a)
    let y = FixedArray::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      let mut s = b.unsafe_get(perm.unsafe_get(i))
      for j = 0; j < i; j = j + 1 {
        s -= w.unsafe_get(ri + j) * y.unsafe_get(j)
      }
      y.unsafe_set(i, s)
    }
    let x = Array::make(n, 0.0)
    for i = n - 1; i >= 0; i = i - 1 {
      let ri = i * n
      let mut s = y.unsafe_get(i)
      let mut j = i + 1
      while j + 3 < n {
        s -= w.unsafe_get(ri + j) * x.unsafe_get(j) +
          w.unsafe_get(ri + j + 1) * x.unsafe_get(j + 1) +
          w.unsafe_get(ri + j + 2) * x.unsafe_get(j + 2) +
          w.unsafe_get(ri + j + 3) * x.unsafe_get(j + 3)
        j += 4
      }
      while j < n {
        s -= w.unsafe_get(ri + j) * x.unsafe_get(j)
        j += 1
      }
      x.unsafe_set(i, s / w.unsafe_get(ri + i))
    }
    return x
  }
  let w = a.raw_data().copy()
  let rhs = FixedArray::makei(n, fn(i) { b.unsafe_get(i) })
  let init_col_max = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < n; j = j + 1 {
      let v = w.unsafe_get(ri + j).abs()
      if v > init_col_max.unsafe_get(j) {
        init_col_max.unsafe_set(j, v)
      }
    }
  }
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let mut max_val = w.unsafe_get(k * n + k).abs()
    for i = k + 1; i < n; i = i + 1 {
      let v = w.unsafe_get(i * n + k).abs()
      if v > max_val {
        max_val = v
        piv = i
      }
    }
    let piv_tol = @cmp.maximum(1.0e-15 * init_col_max.unsafe_get(k), 1.0e-300)
    if max_val <= piv_tol {
      raise @numeric.SingularMatrix("solve: matrix is singular at column \{k}")
    }
    let rk = k * n
    if piv != k {
      let rp = piv * n
      for j = k; j < n; j = j + 1 {
        let tmp = w.unsafe_get(rk + j)
        w.unsafe_set(rk + j, w.unsafe_get(rp + j))
        w.unsafe_set(rp + j, tmp)
      }
      let bt = rhs.unsafe_get(k)
      rhs.unsafe_set(k, rhs.unsafe_get(piv))
      rhs.unsafe_set(piv, bt)
    }
    let inv_diag = 1.0 / w.unsafe_get(rk + k)
    let rhs_k = rhs.unsafe_get(k)
    for i = k + 1; i < n; i = i + 1 {
      let ri = i * n
      let factor = w.unsafe_get(ri + k) * inv_diag
      if factor != 0.0 {
        let mut j = k + 1
        while j + 3 < n {
          w.unsafe_set(
            ri + j,
            w.unsafe_get(ri + j) - factor * w.unsafe_get(rk + j),
          )
          w.unsafe_set(
            ri + j + 1,
            w.unsafe_get(ri + j + 1) - factor * w.unsafe_get(rk + j + 1),
          )
          w.unsafe_set(
            ri + j + 2,
            w.unsafe_get(ri + j + 2) - factor * w.unsafe_get(rk + j + 2),
          )
          w.unsafe_set(
            ri + j + 3,
            w.unsafe_get(ri + j + 3) - factor * w.unsafe_get(rk + j + 3),
          )
          j += 4
        }
        while j < n {
          w.unsafe_set(
            ri + j,
            w.unsafe_get(ri + j) - factor * w.unsafe_get(rk + j),
          )
          j += 1
        }
        rhs.unsafe_set(i, rhs.unsafe_get(i) - factor * rhs_k)
      }
    }
  }
  // Back substitution directly on upper triangle of w
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let mut s = rhs.unsafe_get(i)
    let mut j = i + 1
    while j + 3 < n {
      s -= w.unsafe_get(ri + j) * x.unsafe_get(j) +
        w.unsafe_get(ri + j + 1) * x.unsafe_get(j + 1) +
        w.unsafe_get(ri + j + 2) * x.unsafe_get(j + 2) +
        w.unsafe_get(ri + j + 3) * x.unsafe_get(j + 3)
      j += 4
    }
    while j < n {
      s -= w.unsafe_get(ri + j) * x.unsafe_get(j)
      j += 1
    }
    x.unsafe_set(i, s / w.unsafe_get(ri + i))
  }
  x
}

///|
/// Solves `A * x = b` returning a `@vector.Vector`.
pub fn solve_vector(
  a : @matrix.Matrix,
  b : @vector.Vector,
) -> @vector.Vector raise @numeric.NumericError {
  @vector.Vector::new(solve(a, b.to_array()))
}

///|
/// Determinant of a square matrix via LU decomposition.
pub fn det(a : @matrix.Matrix) -> Double raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("det: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return 1.0
  }
  try {
    let (w, _, sign) = lu_factor_raw(a)
    let mut prod = sign
    for i = 0; i < n; i = i + 1 {
      prod *= w.unsafe_get(i * n + i)
    }
    prod
  } catch {
    @numeric.SingularMatrix(_) => 0.0
    e => raise e
  }
}

///|
/// Inverse of a square non-singular matrix via LU decomposition (`P * A = L * U`),
/// triangular inversions `L^-1`, `U^-1`, and `A^-1 = U^-1 * L^-1 * P`.
/// Uses native SIMD/BLAS `dgemm_fast` for `U^-1 * L^-1` on native targets (`n >= 24`),
/// and a structure-exploiting triangular product (`2/3 n^3` FLOPs) on pure targets.
pub fn inv(a : @matrix.Matrix) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("inv: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let (w, perm, _) = lu_factor_raw(a)
  let l_inv = FixedArray::make(n * n, 0.0)
  let u_inv = FixedArray::make(n * n, 0.0)
  let row_buf = FixedArray::make(n, 0.0)
  // 1. Invert unit lower triangular L: L * L_inv = I (row-major, non-aliasing row_buf)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    l_inv.unsafe_set(ri + i, 1.0)
    if i == 0 {
      continue
    }
    for j = 0; j < i; j = j + 1 {
      row_buf.unsafe_set(j, -w.unsafe_get(ri + j))
    }
    for p = 1; p < i; p = p + 1 {
      let lip = w.unsafe_get(ri + p)
      if lip != 0.0 {
        let rp = p * n
        let mut j = 0
        while j + 3 < p {
          row_buf.unsafe_set(
            j,
            row_buf.unsafe_get(j) - lip * l_inv.unsafe_get(rp + j),
          )
          row_buf.unsafe_set(
            j + 1,
            row_buf.unsafe_get(j + 1) - lip * l_inv.unsafe_get(rp + j + 1),
          )
          row_buf.unsafe_set(
            j + 2,
            row_buf.unsafe_get(j + 2) - lip * l_inv.unsafe_get(rp + j + 2),
          )
          row_buf.unsafe_set(
            j + 3,
            row_buf.unsafe_get(j + 3) - lip * l_inv.unsafe_get(rp + j + 3),
          )
          j += 4
        }
        while j < p {
          row_buf.unsafe_set(
            j,
            row_buf.unsafe_get(j) - lip * l_inv.unsafe_get(rp + j),
          )
          j += 1
        }
      }
    }
    for j = 0; j < i; j = j + 1 {
      l_inv.unsafe_set(ri + j, row_buf.unsafe_get(j))
    }
  }
  // 2. Invert upper triangular U: U * U_inv = I (row-major, non-aliasing row_buf)
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let diag = w.unsafe_get(ri + i)
    if diag.abs() <= 1.0e-300 {
      raise @numeric.SingularMatrix("inv: zero diagonal in U")
    }
    let inv_d = 1.0 / diag
    u_inv.unsafe_set(ri + i, inv_d)
    if i == n - 1 {
      continue
    }
    for j = i + 1; j < n; j = j + 1 {
      row_buf.unsafe_set(j, 0.0)
    }
    for p = i + 1; p < n; p = p + 1 {
      let uip = -w.unsafe_get(ri + p) * inv_d
      if uip != 0.0 {
        let rp = p * n
        let mut j = p
        while j + 3 < n {
          row_buf.unsafe_set(
            j,
            row_buf.unsafe_get(j) + uip * u_inv.unsafe_get(rp + j),
          )
          row_buf.unsafe_set(
            j + 1,
            row_buf.unsafe_get(j + 1) + uip * u_inv.unsafe_get(rp + j + 1),
          )
          row_buf.unsafe_set(
            j + 2,
            row_buf.unsafe_get(j + 2) + uip * u_inv.unsafe_get(rp + j + 2),
          )
          row_buf.unsafe_set(
            j + 3,
            row_buf.unsafe_get(j + 3) + uip * u_inv.unsafe_get(rp + j + 3),
          )
          j += 4
        }
        while j < n {
          row_buf.unsafe_set(
            j,
            row_buf.unsafe_get(j) + uip * u_inv.unsafe_get(rp + j),
          )
          j += 1
        }
      }
    }
    for j = i + 1; j < n; j = j + 1 {
      u_inv.unsafe_set(ri + j, row_buf.unsafe_get(j))
    }
  }
  // 3. Multiply Z = U^-1 * L^-1 and apply column permutation A^-1[:, perm[j]] = Z[:, j]
  let out = @matrix.Matrix::zeros(n, n)
  let out_raw = out.raw_data()
  if n >= 24 && @accel.dgemm_fast(n, n, n, 1.0, u_inv, l_inv, 0.0, out_raw) == 0 {
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      for j = 0; j < n; j = j + 1 {
        row_buf.unsafe_set(j, out_raw.unsafe_get(ri + j))
      }
      for j = 0; j < n; j = j + 1 {
        out_raw.unsafe_set(ri + perm.unsafe_get(j), row_buf.unsafe_get(j))
      }
    }
  } else {
    // Exploit upper * unit-lower triangular structure: Z[i, j] = sum_{p=max(i,j)}^{n-1} U_inv[i,p] * L_inv[p,j]
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      for j = 0; j < n; j = j + 1 {
        row_buf.unsafe_set(j, 0.0)
      }
      for p = i; p < n; p = p + 1 {
        let uip = u_inv.unsafe_get(ri + p)
        if uip != 0.0 {
          row_buf.unsafe_set(p, row_buf.unsafe_get(p) + uip)
          let rp = p * n
          let mut j = 0
          while j + 3 < p {
            row_buf.unsafe_set(
              j,
              row_buf.unsafe_get(j) + uip * l_inv.unsafe_get(rp + j),
            )
            row_buf.unsafe_set(
              j + 1,
              row_buf.unsafe_get(j + 1) + uip * l_inv.unsafe_get(rp + j + 1),
            )
            row_buf.unsafe_set(
              j + 2,
              row_buf.unsafe_get(j + 2) + uip * l_inv.unsafe_get(rp + j + 2),
            )
            row_buf.unsafe_set(
              j + 3,
              row_buf.unsafe_get(j + 3) + uip * l_inv.unsafe_get(rp + j + 3),
            )
            j += 4
          }
          while j < p {
            row_buf.unsafe_set(
              j,
              row_buf.unsafe_get(j) + uip * l_inv.unsafe_get(rp + j),
            )
            j += 1
          }
        }
      }
      for j = 0; j < n; j = j + 1 {
        out_raw.unsafe_set(ri + perm.unsafe_get(j), row_buf.unsafe_get(j))
      }
    }
  }
  out
}

///|
/// Cholesky decomposition `A = L * L^T` for symmetric positive definite matrices.
/// Uses Level-3 blocked Cholesky (`nb = 32`) when `n >= 160`, and 4-way unrolled row-major
/// Cholesky with cached inverse diagonals for smaller sizes.
pub fn cholesky(
  a : @matrix.Matrix,
) -> CholeskyResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("cholesky: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return { l: @matrix.Matrix::zeros(0, 0), }
  }
  let l = @matrix.Matrix::zeros(n, n)
  let l_raw = l.raw_data()
  let a_raw = a.raw_data()
  let inv_diag = FixedArray::make(n, 0.0)
  if n >= 160 {
    // Copy lower triangle of A into L
    for i = 0; i < n; i = i + 1 {
      let ri = i * n
      for j = 0; j <= i; j = j + 1 {
        l_raw.unsafe_set(ri + j, a_raw.unsafe_get(ri + j))
      }
    }
    // Level-3 right-looking blocked Cholesky (nb = 32)
    let nb = 32
    let l21 = FixedArray::make(n * nb, 0.0)
    let l21t = FixedArray::make(nb * n, 0.0)
    let upd = FixedArray::make(n * n, 0.0)
    let mut k0 = 0
    while k0 < n {
      let k_end = if k0 + nb < n { k0 + nb } else { n }
      let kb = k_end - k0
      // 1. Unblocked Cholesky on diagonal block L11
      for i = k0; i < k_end; i = i + 1 {
        let ri = i * n
        for j = k0; j <= i; j = j + 1 {
          let rj = j * n
          let mut sum = l_raw.unsafe_get(ri + j)
          for p = k0; p < j; p = p + 1 {
            sum -= l_raw.unsafe_get(ri + p) * l_raw.unsafe_get(rj + p)
          }
          if i == j {
            if sum <= 0.0 {
              raise @numeric.NotPositiveDefinite(
                "cholesky: non-positive pivot \{sum} at index \{i}",
              )
            }
            let d = sum.sqrt()
            l_raw.unsafe_set(ri + j, d)
            inv_diag.unsafe_set(i, 1.0 / d)
          } else {
            l_raw.unsafe_set(ri + j, sum * inv_diag.unsafe_get(j))
          }
        }
      }
      if k_end < n {
        let rem = n - k_end
        // 2. Triangular solve L21 * L11^T = A21
        for i = k_end; i < n; i = i + 1 {
          let ri = i * n
          for j = k0; j < k_end; j = j + 1 {
            let rj = j * n
            let mut s0 = 0.0
            let mut s1 = 0.0
            let mut s2 = 0.0
            let mut s3 = 0.0
            let mut p = k0
            while p + 3 < j {
              s0 += l_raw.unsafe_get(ri + p) * l_raw.unsafe_get(rj + p)
              s1 += l_raw.unsafe_get(ri + p + 1) * l_raw.unsafe_get(rj + p + 1)
              s2 += l_raw.unsafe_get(ri + p + 2) * l_raw.unsafe_get(rj + p + 2)
              s3 += l_raw.unsafe_get(ri + p + 3) * l_raw.unsafe_get(rj + p + 3)
              p += 4
            }
            let mut sum = l_raw.unsafe_get(ri + j) - (s0 + s1 + (s2 + s3))
            while p < j {
              sum -= l_raw.unsafe_get(ri + p) * l_raw.unsafe_get(rj + p)
              p += 1
            }
            l_raw.unsafe_set(ri + j, sum * inv_diag.unsafe_get(j))
          }
        }
        // 3. Trailing symmetric rank-k update A22 -= L21 * L21^T via fast GEMM
        for i = 0; i < rem; i = i + 1 {
          let src = (k_end + i) * n + k0
          let dst = i * kb
          for p = 0; p < kb; p = p + 1 {
            let v = l_raw.unsafe_get(src + p)
            l21.unsafe_set(dst + p, v)
            l21t.unsafe_set(p * rem + i, v)
          }
        }
        @matrix.dgemm_raw(rem, rem, kb, 1.0, l21, l21t, 0.0, upd)
        for i = 0; i < rem; i = i + 1 {
          let dst = (k_end + i) * n + k_end
          let src = i * rem
          for j = 0; j <= i; j = j + 1 {
            l_raw.unsafe_set(
              dst + j,
              l_raw.unsafe_get(dst + j) - upd.unsafe_get(src + j),
            )
          }
        }
      }
      k0 += nb
    }
    return { l, }
  }
  // Unblocked 4-way unrolled row-major Cholesky with cached reciprocal pivots
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < i; j = j + 1 {
      let rj = j * n
      let mut s0 = 0.0
      let mut s1 = 0.0
      let mut s2 = 0.0
      let mut s3 = 0.0
      let mut k = 0
      while k + 3 < j {
        s0 += l_raw.unsafe_get(ri + k) * l_raw.unsafe_get(rj + k)
        s1 += l_raw.unsafe_get(ri + k + 1) * l_raw.unsafe_get(rj + k + 1)
        s2 += l_raw.unsafe_get(ri + k + 2) * l_raw.unsafe_get(rj + k + 2)
        s3 += l_raw.unsafe_get(ri + k + 3) * l_raw.unsafe_get(rj + k + 3)
        k += 4
      }
      let mut sum = a_raw.unsafe_get(ri + j) - (s0 + s1 + (s2 + s3))
      while k < j {
        sum -= l_raw.unsafe_get(ri + k) * l_raw.unsafe_get(rj + k)
        k += 1
      }
      l_raw.unsafe_set(ri + j, sum * inv_diag.unsafe_get(j))
    }
    let mut d0 = 0.0
    let mut d1 = 0.0
    let mut d2 = 0.0
    let mut d3 = 0.0
    let mut k = 0
    while k + 3 < i {
      let v0 = l_raw.unsafe_get(ri + k)
      let v1 = l_raw.unsafe_get(ri + k + 1)
      let v2 = l_raw.unsafe_get(ri + k + 2)
      let v3 = l_raw.unsafe_get(ri + k + 3)
      d0 += v0 * v0
      d1 += v1 * v1
      d2 += v2 * v2
      d3 += v3 * v3
      k += 4
    }
    let mut diag = a_raw.unsafe_get(ri + i) - (d0 + d1 + (d2 + d3))
    while k < i {
      let v = l_raw.unsafe_get(ri + k)
      diag -= v * v
      k += 1
    }
    if diag <= 0.0 {
      raise @numeric.NotPositiveDefinite(
        "cholesky: non-positive pivot \{diag} at index \{i}",
      )
    }
    let root = diag.sqrt()
    l_raw.unsafe_set(ri + i, root)
    inv_diag.unsafe_set(i, 1.0 / root)
  }
  { l, }
}

///|
/// Solves `A * x = b` using a precomputed Cholesky factorization `A = L * L^T`.
/// Both forward and backward sweeps stream rows of `L` in unit-stride row-major order.
pub fn cholesky_solve(
  fac : CholeskyResult,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = fac.l.rows()
  if b.length() != n {
    raise @numeric.InvalidDimension("cholesky_solve: dimension mismatch")
  }
  let l_raw = fac.l.raw_data()
  let x = Array::make(n, 0.0)
  // Forward substitution: L * y = b (row-major dot products)
  for i = 0; i < n; i = i + 1 {
    let ri = i * n
    let mut sum = b.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      sum -= l_raw.unsafe_get(ri + j) * x.unsafe_get(j)
    }
    x.unsafe_set(i, sum / l_raw.unsafe_get(ri + i))
  }
  // Backward substitution: L^T * x = y (row-major SAXPY sweep)
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let xi = x.unsafe_get(i) / l_raw.unsafe_get(ri + i)
    x.unsafe_set(i, xi)
    if xi != 0.0 {
      for j = 0; j < i; j = j + 1 {
        x.unsafe_set(j, x.unsafe_get(j) - l_raw.unsafe_get(ri + j) * xi)
      }
    }
  }
  x
}

///|
/// Reduced Householder QR decomposition `A = Q * R` for `m x n` matrix.
/// Uses Level-3 Compact-WY blocked Householder QR (`nb = 32`) via `@matrix.dgemm_raw`
/// when `m >= 64 && n >= 64`, and row-major unblocked Householder QR for smaller sizes.
pub fn qr(a : @matrix.Matrix) -> QrResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  let k_min = @cmp.minimum(m, n)
  let r_raw = a.raw_data().copy()
  // Store Householder vectors & betas (O(m * k_min) memory, avoids O(m^2) Q allocation)
  let vs : Array[FixedArray[Double]] = Array::make(
    k_min,
    FixedArray::make(0, 0.0),
  )
  let betas = FixedArray::make(k_min, 0.0)
  let w = FixedArray::make(if n > k_min { n } else { k_min }, 0.0)
  if m >= 64 && n >= 64 {
    let nb = 32
    let max_cols = if n > k_min { n } else { k_min }
    let y_buf = FixedArray::make(m * nb, 0.0)
    let yt_buf = FixedArray::make(nb * m, 0.0)
    let t_buf = FixedArray::make(nb * nb, 0.0)
    let tt_buf = FixedArray::make(nb * nb, 0.0)
    let a_sub = FixedArray::make(m * max_cols, 0.0)
    let w1 = FixedArray::make(nb * max_cols, 0.0)
    let w2 = FixedArray::make(nb * max_cols, 0.0)
    let upd = FixedArray::make(m * max_cols, 0.0)
    let z_tmp = FixedArray::make(nb, 0.0)
    // Forward blocked Compact-WY factorization
    let mut k0 = 0
    while k0 < k_min {
      let k_end = if k0 + nb < k_min { k0 + nb } else { k_min }
      let kb = k_end - k0
      let len = m - k0
      // 1. Panel Householder factorization on columns [k0..k_end)
      for k = k0; k < k_end; k = k + 1 {
        let mut norm_sq = 0.0
        for i = k; i < m; i = i + 1 {
          let v = r_raw.unsafe_get(i * n + k)
          norm_sq += v * v
        }
        let norm = norm_sq.sqrt()
        if norm == 0.0 {
          continue
        }
        let x0 = r_raw.unsafe_get(k * n + k)
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 }
        let u0 = x0 + sign * norm
        let v_len = m - k
        let v = FixedArray::make(v_len, 0.0)
        v.unsafe_set(0, 1.0)
        let mut v_norm_sq = 1.0
        for i = 1; i < v_len; i = i + 1 {
          let vi = r_raw.unsafe_get((k + i) * n + k) / u0
          v.unsafe_set(i, vi)
          v_norm_sq += vi * vi
        }
        let beta = 2.0 / v_norm_sq
        vs[k] = v
        betas.unsafe_set(k, beta)
        // Apply reflector only to panel columns [k..k_end)
        for j = k; j < k_end; j = j + 1 {
          w.unsafe_set(j, 0.0)
        }
        for i = 0; i < v_len; i = i + 1 {
          let vi = v.unsafe_get(i)
          let ri = (k + i) * n
          for j = k; j < k_end; j = j + 1 {
            w.unsafe_set(j, w.unsafe_get(j) + vi * r_raw.unsafe_get(ri + j))
          }
        }
        for j = k; j < k_end; j = j + 1 {
          w.unsafe_set(j, w.unsafe_get(j) * beta)
        }
        for i = 0; i < v_len; i = i + 1 {
          let vi = v.unsafe_get(i)
          let ri = (k + i) * n
          for j = k; j < k_end; j = j + 1 {
            r_raw.unsafe_set(
              ri + j,
              r_raw.unsafe_get(ri + j) - vi * w.unsafe_get(j),
            )
          }
        }
      }
      // 2. Trailing update R[k0:m, k_end:n] <- (I - Y * T^T * Y^T) * R[k0:m, k_end:n]
      if k_end < n {
        let rem_n = n - k_end
        // Build Y (len x kb) and Y^T (kb x len)
        let y_cnt = len * kb
        for idx = 0; idx < y_cnt; idx = idx + 1 {
          y_buf.unsafe_set(idx, 0.0)
          yt_buf.unsafe_set(idx, 0.0)
        }
        let t_cnt = kb * kb
        for idx = 0; idx < t_cnt; idx = idx + 1 {
          t_buf.unsafe_set(idx, 0.0)
        }
        for j = 0; j < kb; j = j + 1 {
          let beta_j = betas.unsafe_get(k0 + j)
          if beta_j == 0.0 {
            continue
          }
          let vj = vs[k0 + j]
          let v_len = m - (k0 + j)
          for i = 0; i < v_len; i = i + 1 {
            let val = vj.unsafe_get(i)
            y_buf.unsafe_set((j + i) * kb + j, val)
            yt_buf.unsafe_set(j * len + (j + i), val)
          }
          // z[0..j-1] = -beta_j * Y[:, 0..j-1]^T * v_j
          for r = 0; r < j; r = r + 1 {
            let mut dot = 0.0
            let yr_off = r * len + j
            for i = 0; i < v_len; i = i + 1 {
              dot += yt_buf.unsafe_get(yr_off + i) * vj.unsafe_get(i)
            }
            z_tmp.unsafe_set(r, -beta_j * dot)
          }
          // T[0..j-1, j] = T[0..j-1, 0..j-1] * z[0..j-1]
          for r = 0; r < j; r = r + 1 {
            let mut s = 0.0
            let tr_off = r * kb
            for c = r; c < j; c = c + 1 {
              s += t_buf.unsafe_get(tr_off + c) * z_tmp.unsafe_get(c)
            }
            t_buf.unsafe_set(tr_off + j, s)
          }
          t_buf.unsafe_set(j * kb + j, beta_j)
        }
        // Transpose T -> T^T
        for r = 0; r < kb; r = r + 1 {
          for c = 0; c < kb; c = c + 1 {
            tt_buf.unsafe_set(c * kb + r, t_buf.unsafe_get(r * kb + c))
          }
        }
        // Pack R[k0:m, k_end:n] into a_sub (len x rem_n)
        for i = 0; i < len; i = i + 1 {
          let src = (k0 + i) * n + k_end
          let dst = i * rem_n
          for j = 0; j < rem_n; j = j + 1 {
            a_sub.unsafe_set(dst + j, r_raw.unsafe_get(src + j))
          }
        }
        @matrix.dgemm_raw(kb, rem_n, len, 1.0, yt_buf, a_sub, 0.0, w1)
        @matrix.dgemm_raw(kb, rem_n, kb, 1.0, tt_buf, w1, 0.0, w2)
        @matrix.dgemm_raw(len, rem_n, kb, 1.0, y_buf, w2, 0.0, upd)
        for i = 0; i < len; i = i + 1 {
          let dst = (k0 + i) * n + k_end
          let src = i * rem_n
          for j = 0; j < rem_n; j = j + 1 {
            r_raw.unsafe_set(
              dst + j,
              r_raw.unsafe_get(dst + j) - upd.unsafe_get(src + j),
            )
          }
        }
      }
      k0 += nb
    }
    // Backward Compact-WY accumulation of thin Q (m x k_min)
    let q = @matrix.Matrix::zeros(m, k_min)
    let q_raw = q.raw_data()
    for k = 0; k < k_min; k = k + 1 {
      q_raw.unsafe_set(k * k_min + k, 1.0)
    }
    let mut b_end = k_min
    while b_end > 0 {
      let b0 = if b_end - nb > 0 { b_end - nb } else { 0 }
      let kb = b_end - b0
      let len = m - b0
      let rem_q = k_min - b0
      // Build Y (len x kb), Y^T (kb x len), and T (kb x kb)
      let y_cnt = len * kb
      for idx = 0; idx < y_cnt; idx = idx + 1 {
        y_buf.unsafe_set(idx, 0.0)
        yt_buf.unsafe_set(idx, 0.0)
      }
      let t_cnt = kb * kb
      for idx = 0; idx < t_cnt; idx = idx + 1 {
        t_buf.unsafe_set(idx, 0.0)
      }
      for j = 0; j < kb; j = j + 1 {
        let beta_j = betas.unsafe_get(b0 + j)
        if beta_j == 0.0 {
          continue
        }
        let vj = vs[b0 + j]
        let v_len = m - (b0 + j)
        for i = 0; i < v_len; i = i + 1 {
          let val = vj.unsafe_get(i)
          y_buf.unsafe_set((j + i) * kb + j, val)
          yt_buf.unsafe_set(j * len + (j + i), val)
        }
        for r = 0; r < j; r = r + 1 {
          let mut dot = 0.0
          let yr_off = r * len + j
          for i = 0; i < v_len; i = i + 1 {
            dot += yt_buf.unsafe_get(yr_off + i) * vj.unsafe_get(i)
          }
          z_tmp.unsafe_set(r, -beta_j * dot)
        }
        for r = 0; r < j; r = r + 1 {
          let mut s = 0.0
          let tr_off = r * kb
          for c = r; c < j; c = c + 1 {
            s += t_buf.unsafe_get(tr_off + c) * z_tmp.unsafe_get(c)
          }
          t_buf.unsafe_set(tr_off + j, s)
        }
        t_buf.unsafe_set(j * kb + j, beta_j)
      }
      // Pack Q[b0:m, b0:k_min] into a_sub (len x rem_q)
      for i = 0; i < len; i = i + 1 {
        let src = (b0 + i) * k_min + b0
        let dst = i * rem_q
        for j = 0; j < rem_q; j = j + 1 {
          a_sub.unsafe_set(dst + j, q_raw.unsafe_get(src + j))
        }
      }
      // Q_sub <- Q_sub - Y * (T * (Y^T * Q_sub))
      @matrix.dgemm_raw(kb, rem_q, len, 1.0, yt_buf, a_sub, 0.0, w1)
      @matrix.dgemm_raw(kb, rem_q, kb, 1.0, t_buf, w1, 0.0, w2)
      @matrix.dgemm_raw(len, rem_q, kb, 1.0, y_buf, w2, 0.0, upd)
      for i = 0; i < len; i = i + 1 {
        let dst = (b0 + i) * k_min + b0
        let src = i * rem_q
        for j = 0; j < rem_q; j = j + 1 {
          q_raw.unsafe_set(
            dst + j,
            q_raw.unsafe_get(dst + j) - upd.unsafe_get(src + j),
          )
        }
      }
      b_end = b0
    }
    let r = @matrix.Matrix::zeros(k_min, n)
    let r_out_raw = r.raw_data()
    for i = 0; i < k_min; i = i + 1 {
      let ri = i * n
      for j = i; j < n; j = j + 1 {
        r_out_raw.unsafe_set(ri + j, r_raw.unsafe_get(ri + j))
      }
    }
    return { q, r, }
  }
  for k = 0; k < k_min; k = k + 1 {
    let mut norm_sq = 0.0
    for i = k; i < m; i = i + 1 {
      let v = r_raw.unsafe_get(i * n + k)
      norm_sq += v * v
    }
    let norm = norm_sq.sqrt()
    if norm == 0.0 {
      continue
    }
    let x0 = r_raw.unsafe_get(k * n + k)
    let sign = if x0 >= 0.0 { 1.0 } else { -1.0 }
    let u0 = x0 + sign * norm
    let v_len = m - k
    let v = FixedArray::make(v_len, 0.0)
    v.unsafe_set(0, 1.0)
    let mut v_norm_sq = 1.0
    for i = 1; i < v_len; i = i + 1 {
      let vi = r_raw.unsafe_get((k + i) * n + k) / u0
      v.unsafe_set(i, vi)
      v_norm_sq += vi * vi
    }
    let beta = 2.0 / v_norm_sq
    vs[k] = v
    betas.unsafe_set(k, beta)
    // Row-major left-apply: w = beta * (v^T * R[k:, k:]), then R[k:, k:] -= v * w^T
    for j = k; j < n; j = j + 1 {
      w.unsafe_set(j, 0.0)
    }
    for i = 0; i < v_len; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + i) * n
      for j = k; j < n; j = j + 1 {
        w.unsafe_set(j, w.unsafe_get(j) + vi * r_raw.unsafe_get(ri + j))
      }
    }
    for j = k; j < n; j = j + 1 {
      w.unsafe_set(j, w.unsafe_get(j) * beta)
    }
    for i = 0; i < v_len; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + i) * n
      for j = k; j < n; j = j + 1 {
        r_raw.unsafe_set(
          ri + j,
          r_raw.unsafe_get(ri + j) - vi * w.unsafe_get(j),
        )
      }
    }
  }
  // Backward accumulation of thin Q (m x k_min) in row-major order
  let q = @matrix.Matrix::zeros(m, k_min)
  let q_raw = q.raw_data()
  for k = 0; k < k_min; k = k + 1 {
    q_raw.unsafe_set(k * k_min + k, 1.0)
  }
  for k = k_min - 1; k >= 0; k = k - 1 {
    let beta = betas.unsafe_get(k)
    if beta == 0.0 {
      continue
    }
    let v = vs[k]
    let v_len = m - k
    for j = k; j < k_min; j = j + 1 {
      w.unsafe_set(j, 0.0)
    }
    for i = 0; i < v_len; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + i) * k_min
      for j = k; j < k_min; j = j + 1 {
        w.unsafe_set(j, w.unsafe_get(j) + vi * q_raw.unsafe_get(ri + j))
      }
    }
    for j = k; j < k_min; j = j + 1 {
      w.unsafe_set(j, w.unsafe_get(j) * beta)
    }
    for i = 0; i < v_len; i = i + 1 {
      let vi = v.unsafe_get(i)
      let ri = (k + i) * k_min
      for j = k; j < k_min; j = j + 1 {
        q_raw.unsafe_set(
          ri + j,
          q_raw.unsafe_get(ri + j) - vi * w.unsafe_get(j),
        )
      }
    }
  }
  let r = @matrix.Matrix::zeros(k_min, n)
  let r_out_raw = r.raw_data()
  for i = 0; i < k_min; i = i + 1 {
    let ri = i * n
    for j = i; j < n; j = j + 1 {
      r_out_raw.unsafe_set(ri + j, r_raw.unsafe_get(ri + j))
    }
  }
  { q, r, }
}

///|
/// Solves overdetermined or square `A * x ~= b` using a precomputed QR factorization.
pub fn qr_solve(
  fac : QrResult,
  b : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let m = fac.q.rows()
  let n = fac.r.cols()
  if b.length() != m {
    raise @numeric.InvalidDimension("qr_solve: RHS length mismatch")
  }
  if fac.r.rows() < n {
    raise @numeric.InvalidDimension(
      "qr_solve: underdetermined system (use lstsq)",
    )
  }
  // y = Q^T * b (row-major accumulation!)
  let q_raw = fac.q.raw_data()
  let y = FixedArray::make(n, 0.0)
  for i = 0; i < m; i = i + 1 {
    let bi = b.unsafe_get(i)
    let ri = i * n
    for j = 0; j < n; j = j + 1 {
      y.unsafe_set(j, y.unsafe_get(j) + q_raw.unsafe_get(ri + j) * bi)
    }
  }
  // Back-substitute R * x = y
  let r_raw = fac.r.raw_data()
  let mut max_r_diag = 0.0
  for i = 0; i < n; i = i + 1 {
    let ad = r_raw.unsafe_get(i * n + i).abs()
    if ad > max_r_diag {
      max_r_diag = ad
    }
  }
  let r_tol = @cmp.maximum(1.0e-15 * max_r_diag, 1.0e-300)
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let ri = i * n
    let mut s = y.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      s -= r_raw.unsafe_get(ri + j) * x.unsafe_get(j)
    }
    let diag = r_raw.unsafe_get(ri + i)
    if diag.abs() <= r_tol {
      raise @numeric.SingularMatrix("qr_solve: rank-deficient R")
    }
    x.unsafe_set(i, s / diag)
  }
  x
}

///|
/// Symmetric eigenvalue decomposition `A = V * diag(w) * V^T`.
/// Dispatches to LAPACK `dsyevd` when available and `n >= 24`; otherwise uses
/// Householder tridiagonalization + implicit-shift QL (`eigh_tridiag`).
/// Eigenvalues are returned in ascending order; columns of `eigenvectors` are unit eigenvectors.
pub fn eigh(
  a : @matrix.Matrix,
  max_sweeps~ : Int32 = 100,
) -> EighResult raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("eigh: matrix must be square")
  }
  eigh_tridiag(a, max_sweeps)
}

///|
/// General (possibly non-symmetric) eigenvalues of a real square matrix as `Array[Complex]`.
/// Uses row-major Householder reduction to upper Hessenberg form followed by implicit double-shift Francis QR.
pub fn eig_values(
  a : @matrix.Matrix,
  max_iter~ : Int32 = 1000,
) -> Array[@complex.Complex] raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("eig_values: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return []
  }
  if n == 1 {
    return [@complex.Complex::from_real(a.unsafe_get(0, 0))]
  }
  // Step 1: Reduce to upper Hessenberg form via row-major Householder similarity transforms
  let h = a.copy()
  let h_raw = h.raw_data()
  let v = FixedArray::make(n, 0.0)
  let w_buf = FixedArray::make(n, 0.0)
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
    let sign = if x0 >= 0.0 { 1.0 } else { -1.0 }
    let u0 = x0 + sign * norm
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
    for i = k + 2; i < n; i = i + 1 {
      h_raw.unsafe_set(i * n + k, 0.0)
    }
  }
  // Step 2: Shifted Francis double-shift QR iteration
  let h_norm = h.frobenius_norm()
  let h_tiny = @cmp.maximum(@numeric.EPSILON * h_norm, 1.0e-300)
  let out : Array[@complex.Complex] = []
  let mut nn = n - 1
  let mut iter = 0
  let mut total_iter = 0
  while nn >= 0 {
    total_iter += 1
    if total_iter > max_iter * n {
      raise @numeric.NonConvergence("eig_values: QR iteration did not converge")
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
      out.push(@complex.Complex::from_real(h_raw.unsafe_get(nn * n + nn)))
      nn -= 1
      iter = 0
    } else if l == nn - 1 {
      let a11 = h_raw.unsafe_get((nn - 1) * n + (nn - 1))
      let a12 = h_raw.unsafe_get((nn - 1) * n + nn)
      let a21 = h_raw.unsafe_get(nn * n + (nn - 1))
      let a22 = h_raw.unsafe_get(nn * n + nn)
      let tr = 0.5 * (a11 + a22)
      let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21
      if disc >= 0.0 {
        let sd = disc.sqrt()
        out.push(@complex.Complex::from_real(tr + sd))
        out.push(@complex.Complex::from_real(tr - sd))
      } else {
        let sd = (-disc).sqrt()
        out.push(@complex.Complex::new(tr, sd))
        out.push(@complex.Complex::new(tr, -sd))
      }
      nn -= 2
      iter = 0
    } else {
      iter += 1
      let a11 = h_raw.unsafe_get((nn - 1) * n + (nn - 1))
      let a12 = h_raw.unsafe_get((nn - 1) * n + nn)
      let a21 = h_raw.unsafe_get(nn * n + (nn - 1))
      let a22 = h_raw.unsafe_get(nn * n + nn)
      let (s_shift, t_shift) = if iter == 10 || iter == 20 {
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
          let nrm = @math.hypot(x, y)
          if nrm != 0.0 {
            let sgn = if x >= 0.0 { 1.0 } else { -1.0 }
            let u0 = x + sgn * nrm
            let v1 = y / u0
            let beta = 2.0 / (1.0 + v1 * v1)
            for j = col_start; j <= nn; j = j + 1 {
              let dot = h_raw.unsafe_get(rk0 + j) +
                v1 * h_raw.unsafe_get(rk1 + j)
              let sc = beta * dot
              h_raw.unsafe_set(rk0 + j, h_raw.unsafe_get(rk0 + j) - sc)
              h_raw.unsafe_set(rk1 + j, h_raw.unsafe_get(rk1 + j) - sc * v1)
            }
            for i = l; i <= row_end; i = i + 1 {
              let ri = i * n + k
              let dot = h_raw.unsafe_get(ri) + v1 * h_raw.unsafe_get(ri + 1)
              let sc = beta * dot
              h_raw.unsafe_set(ri, h_raw.unsafe_get(ri) - sc)
              h_raw.unsafe_set(ri + 1, h_raw.unsafe_get(ri + 1) - sc * v1)
            }
          }
        } else {
          let nrm = @math.hypot(@math.hypot(x, y), z)
          if nrm != 0.0 {
            let sgn = if x >= 0.0 { 1.0 } else { -1.0 }
            let u0 = x + sgn * nrm
            let v1 = y / u0
            let v2 = z / u0
            let beta = 2.0 / (1.0 + v1 * v1 + v2 * v2)
            let rk2 = rk1 + n
            for j = col_start; j <= nn; j = j + 1 {
              let dot = h_raw.unsafe_get(rk0 + j) +
                v1 * h_raw.unsafe_get(rk1 + j) +
                v2 * h_raw.unsafe_get(rk2 + j)
              let sc = beta * dot
              h_raw.unsafe_set(rk0 + j, h_raw.unsafe_get(rk0 + j) - sc)
              h_raw.unsafe_set(rk1 + j, h_raw.unsafe_get(rk1 + j) - sc * v1)
              h_raw.unsafe_set(rk2 + j, h_raw.unsafe_get(rk2 + j) - sc * v2)
            }
            for i = l; i <= row_end; i = i + 1 {
              let ri = i * n + k
              let dot = h_raw.unsafe_get(ri) +
                v1 * h_raw.unsafe_get(ri + 1) +
                v2 * h_raw.unsafe_get(ri + 2)
              let sc = beta * dot
              h_raw.unsafe_set(ri, h_raw.unsafe_get(ri) - sc)
              h_raw.unsafe_set(ri + 1, h_raw.unsafe_get(ri + 1) - sc * v1)
              h_raw.unsafe_set(ri + 2, h_raw.unsafe_get(ri + 2) - sc * v2)
            }
          }
          x = h_raw.unsafe_get((k + 1) * n + k)
          y = h_raw.unsafe_get((k + 2) * n + k)
          z = if k + 3 <= nn { h_raw.unsafe_get((k + 3) * n + k) } else { 0.0 }
        }
      }
    }
  }
  out
}

///|
/// Thin Singular Value Decomposition `A = U * diag(s) * Vt` for any `m x n` matrix.
/// Dispatches to LAPACK `dgesdd` when available and `m >= 24 && n >= 24`; otherwise uses
/// Chan's R-SVD / Householder Bidiagonalization + Golub-Kahan Implicit-Shift QR.
/// Singular values `s` are non-negative and sorted in descending order.
pub fn svd(
  a : @matrix.Matrix,
  max_sweeps~ : Int32 = 100,
) -> SvdResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if m >= n {
    svd_bidiag_tall(a, max_sweeps)
  } else {
    // Compute SVD of A^T = U_t * diag(s) * Vt_t => A = (Vt_t)^T * diag(s) * (U_t)^T
    let res = svd_bidiag_tall(a.transpose(), max_sweeps)
    { u: res.vt.transpose(), s: res.s, vt: res.u.transpose(), }
  }
}

///|
/// Moore-Penrose pseudoinverse `A^+` computed via SVD and fast GEMM (`V_scaled * U^T`).
pub fn pinv(
  a : @matrix.Matrix,
  rcond~ : Double = 1.0e-12,
) -> @matrix.Matrix raise @numeric.NumericError {
  let dec = svd(a)
  let m = a.rows()
  let n = a.cols()
  let k = dec.s.length()
  let cutoff = if k > 0 { rcond * dec.s[0] } else { 0.0 }
  // Singular values are sorted descending: find active rank r
  let mut r = 0
  while r < k && dec.s[r] > cutoff {
    r += 1
  }
  if r == 0 {
    return @matrix.Matrix::zeros(n, m)
  }
  // Build V_scaled (n x r) with V_scaled[i, p] = Vt[p, i] / s[p] and U_sub^T (r x m)
  let v_scaled = @matrix.Matrix::zeros(n, r)
  let vs_raw = v_scaled.raw_data()
  let vt_raw = dec.vt.raw_data()
  for p = 0; p < r; p = p + 1 {
    let inv_s = 1.0 / dec.s[p]
    let row_vt = p * n
    for i = 0; i < n; i = i + 1 {
      vs_raw.unsafe_set(i * r + p, vt_raw.unsafe_get(row_vt + i) * inv_s)
    }
  }
  let ut_sub = @matrix.Matrix::zeros(r, m)
  let ut_raw = ut_sub.raw_data()
  let u_raw = dec.u.raw_data()
  for j = 0; j < m; j = j + 1 {
    let row_u = j * k
    for p = 0; p < r; p = p + 1 {
      ut_raw.unsafe_set(p * m + j, u_raw.unsafe_get(row_u + p))
    }
  }
  v_scaled.mat_mul(ut_sub)
}

///|
/// Minimum-norm linear least-squares solver `min ||A*x - b||_2` via SVD.
pub fn lstsq(
  a : @matrix.Matrix,
  b : Array[Double],
  rcond~ : Double = 1.0e-12,
) -> LstsqResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if b.length() != m {
    raise @numeric.InvalidDimension(
      "lstsq: RHS length \{b.length()} != matrix rows \{m}",
    )
  }
  let dec = svd(a)
  let k = dec.s.length()
  let cutoff = if k > 0 { rcond * dec.s[0] } else { 0.0 }
  let u_raw = dec.u.raw_data()
  let utb = FixedArray::make(k, 0.0)
  // Row-major U^T * b
  for i = 0; i < m; i = i + 1 {
    let bi = b.unsafe_get(i)
    let ri = i * k
    for p = 0; p < k; p = p + 1 {
      utb.unsafe_set(p, utb.unsafe_get(p) + u_raw.unsafe_get(ri + p) * bi)
    }
  }
  let mut r = 0
  let x = Array::make(n, 0.0)
  let vt_raw = dec.vt.raw_data()
  for p = 0; p < k; p = p + 1 {
    if dec.s[p] > cutoff {
      r += 1
      let coeff = utb.unsafe_get(p) / dec.s[p]
      let rp = p * n
      for j = 0; j < n; j = j + 1 {
        x.unsafe_set(j, x.unsafe_get(j) + coeff * vt_raw.unsafe_get(rp + j))
      }
    }
  }
  // Residual norm ||A*x - b||_2
  let ax = a.mat_vec(x)
  let mut res_sq = 0.0
  for i = 0; i < m; i = i + 1 {
    let diff = ax[i] - b[i]
    res_sq += diff * diff
  }
  { x, residual_norm: res_sq.sqrt(), rank: r, singular_values: dec.s, }
}

///|
/// Numerical rank of a matrix via singular-values-only SVD.
pub fn rank(
  a : @matrix.Matrix,
  rcond~ : Double = 1.0e-12,
) -> Int32 raise @numeric.NumericError {
  let s = svd_values_only(a)
  if s.is_empty() || s[0] == 0.0 {
    return 0
  }
  let cutoff = rcond * s[0]
  let mut r = 0
  for sv in s {
    if sv > cutoff {
      r += 1
    }
  }
  r
}

///|
/// 2-norm condition number `sigma_max / sigma_min` via singular-values-only SVD.
pub fn cond(a : @matrix.Matrix) -> Double raise @numeric.NumericError {
  let s = svd_values_only(a)
  let k = s.length()
  if k == 0 {
    return 0.0
  }
  let s_min = s[k - 1]
  if s_min <= 0.0 {
    return 1.0 / 0.0
  }
  s[0] / s_min
}

///|
/// Orthonormal basis for the right null space `{ x : A * x = 0 }` as columns of a Matrix.
pub fn null_space(
  a : @matrix.Matrix,
  rcond~ : Double = 1.0e-12,
) -> @matrix.Matrix raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  // Use full V by computing SVD of padded square/tall matrix if m < n
  let work = if m >= n {
    a
  } else {
    let pad = @matrix.Matrix::zeros(n, n)
    for i = 0; i < m; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        pad.unsafe_set(i, j, a.unsafe_get(i, j))
      }
    }
    pad
  }
  let dec = svd(work)
  let s_max = if dec.s.is_empty() { 0.0 } else { dec.s[0] }
  let cutoff = rcond * s_max
  let null_cols : Array[Int32] = []
  for j = 0; j < n; j = j + 1 {
    if dec.s[j] <= cutoff {
      null_cols.push(j)
    }
  }
  let k = null_cols.length()
  let out = @matrix.Matrix::zeros(n, k)
  for col = 0; col < k; col = col + 1 {
    let row_in_vt = null_cols[col]
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, col, dec.vt.unsafe_get(row_in_vt, i))
    }
  }
  out
}

///|
/// O(N) Thomas algorithm for a tridiagonal system:
/// `lower[i-1]*x[i-1] + diag[i]*x[i] + upper[i]*x[i+1] = rhs[i]`.
pub fn solve_tridiagonal(
  lower : Array[Double],
  diag : Array[Double],
  upper : Array[Double],
  rhs : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = diag.length()
  if rhs.length() != n ||
    (n > 1 && (lower.length() != n - 1 || upper.length() != n - 1)) {
    raise @numeric.InvalidDimension(
      "solve_tridiagonal: inconsistent band lengths",
    )
  }
  if n == 0 {
    return []
  }
  if n == 1 {
    if diag[0].abs() <= 1.0e-30 {
      raise @numeric.SingularMatrix("solve_tridiagonal: zero pivot")
    }
    return [rhs[0] / diag[0]]
  }
  let c_prime = FixedArray::make(n - 1, 0.0)
  let d_prime = FixedArray::make(n, 0.0)
  if diag[0].abs() <= 1.0e-30 {
    raise @numeric.SingularMatrix("solve_tridiagonal: zero pivot at 0")
  }
  c_prime.unsafe_set(0, upper[0] / diag[0])
  d_prime.unsafe_set(0, rhs[0] / diag[0])
  for i = 1; i < n; i = i + 1 {
    let li = lower.unsafe_get(i - 1)
    let denom = diag.unsafe_get(i) - li * c_prime.unsafe_get(i - 1)
    if denom.abs() <= 1.0e-30 {
      raise @numeric.SingularMatrix("solve_tridiagonal: zero pivot at \{i}")
    }
    let inv_d = 1.0 / denom
    if i < n - 1 {
      c_prime.unsafe_set(i, upper.unsafe_get(i) * inv_d)
    }
    d_prime.unsafe_set(
      i,
      (rhs.unsafe_get(i) - li * d_prime.unsafe_get(i - 1)) * inv_d,
    )
  }
  let x = Array::make(n, 0.0)
  x.unsafe_set(n - 1, d_prime.unsafe_get(n - 1))
  for i = n - 2; i >= 0; i = i - 1 {
    x.unsafe_set(
      i,
      d_prime.unsafe_get(i) - c_prime.unsafe_get(i) * x.unsafe_get(i + 1),
    )
  }
  x
}

///|
/// O(N) Banded LDL^T solver for symmetric positive definite pentadiagonal systems:
/// `A[i, i] = d0[i]`, `A[i, i+1] = A[i+1, i] = d1[i]` (len n-1),
/// `A[i, i+2] = A[i+2, i] = d2[i]` (len n-2).
/// Used for fast O(N) Whittaker smoothing and ALS/arPLS/airPLS baseline correction.
pub fn solve_symmetric_pentadiagonal(
  d0 : Array[Double],
  d1 : Array[Double],
  d2 : Array[Double],
  rhs : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let n = d0.length()
  if rhs.length() != n {
    raise @numeric.InvalidDimension(
      "solve_symmetric_pentadiagonal: rhs mismatch",
    )
  }
  if n == 0 {
    return []
  }
  if n == 1 {
    return [rhs[0] / d0[0]]
  }
  if n == 2 {
    return solve_tridiagonal([d1[0]], d0, [d1[0]], rhs)
  }
  if d1.length() != n - 1 || d2.length() != n - 2 {
    raise @numeric.InvalidDimension(
      "solve_symmetric_pentadiagonal: band length mismatch",
    )
  }
  // Factor A = L * D * L^T where L has unit diagonal and subdiagonals l1 (len n-1), l2 (len n-2)
  let dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(n - 2, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut v = d0.unsafe_get(i)
    if i >= 1 {
      let a1 = l1.unsafe_get(i - 1)
      v -= a1 * a1 * dd.unsafe_get(i - 1)
    }
    if i >= 2 {
      let a2 = l2.unsafe_get(i - 2)
      v -= a2 * a2 * dd.unsafe_get(i - 2)
    }
    if v <= 0.0 {
      raise @numeric.NotPositiveDefinite(
        "solve_symmetric_pentadiagonal: non-positive pivot at \{i}",
      )
    }
    dd.unsafe_set(i, v)
    let inv_v = 1.0 / v
    if i < n - 1 {
      let mut s1 = d1.unsafe_get(i)
      if i >= 1 {
        s1 -= l2.unsafe_get(i - 1) * l1.unsafe_get(i - 1) * dd.unsafe_get(i - 1)
      }
      l1.unsafe_set(i, s1 * inv_v)
    }
    if i < n - 2 {
      l2.unsafe_set(i, d2.unsafe_get(i) * inv_v)
    }
  }
  // Forward substitution: L * y = rhs
  let y = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = rhs.unsafe_get(i)
    if i >= 1 {
      s -= l1.unsafe_get(i - 1) * y.unsafe_get(i - 1)
    }
    if i >= 2 {
      s -= l2.unsafe_get(i - 2) * y.unsafe_get(i - 2)
    }
    y.unsafe_set(i, s)
  }
  // Diagonal scaling + backward substitution: L^T * x = D^-1 * y
  let x = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = y.unsafe_get(i) / dd.unsafe_get(i)
    if i < n - 1 {
      s -= l1.unsafe_get(i) * x.unsafe_get(i + 1)
    }
    if i < n - 2 {
      s -= l2.unsafe_get(i) * x.unsafe_get(i + 2)
    }
    x.unsafe_set(i, s)
  }
  x
}
