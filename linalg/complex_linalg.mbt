///|
/// Complex linear algebra: LU solve/inverse/determinant, thin complex Householder QR,
/// Hermitian eigendecomposition (`eigh_complex`), and thin complex SVD (`svd_complex`).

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
fn c_div(ar : Double, ai : Double, br : Double, bi : Double) -> (Double, Double) {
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
/// Internal complex LU factorization with partial pivoting.
/// Returns `(lu_re, lu_im, piv, sign_parity)`.
fn lu_complex_raw(
  a : @matrix.ComplexMatrix,
) -> (FixedArray[Double], FixedArray[Double], Array[Int], Int) raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("lu_complex: matrix must be square")
  }
  let re = FixedArray::make(n * n, 0.0)
  let im = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      re.unsafe_set(i * n + j, a.unsafe_get_re(i, j))
      im.unsafe_set(i * n + j, a.unsafe_get_im(i, j))
    }
  }
  let piv = Array::makei(n, fn(i) { i })
  let mut swaps = 0
  // Per-column scale so well-conditioned diagonally-scaled matrices (e.g. diag(1e20, 1e5)) never trigger false SingularMatrix
  let col_scale = FixedArray::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    let mut cm = 0.0
    for i = 0; i < n; i = i + 1 {
      let m = c_abs(re.unsafe_get(i * n + j), im.unsafe_get(i * n + j))
      if m > cm { cm = m }
    }
    col_scale.unsafe_set(j, cm)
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
      raise @numeric.SingularMatrix("lu_complex: matrix is singular or nearly singular")
    }
    if best_row != k {
      swaps += 1
      let tmp_p = piv[k]
      piv[k] = piv[best_row]
      piv[best_row] = tmp_p
      for j = 0; j < n; j = j + 1 {
        let idx1 = k * n + j
        let idx2 = best_row * n + j
        let tr = re.unsafe_get(idx1)
        let ti = im.unsafe_get(idx1)
        re.unsafe_set(idx1, re.unsafe_get(idx2))
        im.unsafe_set(idx1, im.unsafe_get(idx2))
        re.unsafe_set(idx2, tr)
        im.unsafe_set(idx2, ti)
      }
    }
    let p_re = re.unsafe_get(k * n + k)
    let p_im = im.unsafe_get(k * n + k)
    for i = k + 1; i < n; i = i + 1 {
      let (lr, li) = c_div(re.unsafe_get(i * n + k), im.unsafe_get(i * n + k), p_re, p_im)
      re.unsafe_set(i * n + k, lr)
      im.unsafe_set(i * n + k, li)
      for j = k + 1; j < n; j = j + 1 {
        let ur = re.unsafe_get(k * n + j)
        let ui = im.unsafe_get(k * n + j)
        let idx = i * n + j
        re.unsafe_set(idx, re.unsafe_get(idx) - (lr * ur - li * ui))
        im.unsafe_set(idx, im.unsafe_get(idx) - (lr * ui + li * ur))
      }
    }
  }
  (re, im, piv, swaps)
}

///|
fn lu_complex_apply(
  re : FixedArray[Double],
  im : FixedArray[Double],
  piv : Array[Int],
  n : Int,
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
  // Forward substitution L y = P b
  for i = 1; i < n; i = i + 1 {
    let mut sr = x_re.unsafe_get(i)
    let mut si = x_im.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      let lr = re.unsafe_get(i * n + j)
      let li = im.unsafe_get(i * n + j)
      let xr = x_re.unsafe_get(j)
      let xi = x_im.unsafe_get(j)
      sr -= lr * xr - li * xi
      si -= lr * xi + li * xr
    }
    x_re.unsafe_set(i, sr)
    x_im.unsafe_set(i, si)
  }
  // Backward substitution U x = y
  for i = n - 1; i >= 0; i = i - 1 {
    let mut sr = x_re.unsafe_get(i)
    let mut si = x_im.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      let ur = re.unsafe_get(i * n + j)
      let ui = im.unsafe_get(i * n + j)
      let xr = x_re.unsafe_get(j)
      let xi = x_im.unsafe_get(j)
      sr -= ur * xr - ui * xi
      si -= ur * xi + ui * xr
    }
    let (qr, qi) = c_div(sr, si, re.unsafe_get(i * n + i), im.unsafe_get(i * n + i))
    x_re.unsafe_set(i, qr)
    x_im.unsafe_set(i, qi)
  }
  (x_re, x_im)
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
  Array::makei(n, fn(i) { @complex.Complex::new(x_re.unsafe_get(i), x_im.unsafe_get(i)) })
}

///|
/// Solves the complex matrix equation `A * X = B` for multiple right-hand sides.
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
  let col_re = FixedArray::make(n, 0.0)
  let col_im = FixedArray::make(n, 0.0)
  for rhs = 0; rhs < nrhs; rhs = rhs + 1 {
    for i = 0; i < n; i = i + 1 {
      col_re.unsafe_set(i, b.unsafe_get_re(i, rhs))
      col_im.unsafe_set(i, b.unsafe_get_im(i, rhs))
    }
    let (x_re, x_im) = lu_complex_apply(lu_re, lu_im, piv, n, col_re, col_im)
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set_parts(i, rhs, x_re.unsafe_get(i), x_im.unsafe_get(i))
    }
  }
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
  solve_complex_matrix(a, @matrix.ComplexMatrix::identity(n))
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
/// Uses `O(m * k)` memory (never allocates an `m x m` identity matrix for tall inputs).
pub fn qr_complex(
  a : @matrix.ComplexMatrix,
) -> ComplexQrResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  let k_min = @cmp.minimum(m, n)
  let r_full = a.copy()
  // Store Householder vectors (length m - j) and betas in O(m * k_min) memory
  let h_re : Array[FixedArray[Double]] = []
  let h_im : Array[FixedArray[Double]] = []
  let h_beta = Array::make(k_min, 0.0)
  for j = 0; j < k_min; j = j + 1 {
    let len = m - j
    let u_re = FixedArray::make(len, 0.0)
    let u_im = FixedArray::make(len, 0.0)
    let mut norm2 = 0.0
    for i = 0; i < len; i = i + 1 {
      let xr = r_full.unsafe_get_re(j + i, j)
      let xi = r_full.unsafe_get_im(j + i, j)
      u_re.unsafe_set(i, xr)
      u_im.unsafe_set(i, xi)
      norm2 += xr * xr + xi * xi
    }
    let norm = norm2.sqrt()
    if norm > 0.0 {
      let x0r = u_re.unsafe_get(0)
      let x0i = u_im.unsafe_get(0)
      let x0_abs = c_abs(x0r, x0i)
      let (pr, pi) = if x0_abs > 0.0 { (x0r / x0_abs, x0i / x0_abs) } else { (1.0, 0.0) }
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
        h_beta[j] = beta
        // Left apply H = I - beta * u * u^H to R[j:m, j:n]
        for col = j; col < n; col = col + 1 {
          let mut dr = 0.0
          let mut di = 0.0
          for i = 0; i < len; i = i + 1 {
            let ur = u_re.unsafe_get(i)
            let ui = u_im.unsafe_get(i)
            let rr = r_full.unsafe_get_re(j + i, col)
            let ri = r_full.unsafe_get_im(j + i, col)
            dr += ur * rr + ui * ri
            di += ur * ri - ui * rr
          }
          dr *= beta
          di *= beta
          for i = 0; i < len; i = i + 1 {
            let ur = u_re.unsafe_get(i)
            let ui = u_im.unsafe_get(i)
            let rr = r_full.unsafe_get_re(j + i, col) - (ur * dr - ui * di)
            let ri = r_full.unsafe_get_im(j + i, col) - (ur * di + ui * dr)
            r_full.unsafe_set_parts(j + i, col, rr, ri)
          }
        }
        for i = j + 1; i < m; i = i + 1 {
          r_full.unsafe_set_parts(i, j, 0.0, 0.0)
        }
      }
    }
    h_re.push(u_re)
    h_im.push(u_im)
  }
  // Accumulate thin Q (m x k_min) by backward application H_0 * ... * H_{k_min-1} * I_{m x k_min}
  let q = @matrix.ComplexMatrix::zeros(m, k_min)
  for j = 0; j < k_min; j = j + 1 {
    q.unsafe_set_parts(j, j, 1.0, 0.0)
  }
  for j = k_min - 1; j >= 0; j = j - 1 {
    let beta = h_beta[j]
    if beta == 0.0 {
      continue
    }
    let u_re = h_re[j]
    let u_im = h_im[j]
    let len = m - j
    for col = j; col < k_min; col = col + 1 {
      let mut dr = 0.0
      let mut di = 0.0
      for i = 0; i < len; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        let qr = q.unsafe_get_re(j + i, col)
        let qi = q.unsafe_get_im(j + i, col)
        dr += ur * qr + ui * qi
        di += ur * qi - ui * qr
      }
      dr *= beta
      di *= beta
      for i = 0; i < len; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        let qr = q.unsafe_get_re(j + i, col) - (ur * dr - ui * di)
        let qi = q.unsafe_get_im(j + i, col) - (ur * di + ui * dr)
        q.unsafe_set_parts(j + i, col, qr, qi)
      }
    }
  }
  // Extract R (k_min x n) and normalize diagonal entries of R to real non-negative
  let r = @matrix.ComplexMatrix::zeros(k_min, n)
  for j = 0; j < k_min; j = j + 1 {
    let diag_r = r_full.unsafe_get_re(j, j)
    let diag_i = r_full.unsafe_get_im(j, j)
    let diag_abs = c_abs(diag_r, diag_i)
    let (pr, pi) = if diag_abs > 0.0 {
      (diag_r / diag_abs, diag_i / diag_abs)
    } else {
      (1.0, 0.0)
    }
    for i = 0; i < m; i = i + 1 {
      let qr = q.unsafe_get_re(i, j)
      let qi = q.unsafe_get_im(i, j)
      q.unsafe_set_parts(i, j, qr * pr - qi * pi, qr * pi + qi * pr)
    }
    for col = j; col < n; col = col + 1 {
      let rr = r_full.unsafe_get_re(j, col)
      let ri = r_full.unsafe_get_im(j, col)
      r.unsafe_set_parts(j, col, pr * rr + pi * ri, pr * ri - pi * rr)
    }
    r.unsafe_set_parts(j, j, diag_abs, 0.0)
  }
  { q, r }
}

///|
/// Hermitian eigendecomposition `A * V = V * diag(values)` for an `n x n` Hermitian matrix `A`.
/// Symmetrizes `H = 0.5 * (A + A^H)`, performs complex Householder tridiagonalization,
/// eliminates subdiagonal phases via diagonal unitary similarity to obtain a real symmetric
/// tridiagonal matrix, and solves via `@linalg.eigh`. Returns eigenvalues sorted ascending
/// with unitary eigenvectors (`V^H * V = I`).
pub fn eigh_complex(
  a : @matrix.ComplexMatrix,
) -> ComplexEighResult raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("eigh_complex: matrix must be square")
  }
  // Exact Hermitian projection H = 0.5 * (A + A^H)
  let h = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    h.unsafe_set_parts(i, i, a.unsafe_get_re(i, i), 0.0)
    for j = i + 1; j < n; j = j + 1 {
      let hr = 0.5 * (a.unsafe_get_re(i, j) + a.unsafe_get_re(j, i))
      let hi = 0.5 * (a.unsafe_get_im(i, j) - a.unsafe_get_im(j, i))
      h.unsafe_set_parts(i, j, hr, hi)
      h.unsafe_set_parts(j, i, hr, -hi)
    }
  }
  if n == 1 {
    return {
      values: [h.unsafe_get_re(0, 0)],
      vectors: @matrix.ComplexMatrix::identity(1),
    }
  }
  let q = @matrix.ComplexMatrix::identity(n)
  let u_re = FixedArray::make(n, 0.0)
  let u_im = FixedArray::make(n, 0.0)
  let p_re = FixedArray::make(n, 0.0)
  let p_im = FixedArray::make(n, 0.0)
  let w_re = FixedArray::make(n, 0.0)
  let w_im = FixedArray::make(n, 0.0)
  // Step 1: Complex Householder tridiagonalization H <- Q^H H Q
  for k = 0; k < n - 2; k = k + 1 {
    let mut norm2 = 0.0
    for i = k + 1; i < n; i = i + 1 {
      let xr = h.unsafe_get_re(i, k)
      let xi = h.unsafe_get_im(i, k)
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
    let (phr, phi) = if x0_abs > 0.0 { (x0r / x0_abs, x0i / x0_abs) } else { (1.0, 0.0) }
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
    // p = tau * H[k+1:n, k+1:n] * u
    for i = k + 1; i < n; i = i + 1 {
      let mut sr = 0.0
      let mut si = 0.0
      for j = k + 1; j < n; j = j + 1 {
        let hr = h.unsafe_get_re(i, j)
        let hi = h.unsafe_get_im(i, j)
        let ur = u_re.unsafe_get(j)
        let ui = u_im.unsafe_get(j)
        sr += hr * ur - hi * ui
        si += hr * ui + hi * ur
      }
      p_re.unsafe_set(i, tau * sr)
      p_im.unsafe_set(i, tau * si)
    }
    // alpha = 0.5 * tau * Re(u^H * p)
    let mut uhp_re = 0.0
    for i = k + 1; i < n; i = i + 1 {
      uhp_re += u_re.unsafe_get(i) * p_re.unsafe_get(i) + u_im.unsafe_get(i) * p_im.unsafe_get(i)
    }
    let alpha = 0.5 * tau * uhp_re
    for i = k + 1; i < n; i = i + 1 {
      w_re.unsafe_set(i, p_re.unsafe_get(i) - alpha * u_re.unsafe_get(i))
      w_im.unsafe_set(i, p_im.unsafe_get(i) - alpha * u_im.unsafe_get(i))
    }
    // Hermitian rank-2 update: H <- H - u * w^H - w * u^H
    for i = k + 1; i < n; i = i + 1 {
      let ur_i = u_re.unsafe_get(i)
      let ui_i = u_im.unsafe_get(i)
      let wr_i = w_re.unsafe_get(i)
      let wi_i = w_im.unsafe_get(i)
      for j = i; j < n; j = j + 1 {
        let ur_j = u_re.unsafe_get(j)
        let ui_j = u_im.unsafe_get(j)
        let wr_j = w_re.unsafe_get(j)
        let wi_j = w_im.unsafe_get(j)
        // u_i * conj(w_j) + w_i * conj(u_j)
        let dr = (ur_i * wr_j + ui_i * wi_j) + (wr_i * ur_j + wi_i * ui_j)
        let di = (ui_i * wr_j - ur_i * wi_j) + (wi_i * ur_j - wr_i * ui_j)
        let nr = h.unsafe_get_re(i, j) - dr
        let ni = if i == j { 0.0 } else { h.unsafe_get_im(i, j) - di }
        h.unsafe_set_parts(i, j, nr, ni)
        if i != j {
          h.unsafe_set_parts(j, i, nr, -ni)
        }
      }
    }
    // Set sub/superdiagonal entry (k+1, k) and zero remainder
    let sub_r = -phr * norm
    let sub_i = -phi * norm
    h.unsafe_set_parts(k + 1, k, sub_r, sub_i)
    h.unsafe_set_parts(k, k + 1, sub_r, -sub_i)
    for i = k + 2; i < n; i = i + 1 {
      h.unsafe_set_parts(i, k, 0.0, 0.0)
      h.unsafe_set_parts(k, i, 0.0, 0.0)
    }
    // Accumulate Q[:, k+1:n] <- Q[:, k+1:n] * (I - tau * u * u^H)
    for row = 0; row < n; row = row + 1 {
      let mut dr = 0.0
      let mut di = 0.0
      for i = k + 1; i < n; i = i + 1 {
        let qr = q.unsafe_get_re(row, i)
        let qi = q.unsafe_get_im(row, i)
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        dr += qr * ur - qi * ui
        di += qr * ui + qi * ur
      }
      dr *= tau
      di *= tau
      for i = k + 1; i < n; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        let qr = q.unsafe_get_re(row, i) - (dr * ur + di * ui)
        let qi = q.unsafe_get_im(row, i) - (di * ur - dr * ui)
        q.unsafe_set_parts(row, i, qr, qi)
      }
    }
  }
  // Step 2: Eliminate complex phases on subdiagonal via diagonal unitary D:
  // T_real = D^H * H_tri * D is REAL symmetric tridiagonal!
  let t_real = @matrix.Matrix::zeros(n, n)
  let phase_re = FixedArray::make(n, 1.0)
  let phase_im = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    t_real.unsafe_set(i, i, h.unsafe_get_re(i, i))
  }
  for i = 0; i < n - 1; i = i + 1 {
    let er = h.unsafe_get_re(i + 1, i)
    let ei = h.unsafe_get_im(i + 1, i)
    let mag = c_abs(er, ei)
    t_real.unsafe_set(i + 1, i, mag)
    t_real.unsafe_set(i, i + 1, mag)
    let pr = phase_re.unsafe_get(i)
    let pi = phase_im.unsafe_get(i)
    if mag > 0.0 {
      let ur = er / mag
      let ui = ei / mag
      // p_{i+1} = p_i * (e_i / |e_i|)
      phase_re.unsafe_set(i + 1, pr * ur - pi * ui)
      phase_im.unsafe_set(i + 1, pr * ui + pi * ur)
    } else {
      phase_re.unsafe_set(i + 1, pr)
      phase_im.unsafe_set(i + 1, pi)
    }
  }
  // Absorb D into Q: Q_new[:, j] = Q[:, j] * p_j
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let qr = q.unsafe_get_re(i, j)
      let qi = q.unsafe_get_im(i, j)
      let pr = phase_re.unsafe_get(j)
      let pi = phase_im.unsafe_get(j)
      q.unsafe_set_parts(i, j, qr * pr - qi * pi, qr * pi + qi * pr)
    }
  }
  // Step 3: Solve real symmetric tridiagonal eigenproblem via eigh and back-transform V = Q * V_real
  let eig_r = eigh(t_real)
  let vecs = q.mat_mul(@matrix.ComplexMatrix::from_real(eig_r.eigenvectors))
  { values: eig_r.eigenvalues, vectors: vecs }
}

///|
/// Thin complex singular value decomposition `A = U * diag(s) * V^H` for any `m x n` complex matrix.
/// `U` is `m x k`, `s` has length `k = min(m, n)` (non-negative, descending), `V^H` is `k x n`,
/// with `U^H U = I_k` and `V^H V = I_k`.
pub fn svd_complex(
  a : @matrix.ComplexMatrix,
) -> ComplexSvdResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  if m < n {
    // Compute SVD of A^H (n x m with n > m) and adjoint back
    let res = svd_complex(a.adjoint())
    return { u: res.vh.adjoint(), s: res.s, vh: res.u.adjoint() }
  }
  // Now m >= n: complex Householder bidiagonalization A = U1 * B * V1^H using O(m * n) memory
  // (never allocates an m x m matrix for tall inputs!)
  let b_mat = a.copy()
  let vh_full = @matrix.ComplexMatrix::identity(n)
  let left_re : Array[FixedArray[Double]] = []
  let left_im : Array[FixedArray[Double]] = []
  let left_beta = Array::make(n, 0.0)
  let v_re = FixedArray::make(n, 0.0)
  let v_im = FixedArray::make(n, 0.0)

  for k = 0; k < n; k = k + 1 {
    // Left Householder reflector on column k, rows k..m-1
    let len = m - k
    let u_re = FixedArray::make(len, 0.0)
    let u_im = FixedArray::make(len, 0.0)
    let mut norm2 = 0.0
    for i = 0; i < len; i = i + 1 {
      let xr = b_mat.unsafe_get_re(k + i, k)
      let xi = b_mat.unsafe_get_im(k + i, k)
      u_re.unsafe_set(i, xr)
      u_im.unsafe_set(i, xi)
      norm2 += xr * xr + xi * xi
    }
    let norm = norm2.sqrt()
    if norm > 0.0 {
      let x0r = u_re.unsafe_get(0)
      let x0i = u_im.unsafe_get(0)
      let x0_abs = c_abs(x0r, x0i)
      let (pr, pi) = if x0_abs > 0.0 { (x0r / x0_abs, x0i / x0_abs) } else { (1.0, 0.0) }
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
        left_beta[k] = beta
        for col = k; col < n; col = col + 1 {
          let mut dr = 0.0
          let mut di = 0.0
          for i = 0; i < len; i = i + 1 {
            let ur = u_re.unsafe_get(i)
            let ui = u_im.unsafe_get(i)
            let br = b_mat.unsafe_get_re(k + i, col)
            let bi = b_mat.unsafe_get_im(k + i, col)
            dr += ur * br + ui * bi
            di += ur * bi - ui * br
          }
          dr *= beta
          di *= beta
          for i = 0; i < len; i = i + 1 {
            let ur = u_re.unsafe_get(i)
            let ui = u_im.unsafe_get(i)
            let nr = b_mat.unsafe_get_re(k + i, col) - (ur * dr - ui * di)
            let ni = b_mat.unsafe_get_im(k + i, col) - (ur * di + ui * dr)
            b_mat.unsafe_set_parts(k + i, col, nr, ni)
          }
        }
        for i = k + 1; i < m; i = i + 1 {
          b_mat.unsafe_set_parts(i, k, 0.0, 0.0)
        }
      }
    }
    left_re.push(u_re)
    left_im.push(u_im)
    // Right Householder reflector on row k, cols k+1..n-1 (zeroing row k right of superdiagonal)
    if k + 2 < n {
      let mut rnorm2 = 0.0
      for j = k + 1; j < n; j = j + 1 {
        // Reflect conjugate of row k so H_R applied on right zeroes B[k, k+2:n]
        let xr = b_mat.unsafe_get_re(k, j)
        let xi = -b_mat.unsafe_get_im(k, j)
        v_re.unsafe_set(j, xr)
        v_im.unsafe_set(j, xi)
        rnorm2 += xr * xr + xi * xi
      }
      let rnorm = rnorm2.sqrt()
      if rnorm > 0.0 {
        let x0r = v_re.unsafe_get(k + 1)
        let x0i = v_im.unsafe_get(k + 1)
        let x0_abs = c_abs(x0r, x0i)
        let (pr, pi) = if x0_abs > 0.0 { (x0r / x0_abs, x0i / x0_abs) } else { (1.0, 0.0) }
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
          // Apply H_R = I - beta * v * v^H from right to B[k:m, k+1:n]
          for row = k; row < m; row = row + 1 {
            let mut dr = 0.0
            let mut di = 0.0
            for j = k + 1; j < n; j = j + 1 {
              let br = b_mat.unsafe_get_re(row, j)
              let bi = b_mat.unsafe_get_im(row, j)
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
              let nr = b_mat.unsafe_get_re(row, j) - (dr * vr + di * vi)
              let ni = b_mat.unsafe_get_im(row, j) - (di * vr - dr * vi)
              b_mat.unsafe_set_parts(row, j, nr, ni)
            }
          }
          for j = k + 2; j < n; j = j + 1 {
            b_mat.unsafe_set_parts(k, j, 0.0, 0.0)
          }
          // Accumulate V^H <- H_R * V^H (left apply H_R to vh_full[k+1:n, :])
          for col = 0; col < n; col = col + 1 {
            let mut dr = 0.0
            let mut di = 0.0
            for j = k + 1; j < n; j = j + 1 {
              let vr = v_re.unsafe_get(j)
              let vi = v_im.unsafe_get(j)
              let qr = vh_full.unsafe_get_re(j, col)
              let qi = vh_full.unsafe_get_im(j, col)
              // conj(v[j]) * vh[j, col]
              dr += vr * qr + vi * qi
              di += vr * qi - vi * qr
            }
            dr *= beta
            di *= beta
            for j = k + 1; j < n; j = j + 1 {
              let vr = v_re.unsafe_get(j)
              let vi = v_im.unsafe_get(j)
              let nr = vh_full.unsafe_get_re(j, col) - (vr * dr - vi * di)
              let ni = vh_full.unsafe_get_im(j, col) - (vr * di + vi * dr)
              vh_full.unsafe_set_parts(j, col, nr, ni)
            }
          }
        }
      }
    }
  }

  // Eliminate complex phases on bidiagonal B using diagonal unitaries D_L, D_R:
  // B_real = D_L^H * B * D_R is REAL upper bidiagonal!
  let b_real = @matrix.Matrix::zeros(n, n)
  let dl_re = FixedArray::make(n, 1.0)
  let dl_im = FixedArray::make(n, 0.0)
  let dr_re = FixedArray::make(n, 1.0)
  let dr_im = FixedArray::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    let dcr = b_mat.unsafe_get_re(k, k)
    let dci = b_mat.unsafe_get_im(k, k)
    let rkr = dr_re.unsafe_get(k)
    let rki = dr_im.unsafe_get(k)
    // z_d = d_c[k] * r_k
    let zdr = dcr * rkr - dci * rki
    let zdi = dcr * rki + dci * rkr
    let dm = c_abs(zdr, zdi)
    b_real.unsafe_set(k, k, dm)
    let (lkr, lki) = if dm > 0.0 { (zdr / dm, zdi / dm) } else { (1.0, 0.0) }
    dl_re.unsafe_set(k, lkr)
    dl_im.unsafe_set(k, lki)
    if k + 1 < n {
      let ecr = b_mat.unsafe_get_re(k, k + 1)
      let eci = b_mat.unsafe_get_im(k, k + 1)
      // z_e = conj(l_k) * e_c[k]
      let zer = lkr * ecr + lki * eci
      let zei = lkr * eci - lki * ecr
      let em = c_abs(zer, zei)
      b_real.unsafe_set(k, k + 1, em)
      if em > 0.0 {
        // r_{k+1} = conj(z_e) / em so z_e * r_{k+1} = em >= 0
        dr_re.unsafe_set(k + 1, zer / em)
        dr_im.unsafe_set(k + 1, -zei / em)
      } else {
        dr_re.unsafe_set(k + 1, 1.0)
        dr_im.unsafe_set(k + 1, 0.0)
      }
    }
  }
  // Accumulate thin U1 (m x n) = H_0 * ... * H_{n-1} * I_{m x n} in O(m * n) memory, then scale by D_L
  let u1 = @matrix.ComplexMatrix::zeros(m, n)
  for j = 0; j < n; j = j + 1 {
    u1.unsafe_set_parts(j, j, 1.0, 0.0)
  }
  for k = n - 1; k >= 0; k = k - 1 {
    let beta = left_beta[k]
    if beta == 0.0 {
      continue
    }
    let u_re = left_re[k]
    let u_im = left_im[k]
    let len = m - k
    for col = k; col < n; col = col + 1 {
      let mut dr = 0.0
      let mut di = 0.0
      for i = 0; i < len; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        let qr = u1.unsafe_get_re(k + i, col)
        let qi = u1.unsafe_get_im(k + i, col)
        dr += ur * qr + ui * qi
        di += ur * qi - ui * qr
      }
      dr *= beta
      di *= beta
      for i = 0; i < len; i = i + 1 {
        let ur = u_re.unsafe_get(i)
        let ui = u_im.unsafe_get(i)
        let qr = u1.unsafe_get_re(k + i, col) - (ur * dr - ui * di)
        let qi = u1.unsafe_get_im(k + i, col) - (ur * di + ui * dr)
        u1.unsafe_set_parts(k + i, col, qr, qi)
      }
    }
  }
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let qr = u1.unsafe_get_re(i, j)
      let qi = u1.unsafe_get_im(i, j)
      let lr = dl_re.unsafe_get(j)
      let li = dl_im.unsafe_get(j)
      u1.unsafe_set_parts(i, j, qr * lr - qi * li, qr * li + qi * lr)
    }
  }
  let vh1 = @matrix.ComplexMatrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    let rr = dr_re.unsafe_get(i)
    let ri = -dr_im.unsafe_get(i) // conj(r_i)
    for j = 0; j < n; j = j + 1 {
      let qr = vh_full.unsafe_get_re(i, j)
      let qi = vh_full.unsafe_get_im(i, j)
      vh1.unsafe_set_parts(i, j, rr * qr - ri * qi, rr * qi + ri * qr)
    }
  }
  // Compute real SVD of B_real and back-transform
  let svd_r = svd(b_real)
  let u_out = u1.mat_mul(@matrix.ComplexMatrix::from_real(svd_r.u))
  let vh_out = @matrix.ComplexMatrix::from_real(svd_r.vt).mat_mul(vh1)
  { u: u_out, s: svd_r.s, vh: vh_out }
}

///|
/// Hermitian positive-definite Cholesky factorization `A = L * L^H` (`L` lower triangular with
/// strictly positive real diagonal). Raises `NotPositiveDefinite` if `A` is not positive definite.
pub fn cholesky_complex(
  a : @matrix.ComplexMatrix,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() {
    raise @numeric.InvalidDimension("cholesky_complex: matrix must be square")
  }
  let l = @matrix.ComplexMatrix::zeros(n, n)
  for j = 0; j < n; j = j + 1 {
    let mut diag = a.unsafe_get_re(j, j)
    for k = 0; k < j; k = k + 1 {
      let lr = l.unsafe_get_re(j, k)
      let li = l.unsafe_get_im(j, k)
      diag -= lr * lr + li * li
    }
    if diag <= 0.0 || !@numeric.is_finite(diag) {
      raise @numeric.NotPositiveDefinite("cholesky_complex: matrix is not positive definite")
    }
    let ljj = diag.sqrt()
    l.unsafe_set_parts(j, j, ljj, 0.0)
    let inv_ljj = 1.0 / ljj
    for i = j + 1; i < n; i = i + 1 {
      // Symmetrize H[i, j] = 0.5 * (A[i, j] + conj(A[j, i]))
      let mut sr = 0.5 * (a.unsafe_get_re(i, j) + a.unsafe_get_re(j, i))
      let mut si = 0.5 * (a.unsafe_get_im(i, j) - a.unsafe_get_im(j, i))
      for k = 0; k < j; k = k + 1 {
        let lir = l.unsafe_get_re(i, k)
        let lii = l.unsafe_get_im(i, k)
        let ljr = l.unsafe_get_re(j, k)
        let lji = l.unsafe_get_im(j, k)
        // L[i, k] * conj(L[j, k])
        sr -= lir * ljr + lii * lji
        si -= lii * ljr - lir * lji
      }
      l.unsafe_set_parts(i, j, sr * inv_ljj, si * inv_ljj)
    }
  }
  l
}

///|
/// Generalized Hermitian eigendecomposition `A * V = B * V * diag(values)` where `A` is Hermitian
/// and `B` is Hermitian positive-definite (e.g., non-orthogonal orbital DFT / LCAO `H c = E S c`).
/// Returns eigenvalues sorted ascending and `B`-orthonormal eigenvectors (`V^H * B * V = I`).
pub fn eigh_complex_generalized(
  a : @matrix.ComplexMatrix,
  b : @matrix.ComplexMatrix,
) -> ComplexEighResult raise @numeric.NumericError {
  let n = a.rows()
  if n != a.cols() || b.rows() != n || b.cols() != n {
    raise @numeric.InvalidDimension("eigh_complex_generalized: A and B must be square of equal size")
  }
  // B = L * L^H -> transform to standard Hermitian problem C = L^{-1} A L^{-H}
  let l = cholesky_complex(b)
  let linv = inv_complex(l)
  let c_mat = linv.mat_mul(a).mat_mul(linv.adjoint())
  let eig = eigh_complex(c_mat)
  // Back-transform V = L^{-H} * Y so V^H B V = Y^H L^{-1} (L L^H) L^{-H} Y = Y^H Y = I
  let vecs = linv.adjoint().mat_mul(eig.vectors)
  { values: eig.values, vectors: vecs }
}

///|
/// Complex Moore-Penrose pseudoinverse `A^+ = V * Sigma^+ * U^H` via `svd_complex`.
pub fn pinv_complex(
  a : @matrix.ComplexMatrix,
  rcond? : Double = 1.0e-12,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  let sv = svd_complex(a)
  let k = sv.s.length()
  let s_max = if k > 0 { sv.s[0] } else { 0.0 }
  let cutoff = rcond * s_max
  let n = a.cols()
  let m = a.rows()
  // V * diag(s^+) * U^H = (V^H)^H * diag(s^+) * U^H
  let v = sv.vh.adjoint()
  let uh = sv.u.adjoint()
  let out = @matrix.ComplexMatrix::zeros(n, m)
  for r = 0; r < k; r = r + 1 {
    if sv.s[r] <= cutoff || sv.s[r] == 0.0 {
      continue
    }
    let inv_s = 1.0 / sv.s[r]
    for i = 0; i < n; i = i + 1 {
      let vr = v.unsafe_get_re(i, r) * inv_s
      let vi = v.unsafe_get_im(i, r) * inv_s
      for j = 0; j < m; j = j + 1 {
        let ur = uh.unsafe_get_re(r, j)
        let ui = uh.unsafe_get_im(r, j)
        let prev_r = out.unsafe_get_re(i, j)
        let prev_i = out.unsafe_get_im(i, j)
        out.unsafe_set_parts(i, j, prev_r + vr * ur - vi * ui, prev_i + vr * ui + vi * ur)
      }
    }
  }
  out
}

///|
/// Complex minimum-norm least-squares solution `min_x ||A x - b||_2` via `svd_complex`.
pub fn lstsq_complex(
  a : @matrix.ComplexMatrix,
  b : Array[@complex.Complex],
  rcond? : Double = 1.0e-12,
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
