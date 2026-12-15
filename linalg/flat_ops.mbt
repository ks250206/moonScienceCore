///|
/// Allocation-free small-matrix linear system solve and matrix inversion on flat row-major
/// `FixedArray[Double]` buffers. Designed for inner loops (convex hulls, simplex barycentric
/// coordinates, local Jacobians) where heap allocation per call would dominate runtime.

///|
/// Solves the `n x n` linear system `A * x = b` in-place via Gaussian elimination with
/// partial pivoting, writing the solution into `x_out[0 ..< n]`.
///
/// Mutates the scratch buffers `a` (row-major `n x n`) and `b` (length `>= n`) in-place
/// with zero heap allocations.
///
/// **Aliasing & failure semantics**:
/// - `a` and `x_out` must NOT alias the same underlying `FixedArray` (`b` and `x_out`
///   may alias).
/// - When returning `false`, the contents of `a`, `b`, and `x_out` are unspecified /
///   partially modified.
/// - `piv_tol` (default `1e-13`) is an **absolute** pivot magnitude threshold; scale
///   inputs or adjust `piv_tol` when solving matrices whose entries are far below `1e-12`.
///
/// Returns `false` if `n <= 0`, `piv_tol` is negative or non-finite, any buffer is too
/// small (`a.length() < n * n`, `b.length() < n`, `x_out.length() < n`), or any pivot has
/// magnitude `<= piv_tol` or produces a non-finite value; returns `true` on success.
pub fn solve_flat_into(
  a : FixedArray[Double],
  b : FixedArray[Double],
  n : Int32,
  x_out : FixedArray[Double],
  piv_tol~ : Double = 1.0e-13,
) -> Bool {
  if n <= 0 || piv_tol.is_nan() || piv_tol.is_inf() || piv_tol < 0.0 {
    return false
  }
  if a.length() / n < n || b.length() < n || x_out.length() < n {
    return false
  }
  if n == 1 {
    let d = a.unsafe_get(0)
    if d.is_nan() || d.is_inf() || d.abs() <= piv_tol {
      return false
    }
    let v = b.unsafe_get(0) / d
    if v.is_nan() || v.is_inf() {
      return false
    }
    x_out.unsafe_set(0, v)
    return true
  }
  for k = 0; k < n; k = k + 1 {
    let mut piv_row = k
    let mut piv_val = a.unsafe_get(k * n + k).abs()
    if piv_val.is_nan() || piv_val.is_inf() {
      return false
    }
    for r = k + 1; r < n; r = r + 1 {
      let v = a.unsafe_get(r * n + k).abs()
      if v.is_nan() || v.is_inf() {
        return false
      }
      if v > piv_val {
        piv_val = v
        piv_row = r
      }
    }
    if piv_val <= piv_tol {
      return false
    }
    let off_k = k * n
    if piv_row != k {
      let off_p = piv_row * n
      for c = k; c < n; c = c + 1 {
        let tmp = a.unsafe_get(off_k + c)
        a.unsafe_set(off_k + c, a.unsafe_get(off_p + c))
        a.unsafe_set(off_p + c, tmp)
      }
      let tmp_b = b.unsafe_get(k)
      b.unsafe_set(k, b.unsafe_get(piv_row))
      b.unsafe_set(piv_row, tmp_b)
    }
    let diag = a.unsafe_get(off_k + k)
    let bk = b.unsafe_get(k)
    for r = k + 1; r < n; r = r + 1 {
      let off_r = r * n
      let factor = a.unsafe_get(off_r + k) / diag
      if factor.is_nan() || factor.is_inf() {
        return false
      }
      if factor != 0.0 {
        for c = k + 1; c < n; c = c + 1 {
          a.unsafe_set(
            off_r + c,
            a.unsafe_get(off_r + c) - factor * a.unsafe_get(off_k + c),
          )
        }
        b.unsafe_set(r, b.unsafe_get(r) - factor * bk)
      }
    }
  }
  for k = n - 1; k >= 0; k = k - 1 {
    let off_k = k * n
    let mut s = b.unsafe_get(k)
    for c = k + 1; c < n; c = c + 1 {
      s = s - a.unsafe_get(off_k + c) * x_out.unsafe_get(c)
    }
    let v = s / a.unsafe_get(off_k + k)
    if v.is_nan() || v.is_inf() {
      return false
    }
    x_out.unsafe_set(k, v)
  }
  true
}

///|
/// Computes the inverse `A^{-1}` of an `n x n` row-major matrix in-place via Gauss-Jordan
/// elimination with partial pivoting, writing the result into
/// `inv_out[inv_offset ..< inv_offset + n * n]`.
///
/// Mutates `a` in-place with zero heap allocations.
///
/// **Aliasing & failure semantics**:
/// - `a` and `inv_out` must NOT alias the same underlying `FixedArray`.
/// - When returning `false`, the contents of `a` and `inv_out` are unspecified /
///   partially modified.
/// - `piv_tol` (default `1e-14`) is an **absolute** pivot magnitude threshold; scale
///   inputs or adjust `piv_tol` when inverting matrices whose entries are far below `1e-12`.
///
/// Returns `false` if `n <= 0`, `inv_offset < 0`, `piv_tol` is negative or non-finite,
/// buffers are too small, or `A` is singular/non-finite (`|pivot| <= piv_tol`); returns
/// `true` on success.
pub fn invert_flat_into(
  a : FixedArray[Double],
  inv_out : FixedArray[Double],
  n : Int32,
  inv_offset~ : Int32 = 0,
  piv_tol~ : Double = 1.0e-14,
) -> Bool {
  if n <= 0 ||
    inv_offset < 0 ||
    piv_tol.is_nan() ||
    piv_tol.is_inf() ||
    piv_tol < 0.0 {
    return false
  }
  if a.length() / n < n || inv_offset > inv_out.length() {
    return false
  }
  let nn = n * n
  if inv_out.length() - inv_offset < nn {
    return false
  }
  if n == 1 {
    let d = a.unsafe_get(0)
    if d.is_nan() || d.is_inf() || d.abs() <= piv_tol {
      return false
    }
    let inv0 = 1.0 / d
    if inv0.is_nan() || inv0.is_inf() {
      return false
    }
    inv_out.unsafe_set(inv_offset, inv0)
    return true
  }
  // Initialize inv_out slice to the n x n identity matrix.
  for r = 0; r < n; r = r + 1 {
    let row_off = inv_offset + r * n
    for c = 0; c < n; c = c + 1 {
      inv_out.unsafe_set(row_off + c, if r == c { 1.0 } else { 0.0 })
    }
  }
  for k = 0; k < n; k = k + 1 {
    let mut piv_row = k
    let mut piv_val = a.unsafe_get(k * n + k).abs()
    if piv_val.is_nan() || piv_val.is_inf() {
      return false
    }
    for r = k + 1; r < n; r = r + 1 {
      let v = a.unsafe_get(r * n + k).abs()
      if v.is_nan() || v.is_inf() {
        return false
      }
      if v > piv_val {
        piv_val = v
        piv_row = r
      }
    }
    if piv_val <= piv_tol {
      return false
    }
    let off_k = k * n
    let inv_off_k = inv_offset + off_k
    if piv_row != k {
      let off_p = piv_row * n
      let inv_off_p = inv_offset + off_p
      for c = k; c < n; c = c + 1 {
        let tmp = a.unsafe_get(off_k + c)
        a.unsafe_set(off_k + c, a.unsafe_get(off_p + c))
        a.unsafe_set(off_p + c, tmp)
      }
      for c = 0; c < n; c = c + 1 {
        let tmp = inv_out.unsafe_get(inv_off_k + c)
        inv_out.unsafe_set(inv_off_k + c, inv_out.unsafe_get(inv_off_p + c))
        inv_out.unsafe_set(inv_off_p + c, tmp)
      }
    }
    let inv_diag = 1.0 / a.unsafe_get(off_k + k)
    if inv_diag.is_nan() || inv_diag.is_inf() {
      return false
    }
    for c = k; c < n; c = c + 1 {
      a.unsafe_set(off_k + c, a.unsafe_get(off_k + c) * inv_diag)
    }
    for c = 0; c < n; c = c + 1 {
      inv_out.unsafe_set(
        inv_off_k + c,
        inv_out.unsafe_get(inv_off_k + c) * inv_diag,
      )
    }
    for r = 0; r < n; r = r + 1 {
      if r == k {
        continue
      }
      let off_r = r * n
      let factor = a.unsafe_get(off_r + k)
      if factor.is_nan() || factor.is_inf() {
        return false
      }
      if factor != 0.0 {
        let inv_off_r = inv_offset + off_r
        for c = k + 1; c < n; c = c + 1 {
          a.unsafe_set(
            off_r + c,
            a.unsafe_get(off_r + c) - factor * a.unsafe_get(off_k + c),
          )
        }
        for c = 0; c < n; c = c + 1 {
          inv_out.unsafe_set(
            inv_off_r + c,
            inv_out.unsafe_get(inv_off_r + c) -
            factor * inv_out.unsafe_get(inv_off_k + c),
          )
        }
      }
    }
  }
  for i = 0; i < nn; i = i + 1 {
    let v = inv_out.unsafe_get(inv_offset + i)
    if v.is_nan() || v.is_inf() {
      return false
    }
  }
  true
}
