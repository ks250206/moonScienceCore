///|
/// Matrix-free large-scale eigenvalue solvers for electronic structure / DFT / quantum mechanics:
/// - `lobpcg`: Real symmetric matrix-free LOBPCG (Knyazev / Ortho-LOBPCG with flat `[X, W, P]`
///   subspace, double-MGS orthonormalization, GEMM Rayleigh-Ritz & Ritz updates, and soft-locking)
/// - `ComplexSparseEighResult`: Result type for complex Hermitian matrix-free eigensolvers
/// - `lobpcg_complex`: Complex Hermitian matrix-free LOBPCG on flat SoA `(re, im)` buffers + GEMM
/// - `davidson_complex`: Preconditioned Block Davidson solver for standard `H * psi = e * psi`
///   and generalized `H * psi = e * S * psi` on flat SoA buffers with incremental `H_sub`/`S_sub`
///   updates and GEMM Ritz rotations.

///|
/// Result of a complex Hermitian matrix-free eigenvalue solver (`davidson_complex`, `lobpcg_complex`).
#derive(Debug)
pub struct ComplexSparseEighResult {
  eigenvalues : Array[Double]
  eigenvectors : @matrix.ComplexMatrix
  iterations : Int
  converged : Bool
}

///|
/// Real inner product between two distinct `FixedArray[Double]` vectors of length `n`.
fn real_dot_row(
  a : FixedArray[Double],
  b : FixedArray[Double],
  n : Int,
) -> Double {
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += a.unsafe_get(i) * b.unsafe_get(i)
  }
  s
}

///|
fn real_norm2_row(a : FixedArray[Double], n : Int) -> Double {
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let v = a.unsafe_get(i)
    s += v * v
  }
  s.sqrt()
}

///|
/// 4-way unrolled Hermitian inner product `<u, v> = sum_i conj(u_i) * v_i` on flat SoA slices.
fn complex_dot_flat(
  u_re : FixedArray[Double],
  u_im : FixedArray[Double],
  u_off : Int,
  v_re : FixedArray[Double],
  v_im : FixedArray[Double],
  v_off : Int,
  n : Int,
) -> (Double, Double) {
  let mut r0 = 0.0
  let mut r1 = 0.0
  let mut r2 = 0.0
  let mut r3 = 0.0
  let mut i0 = 0.0
  let mut i1 = 0.0
  let mut i2 = 0.0
  let mut i3 = 0.0
  let mut k = 0
  while k + 3 < n {
    let ur0 = u_re.unsafe_get(u_off + k)
    let ui0 = u_im.unsafe_get(u_off + k)
    let vr0 = v_re.unsafe_get(v_off + k)
    let vi0 = v_im.unsafe_get(v_off + k)
    r0 += ur0 * vr0 + ui0 * vi0
    i0 += ur0 * vi0 - ui0 * vr0

    let ur1 = u_re.unsafe_get(u_off + k + 1)
    let ui1 = u_im.unsafe_get(u_off + k + 1)
    let vr1 = v_re.unsafe_get(v_off + k + 1)
    let vi1 = v_im.unsafe_get(v_off + k + 1)
    r1 += ur1 * vr1 + ui1 * vi1
    i1 += ur1 * vi1 - ui1 * vr1

    let ur2 = u_re.unsafe_get(u_off + k + 2)
    let ui2 = u_im.unsafe_get(u_off + k + 2)
    let vr2 = v_re.unsafe_get(v_off + k + 2)
    let vi2 = v_im.unsafe_get(v_off + k + 2)
    r2 += ur2 * vr2 + ui2 * vi2
    i2 += ur2 * vi2 - ui2 * vr2

    let ur3 = u_re.unsafe_get(u_off + k + 3)
    let ui3 = u_im.unsafe_get(u_off + k + 3)
    let vr3 = v_re.unsafe_get(v_off + k + 3)
    let vi3 = v_im.unsafe_get(v_off + k + 3)
    r3 += ur3 * vr3 + ui3 * vi3
    i3 += ur3 * vi3 - ui3 * vr3
    k += 4
  }
  let mut re = r0 + r1 + (r2 + r3)
  let mut im = i0 + i1 + (i2 + i3)
  while k < n {
    let ur = u_re.unsafe_get(u_off + k)
    let ui = u_im.unsafe_get(u_off + k)
    let vr = v_re.unsafe_get(v_off + k)
    let vi = v_im.unsafe_get(v_off + k)
    re += ur * vr + ui * vi
    im += ur * vi - ui * vr
    k += 1
  }
  (re, im)
}

///|
/// 4-way unrolled Euclidean norm `sqrt(sum_i |u_i|^2)` on flat SoA slice.
fn complex_norm2_flat(
  u_re : FixedArray[Double],
  u_im : FixedArray[Double],
  u_off : Int,
  n : Int,
) -> Double {
  let mut s0 = 0.0
  let mut s1 = 0.0
  let mut s2 = 0.0
  let mut s3 = 0.0
  let mut i = 0
  while i + 3 < n {
    let r0 = u_re.unsafe_get(u_off + i)
    let m0 = u_im.unsafe_get(u_off + i)
    s0 += r0 * r0 + m0 * m0
    let r1 = u_re.unsafe_get(u_off + i + 1)
    let m1 = u_im.unsafe_get(u_off + i + 1)
    s1 += r1 * r1 + m1 * m1
    let r2 = u_re.unsafe_get(u_off + i + 2)
    let m2 = u_im.unsafe_get(u_off + i + 2)
    s2 += r2 * r2 + m2 * m2
    let r3 = u_re.unsafe_get(u_off + i + 3)
    let m3 = u_im.unsafe_get(u_off + i + 3)
    s3 += r3 * r3 + m3 * m3
    i += 4
  }
  let mut sq = s0 + s1 + (s2 + s3)
  while i < n {
    let r = u_re.unsafe_get(u_off + i)
    let m = u_im.unsafe_get(u_off + i)
    sq += r * r + m * m
    i += 1
  }
  sq.sqrt()
}

///|
fn fill_deterministic_complex_flat(
  re : FixedArray[Double],
  im : FixedArray[Double],
  off : Int,
  n : Int,
  seed : Int,
) -> Unit {
  fill_deterministic_unit_vec(re, off, n, seed * 2 + 17)
  fill_deterministic_unit_vec(im, off, n, seed * 2 + 91)
  let nrm = complex_norm2_flat(re, im, off, n)
  let inv = if nrm > 0.0 { 1.0 / nrm } else { 1.0 }
  for i = 0; i < n; i = i + 1 {
    re.unsafe_set(off + i, re.unsafe_get(off + i) * inv)
    im.unsafe_set(off + i, im.unsafe_get(off + i) * inv)
  }
}

///|
/// Evaluates real operator `op` on `src` and copies validated output into `dst`.
fn apply_real_op_row(
  op : (Array[Double]) -> Array[Double] raise @numeric.NumericError,
  src : FixedArray[Double],
  dst : FixedArray[Double],
  n : Int,
  msg : String,
) -> Unit raise @numeric.NumericError {
  let inp = Array::makei(n, fn(i) { src.unsafe_get(i) })
  let out = op(inp)
  if out.length() != n {
    raise @numeric.InvalidDimension(msg)
  }
  for i = 0; i < n; i = i + 1 {
    dst.unsafe_set(i, out.unsafe_get(i))
  }
}

///|
/// Evaluates complex operator `op` on flat SoA slice `(src_re, src_im)[src_off .. +n]`
/// and unpacks validated output directly into `(dst_re, dst_im)[dst_off .. +n]`.
fn apply_complex_op_flat(
  op : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  src_re : FixedArray[Double],
  src_im : FixedArray[Double],
  src_off : Int,
  dst_re : FixedArray[Double],
  dst_im : FixedArray[Double],
  dst_off : Int,
  n : Int,
  msg : String,
) -> Unit raise @numeric.NumericError {
  let inp = Array::makei(n, fn(i) {
    @complex.Complex::new(
      src_re.unsafe_get(src_off + i),
      src_im.unsafe_get(src_off + i),
    )
  })
  let out = op(inp)
  if out.length() != n {
    raise @numeric.InvalidDimension(msg)
  }
  for i = 0; i < n; i = i + 1 {
    let z = out.unsafe_get(i)
    dst_re.unsafe_set(dst_off + i, z.re)
    dst_im.unsafe_set(dst_off + i, z.im)
  }
}

///|
/// Double-MGS orthonormalization of `v` against `basis[0 .. count-1]` where each basis vector
/// is a distinct `FixedArray[Double]` of length `n` (zero pointer aliasing).
fn ortho_real_row(
  v : FixedArray[Double],
  basis : FixedArray[FixedArray[Double]],
  count : Int,
  n : Int,
  drop_tol : Double,
) -> Bool {
  let orig_norm = real_norm2_row(v, n)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < count; b = b + 1 {
      let qb = basis.unsafe_get(b)
      let h = real_dot_row(qb, v, n)
      if h != 0.0 {
        for i = 0; i < n; i = i + 1 {
          v.unsafe_set(i, v.unsafe_get(i) - h * qb.unsafe_get(i))
        }
      }
    }
  }
  let nrm = real_norm2_row(v, n)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-15 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v.unsafe_set(i, v.unsafe_get(i) * inv)
  }
  true
}

///|
/// Double-MGS orthonormalization of paired distinct vectors `(v, av)` against
/// `(basis[0..count-1], a_basis[0..count-1])`.
fn ortho_real_row_paired(
  v : FixedArray[Double],
  av : FixedArray[Double],
  basis : FixedArray[FixedArray[Double]],
  a_basis : FixedArray[FixedArray[Double]],
  count : Int,
  n : Int,
  drop_tol : Double,
) -> Bool {
  let orig_norm = real_norm2_row(v, n)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < count; b = b + 1 {
      let qb = basis.unsafe_get(b)
      let aqb = a_basis.unsafe_get(b)
      let h = real_dot_row(qb, v, n)
      if h != 0.0 {
        for i = 0; i < n; i = i + 1 {
          v.unsafe_set(i, v.unsafe_get(i) - h * qb.unsafe_get(i))
          av.unsafe_set(i, av.unsafe_get(i) - h * aqb.unsafe_get(i))
        }
      }
    }
  }
  let nrm = real_norm2_row(v, n)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-14 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v.unsafe_set(i, v.unsafe_get(i) * inv)
    av.unsafe_set(i, av.unsafe_get(i) * inv)
  }
  true
}

///|
/// Double-MGS orthonormalization of complex SoA slice `(v_re, v_im)[v_off .. +n]`
/// against `count` rows of `(b_re, b_im)` (zero boxed `Complex` allocations).
fn ortho_complex_flat_vec(
  v_re : FixedArray[Double],
  v_im : FixedArray[Double],
  v_off : Int,
  b_re : FixedArray[Double],
  b_im : FixedArray[Double],
  count : Int,
  n : Int,
  drop_tol : Double,
) -> Bool {
  let orig_norm = complex_norm2_flat(v_re, v_im, v_off, n)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < count; b = b + 1 {
      let b_off = b * n
      let (hr, hi) = complex_dot_flat(b_re, b_im, b_off, v_re, v_im, v_off, n)
      if hr != 0.0 || hi != 0.0 {
        for i = 0; i < n; i = i + 1 {
          let qr = b_re.unsafe_get(b_off + i)
          let qi = b_im.unsafe_get(b_off + i)
          v_re.unsafe_set(v_off + i, v_re.unsafe_get(v_off + i) - (hr * qr - hi * qi))
          v_im.unsafe_set(v_off + i, v_im.unsafe_get(v_off + i) - (hr * qi + hi * qr))
        }
      }
    }
  }
  let nrm = complex_norm2_flat(v_re, v_im, v_off, n)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-15 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v_re.unsafe_set(v_off + i, v_re.unsafe_get(v_off + i) * inv)
    v_im.unsafe_set(v_off + i, v_im.unsafe_get(v_off + i) * inv)
  }
  true
}

///|
/// Double-MGS orthonormalization of complex paired SoA slices `(v, av)` against `count`
/// paired basis rows `(b, ab)` (zero boxed `Complex` allocations).
fn ortho_complex_flat_paired(
  v_re : FixedArray[Double],
  v_im : FixedArray[Double],
  av_re : FixedArray[Double],
  av_im : FixedArray[Double],
  v_off : Int,
  b_re : FixedArray[Double],
  b_im : FixedArray[Double],
  ab_re : FixedArray[Double],
  ab_im : FixedArray[Double],
  count : Int,
  n : Int,
  drop_tol : Double,
) -> Bool {
  let orig_norm = complex_norm2_flat(v_re, v_im, v_off, n)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < count; b = b + 1 {
      let b_off = b * n
      let (hr, hi) = complex_dot_flat(b_re, b_im, b_off, v_re, v_im, v_off, n)
      if hr != 0.0 || hi != 0.0 {
        for i = 0; i < n; i = i + 1 {
          let qr = b_re.unsafe_get(b_off + i)
          let qi = b_im.unsafe_get(b_off + i)
          let aqr = ab_re.unsafe_get(b_off + i)
          let aqi = ab_im.unsafe_get(b_off + i)
          v_re.unsafe_set(v_off + i, v_re.unsafe_get(v_off + i) - (hr * qr - hi * qi))
          v_im.unsafe_set(v_off + i, v_im.unsafe_get(v_off + i) - (hr * qi + hi * qr))
          av_re.unsafe_set(v_off + i, av_re.unsafe_get(v_off + i) - (hr * aqr - hi * aqi))
          av_im.unsafe_set(v_off + i, av_im.unsafe_get(v_off + i) - (hr * aqi + hi * aqr))
        }
      }
    }
  }
  let nrm = complex_norm2_flat(v_re, v_im, v_off, n)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-14 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v_re.unsafe_set(v_off + i, v_re.unsafe_get(v_off + i) * inv)
    v_im.unsafe_set(v_off + i, v_im.unsafe_get(v_off + i) * inv)
    av_re.unsafe_set(v_off + i, av_re.unsafe_get(v_off + i) * inv)
    av_im.unsafe_set(v_off + i, av_im.unsafe_get(v_off + i) * inv)
  }
  true
}

///|
/// Double-MGS orthonormalization of complex triplet SoA slices `(v, hv, sv)` against
/// `count` triplet basis rows `(b, hb, sb)` (zero boxed `Complex` allocations).
fn ortho_complex_flat_triplet(
  v_re : FixedArray[Double],
  v_im : FixedArray[Double],
  hv_re : FixedArray[Double],
  hv_im : FixedArray[Double],
  sv_re : FixedArray[Double],
  sv_im : FixedArray[Double],
  v_off : Int,
  b_re : FixedArray[Double],
  b_im : FixedArray[Double],
  hb_re : FixedArray[Double],
  hb_im : FixedArray[Double],
  sb_re : FixedArray[Double],
  sb_im : FixedArray[Double],
  count : Int,
  n : Int,
  drop_tol : Double,
) -> Bool {
  let orig_norm = complex_norm2_flat(v_re, v_im, v_off, n)
  if orig_norm <= 1.0e-300 {
    return false
  }
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for b = 0; b < count; b = b + 1 {
      let b_off = b * n
      let (hr, hi) = complex_dot_flat(b_re, b_im, b_off, v_re, v_im, v_off, n)
      if hr != 0.0 || hi != 0.0 {
        for i = 0; i < n; i = i + 1 {
          let qr = b_re.unsafe_get(b_off + i)
          let qi = b_im.unsafe_get(b_off + i)
          let hqr = hb_re.unsafe_get(b_off + i)
          let hqi = hb_im.unsafe_get(b_off + i)
          let sqr = sb_re.unsafe_get(b_off + i)
          let sqi = sb_im.unsafe_get(b_off + i)
          v_re.unsafe_set(v_off + i, v_re.unsafe_get(v_off + i) - (hr * qr - hi * qi))
          v_im.unsafe_set(v_off + i, v_im.unsafe_get(v_off + i) - (hr * qi + hi * qr))
          hv_re.unsafe_set(v_off + i, hv_re.unsafe_get(v_off + i) - (hr * hqr - hi * hqi))
          hv_im.unsafe_set(v_off + i, hv_im.unsafe_get(v_off + i) - (hr * hqi + hi * hqr))
          sv_re.unsafe_set(v_off + i, sv_re.unsafe_get(v_off + i) - (hr * sqr - hi * sqi))
          sv_im.unsafe_set(v_off + i, sv_im.unsafe_get(v_off + i) - (hr * sqi + hi * sqr))
        }
      }
    }
  }
  let nrm = complex_norm2_flat(v_re, v_im, v_off, n)
  if nrm <= drop_tol * orig_norm || nrm <= 1.0e-14 {
    return false
  }
  let inv = 1.0 / nrm
  for i = 0; i < n; i = i + 1 {
    v_re.unsafe_set(v_off + i, v_re.unsafe_get(v_off + i) * inv)
    v_im.unsafe_set(v_off + i, v_im.unsafe_get(v_off + i) * inv)
    hv_re.unsafe_set(v_off + i, hv_re.unsafe_get(v_off + i) * inv)
    hv_im.unsafe_set(v_off + i, hv_im.unsafe_get(v_off + i) * inv)
    sv_re.unsafe_set(v_off + i, sv_re.unsafe_get(v_off + i) * inv)
    sv_im.unsafe_set(v_off + i, sv_im.unsafe_get(v_off + i) * inv)
  }
  true
}

///|
/// 32x32 cache-tiled transpose of `src` (`rows x cols` starting at `src_off`) into `dst` (`cols x rows`).
fn transpose_rows_slice(
  src : FixedArray[Double],
  src_off : Int,
  rows : Int,
  cols : Int,
  dst : FixedArray[Double],
) -> Unit {
  let tile = 32
  let mut r0 = 0
  while r0 < rows {
    let r_end = if r0 + tile < rows { r0 + tile } else { rows }
    let mut c0 = 0
    while c0 < cols {
      let c_end = if c0 + tile < cols { c0 + tile } else { cols }
      for r = r0; r < r_end; r = r + 1 {
        let s_off = src_off + r * cols
        for c = c0; c < c_end; c = c + 1 {
          dst.unsafe_set(c * rows + r, src.unsafe_get(s_off + c))
        }
      }
      c0 += tile
    }
    r0 += tile
  }
}

///|
/// Computes complex GEMM `C = A * B + beta * C` (`m x n` = `(m x k) * (k x n)`) via 4 real `dgemm_raw` calls.
fn zgemm_flat(
  m : Int,
  n : Int,
  k : Int,
  a_re : FixedArray[Double],
  a_im : FixedArray[Double],
  b_re : FixedArray[Double],
  b_im : FixedArray[Double],
  beta : Double,
  c_re : FixedArray[Double],
  c_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  @matrix.dgemm_raw(m, n, k, 1.0, a_re, b_re, beta, c_re)
  @matrix.dgemm_raw(m, n, k, -1.0, a_im, b_im, 1.0, c_re)
  @matrix.dgemm_raw(m, n, k, 1.0, a_re, b_im, beta, c_im)
  @matrix.dgemm_raw(m, n, k, 1.0, a_im, b_re, 1.0, c_im)
}

///|
/// Computes Hermitian inner product block `Out[r, c] = <V_r, B_c>` (`m_v x m_b`) where
/// `V` is row-stored `m_v x n` (`v_re, v_im`) and `B_t` is transposed `n x m_b` (`bt_re, bt_im`):
/// `Out_re = V_re * B_t_re + V_im * B_t_im`, `Out_im = V_re * B_t_im - V_im * B_t_re`.
fn zgemm_vh_b_flat(
  m_v : Int,
  m_b : Int,
  n : Int,
  v_re : FixedArray[Double],
  v_im : FixedArray[Double],
  bt_re : FixedArray[Double],
  bt_im : FixedArray[Double],
  out_re : FixedArray[Double],
  out_im : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  @matrix.dgemm_raw(m_v, m_b, n, 1.0, v_re, bt_re, 0.0, out_re)
  @matrix.dgemm_raw(m_v, m_b, n, 1.0, v_im, bt_im, 1.0, out_re)
  @matrix.dgemm_raw(m_v, m_b, n, 1.0, v_re, bt_im, 0.0, out_im)
  @matrix.dgemm_raw(m_v, m_b, n, -1.0, v_im, bt_re, 1.0, out_im)
}

///|
/// Matrix-free real symmetric LOBPCG (Knyazev / Ortho-LOBPCG) computing the `k` smallest
/// algebraic eigenpairs of a symmetric linear operator `matvec` of dimension `n`.
///
/// Uses preallocated non-aliasing per-vector `FixedArray[Double]` workspaces for `[X, W, P]`,
/// ping-pong Ritz updates, optional preconditioning `precond`, and soft-locking.
pub fn lobpcg(
  matvec : (Array[Double]) -> Array[Double] raise @numeric.NumericError,
  n : Int,
  k : Int,
  precond? : (Array[Double]) -> Array[Double] raise @numeric.NumericError,
  x0? : @matrix.Matrix,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 200,
) -> SparseEighResult raise @numeric.NumericError {
  if n < 1 || k < 1 || k > n {
    raise @numeric.InvalidDimension(
      "lobpcg: requires n >= 1 and 1 <= k <= n (got n=\{n}, k=\{k})",
    )
  }
  if tol <= 0.0 || max_iter < 1 {
    raise @numeric.InvalidInput("lobpcg: requires tol > 0 and max_iter >= 1")
  }
  let max_sub = if 3 * k < n { 3 * k } else { n }
  let cap = max_sub + 1
  // Preallocated non-aliasing per-vector row workspaces
  let s_rows = FixedArray::makei(cap, fn(_) { FixedArray::make(n, 0.0) })
  let as_rows = FixedArray::makei(cap, fn(_) { FixedArray::make(n, 0.0) })
  let res_rows = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })
  let mut x_curr = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })
  let mut ax_curr = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })
  let mut x_next = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })
  let mut ax_next = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })
  let p_rows = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })
  let ap_rows = FixedArray::makei(k, fn(_) { FixedArray::make(n, 0.0) })

  // Initialize orthonormal X (k rows in s_rows[0..k))
  let mut x_cnt = 0
  let mut seed = 101
  match x0 {
    Some(mat) => {
      if mat.rows() != n || mat.cols() != k {
        raise @numeric.InvalidDimension(
          "lobpcg: x0 must have shape \{n}x\{k}, got \{mat.rows()}x\{mat.cols()}",
        )
      }
      for j = 0; j < k; j = j + 1 {
        let v = s_rows.unsafe_get(x_cnt)
        for i = 0; i < n; i = i + 1 {
          v.unsafe_set(i, mat.unsafe_get(i, j))
        }
        if ortho_real_row(v, s_rows, x_cnt, n, 1.0e-12) {
          x_cnt += 1
        } else {
          let mut tries = 0
          while tries < 64 {
            fill_deterministic_unit_vec(v, 0, n, seed)
            seed += 1
            if ortho_real_row(v, s_rows, x_cnt, n, 1.0e-12) {
              x_cnt += 1
              break
            }
            tries += 1
          }
        }
      }
      let mut fill_tries = 0
      while x_cnt < k && fill_tries < 4 * n + 64 {
        let v = s_rows.unsafe_get(x_cnt)
        fill_deterministic_unit_vec(v, 0, n, seed)
        seed += 1
        if ortho_real_row(v, s_rows, x_cnt, n, 1.0e-12) {
          x_cnt += 1
        }
        fill_tries += 1
      }
      if x_cnt < k {
        raise @numeric.NumericalInstability(
          "lobpcg: failed to build an orthonormal initial basis of size \{k}",
        )
      }
    }
    None =>
      while x_cnt < k {
        let v = s_rows.unsafe_get(x_cnt)
        fill_deterministic_unit_vec(v, 0, n, seed)
        seed += 1
        if ortho_real_row(v, s_rows, x_cnt, n, 1.0e-12) {
          x_cnt += 1
        }
      }
  }
  // Initial AX and Rayleigh-Ritz on X
  for j = 0; j < k; j = j + 1 {
    apply_real_op_row(
      matvec,
      s_rows.unsafe_get(j),
      as_rows.unsafe_get(j),
      n,
      "lobpcg: matvec returned wrong length",
    )
  }
  let h0 = @matrix.Matrix::zeros(k, k)
  let h0_raw = h0.raw_data()
  for i = 0; i < k; i = i + 1 {
    let si = s_rows.unsafe_get(i)
    for j = i; j < k; j = j + 1 {
      let v = real_dot_row(si, as_rows.unsafe_get(j), n)
      h0_raw.unsafe_set(i * k + j, v)
      h0_raw.unsafe_set(j * k + i, v)
    }
  }
  let eig0 = @linalg.eigh(h0)
  let mut vals = eig0.eigenvalues
  let c0 = eig0.eigenvectors
  for j = 0; j < k; j = j + 1 {
    let xj = x_curr.unsafe_get(j)
    let axj = ax_curr.unsafe_get(j)
    for i = 0; i < n; i = i + 1 {
      xj.unsafe_set(i, 0.0)
      axj.unsafe_set(i, 0.0)
    }
    for r = 0; r < k; r = r + 1 {
      let crj = c0.unsafe_get(r, j)
      if crj != 0.0 {
        let sr = s_rows.unsafe_get(r)
        let asr = as_rows.unsafe_get(r)
        for i = 0; i < n; i = i + 1 {
          xj.unsafe_set(i, xj.unsafe_get(i) + crj * sr.unsafe_get(i))
          axj.unsafe_set(i, axj.unsafe_get(i) + crj * asr.unsafe_get(i))
        }
      }
    }
  }

  let mut p_cnt = 0
  let mut converged = false
  let mut n_iter = 0
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    n_iter = iter
    // Compute residuals and identify unconverged (active) eigenpairs (soft-locking)
    let mut active_cnt = 0
    for j = 0; j < k; j = j + 1 {
      let xj = x_curr.unsafe_get(j)
      let axj = ax_curr.unsafe_get(j)
      let rj = res_rows.unsafe_get(active_cnt)
      let lam = vals.unsafe_get(j)
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let d = axj.unsafe_get(i) - lam * xj.unsafe_get(i)
        rj.unsafe_set(i, d)
        sq += d * d
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        active_cnt += 1
      }
    }
    if active_cnt == 0 {
      converged = true
      break
    }
    // Load X and AX into slots [0..k) of s_rows and as_rows (zero copy via reference)
    for j = 0; j < k; j = j + 1 {
      s_rows.unsafe_set(j, x_curr.unsafe_get(j))
      as_rows.unsafe_set(j, ax_curr.unsafe_get(j))
    }
    let mut m_eff = k
    // Precondition and orthogonalize active residuals W against [X, W_orth]
    let mut nw = 0
    for idx = 0; idx < active_cnt; idx = idx + 1 {
      if m_eff >= n || m_eff >= max_sub {
        break
      }
      let w = s_rows.unsafe_get(m_eff)
      let r = res_rows.unsafe_get(idx)
      match precond {
        Some(m_inv) =>
          apply_real_op_row(
            m_inv,
            r,
            w,
            n,
            "lobpcg: precond returned wrong length",
          )
        None =>
          for i = 0; i < n; i = i + 1 {
            w.unsafe_set(i, r.unsafe_get(i))
          }
      }
      if ortho_real_row(w, s_rows, m_eff, n, 1.0e-12) {
        apply_real_op_row(
          matvec,
          w,
          as_rows.unsafe_get(m_eff),
          n,
          "lobpcg: matvec returned wrong length",
        )
        m_eff += 1
        nw += 1
      }
    }
    // Orthogonalize previous conjugate directions P against [X, W_orth, P_orth] (zero extra matvecs)
    let mut np = 0
    for idx = 0; idx < p_cnt; idx = idx + 1 {
      if m_eff >= n || m_eff >= max_sub {
        break
      }
      let pv = s_rows.unsafe_get(m_eff)
      let apv = as_rows.unsafe_get(m_eff)
      let src_p = p_rows.unsafe_get(idx)
      let src_ap = ap_rows.unsafe_get(idx)
      for i = 0; i < n; i = i + 1 {
        pv.unsafe_set(i, src_p.unsafe_get(i))
        apv.unsafe_set(i, src_ap.unsafe_get(i))
      }
      if ortho_real_row_paired(pv, apv, s_rows, as_rows, m_eff, n, 1.0e-6) {
        m_eff += 1
        np += 1
      }
    }
    if nw == 0 && np == 0 {
      if m_eff < n && m_eff < max_sub {
        let rv = s_rows.unsafe_get(m_eff)
        fill_deterministic_unit_vec(rv, 0, n, seed)
        seed += 1
        if ortho_real_row(rv, s_rows, m_eff, n, 1.0e-12) {
          apply_real_op_row(
            matvec,
            rv,
            as_rows.unsafe_get(m_eff),
            n,
            "lobpcg: matvec returned wrong length",
          )
          m_eff += 1
          nw += 1
        }
      }
      if nw == 0 {
        break
      }
    }
    // Projected symmetric Rayleigh-Ritz matrix H_sub = S^T * AS
    let h_sub = @matrix.Matrix::zeros(m_eff, m_eff)
    let hr = h_sub.raw_data()
    for i = 0; i < m_eff; i = i + 1 {
      let si = s_rows.unsafe_get(i)
      for j = i; j < m_eff; j = j + 1 {
        let v = real_dot_row(si, as_rows.unsafe_get(j), n)
        hr.unsafe_set(i * m_eff + j, v)
        if j != i {
          hr.unsafe_set(j * m_eff + i, v)
        }
      }
    }
    let rr = @linalg.eigh(h_sub)
    let c_mat = rr.eigenvectors
    vals = Array::makei(k, fn(j) { rr.eigenvalues.unsafe_get(j) })
    // Update P_new = [W, P] * C_WP and X_new = X * C_X + P_new (zero allocations)
    let mut kept = 0
    for j = 0; j < k; j = j + 1 {
      let pj = p_rows.unsafe_get(kept)
      let apj = ap_rows.unsafe_get(kept)
      let xj = x_next.unsafe_get(j)
      let axj = ax_next.unsafe_get(j)
      for i = 0; i < n; i = i + 1 {
        pj.unsafe_set(i, 0.0)
        apj.unsafe_set(i, 0.0)
      }
      for r = k; r < m_eff; r = r + 1 {
        let crj = c_mat.unsafe_get(r, j)
        if crj != 0.0 {
          let sr = s_rows.unsafe_get(r)
          let asr = as_rows.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            pj.unsafe_set(i, pj.unsafe_get(i) + crj * sr.unsafe_get(i))
            apj.unsafe_set(i, apj.unsafe_get(i) + crj * asr.unsafe_get(i))
          }
        }
      }
      for i = 0; i < n; i = i + 1 {
        xj.unsafe_set(i, pj.unsafe_get(i))
        axj.unsafe_set(i, apj.unsafe_get(i))
      }
      for r = 0; r < k; r = r + 1 {
        let crj = c_mat.unsafe_get(r, j)
        if crj != 0.0 {
          let sr = s_rows.unsafe_get(r)
          let asr = as_rows.unsafe_get(r)
          for i = 0; i < n; i = i + 1 {
            xj.unsafe_set(i, xj.unsafe_get(i) + crj * sr.unsafe_get(i))
            axj.unsafe_set(i, axj.unsafe_get(i) + crj * asr.unsafe_get(i))
          }
        }
      }
      if real_norm2_row(pj, n) > 1.0e-14 {
        kept += 1
      }
    }
    p_cnt = kept
    // Ping-pong swap (x_curr, x_next) and (ax_curr, ax_next)
    let sx = x_curr
    x_curr = x_next
    x_next = sx
    let sax = ax_curr
    ax_curr = ax_next
    ax_next = sax
    // Periodic exact refresh of AX every 25 iterations to eliminate accumulated rounding drift
    if iter % 25 == 0 {
      for j = 0; j < k; j = j + 1 {
        let xj = x_curr.unsafe_get(j)
        ignore(ortho_real_row(xj, x_curr, j, n, 0.0))
        apply_real_op_row(
          matvec,
          xj,
          ax_curr.unsafe_get(j),
          n,
          "lobpcg: matvec returned wrong length",
        )
      }
    }
  }
  if !converged {
    let mut all_ok = true
    for j = 0; j < k; j = j + 1 {
      let xj = x_curr.unsafe_get(j)
      let axj = ax_curr.unsafe_get(j)
      let lam = vals.unsafe_get(j)
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let d = axj.unsafe_get(i) - lam * xj.unsafe_get(i)
        sq += d * d
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        all_ok = false
        break
      }
    }
    converged = all_ok
  }
  // Pack eigenvectors as n x k Matrix
  let vecs = @matrix.Matrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let xj = x_curr.unsafe_get(j)
    for i = 0; i < n; i = i + 1 {
      vecs.unsafe_set(i, j, xj.unsafe_get(i))
    }
  }
  { values: vals, vectors: vecs, n_iter, converged }
}

///|
/// Matrix-free complex Hermitian LOBPCG computing the `k` smallest eigenvalues and
/// orthonormal eigenvectors of a complex Hermitian operator `matvec` of dimension `n`.
/// Uses preallocated flat SoA `(re, im)` buffers and 4-GEMM complex Rayleigh-Ritz & Ritz updates.
pub fn lobpcg_complex(
  matvec : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  n : Int,
  k : Int,
  precond? : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 200,
) -> ComplexSparseEighResult raise @numeric.NumericError {
  if n < 1 || k < 1 || k > n {
    raise @numeric.InvalidDimension(
      "lobpcg_complex: requires n >= 1 and 1 <= k <= n (got n=\{n}, k=\{k})",
    )
  }
  if tol <= 0.0 || max_iter < 1 {
    raise @numeric.InvalidInput(
      "lobpcg_complex: requires tol > 0 and max_iter >= 1",
    )
  }
  let max_sub = if 3 * k < n { 3 * k } else { n }
  let cap = max_sub + 1
  let s_re = FixedArray::make(cap * n, 0.0)
  let s_im = FixedArray::make(cap * n, 0.0)
  let as_re = FixedArray::make(cap * n, 0.0)
  let as_im = FixedArray::make(cap * n, 0.0)
  let ast_re = FixedArray::make(n * max_sub, 0.0)
  let ast_im = FixedArray::make(n * max_sub, 0.0)
  let wp_re = FixedArray::make((2 * k + 1) * n, 0.0)
  let wp_im = FixedArray::make((2 * k + 1) * n, 0.0)
  let awp_re = FixedArray::make((2 * k + 1) * n, 0.0)
  let awp_im = FixedArray::make((2 * k + 1) * n, 0.0)
  let res_re = FixedArray::make(k * n, 0.0)
  let res_im = FixedArray::make(k * n, 0.0)
  let mut x_re = FixedArray::make(k * n, 0.0)
  let mut x_im = FixedArray::make(k * n, 0.0)
  let mut ax_re = FixedArray::make(k * n, 0.0)
  let mut ax_im = FixedArray::make(k * n, 0.0)
  let mut xn_re = FixedArray::make(k * n, 0.0)
  let mut xn_im = FixedArray::make(k * n, 0.0)
  let mut axn_re = FixedArray::make(k * n, 0.0)
  let mut axn_im = FixedArray::make(k * n, 0.0)
  let p_re = FixedArray::make(k * n, 0.0)
  let p_im = FixedArray::make(k * n, 0.0)
  let ap_re = FixedArray::make(k * n, 0.0)
  let ap_im = FixedArray::make(k * n, 0.0)
  let cx_re = FixedArray::make(k * k, 0.0)
  let cx_im = FixedArray::make(k * k, 0.0)
  let cwp_re = FixedArray::make(k * (2 * k + 1), 0.0)
  let cwp_im = FixedArray::make(k * (2 * k + 1), 0.0)

  // Initial orthonormal complex basis X (k rows in s_re/s_im)
  let mut x_cnt = 0
  let mut seed = 313
  while x_cnt < k {
    let off = x_cnt * n
    fill_deterministic_complex_flat(s_re, s_im, off, n, seed)
    seed += 1
    if ortho_complex_flat_vec(s_re, s_im, off, s_re, s_im, x_cnt, n, 1.0e-12) {
      x_cnt += 1
    }
  }
  for j = 0; j < k; j = j + 1 {
    apply_complex_op_flat(
      matvec,
      s_re,
      s_im,
      j * n,
      as_re,
      as_im,
      j * n,
      n,
      "lobpcg_complex: matvec returned wrong length",
    )
  }
  let h0 = @matrix.ComplexMatrix::zeros(k, k)
  let h0_re = h0.raw_re()
  let h0_im = h0.raw_im()
  transpose_rows_slice(as_re, 0, k, n, ast_re)
  transpose_rows_slice(as_im, 0, k, n, ast_im)
  zgemm_vh_b_flat(k, k, n, s_re, s_im, ast_re, ast_im, h0_re, h0_im)
  for i = 0; i < k; i = i + 1 {
    h0_im.unsafe_set(i * k + i, 0.0)
    for j = i + 1; j < k; j = j + 1 {
      let ar = 0.5 * (h0_re.unsafe_get(i * k + j) + h0_re.unsafe_get(j * k + i))
      let ai = 0.5 * (h0_im.unsafe_get(i * k + j) - h0_im.unsafe_get(j * k + i))
      h0_re.unsafe_set(i * k + j, ar)
      h0_im.unsafe_set(i * k + j, ai)
      h0_re.unsafe_set(j * k + i, ar)
      h0_im.unsafe_set(j * k + i, -ai)
    }
  }
  let eig0 = @linalg.eigh_complex(h0)
  let mut vals = eig0.values
  let c0 = eig0.vectors
  for j = 0; j < k; j = j + 1 {
    let row = j * k
    for r = 0; r < k; r = r + 1 {
      cx_re.unsafe_set(row + r, c0.unsafe_get_re(r, j))
      cx_im.unsafe_set(row + r, c0.unsafe_get_im(r, j))
    }
  }
  zgemm_flat(k, n, k, cx_re, cx_im, s_re, s_im, 0.0, x_re, x_im)
  zgemm_flat(k, n, k, cx_re, cx_im, as_re, as_im, 0.0, ax_re, ax_im)

  let mut p_cnt = 0
  let mut converged = false
  let mut iterations = 0
  let kn = k * n
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    iterations = iter
    let mut active_cnt = 0
    for j = 0; j < k; j = j + 1 {
      let x_off = j * n
      let r_off = active_cnt * n
      let lam = vals.unsafe_get(j)
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let dr = ax_re.unsafe_get(x_off + i) - lam * x_re.unsafe_get(x_off + i)
        let di = ax_im.unsafe_get(x_off + i) - lam * x_im.unsafe_get(x_off + i)
        res_re.unsafe_set(r_off + i, dr)
        res_im.unsafe_set(r_off + i, di)
        sq += dr * dr + di * di
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        active_cnt += 1
      }
    }
    if active_cnt == 0 {
      converged = true
      break
    }
    for i = 0; i < kn; i = i + 1 {
      s_re.unsafe_set(i, x_re.unsafe_get(i))
      s_im.unsafe_set(i, x_im.unsafe_get(i))
      as_re.unsafe_set(i, ax_re.unsafe_get(i))
      as_im.unsafe_set(i, ax_im.unsafe_get(i))
    }
    let mut m_eff = k
    let mut nw = 0
    for idx = 0; idx < active_cnt; idx = idx + 1 {
      if m_eff >= n || m_eff >= max_sub {
        break
      }
      let dst_off = m_eff * n
      let r_off = idx * n
      match precond {
        Some(m_inv) =>
          apply_complex_op_flat(
            m_inv,
            res_re,
            res_im,
            r_off,
            s_re,
            s_im,
            dst_off,
            n,
            "lobpcg_complex: precond returned wrong length",
          )
        None =>
          for i = 0; i < n; i = i + 1 {
            s_re.unsafe_set(dst_off + i, res_re.unsafe_get(r_off + i))
            s_im.unsafe_set(dst_off + i, res_im.unsafe_get(r_off + i))
          }
      }
      if ortho_complex_flat_vec(s_re, s_im, dst_off, s_re, s_im, m_eff, n, 1.0e-12) {
        apply_complex_op_flat(
          matvec,
          s_re,
          s_im,
          dst_off,
          as_re,
          as_im,
          dst_off,
          n,
          "lobpcg_complex: matvec returned wrong length",
        )
        m_eff += 1
        nw += 1
      }
    }
    let mut np = 0
    for idx = 0; idx < p_cnt; idx = idx + 1 {
      if m_eff >= n || m_eff >= max_sub {
        break
      }
      let src_off = idx * n
      let dst_off = m_eff * n
      for i = 0; i < n; i = i + 1 {
        s_re.unsafe_set(dst_off + i, p_re.unsafe_get(src_off + i))
        s_im.unsafe_set(dst_off + i, p_im.unsafe_get(src_off + i))
        as_re.unsafe_set(dst_off + i, ap_re.unsafe_get(src_off + i))
        as_im.unsafe_set(dst_off + i, ap_im.unsafe_get(src_off + i))
      }
      if ortho_complex_flat_paired(
          s_re, s_im, as_re, as_im, dst_off, s_re, s_im, as_re, as_im, m_eff, n, 1.0e-6,
        ) {
        m_eff += 1
        np += 1
      }
    }
    if nw == 0 && np == 0 {
      if m_eff < n && m_eff < max_sub {
        let dst_off = m_eff * n
        fill_deterministic_complex_flat(s_re, s_im, dst_off, n, seed)
        seed += 1
        if ortho_complex_flat_vec(s_re, s_im, dst_off, s_re, s_im, m_eff, n, 1.0e-12) {
          apply_complex_op_flat(
            matvec,
            s_re,
            s_im,
            dst_off,
            as_re,
            as_im,
            dst_off,
            n,
            "lobpcg_complex: matvec returned wrong length",
          )
          m_eff += 1
          nw += 1
        }
      }
      if nw == 0 {
        break
      }
    }
    // H_sub = S^H * AS via 4 real GEMMs
    let h_sub = @matrix.ComplexMatrix::zeros(m_eff, m_eff)
    let hs_re = h_sub.raw_re()
    let hs_im = h_sub.raw_im()
    transpose_rows_slice(as_re, 0, m_eff, n, ast_re)
    transpose_rows_slice(as_im, 0, m_eff, n, ast_im)
    zgemm_vh_b_flat(m_eff, m_eff, n, s_re, s_im, ast_re, ast_im, hs_re, hs_im)
    for i = 0; i < m_eff; i = i + 1 {
      hs_im.unsafe_set(i * m_eff + i, 0.0)
      for j = i + 1; j < m_eff; j = j + 1 {
        let ar = 0.5 * (hs_re.unsafe_get(i * m_eff + j) + hs_re.unsafe_get(j * m_eff + i))
        let ai = 0.5 * (hs_im.unsafe_get(i * m_eff + j) - hs_im.unsafe_get(j * m_eff + i))
        hs_re.unsafe_set(i * m_eff + j, ar)
        hs_im.unsafe_set(i * m_eff + j, ai)
        hs_re.unsafe_set(j * m_eff + i, ar)
        hs_im.unsafe_set(j * m_eff + i, -ai)
      }
    }
    let rr = @linalg.eigh_complex(h_sub)
    let c_mat = rr.vectors
    vals = Array::makei(k, fn(j) { rr.values.unsafe_get(j) })
    for j = 0; j < k; j = j + 1 {
      let row_x = j * k
      for r = 0; r < k; r = r + 1 {
        cx_re.unsafe_set(row_x + r, c_mat.unsafe_get_re(r, j))
        cx_im.unsafe_set(row_x + r, c_mat.unsafe_get_im(r, j))
      }
    }
    let m_wp = m_eff - k
    if m_wp > 0 {
      for j = 0; j < k; j = j + 1 {
        let row_wp = j * m_wp
        for r = 0; r < m_wp; r = r + 1 {
          cwp_re.unsafe_set(row_wp + r, c_mat.unsafe_get_re(k + r, j))
          cwp_im.unsafe_set(row_wp + r, c_mat.unsafe_get_im(k + r, j))
        }
      }
      let wp_len = m_wp * n
      let wp_src = k * n
      for i = 0; i < wp_len; i = i + 1 {
        wp_re.unsafe_set(i, s_re.unsafe_get(wp_src + i))
        wp_im.unsafe_set(i, s_im.unsafe_get(wp_src + i))
        awp_re.unsafe_set(i, as_re.unsafe_get(wp_src + i))
        awp_im.unsafe_set(i, as_im.unsafe_get(wp_src + i))
      }
      zgemm_flat(k, n, m_wp, cwp_re, cwp_im, wp_re, wp_im, 0.0, p_re, p_im)
      zgemm_flat(k, n, m_wp, cwp_re, cwp_im, awp_re, awp_im, 0.0, ap_re, ap_im)
      for i = 0; i < kn; i = i + 1 {
        xn_re.unsafe_set(i, p_re.unsafe_get(i))
        xn_im.unsafe_set(i, p_im.unsafe_get(i))
        axn_re.unsafe_set(i, ap_re.unsafe_get(i))
        axn_im.unsafe_set(i, ap_im.unsafe_get(i))
      }
      zgemm_flat(k, n, k, cx_re, cx_im, s_re, s_im, 1.0, xn_re, xn_im)
      zgemm_flat(k, n, k, cx_re, cx_im, as_re, as_im, 1.0, axn_re, axn_im)
      let mut kept = 0
      for j = 0; j < k; j = j + 1 {
        let src_off = j * n
        if complex_norm2_flat(p_re, p_im, src_off, n) > 1.0e-14 {
          if kept != j {
            let dst_off = kept * n
            for i = 0; i < n; i = i + 1 {
              p_re.unsafe_set(dst_off + i, p_re.unsafe_get(src_off + i))
              p_im.unsafe_set(dst_off + i, p_im.unsafe_get(src_off + i))
              ap_re.unsafe_set(dst_off + i, ap_re.unsafe_get(src_off + i))
              ap_im.unsafe_set(dst_off + i, ap_im.unsafe_get(src_off + i))
            }
          }
          kept += 1
        }
      }
      p_cnt = kept
    } else {
      zgemm_flat(k, n, k, cx_re, cx_im, s_re, s_im, 0.0, xn_re, xn_im)
      zgemm_flat(k, n, k, cx_re, cx_im, as_re, as_im, 0.0, axn_re, axn_im)
      p_cnt = 0
    }
    let txr = x_re
    x_re = xn_re
    xn_re = txr
    let txi = x_im
    x_im = xn_im
    xn_im = txi
    let taxr = ax_re
    ax_re = axn_re
    axn_re = taxr
    let taxi = ax_im
    ax_im = axn_im
    axn_im = taxi
    if iter % 25 == 0 {
      for j = 0; j < k; j = j + 1 {
        let off = j * n
        ignore(ortho_complex_flat_vec(x_re, x_im, off, x_re, x_im, j, n, 0.0))
        apply_complex_op_flat(
          matvec,
          x_re,
          x_im,
          off,
          ax_re,
          ax_im,
          off,
          n,
          "lobpcg_complex: matvec returned wrong length",
        )
      }
    }
  }
  if !converged {
    let mut all_ok = true
    for j = 0; j < k; j = j + 1 {
      let off = j * n
      let lam = vals.unsafe_get(j)
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let dr = ax_re.unsafe_get(off + i) - lam * x_re.unsafe_get(off + i)
        let di = ax_im.unsafe_get(off + i) - lam * x_im.unsafe_get(off + i)
        sq += dr * dr + di * di
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        all_ok = false
        break
      }
    }
    converged = all_ok
  }
  let vecs = @matrix.ComplexMatrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let off = j * n
    for i = 0; i < n; i = i + 1 {
      vecs.unsafe_set_parts(i, j, x_re.unsafe_get(off + i), x_im.unsafe_get(off + i))
    }
  }
  { eigenvalues: vals, eigenvectors: vecs, iterations, converged }
}

///|
/// Preconditioned complex Hermitian Block Davidson solver for standard `H * psi = e * psi`
/// and generalized `H * psi = e * S * psi` (when `b_matvec` is provided) eigenproblems.
///
/// Uses flat SoA `(re, im)` basis storage, incremental GEMM updates of `H_sub`/`S_sub`
/// between restarts, GEMM Ritz rotations, and diagonal preconditioning `(diag_h[i] - e_j)^{-1}`.
pub fn davidson_complex(
  matvec : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  diag_h : Array[Double],
  n : Int,
  k : Int,
  b_matvec? : (Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError,
  max_subspace? : Int = 0,
  tol? : Double = 1.0e-8,
  max_iter? : Int = 200,
) -> ComplexSparseEighResult raise @numeric.NumericError {
  if n < 1 || k < 1 || k > n {
    raise @numeric.InvalidDimension(
      "davidson_complex: requires n >= 1 and 1 <= k <= n (got n=\{n}, k=\{k})",
    )
  }
  if diag_h.length() != n {
    raise @numeric.InvalidDimension(
      "davidson_complex: diag_h length (\{diag_h.length()}) != n (\{n})",
    )
  }
  if tol <= 0.0 || max_iter < 1 {
    raise @numeric.InvalidInput(
      "davidson_complex: requires tol > 0 and max_iter >= 1",
    )
  }
  let max_sub = if max_subspace <= 0 {
    let target = if 4 * k > k + 20 { 4 * k } else { k + 20 }
    if target < n { target } else { n }
  } else {
    let min_sub = if 2 * k < n { 2 * k } else { n }
    let capped = if max_subspace < min_sub { min_sub } else { max_subspace }
    if capped < n { capped } else { n }
  }
  let is_gen = match b_matvec {
    Some(_) => true
    None => false
  }
  // Pick k indices with smallest diagonal entries of H as initial trial basis
  let chosen = Array::make(n, false)
  let init_idx : Array[Int] = []
  for _j = 0; _j < k; _j = _j + 1 {
    let mut best_i = -1
    let mut best_v = 1.0e308
    for i = 0; i < n; i = i + 1 {
      if !chosen.unsafe_get(i) {
        let di = diag_h.unsafe_get(i)
        if best_i < 0 || di < best_v {
          best_i = i
          best_v = di
        }
      }
    }
    chosen.unsafe_set(best_i, true)
    init_idx.push(best_i)
  }
  // Preallocated flat SoA basis buffers (cap = max_sub + 1 rows of length n)
  let cap = max_sub + 1
  let v_re = FixedArray::make(cap * n, 0.0)
  let v_im = FixedArray::make(cap * n, 0.0)
  let hv_re = FixedArray::make(cap * n, 0.0)
  let hv_im = FixedArray::make(cap * n, 0.0)
  let sv_re = FixedArray::make(if is_gen { cap * n } else { 0 }, 0.0)
  let sv_im = FixedArray::make(if is_gen { cap * n } else { 0 }, 0.0)
  // Ritz vector buffers (k rows of length n)
  let x_re = FixedArray::make(k * n, 0.0)
  let x_im = FixedArray::make(k * n, 0.0)
  let hx_re = FixedArray::make(k * n, 0.0)
  let hx_im = FixedArray::make(k * n, 0.0)
  let sx_re = FixedArray::make(if is_gen { k * n } else { 0 }, 0.0)
  let sx_im = FixedArray::make(if is_gen { k * n } else { 0 }, 0.0)
  // Correction vector buffers (up to k rows of length n)
  let corr_re = FixedArray::make(k * n, 0.0)
  let corr_im = FixedArray::make(k * n, 0.0)
  // Incremental projected matrices H_cache, S_cache (max_sub x max_sub) + GEMM scratch
  let h_cache_re = FixedArray::make(max_sub * max_sub, 0.0)
  let h_cache_im = FixedArray::make(max_sub * max_sub, 0.0)
  let s_cache_re = FixedArray::make(if is_gen { max_sub * max_sub } else { 0 }, 0.0)
  let s_cache_im = FixedArray::make(if is_gen { max_sub * max_sub } else { 0 }, 0.0)
  let bt_re = FixedArray::make(n * max_sub, 0.0)
  let bt_im = FixedArray::make(n * max_sub, 0.0)
  let blk_re = FixedArray::make(max_sub * max_sub, 0.0)
  let blk_im = FixedArray::make(max_sub * max_sub, 0.0)
  let ct_re = FixedArray::make(k * max_sub, 0.0)
  let ct_im = FixedArray::make(k * max_sub, 0.0)

  // Initialize first k trial vectors e_{init_idx[j]}
  for j = 0; j < k; j = j + 1 {
    let off = j * n
    v_re.unsafe_set(off + init_idx.unsafe_get(j), 1.0)
    x_re.unsafe_set(off + init_idx.unsafe_get(j), 1.0)
    apply_complex_op_flat(
      matvec,
      v_re,
      v_im,
      off,
      hv_re,
      hv_im,
      off,
      n,
      "davidson_complex: matvec returned wrong length",
    )
    match b_matvec {
      Some(s_mv) =>
        apply_complex_op_flat(
          s_mv,
          v_re,
          v_im,
          off,
          sv_re,
          sv_im,
          off,
          n,
          "davidson_complex: b_matvec returned wrong length",
        )
      None => ()
    }
  }
  let mut m = k
  let mut m_built = 0

  // Scale-relative Davidson preconditioner floor
  let mut diag_scale = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = diag_h.unsafe_get(i).abs()
    if d > diag_scale {
      diag_scale = d
    }
  }
  let precond_floor = if 1.0e-4 * diag_scale > 1.0e-12 {
    1.0e-4 * diag_scale
  } else {
    1.0e-12
  }
  let mut vals = Array::make(k, 0.0)
  let mut converged = false
  let mut iterations = 0
  let mut seed = 701
  for iter = 1; iter <= max_iter; iter = iter + 1 {
    iterations = iter
    // Incrementally update only newly added columns [m_built .. m) of H_cache (and S_cache) via GEMM
    let n_new = m - m_built
    if n_new > 0 {
      transpose_rows_slice(hv_re, m_built * n, n_new, n, bt_re)
      transpose_rows_slice(hv_im, m_built * n, n_new, n, bt_im)
      zgemm_vh_b_flat(m, n_new, n, v_re, v_im, bt_re, bt_im, blk_re, blk_im)
      for r = 0; r < m; r = r + 1 {
        let src_r = r * n_new
        let dst_r = r * max_sub + m_built
        for c = 0; c < n_new; c = c + 1 {
          let vr = blk_re.unsafe_get(src_r + c)
          let vi = blk_im.unsafe_get(src_r + c)
          let col = m_built + c
          if r == col {
            h_cache_re.unsafe_set(dst_r + c, vr)
            h_cache_im.unsafe_set(dst_r + c, 0.0)
          } else {
            h_cache_re.unsafe_set(dst_r + c, vr)
            h_cache_im.unsafe_set(dst_r + c, vi)
            h_cache_re.unsafe_set(col * max_sub + r, vr)
            h_cache_im.unsafe_set(col * max_sub + r, -vi)
          }
        }
      }
      // Symmetrize new diagonal block [m_built..m, m_built..m]
      for r = m_built; r < m; r = r + 1 {
        h_cache_im.unsafe_set(r * max_sub + r, 0.0)
        for c = r + 1; c < m; c = c + 1 {
          let ar = 0.5 * (h_cache_re.unsafe_get(r * max_sub + c) + h_cache_re.unsafe_get(c * max_sub + r))
          let ai = 0.5 * (h_cache_im.unsafe_get(r * max_sub + c) - h_cache_im.unsafe_get(c * max_sub + r))
          h_cache_re.unsafe_set(r * max_sub + c, ar)
          h_cache_im.unsafe_set(r * max_sub + c, ai)
          h_cache_re.unsafe_set(c * max_sub + r, ar)
          h_cache_im.unsafe_set(c * max_sub + r, -ai)
        }
      }
      if is_gen {
        transpose_rows_slice(sv_re, m_built * n, n_new, n, bt_re)
        transpose_rows_slice(sv_im, m_built * n, n_new, n, bt_im)
        zgemm_vh_b_flat(m, n_new, n, v_re, v_im, bt_re, bt_im, blk_re, blk_im)
        for r = 0; r < m; r = r + 1 {
          let src_r = r * n_new
          let dst_r = r * max_sub + m_built
          for c = 0; c < n_new; c = c + 1 {
            let vr = blk_re.unsafe_get(src_r + c)
            let vi = blk_im.unsafe_get(src_r + c)
            let col = m_built + c
            if r == col {
              s_cache_re.unsafe_set(dst_r + c, vr)
              s_cache_im.unsafe_set(dst_r + c, 0.0)
            } else {
              s_cache_re.unsafe_set(dst_r + c, vr)
              s_cache_im.unsafe_set(dst_r + c, vi)
              s_cache_re.unsafe_set(col * max_sub + r, vr)
              s_cache_im.unsafe_set(col * max_sub + r, -vi)
            }
          }
        }
        for r = m_built; r < m; r = r + 1 {
          s_cache_im.unsafe_set(r * max_sub + r, 0.0)
          for c = r + 1; c < m; c = c + 1 {
            let ar = 0.5 * (s_cache_re.unsafe_get(r * max_sub + c) + s_cache_re.unsafe_get(c * max_sub + r))
            let ai = 0.5 * (s_cache_im.unsafe_get(r * max_sub + c) - s_cache_im.unsafe_get(c * max_sub + r))
            s_cache_re.unsafe_set(r * max_sub + c, ar)
            s_cache_im.unsafe_set(r * max_sub + c, ai)
            s_cache_re.unsafe_set(c * max_sub + r, ar)
            s_cache_im.unsafe_set(c * max_sub + r, -ai)
          }
        }
      }
      m_built = m
    }
    // Extract active m x m projected H_sub (and S_sub) from cache
    let h_sub = @matrix.ComplexMatrix::zeros(m, m)
    let hs_re = h_sub.raw_re()
    let hs_im = h_sub.raw_im()
    for i = 0; i < m; i = i + 1 {
      let src_i = i * max_sub
      let dst_i = i * m
      for j = 0; j < m; j = j + 1 {
        hs_re.unsafe_set(dst_i + j, h_cache_re.unsafe_get(src_i + j))
        hs_im.unsafe_set(dst_i + j, h_cache_im.unsafe_get(src_i + j))
      }
    }
    let rr = if is_gen {
      let s_sub = @matrix.ComplexMatrix::zeros(m, m)
      let ss_re = s_sub.raw_re()
      let ss_im = s_sub.raw_im()
      for i = 0; i < m; i = i + 1 {
        let src_i = i * max_sub
        let dst_i = i * m
        for j = 0; j < m; j = j + 1 {
          ss_re.unsafe_set(dst_i + j, s_cache_re.unsafe_get(src_i + j))
          ss_im.unsafe_set(dst_i + j, s_cache_im.unsafe_get(src_i + j))
        }
      }
      @linalg.eigh_complex_generalized(h_sub, s_sub)
    } else {
      @linalg.eigh_complex(h_sub)
    }
    let c_mat = rr.vectors
    vals = Array::makei(k, fn(j) { rr.values.unsafe_get(j) })
    // Form lowest k Ritz vectors X = V * C, HX = HV * C (and SX = SV * C) via GEMM
    for j = 0; j < k; j = j + 1 {
      let row = j * m
      for r = 0; r < m; r = r + 1 {
        ct_re.unsafe_set(row + r, c_mat.unsafe_get_re(r, j))
        ct_im.unsafe_set(row + r, c_mat.unsafe_get_im(r, j))
      }
    }
    zgemm_flat(k, n, m, ct_re, ct_im, v_re, v_im, 0.0, x_re, x_im)
    zgemm_flat(k, n, m, ct_re, ct_im, hv_re, hv_im, 0.0, hx_re, hx_im)
    if is_gen {
      zgemm_flat(k, n, m, ct_re, ct_im, sv_re, sv_im, 0.0, sx_re, sx_im)
    }
    // Compute residuals and preconditioned correction vectors for unconverged pairs
    let mut n_corr = 0
    for j = 0; j < k; j = j + 1 {
      let lam = vals.unsafe_get(j)
      let off = j * n
      let rhs_re = if is_gen { sx_re } else { x_re }
      let rhs_im = if is_gen { sx_im } else { x_im }
      let mut sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let dr = hx_re.unsafe_get(off + i) - lam * rhs_re.unsafe_get(off + i)
        let di = hx_im.unsafe_get(off + i) - lam * rhs_im.unsafe_get(off + i)
        sq += dr * dr + di * di
      }
      let thr = tol * (if lam.abs() > 1.0 { lam.abs() } else { 1.0 })
      if sq.sqrt() > thr {
        let c_off = n_corr * n
        for i = 0; i < n; i = i + 1 {
          let dr = hx_re.unsafe_get(off + i) - lam * rhs_re.unsafe_get(off + i)
          let di = hx_im.unsafe_get(off + i) - lam * rhs_im.unsafe_get(off + i)
          let diff = diag_h.unsafe_get(i) - lam
          let denom = if diff.abs() < precond_floor {
            if diff >= 0.0 { precond_floor } else { -precond_floor }
          } else {
            diff
          }
          let inv_d = -1.0 / denom
          corr_re.unsafe_set(c_off + i, dr * inv_d)
          corr_im.unsafe_set(c_off + i, di * inv_d)
        }
        n_corr += 1
      }
    }
    if n_corr == 0 {
      converged = true
      break
    }
    // Subspace restart (collapse to current k Ritz vectors) if adding corrections exceeds max_sub
    if m + n_corr > max_sub && m > k {
      let mut new_m = 0
      for j = 0; j < k; j = j + 1 {
        let src_off = j * n
        let dst_off = new_m * n
        for i = 0; i < n; i = i + 1 {
          v_re.unsafe_set(dst_off + i, x_re.unsafe_get(src_off + i))
          v_im.unsafe_set(dst_off + i, x_im.unsafe_get(src_off + i))
          hv_re.unsafe_set(dst_off + i, hx_re.unsafe_get(src_off + i))
          hv_im.unsafe_set(dst_off + i, hx_im.unsafe_get(src_off + i))
        }
        if is_gen {
          for i = 0; i < n; i = i + 1 {
            sv_re.unsafe_set(dst_off + i, sx_re.unsafe_get(src_off + i))
            sv_im.unsafe_set(dst_off + i, sx_im.unsafe_get(src_off + i))
          }
          if ortho_complex_flat_triplet(
              v_re, v_im, hv_re, hv_im, sv_re, sv_im, dst_off, v_re, v_im, hv_re,
              hv_im, sv_re, sv_im, new_m, n, 1.0e-12,
            ) {
            new_m += 1
          }
        } else if ortho_complex_flat_paired(
            v_re, v_im, hv_re, hv_im, dst_off, v_re, v_im, hv_re, hv_im, new_m,
            n, 1.0e-12,
          ) {
          new_m += 1
        }
      }
      let mut fill_tries = 0
      while new_m < k && fill_tries < 4 * n + 64 {
        let dst_off = new_m * n
        fill_deterministic_complex_flat(v_re, v_im, dst_off, n, seed)
        seed += 1
        if ortho_complex_flat_vec(v_re, v_im, dst_off, v_re, v_im, new_m, n, 1.0e-12) {
          apply_complex_op_flat(
            matvec,
            v_re,
            v_im,
            dst_off,
            hv_re,
            hv_im,
            dst_off,
            n,
            "davidson_complex: matvec returned wrong length",
          )
          match b_matvec {
            Some(s_mv) =>
              apply_complex_op_flat(
                s_mv,
                v_re,
                v_im,
                dst_off,
                sv_re,
                sv_im,
                dst_off,
                n,
                "davidson_complex: b_matvec returned wrong length",
              )
            None => ()
          }
          new_m += 1
        }
        fill_tries += 1
      }
      if new_m < k {
        raise @numeric.NumericalInstability(
          "davidson_complex: failed to maintain orthonormal basis of size \{k} on restart",
        )
      }
      m = new_m
      m_built = 0
    }
    // Expand subspace with orthogonalized correction vectors
    let mut added = 0
    for c_idx = 0; c_idx < n_corr; c_idx = c_idx + 1 {
      if m >= n || m >= max_sub {
        break
      }
      let src_off = c_idx * n
      let dst_off = m * n
      for i = 0; i < n; i = i + 1 {
        v_re.unsafe_set(dst_off + i, corr_re.unsafe_get(src_off + i))
        v_im.unsafe_set(dst_off + i, corr_im.unsafe_get(src_off + i))
      }
      if ortho_complex_flat_vec(v_re, v_im, dst_off, v_re, v_im, m, n, 1.0e-12) {
        apply_complex_op_flat(
          matvec,
          v_re,
          v_im,
          dst_off,
          hv_re,
          hv_im,
          dst_off,
          n,
          "davidson_complex: matvec returned wrong length",
        )
        match b_matvec {
          Some(s_mv) =>
            apply_complex_op_flat(
              s_mv,
              v_re,
              v_im,
              dst_off,
              sv_re,
              sv_im,
              dst_off,
              n,
              "davidson_complex: b_matvec returned wrong length",
            )
          None => ()
        }
        m += 1
        added += 1
      }
    }
    if added == 0 && m < n && m < max_sub {
      let dst_off = m * n
      fill_deterministic_complex_flat(v_re, v_im, dst_off, n, seed)
      seed += 1
      if ortho_complex_flat_vec(v_re, v_im, dst_off, v_re, v_im, m, n, 1.0e-12) {
        apply_complex_op_flat(
          matvec,
          v_re,
          v_im,
          dst_off,
          hv_re,
          hv_im,
          dst_off,
          n,
          "davidson_complex: matvec returned wrong length",
        )
        match b_matvec {
          Some(s_mv) =>
            apply_complex_op_flat(
              s_mv,
              v_re,
              v_im,
              dst_off,
              sv_re,
              sv_im,
              dst_off,
              n,
              "davidson_complex: b_matvec returned wrong length",
            )
          None => ()
        }
        m += 1
      } else {
        break
      }
    }
  }
  let vecs = @matrix.ComplexMatrix::zeros(n, k)
  for j = 0; j < k; j = j + 1 {
    let off = j * n
    for i = 0; i < n; i = i + 1 {
      vecs.unsafe_set_parts(i, j, x_re.unsafe_get(off + i), x_im.unsafe_get(off + i))
    }
  }
  { eigenvalues: vals, eigenvectors: vecs, iterations, converged }
}
