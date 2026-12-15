///|
/// Randomized Singular Value Decomposition (`rsvd`, Halko–Martinsson–Tropp 2011)
/// and Generalized Real Schur Decomposition (`qz`, Moler–Stewart 1973).

///|
/// SplitMix64 state mixing step for seeding Xoshiro256**.
fn splitmix64_next(state : UInt64) -> (UInt64, UInt64) {
  let next = state + 0x9E3779B97F4A7C15UL
  let mut z = next
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z = z ^ (z >> 31)
  (next, z)
}

///|
/// 64-bit left rotation helper for Xoshiro256**.
fn rotl64(x : UInt64, k : Int) -> UInt64 {
  (x << k) | (x >> (64 - k))
}

///|
/// Deterministic Xoshiro256** PRNG state for cross-target reproducible randomized linear algebra.
priv struct Xoshiro256ss {
  mut s0 : UInt64
  mut s1 : UInt64
  mut s2 : UInt64
  mut s3 : UInt64
}

///|
fn Xoshiro256ss::from_seed(seed : UInt64) -> Xoshiro256ss {
  let (st0, w0) = splitmix64_next(seed)
  let (st1, w1) = splitmix64_next(st0)
  let (st2, w2) = splitmix64_next(st1)
  let (_, w3) = splitmix64_next(st2)
  if w0 == 0UL && w1 == 0UL && w2 == 0UL && w3 == 0UL {
    { s0: 0x9E3779B97F4A7C15UL, s1: 1UL, s2: 2UL, s3: 3UL }
  } else {
    { s0: w0, s1: w1, s2: w2, s3: w3 }
  }
}

///|
fn Xoshiro256ss::next_u64(self : Xoshiro256ss) -> UInt64 {
  let result = rotl64(self.s1 * 5UL, 7) * 9UL
  let t = self.s1 << 17
  self.s2 = self.s2 ^ self.s0
  self.s3 = self.s3 ^ self.s1
  self.s1 = self.s1 ^ self.s2
  self.s0 = self.s0 ^ self.s3
  self.s2 = self.s2 ^ t
  self.s3 = rotl64(self.s3, 45)
  result
}

///|
/// Uniform double strictly in `(0, 1)` from 53 high bits (safe for `@math.ln`).
fn Xoshiro256ss::next_uniform_open(self : Xoshiro256ss) -> Double {
  ((self.next_u64() >> 11).to_double() + 0.5) * (1.0 / 9007199254740992.0)
}

///|
/// Randomized Singular Value Decomposition (Halko–Martinsson–Tropp algorithm):
/// computes a rank-`rank` approximation `A ≈ U * diag(s) * Vt` where:
/// - `u` has shape `[m, rank]` with orthonormal columns
/// - `s` has length `rank` (non-negative, sorted descending)
/// - `vt` has shape `[rank, n]` with orthonormal rows
///
/// Uses a deterministic Gaussian random test matrix (Box-Muller with SplitMix64 + Xoshiro256**)
/// of width `l = min(rank + oversampling, min(m, n))` and `n_iter` QR-stabilized subspace
/// power iterations.
pub fn rsvd(
  a : @matrix.Matrix,
  rank : Int,
  oversampling? : Int = 10,
  n_iter? : Int = 2,
  seed? : UInt64 = 42UL,
) -> SvdResult raise @numeric.NumericError {
  let m = a.rows()
  let n = a.cols()
  let min_dim = @cmp.minimum(m, n)
  if m == 0 || n == 0 {
    raise @numeric.InvalidDimension("rsvd: matrix must be non-empty")
  }
  if rank <= 0 || rank > min_dim {
    raise @numeric.InvalidInput(
      "rsvd: rank must satisfy 1 <= rank <= min(m, n)",
    )
  }
  if oversampling < 0 {
    raise @numeric.InvalidInput("rsvd: oversampling must be non-negative")
  }
  if n_iter < 0 {
    raise @numeric.InvalidInput("rsvd: n_iter must be non-negative")
  }
  let l = if oversampling >= min_dim - rank {
    min_dim
  } else {
    rank + oversampling
  }
  // 1. Build deterministic Gaussian test matrix Omega [n, l] via Box-Muller
  let omega = @matrix.Matrix::zeros(n, l)
  let omega_raw = omega.raw_data()
  let rng = Xoshiro256ss::from_seed(seed)
  let total = n * l
  let two_pi = 2.0 * @numeric.PI
  let mut idx = 0
  while idx < total {
    let u1 = rng.next_uniform_open()
    let u2 = rng.next_uniform_open()
    let rad = (-2.0 * @math.ln(u1)).sqrt()
    let theta = two_pi * u2
    omega_raw.unsafe_set(idx, rad * @math.cos(theta))
    idx += 1
    if idx < total {
      omega_raw.unsafe_set(idx, rad * @math.sin(theta))
      idx += 1
    }
  }
  // 2. Range sketch Y = A * Omega [m, l] and thin QR orthogonalization
  let mut y = a.mat_mul(omega)
  let mut q = qr(y).q
  // 3. QR-stabilized subspace power iterations
  if n_iter > 0 {
    let at = a.transpose()
    for _iter = 0; _iter < n_iter; _iter = _iter + 1 {
      let z = at.mat_mul(q)
      let q_z = qr(z).q
      y = a.mat_mul(q_z)
      q = qr(y).q
    }
  }
  // 4. Project B = Q^T * A [l, n] and compute exact thin SVD(B)
  let b = q.transpose().mat_mul(a)
  let svd_b = svd(b)
  // 5. Slice U_b[:, 0..rank] [l, rank], form U = Q * U_b_trunc [m, rank], truncate s and Vt
  let ub_trunc = @matrix.Matrix::zeros(l, rank)
  let ub_raw = svd_b.u.raw_data()
  let ubt_raw = ub_trunc.raw_data()
  let ub_cols = svd_b.u.cols()
  for i = 0; i < l; i = i + 1 {
    let src_row = i * ub_cols
    let dst_row = i * rank
    for j = 0; j < rank; j = j + 1 {
      ubt_raw.unsafe_set(dst_row + j, ub_raw.unsafe_get(src_row + j))
    }
  }
  let u = q.mat_mul(ub_trunc)
  let s = Array::makei(rank, fn(j) { svd_b.s.unsafe_get(j) })
  let vt = @matrix.Matrix::zeros(rank, n)
  let vt_src = svd_b.vt.raw_data()
  let vt_dst = vt.raw_data()
  for i = 0; i < rank; i = i + 1 {
    let row_off = i * n
    for j = 0; j < n; j = j + 1 {
      vt_dst.unsafe_set(row_off + j, vt_src.unsafe_get(row_off + j))
    }
  }
  { u, s, vt }
}

///|
/// Result of the Generalized Real Schur Decomposition (QZ decomposition) of a real matrix
/// pair `(A, B)`:
/// - `A = Q * S * Z^T`
/// - `B = Q * T * Z^T`
/// where `Q` and `Z` are orthogonal (`Q^T * Q = I`, `Z^T * Z = I`), `T` is upper triangular,
/// `S` is upper quasi-triangular (1x1 and 2x2 diagonal blocks), and the generalized
/// eigenvalues are `(alpha_re[i] + i * alpha_im[i]) / beta[i]` (`beta[i] == 0.0` indicates
/// an infinite generalized eigenvalue).
#derive(Debug)
pub struct QzResult {
  s : @matrix.Matrix
  t : @matrix.Matrix
  q : @matrix.Matrix
  z : @matrix.Matrix
  alpha_re : Array[Double]
  alpha_im : Array[Double]
  beta : Array[Double]
}

///|
/// Computes Givens rotation `(c, s, r)` such that `[[c, s], [-s, c]] * [f, g]^T = [r, 0]^T`
/// with `c^2 + s^2 = 1` (overflow/underflow safe via `@math.hypot`).
fn qz_lartg(f : Double, g : Double) -> (Double, Double, Double) {
  if g == 0.0 {
    (1.0, 0.0, f)
  } else if f == 0.0 {
    if g >= 0.0 {
      (0.0, 1.0, g)
    } else {
      (0.0, -1.0, -g)
    }
  } else {
    let r = @math.hypot(f, g)
    (f / r, g / r, r)
  }
}

///|
/// Applies left Givens rotation `G(c, s) = [[c, s], [-s, c]]` to rows `(r1, r2)` of `S`
/// (`cols s_col_start..n-1`), `T` (`cols t_col_start..n-1`), and `Qt` (`cols 0..n-1`),
/// maintaining `S = Qt * A * Zt^T` and `T = Qt * B * Zt^T`.
fn qz_apply_left(
  s_raw : FixedArray[Double],
  t_raw : FixedArray[Double],
  qt_raw : FixedArray[Double],
  n : Int,
  r1 : Int,
  r2 : Int,
  c : Double,
  s : Double,
  s_col_start : Int,
  t_col_start : Int,
) -> Unit {
  if s == 0.0 && c == 1.0 {
    return
  }
  let o1 = r1 * n
  let o2 = r2 * n
  for j = s_col_start; j < n; j = j + 1 {
    let v1 = s_raw.unsafe_get(o1 + j)
    let v2 = s_raw.unsafe_get(o2 + j)
    s_raw.unsafe_set(o1 + j, c * v1 + s * v2)
    s_raw.unsafe_set(o2 + j, -s * v1 + c * v2)
  }
  for j = t_col_start; j < n; j = j + 1 {
    let v1 = t_raw.unsafe_get(o1 + j)
    let v2 = t_raw.unsafe_get(o2 + j)
    t_raw.unsafe_set(o1 + j, c * v1 + s * v2)
    t_raw.unsafe_set(o2 + j, -s * v1 + c * v2)
  }
  for j = 0; j < n; j = j + 1 {
    let v1 = qt_raw.unsafe_get(o1 + j)
    let v2 = qt_raw.unsafe_get(o2 + j)
    qt_raw.unsafe_set(o1 + j, c * v1 + s * v2)
    qt_raw.unsafe_set(o2 + j, -s * v1 + c * v2)
  }
}

///|
/// Applies right Givens rotation `G(c, s) = [[c, s], [-s, c]]` to columns `(c1, c2)` of `S`
/// (`rows 0..s_row_end`), `T` (`rows 0..t_row_end`), and `G^T` to rows `(c1, c2)` of `Zt`
/// (`cols 0..n-1`), maintaining `S = Qt * A * Zt^T` and `T = Qt * B * Zt^T`.
fn qz_apply_right(
  s_raw : FixedArray[Double],
  t_raw : FixedArray[Double],
  zt_raw : FixedArray[Double],
  n : Int,
  c1 : Int,
  c2 : Int,
  c : Double,
  s : Double,
  s_row_end : Int,
  t_row_end : Int,
) -> Unit {
  if s == 0.0 && c == 1.0 {
    return
  }
  for i = 0; i <= s_row_end; i = i + 1 {
    let ri = i * n
    let v1 = s_raw.unsafe_get(ri + c1)
    let v2 = s_raw.unsafe_get(ri + c2)
    s_raw.unsafe_set(ri + c1, c * v1 - s * v2)
    s_raw.unsafe_set(ri + c2, s * v1 + c * v2)
  }
  for i = 0; i <= t_row_end; i = i + 1 {
    let ri = i * n
    let v1 = t_raw.unsafe_get(ri + c1)
    let v2 = t_raw.unsafe_get(ri + c2)
    t_raw.unsafe_set(ri + c1, c * v1 - s * v2)
    t_raw.unsafe_set(ri + c2, s * v1 + c * v2)
  }
  let o1 = c1 * n
  let o2 = c2 * n
  for j = 0; j < n; j = j + 1 {
    let v1 = zt_raw.unsafe_get(o1 + j)
    let v2 = zt_raw.unsafe_get(o2 + j)
    zt_raw.unsafe_set(o1 + j, c * v1 - s * v2)
    zt_raw.unsafe_set(o2 + j, s * v1 + c * v2)
  }
}

///|
/// Negates row `r` of `S`, `T`, and `Qt` (orthogonal sign flip on `Q`) so `T[r, r] >= 0`.
fn qz_negate_row(
  s_raw : FixedArray[Double],
  t_raw : FixedArray[Double],
  qt_raw : FixedArray[Double],
  n : Int,
  r : Int,
) -> Unit {
  let off = r * n
  for j = 0; j < n; j = j + 1 {
    s_raw.unsafe_set(off + j, -s_raw.unsafe_get(off + j))
    t_raw.unsafe_set(off + j, -t_raw.unsafe_get(off + j))
    qt_raw.unsafe_set(off + j, -qt_raw.unsafe_get(off + j))
  }
}

///|
/// 32x32 tiled transpose of flat `n x n` row-major buffer `src` into a new `@matrix.Matrix`.
fn qz_transpose_flat(
  src : FixedArray[Double],
  n : Int,
) -> @matrix.Matrix raise @numeric.NumericError {
  let out = @matrix.Matrix::zeros(n, n)
  let dst = out.raw_data()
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
          dst.unsafe_set(j * n + i, src.unsafe_get(ri + j))
        }
      }
      j0 += tile
    }
    i0 += tile
  }
  out
}

///|
/// Computes the Generalized Real Schur Decomposition (QZ decomposition) of a real square
/// matrix pair `(A, B)` via the Moler–Stewart QZ algorithm:
/// - `A = Q * S * Z^T`
/// - `B = Q * T * Z^T`
/// with orthogonal `Q`, `Z`, upper triangular `T`, and upper quasi-triangular `S`.
pub fn qz(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> QzResult raise @numeric.NumericError {
  if !a.is_square() || !b.is_square() || a.rows() != b.rows() {
    raise @numeric.InvalidDimension(
      "qz: both matrices must be square and have identical dimensions",
    )
  }
  let n = a.rows()
  if n == 0 {
    return {
      s: @matrix.Matrix::zeros(0, 0),
      t: @matrix.Matrix::zeros(0, 0),
      q: @matrix.Matrix::zeros(0, 0),
      z: @matrix.Matrix::zeros(0, 0),
      alpha_re: [],
      alpha_im: [],
      beta: [],
    }
  }
  if n == 1 {
    let s_mat = a.copy()
    let t_mat = b.copy()
    let q_mat = @matrix.Matrix::identity(1)
    let z_mat = @matrix.Matrix::identity(1)
    if t_mat.unsafe_get(0, 0) < 0.0 {
      s_mat.unsafe_set(0, 0, -s_mat.unsafe_get(0, 0))
      t_mat.unsafe_set(0, 0, -t_mat.unsafe_get(0, 0))
      q_mat.unsafe_set(0, 0, -1.0)
    }
    return {
      s: s_mat,
      t: t_mat,
      q: q_mat,
      z: z_mat,
      alpha_re: [s_mat.unsafe_get(0, 0)],
      alpha_im: [0.0],
      beta: [t_mat.unsafe_get(0, 0)],
    }
  }

  // Step 1: Reduce B to upper triangular via Householder QR: B = Q0 * T, S = Q0^T * A, Z = I
  let qr_b = qr(b)
  let qt_mat = qr_b.q.transpose()
  let s_mat = qt_mat.mat_mul(a)
  let t_mat = qr_b.r.copy()
  let s_raw = s_mat.raw_data()
  let t_raw = t_mat.raw_data()
  let qt_raw = qt_mat.raw_data().copy()
  let zt_raw = FixedArray::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    zt_raw.unsafe_set(i * n + i, 1.0)
  }

  // Step 2: Reduce (S, T) to Hessenberg-triangular form using Givens rotations
  for j = 0; j < n - 2; j = j + 1 {
    for i = n - 1; i >= j + 2; i = i - 1 {
      // Zero S[i, j] via left Givens on rows (i - 1, i)
      let f = s_raw.unsafe_get((i - 1) * n + j)
      let g = s_raw.unsafe_get(i * n + j)
      if g != 0.0 {
        let (cl, sl, _) = qz_lartg(f, g)
        qz_apply_left(s_raw, t_raw, qt_raw, n, i - 1, i, cl, sl, j, i - 1)
        s_raw.unsafe_set(i * n + j, 0.0)
        // Restore upper triangular T by zeroing T[i, i - 1] via right Givens on cols (i - 1, i)
        let t_sub = t_raw.unsafe_get(i * n + (i - 1))
        if t_sub != 0.0 {
          let t_diag = t_raw.unsafe_get(i * n + i)
          let (cr, sr, _) = qz_lartg(t_diag, t_sub)
          qz_apply_right(s_raw, t_raw, zt_raw, n, i - 1, i, cr, sr, n - 1, i)
          t_raw.unsafe_set(i * n + (i - 1), 0.0)
        }
      }
    }
  }

  // Step 3: Implicit Francis QZ single/double-shift iteration with deflation & infinite eigenvalues
  let a_norm = s_mat.frobenius_norm()
  let b_norm = t_mat.frobenius_norm()
  let eps = @numeric.EPSILON
  let safmin = 1.0e-300
  let atol = @cmp.maximum(eps * a_norm, safmin)
  let btol = @cmp.maximum(eps * b_norm, safmin)

  let max_total_iter = @cmp.maximum(120, 60 * n)
  let mut ilast = n - 1
  let mut iter = 0
  let mut total_iter = 0
  let mut eshift = 0.0

  while ilast >= 0 {
    total_iter += 1
    if total_iter > max_total_iter {
      raise @numeric.NonConvergence("qz: QZ iteration did not converge")
    }
    // 3a. Scan upward for subdiagonal deflation in S
    let mut ifirst = 0
    for j = ilast; j >= 1; j = j - 1 {
      let s_diag_sum = s_raw.unsafe_get((j - 1) * n + (j - 1)).abs() +
        s_raw.unsafe_get(j * n + j).abs()
      let s_thresh = @cmp.maximum(atol, eps * s_diag_sum)
      if s_raw.unsafe_get(j * n + (j - 1)).abs() <= s_thresh {
        s_raw.unsafe_set(j * n + (j - 1), 0.0)
        ifirst = j
        break
      }
    }

    // 3b. Deflated 1x1 block at ilast
    if ifirst == ilast {
      let t_ii = t_raw.unsafe_get(ilast * n + ilast)
      if t_ii.abs() <= btol {
        t_raw.unsafe_set(ilast * n + ilast, 0.0)
      } else if t_ii < 0.0 {
        qz_negate_row(s_raw, t_raw, qt_raw, n, ilast)
      }
      ilast -= 1
      iter = 0
      continue
    }

    // 3c. Check for zero/negligible diagonal entry T[k, k] in [ifirst .. ilast] (infinite eigenvalue)
    let mut zero_t_idx = -1
    for k = ilast; k >= ifirst; k = k - 1 {
      if t_raw.unsafe_get(k * n + k).abs() <= btol {
        t_raw.unsafe_set(k * n + k, 0.0)
        zero_t_idx = k
        break
      }
    }
    if zero_t_idx >= 0 {
      // Chase zero diagonal of T down from zero_t_idx to ilast and deflate S[ilast, ilast - 1]
      for j = zero_t_idx; j < ilast; j = j + 1 {
        let t_top = t_raw.unsafe_get(j * n + (j + 1))
        let t_bot = t_raw.unsafe_get((j + 1) * n + (j + 1))
        if t_bot != 0.0 {
          let (cl, sl, _) = qz_lartg(t_top, t_bot)
          let s_col_start = if j > ifirst { j - 1 } else { j }
          qz_apply_left(
            s_raw, t_raw, qt_raw, n, j, j + 1, cl, sl, s_col_start, j + 1,
          )
          t_raw.unsafe_set((j + 1) * n + (j + 1), 0.0)
        }
        if j > ifirst {
          let s_bulge = s_raw.unsafe_get((j + 1) * n + (j - 1))
          if s_bulge != 0.0 {
            let s_diag = s_raw.unsafe_get((j + 1) * n + j)
            let (cr, sr, _) = qz_lartg(s_diag, s_bulge)
            qz_apply_right(
              s_raw, t_raw, zt_raw, n, j - 1, j, cr, sr, j + 1, j,
            )
            s_raw.unsafe_set((j + 1) * n + (j - 1), 0.0)
          }
        }
      }
      // Zero S[ilast, ilast - 1] via right Givens on cols (ilast - 1, ilast)
      let s_sub = s_raw.unsafe_get(ilast * n + (ilast - 1))
      if s_sub != 0.0 {
        let s_diag = s_raw.unsafe_get(ilast * n + ilast)
        let (cr, sr, _) = qz_lartg(s_diag, s_sub)
        qz_apply_right(
          s_raw,
          t_raw,
          zt_raw,
          n,
          ilast - 1,
          ilast,
          cr,
          sr,
          ilast,
          ilast,
        )
        s_raw.unsafe_set(ilast * n + (ilast - 1), 0.0)
      }
      t_raw.unsafe_set(ilast * n + ilast, 0.0)
      ilast -= 1
      iter = 0
      continue
    }

    // 3d. 2x2 active block [ilast - 1 .. ilast] with nonzero T diagonals
    if ifirst == ilast - 1 {
      let p = ilast - 1
      let q = ilast
      let mut split_done = false
      for _pass = 0; _pass < 3; _pass = _pass + 1 {
        let a11 = s_raw.unsafe_get(p * n + p)
        let a12 = s_raw.unsafe_get(p * n + q)
        let a21 = s_raw.unsafe_get(q * n + p)
        let a22 = s_raw.unsafe_get(q * n + q)
        let b11 = t_raw.unsafe_get(p * n + p)
        let b12 = t_raw.unsafe_get(p * n + q)
        let b22 = t_raw.unsafe_get(q * n + q)
        if a21.abs() <= atol {
          s_raw.unsafe_set(q * n + p, 0.0)
          split_done = true
          break
        }
        if b11.abs() <= btol || b22.abs() <= btol {
          break
        }
        let m11 = (a11 - b12 / b22 * a21) / b11
        let m12 = (a12 - b12 / b22 * a22) / b11
        let m21 = a21 / b22
        let m22 = a22 / b22
        let half_diff = 0.5 * (m11 - m22)
        let disc = half_diff * half_diff + m12 * m21
        if disc < 0.0 {
          // Complex conjugate pair: keep 2x2 block, ensure positive T diagonals
          if b11 < 0.0 {
            qz_negate_row(s_raw, t_raw, qt_raw, n, p)
          }
          if t_raw.unsafe_get(q * n + q) < 0.0 {
            qz_negate_row(s_raw, t_raw, qt_raw, n, q)
          }
          split_done = true
          break
        }
        // Real eigenvalues: split 2x2 block into two 1x1 blocks
        let tr = 0.5 * (m11 + m22)
        let sd = disc.sqrt()
        let lam = if half_diff >= 0.0 { tr + sd } else { tr - sd }
        let c00 = a11 - lam * b11
        let c01 = a12 - lam * b12
        let c10 = a21
        let c11 = a22 - lam * b22
        let n0 = @math.hypot(c00, c01)
        let n1 = @math.hypot(c10, c11)
        let (v0, v1) = if n0 >= n1 { (-c01, c00) } else { (-c11, c10) }
        if v0 != 0.0 || v1 != 0.0 {
          let (cz, sz, _) = qz_lartg(v0, -v1)
          qz_apply_right(s_raw, t_raw, zt_raw, n, p, q, cz, sz, q, q)
          let s0 = s_raw.unsafe_get(p * n + p)
          let s1 = s_raw.unsafe_get(q * n + p)
          let t0 = t_raw.unsafe_get(p * n + p)
          let t1 = t_raw.unsafe_get(q * n + p)
          let s_nrm = @math.hypot(s0, s1)
          let t_nrm = @math.hypot(t0, t1)
          let (cq, sq, _) = if t_nrm >= s_nrm {
            qz_lartg(t0, t1)
          } else {
            qz_lartg(s0, s1)
          }
          qz_apply_left(s_raw, t_raw, qt_raw, n, p, q, cq, sq, p, p)
          // Ensure T[q, p] is strictly zero
          let t_rem = t_raw.unsafe_get(q * n + p)
          if t_rem.abs() > btol {
            let (cr2, sr2, _) = qz_lartg(t_raw.unsafe_get(q * n + q), t_rem)
            qz_apply_right(s_raw, t_raw, zt_raw, n, p, q, cr2, sr2, q, q)
          }
          t_raw.unsafe_set(q * n + p, 0.0)
          if s_raw.unsafe_get(q * n + p).abs() <= 100.0 * atol {
            s_raw.unsafe_set(q * n + p, 0.0)
            split_done = true
            break
          }
        } else {
          s_raw.unsafe_set(q * n + p, 0.0)
          split_done = true
          break
        }
      }
      if split_done {
        if t_raw.unsafe_get(p * n + p) < 0.0 {
          qz_negate_row(s_raw, t_raw, qt_raw, n, p)
        }
        if t_raw.unsafe_get(q * n + q) < 0.0 {
          qz_negate_row(s_raw, t_raw, qt_raw, n, q)
        }
        ilast -= 2
        iter = 0
        continue
      }
      // If a pass exposed a zero T diagonal, loop back to handle it cleanly
      if t_raw.unsafe_get(p * n + p).abs() <= btol ||
        t_raw.unsafe_get(q * n + q).abs() <= btol {
        continue
      }
      // Fallback: accept converged 2x2 block
      if t_raw.unsafe_get(p * n + p) < 0.0 {
        qz_negate_row(s_raw, t_raw, qt_raw, n, p)
      }
      if t_raw.unsafe_get(q * n + q) < 0.0 {
        qz_negate_row(s_raw, t_raw, qt_raw, n, q)
      }
      ilast -= 2
      iter = 0
      continue
    }

    // 3e. Active block [ifirst .. ilast] of size >= 3: implicit QZ step
    iter += 1
    if iter % 10 == 0 {
      // Exceptional single-shift QZ step to break symmetry / cycling
      let p = ilast - 1
      let q = ilast
      let t_pp = t_raw.unsafe_get(p * n + p)
      let t_qq = t_raw.unsafe_get(q * n + q)
      if iter % 20 == 0 {
        eshift += s_raw.unsafe_get(q * n + q) / t_qq + 0.75
      } else {
        eshift += s_raw.unsafe_get(q * n + p) / t_pp
      }
      let mut x = s_raw.unsafe_get(ifirst * n + ifirst) -
        eshift * t_raw.unsafe_get(ifirst * n + ifirst)
      let mut y = s_raw.unsafe_get((ifirst + 1) * n + ifirst)
      for k = ifirst; k < ilast; k = k + 1 {
        let (cl, sl, _) = qz_lartg(x, y)
        let s_col_start = if k > ifirst { k - 1 } else { k }
        qz_apply_left(
          s_raw, t_raw, qt_raw, n, k, k + 1, cl, sl, s_col_start, k,
        )
        if k > ifirst {
          s_raw.unsafe_set((k + 1) * n + (k - 1), 0.0)
        }
        let t_bulge = t_raw.unsafe_get((k + 1) * n + k)
        let t_diag = t_raw.unsafe_get((k + 1) * n + (k + 1))
        let (cr, sr, _) = qz_lartg(t_diag, t_bulge)
        let s_row_end = @cmp.minimum(ilast, k + 2)
        qz_apply_right(
          s_raw, t_raw, zt_raw, n, k, k + 1, cr, sr, s_row_end, k + 1,
        )
        t_raw.unsafe_set((k + 1) * n + k, 0.0)
        if k + 2 <= ilast {
          x = s_raw.unsafe_get((k + 1) * n + k)
          y = s_raw.unsafe_get((k + 2) * n + k)
        }
      }
    } else {
      // Standard Francis implicit double-shift QZ step from trailing 2x2 pencil (S_22, T_22)
      let p = ilast - 1
      let q = ilast
      let bp = t_raw.unsafe_get(p * n + p)
      let bpq = t_raw.unsafe_get(p * n + q)
      let bq = t_raw.unsafe_get(q * n + q)
      let w11 = s_raw.unsafe_get(p * n + p) / bp
      let w21 = s_raw.unsafe_get(q * n + p) / bp
      let w12 = (s_raw.unsafe_get(p * n + q) - w11 * bpq) / bq
      let w22 = (s_raw.unsafe_get(q * n + q) - w21 * bpq) / bq

      // First column of (H - mu1*I)*(H - mu2*I) where H = S * T^-1 at i0 = ifirst
      let i0 = ifirst
      let i1 = ifirst + 1
      let i2 = ifirst + 2
      let b00 = t_raw.unsafe_get(i0 * n + i0)
      let b01 = t_raw.unsafe_get(i0 * n + i1)
      let b11 = t_raw.unsafe_get(i1 * n + i1)
      let h00 = s_raw.unsafe_get(i0 * n + i0) / b00
      let h10 = s_raw.unsafe_get(i1 * n + i0) / b00
      let h01 = (s_raw.unsafe_get(i0 * n + i1) - h00 * b01) / b11
      let h11 = (s_raw.unsafe_get(i1 * n + i1) - h10 * b01) / b11
      let h21 = s_raw.unsafe_get(i2 * n + i1) / b11

      let mut x = (h00 - w11) * (h00 - w22) - w12 * w21 + h01 * h10
      let mut y = h10 * (h00 - w11 + (h11 - w22))
      let mut z = h10 * h21

      // Chase 3-element bulge through k = ifirst .. ilast - 2
      for k = ifirst; k <= ilast - 2; k = k + 1 {
        let sc = @cmp.maximum(x.abs(), @cmp.maximum(y.abs(), z.abs()))
        if sc > 0.0 {
          let inv_sc = 1.0 / sc
          let xs = x * inv_sc
          let ys = y * inv_sc
          let zs = z * inv_sc
          let s_col_start = if k > ifirst { k - 1 } else { k }
          // Step 1a: Left Givens on rows (k + 1, k + 2) to zero zs using ys
          let (c1, s1, r1) = qz_lartg(ys, zs)
          qz_apply_left(
            s_raw,
            t_raw,
            qt_raw,
            n,
            k + 1,
            k + 2,
            c1,
            s1,
            s_col_start,
            k + 1,
          )
          // Step 1b: Left Givens on rows (k, k + 1) to zero r1 using xs
          let (c2, s2, _) = qz_lartg(xs, r1)
          qz_apply_left(
            s_raw, t_raw, qt_raw, n, k, k + 1, c2, s2, s_col_start, k,
          )
          if k > ifirst {
            s_raw.unsafe_set((k + 1) * n + (k - 1), 0.0)
            s_raw.unsafe_set((k + 2) * n + (k - 1), 0.0)
          }
          // Step 2a: Restore T[k + 2, k + 1] = 0 via right Givens on cols (k + 1, k + 2)
          let s_row_end = @cmp.minimum(ilast, k + 3)
          let tb1 = t_raw.unsafe_get((k + 2) * n + (k + 1))
          if tb1 != 0.0 {
            let td1 = t_raw.unsafe_get((k + 2) * n + (k + 2))
            let (cr1, sr1, _) = qz_lartg(td1, tb1)
            qz_apply_right(
              s_raw,
              t_raw,
              zt_raw,
              n,
              k + 1,
              k + 2,
              cr1,
              sr1,
              s_row_end,
              k + 2,
            )
            t_raw.unsafe_set((k + 2) * n + (k + 1), 0.0)
          }
          // Step 2b: Restore T[k + 1, k] = 0 via right Givens on cols (k, k + 1)
          let tb2 = t_raw.unsafe_get((k + 1) * n + k)
          if tb2 != 0.0 {
            let td2 = t_raw.unsafe_get((k + 1) * n + (k + 1))
            let (cr2, sr2, _) = qz_lartg(td2, tb2)
            qz_apply_right(
              s_raw,
              t_raw,
              zt_raw,
              n,
              k,
              k + 1,
              cr2,
              sr2,
              s_row_end,
              k + 1,
            )
            t_raw.unsafe_set((k + 1) * n + k, 0.0)
          }
        }
        if k < ilast - 2 {
          x = s_raw.unsafe_get((k + 1) * n + k)
          y = s_raw.unsafe_get((k + 2) * n + k)
          z = s_raw.unsafe_get((k + 3) * n + k)
        }
      }
      // Final 2-element bulge cleanup at rows (ilast - 1, ilast), col ilast - 2
      let col_b = ilast - 2
      let f_last = s_raw.unsafe_get((ilast - 1) * n + col_b)
      let g_last = s_raw.unsafe_get(ilast * n + col_b)
      if g_last != 0.0 {
        let (cl, sl, _) = qz_lartg(f_last, g_last)
        qz_apply_left(
          s_raw,
          t_raw,
          qt_raw,
          n,
          ilast - 1,
          ilast,
          cl,
          sl,
          col_b,
          ilast - 1,
        )
        s_raw.unsafe_set(ilast * n + col_b, 0.0)
        let tb_last = t_raw.unsafe_get(ilast * n + (ilast - 1))
        if tb_last != 0.0 {
          let td_last = t_raw.unsafe_get(ilast * n + ilast)
          let (cr, sr, _) = qz_lartg(td_last, tb_last)
          qz_apply_right(
            s_raw,
            t_raw,
            zt_raw,
            n,
            ilast - 1,
            ilast,
            cr,
            sr,
            ilast,
            ilast,
          )
          t_raw.unsafe_set(ilast * n + (ilast - 1), 0.0)
        }
      }
    }
  }

  // Step 4: Clean strictly below subdiagonal of S and strictly below diagonal of T
  for i = 1; i < n; i = i + 1 {
    let ri = i * n
    for j = 0; j < i; j = j + 1 {
      t_raw.unsafe_set(ri + j, 0.0)
    }
    for j = 0; j < i - 1; j = j + 1 {
      s_raw.unsafe_set(ri + j, 0.0)
    }
  }

  let q_mat = qz_transpose_flat(qt_raw, n)
  let z_mat = qz_transpose_flat(zt_raw, n)

  // Step 5: Extract generalized eigenvalues (alpha_re, alpha_im, beta) top-down
  let alpha_re : Array[Double] = []
  let alpha_im : Array[Double] = []
  let beta : Array[Double] = []
  let mut idx = 0
  while idx < n {
    let sub_thresh = @cmp.maximum(
      atol,
      eps *
      (s_raw.unsafe_get(idx * n + idx).abs() +
      (if idx + 1 < n {
        s_raw.unsafe_get((idx + 1) * n + (idx + 1)).abs()
      } else {
        0.0
      })),
    )
    if idx + 1 < n && s_raw.unsafe_get((idx + 1) * n + idx).abs() > sub_thresh {
      let a11 = s_raw.unsafe_get(idx * n + idx)
      let a12 = s_raw.unsafe_get(idx * n + (idx + 1))
      let a21 = s_raw.unsafe_get((idx + 1) * n + idx)
      let a22 = s_raw.unsafe_get((idx + 1) * n + (idx + 1))
      let b11 = t_raw.unsafe_get(idx * n + idx)
      let b12 = t_raw.unsafe_get(idx * n + (idx + 1))
      let b22 = t_raw.unsafe_get((idx + 1) * n + (idx + 1))
      let m11 = (a11 - b12 / b22 * a21) / b11
      let m12 = (a12 - b12 / b22 * a22) / b11
      let m21 = a21 / b22
      let m22 = a22 / b22
      let tr = 0.5 * (m11 + m22)
      let half_diff = 0.5 * (m11 - m22)
      let disc = half_diff * half_diff + m12 * m21
      let b_scale = (b11.abs() * b22.abs()).sqrt()
      if disc < 0.0 {
        let im = (-disc).sqrt()
        alpha_re.push(tr * b_scale)
        alpha_im.push(im * b_scale)
        beta.push(b_scale)
        alpha_re.push(tr * b_scale)
        alpha_im.push(-im * b_scale)
        beta.push(b_scale)
      } else {
        let sd = disc.sqrt()
        alpha_re.push((tr + sd) * b_scale)
        alpha_im.push(0.0)
        beta.push(b_scale)
        alpha_re.push((tr - sd) * b_scale)
        alpha_im.push(0.0)
        beta.push(b_scale)
      }
      idx += 2
    } else {
      if idx + 1 < n {
        s_raw.unsafe_set((idx + 1) * n + idx, 0.0)
      }
      let aii = s_raw.unsafe_get(idx * n + idx)
      let bii = t_raw.unsafe_get(idx * n + idx)
      if bii.abs() <= btol {
        alpha_re.push(aii)
        alpha_im.push(0.0)
        beta.push(0.0)
      } else if bii < 0.0 {
        alpha_re.push(-aii)
        alpha_im.push(0.0)
        beta.push(-bii)
      } else {
        alpha_re.push(aii)
        alpha_im.push(0.0)
        beta.push(bii)
      }
      idx += 1
    }
  }
  { s: s_mat, t: t_mat, q: q_mat, z: z_mat, alpha_re, alpha_im, beta }
}
