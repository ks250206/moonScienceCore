///|
/// Advanced dense linear algebra: multi-RHS solve, generalized symmetric eigenproblem,
/// and Higham (2005) adaptive Padé(3/5/7/9/13) scaling-and-squaring matrix exponential `expm`.

///|
/// Solves `A * X = B` for multiple right-hand side columns `B` (`n x k`) using a single LU
/// factorization and unit-stride row-major multi-RHS triangular solves (zero per-column allocations).
pub fn solve_matrix(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() || b.rows() != a.rows() {
    raise @numeric.InvalidDimension("solve_matrix: incompatible shapes")
  }
  let n = a.rows()
  let k = b.cols()
  if n == 0 || k == 0 {
    return @matrix.Matrix::zeros(n, k)
  }
  let (w, perm, _) = lu_factor_raw(a)
  let out = @matrix.Matrix::zeros(n, k)
  let out_raw = out.raw_data()
  let b_raw = b.raw_data()
  // Permute rows: out[i, :] = B[perm[i], :]
  for i = 0; i < n; i = i + 1 {
    let src = perm.unsafe_get(i) * k
    let dst = i * k
    for j = 0; j < k; j = j + 1 {
      out_raw.unsafe_set(dst + j, b_raw.unsafe_get(src + j))
    }
  }
  lu_solve_multi_raw(w, perm, n, out_raw, k)
  out
}

///|
/// Solves `L * X = B` for lower-triangular `L` (`n x n`) and multi-RHS `B` (`n x k`)
/// in row-major order.
fn solve_lower_left(
  l : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = l.rows()
  let k = b.cols()
  let out = b.copy()
  let l_raw = l.raw_data()
  let x_raw = out.raw_data()
  for i = 0; i < n; i = i + 1 {
    let ri_l = i * n
    let ri_x = i * k
    for p = 0; p < i; p = p + 1 {
      let lip = l_raw.unsafe_get(ri_l + p)
      if lip != 0.0 {
        let rp_x = p * k
        for j = 0; j < k; j = j + 1 {
          x_raw.unsafe_set(
            ri_x + j,
            x_raw.unsafe_get(ri_x + j) - lip * x_raw.unsafe_get(rp_x + j),
          )
        }
      }
    }
    let diag = l_raw.unsafe_get(ri_l + i)
    if diag.abs() <= 1.0e-300 {
      raise @numeric.SingularMatrix("solve_lower_left: zero diagonal")
    }
    let inv_d = 1.0 / diag
    for j = 0; j < k; j = j + 1 {
      x_raw.unsafe_set(ri_x + j, x_raw.unsafe_get(ri_x + j) * inv_d)
    }
  }
  out
}

///|
/// Solves `L^T * X = B` for lower-triangular `L` (`n x n`) and multi-RHS `B` (`n x k`)
/// via backward row-major SAXPY sweeps (streams rows of `L` and `X` contiguously).
fn solve_lower_t_left(
  l : @matrix.Matrix,
  b : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = l.rows()
  let k = b.cols()
  let out = b.copy()
  let l_raw = l.raw_data()
  let x_raw = out.raw_data()
  for i = n - 1; i >= 0; i = i - 1 {
    let ri_l = i * n
    let ri_x = i * k
    let diag = l_raw.unsafe_get(ri_l + i)
    if diag.abs() <= 1.0e-300 {
      raise @numeric.SingularMatrix("solve_lower_t_left: zero diagonal")
    }
    let inv_d = 1.0 / diag
    for j = 0; j < k; j = j + 1 {
      x_raw.unsafe_set(ri_x + j, x_raw.unsafe_get(ri_x + j) * inv_d)
    }
    for r = 0; r < i; r = r + 1 {
      let lir = l_raw.unsafe_get(ri_l + r)
      if lir != 0.0 {
        let rr_x = r * k
        for j = 0; j < k; j = j + 1 {
          x_raw.unsafe_set(
            rr_x + j,
            x_raw.unsafe_get(rr_x + j) - lir * x_raw.unsafe_get(ri_x + j),
          )
        }
      }
    }
  }
  out
}

///|
/// Generalized symmetric eigenvalue decomposition `A * v = lambda * B * v` for symmetric `A`
/// and symmetric positive definite `B`. Reduces via Cholesky `B = L * L^T` and direct triangular
/// solves `L^-1 A L^-T` (avoiding `inv(L)` and full GEMMs), returning ascending eigenvalues and
/// B-orthonormal eigenvectors (`V^T * B * V = I`).
pub fn eigh_generalized(
  a : @matrix.Matrix,
  b : @matrix.Matrix,
) -> EighResult raise @numeric.NumericError {
  if !a.is_square() || !b.is_square() || a.rows() != b.rows() {
    raise @numeric.InvalidDimension(
      "eigh_generalized: A and B must be square of equal size",
    )
  }
  let n = a.rows()
  if n == 0 {
    return { eigenvalues: [], eigenvectors: @matrix.Matrix::zeros(0, 0), }
  }
  let chol = cholesky(b)
  // W = L^-1 * A, then C^T = L^-1 * W^T => C = (C^T)^T = L^-1 * A * L^-T
  let w = solve_lower_left(chol.l, a)
  let c_mat = solve_lower_left(chol.l, w.transpose()).transpose()
  let std_eig = eigh(c_mat)
  // Back-transform V = L^-T * Y via direct triangular solve L^T * V = Y
  let vecs = solve_lower_t_left(chol.l, std_eig.eigenvectors)
  for j = 0; j < n; j = j + 1 {
    let mut max_i = 0
    for i = 1; i < n; i = i + 1 {
      if vecs.unsafe_get(i, j).abs() > vecs.unsafe_get(max_i, j).abs() {
        max_i = i
      }
    }
    if vecs.unsafe_get(max_i, j) < 0.0 {
      for i = 0; i < n; i = i + 1 {
        vecs.unsafe_set(i, j, -vecs.unsafe_get(i, j))
      }
    }
  }
  { eigenvalues: std_eig.eigenvalues, eigenvectors: vecs, }
}

///|
/// Helper: `out = c0 * I + c1 * m1 + c2 * m2 + c3 * m3` in a single flat pass.
fn pade_lincomb3(
  n : Int32,
  c0 : Double,
  c1 : Double,
  m1 : @matrix.Matrix,
  c2 : Double,
  m2 : @matrix.Matrix,
  c3 : Double,
  m3 : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let out = @matrix.Matrix::zeros(n, n)
  let o = out.raw_data()
  let r1 = m1.raw_data()
  let r2 = m2.raw_data()
  let r3 = m3.raw_data()
  let total = n * n
  for i = 0; i < total; i = i + 1 {
    o.unsafe_set(
      i,
      c1 * r1.unsafe_get(i) + c2 * r2.unsafe_get(i) + c3 * r3.unsafe_get(i),
    )
  }
  if c0 != 0.0 {
    for i = 0; i < n; i = i + 1 {
      let idx = i * n + i
      o.unsafe_set(idx, o.unsafe_get(idx) + c0)
    }
  }
  out
}

///|
/// Matrix exponential `exp(A)` via Higham (2005) adaptive scaling-and-squaring with
/// diagonal Padé(3/5/7/9/13) approximants and buffer reuse during squaring.
pub fn expm(a : @matrix.Matrix) -> @matrix.Matrix raise @numeric.NumericError {
  if !a.is_square() {
    raise @numeric.InvalidDimension("expm: matrix must be square")
  }
  let n = a.rows()
  if n == 0 {
    return @matrix.Matrix::zeros(0, 0)
  }
  let norm_a = a.norm_1()
  let theta3 = 1.495585217958292e-2
  let theta5 = 2.539398330063230e-1
  let theta7 = 9.504178996162932e-1
  let theta9 = 2.097847961257068e0
  let theta13 = 5.371920351148152e0
  let mut s = 0
  let (u, v) = if norm_a <= theta3 {
    // Padé(3, 3): 2 GEMMs, 0 squarings
    let a2 = a.mat_mul(a)
    let u_even = @matrix.Matrix::zeros(n, n)
    let v_mat = @matrix.Matrix::zeros(n, n)
    let ue = u_even.raw_data()
    let vr = v_mat.raw_data()
    let r2 = a2.raw_data()
    let total = n * n
    for i = 0; i < total; i = i + 1 {
      let x = r2.unsafe_get(i)
      ue.unsafe_set(i, x)
      vr.unsafe_set(i, 12.0 * x)
    }
    for i = 0; i < n; i = i + 1 {
      let idx = i * n + i
      ue.unsafe_set(idx, ue.unsafe_get(idx) + 60.0)
      vr.unsafe_set(idx, vr.unsafe_get(idx) + 120.0)
    }
    (a.mat_mul(u_even), v_mat)
  } else if norm_a <= theta5 {
    // Padé(5, 5): 3 GEMMs, 0 squarings
    let a2 = a.mat_mul(a)
    let a4 = a2.mat_mul(a2)
    let u_even = @matrix.Matrix::zeros(n, n)
    let v_mat = @matrix.Matrix::zeros(n, n)
    let ue = u_even.raw_data()
    let vr = v_mat.raw_data()
    let r2 = a2.raw_data()
    let r4 = a4.raw_data()
    let total = n * n
    for i = 0; i < total; i = i + 1 {
      let x2 = r2.unsafe_get(i)
      let x4 = r4.unsafe_get(i)
      ue.unsafe_set(i, 420.0 * x2 + x4)
      vr.unsafe_set(i, 3360.0 * x2 + 30.0 * x4)
    }
    for i = 0; i < n; i = i + 1 {
      let idx = i * n + i
      ue.unsafe_set(idx, ue.unsafe_get(idx) + 15120.0)
      vr.unsafe_set(idx, vr.unsafe_get(idx) + 30240.0)
    }
    (a.mat_mul(u_even), v_mat)
  } else if norm_a <= theta7 {
    // Padé(7, 7): 4 GEMMs, 0 squarings
    let a2 = a.mat_mul(a)
    let a4 = a2.mat_mul(a2)
    let a6 = a4.mat_mul(a2)
    let u_even = pade_lincomb3(n, 8648640.0, 277200.0, a2, 1512.0, a4, 1.0, a6)
    let v_mat = pade_lincomb3(
      n, 17297280.0, 1995840.0, a2, 25200.0, a4, 56.0, a6,
    )
    (a.mat_mul(u_even), v_mat)
  } else if norm_a <= theta9 {
    // Padé(9, 9): 5 GEMMs, 0 squarings
    let a2 = a.mat_mul(a)
    let a4 = a2.mat_mul(a2)
    let a6 = a4.mat_mul(a2)
    let a8 = a4.mat_mul(a4)
    let u_even = @matrix.Matrix::zeros(n, n)
    let v_mat = @matrix.Matrix::zeros(n, n)
    let ue = u_even.raw_data()
    let vr = v_mat.raw_data()
    let r2 = a2.raw_data()
    let r4 = a4.raw_data()
    let r6 = a6.raw_data()
    let r8 = a8.raw_data()
    let total = n * n
    for i = 0; i < total; i = i + 1 {
      let x2 = r2.unsafe_get(i)
      let x4 = r4.unsafe_get(i)
      let x6 = r6.unsafe_get(i)
      let x8 = r8.unsafe_get(i)
      ue.unsafe_set(i, 302702400.0 * x2 + 2162160.0 * x4 + 3960.0 * x6 + x8)
      vr.unsafe_set(
        i,
        2075673600.0 * x2 + 30270240.0 * x4 + 110880.0 * x6 + 90.0 * x8,
      )
    }
    for i = 0; i < n; i = i + 1 {
      let idx = i * n + i
      ue.unsafe_set(idx, ue.unsafe_get(idx) + 8821612800.0)
      vr.unsafe_set(idx, vr.unsafe_get(idx) + 17643225600.0)
    }
    (a.mat_mul(u_even), v_mat)
  } else {
    // Padé(13, 13) with scaling so ||A1||_1 <= theta13
    let mut scale = 1.0
    while norm_a / scale > theta13 {
      s += 1
      scale *= 2.0
    }
    let a1 = if s > 0 { a.scale(1.0 / scale) } else { a }
    let a2 = a1.mat_mul(a1)
    let a4 = a2.mat_mul(a2)
    let a6 = a4.mat_mul(a2)
    let u_hi = pade_lincomb3(n, 0.0, 40840800.0, a2, 16380.0, a4, 1.0, a6)
    let u_lo = pade_lincomb3(
      n, 32382376266240000.0, 1187353796428800.0, a2, 10559470521600.0, a4, 33522128640.0,
      a6,
    )
    let u_even = a6.mat_mul(u_hi)
    let uer = u_even.raw_data()
    let ulr = u_lo.raw_data()
    let total = n * n
    for i = 0; i < total; i = i + 1 {
      uer.unsafe_set(i, uer.unsafe_get(i) + ulr.unsafe_get(i))
    }
    let u_mat = a1.mat_mul(u_even)
    let v_hi = pade_lincomb3(n, 0.0, 1323241920.0, a2, 960960.0, a4, 182.0, a6)
    let v_lo = pade_lincomb3(
      n, 64764752532480000.0, 7771770303897600.0, a2, 129060195264000.0, a4, 670442572800.0,
      a6,
    )
    let v_mat = a6.mat_mul(v_hi)
    let vmr = v_mat.raw_data()
    let vlr = v_lo.raw_data()
    for i = 0; i < total; i = i + 1 {
      vmr.unsafe_set(i, vmr.unsafe_get(i) + vlr.unsafe_get(i))
    }
    (u_mat, v_mat)
  }
  // Solve (V - U) * R = (V + U)
  let total = n * n
  let lhs = @matrix.Matrix::zeros(n, n)
  let rhs = @matrix.Matrix::zeros(n, n)
  let lr = lhs.raw_data()
  let rr = rhs.raw_data()
  let ur = u.raw_data()
  let vr = v.raw_data()
  for i = 0; i < total; i = i + 1 {
    let vi = vr.unsafe_get(i)
    let ui = ur.unsafe_get(i)
    lr.unsafe_set(i, vi - ui)
    rr.unsafe_set(i, vi + ui)
  }
  let mut r = solve_matrix(lhs, rhs)
  if s > 0 {
    // Reuse 2 buffers during repeated squaring
    let mut tmp = @matrix.Matrix::zeros(n, n)
    for _i = 0; _i < s; _i = _i + 1 {
      r.mat_mul_into(r, tmp)
      let swap = r
      r = tmp
      tmp = swap
    }
  }
  r
}
