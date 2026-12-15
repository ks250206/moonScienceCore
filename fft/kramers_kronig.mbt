///|
/// Exact singularity-subtracted composite trapezoidal Kramers–Kronig
/// principal-value transform:
///
/// `y_re(x_i) = offset + (2 / pi) * P int_{x_0}^{x_{n-1}} (x' * y_im(x')) / (x'^2 - x_i^2) dx'`
///
/// Automatically dispatches to an exact O(n log n) 4-FFT split-array
/// Toeplitz + Hankel convolution on uniform grids with `n >= 64`, and falls
/// back to the exact O(n^2) direct composite trapezoidal evaluation on
/// non-uniform grids or `n < 64`.

///|
/// Local derivative `g'(x_i)` using a 5-point 4th-order centered stencil on
/// locally uniform interior grids, falling back to exact 3-point Lagrange
/// quadratic interpolation on non-uniform transitions and boundaries.
fn kk_local_derivative(
  xs : Array[Double],
  gs : Array[Double],
  i : Int32,
) -> Double {
  let n = xs.length()
  if i >= 2 && i <= n - 3 {
    let h = xs[i + 1] - xs[i]
    let tol = 1.0e-7 * h
    if (xs[i] - xs[i - 1] - h).abs() <= tol &&
      (xs[i - 1] - xs[i - 2] - h).abs() <= tol &&
      (xs[i + 2] - xs[i + 1] - h).abs() <= tol {
      return (-gs[i + 2] + 8.0 * gs[i + 1] - 8.0 * gs[i - 1] + gs[i - 2]) /
        (12.0 * h)
    }
  }
  if i == 0 {
    let h0 = xs[1] - xs[0]
    let h1 = xs[2] - xs[1]
    let d0 = (gs[1] - gs[0]) / h0
    let d1 = (gs[2] - gs[1]) / h1
    d0 - h0 / (h0 + h1) * (d1 - d0)
  } else if i == n - 1 {
    let h0 = xs[n - 2] - xs[n - 3]
    let h1 = xs[n - 1] - xs[n - 2]
    let d0 = (gs[n - 2] - gs[n - 3]) / h0
    let d1 = (gs[n - 1] - gs[n - 2]) / h1
    d1 + h1 / (h0 + h1) * (d1 - d0)
  } else {
    let hl = xs[i] - xs[i - 1]
    let hr = xs[i + 1] - xs[i]
    (hl * (gs[i + 1] - gs[i]) / hr + hr * (gs[i] - gs[i - 1]) / hl) / (hl + hr)
  }
}

///|
/// Checks whether an ascending grid `xs` is uniform within relative tolerance
/// `1e-9` (both per-step and cumulative against `xs[0] + i * h`).
fn kk_is_uniform_grid(xs : Array[Double]) -> Bool {
  let n = xs.length()
  if n < 2 {
    return false
  }
  let x0 = xs[0]
  let h = (xs[n - 1] - x0) / (n - 1).to_double()
  if h <= 0.0 {
    return false
  }
  let tol = 1.0e-9 * h
  for i = 1; i < n; i = i + 1 {
    if (xs[i] - xs[i - 1] - h).abs() > tol {
      return false
    }
    if (xs[i] - (x0 + i.to_double() * h)).abs() > tol {
      return false
    }
  }
  true
}

///|
/// Analytic logarithmic boundary term for the finite-window Kramers–Kronig transform:
/// `(g(x_i) / pi) * ln|(b^2 - x_i^2) / (x_i^2 - a^2)|`, with one-step exterior
/// regularization `a_ext = max(0, a - h_0)` at `i == 0` and `b_ext = b + h_{n-1}`
/// at `i == n - 1`.
///
/// When `xs[0] == 0.0`, causality assumes an odd imaginary part `imag_y(0) = 0`, under
/// which the logarithmic endpoint term vanishes (`0.0`) at `x = 0`.
fn kk_boundary_term(
  xs : Array[Double],
  gi : Double,
  i : Int32,
  a : Double,
  b : Double,
  a2 : Double,
  b2 : Double,
  inv_pi : Double,
) -> Double {
  if gi == 0.0 {
    return 0.0
  }
  let n = xs.length()
  let e = xs[i]
  let e2 = e * e
  if i > 0 && i < n - 1 {
    gi * inv_pi * @math.ln((b2 - e2) / (e2 - a2))
  } else if i == 0 {
    if e == 0.0 {
      0.0
    } else {
      let h0 = xs[1] - xs[0]
      let a_ext = if a > h0 { a - h0 } else { 0.0 }
      let denom = e2 - a_ext * a_ext
      if denom > 0.0 {
        gi * inv_pi * @math.ln((b2 - e2) / denom)
      } else {
        0.0
      }
    }
  } else {
    let h_last = xs[n - 1] - xs[n - 2]
    let b_ext = b + h_last
    gi * inv_pi * @math.ln((b_ext * b_ext - e2) / (e2 - a2))
  }
}

///|
/// Validates `(x, imag_y)` and normalizes them into strictly ascending order.
/// Returns `(xs, gs, was_descending)`.
fn kk_normalize_ascending(
  x : Array[Double],
  imag_y : Array[Double],
) -> (Array[Double], Array[Double], Bool) raise @numeric.NumericError {
  let n = x.length()
  if n < 3 || n != imag_y.length() {
    raise @numeric.InvalidInput(
      "kramers_kronig: requires at least 3 points with matching x and imag_y lengths",
    )
  }
  let descending = x[0] > x[n - 1]
  let xs = Array::make(n, 0.0)
  let gs = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let src = if descending { n - 1 - i } else { i }
    let xi = x[src]
    let yi = imag_y[src]
    if !@numeric.is_finite(xi) || !@numeric.is_finite(yi) {
      raise @numeric.InvalidInput(
        "kramers_kronig: non-finite value at index \{src}",
      )
    }
    if xi < 0.0 {
      raise @numeric.InvalidInput(
        "kramers_kronig: x must be non-negative (found \{xi} at index \{src})",
      )
    }
    xs[i] = xi
    gs[i] = yi
    if i > 0 && xs[i] <= xs[i - 1] {
      raise @numeric.InvalidInput(
        "kramers_kronig: x must be strictly monotonic (violation at index \{src})",
      )
    }
  }
  (xs, gs, descending)
}

///|
/// Direct O(n^2) singularity-subtracted composite trapezoidal Kramers–Kronig
/// transform on an already-validated strictly ascending grid `(xs, gs)`.
fn kramers_kronig_direct_asc(
  xs : Array[Double],
  gs : Array[Double],
  offset : Double,
) -> Array[Double] {
  let n = xs.length()
  let a = xs[0]
  let b = xs[n - 1]
  let a2 = a * a
  let b2 = b * b

  let weights = Array::make(n, 0.0)
  weights[0] = 0.5 * (xs[1] - xs[0])
  for j = 1; j < n - 1; j = j + 1 {
    weights[j] = 0.5 * (xs[j + 1] - xs[j - 1])
  }
  weights[n - 1] = 0.5 * (xs[n - 1] - xs[n - 2])

  let derivs = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    derivs[i] = kk_local_derivative(xs, gs, i)
  }

  let out_asc = Array::make(n, 0.0)
  let two_over_pi = 2.0 / @numeric.PI
  let inv_pi = 1.0 / @numeric.PI

  for i = 0; i < n; i = i + 1 {
    let e = xs[i]
    let e2 = e * e
    let gi = gs[i]
    let mut integral = 0.0

    for j = 0; j < n; j = j + 1 {
      let val = if j == i {
        if e == 0.0 {
          derivs[i]
        } else {
          0.5 * derivs[i]
        }
      } else {
        let xj = xs[j]
        xj * (gs[j] - gi) / (xj * xj - e2)
      }
      integral += weights[j] * val
    }

    let boundary = kk_boundary_term(xs, gi, i, a, b, a2, b2, inv_pi)
    out_asc[i] = offset + two_over_pi * integral + boundary
  }
  out_asc
}

///|
/// Exact O(n log n) 4-FFT split-array Toeplitz + Hankel Kramers–Kronig
/// transform on a validated uniform ascending grid `(xs, gs)`.
///
/// Uses the exact partial-fraction identity:
/// `x_j / (x_j^2 - x_i^2) = 0.5 * (1 / (x_j - x_i) + 1 / (x_j + x_i))`
/// to evaluate `sum_{j != i} w_j * x_j * (g_j - g_i) / (x_j^2 - x_i^2)` via
/// 4 zero-padded split-array FFTs of length `m = next_pow2(2 * n)`:
/// packing `(w_tilde_j * g_j, w_tilde_j)` into one complex vector and the real
/// Toeplitz and Hankel kernels `(k_T, k_H)` into a second complex vector
/// unpacked via Hermitian symmetry.
fn kramers_kronig_fft_asc(
  xs : Array[Double],
  gs : Array[Double],
  offset : Double,
) -> Array[Double] {
  let n = xs.length()
  let a = xs[0]
  let b = xs[n - 1]
  let a2 = a * a
  let b2 = b * b
  let h = (b - a) / (n - 1).to_double()
  let m = next_pow2(2 * n)

  let plan = FftPlan::new(m) catch {
    _ => return kramers_kronig_direct_asc(xs, gs, offset)
  }

  let z_re = FixedArray::make(m, 0.0)
  let z_im = FixedArray::make(m, 0.0)
  let k_re = FixedArray::make(m, 0.0)
  let k_im = FixedArray::make(m, 0.0)

  // Scale-invariant trapezoidal weights: w_tilde = 0.5 at endpoints, 1.0 interior
  z_re.unsafe_set(0, 0.5 * gs[0])
  z_im.unsafe_set(0, 0.5)
  for j = 1; j < n - 1; j = j + 1 {
    z_re.unsafe_set(j, gs[j])
    z_im.unsafe_set(j, 1.0)
  }
  z_re.unsafe_set(n - 1, 0.5 * gs[n - 1])
  z_im.unsafe_set(n - 1, 0.5)

  // Toeplitz kernel k_T: k_T[d] = -1/d, k_T[m - d] = +1/d for d = 1..n-1, k_T[0] = 0
  for d = 1; d < n; d = d + 1 {
    let inv_d = 1.0 / d.to_double()
    k_re.unsafe_set(d, -inv_d)
    k_re.unsafe_set(m - d, inv_d)
  }

  // Hankel kernel k_H: k_H[2n - 2 - s] = 1 / (2*a/h + s) for s = 1..2n-2, k_H[2n-2] = 0
  let two_a_over_h = 2.0 * a / h
  let max_s = 2 * n - 2
  for s = 1; s <= max_s; s = s + 1 {
    k_im.unsafe_set(max_s - s, 1.0 / (two_a_over_h + s.to_double()))
  }

  try {
    plan.transform_split_in_place(z_re, z_im)
    plan.transform_split_in_place(k_re, k_im)
  } catch {
    _ => return kramers_kronig_direct_asc(xs, gs, offset)
  }

  // Unpack K_T and K_H from K = FFT(k_T + i * k_H) and multiply with Z in-place:
  // (z_re, z_im) <- Z * K_T,  (k_re, k_im) <- Z * K_H
  let kt0 = k_re.unsafe_get(0)
  let kh0 = k_im.unsafe_get(0)
  let z0r = z_re.unsafe_get(0)
  let z0i = z_im.unsafe_get(0)
  z_re.unsafe_set(0, z0r * kt0)
  z_im.unsafe_set(0, z0i * kt0)
  k_re.unsafe_set(0, z0r * kh0)
  k_im.unsafe_set(0, z0i * kh0)

  let half = m >> 1
  let kth = k_re.unsafe_get(half)
  let khh = k_im.unsafe_get(half)
  let zhr = z_re.unsafe_get(half)
  let zhi = z_im.unsafe_get(half)
  z_re.unsafe_set(half, zhr * kth)
  z_im.unsafe_set(half, zhi * kth)
  k_re.unsafe_set(half, zhr * khh)
  k_im.unsafe_set(half, zhi * khh)

  for u = 1; u < half; u = u + 1 {
    let u2 = m - u
    let r1 = k_re.unsafe_get(u)
    let i1 = k_im.unsafe_get(u)
    let r2 = k_re.unsafe_get(u2)
    let i2 = k_im.unsafe_get(u2)
    let kt_r = 0.5 * (r1 + r2)
    let kt_i = 0.5 * (i1 - i2)
    let kh_r = 0.5 * (i1 + i2)
    let kh_i = 0.5 * (r2 - r1)

    let z1r = z_re.unsafe_get(u)
    let z1i = z_im.unsafe_get(u)
    z_re.unsafe_set(u, z1r * kt_r - z1i * kt_i)
    z_im.unsafe_set(u, z1r * kt_i + z1i * kt_r)
    k_re.unsafe_set(u, z1r * kh_r - z1i * kh_i)
    k_im.unsafe_set(u, z1r * kh_i + z1i * kh_r)

    // By Hermitian symmetry of real kernels: K_T[m - u] = conj(K_T[u]), K_H[m - u] = conj(K_H[u])
    let z2r = z_re.unsafe_get(u2)
    let z2i = z_im.unsafe_get(u2)
    z_re.unsafe_set(u2, z2r * kt_r + z2i * kt_i)
    z_im.unsafe_set(u2, z2i * kt_r - z2r * kt_i)
    k_re.unsafe_set(u2, z2r * kh_r + z2i * kh_i)
    k_im.unsafe_set(u2, z2i * kh_r - z2r * kh_i)
  }

  try {
    plan.transform_split_in_place(z_re, z_im, inverse=true)
    plan.transform_split_in_place(k_re, k_im, inverse=true)
  } catch {
    _ => return kramers_kronig_direct_asc(xs, gs, offset)
  }

  let out_asc = Array::make(n, 0.0)
  let two_over_pi = 2.0 / @numeric.PI
  let inv_pi = 1.0 / @numeric.PI
  for i = 0; i < n; i = i + 1 {
    let e = xs[i]
    let gi = gs[i]
    let wi = if i == 0 || i == n - 1 { 0.5 * h } else { h }
    let deriv = kk_local_derivative(xs, gs, i)
    let diag = if e == 0.0 { deriv } else { 0.5 * deriv }
    let t_sum = z_re.unsafe_get(i) - gi * z_im.unsafe_get(i)
    let h_idx = max_s - i
    let h_sum = k_re.unsafe_get(h_idx) - gi * k_im.unsafe_get(h_idx)
    let integral = wi * diag + 0.5 * (t_sum + h_sum)
    let boundary = kk_boundary_term(xs, gi, i, a, b, a2, b2, inv_pi)
    out_asc[i] = offset + two_over_pi * integral + boundary
  }
  out_asc
}

///|
/// Computes the exact singularity-subtracted composite trapezoidal
/// Kramers–Kronig principal-value transform:
///
/// `y_re(x_i) = offset + (2 / pi) * P int_{x_0}^{x_{n-1}} (x' * y_im(x')) / (x'^2 - x_i^2) dx'`
///
/// using the singularity-subtracted identity:
/// `P int_a^b x' g(x') / (x'^2 - x^2) dx' = int_a^b x' (g(x') - g(x)) / (x'^2 - x^2) dx' + (g(x) / 2) * ln|(b^2 - x^2) / (a^2 - x^2)|`,
/// where the diagonal `x' = x` limit is evaluated via L'Hôpital's rule
/// (`g'(x) / 2` for `x > 0`, `g'(0)` for `x = 0`).
///
/// Supports both strictly ascending and strictly descending non-negative grids
/// `x` (preserving input ordering in the returned array). On uniform grids
/// (`|h_i - h| <= 1e-9 * h`) with `n >= 64`, automatically dispatches to an
/// exact `O(n log n)` 4-FFT split-array Toeplitz + Hankel convolution; falls
/// back to the exact `O(n^2)` direct sum for non-uniform grids or `n < 64`.
///
/// **Finite spectral window truncation near endpoints**:
/// Because the integral is evaluated over the finite measured range
/// `[a, b] = [min(x), max(x)]` rather than `[0, inf)`, omitted spectral weight
/// outside `[a, b]` introduces systematic truncation bias near the lower and
/// upper window boundaries. At the endpoints `x = a` and `x = b` (when
/// `imag_y` is non-zero), the analytic logarithmic boundary term is
/// regularized by extending the integration limit by one local grid step
/// (`a_ext = max(0, a - h_0)` at the lower edge, `b_ext = b + h_{n-1}` at the
/// upper edge), avoiding a logarithmic singularity while remaining an endpoint
/// approximation. When `x[0] == 0.0` (or `min(x) == 0.0` on a descending grid),
/// causality assumes an odd imaginary part `imag_y(0) = 0`, under which the
/// logarithmic endpoint term vanishes at `x = 0`. For quantitative accuracy,
/// evaluate interior points well away from the window edges or extend `x` so
/// that `imag_y` decays near zero at both endpoints.
///
/// Raises `@numeric.InvalidInput` if `offset` or any entry of `x` / `imag_y`
/// is non-finite, if `x.length() != imag_y.length()` or `x.length() < 3`, if
/// any `x[i] < 0.0`, or if `x` is not strictly monotonic.
pub fn kramers_kronig(
  x : Array[Double],
  imag_y : Array[Double],
  offset~ : Double = 0.0,
) -> Array[Double] raise @numeric.NumericError {
  if !@numeric.is_finite(offset) {
    raise @numeric.InvalidInput("kramers_kronig: offset must be finite")
  }
  let (xs, gs, was_descending) = kk_normalize_ascending(x, imag_y)
  let n = xs.length()
  let out_asc = if n >= 64 && kk_is_uniform_grid(xs) {
    kramers_kronig_fft_asc(xs, gs, offset)
  } else {
    kramers_kronig_direct_asc(xs, gs, offset)
  }
  if was_descending {
    let out = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      out[i] = out_asc[n - 1 - i]
    }
    out
  } else {
    out_asc
  }
}
