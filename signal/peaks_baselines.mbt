///|
/// Scientific signal processing (Part 1): peak profiles, smoothing, baseline correction
/// (ALS, arPLS, airPLS, SNIP, Shirley, Tougaard, ModPoly), and peak detection with prominence & FWHM.

///|
/// Normalized Gaussian lineshape with integrated area `amplitude`, center `center`, and std `sigma`.
pub fn gaussian(
  x : Double,
  amplitude : Double,
  center : Double,
  sigma : Double,
) -> Double {
  let u = (x - center) / sigma
  amplitude / (sigma * @numeric.SQRT_2 * @numeric.SQRT_PI) * @math.exp(-0.5 * u * u)
}

///|
/// Normalized Lorentzian (Cauchy) lineshape with integrated area `amplitude`, center `center`, and HWHM `gamma`.
pub fn lorentzian(
  x : Double,
  amplitude : Double,
  center : Double,
  gamma : Double,
) -> Double {
  let dx = x - center
  amplitude * gamma / (@numeric.PI * (dx * dx + gamma * gamma))
}

///|
/// Exact normalized Voigt lineshape with integrated area `amplitude`, Gaussian std `sigma`,
/// and Lorentzian HWHM `gamma`.
pub fn voigt(
  x : Double,
  amplitude : Double,
  center : Double,
  sigma : Double,
  gamma : Double,
) -> Double raise @numeric.NumericError {
  amplitude * @special.voigt_profile(x - center, sigma, gamma)
}

///|
/// Pseudo-Voigt lineshape: linear blend `(1 - eta) * Gaussian + eta * Lorentzian` sharing FWHM.
/// `sigma` is the HWHM (so `FWHM = 2 * sigma`) and `fraction` (`eta in [0, 1]`) is the Lorentzian weight.
pub fn pseudo_voigt(
  x : Double,
  amplitude : Double,
  center : Double,
  sigma : Double,
  fraction : Double,
) -> Double {
  let sigma_g = sigma / (2.0 * @numeric.LN_2).sqrt()
  let g = gaussian(x, amplitude, center, sigma_g)
  let l = lorentzian(x, amplitude, center, sigma)
  (1.0 - fraction) * g + fraction * l
}

///|
/// Doniach-Sunjic asymmetric lineshape for metallic XPS core-level peaks.
/// `alpha in [0, 1)` controls high-binding-energy tail asymmetry (`alpha = 0` reduces to Lorentzian).
pub fn doniach_sunjic(
  x : Double,
  amplitude : Double,
  center : Double,
  gamma : Double,
  alpha : Double,
) -> Double {
  let dx = x - center
  let num = @math.cos(
    0.5 * @numeric.PI * alpha + (1.0 - alpha) * @math.atan2(dx, gamma),
  )
  let denom = @math.pow(dx * dx + gamma * gamma, 0.5 * (1.0 - alpha))
  amplitude * num / denom
}

///|
/// Fast integer power `base^exp` for non-negative integer `exp`.
fn pow_nonneg_int(base : Double, exp : Int) -> Double {
  if exp == 0 {
    return 1.0
  }
  if exp == 1 {
    return base
  }
  if exp == 2 {
    return base * base
  }
  let mut acc = 1.0
  let mut b = base
  let mut e = exp
  while e > 0 {
    if (e & 1) == 1 {
      acc *= b
    }
    b *= b
    e = e >> 1
  }
  acc
}

///|
/// In-place unboxed Householder QR factorization of column-major `m x p` matrix `a` (`m >= p`).
/// Stores `R` in upper triangle of `a` (`R[r, c] = a[c*m + r]`), reflector tails below diagonal,
/// and reflector scalars in `tau[0..p-1]`. Returns `true` if full rank (`|R[k,k]| > 1e-13 * norm`).
fn qr_factor_colmajor(
  a : FixedArray[Double],
  tau : FixedArray[Double],
  m : Int,
  p : Int,
) -> Bool {
  let mut full_rank = true
  for k = 0; k < p; k = k + 1 {
    let col_k = k * m
    let mut sum_sq = 0.0
    for i = k; i < m; i = i + 1 {
      let v = a.unsafe_get(col_k + i)
      sum_sq += v * v
    }
    let norm = sum_sq.sqrt()
    if norm <= 1.0e-13 {
      tau.unsafe_set(k, 0.0)
      full_rank = false
      continue
    }
    let x0 = a.unsafe_get(col_k + k)
    let alpha = if x0 >= 0.0 { -norm } else { norm }
    let v0 = x0 - alpha
    let inv_v0 = 1.0 / v0
    for i = k + 1; i < m; i = i + 1 {
      a.unsafe_set(col_k + i, a.unsafe_get(col_k + i) * inv_v0)
    }
    let beta = -v0 / alpha
    a.unsafe_set(col_k + k, alpha)
    tau.unsafe_set(k, beta)
    for j = k + 1; j < p; j = j + 1 {
      let col_j = j * m
      let mut dot = a.unsafe_get(col_j + k)
      for i = k + 1; i < m; i = i + 1 {
        dot += a.unsafe_get(col_k + i) * a.unsafe_get(col_j + i)
      }
      let s = beta * dot
      a.unsafe_set(col_j + k, a.unsafe_get(col_j + k) - s)
      for i = k + 1; i < m; i = i + 1 {
        a.unsafe_set(
          col_j + i,
          a.unsafe_get(col_j + i) - s * a.unsafe_get(col_k + i),
        )
      }
    }
  }
  full_rank
}

///|
/// Solve least-squares `min ||A c - rhs||_2` in-place given factors `(a, tau)` from `qr_factor_colmajor`.
/// Overwrites `rhs` and writes solution into `coeffs[0..p-1]`.
fn qr_solve_from_factors(
  a : FixedArray[Double],
  tau : FixedArray[Double],
  rhs : FixedArray[Double],
  coeffs : FixedArray[Double],
  m : Int,
  p : Int,
) -> Unit {
  for k = 0; k < p; k = k + 1 {
    let beta = tau.unsafe_get(k)
    if beta == 0.0 {
      continue
    }
    let col_k = k * m
    let mut dot = rhs.unsafe_get(k)
    for i = k + 1; i < m; i = i + 1 {
      dot += a.unsafe_get(col_k + i) * rhs.unsafe_get(i)
    }
    let s = beta * dot
    rhs.unsafe_set(k, rhs.unsafe_get(k) - s)
    for i = k + 1; i < m; i = i + 1 {
      rhs.unsafe_set(i, rhs.unsafe_get(i) - s * a.unsafe_get(col_k + i))
    }
  }
  for k = p - 1; k >= 0; k = k - 1 {
    let mut acc = rhs.unsafe_get(k)
    for j = k + 1; j < p; j = j + 1 {
      acc -= a.unsafe_get(j * m + k) * coeffs.unsafe_get(j)
    }
    coeffs.unsafe_set(k, acc / a.unsafe_get(k * m + k))
  }
}

///|
/// Compute row `row_idx` of `A^+ = R^{-1} Q^T` into `out[0..m-1]` using factors `(a, tau)`.
fn qr_pinv_row_from_factors(
  a : FixedArray[Double],
  tau : FixedArray[Double],
  row_idx : Int,
  out : FixedArray[Double],
  m : Int,
  p : Int,
) -> Unit {
  for i = 0; i < m; i = i + 1 {
    out.unsafe_set(i, 0.0)
  }
  // Solve R^T * v = e_{row_idx}
  out.unsafe_set(row_idx, 1.0 / a.unsafe_get(row_idx * m + row_idx))
  for k = row_idx + 1; k < p; k = k + 1 {
    let col_k = k * m
    let mut acc = 0.0
    for j = row_idx; j < k; j = j + 1 {
      acc -= a.unsafe_get(col_k + j) * out.unsafe_get(j)
    }
    out.unsafe_set(k, acc / a.unsafe_get(col_k + k))
  }
  // Apply Q = H_0 * H_1 * ... * H_{p-1} to v
  for k = p - 1; k >= 0; k = k - 1 {
    let beta = tau.unsafe_get(k)
    if beta == 0.0 {
      continue
    }
    let col_k = k * m
    let mut dot = out.unsafe_get(k)
    for i = k + 1; i < m; i = i + 1 {
      dot += a.unsafe_get(col_k + i) * out.unsafe_get(i)
    }
    let s = beta * dot
    out.unsafe_set(k, out.unsafe_get(k) - s)
    for i = k + 1; i < m; i = i + 1 {
      out.unsafe_set(i, out.unsafe_get(i) - s * a.unsafe_get(col_k + i))
    }
  }
}

///|
/// Build column-major normalized Vandermonde matrix `m x cols` on `[-1, 1]` and QR-factor it.
fn build_savgol_qr(
  window_length : Int,
  polyorder : Int,
) -> (FixedArray[Double], FixedArray[Double], Double) {
  let half = window_length / 2
  let cols = polyorder + 1
  let pos_scale = if half > 0 { half.to_double() } else { 1.0 }
  let inv_scale = 1.0 / pos_scale
  let a = FixedArray::make(window_length * cols, 0.0)
  for r = 0; r < window_length; r = r + 1 {
    let u = (r - half).to_double() * inv_scale
    let mut p = 1.0
    for c = 0; c < cols; c = c + 1 {
      a.unsafe_set(c * window_length + r, p)
      p *= u
    }
  }
  let tau = FixedArray::make(cols, 0.0)
  ignore(qr_factor_colmajor(a, tau, window_length, cols))
  (a, tau, pos_scale)
}

///|
/// Computes Savitzky-Golay FIR filter coefficients for odd `window_length` and polynomial `polyorder`.
/// Uses unboxed Householder QR on `FixedArray` (zero SVD allocations).
pub fn savgol_coeffs(
  window_length : Int,
  polyorder : Int,
  deriv? : Int = 0,
  delta? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  if window_length < 1 || window_length % 2 == 0 {
    raise @numeric.InvalidInput("savgol_coeffs: window_length must be positive and odd")
  }
  if polyorder < 0 || polyorder >= window_length {
    raise @numeric.InvalidInput("savgol_coeffs: requires 0 <= polyorder < window_length")
  }
  if deriv < 0 || deriv > polyorder {
    raise @numeric.InvalidInput("savgol_coeffs: requires 0 <= deriv <= polyorder")
  }
  let cols = polyorder + 1
  let (a, tau, pos_scale) = build_savgol_qr(window_length, polyorder)
  let row = FixedArray::make(window_length, 0.0)
  qr_pinv_row_from_factors(a, tau, deriv, row, window_length, cols)
  let mut fact = 1.0
  for k = 2; k <= deriv; k = k + 1 {
    fact *= k.to_double()
  }
  let scale = fact / pow_nonneg_int(pos_scale * delta, deriv)
  Array::makei(window_length, fn(i) { row.unsafe_get(i) * scale })
}

///|
/// Savitzky-Golay smoothing and differentiation filter using SciPy's standard `mode='interp'`
/// polynomial edge handling (exact for polynomials up to `polyorder` at all indices,
/// including odd derivatives at boundaries) and fast O(N*W) convolution in the interior.
/// Reuses a single unboxed Householder QR factorization for both interior and edges.
pub fn savgol_filter(
  y : Array[Double],
  window_length : Int,
  polyorder : Int,
  deriv? : Int = 0,
  delta? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  let n = y.length()
  if n == 0 {
    return []
  }
  if window_length < 1 || window_length % 2 == 0 {
    raise @numeric.InvalidInput("savgol_filter: window_length must be positive and odd")
  }
  if polyorder < 0 || polyorder >= window_length {
    raise @numeric.InvalidInput("savgol_filter: requires 0 <= polyorder < window_length")
  }
  if deriv < 0 || deriv > polyorder {
    raise @numeric.InvalidInput("savgol_filter: requires 0 <= deriv <= polyorder")
  }
  if window_length > n {
    raise @numeric.InvalidInput("savgol_filter: window_length exceeds signal length")
  }
  let half = window_length / 2
  let cols = polyorder + 1
  // Single unboxed Householder QR factorization reused for interior filter + both edges!
  let (a, tau, pos_scale) = build_savgol_qr(window_length, polyorder)
  let coeffs = FixedArray::make(window_length, 0.0)
  qr_pinv_row_from_factors(a, tau, deriv, coeffs, window_length, cols)
  let mut fact = 1.0
  for k = 2; k <= deriv; k = k + 1 {
    fact *= k.to_double()
  }
  let inv_delta_pow = 1.0 / pow_nonneg_int(pos_scale * delta, deriv)
  let coeff_scale = fact * inv_delta_pow
  for k = 0; k < window_length; k = k + 1 {
    coeffs.unsafe_set(k, coeffs.unsafe_get(k) * coeff_scale)
  }
  let out = Array::make(n, 0.0)
  // Interior points: fast O(N * W) dot product
  for i = half; i < n - half; i = i + 1 {
    let base = i - half
    let mut sum = 0.0
    for k = 0; k < window_length; k = k + 1 {
      sum += coeffs.unsafe_get(k) * y.unsafe_get(base + k)
    }
    out.unsafe_set(i, sum)
  }
  // Edge points: reuse the same QR factors for left and right windows
  if half > 0 {
    let rhs = FixedArray::make(window_length, 0.0)
    let c_poly = FixedArray::make(cols, 0.0)
    let falling = FixedArray::make(cols, 0.0)
    for k = deriv; k <= polyorder; k = k + 1 {
      let mut f = 1.0
      for d = 0; d < deriv; d = d + 1 {
        f *= (k - d).to_double()
      }
      falling.unsafe_set(k, f)
    }
    let inv_pos_scale = 1.0 / pos_scale
    // Left edge [0 .. half - 1]
    for r = 0; r < window_length; r = r + 1 {
      rhs.unsafe_set(r, y.unsafe_get(r))
    }
    qr_solve_from_factors(a, tau, rhs, c_poly, window_length, cols)
    for i = 0; i < half; i = i + 1 {
      let u = (i.to_double() - pos_scale) * inv_pos_scale
      // Horner evaluation of derivative polynomial
      let mut acc = 0.0
      for k = polyorder; k >= deriv; k = k - 1 {
        acc = acc * u + c_poly.unsafe_get(k) * falling.unsafe_get(k)
      }
      out.unsafe_set(i, acc * inv_delta_pow)
    }
    // Right edge [n - half .. n - 1]
    let base_r = n - window_length
    for r = 0; r < window_length; r = r + 1 {
      rhs.unsafe_set(r, y.unsafe_get(base_r + r))
    }
    qr_solve_from_factors(a, tau, rhs, c_poly, window_length, cols)
    for i = n - half; i < n; i = i + 1 {
      let u = ((i - base_r).to_double() - pos_scale) * inv_pos_scale
      let mut acc = 0.0
      for k = polyorder; k >= deriv; k = k - 1 {
        acc = acc * u + c_poly.unsafe_get(k) * falling.unsafe_get(k)
      }
      out.unsafe_set(i, acc * inv_delta_pow)
    }
  }
  out
}

///|
/// Savitzky-Golay / local polynomial smoothing and differentiation on arbitrary physical
/// coordinates `(x, y)` (supports both uniform and non-uniform grids).
/// Automatically dispatches to the O(N*W) uniform fast path when `x` is uniformly spaced,
/// and uses tiny unboxed `FixedArray` Householder QR on irregular grids (zero per-point SVDs).
pub fn savgol_filter_xy(
  x : Array[Double],
  y : Array[Double],
  window_length : Int,
  polyorder : Int,
  deriv? : Int = 0,
) -> Array[Double] raise @numeric.NumericError {
  let n = y.length()
  if x.length() != n {
    raise @numeric.InvalidDimension("savgol_filter_xy: x and y length mismatch")
  }
  if n == 0 {
    return []
  }
  if window_length < 1 || window_length % 2 == 0 || window_length > n {
    raise @numeric.InvalidInput(
      "savgol_filter_xy: window_length must be positive, odd, and <= signal length",
    )
  }
  if polyorder < 0 || polyorder >= window_length {
    raise @numeric.InvalidInput(
      "savgol_filter_xy: requires 0 <= polyorder < window_length",
    )
  }
  if deriv < 0 || deriv > polyorder {
    raise @numeric.InvalidInput(
      "savgol_filter_xy: requires 0 <= deriv <= polyorder",
    )
  }
  if n == 1 {
    return if deriv == 0 { [y[0]] } else { [0.0] }
  }
  let dx0 = x.unsafe_get(1) - x.unsafe_get(0)
  let mut is_uniform = dx0.abs() > 1.0e-15
  if is_uniform {
    let tol = 1.0e-9 * dx0.abs()
    for i = 2; i < n; i = i + 1 {
      if ((x.unsafe_get(i) - x.unsafe_get(i - 1)) - dx0).abs() > tol {
        is_uniform = false
        break
      }
    }
  }
  if is_uniform {
    return savgol_filter(y, window_length, polyorder, deriv~, delta=dx0)
  }
  let half = window_length / 2
  let cols = polyorder + 1
  let out = Array::make(n, 0.0)
  let mut fact = 1.0
  for k = 2; k <= deriv; k = k + 1 {
    fact *= k.to_double()
  }
  let a_col = FixedArray::make(window_length * cols, 0.0)
  let tau = FixedArray::make(cols, 0.0)
  let rhs = FixedArray::make(window_length, 0.0)
  let coeffs = FixedArray::make(cols, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut start = i - half
    if start < 0 {
      start = 0
    }
    if start + window_length > n {
      start = n - window_length
    }
    let xi = x.unsafe_get(i)
    let span = @cmp.maximum(
      1.0e-12,
      (x.unsafe_get(start + window_length - 1) - x.unsafe_get(start)).abs(),
    )
    let inv_span = 1.0 / span
    for r = 0; r < window_length; r = r + 1 {
      let u = (x.unsafe_get(start + r) - xi) * inv_span
      let mut p = 1.0
      for c = 0; c < cols; c = c + 1 {
        a_col.unsafe_set(c * window_length + r, p)
        p *= u
      }
      rhs.unsafe_set(r, y.unsafe_get(start + r))
    }
    let full_rank = qr_factor_colmajor(a_col, tau, window_length, cols)
    let c_deriv = if full_rank {
      qr_solve_from_factors(a_col, tau, rhs, coeffs, window_length, cols)
      coeffs.unsafe_get(deriv)
    } else {
      // Rank-deficient fallback to SVD lstsq
      let vand = @matrix.Matrix::zeros(window_length, cols)
      let y_win = Array::make(window_length, 0.0)
      for r = 0; r < window_length; r = r + 1 {
        let u = (x.unsafe_get(start + r) - xi) * inv_span
        let mut p = 1.0
        for c = 0; c < cols; c = c + 1 {
          vand.unsafe_set(r, c, p)
          p *= u
        }
        y_win.unsafe_set(r, y.unsafe_get(start + r))
      }
      @linalg.lstsq(vand, y_win).x.unsafe_get(deriv)
    }
    out.unsafe_set(i, c_deriv * fact / pow_nonneg_int(span, deriv))
  }
  out
}

///|
/// 1D Gaussian smoothing filter with mirror boundary handling.
pub fn gaussian_filter1d(
  y : Array[Double],
  sigma : Double,
  truncate? : Double = 4.0,
) -> Array[Double] raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.InvalidInput("gaussian_filter1d: sigma must be positive")
  }
  let n = y.length()
  if n == 0 {
    return []
  }
  let radius = @cmp.maximum(1, (truncate * sigma + 0.5).to_int())
  let klen = 2 * radius + 1
  let kernel = FixedArray::make(klen, 0.0)
  let inv_2s2 = 0.5 / (sigma * sigma)
  let mut ksum = 0.0
  for k = -radius; k <= radius; k = k + 1 {
    let v = @math.exp(-(k * k).to_double() * inv_2s2)
    kernel.unsafe_set(k + radius, v)
    ksum += v
  }
  let inv_ksum = 1.0 / ksum
  for i = 0; i < klen; i = i + 1 {
    kernel.unsafe_set(i, kernel.unsafe_get(i) * inv_ksum)
  }
  let out = Array::make(n, 0.0)
  let left_end = @cmp.minimum(radius, n)
  let right_start = @cmp.maximum(left_end, n - radius)
  let k0 = kernel.unsafe_get(radius)
  for i = 0; i < left_end; i = i + 1 {
    let mut s = 0.0
    for k = -radius; k <= radius; k = k + 1 {
      let mut idx = i + k
      if idx < 0 {
        idx = -idx
      } else if idx >= n {
        idx = 2 * n - 2 - idx
      }
      idx = @cmp.maximum(0, @cmp.minimum(n - 1, idx))
      s += kernel.unsafe_get(k + radius) * y.unsafe_get(idx)
    }
    out.unsafe_set(i, s)
  }
  for i = left_end; i < right_start; i = i + 1 {
    let mut s = k0 * y.unsafe_get(i)
    for d = 1; d <= radius; d = d + 1 {
      s += kernel.unsafe_get(radius + d) * (y.unsafe_get(i - d) + y.unsafe_get(i + d))
    }
    out.unsafe_set(i, s)
  }
  for i = right_start; i < n; i = i + 1 {
    let mut s = 0.0
    for k = -radius; k <= radius; k = k + 1 {
      let mut idx = i + k
      if idx < 0 {
        idx = -idx
      } else if idx >= n {
        idx = 2 * n - 2 - idx
      }
      idx = @cmp.maximum(0, @cmp.minimum(n - 1, idx))
      s += kernel.unsafe_get(k + radius) * y.unsafe_get(idx)
    }
    out.unsafe_set(i, s)
  }
  out
}

///|
fn median3(a : Double, b : Double, c : Double) -> Double {
  if a <= b {
    if b <= c { b } else if a <= c { c } else { a }
  } else if a <= c {
    a
  } else if b <= c {
    c
  } else {
    b
  }
}

///|
fn median5(
  v0 : Double,
  v1 : Double,
  v2 : Double,
  v3 : Double,
  v4 : Double,
) -> Double {
  let mut a = v0
  let mut b = v1
  let mut c = v2
  let mut d = v3
  let mut e = v4
  if a > b { let t = a; a = b; b = t }
  if c > d { let t = c; c = d; d = t }
  if a > c { let t = a; a = c; c = t; let u = b; b = d; d = u }
  if b > e { let t = b; b = e; e = t }
  if b > c { let t = b; b = c; c = t; let u = e; e = d; d = u }
  if c < e { c } else { e }
}

///|
/// 1D Median filter with odd `kernel_size` and nearest-edge padding.
/// Uses register sorting networks for `K = 3, 5` and a sliding sorted `FixedArray`
/// window (`O(N * K)` with binary search) for larger kernels.
pub fn median_filter1d(
  y : Array[Double],
  kernel_size : Int,
) -> Array[Double] raise @numeric.NumericError {
  if kernel_size < 1 || kernel_size % 2 == 0 {
    raise @numeric.InvalidInput("median_filter1d: kernel_size must be positive and odd")
  }
  let n = y.length()
  if n == 0 {
    return []
  }
  if kernel_size == 1 {
    return y.copy()
  }
  let out = Array::make(n, 0.0)
  if kernel_size == 3 {
    out.unsafe_set(
      0,
      median3(y.unsafe_get(0), y.unsafe_get(0), y.unsafe_get(if n > 1 { 1 } else { 0 })),
    )
    for i = 1; i < n - 1; i = i + 1 {
      out.unsafe_set(
        i,
        median3(y.unsafe_get(i - 1), y.unsafe_get(i), y.unsafe_get(i + 1)),
      )
    }
    if n > 1 {
      out.unsafe_set(
        n - 1,
        median3(y.unsafe_get(n - 2), y.unsafe_get(n - 1), y.unsafe_get(n - 1)),
      )
    }
    return out
  }
  if kernel_size == 5 && n >= 5 {
    for i = 0; i < 2; i = i + 1 {
      let x0 = y.unsafe_get(@cmp.maximum(0, i - 2))
      let x1 = y.unsafe_get(@cmp.maximum(0, i - 1))
      let x2 = y.unsafe_get(i)
      let x3 = y.unsafe_get(i + 1)
      let x4 = y.unsafe_get(i + 2)
      out.unsafe_set(i, median5(x0, x1, x2, x3, x4))
    }
    for i = 2; i < n - 2; i = i + 1 {
      out.unsafe_set(
        i,
        median5(
          y.unsafe_get(i - 2),
          y.unsafe_get(i - 1),
          y.unsafe_get(i),
          y.unsafe_get(i + 1),
          y.unsafe_get(i + 2),
        ),
      )
    }
    for i = n - 2; i < n; i = i + 1 {
      let x0 = y.unsafe_get(i - 2)
      let x1 = y.unsafe_get(i - 1)
      let x2 = y.unsafe_get(i)
      let x3 = y.unsafe_get(@cmp.minimum(n - 1, i + 1))
      let x4 = y.unsafe_get(@cmp.minimum(n - 1, i + 2))
      out.unsafe_set(i, median5(x0, x1, x2, x3, x4))
    }
    return out
  }
  // Sliding sorted FixedArray window for general kernel_size
  let half = kernel_size / 2
  let win = FixedArray::make(kernel_size, 0.0)
  for k = -half; k <= half; k = k + 1 {
    let idx = @cmp.maximum(0, @cmp.minimum(n - 1, k))
    win.unsafe_set(k + half, y.unsafe_get(idx))
  }
  // Initial insertion sort of win
  for a = 1; a < kernel_size; a = a + 1 {
    let key = win.unsafe_get(a)
    let mut b = a - 1
    while b >= 0 && win.unsafe_get(b) > key {
      win.unsafe_set(b + 1, win.unsafe_get(b))
      b -= 1
    }
    win.unsafe_set(b + 1, key)
  }
  out.unsafe_set(0, win.unsafe_get(half))
  for i = 1; i < n; i = i + 1 {
    let old_idx = @cmp.maximum(0, i - 1 - half)
    let new_idx = @cmp.minimum(n - 1, i + half)
    let old_val = y.unsafe_get(old_idx)
    let new_val = y.unsafe_get(new_idx)
    if old_val != new_val {
      // Binary search for old_val in sorted win
      let mut lo = 0
      let mut hi = kernel_size - 1
      while lo < hi {
        let mid = (lo + hi) >> 1
        if win.unsafe_get(mid) < old_val {
          lo = mid + 1
        } else {
          hi = mid
        }
      }
      let mut pos = lo
      if new_val > old_val {
        while pos + 1 < kernel_size && win.unsafe_get(pos + 1) < new_val {
          win.unsafe_set(pos, win.unsafe_get(pos + 1))
          pos += 1
        }
      } else {
        while pos > 0 && win.unsafe_get(pos - 1) > new_val {
          win.unsafe_set(pos, win.unsafe_get(pos - 1))
          pos -= 1
        }
      }
      win.unsafe_set(pos, new_val)
    }
    out.unsafe_set(i, win.unsafe_get(half))
  }
  out
}

///|
/// Diagnostic result of baseline estimation.
#derive(Debug)
pub struct BaselineResult {
  baseline : Array[Double]
  corrected : Array[Double]
  n_iter : Int
  converged : Bool
}

///|
/// Zero-allocation in-place O(N) Whittaker pentadiagonal LDL^T solve:
/// solves `(diag(w) + lam * D2^T * D2) * z_out = w * y` reusing preallocated `FixedArray` buffers.
/// Exploits `l2[i] * d[i] == lam`, branchless interior loop (`i = 2 .. n - 3`), register-carried
/// recurrences, and stored `inv_dd` (zero divisions in backward substitution).
fn whittaker_solve_into(
  y : Array[Double],
  w : FixedArray[Double],
  lam : Double,
  inv_dd : FixedArray[Double],
  l1 : FixedArray[Double],
  l2 : FixedArray[Double],
  buf : FixedArray[Double],
  z_out : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let n = y.length()
  let d0_edge = lam + 1.0e-12
  let d0_near = 5.0 * lam + 1.0e-12
  let d0_mid = 6.0 * lam + 1.0e-12
  let d1_edge = -2.0 * lam
  let d1_mid = -4.0 * lam
  if n == 3 {
    // Special case n == 3: D2^T D2 has diag [lam, 4*lam, lam], off1 [-2*lam, -2*lam], off2 [lam]
    let v0 = d0_edge + w.unsafe_get(0)
    if v0 <= 0.0 {
      raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
    }
    let inv0 = 1.0 / v0
    inv_dd.unsafe_set(0, inv0)
    let l1_0 = d1_edge * inv0
    let l2_0 = lam * inv0
    let b0 = w.unsafe_get(0) * y.unsafe_get(0)
    let v1 = 4.0 * lam + 1.0e-12 + w.unsafe_get(1) - l1_0 * d1_edge
    if v1 <= 0.0 {
      raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
    }
    let inv1 = 1.0 / v1
    inv_dd.unsafe_set(1, inv1)
    let s1_1 = d1_edge - lam * l1_0
    let l1_1 = s1_1 * inv1
    let b1 = w.unsafe_get(1) * y.unsafe_get(1) - l1_0 * b0
    let v2 = d0_edge + w.unsafe_get(2) - l1_1 * s1_1 - l2_0 * lam
    if v2 <= 0.0 {
      raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
    }
    let b2 = w.unsafe_get(2) * y.unsafe_get(2) - l1_1 * b1 - l2_0 * b0
    let z2 = b2 / v2
    let z1 = b1 * inv1 - l1_1 * z2
    let z0 = b0 * inv0 - l1_0 * z1 - l2_0 * z2
    z_out.unsafe_set(0, z0)
    z_out.unsafe_set(1, z1)
    z_out.unsafe_set(2, z2)
    return
  }
  // i = 0
  let v0 = d0_edge + w.unsafe_get(0)
  if v0 <= 0.0 {
    raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
  }
  let inv0 = 1.0 / v0
  inv_dd.unsafe_set(0, inv0)
  let s1_0 = d1_edge
  let mut l1_prev = s1_0 * inv0
  let mut s1_prev = s1_0
  let mut l2_prev2 = lam * inv0
  l1.unsafe_set(0, l1_prev)
  l2.unsafe_set(0, l2_prev2)
  let mut b_prev2 = w.unsafe_get(0) * y.unsafe_get(0)
  buf.unsafe_set(0, b_prev2)
  // i = 1
  let v1 = d0_near + w.unsafe_get(1) - l1_prev * s1_prev
  if v1 <= 0.0 {
    raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
  }
  let inv1 = 1.0 / v1
  inv_dd.unsafe_set(1, inv1)
  let s1_1 = d1_mid - lam * l1_prev
  let mut b_prev = w.unsafe_get(1) * y.unsafe_get(1) - l1_prev * b_prev2
  buf.unsafe_set(1, b_prev)
  l1_prev = s1_1 * inv1
  s1_prev = s1_1
  let mut l2_prev = lam * inv1
  l1.unsafe_set(1, l1_prev)
  l2.unsafe_set(1, l2_prev)
  // Branchless interior: i = 2 .. n - 3
  let n_m2 = n - 2
  for i = 2; i < n_m2; i = i + 1 {
    let v = d0_mid + w.unsafe_get(i) - l1_prev * s1_prev - l2_prev2 * lam
    if v <= 0.0 {
      raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
    }
    let inv_v = 1.0 / v
    inv_dd.unsafe_set(i, inv_v)
    let bi = w.unsafe_get(i) * y.unsafe_get(i) - l1_prev * b_prev - l2_prev2 * b_prev2
    buf.unsafe_set(i, bi)
    let s1 = d1_mid - lam * l1_prev
    let l1_i = s1 * inv_v
    let l2_i = lam * inv_v
    l1.unsafe_set(i, l1_i)
    l2.unsafe_set(i, l2_i)
    l1_prev = l1_i
    s1_prev = s1
    l2_prev2 = l2_prev
    l2_prev = l2_i
    b_prev2 = b_prev
    b_prev = bi
  }
  // i = n - 2
  let vm2 = d0_near + w.unsafe_get(n_m2) - l1_prev * s1_prev - l2_prev2 * lam
  if vm2 <= 0.0 {
    raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
  }
  let inv_m2 = 1.0 / vm2
  inv_dd.unsafe_set(n_m2, inv_m2)
  let bm2 = w.unsafe_get(n_m2) * y.unsafe_get(n_m2) -
    l1_prev * b_prev -
    l2_prev2 * b_prev2
  buf.unsafe_set(n_m2, bm2)
  let s1_m2 = d1_edge - lam * l1_prev
  let l1_m2 = s1_m2 * inv_m2
  l1.unsafe_set(n_m2, l1_m2)
  l1_prev = l1_m2
  s1_prev = s1_m2
  l2_prev2 = l2_prev
  b_prev2 = b_prev
  b_prev = bm2
  // i = n - 1
  let n_m1 = n - 1
  let vm1 = d0_edge + w.unsafe_get(n_m1) - l1_prev * s1_prev - l2_prev2 * lam
  if vm1 <= 0.0 {
    raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
  }
  let inv_m1 = 1.0 / vm1
  let bm1 = w.unsafe_get(n_m1) * y.unsafe_get(n_m1) -
    l1_prev * b_prev -
    l2_prev2 * b_prev2
  // Backward substitution (zero divisions, register-carried z_next / z_next2)
  let mut z_next2 = bm1 * inv_m1
  z_out.unsafe_set(n_m1, z_next2)
  let mut z_next = bm2 * inv_m2 - l1_m2 * z_next2
  z_out.unsafe_set(n_m2, z_next)
  for i = n - 3; i >= 0; i = i - 1 {
    let zi = buf.unsafe_get(i) * inv_dd.unsafe_get(i) -
      l1.unsafe_get(i) * z_next -
      l2.unsafe_get(i) * z_next2
    z_out.unsafe_set(i, zi)
    z_next2 = z_next
    z_next = zi
  }
}

///|
/// Asymmetric Least Squares (ALS / AsLS) baseline correction (Eilers & Boelens, 2005).
/// Runs in O(N * n_iter) time with zero per-iteration heap allocations via fused branchless pentadiagonal LDL^T.
pub fn baseline_als(
  y : Array[Double],
  lam? : Double = 1.0e5,
  p? : Double = 0.01,
  max_iter? : Int = 50,
  tol? : Double = 1.0e-5,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_als: requires at least 3 data points")
  }
  if lam <= 0.0 || p <= 0.0 || p >= 1.0 {
    raise @numeric.InvalidInput("baseline_als: requires lam > 0 and 0 < p < 1")
  }
  let w = FixedArray::make(n, 1.0)
  let inv_dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(@cmp.maximum(1, n - 2), 0.0)
  let buf = FixedArray::make(n, 0.0)
  let mut z_prev = FixedArray::makei(n, fn(i) { y.unsafe_get(i) })
  let mut z_curr = FixedArray::make(n, 0.0)
  let one_minus_p = 1.0 - p
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    whittaker_solve_into(y, w, lam, inv_dd, l1, l2, buf, z_curr)
    let mut max_diff = 0.0
    let mut scale = 1.0e-12
    for i = 0; i < n; i = i + 1 {
      let zi = z_curr.unsafe_get(i)
      let diff = (zi - z_prev.unsafe_get(i)).abs()
      if diff > max_diff {
        max_diff = diff
      }
      let azi = zi.abs()
      if azi > scale {
        scale = azi
      }
      w.unsafe_set(i, if y.unsafe_get(i) > zi { p } else { one_minus_p })
    }
    let tmp = z_prev
    z_prev = z_curr
    z_curr = tmp
    if max_diff / scale <= tol {
      converged = true
      break
    }
  }
  let baseline = Array::makei(n, fn(i) { z_prev.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - z_prev.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Asymmetrically Reweighted Penalized Least Squares (arPLS, Baek et al., 2015).
/// Zero per-iteration heap allocations via reusable fused pentadiagonal Whittaker solver.
pub fn baseline_arpls(
  y : Array[Double],
  lam? : Double = 1.0e5,
  max_iter? : Int = 50,
  tol? : Double = 1.0e-4,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_arpls: requires at least 3 data points")
  }
  let w = FixedArray::make(n, 1.0)
  let inv_dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(@cmp.maximum(1, n - 2), 0.0)
  let buf = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    whittaker_solve_into(y, w, lam, inv_dd, l1, l2, buf, z)
    let mut count = 0
    let mut sum_neg = 0.0
    for i = 0; i < n; i = i + 1 {
      let di = y.unsafe_get(i) - z.unsafe_get(i)
      if di < 0.0 {
        sum_neg += di
        count += 1
      }
    }
    let m = if count > 0 { sum_neg / count.to_double() } else { 0.0 }
    let mut var_neg = 0.0
    for i = 0; i < n; i = i + 1 {
      let di = y.unsafe_get(i) - z.unsafe_get(i)
      if di < 0.0 {
        let diff = di - m
        var_neg += diff * diff
      }
    }
    let s = if count > 1 {
      @cmp.maximum(1.0e-12, (var_neg / count.to_double()).sqrt())
    } else {
      1.0e-12
    }
    let inv_s = 1.0 / s
    let shift = 2.0 * s - m
    let mut w_diff_sq = 0.0
    let mut w_norm_sq = 1.0e-24
    for i = 0; i < n; i = i + 1 {
      let di = y.unsafe_get(i) - z.unsafe_get(i)
      let arg = @numeric.clamp(2.0 * (di - shift) * inv_s, -50.0, 50.0)
      let wi = 1.0 / (1.0 + @math.exp(arg))
      let prev_w = w.unsafe_get(i)
      let wd = wi - prev_w
      w_diff_sq += wd * wd
      w_norm_sq += prev_w * prev_w
      w.unsafe_set(i, wi)
    }
    if (w_diff_sq / w_norm_sq).sqrt() <= tol {
      converged = true
      break
    }
  }
  let baseline = Array::makei(n, fn(i) { z.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - z.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Adaptive Iteratively Reweighted Penalized Least Squares (airPLS, Zhang et al., 2010).
/// Zero per-iteration heap allocations via reusable fused pentadiagonal Whittaker solver.
pub fn baseline_airpls(
  y : Array[Double],
  lam? : Double = 1.0e5,
  max_iter? : Int = 50,
  tol? : Double = 1.0e-3,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_airpls: requires at least 3 data points")
  }
  let mut y_l1 = 0.0
  for i = 0; i < n; i = i + 1 {
    y_l1 += y.unsafe_get(i).abs()
  }
  let w = FixedArray::make(n, 1.0)
  let inv_dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(@cmp.maximum(1, n - 2), 0.0)
  let buf = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    whittaker_solve_into(y, w, lam, inv_dd, l1, l2, buf, z)
    let mut neg_sum = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = y.unsafe_get(i) - z.unsafe_get(i)
      if d < 0.0 {
        neg_sum += -d
      }
    }
    if neg_sum <= tol * y_l1 {
      converged = true
      break
    }
    let t_f = iter.to_double()
    let inv_neg = t_f / neg_sum
    for i = 0; i < n; i = i + 1 {
      let d = y.unsafe_get(i) - z.unsafe_get(i)
      if d >= 0.0 {
        w.unsafe_set(i, 0.0)
      } else {
        w.unsafe_set(i, @math.exp(@numeric.clamp((-d) * inv_neg, -50.0, 50.0)))
      }
    }
    let safe_inv = t_f / @cmp.maximum(1.0e-12, neg_sum)
    w.unsafe_set(0, @math.exp(@numeric.clamp((y.unsafe_get(0) - z.unsafe_get(0)).abs() * safe_inv, 0.0, 20.0)))
    w.unsafe_set(n - 1, @math.exp(@numeric.clamp((y.unsafe_get(n - 1) - z.unsafe_get(n - 1)).abs() * safe_inv, 0.0, 20.0)))
  }
  let baseline = Array::makei(n, fn(i) { z.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - z.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// SNIP (Statistics-sensitive Non-linear Iterative Peak-clipping, Ryan et al., 1988).
/// Widely used for XRD, EDS, and gamma-ray spectra; supports optional LLS compression.
pub fn baseline_snip(
  y : Array[Double],
  max_half_window? : Int = 40,
  lls? : Bool = false,
  decreasing? : Bool = true,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_snip: requires at least 3 data points")
  }
  let m = @cmp.minimum(max_half_window, (n - 1) / 2)
  let mut min_y = y[0]
  for v in y {
    if v < min_y {
      min_y = v
    }
  }
  let shift = if lls && min_y < 0.0 { -min_y } else { 0.0 }
  let mut buf = FixedArray::make(n, 0.0)
  let mut next = FixedArray::make(n, 0.0)
  if lls {
    for i = 0; i < n; i = i + 1 {
      buf.unsafe_set(i, @math.ln(@math.ln((y.unsafe_get(i) + shift + 1.0).sqrt() + 1.0) + 1.0))
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      buf.unsafe_set(i, y.unsafe_get(i))
    }
  }
  let mut steps = 0
  for step = 0; step < m; step = step + 1 {
    let p = if decreasing { m - step } else { step + 1 }
    for i = 0; i < p; i = i + 1 {
      next.unsafe_set(i, buf.unsafe_get(i))
    }
    for i = p; i < n - p; i = i + 1 {
      let bi = buf.unsafe_get(i)
      let avg = 0.5 * (buf.unsafe_get(i - p) + buf.unsafe_get(i + p))
      next.unsafe_set(i, if avg < bi { avg } else { bi })
    }
    for i = n - p; i < n; i = i + 1 {
      next.unsafe_set(i, buf.unsafe_get(i))
    }
    let tmp = buf
    buf = next
    next = tmp
    steps += 1
  }
  let baseline = if lls {
    Array::makei(n, fn(i) {
      let e1 = @math.exp(buf.unsafe_get(i)) - 1.0
      let e2 = @math.exp(e1) - 1.0
      e2 * e2 - 1.0 - shift
    })
  } else {
    Array::makei(n, fn(i) { buf.unsafe_get(i) })
  }
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - baseline.unsafe_get(i) })
  { baseline, corrected, n_iter: steps, converged: true }
}

///|
fn endpoint_averages(y : FixedArray[Double], n : Int, avg_points : Int) -> (Double, Double) {
  let k = @cmp.maximum(1, @cmp.minimum(avg_points, n / 2))
  let mut s_lo = 0.0
  let mut s_hi = 0.0
  for i = 0; i < k; i = i + 1 {
    s_lo += y.unsafe_get(i)
    s_hi += y.unsafe_get(n - 1 - i)
  }
  (s_lo / k.to_double(), s_hi / k.to_double())
}

///|
/// Iterative Shirley background for XPS spectra (Proctor & Sherwood, 1982).
/// Automatically handles both ascending and descending energy axes, optional endpoint
/// averaging (`endpoint_avg`), and optional Smart Shirley clamping (`smart`).
pub fn baseline_shirley(
  x : Array[Double],
  y : Array[Double],
  max_iter? : Int = 50,
  tol? : Double = 1.0e-6,
  endpoint_avg? : Int = 1,
  smart? : Bool = false,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() || n < 3 {
    raise @numeric.InvalidInput("baseline_shirley: x and y must have equal length >= 3")
  }
  if max_iter < 1 || tol <= 0.0 {
    raise @numeric.InvalidInput("baseline_shirley: requires max_iter >= 1 and tol > 0")
  }
  let ascending = x[n - 1] >= x[0]
  let y_work = FixedArray::makei(n, fn(i) {
    if ascending { y.unsafe_get(i) } else { y.unsafe_get(n - 1 - i) }
  })
  let x_work = FixedArray::makei(n, fn(i) {
    if ascending { x.unsafe_get(i) } else { x.unsafe_get(n - 1 - i) }
  })
  let (y_lo, y_hi) = endpoint_averages(y_work, n, endpoint_avg)
  let mut bg = FixedArray::make(n, y_lo)
  let mut bg_new = FixedArray::make(n, 0.0)
  let cum = FixedArray::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  let mut max_y = 0.0
  for i = 0; i < n; i = i + 1 {
    let av = y_work.unsafe_get(i).abs()
    if av > max_y {
      max_y = av
    }
  }
  let x_span = (x_work.unsafe_get(n - 1) - x_work.unsafe_get(0)).abs()
  let y_step = (y_hi - y_lo).abs()
  let scale = if y_step > 0.0 {
    y_step
  } else if max_y > 0.0 {
    max_y
  } else {
    1.0
  }
  let area_tol = @cmp.maximum(1.0e-15 * scale * @cmp.maximum(x_span, 1.0e-300), 1.0e-300)
  let half_dx = FixedArray::make(n - 1, 0.0)
  for i = 0; i < n - 1; i = i + 1 {
    half_dx.unsafe_set(i, 0.5 * (x_work.unsafe_get(i + 1) - x_work.unsafe_get(i)).abs())
  }
  let inv_scale = 1.0 / scale
  while iter < max_iter {
    iter += 1
    cum.unsafe_set(0, 0.0)
    let mut f0 = y_work.unsafe_get(0) - bg.unsafe_get(0)
    if smart && f0 < 0.0 {
      f0 = 0.0
    }
    for i = 1; i < n; i = i + 1 {
      let mut f1 = y_work.unsafe_get(i) - bg.unsafe_get(i)
      if smart && f1 < 0.0 {
        f1 = 0.0
      }
      cum.unsafe_set(i, cum.unsafe_get(i - 1) + (f0 + f1) * half_dx.unsafe_get(i - 1))
      f0 = f1
    }
    let total = cum.unsafe_get(n - 1)
    if total.abs() <= area_tol {
      let span = @cmp.maximum(1.0e-300, x_span)
      for i = 0; i < n; i = i + 1 {
        bg.unsafe_set(
          i,
          y_lo + (y_hi - y_lo) * ((x_work.unsafe_get(i) - x_work.unsafe_get(0)).abs() / span),
        )
      }
      converged = true
      break
    }
    let factor = (y_hi - y_lo) / total
    let mut max_diff = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut b_i = y_lo + factor * cum.unsafe_get(i)
      if smart && b_i > y_work.unsafe_get(i) {
        b_i = y_work.unsafe_get(i)
      }
      bg_new.unsafe_set(i, b_i)
      let d = (b_i - bg.unsafe_get(i)).abs() * inv_scale
      if d > max_diff {
        max_diff = d
      }
    }
    let tmp = bg
    bg = bg_new
    bg_new = tmp
    if max_diff <= tol {
      converged = true
      break
    }
  }
  let baseline = Array::makei(n, fn(i) {
    if ascending { bg.unsafe_get(i) } else { bg.unsafe_get(n - 1 - i) }
  })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - baseline.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Universal Tougaard inelastic background for XPS spectra (Tougaard 1989 / 1997).
/// - 2-parameter universal (`d == 0.0`, metals/oxides): `K(T) = B * T / (C + T^2)^2`
/// - 3-parameter universal (`d > 0.0`, polymers/semiconductors): `K(T) = B * T / ((C - T^2)^2 + D * T^2)`
/// Detects uniform `x` spacing to evaluate the exact causal trapezoidal convolution in O(N log N) via FFT,
/// and uses hoisted arrays with `k1 -> k0` reuse on non-uniform grids.
pub fn baseline_tougaard(
  x : Array[Double],
  y : Array[Double],
  b? : Double,
  c? : Double = 1643.0,
  d? : Double = 0.0,
  endpoint_avg? : Int = 1,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() || n < 3 {
    raise @numeric.InvalidInput("baseline_tougaard: x and y must have equal length >= 3")
  }
  if c <= 0.0 || d < 0.0 {
    raise @numeric.InvalidInput("baseline_tougaard: requires c > 0 and d >= 0")
  }
  let ascending = x[n - 1] >= x[0]
  let xw = FixedArray::makei(n, fn(i) {
    if ascending { x.unsafe_get(i) } else { x.unsafe_get(n - 1 - i) }
  })
  let yw = FixedArray::makei(n, fn(i) {
    if ascending { y.unsafe_get(i) } else { y.unsafe_get(n - 1 - i) }
  })
  let (y_lo, y_hi) = endpoint_averages(yw, n, endpoint_avg)
  let u = FixedArray::makei(n, fn(i) { yw.unsafe_get(i) - y_lo })
  // Detect uniform positive spacing
  let dx0 = xw.unsafe_get(1) - xw.unsafe_get(0)
  let mut is_uniform = dx0 > 1.0e-15
  if is_uniform {
    let tol = 1.0e-9 * dx0
    for i = 2; i < n; i = i + 1 {
      if ((xw.unsafe_get(i) - xw.unsafe_get(i - 1)) - dx0).abs() > tol {
        is_uniform = false
        break
      }
    }
  }
  let raw_bg = FixedArray::make(n, 0.0)
  if is_uniform && n >= 32 {
    // Exact causal trapezoidal convolution:
    // raw_bg[i] = dx0 * (0.5 * u[0] * K[i] + sum_{j=1}^{i-1} u[j] * K[i - j])
    // Since K[0] == 0, this is dx0 * (u_trap * K)[i] computed in O(N log N) via split-buffer rfft!
    let mut n_fft = @fft.next_pow2(2 * n - 1)
    if n_fft < 4 {
      n_fft = 4
    }
    let mh = n_fft >> 1
    let n_bins = mh + 1
    let plan_half = @fft.FftPlan::new(mh)
    let (tw_c, tw_s) = build_rfft_twiddles(n_fft)
    let buf = FixedArray::make(n_fft, 0.0)
    buf.unsafe_set(0, 0.5 * u.unsafe_get(0))
    for i = 1; i < n; i = i + 1 {
      buf.unsafe_set(i, u.unsafe_get(i))
    }
    let fu_re = FixedArray::make(n_bins, 0.0)
    let fu_im = FixedArray::make(n_bins, 0.0)
    let fk_re = FixedArray::make(n_bins, 0.0)
    let fk_im = FixedArray::make(n_bins, 0.0)
    let work_re = FixedArray::make(mh, 0.0)
    let work_im = FixedArray::make(mh, 0.0)
    rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fu_re, fu_im, work_re, work_im)
    buf.unsafe_set(0, 0.0)
    if d > 0.0 {
      for m = 1; m < n; m = m + 1 {
        let t = m.to_double() * dx0
        let t2 = t * t
        let diff = c - t2
        let denom = diff * diff + d * t2
        buf.unsafe_set(m, if denom > 1.0e-18 { t / denom } else { 0.0 })
      }
    } else {
      for m = 1; m < n; m = m + 1 {
        let t = m.to_double() * dx0
        let sum = c + t * t
        let denom = sum * sum
        buf.unsafe_set(m, if denom > 1.0e-18 { t / denom } else { 0.0 })
      }
    }
    for m = n; m < n_fft; m = m + 1 {
      buf.unsafe_set(m, 0.0)
    }
    rfft_pow2_split(plan_half, tw_c, tw_s, buf, n_fft, fk_re, fk_im, work_re, work_im)
    for k = 0; k < n_bins; k = k + 1 {
      let ur = fu_re.unsafe_get(k)
      let ui = fu_im.unsafe_get(k)
      let kr = fk_re.unsafe_get(k)
      let ki = fk_im.unsafe_get(k)
      fu_re.unsafe_set(k, ur * kr - ui * ki)
      fu_im.unsafe_set(k, ur * ki + ui * kr)
    }
    irfft_pow2_split(plan_half, tw_c, tw_s, fu_re, fu_im, n_fft, buf, work_re, work_im)
    for i = 1; i < n; i = i + 1 {
      raw_bg.unsafe_set(i, dx0 * buf.unsafe_get(i))
    }
  } else {
    // Non-uniform grid (or small n): hoist half_dx and reuse k1 -> k0 across j
    let half_dx = FixedArray::make(n - 1, 0.0)
    for j = 0; j < n - 1; j = j + 1 {
      half_dx.unsafe_set(j, 0.5 * (xw.unsafe_get(j + 1) - xw.unsafe_get(j)).abs())
    }
    if d > 0.0 {
      for i = 1; i < n; i = i + 1 {
        let ei = xw.unsafe_get(i)
        let t_init = ei - xw.unsafe_get(0)
        let mut f0 = if t_init > 0.0 {
          let t2 = t_init * t_init
          let diff = c - t2
          let denom = diff * diff + d * t2
          if denom > 1.0e-18 { u.unsafe_get(0) * (t_init / denom) } else { 0.0 }
        } else {
          0.0
        }
        let mut acc = 0.0
        for j = 0; j < i; j = j + 1 {
          let t1 = ei - xw.unsafe_get(j + 1)
          let f1 = if t1 > 0.0 {
            let t2 = t1 * t1
            let diff = c - t2
            let denom = diff * diff + d * t2
            if denom > 1.0e-18 { u.unsafe_get(j + 1) * (t1 / denom) } else { 0.0 }
          } else {
            0.0
          }
          acc += (f0 + f1) * half_dx.unsafe_get(j)
          f0 = f1
        }
        raw_bg.unsafe_set(i, acc)
      }
    } else {
      for i = 1; i < n; i = i + 1 {
        let ei = xw.unsafe_get(i)
        let t_init = ei - xw.unsafe_get(0)
        let mut f0 = if t_init > 0.0 {
          let s = c + t_init * t_init
          let denom = s * s
          if denom > 1.0e-18 { u.unsafe_get(0) * (t_init / denom) } else { 0.0 }
        } else {
          0.0
        }
        let mut acc = 0.0
        for j = 0; j < i; j = j + 1 {
          let t1 = ei - xw.unsafe_get(j + 1)
          let f1 = if t1 > 0.0 {
            let s = c + t1 * t1
            let denom = s * s
            if denom > 1.0e-18 { u.unsafe_get(j + 1) * (t1 / denom) } else { 0.0 }
          } else {
            0.0
          }
          acc += (f0 + f1) * half_dx.unsafe_get(j)
          f0 = f1
        }
        raw_bg.unsafe_set(i, acc)
      }
    }
  }
  let b_eff = match b {
    Some(v) => v
    None =>
      if raw_bg.unsafe_get(n - 1).abs() > 1.0e-15 {
        (y_hi - y_lo) / raw_bg.unsafe_get(n - 1)
      } else {
        0.0
      }
  }
  let baseline = Array::makei(n, fn(i) {
    let idx = if ascending { i } else { n - 1 - i }
    y_lo + b_eff * raw_bg.unsafe_get(idx)
  })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - baseline.unsafe_get(i) })
  { baseline, corrected, n_iter: 1, converged: true }
}

///|
/// Iterative Modified Polynomial (ModPoly) baseline correction (Lieber & Mahadevan-Jansen, 2003).
/// Precomputes an orthonormal basis `Q` (thin re-orthogonalized MGS QR) once before the loop;
/// each iteration evaluates `c = Q^T * y_curr`, `bg_new = Q * c` in O(N * p) with zero allocations.
pub fn baseline_modpoly(
  x : Array[Double],
  y : Array[Double],
  poly_order? : Int = 3,
  max_iter? : Int = 100,
  tol? : Double = 1.0e-4,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() || n <= poly_order || poly_order < 0 {
    raise @numeric.InvalidInput("baseline_modpoly: invalid input length")
  }
  let mut xmin = x.unsafe_get(0)
  let mut xmax = x.unsafe_get(0)
  for i = 1; i < n; i = i + 1 {
    let v = x.unsafe_get(i)
    if v < xmin { xmin = v }
    if v > xmax { xmax = v }
  }
  let span = @cmp.maximum(1.0e-12, xmax - xmin)
  let inv_span = 2.0 / span
  let xn = FixedArray::makei(n, fn(i) { (x.unsafe_get(i) - xmin) * inv_span - 1.0 })
  let cols = poly_order + 1
  // Build thin orthonormal basis Q (column-major, at most `cols` columns of length `n`) via MGS2
  let q_cols = FixedArray::make(cols * n, 0.0)
  let v_col = FixedArray::make(n, 0.0)
  let mut rank = 0
  for k = 0; k < cols; k = k + 1 {
    let mut orig_sq = 0.0
    if k == 0 {
      for i = 0; i < n; i = i + 1 {
        v_col.unsafe_set(i, 1.0)
      }
      orig_sq = n.to_double()
    } else {
      for i = 0; i < n; i = i + 1 {
        let p = pow_nonneg_int(xn.unsafe_get(i), k)
        v_col.unsafe_set(i, p)
        orig_sq += p * p
      }
    }
    let orig_norm = orig_sq.sqrt()
    // Two-pass Modified Gram-Schmidt for full machine-precision orthogonality
    for _pass = 0; _pass < 2; _pass = _pass + 1 {
      for j = 0; j < rank; j = j + 1 {
        let q_off = j * n
        let mut dot = 0.0
        for i = 0; i < n; i = i + 1 {
          dot += q_cols.unsafe_get(q_off + i) * v_col.unsafe_get(i)
        }
        for i = 0; i < n; i = i + 1 {
          v_col.unsafe_set(i, v_col.unsafe_get(i) - dot * q_cols.unsafe_get(q_off + i))
        }
      }
    }
    let mut norm_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let vi = v_col.unsafe_get(i)
      norm_sq += vi * vi
    }
    let norm = norm_sq.sqrt()
    if norm > 1.0e-12 * orig_norm {
      let inv_norm = 1.0 / norm
      let q_off = rank * n
      for i = 0; i < n; i = i + 1 {
        q_cols.unsafe_set(q_off + i, v_col.unsafe_get(i) * inv_norm)
      }
      rank += 1
    }
  }
  let y_curr = FixedArray::makei(n, fn(i) { y.unsafe_get(i) })
  let mut bg = FixedArray::makei(n, fn(i) { y.unsafe_get(i) })
  let mut bg_new = FixedArray::make(n, 0.0)
  let c = FixedArray::make(rank, 0.0)
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    // c = Q^T * y_curr
    for k = 0; k < rank; k = k + 1 {
      let q_off = k * n
      let mut dot = 0.0
      for i = 0; i < n; i = i + 1 {
        dot += q_cols.unsafe_get(q_off + i) * y_curr.unsafe_get(i)
      }
      c.unsafe_set(k, dot)
    }
    // bg_new = Q * c
    if rank == 0 {
      for i = 0; i < n; i = i + 1 {
        bg_new.unsafe_set(i, 0.0)
      }
    } else {
      let c0 = c.unsafe_get(0)
      for i = 0; i < n; i = i + 1 {
        bg_new.unsafe_set(i, c0 * q_cols.unsafe_get(i))
      }
      for k = 1; k < rank; k = k + 1 {
        let ck = c.unsafe_get(k)
        let q_off = k * n
        for i = 0; i < n; i = i + 1 {
          bg_new.unsafe_set(i, bg_new.unsafe_get(i) + ck * q_cols.unsafe_get(q_off + i))
        }
      }
    }
    let mut diff_norm = 0.0
    let mut bg_norm = 1.0e-12
    for i = 0; i < n; i = i + 1 {
      let bni = bg_new.unsafe_get(i)
      let d = bni - bg.unsafe_get(i)
      diff_norm += d * d
      bg_norm += bni * bni
      if bni < y_curr.unsafe_get(i) {
        y_curr.unsafe_set(i, bni)
      }
    }
    let tmp = bg
    bg = bg_new
    bg_new = tmp
    if (diff_norm / bg_norm).sqrt() <= tol {
      converged = true
      break
    }
  }
  let baseline = Array::makei(n, fn(i) { bg.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - bg.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Detected peak metadata including prominence, bases, and interpolated width (FWHM at `rel_height=0.5`).
#derive(Debug)
pub struct PeakInfo {
  index : Int
  height : Double
  prominence : Double
  left_base : Int
  right_base : Int
  width : Double
  width_height : Double
  left_ip : Double
  right_ip : Double
}

///|
/// Detects local maxima in 1D signal `y` with filtering by minimum `height`, `threshold`,
/// `distance`, and `prominence`, computing exact prominences and interpolated widths (`rel_height=0.5` = FWHM).
/// Uses O(P log P) sorting + O(P) local-window distance suppression and O(N) monotonic-stack prominence.
pub fn find_peaks(
  y : Array[Double],
  height? : Double,
  threshold? : Double,
  distance? : Int,
  prominence? : Double,
  rel_height? : Double = 0.5,
) -> Array[PeakInfo] raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    return []
  }
  if rel_height <= 0.0 || rel_height >= 1.0 {
    raise @numeric.InvalidInput("find_peaks: rel_height must be in (0, 1)")
  }
  // Step 1: Find all strict local maxima (handling flat plateaus by taking midpoint)
  let raw_peaks : Array[Int] = []
  let mut i = 1
  while i < n - 1 {
    let yi = y.unsafe_get(i)
    if yi > y.unsafe_get(i - 1) {
      let mut ahead = i + 1
      while ahead < n - 1 && y.unsafe_get(ahead) == yi {
        ahead += 1
      }
      if yi > y.unsafe_get(ahead) {
        let mid = (i + ahead - 1) / 2
        let ok_h = match height {
          Some(h) => yi >= h
          None => true
        }
        let ok_t = match threshold {
          Some(th) => yi - y.unsafe_get(i - 1) >= th && yi - y.unsafe_get(ahead) >= th
          None => true
        }
        if ok_h && ok_t {
          raw_peaks.push(mid)
        }
      }
      i = ahead
    } else {
      i += 1
    }
  }
  // Step 2: Distance filtering in O(P log P) sort + O(P) local index-window suppression
  let kept_indices : Array[Int] = match distance {
    Some(dist) =>
      if dist <= 1 || raw_peaks.length() <= 1 {
        raw_peaks
      } else {
        let p_len = raw_peaks.length()
        let order = Array::makei(p_len, fn(k) { k })
        order.sort_by(fn(a, b) {
          let va = y.unsafe_get(raw_peaks.unsafe_get(a))
          let vb = y.unsafe_get(raw_peaks.unsafe_get(b))
          if va > vb {
            -1
          } else if va < vb {
            1
          } else {
            a - b
          }
        })
        let keep = FixedArray::make(p_len, true)
        for idx = 0; idx < p_len; idx = idx + 1 {
          let pos = order.unsafe_get(idx)
          if !keep.unsafe_get(pos) {
            continue
          }
          let pk = raw_peaks.unsafe_get(pos)
          // Local left scan on sorted raw_peaks
          let mut j = pos - 1
          while j >= 0 && pk - raw_peaks.unsafe_get(j) < dist {
            keep.unsafe_set(j, false)
            j -= 1
          }
          // Local right scan on sorted raw_peaks
          j = pos + 1
          while j < p_len && raw_peaks.unsafe_get(j) - pk < dist {
            keep.unsafe_set(j, false)
            j += 1
          }
        }
        let res : Array[Int] = []
        for k = 0; k < p_len; k = k + 1 {
          if keep.unsafe_get(k) {
            res.push(raw_peaks.unsafe_get(k))
          }
        }
        res
      }
    None => raw_peaks
  }
  let n_kept = kept_indices.length()
  if n_kept == 0 {
    return []
  }
  // Step 3: Compute prominence, bases, and interpolated width at rel_height
  let left_mins = FixedArray::make(n_kept, 0.0)
  let left_bases = FixedArray::make(n_kept, 0)
  let right_mins = FixedArray::make(n_kept, 0.0)
  let right_bases = FixedArray::make(n_kept, 0)
  if n_kept > 16 {
    // O(N) monotonic-stack exact left/right prominence & base calculation
    let st_idx = FixedArray::make(n, 0)
    let st_min_v = FixedArray::make(n, 0.0)
    let st_min_i = FixedArray::make(n, 0)
    // Left-to-right sweep: for each peak, find min on (prev_higher, pk] (ties -> closest to pk)
    let mut top = -1
    let mut kp = 0
    for idx = 0; idx < n; idx = idx + 1 {
      let yi = y.unsafe_get(idx)
      let mut cur_min = yi
      let mut cur_min_i = idx
      while top >= 0 && y.unsafe_get(st_idx.unsafe_get(top)) <= yi {
        let mv = st_min_v.unsafe_get(top)
        if mv < cur_min {
          cur_min = mv
          cur_min_i = st_min_i.unsafe_get(top)
        }
        top -= 1
      }
      if kp < n_kept && kept_indices.unsafe_get(kp) == idx {
        left_mins.unsafe_set(kp, cur_min)
        left_bases.unsafe_set(kp, cur_min_i)
        kp += 1
      }
      top += 1
      st_idx.unsafe_set(top, idx)
      st_min_v.unsafe_set(top, cur_min)
      st_min_i.unsafe_set(top, cur_min_i)
    }
    // Right-to-left sweep: for each peak, find min on [pk, next_higher) (ties -> closest to pk)
    top = -1
    kp = n_kept - 1
    for idx = n - 1; idx >= 0; idx = idx - 1 {
      let yi = y.unsafe_get(idx)
      let mut cur_min = yi
      let mut cur_min_i = idx
      while top >= 0 && y.unsafe_get(st_idx.unsafe_get(top)) <= yi {
        let mv = st_min_v.unsafe_get(top)
        if mv < cur_min {
          cur_min = mv
          cur_min_i = st_min_i.unsafe_get(top)
        }
        top -= 1
      }
      if kp >= 0 && kept_indices.unsafe_get(kp) == idx {
        right_mins.unsafe_set(kp, cur_min)
        right_bases.unsafe_set(kp, cur_min_i)
        kp -= 1
      }
      top += 1
      st_idx.unsafe_set(top, idx)
      st_min_v.unsafe_set(top, cur_min)
      st_min_i.unsafe_set(top, cur_min_i)
    }
  } else {
    for kp = 0; kp < n_kept; kp = kp + 1 {
      let pk = kept_indices.unsafe_get(kp)
      let pk_h = y.unsafe_get(pk)
      let mut left_min = pk_h
      let mut left_base = pk
      let mut l = pk - 1
      while l >= 0 {
        let yl = y.unsafe_get(l)
        if yl < left_min {
          left_min = yl
          left_base = l
        }
        if yl > pk_h {
          break
        }
        l -= 1
      }
      let mut right_min = pk_h
      let mut right_base = pk
      let mut r = pk + 1
      while r < n {
        let yr = y.unsafe_get(r)
        if yr < right_min {
          right_min = yr
          right_base = r
        }
        if yr > pk_h {
          break
        }
        r += 1
      }
      left_mins.unsafe_set(kp, left_min)
      left_bases.unsafe_set(kp, left_base)
      right_mins.unsafe_set(kp, right_min)
      right_bases.unsafe_set(kp, right_base)
    }
  }
  let out : Array[PeakInfo] = []
  for kp = 0; kp < n_kept; kp = kp + 1 {
    let pk = kept_indices.unsafe_get(kp)
    let pk_h = y.unsafe_get(pk)
    let left_min = left_mins.unsafe_get(kp)
    let left_base = left_bases.unsafe_get(kp)
    let right_min = right_mins.unsafe_get(kp)
    let right_base = right_bases.unsafe_get(kp)
    let ref_level = @cmp.maximum(left_min, right_min)
    let prom = pk_h - ref_level
    let ok_p = match prominence {
      Some(p_min) => prom >= p_min
      None => true
    }
    if !ok_p {
      continue
    }
    let eval_h = pk_h - prom * rel_height
    let mut li = pk
    while li > left_base && y.unsafe_get(li) > eval_h {
      li -= 1
    }
    let left_ip = if y.unsafe_get(li) < eval_h && li < pk {
      li.to_double() +
      (eval_h - y.unsafe_get(li)) / (y.unsafe_get(li + 1) - y.unsafe_get(li))
    } else {
      li.to_double()
    }
    let mut ri = pk
    while ri < right_base && y.unsafe_get(ri) > eval_h {
      ri += 1
    }
    let right_ip = if y.unsafe_get(ri) < eval_h && ri > pk {
      ri.to_double() -
      (eval_h - y.unsafe_get(ri)) / (y.unsafe_get(ri - 1) - y.unsafe_get(ri))
    } else {
      ri.to_double()
    }
    out.push({
      index: pk,
      height: pk_h,
      prominence: prom,
      left_base,
      right_base,
      width: right_ip - left_ip,
      width_height: eval_h,
      left_ip,
      right_ip,
    })
  }
  out
}
